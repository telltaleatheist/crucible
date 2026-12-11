"""Crucible's Higgs v3 LoRA adapter format, and the converter from a PEFT adapter directory.

A merged voice (`kind = "checkpoint"`, ~8.5 GB, a server or process started ON it) bakes the LoRA
into a full copy of the text backbone. An ADAPTER voice keeps the one base model
(`bosonai/higgs-tts-3-4b`, the `higgs-default` weights) and carries the LoRA beside it:
`adapter.safetensors` + `adapter.json` in one directory, applied at run time by the MLX backend
(`mlx_lora`) and by the sglang-omni env patch `sglang-omni-higgs-lora`
(envs/tts/patches/crucible_higgs_lora.py), and swapped between voices without a restart.
(vllm-omni cannot: its talker implements no SupportsLoRA. This is the Drama 3 approach, not an
engine feature.)

THE FORMAT (version 1, same shape as `engine.drama3.lora`'s)

  adapter.json          {"format": "crucible-higgs-lora", "version": 1, "rank": r, "alpha": a,
                         "scale": a / r, "dtype": "float32" | "bfloat16",
                         "targets": {module: {"in": n, "out": m}},
                         "bases": {"cuda-linux": pin, "mlx-darwin": pin}, "trained_against":
                         "cuda-linux", "voice": ..., "step": ..., "source": ..., "sha256": <of
                         the safetensors>, "peft": {...the PEFT config's relevant keys...}}
  adapter.safetensors   per target module: `<module>.lora_A` [r, in] and `<module>.lora_B`
                         [out, r]. The adapted layer is  y = base(x) + scale * (x @ A^T) @ B^T.

MODULE NAMES are the checkpoint's own, without `.weight`: `body.layers.N.{self_attn.{q,k,v,o}_proj
|mlp.{gate,up,down}_proj}`, the names the merged checkpoints' safetensors index carries (the PEFT
file's `base_model.model.layers.N...` is the same tree under Qwen3Model, so the converter only
renames the prefix). A Higgs adapter is dense: the backbone is Qwen3 and the audio heads are
unchanged, so there are no expert targets.

THE BASE. `bases` names the weights the LoRA was trained against and must run over:
`bosonai/higgs-tts-3-4b@239f63fb...` (the merged checkpoints' `merge_manifest.json` snapshot).
The pin is a REVISION: a base mismatch audibly changed Drama 3's prosody, so install refuses it.

Importable without torch or MLX (the reader is stdlib only); `convert` imports numpy and
safetensors (torch only for a bfloat16 output).
    python -m crucible_higgs.engine.higgs.lora convert PEFT_DIR OUT_DIR --base-pin REPO@REV
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from typing import Optional

FORMAT = 'crucible-higgs-lora'
VERSION = 1
WEIGHTS_FILE = 'adapter.safetensors'
META_FILE = 'adapter.json'
BASE_REPO = 'bosonai/higgs-tts-3-4b'

#: The text backbone's targets, in the order a layer is built.
PROJECTIONS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
               'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')

_MODULE = re.compile(
    r'^body\.layers\.(\d+)\.(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)$')
_PEFT_KEY = re.compile(
    r'^base_model\.model\.layers\.(\d+)\.(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)'
    r'\.lora_([AB])\.weight$')

#: Where a fused linear takes its checkpoint projections, in OUTPUT ROW ORDER. This is what
#: sglang's loaders do with the stock checkpoint (read in the INSTALLED sglang 0.5.18,
#: srt/models/qwen3.py `stacked_params_mapping` and srt/layers/linear.py):
#:   QKVParallelLinear   q at row 0, k at num_heads*head_dim, v at (num_heads+num_kv_heads)*head_dim
#:                       (`_get_shard_offset_mapping`, linear.py:1039); the forward splits
#:                       [q_size, kv_size, kv_size] (qwen3.py `forward_prepare_native`)
#:   MergedColumnParallelLinear (gate_up_proj)
#:                       gate at row 0, up at row `output_sizes[0]` (linear.py:670,
#:                       `sum(self.output_sizes[:loaded_shard_id])`)
#: Both are plain contiguous blocks with NO permutation, so B's rows concatenate in this order.
FUSED_GROUPS = (
    ('self_attn.qkv_proj', ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj')),
    ('self_attn.o_proj', ('self_attn.o_proj',)),
    ('mlp.gate_up_proj', ('mlp.gate_proj', 'mlp.up_proj')),
    ('mlp.down_proj', ('mlp.down_proj',)),
)

#: The rank both backends reserve for an adapter that may be swapped for another (all four
#: shipped Higgs adapters are rank 32).
SWAP_RANK_FLOOR = 32


class AdapterError(ValueError):
    """An adapter directory or PEFT file this module refuses, by name."""


class SwapRefused(AdapterError):
    """An adapter cannot replace the loaded one in place (rank, base, modules, a request in
    flight). Nothing changed; the caller reloads the voice instead."""


class SwapFatal(RuntimeError):
    """A swap failed after weights were replaced: the server holds no adapter's weights and
    must be restarted."""


def check_module(module: str) -> tuple:
    """(layer, 'self_attn.q_proj' ...) of a canonical module name, or AdapterError."""
    found = _MODULE.match(module)
    if not found:
        raise AdapterError(f'{module!r} is not a Higgs v3 backbone module an adapter may target.')
    return int(found.group(1)), found.group(2)


def canonical_name(peft_key: str) -> tuple:
    """(canonical module, 'A' or 'B') for a PEFT tensor name."""
    found = _PEFT_KEY.match(peft_key)
    if not found:
        raise AdapterError(
            f'PEFT tensor {peft_key!r} is not one this converter knows '
            '(base_model.model.layers.N.{self_attn|mlp}.X.lora_{A,B}.weight over the seven '
            'backbone projections); refusing rather than dropping it.')
    return f'body.layers.{found.group(1)}.{found.group(2)}', found.group(3)


def base_pin(meta: dict) -> Optional[str]:
    """The base an adapter was trained against (`bases`, by `trained_against`, else the
    cuda-linux pin). Two adapters on one pin share one base, which is what a swap needs."""
    bases = meta.get('bases') or {}
    return bases.get(meta.get('trained_against') or 'cuda-linux') or bases.get('cuda-linux')


def pin_revision(pin: Optional[str]) -> Optional[str]:
    return pin.rsplit('@', 1)[-1] if pin else None


@dataclass(frozen=True)
class Adapter:
    directory: str
    rank: int
    alpha: float
    scale: float
    dtype: str
    targets: dict          # module -> {'in', 'out'}
    meta: dict

    @property
    def weights_path(self) -> str:
        return os.path.join(self.directory, WEIGHTS_FILE)

    def parameter_count(self) -> int:
        return sum(self.rank * (t['in'] + t['out']) for t in self.targets.values())

    def bytes_at(self, bytes_per_value: int) -> int:
        return self.parameter_count() * bytes_per_value


def safetensors_header(path: str) -> dict:
    try:
        with open(path, 'rb') as handle:
            (length,) = struct.unpack('<Q', handle.read(8))
            return json.loads(handle.read(length).decode('utf-8'))
    except (OSError, struct.error, ValueError) as exc:
        raise AdapterError(f'{path} is not a readable safetensors file: {exc}') from None


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(16 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_adapter(directory: str, *, check_sha: bool = False) -> Adapter:
    """The adapter in `directory`, validated against its own safetensors header (names,
    shapes, dtypes, pairing). `check_sha` also hashes the weights (the installer does; the
    engines trust the stamp they were installed with)."""
    meta_path = os.path.join(directory, META_FILE)
    weights = os.path.join(directory, WEIGHTS_FILE)
    if not os.path.isfile(meta_path) or not os.path.isfile(weights):
        raise AdapterError(f'{directory} is not an adapter: it needs {META_FILE} and {WEIGHTS_FILE}.')
    try:
        with open(meta_path, 'r', encoding='utf-8') as handle:
            meta = json.load(handle)
    except (OSError, ValueError) as exc:
        raise AdapterError(f'{meta_path} is unreadable: {exc}') from None
    if meta.get('format') != FORMAT or meta.get('version') != VERSION:
        raise AdapterError(
            f'{meta_path} is {meta.get("format")!r} v{meta.get("version")!r}; this build reads '
            f'{FORMAT!r} v{VERSION}.')
    rank, alpha, scale = meta.get('rank'), meta.get('alpha'), meta.get('scale')
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
        raise AdapterError(f'{meta_path}: rank {rank!r} is not a positive integer.')
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or alpha <= 0:
        raise AdapterError(f'{meta_path}: alpha {alpha!r} is not a positive number.')
    if not isinstance(scale, (int, float)) or abs(scale - alpha / rank) > 1e-9 * max(1.0, scale):
        raise AdapterError(f'{meta_path}: scale {scale!r} is not alpha / rank ({alpha}/{rank}).')
    dtype = meta.get('dtype')
    if dtype not in ('float32', 'bfloat16'):
        raise AdapterError(f'{meta_path}: dtype {dtype!r} is not float32 or bfloat16.')
    targets = meta.get('targets')
    if not isinstance(targets, dict) or not targets:
        raise AdapterError(f'{meta_path}: no targets.')
    header = safetensors_header(weights)
    header.pop('__metadata__', None)
    expected_dtype = {'float32': 'F32', 'bfloat16': 'BF16'}[dtype]
    seen = set()
    for module, target in targets.items():
        check_module(module)
        want = {
            f'{module}.lora_A': [rank, int(target['in'])],
            f'{module}.lora_B': [int(target['out']), rank],
        }
        for name, shape in want.items():
            entry = header.get(name)
            if entry is None:
                raise AdapterError(f'{WEIGHTS_FILE} has no {name}.')
            if list(entry['shape']) != shape:
                raise AdapterError(f'{name} is {entry["shape"]}; adapter.json implies {shape}.')
            if entry['dtype'] != expected_dtype:
                raise AdapterError(f'{name} is {entry["dtype"]}; adapter.json says {dtype}.')
            seen.add(name)
    stray = sorted(set(header) - seen)
    if stray:
        raise AdapterError(f'{WEIGHTS_FILE} holds tensors adapter.json does not list: {stray[:4]}.')
    if check_sha:
        found = sha256_file(weights)
        if found != meta.get('sha256'):
            raise AdapterError(f'{weights} hashes {found}; adapter.json states {meta.get("sha256")}.')
    return Adapter(directory=directory, rank=rank, alpha=float(alpha), scale=float(scale),
                   dtype=dtype, targets=targets, meta=meta)


def check_geometry(adapter: Adapter, text_config: dict) -> None:
    """Refuse an adapter whose modules are not the model's: every layer of the backbone, each
    projection at the shape the base's config.json (`text_config`) gives. A Higgs adapter that
    adapts only some layers is allowed (its modules are checked, the absent ones add nothing)."""
    hidden = int(text_config['hidden_size'])
    layers = int(text_config['num_hidden_layers'])
    heads = int(text_config['num_attention_heads'])
    kv_heads = int(text_config['num_key_value_heads'])
    head_dim = int(text_config.get('head_dim') or hidden // heads)
    inter = int(text_config['intermediate_size'])
    shapes = {
        'self_attn.q_proj': (hidden, heads * head_dim),
        'self_attn.k_proj': (hidden, kv_heads * head_dim),
        'self_attn.v_proj': (hidden, kv_heads * head_dim),
        'self_attn.o_proj': (heads * head_dim, hidden),
        'mlp.gate_proj': (hidden, inter),
        'mlp.up_proj': (hidden, inter),
        'mlp.down_proj': (inter, hidden),
    }
    for module, target in adapter.targets.items():
        layer, part = check_module(module)
        if layer >= layers:
            raise AdapterError(f'{module}: the base has {layers} layers.')
        if (target['in'], target['out']) != shapes[part]:
            raise AdapterError(
                f'{module} is {(target["in"], target["out"])} (in, out); the base wants {shapes[part]}.')


def check_load_adapter(adapter_dir, voice_name: str, voice_lora_dir: Optional[str]) -> None:
    """The `adapterDir` field of a worker load message, which every Higgs engine refused until
    adapter voices existed. It is accepted ONLY as an echo of an adapter voice's own `loraDir`
    (the voice document is where the adapter is named; a load message that names another
    directory, or names one for a merged or clone voice, still has nothing to load it into)."""
    if not adapter_dir:
        return
    if not voice_lora_dir:
        raise ValueError(
            f'Higgs v3 load carried adapterDir={adapter_dir!r}, but voice {voice_name!r} is not '
            'an adapter voice (no "loraDir" in its NARRATOR_HIGGS_VOICES entry). A merged '
            'fine-tune is {"kind": "checkpoint", "checkpointDir": ...}; an adapter directory on '
            'a load message is not a checkpoint and is not accepted for one.')
    if os.path.normpath(str(adapter_dir)) != os.path.normpath(voice_lora_dir):
        raise ValueError(
            f'Higgs v3 load carried adapterDir={adapter_dir!r}, but voice {voice_name!r} names '
            f'loraDir {voice_lora_dir!r}. The voice document decides the adapter; two '
            'directories for one voice is a load nobody can vouch for.')


# ---- hot swap: what two adapters must share --------------------------------------------


def swap_refusal(loaded: Adapter, new: Adapter, capacity: int) -> Optional[str]:
    """Why `new` cannot replace `loaded` in place (the layers are already wrapped or hooked for
    `loaded`, at `capacity` rank), or None when it can. A refusal means a full reload."""
    if new.rank > capacity:
        return (f'rank {new.rank} is above the {capacity} this load reserved; '
                'a swap only takes the same rank or lower')
    if base_pin(loaded.meta) != base_pin(new.meta):
        return (f'it was trained against {base_pin(new.meta)!r} and the loaded adapter against '
                f'{base_pin(loaded.meta)!r}')
    for module, target in new.targets.items():
        have = loaded.targets.get(module)
        if have is None:
            return f'it adapts {module}, which the loaded adapter does not (no layer is wrapped there)'
        if (have['in'], have['out']) != (target['in'], target['out']):
            return f'{module} has another shape'
    return None


# ---- names on the MLX model -----------------------------------------------------------

#: mlx-audio's higgs_audio_v3 holds the Qwen3 text backbone as `backbone` (an mlx-lm
#: `Qwen3Model`: `self.backbone = Qwen3Model(...)`, model.py:48 of the Mac's tts env,
#: mlx_audio 'tts/models/higgs_audio_v3'; `sanitize` maps the checkpoint's `body.layers.` to
#: `backbone.layers.`, model.py:119-120). mlx-lm's Qwen3 keeps q/k/v/o and gate/up/down as
#: separate `nn.Linear`s (mlx_lm/models/qwen3.py:44-47, 95-97). Read on the Mac 2026-12-11.
#: A model with no such module is refused by name (mlx_lora.resolve_module).
MLX_BACKBONE_PREFIXES = ('backbone.layers.',)


def mlx_module_paths(module: str) -> list:
    """Candidate dotted paths of a canonical module on mlx-audio's model."""
    layer, part = check_module(module)
    return [f'{prefix}{layer}.{part}' for prefix in MLX_BACKBONE_PREFIXES]


# ---- converting -----------------------------------------------------------------------

_PEFT_KEEP = ('peft_type', 'r', 'lora_alpha', 'lora_dropout', 'bias', 'use_dora', 'use_rslora',
              'target_modules', 'task_type', 'base_model_name_or_path', 'peft_version')


def read_peft_config(peft_dir: str) -> dict:
    path = os.path.join(peft_dir, 'adapter_config.json')
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            config = json.load(handle)
    except (OSError, ValueError) as exc:
        raise AdapterError(f'{path} is unreadable: {exc}') from None
    if config.get('peft_type') not in (None, 'LORA'):
        raise AdapterError(f'{path}: peft_type {config.get("peft_type")!r} is not LORA.')
    rank, alpha = config.get('r'), config.get('lora_alpha')
    if not isinstance(rank, int) or rank < 1 or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise AdapterError(f'{path}: r {rank!r} / lora_alpha {alpha!r}.')
    for flag in ('use_dora', 'use_rslora'):
        if config.get(flag):
            raise AdapterError(
                f'{path}: {flag} is set. This runtime applies plain LoRA (scale alpha / r); '
                f'{flag} changes the arithmetic, so the adapter would not render as trained.')
    if config.get('bias') not in (None, 'none'):
        raise AdapterError(f'{path}: bias {config.get("bias")!r}; the adapter form takes none.')
    for key in ('rank_pattern', 'alpha_pattern', 'modules_to_save', 'trainable_token_indices'):
        if config.get(key):
            raise AdapterError(f'{path}: {key} is set; a per-module rank or a trained non-LoRA '
                               'module is not part of the format.')
    if config.get('fan_in_fan_out'):
        raise AdapterError(f'{path}: fan_in_fan_out is set (Conv1D weights); not a Qwen3 linear.')
    targets = config.get('target_modules')
    if isinstance(targets, str) or not isinstance(targets, (list, tuple)):
        raise AdapterError(f'{path}: target_modules {targets!r} is not a list of module names.')
    unknown = sorted(set(targets) - {p.split('.')[-1] for p in PROJECTIONS})
    if unknown:
        raise AdapterError(f'{path}: target_modules names {unknown}, which are not backbone projections.')
    return config


def convert(peft_dir: str, out_dir: str, *, base_pin: str, dtype: str = 'float32',
            voice: Optional[str] = None, step: Optional[int] = None, say=print) -> dict:
    """A PEFT adapter directory (adapter_config.json + adapter_model.safetensors) -> an
    adapter directory. Every tensor is mapped or the whole conversion is refused; every A has
    its B; the shapes agree with the rank; nothing is non-finite."""
    import numpy as np
    from safetensors import safe_open

    if dtype not in ('float32', 'bfloat16'):
        raise AdapterError(f'dtype {dtype!r}: float32 or bfloat16.')
    if '@' not in base_pin:
        raise AdapterError(f'base pin {base_pin!r} is not REPO@REVISION.')
    config = read_peft_config(peft_dir)
    rank, alpha = int(config['r']), float(config['lora_alpha'])
    source = os.path.join(peft_dir, 'adapter_model.safetensors')
    if not os.path.isfile(source):
        raise AdapterError(f'{source} is not there.')
    pairs: dict = {}
    tensors: dict = {}
    targets: dict = {}
    with safe_open(source, framework='np') as handle:
        for key in handle.keys():
            module, half = canonical_name(key)
            slot = pairs.setdefault(module, {})
            if half in slot:
                raise AdapterError(f'{module} has two lora_{half} tensors.')
            slot[half] = handle.get_tensor(key)
    for module in sorted(pairs, key=lambda m: (check_module(m)[0], PROJECTIONS.index(check_module(m)[1]))):
        a, b = pairs[module].get('A'), pairs[module].get('B')
        if a is None or b is None:
            raise AdapterError(f'{module} has only one of lora_A / lora_B.')
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
            raise AdapterError(
                f'{module}: A {tuple(a.shape)} and B {tuple(b.shape)} do not make a rank-{rank} pair.')
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise AdapterError(f'{module} holds a non-finite value.')
        tensors[f'{module}.lora_A'] = np.ascontiguousarray(a, dtype=np.float32)
        tensors[f'{module}.lora_B'] = np.ascontiguousarray(b, dtype=np.float32)
        targets[module] = {'in': int(a.shape[1]), 'out': int(b.shape[0])}
    if not tensors:
        raise AdapterError(f'{source} holds no LoRA tensors.')
    configured = set(config['target_modules'])
    found = {p.split('.')[-1] for m in targets for p in [check_module(m)[1]]}
    if found != configured:
        raise AdapterError(f'adapter_config.json targets {sorted(configured)}; the tensors hold {sorted(found)}.')
    os.makedirs(out_dir, exist_ok=True)
    weights = os.path.join(out_dir, WEIGHTS_FILE)
    partial = weights + '.partial'
    if dtype == 'float32':
        from safetensors.numpy import save_file
        save_file(tensors, partial, metadata={'format': 'pt'})
    else:
        import torch
        from safetensors.torch import save_file as save_torch
        save_torch({k: torch.from_numpy(v).to(torch.bfloat16).contiguous() for k, v in tensors.items()},
                   partial, metadata={'format': 'pt'})
    os.replace(partial, weights)
    meta = {
        'format': FORMAT, 'version': VERSION, 'rank': rank, 'alpha': alpha, 'scale': alpha / rank,
        'dtype': dtype, 'targets': targets,
        'bases': {'cuda-linux': base_pin, 'mlx-darwin': base_pin}, 'trained_against': 'cuda-linux',
        'voice': voice, 'step': step, 'source': os.path.basename(os.path.normpath(peft_dir)),
        'peft': {k: config[k] for k in _PEFT_KEEP if k in config},
        'sha256': sha256_file(weights),
    }
    with open(os.path.join(out_dir, META_FILE), 'w', encoding='utf-8') as handle:
        json.dump(meta, handle, indent=2)
        handle.write('\n')
    adapter = load_adapter(out_dir, check_sha=True)
    say(f'{len(targets)} modules, rank {rank}, alpha {alpha:g} (scale {adapter.scale:g}), '
        f'{dtype}, {os.path.getsize(weights) / 1e6:.1f} MB -> {out_dir}')
    return {'targets': len(targets), 'rank': rank, 'bytes': os.path.getsize(weights),
            'sha256': meta['sha256']}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='crucible_higgs.engine.higgs.lora')
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('convert')
    make.add_argument('peft')
    make.add_argument('out')
    make.add_argument('--base-pin', required=True)
    make.add_argument('--dtype', default='float32', choices=('float32', 'bfloat16'))
    make.add_argument('--voice', default=None)
    make.add_argument('--step', type=int, default=None)
    args = parser.parse_args(argv)
    result = convert(args.peft, args.out, base_pin=args.base_pin, dtype=args.dtype,
                     voice=args.voice, step=args.step,
                     say=lambda line: print(line, file=sys.stderr, flush=True))
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

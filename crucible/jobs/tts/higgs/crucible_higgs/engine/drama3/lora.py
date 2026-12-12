"""Crucible's Drama 3 LoRA adapter format, and the converter from a training run's `.pt`.

A fused voice (`mlx_fused`, the PC's overlay folder) bakes the LoRA into a full copy of the
dense and tower weights. An ADAPTER voice keeps the base weights and carries the LoRA beside
them: `adapter.safetensors` + `adapter.json` in one directory, applied at runtime by the MLX
backend (`mlx_lora`) and by the sglang env patch `sglang-omni-drama3-lora`. The engines never
read the training `.pt`.

THE FORMAT (version 1)

  adapter.json          {"format": "crucible-drama3-lora", "version": 1, "rank": r,
                         "alpha": a, "scale": a / r, "dtype": "float32" | "bfloat16",
                         "targets": {module: {"in": n, "out": m, "kind": "dense" | "experts",
                                              "experts": E (experts only)}},
                         "bases": {...}, "voice": ..., "step": ..., "sha256": <of the
                         safetensors>, "source": ...}
  adapter.safetensors   per target module, two tensors:
                          dense    `<module>.lora_A` [r, in]    `<module>.lora_B` [out, r]
                          experts  `<module>.lora_A` [E, r, in] `<module>.lora_B` [E, out, r]
  The adapted layer is   y = base(x) + scale * (x @ A^T) @ B^T      (per routed expert for
  an experts target, with the expert index the router chose for that token).

MODULE NAMES are the checkpoint's own (Hugging Face) names without `.weight`, the same names
`overlay.safetensors` carries its fused tensors under, so one name finds the module on every
backend:

  model.language_model.layers.N.linear_attn.{in_proj_qkv,in_proj_z,out_proj}
  model.language_model.layers.N.self_attn.{q,k,v,o}_proj
  audio_decoder_mtp_shared.layers.N.{eh_proj, transformer_layer.attention.{wqkv,wo},
                                     transformer_layer.feed_forward.{w1,w2,w3}}
  audio_decoder_mtp.layers.N.<the same>
  model.language_model.layers.N.mlp.experts.{gate_up_proj,down_proj}      (experts targets;
        gate_up_proj's out is 2 * moe_intermediate, the gate rows first, then the up rows)

The first deathstalker adapter (run10h_ownbed, lora-02700.pt) adapts 130 backbone and 78 tower
linears at rank 16 and NO expert; the experts form is defined for the day one does.

Importable without torch or MLX (the reader is stdlib only); `convert` imports torch.
    python -m crucible_higgs.engine.drama3.lora convert LORA.pt OUT_DIR --alpha 32
        [--voice-json voice.json] [--dtype float32|bfloat16]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from dataclasses import dataclass
from typing import Optional

FORMAT = 'crucible-drama3-lora'
VERSION = 1
WEIGHTS_FILE = 'adapter.safetensors'
META_FILE = 'adapter.json'
VOICE_FILE = 'voice.json'
DENSE, EXPERTS = 'dense', 'experts'

_BACKBONE = 'model.language_model.layers.'
_SHARED = 'audio_decoder_mtp_shared.layers.'
_RESIDUAL = 'audio_decoder_mtp.layers.'

#: A canonical module name, by what it is.
_DENSE_NAME = re.compile(
    r'^(?:model\.language_model\.layers\.\d+\.(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)'
    r'|self_attn\.[qkvo]_proj)'
    r'|audio_decoder_mtp(?:_shared)?\.layers\.\d+\.(?:eh_proj'
    r'|transformer_layer\.attention\.(?:wqkv|wo)'
    r'|transformer_layer\.feed_forward\.w[123]))$')
_EXPERT_NAME = re.compile(
    r'^model\.language_model\.layers\.\d+\.mlp\.experts\.(?:gate_up_proj|down_proj)$')

#: The training run's key names (`lora-NNNNN.pt`'s `lora` dict) -> canonical names.
_TRAIN_BACKBONE = re.compile(
    r'^backbone\.layers\.(\d+)\.((?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)'
    r'|self_attn\.[qkvo]_proj|mlp\.experts\.(?:gate_up_proj|down_proj)))\.lora\.([ab])$')
_TRAIN_TOWER = re.compile(
    r'^(shared|residual)\.(\d+)\.(eh_proj|wqkv|wo|w[123])\.lora\.([ab])$')
_TOWER_SUBPATH = {
    'eh_proj': 'eh_proj',
    'wqkv': 'transformer_layer.attention.wqkv',
    'wo': 'transformer_layer.attention.wo',
    'w1': 'transformer_layer.feed_forward.w1',
    'w2': 'transformer_layer.feed_forward.w2',
    'w3': 'transformer_layer.feed_forward.w3',
}


class AdapterError(ValueError):
    """An adapter directory or training file this module refuses, by name."""


class SwapRefused(AdapterError):
    """An adapter cannot replace the loaded one in place (rank, base, modules, a request in
    flight). Nothing changed; the caller reloads the voice instead."""


class SwapFatal(RuntimeError):
    """A swap failed after weights were replaced: the server holds no adapter's weights and
    must be restarted."""


def kind_of(module: str) -> str:
    if _DENSE_NAME.match(module):
        return DENSE
    if _EXPERT_NAME.match(module):
        return EXPERTS
    raise AdapterError(f'{module!r} is not a Drama 3 module an adapter may target.')


def canonical_name(train_key: str) -> tuple[str, str]:
    """(canonical module name, 'a' or 'b') for a training-run key."""
    found = _TRAIN_BACKBONE.match(train_key)
    if found:
        return f'{_BACKBONE}{found.group(1)}.{found.group(2)}', found.group(3)
    found = _TRAIN_TOWER.match(train_key)
    if found:
        stem = _SHARED if found.group(1) == 'shared' else _RESIDUAL
        return f'{stem}{found.group(2)}.{_TOWER_SUBPATH[found.group(3)]}', found.group(4)
    raise AdapterError(
        f'training key {train_key!r} is not one this converter knows (backbone dense, '
        'tower dense, or backbone experts); refusing rather than dropping it.')


# ---- reading --------------------------------------------------------------------------


@dataclass(frozen=True)
class Adapter:
    directory: str
    rank: int
    alpha: float
    scale: float
    dtype: str
    targets: dict          # module -> {'in', 'out', 'kind', ['experts']}
    meta: dict

    @property
    def has_experts(self) -> bool:
        return any(t['kind'] == EXPERTS for t in self.targets.values())

    @property
    def weights_path(self) -> str:
        return os.path.join(self.directory, WEIGHTS_FILE)

    def parameter_count(self) -> int:
        total = 0
        for target in self.targets.values():
            count = target.get('experts', 1)
            total += count * self.rank * (target['in'] + target['out'])
        return total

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
    shapes, pairing). `check_sha` also hashes the weights (97 MB; the installer does, the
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
        kind = kind_of(module)
        if target.get('kind') != kind:
            raise AdapterError(f'{meta_path}: {module} is {kind}, and adapter.json says {target.get("kind")!r}.')
        lead = [int(target['experts'])] if kind == EXPERTS else []
        want = {
            f'{module}.lora_A': lead + [rank, int(target['in'])],
            f'{module}.lora_B': lead + [int(target['out']), rank],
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


# ---- hot swap: what two adapters must share --------------------------------------------

#: The rank both backends reserve for an adapter that may be swapped for another: an adapter
#: of this rank or lower fits in place (the smaller one is zero-padded). 16 is the first
#: adapter's own rank, so a rank-16 adapter pays nothing for it.
SWAP_RANK_FLOOR = 16


#: `trained_against` for an adapter trained on the Mac over the MLX 4-bit build itself
#: (mlx-community/fish-audio-drama-3-4bit), not the PC's int4 checkpoint (finetuning FT-18,
#: 2026-12-12). It runs over that build as loaded, with no trained base under it, and only
#: on the Mac.
MLX_BUILD = 'mlx-4bit'


def trained_on_mlx_build(meta: dict) -> bool:
    return meta.get('trained_against') == MLX_BUILD


def base_pin(meta: dict) -> Optional[str]:
    """The base an adapter's export was trained against (`adapter.json`'s `bases`, by its
    `trained_against` machine, else the cuda-linux pin): two adapters on one pin share one
    base, which is what a swap needs. None when the adapter names none."""
    bases = meta.get('bases') or {}
    return bases.get(meta.get('trained_against') or 'cuda-linux') or bases.get('cuda-linux')


def swap_refusal(loaded: Adapter, new: Adapter, capacity: int) -> Optional[str]:
    """Why `new` cannot replace `loaded` in place (the layers are already wrapped or hooked
    for `loaded`, at `capacity` rank), or None when it can. A refusal means a full reload,
    never a partial swap."""
    if new.rank > capacity:
        return (f'rank {new.rank} is above the {capacity} this load reserved; '
                'a swap only takes the same rank or lower')
    if base_pin(loaded.meta) != base_pin(new.meta):
        return (f'it was trained against {base_pin(new.meta)!r} and the loaded adapter against '
                f'{base_pin(loaded.meta)!r}')
    if new.has_experts != loaded.has_experts:
        return 'one adapts experts and the other does not'
    for module, target in new.targets.items():
        have = loaded.targets.get(module)
        if have is None:
            return f'it adapts {module}, which the loaded adapter does not (no layer is wrapped there)'
        if (have['in'], have['out'], have['kind'], have.get('experts')) != (
                target['in'], target['out'], target['kind'], target.get('experts')):
            return f'{module} has another shape'
    return None


# ---- names on the MLX model -----------------------------------------------------------


def mlx_module_path(module: str) -> str:
    """A dense module's dotted path on mlx-audio's fish_drama3 model (as `mlx_fused`)."""
    for old, new in (('model.language_model.', 'backbone.model.'),
                     ('audio_decoder_mtp_shared.layers.', 'tower.shared_layers.'),
                     ('audio_decoder_mtp.layers.', 'tower.residual_layers.')):
        if module.startswith(old):
            return new + module[len(old):]
    raise AdapterError(f'{module} has no mlx-audio name.')


def mlx_expert_paths(module: str, inter: int) -> list:
    """An experts target as mlx-lm's SwitchGLU linears: [(dotted path, row start, row stop)]
    of the target's B rows each one takes (stop None: to the end). gate_up_proj splits into
    gate_proj (the first `inter` rows) and up_proj (the rest)."""
    base = mlx_module_path(module).rsplit('.experts.', 1)[0] + '.switch_mlp.'
    if module.endswith('gate_up_proj'):
        return [(base + 'gate_proj', 0, inter), (base + 'up_proj', inter, 2 * inter)]
    return [(base + 'down_proj', 0, None)]


# ---- converting -----------------------------------------------------------------------


def convert(lora_path: str, out_dir: str, *, alpha: float, voice_json: Optional[str] = None,
            dtype: str = 'float32', say=print) -> dict:
    """A training run's `lora-NNNNN.pt` -> an adapter directory. Every key is mapped or the
    whole conversion is refused; every A has its B; the shapes agree with the rank."""
    import torch
    from safetensors.torch import save_file

    if dtype not in ('float32', 'bfloat16'):
        raise AdapterError(f'dtype {dtype!r}: float32 or bfloat16.')
    raw = torch.load(lora_path, map_location='cpu', weights_only=False)
    if not isinstance(raw, dict) or not isinstance(raw.get('lora'), dict):
        raise AdapterError(f'{lora_path} is not a training checkpoint (no "lora" dict).')
    rank = raw.get('rank')
    if not isinstance(rank, int) or rank < 1:
        raise AdapterError(f'{lora_path}: rank {rank!r}.')
    if alpha <= 0:
        raise AdapterError('alpha must be positive.')
    pairs: dict = {}
    for key, tensor in raw['lora'].items():
        module, half = canonical_name(key)
        slot = pairs.setdefault(module, {})
        if half in slot:
            raise AdapterError(f'{module} has two {half} tensors.')
        slot[half] = tensor
    torch_dtype = torch.float32 if dtype == 'float32' else torch.bfloat16
    tensors, targets = {}, {}
    for module in sorted(pairs):
        a, b = pairs[module].get('a'), pairs[module].get('b')
        if a is None or b is None:
            raise AdapterError(f'{module} has only one of lora.a / lora.b.')
        kind = kind_of(module)
        lead = 1 if kind == EXPERTS else 0
        if a.ndim != 2 + lead or b.ndim != 2 + lead or a.shape[lead] != rank or b.shape[-1] != rank \
                or (lead and a.shape[0] != b.shape[0]):
            raise AdapterError(
                f'{module}: A {tuple(a.shape)} and B {tuple(b.shape)} do not make a rank-{rank} pair.')
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise AdapterError(f'{module} holds a non-finite value.')
        tensors[f'{module}.lora_A'] = a.detach().to(torch_dtype).contiguous()
        tensors[f'{module}.lora_B'] = b.detach().to(torch_dtype).contiguous()
        targets[module] = {'in': int(a.shape[-1]), 'out': int(b.shape[-2]), 'kind': kind}
        if lead:
            targets[module]['experts'] = int(a.shape[0])
    os.makedirs(out_dir, exist_ok=True)
    weights = os.path.join(out_dir, WEIGHTS_FILE)
    partial = weights + '.partial'
    save_file(tensors, partial, metadata={'format': 'pt'})
    os.replace(partial, weights)
    meta = {
        'format': FORMAT, 'version': VERSION, 'rank': rank, 'alpha': float(alpha),
        'scale': float(alpha) / rank, 'dtype': dtype, 'targets': targets,
        'step': raw.get('step'), 'source': os.path.basename(lora_path),
        'sha256': sha256_file(weights),
    }
    if voice_json:
        with open(voice_json, 'r', encoding='utf-8') as handle:
            document = json.load(handle)
        fused = document.get('fused') or {}
        if fused.get('rank') not in (None, rank) or fused.get('alpha') not in (None, float(alpha)):
            raise AdapterError(
                f'{voice_json} says rank {fused.get("rank")} alpha {fused.get("alpha")}; this '
                f'conversion is rank {rank} alpha {alpha}.')
        meta['voice'] = document.get('voice')
        meta['bases'] = document.get('bases')
        meta['trained_against'] = document.get('trained_against')
        shutil.copyfile(voice_json, os.path.join(out_dir, VOICE_FILE))
    with open(os.path.join(out_dir, META_FILE), 'w', encoding='utf-8') as handle:
        json.dump(meta, handle, indent=2)
        handle.write('\n')
    adapter = load_adapter(out_dir, check_sha=True)
    say(f'{len(targets)} modules, rank {rank}, alpha {alpha:g} (scale {adapter.scale:g}), '
        f'{dtype}, {os.path.getsize(weights) / 1e6:.1f} MB -> {out_dir}')
    return {'targets': len(targets), 'rank': rank, 'bytes': os.path.getsize(weights),
            'sha256': meta['sha256']}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='crucible_higgs.engine.drama3.lora')
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('convert')
    make.add_argument('lora')
    make.add_argument('out')
    make.add_argument('--alpha', type=float, required=True)
    make.add_argument('--voice-json', default=None)
    make.add_argument('--dtype', default='float32', choices=('float32', 'bfloat16'))
    args = parser.parse_args(argv)
    result = convert(args.lora, args.out, alpha=args.alpha, voice_json=args.voice_json,
                     dtype=args.dtype, say=lambda line: print(line, file=sys.stderr, flush=True))
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

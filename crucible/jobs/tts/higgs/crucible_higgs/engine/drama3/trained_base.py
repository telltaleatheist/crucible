"""The base a Drama 3 LoRA was trained against, laid under an adapter on MLX (Owen,
2026-12-10: the adapter over the Mac's own 4-bit base sounded "aggressive ... like the people
in the dialogue were angry with each other").

An adapter's LoRA was trained on the PC over `fishaudio/drama-3-int4` (GPTQ). The MLX base's
dense linears are a different 4-bit quantization of the same model, ~11.5% away from the int4
ones in weight norm (`mlx_lora.base_drift`), eight times the LoRA's own size. A fused voice
avoids that by carrying the trained weights; an adapter voice needs the trained base under it.

THE TRAINED BASE is the int4 checkpoint's own values for every linear an adapter may target,
shared by every voice trained against that pin (built once, keyed by it):

  dense   the GPTQ backbone linears (self_attn q/k/v/o, linear_attn in_proj_qkv/in_proj_z/
          out_proj): 4-bit, group 128, symmetric, no act-order. GPTQ's w = s * (q - 8) is MLX's
          affine w = scales * q + biases with scales = s and biases = -8 * s, both kept in
          fp16 (the checkpoint's own scales; -8 * s is exact in fp16). mx.dequantize gives
          the GPTQ values bit for bit (checked over all 130 modules, 2026-12-10). The
          matmul is done in fp32 against fp16 scales and the output is cast back to bf16.
  tower   the int4 checkpoint keeps the tower in bf16: copied as is.

  <dir>/trained-base.safetensors   dense: <module>.weight (uint32, MLX-packed) / .scales /
                                   .biases; tower: <module>.weight (bf16)
  <dir>/trained-base.json          {"format": "crucible-drama3-trained-base", "version": 1,
                                    "base": <pin>, "group_size": 128, "bits": 4,
                                    "dense": [...], "tower": [...]}

Built from the pinned revision by range reads (only these tensors, ~2.4 GB, not the 20 GB
checkpoint), stdlib for the fetch; the conversion needs MLX:
    python -m crucible_higgs.engine.drama3.trained_base build OUT_DIR [--pin REPO@REV]
An adapter whose `bases` names the pin (`cuda-linux`) finds it under
`<voices>/_trained_base/<key(pin)>` (`for_adapter`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import urllib.request
from typing import Callable, Optional

FORMAT = 'crucible-drama3-trained-base'
VERSION = 1
WEIGHTS_FILE = 'trained-base.safetensors'
META_FILE = 'trained-base.json'
ROOT_NAME = '_trained_base'
DEFAULT_PIN = 'fishaudio/drama-3-int4@a6f588691a13b6607cb09f9800556487ab7aa0fe'
GROUP_SIZE, BITS, ZERO = 128, 4, 8
#: Tower linears (bf16 in the int4 checkpoint), as `mlx_fused.LINEAR`'s tower names.
TOWER = re.compile(r'^audio_decoder_mtp(_shared)?\.layers\.\d+\.(eh_proj|transformer_layer\.'
                   r'(attention\.(wqkv|wo)|feed_forward\.(w1|w2|w3)))$')


def key(pin: str) -> str:
    return hashlib.sha256(pin.encode('utf-8')).hexdigest()[:12]


def for_adapter(adapter_dir: str) -> Optional[str]:
    """The trained base an installed adapter runs over: the one built for the pin its export
    was trained against (`bases[trained_against or 'cuda-linux']`), beside the adapters
    (`<voices>/_adapters/<sha>` -> `<voices>/_trained_base/<key>`); None when none is built."""
    try:
        meta = json.load(open(os.path.join(adapter_dir, 'adapter.json'), encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if meta.get('trained_against') == 'mlx-4bit':
        return None          # trained over the MLX build itself: no trained base under it
    bases = meta.get('bases') or {}
    pin = bases.get(meta.get('trained_against') or 'cuda-linux') or bases.get('cuda-linux')
    if not pin:
        return None
    root = os.path.dirname(os.path.dirname(os.path.abspath(adapter_dir.rstrip('/'))))
    found = os.path.join(root, ROOT_NAME, key(pin))
    return found if os.path.isfile(os.path.join(found, META_FILE)) else None


# ---- build ----------------------------------------------------------------------------


def _url(pin: str, name: str) -> str:
    repo, _, revision = pin.partition('@')
    return f'https://huggingface.co/{repo}/resolve/{revision or "main"}/{name}'


def _get(url: str, start: Optional[int] = None, stop: Optional[int] = None) -> bytes:
    headers = {} if start is None else {'Range': f'bytes={start}-{stop - 1}'}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600) as r:
        data = r.read()
    if start is not None and len(data) != stop - start:
        raise RuntimeError(f'{url} [{start}, {stop}) answered {len(data)} bytes')
    return data


def fetch(pin: str, say: Callable[[str], None] = print) -> dict:
    """{tensor name: (dtype, shape, bytes)} of every dense GPTQ linear and tower linear in
    the pinned int4 checkpoint, by range reads."""
    weight_map = json.loads(_get(_url(pin, 'model.safetensors.index.json')))['weight_map']
    names = []
    for name in weight_map:
        module, _, leaf = name.rpartition('.')
        if leaf in ('qweight', 'qzeros', 'scales', 'g_idx') and '.experts.' not in name \
                and module.startswith('model.language_model.'):
            names.append(name)
        elif leaf == 'weight' and TOWER.match(module):
            names.append(name)
    by_shard: dict = {}
    for name in names:
        by_shard.setdefault(weight_map[name], []).append(name)
    out = {}
    for shard, wanted in sorted(by_shard.items()):
        url = _url(pin, shard)
        (size,) = struct.unpack('<Q', _get(url, 0, 8))
        header = json.loads(_get(url, 8, 8 + size))
        for name in sorted(wanted):
            begin, end = header[name]['data_offsets']
            out[name] = (header[name]['dtype'], header[name]['shape'],
                         _get(url, 8 + size + begin, 8 + size + end))
        say(f'{shard}: {len(wanted)} tensors')
    return out


def _array(entry):
    import numpy as np
    dtype, shape, data = entry
    kinds = {'I32': np.int32, 'F16': np.float16, 'BF16': np.uint16, 'F32': np.float32}
    return np.frombuffer(data, dtype=kinds[dtype]).reshape(shape)


def _unpack(packed, axis: int):
    """GPTQ int32 words, 8 nibbles low first, unpacked along `axis` (0: rows, 1: columns)."""
    import numpy as np
    p = packed.astype(np.uint32)
    parts = np.stack([(p >> (BITS * i)) & 0xF for i in range(32 // BITS)], axis=axis + 1)
    shape = list(p.shape)
    shape[axis] *= 32 // BITS
    return parts.reshape(shape).astype(np.uint8)


def to_mlx(qweight, qzeros, scales, g_idx):
    """One GPTQ linear (qweight [in/8, out], qzeros [G, out/8], scales [G, out] fp16, g_idx)
    -> MLX (weight [out, in/8] uint32, scales [out, G] fp16, biases [out, G] fp16).
    Refuses act-order, a group other than 128, or a zero point other than 8."""
    import numpy as np
    q = _unpack(qweight, 0)                                    # [in, out]
    n_in, n_out = q.shape
    group = n_in // scales.shape[0]
    if group != GROUP_SIZE:
        raise ValueError(f'group size {group}; the trained base takes {GROUP_SIZE}.')
    if not np.array_equal(g_idx, np.arange(n_in) // group):
        raise ValueError('act-order (g_idx is not the identity): not one MLX affine group.')
    zeros = _unpack(qzeros, 1)[:, :n_out]
    if not np.all(zeros == ZERO):
        raise ValueError(f'zero points {np.unique(zeros)[:5]}; the trained base takes {ZERO}.')
    t = q.T.astype(np.uint32).reshape(n_out, -1, 32 // BITS)
    packed = np.zeros(t.shape[:2], dtype=np.uint32)
    for i in range(32 // BITS):
        packed |= t[:, :, i] << (BITS * i)
    s = scales.astype(np.float16)
    return packed, np.ascontiguousarray(s.T), np.ascontiguousarray((-ZERO * s).T)


def build(out_dir: str, pin: str = DEFAULT_PIN, say: Callable[[str], None] = print) -> str:
    import mlx.core as mx
    tensors = fetch(pin, say)
    arrays, dense, tower = {}, [], []
    modules = sorted({n.rsplit('.', 1)[0] for n in tensors})
    for module in modules:
        if f'{module}.qweight' in tensors:
            packed, scales, biases = to_mlx(*(_array(tensors[f'{module}.{leaf}']) for leaf in
                                              ('qweight', 'qzeros', 'scales', 'g_idx')))
            arrays[f'{module}.weight'] = mx.array(packed)
            arrays[f'{module}.scales'] = mx.array(scales)
            arrays[f'{module}.biases'] = mx.array(biases)
            dense.append(module)
        else:
            entry = tensors[f'{module}.weight']
            if entry[0] != 'BF16':
                raise ValueError(f'{module} is {entry[0]} in the int4 checkpoint, not bf16.')
            arrays[f'{module}.weight'] = mx.array(_array(entry)).view(mx.bfloat16)
            tower.append(module)
    os.makedirs(out_dir, exist_ok=True)
    mx.save_safetensors(os.path.join(out_dir, WEIGHTS_FILE), arrays)
    meta = {'format': FORMAT, 'version': VERSION, 'base': pin, 'group_size': GROUP_SIZE,
            'bits': BITS, 'scales_dtype': 'float16', 'dense': dense, 'tower': tower}
    with open(os.path.join(out_dir, META_FILE), 'w', encoding='utf-8') as handle:
        json.dump(meta, handle, indent=1)
    say(f'trained base {pin}: {len(dense)} dense (4-bit) + {len(tower)} tower (bf16) -> {out_dir}')
    return out_dir


# ---- apply on MLX ---------------------------------------------------------------------


_EXACT = None


def _exact_class():
    """A QuantizedLinear whose fp16 scales make the matmul fp32; its output goes back to the
    input's dtype so the rest of the model runs as before."""
    global _EXACT
    if _EXACT is None:
        import mlx.core as mx
        import mlx.nn as nn

        class ExactQuantizedLinear(nn.QuantizedLinear):
            def __call__(self, x):
                y = mx.quantized_matmul(x, self['weight'], scales=self['scales'],
                                        biases=self['biases'], transpose=True,
                                        group_size=self.group_size, bits=self.bits)
                return y.astype(x.dtype)
        _EXACT = ExactQuantizedLinear
    return _EXACT


def apply(model, base_dir: str, log: Callable[[str], None] = None) -> int:
    """Replace each of the trained base's modules on `model` (before an adapter wraps them)."""
    import mlx.core as mx
    import mlx.nn as nn
    from .lora import mlx_module_path
    from .mlx_fused import _resolve

    meta = json.load(open(os.path.join(base_dir, META_FILE), encoding='utf-8'))
    if meta.get('format') != FORMAT or meta.get('version') != VERSION:
        raise ValueError(f'{base_dir} is not a {FORMAT} v{VERSION}.')
    tensors = mx.load(os.path.join(base_dir, WEIGHTS_FILE))
    exact = _exact_class()
    group, bits = int(meta['group_size']), int(meta['bits'])
    plans = []
    for module in meta['dense']:
        parent, key_, old = _resolve(model, mlx_module_path(module))
        weight = tensors[f'{module}.weight']
        n_out, n_in = weight.shape[0], weight.shape[1] * 32 // bits
        old_in = old.weight.shape[1] * 32 // old.bits if isinstance(old, nn.QuantizedLinear) \
            else old.weight.shape[1]
        if (old.weight.shape[0], old_in) != (n_out, n_in):
            raise ValueError(f'trained base {module} is {(n_out, n_in)}; the model\'s is '
                             f'{(old.weight.shape[0], old_in)}.')
        linear = exact(n_in, n_out, bias=False, group_size=group, bits=bits)
        linear.weight, linear.scales = weight, tensors[f'{module}.scales']
        linear.biases = tensors[f'{module}.biases']
        plans.append((parent, key_, linear))
    for module in meta['tower']:
        parent, key_, old = _resolve(model, mlx_module_path(module))
        weight = tensors[f'{module}.weight']
        linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        linear.weight = weight
        plans.append((parent, key_, linear))
    for parent, key_, linear in plans:
        if isinstance(key_, int):
            parent[key_] = linear
        else:
            setattr(parent, key_, linear)
    if log:
        log(f'trained base {meta["base"]}: {len(meta["dense"])} dense (4-bit, exact) + '
            f'{len(meta["tower"])} tower (bf16) linears')
    return len(plans)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='crucible_higgs.engine.drama3.trained_base')
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('out')
    b.add_argument('--pin', default=DEFAULT_PIN)
    args = parser.parse_args(argv)
    build(args.out, args.pin)
    return 0


if __name__ == '__main__':
    sys.exit(main())

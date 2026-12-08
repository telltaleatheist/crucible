"""A fused Drama 3 fine-tune's per-voice GGUF, built from the pinned base on this machine.

The fine-tune format (finetuning + Owen, CRU-54): a FUSED export is the base model's own
tensors that training changed, under their HF checkpoint names, in `overlay.safetensors`
(bf16), with `voice.json` beside it. On the Mac the voice's GGUF is the pinned base GGUF
copied with those tensors swapped in BY NAME under the `model_weights/` prefix, stored F16
(Owen: 16-bit). Nothing is re-derived from the Mac's own backbone, and every tensor the
overlay does not name is copied byte for byte.

The GGUF is audio.cpp's: tensors may be stored anonymously (`_audiocpp.<i>`), and the i-th
entry of the `audiocpp.tensor_names` array is the i-th tensor's logical name. A tensor's GGUF
dims are ggml's (fastest first), so a torch `[out, in]` matrix is `[in, out]` there and its
row-major bytes are already in ggml's layout.

Runs in the tts env (numpy), streaming one tensor at a time:
    python -m crucible_higgs.engine.drama3.fused build --base B.gguf --overlay O.safetensors
        --out OUT.gguf
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

GGUF_MAGIC = b'GGUF'
TYPE_F32, TYPE_F16, TYPE_Q8_0, TYPE_Q4_K, TYPE_BF16 = 0, 1, 8, 12, 30
#: (elements per block, bytes per block) for the types a Drama 3 GGUF carries.
BLOCKS = {TYPE_F32: (1, 4), TYPE_F16: (1, 2), TYPE_BF16: (1, 2), TYPE_Q8_0: (32, 34),
          TYPE_Q4_K: (256, 144), 14: (256, 210), 11: (256, 110), 10: (256, 84), 13: (256, 176)}
DEFAULT_ALIGNMENT = 32
PREFIX = 'model_weights/'
F16_MAX = 65504.0
CHUNK_ELEMENTS = 1 << 24

_SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q',
           12: 'd'}


class FusedError(RuntimeError):
    pass


def _read(handle, fmt):
    size = struct.calcsize('<' + fmt)
    return struct.unpack('<' + fmt, handle.read(size))[0]


def _read_string(handle):
    return handle.read(_read(handle, 'Q')).decode('utf-8')


def _read_value(handle, kind):
    if kind in _SCALAR:
        return _read(handle, _SCALAR[kind])
    if kind == 8:
        return _read_string(handle)
    if kind == 9:
        inner = _read(handle, 'I')
        count = _read(handle, 'Q')
        if inner in _SCALAR:
            fmt = _SCALAR[inner]
            raw = handle.read(struct.calcsize('<' + fmt) * count)
            return list(struct.unpack(f'<{count}{fmt}', raw))
        return [_read_value(handle, inner) for _ in range(count)]
    raise FusedError(f'GGUF value type {kind} is not one this reader knows')


class Gguf:
    """A GGUF's header: its KV block (kept as raw bytes, copied verbatim), the KVs this module
    reads, and its tensor infos with their logical names."""

    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as handle:
            if handle.read(4) != GGUF_MAGIC:
                raise FusedError(f'{path} is not a GGUF')
            self.version = _read(handle, 'I')
            count = _read(handle, 'Q')
            kv_count = _read(handle, 'Q')
            kv_start = handle.tell()
            self.kv = {}
            for _ in range(kv_count):
                key = _read_string(handle)
                kind = _read(handle, 'I')
                value = _read_value(handle, kind)
                if key in ('general.alignment', 'audiocpp.tensor_names'):
                    self.kv[key] = value
            kv_end = handle.tell()
            handle.seek(kv_start)
            self.kv_bytes = handle.read(kv_end - kv_start)
            self.kv_count = kv_count
            self.tensors = []
            for _ in range(count):
                name = _read_string(handle)
                dims = [_read(handle, 'Q') for _ in range(_read(handle, 'I'))]
                kind = _read(handle, 'I')
                offset = _read(handle, 'Q')
                self.tensors.append({'name': name, 'dims': dims, 'type': kind, 'offset': offset})
            self.alignment = int(self.kv.get('general.alignment') or DEFAULT_ALIGNMENT)
            self.data_start = _align(handle.tell(), self.alignment)
        names = self.kv.get('audiocpp.tensor_names') or []
        for index, info in enumerate(self.tensors):
            logical = info['name']
            if logical.startswith('_audiocpp.'):
                if index >= len(names):
                    raise FusedError(f'{path}: {logical} has no entry in audiocpp.tensor_names')
                logical = names[index]
            info['logical'] = logical
            info['bytes'] = tensor_bytes(info['type'], info['dims'], logical)

    def by_logical(self):
        return {info['logical']: index for index, info in enumerate(self.tensors)}


def _align(value, alignment):
    return value + (-value % alignment)


def tensor_bytes(kind, dims, name='tensor'):
    if kind not in BLOCKS:
        raise FusedError(f'{name}: GGUF type {kind} is not one this builder can size')
    elements = 1
    for dim in dims:
        elements *= int(dim)
    per_block, block_bytes = BLOCKS[kind]
    if elements % per_block:
        raise FusedError(f'{name}: {elements} elements is not whole blocks of {per_block}')
    return elements // per_block * block_bytes


def read_overlay(path):
    """safetensors header -> {name: (dtype, shape, start, end)}, offsets absolute in the file."""
    with open(path, 'rb') as handle:
        length = _read(handle, 'Q')
        header = json.loads(handle.read(length))
    base = 8 + length
    found = {}
    for name, entry in header.items():
        if name == '__metadata__':
            continue
        start, end = entry['data_offsets']
        found[name] = (entry['dtype'], list(entry['shape']), base + start, base + end)
    return found


def plan(base: Gguf, overlay: dict):
    """Which base tensor each overlay tensor replaces, checked: every name is in the base, is
    bf16, and has the base tensor's shape (torch [out, in] against ggml [in, out])."""
    index = base.by_logical()
    replaced = {}
    for name, (dtype, shape, start, end) in sorted(overlay.items()):
        logical = PREFIX + name
        if logical not in index:
            raise FusedError(f'overlay tensor {name} is not in the base GGUF as {logical}')
        if dtype != 'BF16':
            raise FusedError(f'overlay tensor {name} is {dtype}; a fused export is bf16')
        info = base.tensors[index[logical]]
        if list(reversed(shape)) != [int(d) for d in info['dims']]:
            raise FusedError(
                f'overlay tensor {name} is {shape} and the base holds {info["dims"]} (ggml order); '
                'the layouts disagree')
        if end - start != 2 * int(np.prod(shape)):
            raise FusedError(f'overlay tensor {name}: {end - start} bytes for shape {shape}')
        replaced[index[logical]] = (name, start, end)
    return replaced


def _bf16_to_f16(raw: bytes, name: str) -> bytes:
    halves = np.frombuffer(raw, dtype=np.uint16)
    values = (halves.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(values).all():
        raise FusedError(f'overlay tensor {name} holds a non-finite value')
    if np.abs(values).max(initial=0.0) > F16_MAX:
        raise FusedError(f'overlay tensor {name} holds a value beyond f16 range ({F16_MAX})')
    return values.astype(np.float16).tobytes()


def _write_string(handle, value):
    raw = value.encode('utf-8')
    handle.write(struct.pack('<Q', len(raw)))
    handle.write(raw)


def build(base_path, overlay_path, out_path, say=print):
    """Write the fused GGUF to `out_path` (through a `.partial` and a rename)."""
    base = Gguf(base_path)
    overlay = read_overlay(overlay_path)
    replaced = plan(base, overlay)
    say(f'{len(replaced)} of {len(base.tensors)} tensors replaced at F16 from {overlay_path}')
    infos = []
    offset = 0
    for index, info in enumerate(base.tensors):
        kind = TYPE_F16 if index in replaced else info['type']
        size = tensor_bytes(kind, info['dims'], info['logical'])
        infos.append((info, kind, offset, size))
        offset = _align(offset + size, base.alignment)
    partial = out_path + '.partial'
    with open(base_path, 'rb') as source, open(overlay_path, 'rb') as extra, \
            open(partial, 'wb') as out:
        out.write(GGUF_MAGIC)
        out.write(struct.pack('<IQQ', base.version, len(base.tensors), base.kv_count))
        out.write(base.kv_bytes)
        for info, kind, start, _size in infos:
            _write_string(out, info['name'])
            out.write(struct.pack('<I', len(info['dims'])))
            for dim in info['dims']:
                out.write(struct.pack('<Q', dim))
            out.write(struct.pack('<IQ', kind, start))
        out.write(b'\0' * (-out.tell() % base.alignment))
        data_start = out.tell()
        for index, (info, kind, start, size) in enumerate(infos):
            out.write(b'\0' * (data_start + start - out.tell()))
            if index in replaced:
                name, begin, end = replaced[index]
                extra.seek(begin)
                remaining = end - begin
                while remaining:
                    take = min(remaining, CHUNK_ELEMENTS * 2)
                    out.write(_bf16_to_f16(extra.read(take), name))
                    remaining -= take
            else:
                source.seek(base.data_start + info['offset'])
                remaining = size
                while remaining:
                    block = source.read(min(remaining, 64 << 20))
                    if not block:
                        raise FusedError(f'{base_path} ends inside {info["logical"]}')
                    out.write(block)
                    remaining -= len(block)
        out.flush()
        os.fsync(out.fileno())
    check = Gguf(partial)
    if len(check.tensors) != len(base.tensors):
        raise FusedError('the written GGUF does not read back')
    for index in replaced:
        if check.tensors[index]['type'] != TYPE_F16:
            raise FusedError(f'{check.tensors[index]["logical"]} did not land as F16')
    os.replace(partial, out_path)
    return {'replaced': len(replaced), 'tensors': len(base.tensors),
            'bytes': os.path.getsize(out_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog='crucible_higgs.engine.drama3.fused')
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('build')
    make.add_argument('--base', required=True)
    make.add_argument('--overlay', required=True)
    make.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    result = build(args.base, args.overlay, args.out,
                   say=lambda line: print(line, file=sys.stderr, flush=True))
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

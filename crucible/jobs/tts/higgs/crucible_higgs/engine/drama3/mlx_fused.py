"""A fused Drama 3 fine-tune laid over the mlx-audio base weights (CRU-60).

The finetuning session's export (`release_<voice>_<ckpt>_bf16/`) carries
`overlay.safetensors`: every dense and tower linear the LoRA touched, merged, in bf16,
under Hugging Face names (208 tensors for deathstalker-drama3: 130 backbone attention
projections, 78 tower projections). Everything else - experts, norms, embeddings, the
heads, the codec - is the base's.

The mapping is mlx-audio's own converter's (`fish_drama3/convert.py`), and the overlay
holds only linear weights, which that converter copies without any transform:

  model.language_model.X           -> backbone.model.X
  audio_decoder_mtp_shared.layers. -> tower.shared_layers.
  audio_decoder_mtp.layers.        -> tower.residual_layers.

(The converter's two transforms - norm gammas stored as fp32 1 + w, and conv1d
swapped - apply to tensors an overlay does not carry; a norm or conv in an overlay is
refused rather than guessed at.)

Each matched module is REPLACED: the base's 8-bit `QuantizedLinear` becomes a bf16
`nn.Linear` holding the fine-tune's weight (`bits=None`, the default: what the fine-tune
was trained to), or is re-quantized to 8-bit with the base's group size (`bits=8`) when
memory demands. bf16 costs ~2.1 GB over the 8-bit base for deathstalker-drama3.
"""
from __future__ import annotations

import os
import re
from typing import Callable, Optional

OVERLAY_FILE = 'overlay.safetensors'
PREFIXES = (
    ('model.language_model.', 'backbone.model.'),
    ('audio_decoder_mtp_shared.layers.', 'tower.shared_layers.'),
    ('audio_decoder_mtp.layers.', 'tower.residual_layers.'),
)
#: What an overlay may carry: linear weights only.
LINEAR = re.compile(
    r'(self_attn\.[qkvo]_proj|linear_attn\.in_proj_(qkv|z|a|b)|linear_attn\.out_proj'
    r'|shared_expert\.(gate|up|down)_proj|wqkv|wo|w1|w2|w3|eh_proj)\.weight$')


def mlx_name(hf_name: str) -> str:
    """An overlay tensor's name in the mlx-audio model; ValueError for anything else."""
    for old, new in PREFIXES:
        if hf_name.startswith(old):
            out = new + hf_name[len(old):]
            if not LINEAR.search(out):
                raise ValueError(
                    f'overlay tensor {hf_name} is not a linear weight; the MLX overlay '
                    'path maps linear weights only.')
            return out
    raise ValueError(f'overlay tensor {hf_name} has no mlx-audio name.')


def _resolve(model, dotted: str):
    """(parent module, attribute or index, module) for a dotted module path."""
    parent, key = None, None
    node = model
    for part in dotted.split('.'):
        parent = node
        if isinstance(node, (list, tuple)):
            key = int(part)
            node = node[key]
        else:
            key = part
            node = getattr(node, part)
    return parent, key, node


def apply_overlay(model, overlay_dir: str, bits: Optional[int] = None,
                  log: Callable[[str], None] = None, scope: str = 'all') -> int:
    """Swap every overlay tensor into `model`; returns how many modules were replaced.

    `scope` (CRU-67): which overlay linears `bits` re-quantizes: 'all', or 'backbone' to
    keep the tower (the codebook heads, the fine acoustic detail) at bf16."""
    if scope not in ('all', 'backbone'):
        raise ValueError(f'overlay scope {scope!r}: all or backbone.')
    import mlx.core as mx
    import mlx.nn as nn

    path = os.path.join(overlay_dir, OVERLAY_FILE)
    if not os.path.isfile(path):
        raise ValueError(f'no {OVERLAY_FILE} in {overlay_dir}.')
    tensors = mx.load(path)
    replaced = 0
    for hf_name in sorted(tensors):
        value = tensors[hf_name]
        dotted = mlx_name(hf_name)[:-len('.weight')]
        parent, key, module = _resolve(model, dotted)
        if isinstance(module, nn.QuantizedLinear):
            out_dims = module.weight.shape[0]
            in_dims = module.weight.shape[1] * 32 // module.bits
            group = module.group_size
        elif isinstance(module, nn.Linear):
            out_dims, in_dims = module.weight.shape
            group = 64
        else:
            raise ValueError(f'{dotted} is a {type(module).__name__}, not a linear layer.')
        if 'bias' in module:
            raise ValueError(f'{dotted} has a bias; the overlay carries weights only.')
        if tuple(value.shape) != (out_dims, in_dims):
            raise ValueError(
                f'overlay {hf_name} is {tuple(value.shape)}; {dotted} is {(out_dims, in_dims)}.')
        linear = nn.Linear(in_dims, out_dims, bias=False)
        linear.weight = value.astype(mx.bfloat16)
        if bits and not (scope == 'backbone' and dotted.startswith('tower.')):
            linear = nn.QuantizedLinear.from_linear(linear, group_size=group, bits=int(bits))
        if isinstance(key, int):
            parent[key] = linear
        else:
            setattr(parent, key, linear)
        replaced += 1
    if log:
        log(f'fine-tune overlay {overlay_dir}: {replaced} linears replaced '
            f'({"bf16" if not bits else f"{bits}-bit"}'
            f'{", tower bf16" if bits and scope == "backbone" else ""})')
    return replaced

"""A Drama 3 LoRA adapter laid over the mlx-audio base weights at runtime (the opt-in
alternative to `mlx_fused`'s overlay; see `lora` for the format).

Each targeted linear becomes a wrapper around the base module (the 8-bit `QuantizedLinear`,
or the tower's bf16 `Linear`):

    y = base(x) + (x @ A^T) @ (scale * B)^T            A, scale * B kept in bf16

so the base weights are never touched and the adapter costs two thin matmuls per layer.
`scale = alpha / rank` is folded into B once at load (in float32, before the bf16 cast); with
alpha 32 and rank 16 it is 2.0, a power of two, so the fold is exact.

Experts (not in the first adapter; the form is here for the day one has them): an `experts`
target wraps mlx-lm's `SwitchGLU` linears (`QuantizedSwitchLinear` / `SwitchLinear`), and the
low-rank path is gathered with the SAME expert indices the router gave the base:

    y = base(x, idx) + gather_mm(gather_mm(x, A^T, rhs_indices=idx), (scale*B)^T, rhs_indices=idx)

so a token pays the adapter only for the experts it was routed to. `gate_up_proj`'s B rows
split into the gate_proj and up_proj wrappers.

THE BASE IS NOT THE FUSED VOICE'S BASE. A fused voice's overlay holds the weights the LoRA was
trained against (the int4 GPTQ checkpoint's dense weights, dequantized, plus the LoRA); this
runs the LoRA over the MLX base's own dense weights (8-bit). The two differ by the difference
between those two quantizations of the same model, not by the LoRA. `base_drift` measures it
module by module against the overlay, so a live check can say how big it is.

Every wrapper is an `nn.Module` holding its arrays as parameters, so `mx.eval(model.
parameters())` evaluates them, and the batcher (`mlx_batch`), which calls the model's modules,
and its prefill / decode threads need no change: the arrays are read-only.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

from . import lora as fmt
from .mlx_fused import _resolve

_CLASSES = None


def _classes():
    """(LoraLinear, LoraSwitchLinear), built on first use so this module imports without MLX."""
    global _CLASSES
    if _CLASSES is not None:
        return _CLASSES
    import mlx.core as mx
    import mlx.nn as nn

    class LoraLinear(nn.Module):
        def __init__(self, base, lora_a, lora_b, scale: float):
            super().__init__()
            self.base = base
            self.lora_a = lora_a          # [r, in]   bf16
            self.lora_b = lora_b          # [out, r]  bf16, scale folded in
            self.scale = float(scale)

        def __call__(self, x):
            y = self.base(x)
            low = (x @ self.lora_a.T) @ self.lora_b.T
            return y + low.astype(y.dtype)

    class LoraSwitchLinear(nn.Module):
        def __init__(self, base, lora_a, lora_b, scale: float):
            super().__init__()
            self.base = base
            self.lora_a = lora_a          # [E, r, in]   bf16
            self.lora_b = lora_b          # [E, out, r]  bf16, scale folded in
            self.scale = float(scale)

        def __call__(self, x, indices, sorted_indices=False):
            y = self.base(x, indices, sorted_indices=sorted_indices)
            low = mx.gather_mm(x, self.lora_a.swapaxes(-1, -2), rhs_indices=indices,
                               sorted_indices=sorted_indices)
            low = mx.gather_mm(low, self.lora_b.swapaxes(-1, -2), rhs_indices=indices,
                               sorted_indices=sorted_indices)
            return y + low.astype(y.dtype)

    _CLASSES = (LoraLinear, LoraSwitchLinear)
    return _CLASSES


def _dims(module):
    """(in, out) of a base linear: QuantizedLinear packs its input (32 // bits per word)."""
    import mlx.nn as nn
    if isinstance(module, nn.QuantizedLinear):
        return module.weight.shape[1] * 32 // module.bits, module.weight.shape[0]
    if isinstance(module, nn.Linear):
        return module.weight.shape[1], module.weight.shape[0]
    raise ValueError(f'{type(module).__name__} is not a linear layer.')


def _put(parent, key, value) -> None:
    if isinstance(key, int):
        parent[key] = value
    else:
        setattr(parent, key, value)


def apply_adapter(model, adapter_dir: str, log: Callable[[str], None] = None) -> dict:
    """Wrap every module the adapter targets; returns {'modules', 'experts', 'bytes'}.
    Refuses (by name, before changing anything) a module the model does not have, one of
    another shape, or one that already carries an adapter."""
    import mlx.core as mx

    adapter = fmt.load_adapter(adapter_dir)
    lora_linear, lora_switch = _classes()
    tensors = mx.load(adapter.weights_path)
    plans = []                                   # (parent, key, wrapper) built, then applied
    wrapped = experts = 0
    total = 0
    for module, target in sorted(adapter.targets.items()):
        a = tensors[f'{module}.lora_A']
        b = tensors[f'{module}.lora_B']
        # Fold the scale in float32, then keep both factors in bf16.
        b = (b.astype(mx.float32) * adapter.scale).astype(mx.bfloat16)
        a = a.astype(mx.bfloat16)
        if target['kind'] == fmt.DENSE:
            dotted = fmt.mlx_module_path(module)
            parent, key, base = _resolve(model, dotted)
            if isinstance(base, lora_linear):
                raise ValueError(f'{dotted} already carries an adapter.')
            if 'bias' in base:
                raise ValueError(f'{dotted} has a bias; the adapter form takes none.')
            n_in, n_out = _dims(base)
            if (n_in, n_out) != (target['in'], target['out']):
                raise ValueError(
                    f'adapter {module} is {(target["in"], target["out"])}; {dotted} is {(n_in, n_out)}.')
            plans.append((parent, key, lora_linear(base, a, b, adapter.scale)))
            wrapped += 1
        else:
            inter = target['out'] // 2 if module.endswith('gate_up_proj') else None
            for dotted, start, stop in fmt.mlx_expert_paths(module, inter or 0):
                parent, key, base = _resolve(model, dotted)
                if isinstance(base, lora_switch):
                    raise ValueError(f'{dotted} already carries an adapter.')
                if (base.input_dims, base.num_experts) != (target['in'], target['experts']):
                    raise ValueError(
                        f'adapter {module} is {target["experts"]} experts of {target["in"]} inputs; '
                        f'{dotted} is {base.num_experts} of {base.input_dims}.')
                rows = b[:, start:stop, :]
                if rows.shape[1] != base.output_dims:
                    raise ValueError(
                        f'adapter {module} gives {dotted} {rows.shape[1]} rows; it has {base.output_dims}.')
                plans.append((parent, key, lora_switch(base, a, rows, adapter.scale)))
                experts += 1
        total += a.size * 2 + b.size * 2
    for parent, key, wrapper in plans:
        _put(parent, key, wrapper)
    result = {'modules': wrapped, 'experts': experts, 'bytes': int(total)}
    if log:
        name = os.path.basename(adapter_dir.rstrip('/' + os.sep))
        extra = f' + {experts} expert linears' if experts else ''
        log(f'LoRA adapter {name}: {wrapped} linears{extra} wrapped at rank {adapter.rank}, '
            f'scale {adapter.scale:g}, {total / 2 ** 20:.0f} MiB bf16')
    return result


def base_drift(model_dense_weight: Callable[[str], Optional[object]], overlay_path: str,
               adapter_dir: str) -> dict:
    """How far the MLX base's dense weights are from the weights the LoRA was fused onto, per
    module: || (overlay - scale * B @ A) - W_mlx || / || W_mlx ||, for a live check that has
    both files on one machine. `model_dense_weight(module)` returns the MLX base's dequantized
    [out, in] weight for a canonical module name (or None to skip it). Not part of a render."""
    import mlx.core as mx

    adapter = fmt.load_adapter(adapter_dir)
    adapters = mx.load(adapter.weights_path)
    overlay = mx.load(overlay_path)
    drift = {}
    for module, target in adapter.targets.items():
        if target['kind'] != fmt.DENSE or f'{module}.weight' not in overlay:
            continue
        base = model_dense_weight(module)
        if base is None:
            continue
        a = adapters[f'{module}.lora_A'].astype(mx.float32)
        b = adapters[f'{module}.lora_B'].astype(mx.float32)
        trained = overlay[f'{module}.weight'].astype(mx.float32) - adapter.scale * (b @ a)
        base = base.astype(mx.float32)
        drift[module] = float(mx.linalg.norm(trained - base) / mx.linalg.norm(base))
    return drift

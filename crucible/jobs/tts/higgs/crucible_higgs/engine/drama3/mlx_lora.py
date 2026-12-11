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


SwapRefused = fmt.SwapRefused     # the adapter cannot replace the loaded one in place


def pad_rank(a, b, rank: int, xp):
    """A [.., r, in] and B [.., out, r] zero-padded to `rank`: the extra rows of A and
    columns of B are zero, so the low-rank product is exactly the same (the matmul adds
    nothing for them). `xp` is mlx.core or numpy."""
    have = a.shape[-2]
    if have == rank:
        return a, b
    if have > rank:
        raise SwapRefused(f'rank {have} does not fit a rank-{rank} wrapper')
    a_pad = xp.zeros(tuple(a.shape[:-2]) + (rank - have, a.shape[-1]), dtype=a.dtype)
    b_pad = xp.zeros(tuple(b.shape[:-1]) + (rank - have,), dtype=b.dtype)
    return xp.concatenate([a, a_pad], axis=-2), xp.concatenate([b, b_pad], axis=-1)


def _factors(tensors, module: str, adapter, rank: int, xp):
    """(A, scale * B) of one adapter module as bf16, padded to `rank`. The scale is folded
    in float32 before the cast."""
    a = tensors[f'{module}.lora_A']
    b = tensors[f'{module}.lora_B']
    b = (b.astype(xp.float32) * adapter.scale).astype(xp.bfloat16)
    a = a.astype(xp.bfloat16)
    return pad_rank(a, b, rank, xp)


def apply_adapter(model, adapter_dir: str, log: Callable[[str], None] = None,
                  capacity: int = 0) -> dict:
    """Wrap every module the adapter targets; returns {'modules', 'experts', 'bytes',
    'rank', 'adapter', 'wrappers'}. Refuses (by name, before changing anything) a module the
    model does not have, one of another shape, or one that already carries an adapter.

    `capacity` (0: the adapter's own rank) is the rank the wrappers are built at: an adapter
    of a lower rank is zero-padded up to it, so `swap_adapter` can put another one in place
    without touching the model. `wrappers` is the registry the swap works from:
    {module: [(wrapper, row start, row stop)]}."""
    import mlx.core as mx

    adapter = fmt.load_adapter(adapter_dir)
    lora_linear, lora_switch = _classes()
    tensors = mx.load(adapter.weights_path)
    rank = max(int(capacity or 0), adapter.rank)
    plans = []                                   # (parent, key, wrapper) built, then applied
    registry: dict = {}
    wrapped = experts = 0
    total = 0
    for module, target in sorted(adapter.targets.items()):
        a, b = _factors(tensors, module, adapter, rank, mx)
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
            wrapper = lora_linear(base, a, b, adapter.scale)
            plans.append((parent, key, wrapper))
            registry[module] = [(wrapper, None, None)]
            wrapped += 1
        else:
            inter = target['out'] // 2 if module.endswith('gate_up_proj') else None
            registry[module] = []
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
                wrapper = lora_switch(base, a, rows, adapter.scale)
                plans.append((parent, key, wrapper))
                registry[module].append((wrapper, start, stop))
                experts += 1
        total += a.size * 2 + b.size * 2
    for parent, key, wrapper in plans:
        _put(parent, key, wrapper)
    # `frame` is the adapter whose modules were wrapped: what any later adapter must fit,
    # however many swaps (and which adapter is loaded now, `adapter`) have happened since.
    result = {'modules': wrapped, 'experts': experts, 'bytes': int(total), 'rank': rank,
              'adapter': adapter, 'frame': adapter, 'wrappers': registry}
    if log:
        name = os.path.basename(adapter_dir.rstrip('/' + os.sep))
        extra = f' + {experts} expert linears' if experts else ''
        pad = f' (padded to {rank})' if rank != adapter.rank else ''
        log(f'LoRA adapter {name}: {wrapped} linears{extra} wrapped at rank {adapter.rank}{pad}, '
            f'scale {adapter.scale:g}, {total / 2 ** 20:.0f} MiB bf16')
    return result


def swap_adapter(state: dict, adapter_dir: str, log: Callable[[str], None] = None,
                 xp=None, load: Callable = None) -> dict:
    """Put the adapter in `adapter_dir` in place of the loaded one, by replacing each wrapper's
    A and B arrays (`state` is `apply_adapter`'s result). The base weights, the wrappers and the
    model are untouched, so nothing reloads. A lower rank is zero-padded to the wrappers' rank;
    a higher one, another base, or a module no wrapper exists for is refused (`SwapRefused`),
    and nothing has changed when it is. A wrapper the new adapter does not target is zeroed
    (it adds nothing). Every new array is built before any is assigned. The caller swaps
    between requests only (the MLX thread, no row in flight).

    `xp` and `load` are mlx.core and `mlx.core.load` unless given (the tests give numpy's)."""
    if xp is None:
        import mlx.core as xp
    if load is None:
        load = xp.load
    new = fmt.load_adapter(adapter_dir)
    why = fmt.swap_refusal(state['frame'], new, state['rank'])
    if why:
        raise SwapRefused(f'{os.path.basename(adapter_dir.rstrip("/" + os.sep))}: {why}')
    tensors = load(new.weights_path)
    rank = state['rank']
    plan = []
    for module, entries in state['wrappers'].items():
        a = b = None
        if module in new.targets:
            a, b = _factors(tensors, module, new, rank, xp)
        for wrapper, start, stop in entries:
            if a is None:
                na = xp.zeros(tuple(wrapper.lora_a.shape), dtype=wrapper.lora_a.dtype)
                nb = xp.zeros(tuple(wrapper.lora_b.shape), dtype=wrapper.lora_b.dtype)
            else:
                na, nb = a, (b if start is None else b[:, start:stop, :])
            if tuple(na.shape) != tuple(wrapper.lora_a.shape) \
                    or tuple(nb.shape) != tuple(wrapper.lora_b.shape):
                raise SwapRefused(
                    f'{module}: the new factors are {tuple(na.shape)} / {tuple(nb.shape)}, the '
                    f'wrapper holds {tuple(wrapper.lora_a.shape)} / {tuple(wrapper.lora_b.shape)}')
            plan.append((wrapper, na, nb))
    for wrapper, na, nb in plan:
        wrapper.lora_a, wrapper.lora_b = na, nb
        wrapper.scale = new.scale
    state['adapter'] = new
    if log:
        log(f'LoRA adapter swapped in place: {os.path.basename(adapter_dir.rstrip("/" + os.sep))} '
            f'(rank {new.rank} in rank-{rank} wrappers, {len(plan)} wrappers replaced)')
    return {'rank': new.rank, 'capacity': rank, 'wrappers': len(plan)}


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

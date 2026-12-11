"""A Higgs v3 LoRA adapter laid over the mlx-audio base weights at runtime (the Mac's adapter voice).

Each targeted linear of the Qwen3 text backbone becomes a wrapper around the base module:

    y = base(x) + (x @ A^T) @ (scale * B)^T            A, scale * B kept in bf16

so the base weights are never touched and the adapter costs two thin matmuls per linear. Higgs
is dense (no experts), and mlx-audio loads the HF checkpoint's bf16 weights directly, so the
base here IS the base the LoRA was trained against; nothing is re-quantized. `scale = alpha /
rank` is folded into B once at load (in float32, before the bf16 cast); with alpha 64 and rank
32 it is 2.0, a power of two, so the fold is exact.

NAMES. The backbone's linears are NOT fused in mlx-audio the way sglang fuses them (mlx-lm's
Qwen3 keeps q_proj / k_proj / v_proj / o_proj / gate_proj / up_proj / down_proj as separate
`Linear`s), so each adapter module wraps exactly one linear and B needs no row split. Where the
layer list hangs off the model is `lora.MLX_BACKBONE_PREFIXES` (mlx-audio could not be read on
the machine this was written on; the first prefix that resolves to a linear of the adapter's
shape is used, and a model with none is refused by name before anything is changed).

Every wrapper is an `nn.Module` holding its arrays as parameters, so `mx.eval(model.parameters())`
evaluates them, and the batcher, which calls the model's modules, needs no change: the arrays
are read-only. HOT SWAP replaces each wrapper's A and B arrays (`swap_adapter`) between requests.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

from . import lora as fmt

_CLASS = None


def _linear_class():
    """The wrapper class, built on first use so this module imports without MLX."""
    global _CLASS
    if _CLASS is not None:
        return _CLASS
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

    _CLASS = LoraLinear
    return _CLASS


SwapRefused = fmt.SwapRefused


def _dims(module):
    """(in, out) of a base linear (QuantizedLinear packs its input, 32 // bits per word)."""
    import mlx.nn as nn
    if isinstance(module, nn.QuantizedLinear):
        return module.weight.shape[1] * 32 // module.bits, module.weight.shape[0]
    if isinstance(module, nn.Linear):
        return module.weight.shape[1], module.weight.shape[0]
    raise ValueError(f'{type(module).__name__} is not a linear layer.')


def _walk(model, dotted: str):
    """(parent, attribute or index, module) for a dotted path, or None when a part is absent."""
    parent, key, node = None, None, model
    for part in dotted.split('.'):
        parent = node
        try:
            if isinstance(node, (list, tuple)):
                key = int(part)
                node = node[key]
            else:
                key = part
                node = node[part] if isinstance(node, dict) else getattr(node, part)
        except (AttributeError, IndexError, KeyError, ValueError):
            return None
    return parent, key, node


def resolve_module(model, module: str):
    """(parent, key, base linear, dotted path) of canonical `module` on `model`: the first of
    `lora.mlx_module_paths` that exists. Refuses (by name) a module that is on none."""
    paths = fmt.mlx_module_paths(module)
    for dotted in paths:
        found = _walk(model, dotted)
        if found is not None:
            return (*found, dotted)
    raise ValueError(
        f'{module} is on none of {paths} in this mlx-audio model; the adapter cannot be laid '
        'over it (see lora.MLX_BACKBONE_PREFIXES).')


def _put(parent, key, value) -> None:
    if isinstance(key, int):
        parent[key] = value
    else:
        setattr(parent, key, value)


def pad_rank(a, b, rank: int, xp):
    """A [r, in] and B [out, r] zero-padded to `rank`: the extra rows of A and columns of B are
    zero, so the low-rank product is exactly the same. `xp` is mlx.core or numpy."""
    have = a.shape[-2]
    if have == rank:
        return a, b
    if have > rank:
        raise SwapRefused(f'rank {have} does not fit a rank-{rank} wrapper')
    a_pad = xp.zeros((rank - have, a.shape[-1]), dtype=a.dtype)
    b_pad = xp.zeros((b.shape[0], rank - have), dtype=b.dtype)
    return xp.concatenate([a, a_pad], axis=-2), xp.concatenate([b, b_pad], axis=-1)


def factors(tensors, module: str, adapter, rank: int, xp):
    """(A, scale * B) of one adapter module as bf16, padded to `rank`. The scale is folded in
    float32 before the cast."""
    a = tensors[f'{module}.lora_A']
    b = tensors[f'{module}.lora_B']
    b = (b.astype(xp.float32) * adapter.scale).astype(xp.bfloat16)
    a = a.astype(xp.bfloat16)
    return pad_rank(a, b, rank, xp)


def apply_adapter(model, adapter_dir: str, log: Callable[[str], None] = None,
                  capacity: int = 0, *, linear_class=None, xp=None, load=None, dims=None) -> dict:
    """Wrap every module the adapter targets; returns {'modules', 'bytes', 'rank', 'adapter',
    'frame', 'wrappers'}. Refuses (by name, before changing anything) a module the model does
    not have, one of another shape, one with a bias, or one that already carries an adapter.

    `capacity` (0: the adapter's own rank, at least `lora.SWAP_RANK_FLOOR`) is the rank the
    wrappers are built at: a lower-rank adapter is zero-padded up to it so `swap_adapter` can put
    another in place without touching the model. `wrappers` is the registry the swap works from:
    {module: wrapper}. `linear_class`, `xp`, `load` and `dims` are MLX's unless given (tests give
    numpy's)."""
    if xp is None:
        import mlx.core as xp
    if load is None:
        load = xp.load
    dims = dims or _dims
    adapter = fmt.load_adapter(adapter_dir)
    cls = linear_class or _linear_class()
    tensors = load(adapter.weights_path)
    rank = max(int(capacity or 0), adapter.rank, fmt.SWAP_RANK_FLOOR)
    plans, registry, total = [], {}, 0
    for module, target in sorted(adapter.targets.items()):
        a, b = factors(tensors, module, adapter, rank, xp)
        parent, key, base, dotted = resolve_module(model, module)
        if isinstance(base, cls):
            raise ValueError(f'{dotted} already carries an adapter.')
        if hasattr(base, 'keys') and 'bias' in base:
            raise ValueError(f'{dotted} has a bias; the adapter form takes none.')
        n_in, n_out = dims(base)
        if (n_in, n_out) != (target['in'], target['out']):
            raise ValueError(
                f'adapter {module} is {(target["in"], target["out"])}; {dotted} is {(n_in, n_out)}.')
        wrapper = cls(base, a, b, adapter.scale)
        plans.append((parent, key, wrapper))
        registry[module] = wrapper
        total += int(a.size) * 2 + int(b.size) * 2
    for parent, key, wrapper in plans:
        _put(parent, key, wrapper)
    result = {'modules': len(plans), 'bytes': int(total), 'rank': rank, 'adapter': adapter,
              'frame': adapter, 'wrappers': registry}
    if log:
        name = os.path.basename(adapter_dir.rstrip('/' + os.sep))
        pad = f' (padded to {rank})' if rank != adapter.rank else ''
        log(f'LoRA adapter {name}: {len(plans)} linears wrapped at rank {adapter.rank}{pad}, '
            f'scale {adapter.scale:g}, {total / 2 ** 20:.0f} MiB bf16')
    return result


def swap_adapter(state: dict, adapter_dir: str, log: Callable[[str], None] = None,
                 xp=None, load: Callable = None) -> dict:
    """Put the adapter in `adapter_dir` in place of the loaded one, by replacing each wrapper's
    A and B arrays (`state` is `apply_adapter`'s result). The base weights, the wrappers and the
    model are untouched, so nothing reloads. A lower rank is zero-padded to the wrappers' rank; a
    higher one, another base, or a module no wrapper exists for is refused (`SwapRefused`) and
    nothing has changed when it is. A wrapper the new adapter does not target is zeroed (it adds
    nothing). Every new array is built before any is assigned. The caller swaps between requests
    only (the MLX thread, no row in flight)."""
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
    for module, wrapper in state['wrappers'].items():
        if module in new.targets:
            na, nb = factors(tensors, module, new, rank, xp)
        else:
            na = xp.zeros(tuple(wrapper.lora_a.shape), dtype=wrapper.lora_a.dtype)
            nb = xp.zeros(tuple(wrapper.lora_b.shape), dtype=wrapper.lora_b.dtype)
        if tuple(na.shape) != tuple(wrapper.lora_a.shape) or tuple(nb.shape) != tuple(wrapper.lora_b.shape):
            raise SwapRefused(
                f'{module}: the new factors are {tuple(na.shape)} / {tuple(nb.shape)}, the wrapper '
                f'holds {tuple(wrapper.lora_a.shape)} / {tuple(wrapper.lora_b.shape)}')
        plan.append((wrapper, na, nb))
    for wrapper, na, nb in plan:
        wrapper.lora_a, wrapper.lora_b = na, nb
        wrapper.scale = new.scale
    state['adapter'] = new
    if log:
        log(f'LoRA adapter swapped in place: {os.path.basename(adapter_dir.rstrip("/" + os.sep))} '
            f'(rank {new.rank} in rank-{rank} wrappers, {len(plan)} wrappers replaced)')
    return {'rank': new.rank, 'capacity': rank, 'wrappers': len(plan)}


def base_drift(model_weight: Callable[[str], Optional[object]], merged_weight: Callable[[str], Optional[object]],
               adapter_dir: str, xp) -> dict:
    """For a live check on a machine with both the base and a merged checkpoint: per module,
    || merged - (base + scale * B @ A) || / || merged ||. Near the bf16 rounding of the merge when
    the base is the one the merge came from; large when it is another base. Not part of a
    render. `model_weight` / `merged_weight` return a canonical module's [out, in] weight."""
    adapter = fmt.load_adapter(adapter_dir)
    tensors = xp.load(adapter.weights_path)
    drift = {}
    for module in adapter.targets:
        base, merged = model_weight(module), merged_weight(module)
        if base is None or merged is None:
            continue
        a = tensors[f'{module}.lora_A'].astype(xp.float32)
        b = tensors[f'{module}.lora_B'].astype(xp.float32)
        want = base.astype(xp.float32) + adapter.scale * (b @ a)
        got = merged.astype(xp.float32)
        drift[module] = float(xp.linalg.norm(got - want) / xp.linalg.norm(got))
    return drift

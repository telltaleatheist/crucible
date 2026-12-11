# SPDX-License-Identifier: Apache-2.0
"""Crucible's Higgs v3 LoRA runtime for sglang-omni 0.1.4 (env patch higgs-lora).

Installed by `patch_sglang_omni_higgs_lora.py` as `sglang_omni/models/higgs_tts/crucible_lora.py`;
model.py calls two functions:

  attach_backbone(backbone_model)   after the backbone's weights are loaded
  debug_capture(owner, hidden_states, is_decode, forward_batch)   after the backbone's forward

Both do nothing unless HIGGS_SGL_LORA names an adapter directory (crucible_higgs.engine.higgs.
lora's format: adapter.json + adapter.safetensors; module names are the checkpoint's own,
`body.layers.N.{self_attn|mlp}.X_proj`). This file is standalone (torch, plus safetensors to
read) and CPU-testable.

WHY A HOOK. The Higgs v3 talker is a stock sglang `Qwen3ForCausalLM` (HiggsTTSModel.backbone),
and the audio heads are unchanged by the LoRA. sglang's own LoRA manager does not serve this
model, and vllm-omni's higgs talker implements no SupportsLoRA, so the adapter runs as a low-rank
path next to each linear instead of being merged: the server loads the one base checkpoint
(`bosonai/higgs-tts-3-4b`, 9.3 GB) and a voice is a 264 MB adapter, switchable in place.

    out += (x @ A_cat^T)[:, shard cols] @ (scale * B_shard)^T       (one thin matmul into the
    rank-r space shared by the fused shards, one addmm_ per shard)

The hook allocates nothing it keeps, reads A and B from persistent device buffers made at load,
does no host synchronisation and branches only on Python values, so a captured CUDA graph
(decode, and the breakable prefill graphs) replays it as ordinary kernels, and a swap that
`copy_`s into the same buffers is seen by every graph.

ROW ORDER. sglang's Qwen3 fuses q/k/v into `qkv_proj` (QKVParallelLinear) and gate/up into
`gate_up_proj` (MergedColumnParallelLinear). Read in the INSTALLED sglang 0.5.18: the loader
(`Qwen3ForCausalLM.load_weights`, `stacked_params_mapping`) sends q_proj/k_proj/v_proj to shards
"q"/"k"/"v" and gate_proj/up_proj to shards 0/1; `QKVParallelLinear._get_shard_offset_mapping`
places them at row 0, num_heads*head_size and (num_heads+num_kv_heads)*head_size, and
`MergedColumnParallelLinear.weight_loader` at sum(output_sizes[:shard]). All contiguous blocks,
no permutation, and `Qwen3Attention.forward_prepare_native` splits the output
[q_size, kv_size, kv_size]. So B's rows are the checkpoint projections' B concatenated in
q,k,v and gate,up order, which is what `GROUPS` encodes.

Every adapted module is called as a module (`self.qkv_proj(hidden_states)`,
`self.o_proj(attn_output)`, `self.gate_up_proj(x)`, `self.down_proj(x, forward_batch=...)`), so
forward hooks see them; the backbone-level check hook proves it on the first forward and fails
the server loudly if one never ran.
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

import torch

#: envpatches' SGLANG_OMNI_HIGGS_LORA_RUNTIME looks for this line in the installed copy, so an env
#: patched with an older runtime is refreshed (bump it with any change to this file).
RUNTIME_VERSION = "crucible higgs-lora runtime v1"
ENV = "HIGGS_SGL_LORA"
#: The rank every buffer is built at, when above the first adapter's own (default
#: SWAP_RANK_FLOOR): an adapter of this rank or lower is swapped in by copying into the same
#: buffers, which keeps the captured CUDA graphs valid. A smaller adapter is zero-padded.
RANK_ENV = "HIGGS_SGL_LORA_MAX_RANK"
SWAP_RANK_FLOOR = 32
#: A directory the server watches for hot-swap requests (crucible_higgs sgl_served writes
#: `request-<id>.json` {"adapter": dir}; the answer is `result-<id>.json`). Unset: no swap.
SWAP_DIR_ENV = "HIGGS_SGL_SWAP_DIR"
DEBUG_ENV = "HIGGS_SGL_DEBUG_LOGITS"
DEBUG_ROWS_ENV = "HIGGS_SGL_DEBUG_ROWS"
META_FILE = "adapter.json"
WEIGHTS_FILE = "adapter.safetensors"
FORMAT = "crucible-higgs-lora"
VERSION = 1

#: sglang's fused linear -> the checkpoint projections it stacks, in output row order.
GROUPS = (
    ("self_attn.qkv_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("self_attn.o_proj", ("self_attn.o_proj",)),
    ("mlp.gate_up_proj", ("mlp.gate_proj", "mlp.up_proj")),
    ("mlp.down_proj", ("mlp.down_proj",)),
)
_CHECKPOINT_MODULE = re.compile(
    r"^body\.layers\.(\d+)\.(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)$")
#: A module of the backbone's `.model` (Qwen3Model) by name.
_MODULE_NAME = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(self_attn\.(?:qkv_proj|o_proj)|mlp\.(?:gate_up_proj|down_proj))$")


def _say(message: str) -> None:
    print(f"[crucible-lora] {message}", flush=True)


def adapter_dir() -> Optional[str]:
    raw = (os.environ.get(ENV) or "").strip()
    return raw or None


class Adapter:
    """The adapter on disk: its metadata and tensors (float32 on the CPU)."""

    def __init__(self, directory: str) -> None:
        from safetensors.torch import load_file

        with open(os.path.join(directory, META_FILE), "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if meta.get("format") != FORMAT or meta.get("version") != VERSION:
            raise RuntimeError(
                f"{directory}: adapter.json is {meta.get('format')!r} v{meta.get('version')!r}; "
                f"this runtime reads {FORMAT!r} v{VERSION}"
            )
        self.directory = directory
        self.rank = int(meta["rank"])
        self.scale = float(meta["scale"])
        if abs(self.scale - float(meta["alpha"]) / self.rank) > 1e-9 * max(1.0, self.scale):
            raise RuntimeError(f"{directory}: scale is not alpha / rank")
        self.targets: dict = meta["targets"]
        self.meta = meta
        raw = load_file(os.path.join(directory, WEIGHTS_FILE))
        self.tensors: dict = {}
        for module, target in self.targets.items():
            if not _CHECKPOINT_MODULE.match(module):
                raise RuntimeError(f"the adapter targets {module}, which this runtime does not know")
            a, b = raw[f"{module}.lora_A"], raw[f"{module}.lora_B"]
            if tuple(a.shape) != (self.rank, int(target["in"])) or tuple(b.shape) != (
                int(target["out"]), self.rank,
            ):
                raise RuntimeError(f"{module}: tensor shapes disagree with adapter.json")
            self.tensors[module] = (a.float(), b.float())


_state: dict = {
    "adapter": None,
    # the adapter the hooks were built for: what a later one must fit
    "frame": None,
    # hot swap (attach_backbone fills these in)
    "capacity": None, "modules": None, "paths": None, "dtype": None, "device": None,
}


def rank_capacity(adapter: "Adapter") -> int:
    """The rank the buffers are built at: the adapter's own, the floor, or the environment's,
    whichever is largest."""
    raw = (os.environ.get(RANK_ENV) or "").strip()
    return max(adapter.rank, int(raw) if raw else SWAP_RANK_FLOOR)


def _adapter() -> Optional[Adapter]:
    directory = adapter_dir()
    if directory is None:
        return None
    cached = _state["adapter"]
    if cached is None or cached.directory != directory:
        cached = _state["adapter"] = Adapter(directory)
    return cached


class _Path:
    """One sglang linear's low-rank path: A_cat^T [in, R] and per-shard (cols, rows, B^T)."""

    def __init__(self, name, a_t, shards):
        self.name = name
        self.a_t = a_t                # [in, R]
        self.shards = shards          # [(col0, col1, row0, row1, bt [r, cols])]
        self.bytes = a_t.numel() * a_t.element_size() + sum(
            s[4].numel() * s[4].element_size() for s in shards
        )


def _linear_size(module):
    """(input_size, output_size) of an sglang linear, or None where it cannot be told."""
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2:
        return weight.shape[1], weight.shape[0]
    size_in = getattr(module, "input_size", None)
    size_out = getattr(module, "output_size", None)
    if isinstance(size_in, int) and isinstance(size_out, int):
        return size_in, size_out
    return None


def _make_hook(path: _Path, fired: set):
    a_t, shards, name = path.a_t, path.shards, path.name

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        x = inputs[0]
        if x.dtype != a_t.dtype:
            raise RuntimeError(
                f"{name}: the activation is {x.dtype} and the adapter was laid out for {a_t.dtype}"
            )
        x2 = x.reshape(-1, x.shape[-1])
        out2 = out.view(-1, out.shape[-1])
        h = torch.mm(x2, a_t)
        for col0, col1, row0, row1, bt in shards:
            out2[:, col0:col1].addmm_(h[:, row0:row1], bt)
        fired.add(name)

    return hook


def _pad_rank(a, b, rank: int):
    """A [r, in] and B [out, r] zero-padded to `rank` (exactly the same low-rank product)."""
    have = a.shape[0]
    if have == rank:
        return a, b
    if have > rank:
        raise RuntimeError(f"rank {have} does not fit buffers built for rank {rank}")
    a = torch.cat([a, a.new_zeros(rank - have, a.shape[1])], dim=0)
    b = torch.cat([b, b.new_zeros(b.shape[0], rank - have)], dim=1)
    return a, b


def plan_backbone(adapter: Adapter, modules: dict, dtype, device, capacity: Optional[int] = None):
    """{module name: (module, _Path)} for every adapted linear, checked against the modules
    `modules` ({(layer, 'self_attn.qkv_proj'): module}) the model actually has. `capacity`
    (default the adapter's rank) is the rank every buffer is built at: a lower-rank adapter is
    zero-padded to it, so a swap can copy another adapter into the same buffers."""
    rank = int(capacity or adapter.rank)
    by_layer: dict = {}
    for module in adapter.targets:
        found = _CHECKPOINT_MODULE.match(module)
        by_layer.setdefault(int(found.group(1)), set()).add(found.group(2))
    paths = {}
    for layer, parts_here in sorted(by_layer.items()):
        left = set(parts_here)
        for fused_name, parts in GROUPS:
            present = [p for p in parts if p in parts_here]
            if not present:
                continue
            fused = modules.get((layer, fused_name))
            if fused is not None:
                if len(present) != len(parts):
                    raise RuntimeError(
                        f"layer {layer}: the adapter adapts only {present} of {fused_name}'s "
                        f"{list(parts)}; the fused linear takes all of them or none"
                    )
                targets = [(fused, fused_name, list(parts))]
            else:
                targets = []
                for part in present:
                    single = modules.get((layer, part))
                    if single is None:
                        raise RuntimeError(f"layer {layer}: the model has no {fused_name} or {part}")
                    targets.append((single, part, [part]))
            for module, label, shard_parts in targets:
                a_list, row0, col0, shards = [], 0, 0, []
                for part in shard_parts:
                    a, b = adapter.tensors[f"body.layers.{layer}.{part}"]
                    a, b = _pad_rank(a, b, rank)
                    a_list.append(a)
                    cols = b.shape[0]
                    bt = (adapter.scale * b).to(dtype).t().contiguous().to(device)
                    shards.append((col0, col0 + cols, row0, row0 + rank, bt))
                    row0 += rank
                    col0 += cols
                size = _linear_size(module)
                a_cat = torch.cat(a_list, dim=0)
                if size is not None and tuple(size) != (a_cat.shape[1], col0):
                    raise RuntimeError(
                        f"layer {layer} {label}: sglang's linear is {tuple(size)[0]} -> {tuple(size)[1]}; "
                        f"the adapter makes {a_cat.shape[1]} -> {col0}"
                    )
                name = f"layers.{layer}.{label}"
                paths[name] = (module, _Path(
                    name, a_cat.to(dtype).t().contiguous().to(device), shards))
                left -= set(shard_parts)
        if left:
            raise RuntimeError(f"layer {layer}: no sglang linear for adapted {sorted(left)}")
    return paths


def _activation_dtype(modules: dict, fallback=None):
    """The dtype the backbone's linears take and return: their weight's (the base is
    unquantized bf16), else sglang's `params_dtype`, else `fallback`, else torch's default."""
    for module in modules.values():
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.is_floating_point():
            return weight.dtype
        found = getattr(module, "params_dtype", None)
        if isinstance(found, torch.dtype):
            return found
    return fallback or torch.get_default_dtype()


def _module_device(modules: dict):
    """Where the adapted linears' own weights live (the factors go there), not the backbone's
    first parameter: a host-side embedding table would put them on the CPU and break CUDA graph
    capture (the Drama 3 patch's lesson, owens-pc 2026-12-10)."""
    for module in modules.values():
        for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
            if tensor.device.type != "meta":
                return tensor.device
    return torch.device("cpu")


def attach_backbone(backbone, dtype=None) -> int:
    """Hook every adapted backbone linear (`backbone` is the Qwen3Model, `backbone.model` of the
    Higgs wrapper); returns how many. A forward on the backbone then checks, once, that every
    hook ran (a linear sglang calls some other way would otherwise silently render the base
    voice)."""
    adapter = _adapter()
    if adapter is None:
        return 0
    modules = {}
    for name, module in backbone.named_modules():
        found = _MODULE_NAME.search(name)
        if found:
            modules[(int(found.group(1)), found.group(2))] = module
    dtype = _activation_dtype(modules, dtype)
    device = _module_device(modules)
    capacity = rank_capacity(adapter)
    paths = plan_backbone(adapter, modules, dtype, device, capacity)
    _state.update(capacity=capacity, modules=modules, paths=paths, dtype=dtype, device=device,
                  frame=adapter)
    fired: set = set()
    for name, (module, path) in paths.items():
        module.register_forward_hook(_make_hook(path, fired))
    total = sum(path.bytes for _, path in paths.values())
    expected = set(paths)
    handle: list = []

    def check(module, inputs, output):
        missing = sorted(expected - fired)
        if missing:
            raise RuntimeError(
                f"the LoRA adapter's hooks did not run on {len(missing)} of {len(expected)} "
                f"backbone linears after one forward (e.g. {missing[0]}); sglang reaches them "
                "some way a forward hook does not see, and this voice would render as the base"
            )
        _say(f"backbone: all {len(expected)} adapted linears ran their low-rank path")
        handle[0].remove()

    handle.append(backbone.register_forward_hook(check))
    _say(
        f"backbone: {len(paths)} sglang linears (rank {adapter.rank} in rank-{capacity} "
        f"buffers, scale {adapter.scale:g}, {dtype}) hooked, {total / 2 ** 20:.1f} MiB on {device}"
    )
    _start_swap_watcher()
    return len(paths)


# ---- the live equivalence dump (HIGGS_SGL_DEBUG_LOGITS) ----------------------------------

_debug: dict = {"count": 0}


@torch.no_grad()
def debug_capture(owner, hidden_states, is_decode, forward_batch) -> None:
    """With HIGGS_SGL_DEBUG_LOGITS=<dir>, write the last HIGGS_SGL_DEBUG_ROWS (64) rows of a
    single-request prefill's backbone output and the modality head's logits over them to
    <dir>/prefill-NNNN.npz. Run on the merged checkpoint and on base + adapter with the same
    prompt and compare the files: the audio heads are unchanged by the LoRA, so what differs is
    the backbone. Only an eager prefill is written (a prefill replayed from a CUDA graph never
    reaches this Python; a prompt past the graph sizes, 512 tokens, is eager)."""
    directory = (os.environ.get(DEBUG_ENV) or "").strip()
    if not directory or is_decode or torch.cuda.is_current_stream_capturing():
        return
    if getattr(forward_batch, "batch_size", 1) != 1:
        _say("debug logits: skipped a prefill of more than one request")
        return
    import numpy as np

    rows = int(hidden_states.shape[0])
    keep = max(1, min(rows, int(os.environ.get(DEBUG_ROWS_ENV) or 64)))
    last = hidden_states[-keep:]
    logits = torch.nn.functional.linear(last, owner.modality_head.weight).float()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"prefill-{_debug['count']:04d}.npz")
    _debug["count"] += 1
    np.savez(
        path,
        hidden=last.float().cpu().numpy(),
        logits=logits.cpu().numpy(),
        rows=np.array(rows),
        adapter=np.array(adapter_dir() or ""),
    )
    _say(f"debug logits: {keep} of {rows} rows -> {path}")


# ---- hot swap: another adapter into the same buffers -----------------------------------------


class SwapRefused(RuntimeError):
    """The adapter cannot replace the loaded one in place; nothing changed. The caller reloads
    the server instead."""


class SwapFatal(RuntimeError):
    """A swap failed after weights were already replaced: the server's weights are no adapter's.
    The caller must restart the server."""


def _pins(meta: dict):
    bases = meta.get("bases") or {}
    return bases.get(meta.get("trained_against") or "cuda-linux") or bases.get("cuda-linux")


def swap_refusal(loaded: Adapter, new: Adapter, capacity: int) -> Optional[str]:
    """Why `new` cannot replace `loaded` in the buffers built for `capacity` rank, or None. The
    same rules as crucible_higgs.engine.higgs.lora.swap_refusal (that module cannot be imported
    in the server's env): the rank fits, the same base, the same modules and shapes."""
    if new.rank > capacity:
        return (f"rank {new.rank} is above the {capacity} this server reserved; a swap only "
                "takes the same rank or lower")
    if _pins(loaded.meta) != _pins(new.meta):
        return f"it was trained against {_pins(new.meta)!r}, the loaded one against {_pins(loaded.meta)!r}"
    for module, target in new.targets.items():
        have = loaded.targets.get(module)
        if have is None:
            return f"it adapts {module}, which no hook was built for"
        if (have["in"], have["out"]) != (target["in"], target["out"]):
            return f"{module} has another shape"
    return None


def swap(directory: str) -> dict:
    """Replace the loaded adapter with the one in `directory`, in place. Call only between
    requests (Crucible stops sending, and nothing is running, before it asks): `copy_` the new A
    and B into the persistent buffers the hooks (and every captured CUDA graph) read; a lower
    rank is zero-padded; a hooked linear the new adapter does not adapt is zeroed.

    Raises SwapRefused with nothing changed, or SwapFatal after weights moved."""
    import time

    started = time.perf_counter()
    old = _state["adapter"]
    if old is None or _state["paths"] is None:
        raise SwapRefused("no adapter is loaded on this server")
    new = Adapter(directory)
    why = swap_refusal(_state["frame"], new, _state["capacity"])
    if why:
        raise SwapRefused(f"{os.path.basename(directory.rstrip('/'))}: {why}")
    dtype, device = _state["dtype"], _state["device"]
    planned = plan_backbone(new, _state["modules"], dtype, device, _state["capacity"])
    live = _state["paths"]
    for name, (_, path) in planned.items():
        if name not in live:
            raise SwapRefused(f"the new adapter hooks {name}, which the loaded one did not")
        have = live[name][1]
        if have.a_t.shape != path.a_t.shape or [s[4].shape for s in have.shards] != [
            s[4].shape for s in path.shards
        ]:
            raise SwapRefused(f"{name}: the new buffers are another shape")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    # ---- from here weights are replaced ----
    try:
        for name, (_, have) in live.items():
            if name in planned:
                path = planned[name][1]
                have.a_t.copy_(path.a_t)
                for mine, theirs in zip(have.shards, path.shards):
                    mine[4].copy_(theirs[4])
            else:
                have.a_t.zero_()
                for shard in have.shards:
                    shard[4].zero_()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - weights may be half replaced
        raise SwapFatal(f"{type(exc).__name__}: {exc}") from exc
    _state["adapter"] = new
    os.environ[ENV] = directory
    seconds = time.perf_counter() - started
    _say(f"swapped adapter -> {os.path.basename(directory.rstrip('/'))} (rank {new.rank} in "
         f"rank-{_state['capacity']} buffers) in {seconds:.2f} s")
    return {"seconds": round(seconds, 3), "rank": new.rank, "capacity": _state["capacity"],
            "backbone": len(planned), "adapter": directory}


def _answer(directory: str, request_id: str, payload: dict) -> None:
    final = os.path.join(directory, f"result-{request_id}.json")
    with open(final + ".partial", "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(final + ".partial", final)


def serve_swap_requests(directory: str, stop=None, poll: float = 0.1) -> None:
    """Run hot-swap requests from `directory` one at a time until `stop` (a threading.Event) is
    set: `request-<id>.json` {"adapter": dir} -> `result-<id>.json` {"ok": true, ...} or {"ok":
    false, "fatal": bool, "error": ...}. Crucible's request means the server is idle."""
    import glob
    import threading
    import time

    stop = stop or threading.Event()
    while not stop.is_set():
        for path in sorted(glob.glob(os.path.join(directory, "request-*.json"))):
            request_id = os.path.basename(path)[len("request-"):-len(".json")]
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    asked = json.load(handle)
                os.remove(path)
            except (OSError, ValueError):
                continue                       # half written: the next pass reads it whole
            try:
                answer = {"ok": True, **swap(str(asked["adapter"]))}
            except SwapRefused as exc:
                answer = {"ok": False, "fatal": False, "error": str(exc)}
            except Exception as exc:  # noqa: BLE001 - reported, never raised into sglang
                answer = {"ok": False, "fatal": isinstance(exc, SwapFatal),
                          "error": f"{type(exc).__name__}: {exc}"}
            _answer(directory, request_id, answer)
        time.sleep(poll)


def _start_swap_watcher() -> None:
    directory = (os.environ.get(SWAP_DIR_ENV) or "").strip()
    if not directory:
        return
    import threading

    os.makedirs(directory, exist_ok=True)
    threading.Thread(
        target=serve_swap_requests, args=(directory,), name="crucible-lora-swap", daemon=True
    ).start()
    _say(f"hot swap: watching {directory}")

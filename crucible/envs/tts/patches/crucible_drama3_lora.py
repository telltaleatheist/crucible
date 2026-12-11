# SPDX-License-Identifier: Apache-2.0
"""Crucible's Drama 3 LoRA runtime for sglang-omni 0.2.0 (env patch drama3-lora).

Installed by `patch_sglang_omni_drama3_lora.py` as
`sglang_omni/models/fishaudio_drama3/crucible_lora.py`; sglang_model.py calls two functions:

  merge_tower(decoder_weights)   before the tower's weights are copied in
  attach_backbone(backbone)      after the backbone's weights are loaded

Both do nothing unless DRAMA3_SGL_LORA names an adapter directory (crucible_higgs.engine.
drama3.lora's format: adapter.json + adapter.safetensors; module names are the checkpoint's
own). This file is standalone (torch, plus safetensors to read) and CPU-testable.

THE TWO HALVES, and why they differ

  TOWER (the 4 shared + 9 residual codebook layers: eh_proj, wqkv, wo, w1/w2/w3; 78 modules).
    The base int4 checkpoint keeps these in bf16, and sglang-omni runs them in fused Triton
    kernels that read the weights directly (tower_projection / tower_kernels), so a runtime
    low-rank path would need new kernels. Instead each adapted weight is merged AS IT LOADS:
    W' = bf16(float32(W) + scale * B @ A), the same arithmetic as the fused export, handed to
    the loader in place of W (so the qkv query/gate interleave and the gate/up stacking still
    apply). Cost at run time: none. Extra memory: none. Weights are fixed once loaded, so a
    CUDA graph is untouched.

  BACKBONE (30 gated-delta + 10 full-attention layers: in_proj_qkv/z, out_proj, q/k/v/o_proj;
  130 HF modules = 80 sglang linears). Their base weights are GPTQ-Marlin int4 (a merge would
  mean re-quantizing, which changes the weights), so they run the base kernel and a low-rank
  path next to it, as a forward hook on each sglang linear:

      out += (x @ A_cat^T)[:, shard cols] @ (scale * B_shard)^T       (one thin matmul to
      the rank-r space shared by the fused shards, one addmm_ per shard)

  The hook allocates nothing it keeps, reads A and B from persistent device buffers made at
  load, does no host synchronisation and branches only on Python values, so a captured decode
  graph (cuda_graph_max_bs) replays it as ordinary kernels. A is [r_total, in] (the shards'
  A stacked), B stays per shard.

  The base this runs over is the int4 checkpoint the LoRA was trained against, so
  base-plus-adapter equals the fused export's dequantized-plus-LoRA weights up to the
  rounding of adding in bf16 after the matmul instead of before it.

EXPERTS are not adapted by the first adapter. An adapter that has them is REFUSED here, by
name: the Marlin fused-MoE kernel runs gate_up, the activation and down inside one call, so
the down projection's LoRA input (the activated hidden) is not reachable from a hook; see the
patch docstring for the design.
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

import torch

ENV = "DRAMA3_SGL_LORA"
META_FILE = "adapter.json"
WEIGHTS_FILE = "adapter.safetensors"
FORMAT = "crucible-drama3-lora"
VERSION = 1

_TOWER = re.compile(r"^audio_decoder_mtp(?:_shared)?\.layers\.\d+\.")
_BACKBONE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.((?:self_attn|linear_attn)\.\w+)$"
)
#: sglang's fused linear -> the checkpoint projections it stacks, in output order.
GROUPS = (
    ("self_attn.qkv_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("self_attn.o_proj", ("self_attn.o_proj",)),
    ("linear_attn.in_proj_qkvz", ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")),
    ("linear_attn.out_proj", ("linear_attn.out_proj",)),
)
_MODULE_NAME = re.compile(r"(?:^|\.)layers\.(\d+)\.((?:self_attn|linear_attn)\.\w+)$")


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
        experts = sorted(m for m, t in self.targets.items() if t.get("kind") == "experts")
        if experts:
            raise NotImplementedError(
                f"{directory} adapts {len(experts)} expert modules (e.g. {experts[0]}); the "
                "sglang-omni Marlin fused-MoE path has no LoRA yet, and rendering without "
                "them would not be this voice. Run this voice on MLX, or retrain without "
                "expert LoRA."
            )
        raw = load_file(os.path.join(directory, WEIGHTS_FILE))
        self.tensors: dict = {}
        for module, target in self.targets.items():
            a, b = raw[f"{module}.lora_A"], raw[f"{module}.lora_B"]
            if tuple(a.shape) != (self.rank, int(target["in"])) or tuple(b.shape) != (
                int(target["out"]), self.rank,
            ):
                raise RuntimeError(f"{module}: tensor shapes disagree with adapter.json")
            self.tensors[module] = (a.float(), b.float())


_state: dict = {"adapter": None}


def _adapter() -> Optional[Adapter]:
    directory = adapter_dir()
    if directory is None:
        return None
    cached = _state["adapter"]
    if cached is None or cached.directory != directory:
        cached = _state["adapter"] = Adapter(directory)
    return cached


# ---- the tower: merged as it loads ------------------------------------------------------


def merge_tower(weights):
    """`weights` (the audio_decoder* checkpoint tensors, [(name, tensor)]) with every adapted
    tower weight replaced by its fine-tuned value. Refuses an adapter tower target that the
    checkpoint did not carry."""
    adapter = _adapter()
    if adapter is None:
        return weights
    wanted = {m for m in adapter.targets if _TOWER.match(m)}
    merged = []
    seen = set()
    for name, tensor in weights:
        module = name[: -len(".weight")] if name.endswith(".weight") else None
        if module in wanted:
            a, b = adapter.tensors[module]
            if tensor.shape != (b.shape[0], a.shape[1]):
                raise RuntimeError(
                    f"{name} is {tuple(tensor.shape)}; the adapter's {module} makes "
                    f"{(b.shape[0], a.shape[1])}"
                )
            delta = adapter.scale * (b.to(tensor.device) @ a.to(tensor.device))
            tensor = (tensor.float() + delta).to(tensor.dtype)
            seen.add(module)
        merged.append((name, tensor))
    missing = sorted(wanted - seen)
    if missing:
        raise RuntimeError(
            f"the adapter adapts {len(missing)} tower modules the checkpoint did not carry "
            f"(e.g. {missing[0]})"
        )
    _say(f"tower: merged {len(seen)} adapted modules into the bf16 weights as they load")
    return merged


# ---- the backbone: a low-rank path beside each linear ----------------------------------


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
    size_in = getattr(module, "input_size", None)
    size_out = getattr(module, "output_size", None)
    if isinstance(size_in, int) and isinstance(size_out, int):
        return size_in, size_out
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2:
        return weight.shape[1], weight.shape[0]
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


def plan_backbone(adapter: Adapter, modules: dict, dtype, device):
    """{sglang module name: _Path} for every adapted backbone module, checked against the
    modules `modules` ({(layer, 'self_attn.qkv_proj'): module}) the model actually has."""
    by_layer: dict = {}
    for module in adapter.targets:
        found = _BACKBONE.match(module)
        if found:
            by_layer.setdefault(int(found.group(1)), set()).add(found.group(2))
        elif not _TOWER.match(module):
            raise RuntimeError(f"the adapter targets {module}, which this runtime does not know")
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
                # The linear is not fused in this sglang: each projection is its own module.
                targets = []
                for part in present:
                    single = modules.get((layer, part))
                    if single is None:
                        raise RuntimeError(f"layer {layer}: the model has no {fused_name} or {part}")
                    targets.append((single, part, [part]))
            for module, label, shard_parts in targets:
                a_list, row0, col0, shards, outs = [], 0, 0, [], 0
                for part in shard_parts:
                    a, b = adapter.tensors[f"model.language_model.layers.{layer}.{part}"]
                    a_list.append(a)
                    cols = b.shape[0]
                    bt = (adapter.scale * b).to(dtype).t().contiguous().to(device)
                    shards.append((col0, col0 + cols, row0, row0 + adapter.rank, bt))
                    row0 += adapter.rank
                    col0 += cols
                size = _linear_size(module)
                a_cat = torch.cat(a_list, dim=0)
                if size is not None and size != (a_cat.shape[1], col0):
                    raise RuntimeError(
                        f"layer {layer} {label}: sglang's linear is {size[0]} -> {size[1]}; the "
                        f"adapter makes {a_cat.shape[1]} -> {col0}"
                    )
                name = f"layers.{layer}.{label}"
                paths[name] = (module, _Path(
                    name, a_cat.to(dtype).t().contiguous().to(device), shards))
                left -= set(shard_parts)
        if left:
            raise RuntimeError(f"layer {layer}: no sglang linear for adapted {sorted(left)}")
    return paths


def _activation_dtype(modules: dict, fallback=None):
    """The dtype the backbone's linears take and return: sglang's `params_dtype` on any of
    them, else `fallback`, else torch's default (sglang loads under the model's dtype)."""
    for module in modules.values():
        found = getattr(module, "params_dtype", None)
        if isinstance(found, torch.dtype):
            return found
    return fallback or torch.get_default_dtype()


def attach_backbone(backbone, dtype=None) -> int:
    """Hook every adapted backbone linear; returns how many. A forward on the backbone then
    checks, once, that every hook ran (a linear sglang calls some other way would otherwise
    silently render the base voice)."""
    adapter = _adapter()
    if adapter is None:
        return 0
    modules = {}
    for name, module in backbone.named_modules():
        found = _MODULE_NAME.search(name)
        if found:
            modules[(int(found.group(1)), found.group(2))] = module
    dtype = _activation_dtype(modules, dtype)
    first = next(backbone.parameters(), None)
    device = first.device if first is not None else torch.device("cpu")
    paths = plan_backbone(adapter, modules, dtype, device)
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
        f"backbone: {len(paths)} sglang linears (rank {adapter.rank}, scale {adapter.scale:g}, "
        f"{dtype}) hooked, {total / 2 ** 20:.1f} MiB on {device}"
    )
    return len(paths)

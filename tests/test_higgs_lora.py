"""Higgs v3 LoRA adapters (opt-in alternative to a merged voice): the format and converter, the
installed sglang's fused-row placement, the sglang runtime's math (torch on the CPU), the env patch
applied to copies of the installed model.py, the hot swap's buffer stability, the MLX wrappers'
math (numpy stand-ins for MLX), the manifest arm and the engines' adapterDir rules.

Nothing here loads a model or touches a GPU. Tests that read the real adapters / installed
files skip when the machine does not have them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
safetensors_numpy = pytest.importorskip("safetensors.numpy")

from crucible import envpatches, higgslora  # noqa: E402
from crucible.voices import VoiceError, parse_voice, voice_document  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WORKER_ROOT = ROOT / "crucible/jobs/tts/higgs"
PATCHES = ROOT / "crucible/envs/tts/patches"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "sglang_omni_0.1.4_higgs_tts"
CAMPAIGNS = Path("E:/training/_campaigns")
REAL_ADAPTERS = {
    "deathstalker": "2026-10-08-ds-v16/runs/ds_v16/ckpt-3013",
    "mistborn": "2026-10-09-mb-v18/runs/mb_v18/ckpt-1900",
    "thirdreich": "2026-09-29-tr-v4-nobed/runs/tr_v4nb/ckpt-9040",
    "sigma": "2026-09-27-sigma-v2/runs/sigma_v2/ckpt-4092",
}
VOICES = Path("//wsl.localhost/Ubuntu/home/telltale/.crucible/voices")
INSTALLED_SGLANG = Path(
    "//wsl.localhost/Ubuntu/home/telltale/.crucible/envs/tts-higgs-v3/lib/python3.12/site-packages")
PIN = "bosonai/higgs-tts-3-4b@239f63fb7b02b1aa085f98d9efae5e35cc5523e8"

if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

fmt = higgslora._format_module()


def load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_counter = [0]


def load_runtime():
    """A fresh copy of the env patch's runtime (it keeps module-level state)."""
    _counter[0] += 1
    return load_by_path(f"crucible_higgs_lora_runtime_{_counter[0]}", PATCHES / "crucible_higgs_lora.py")


# ---- a tiny Qwen3-shaped model ----------------------------------------------------------------

#: hidden, q rows (heads * head_dim), kv rows, intermediate, layers: Higgs v3's own, and a toy.
REAL = dict(hidden=2560, q=4096, kv=1024, inter=9728)
TOY = dict(hidden=16, q=16, kv=8, inter=24)


def module_shapes(d: dict) -> dict:
    """(in, out) of each projection."""
    return {
        "self_attn.q_proj": (d["hidden"], d["q"]), "self_attn.k_proj": (d["hidden"], d["kv"]),
        "self_attn.v_proj": (d["hidden"], d["kv"]), "self_attn.o_proj": (d["q"], d["hidden"]),
        "mlp.gate_proj": (d["hidden"], d["inter"]), "mlp.up_proj": (d["hidden"], d["inter"]),
        "mlp.down_proj": (d["inter"], d["hidden"]),
    }


def write_adapter(directory: Path, *, dims=TOY, layers=2, rank=4, alpha=8.0, seed=0, pin=PIN,
                  only=None) -> dict:
    """An adapter directory in Crucible's Higgs format; returns {module: (A, B)} (float32)."""
    rng = np.random.default_rng(seed)
    tensors, targets, made = {}, {}, {}
    for layer in range(layers):
        for part, (n_in, n_out) in module_shapes(dims).items():
            if only is not None and part not in only:
                continue
            module = f"body.layers.{layer}.{part}"
            a = (rng.standard_normal((rank, n_in)) / np.sqrt(n_in)).astype(np.float32)
            b = (rng.standard_normal((n_out, rank)) * 0.2).astype(np.float32)
            tensors[f"{module}.lora_A"], tensors[f"{module}.lora_B"] = a, b
            targets[module] = {"in": n_in, "out": n_out}
            made[module] = (a, b)
    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / "adapter.safetensors"
    safetensors_numpy.save_file(tensors, str(weights), metadata={"format": "pt"})
    meta = {
        "format": fmt.FORMAT, "version": 1, "rank": rank, "alpha": alpha, "scale": alpha / rank,
        "dtype": "float32", "targets": targets, "bases": {"cuda-linux": pin, "mlx-darwin": pin},
        "trained_against": "cuda-linux", "voice": directory.name, "sha256": fmt.sha256_file(str(weights)),
    }
    (directory / "adapter.json").write_text(json.dumps(meta), encoding="utf-8")
    return made


class Lin(torch.nn.Module):
    """What sglang's linears look like to a hook: weight [out, in], forward returns
    (output, bias)."""

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x, **_):
        return torch.nn.functional.linear(x, self.weight), None


class Attn(torch.nn.Module):
    def __init__(self, qkv, o):
        super().__init__()
        self.qkv_proj, self.o_proj = Lin(qkv), Lin(o)


class Mlp(torch.nn.Module):
    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up_proj, self.down_proj = Lin(gate_up), Lin(down)


class Layer(torch.nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.self_attn = Attn(parts["qkv"], parts["o"])
        self.mlp = Mlp(parts["gate_up"], parts["down"])


class Backbone(torch.nn.Module):
    """Qwen3Model's wiring in miniature: every one of the eight linears per layer matters to
    the output (k and v through a side term), so a dead hook changes it."""

    def __init__(self, layer_parts, dims):
        super().__init__()
        self.layers = torch.nn.ModuleList(Layer(p) for p in layer_parts)
        self.dims = dims

    def forward(self, x):
        d = self.dims
        for layer in self.layers:
            qkv, _ = layer.self_attn.qkv_proj(x)
            o, _ = layer.self_attn.o_proj(torch.tanh(qkv[:, : d["q"]]))
            x = x + o + 0.05 * qkv[:, d["q"]:].sum(dim=-1, keepdim=True)
            gate_up, _ = layer.mlp.gate_up_proj(x)
            gate, up = gate_up[:, : d["inter"]], gate_up[:, d["inter"]:]
            down, _ = layer.mlp.down_proj(torch.nn.functional.silu(gate) * up)
            x = x + down
        return x


def random_base(dims, layers, seed=1, dtype=torch.float32, scale=0.2):
    g = torch.Generator().manual_seed(seed)
    shapes = module_shapes(dims)
    out = []
    for _ in range(layers):
        out.append({part: (torch.randn(n_out, n_in, generator=g) * scale).to(dtype)
                    for part, (n_in, n_out) in shapes.items()})
    return out


def fuse(per_projection: dict) -> dict:
    return {
        "qkv": torch.cat([per_projection[p] for p in
                          ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")], dim=0),
        "o": per_projection["self_attn.o_proj"],
        "gate_up": torch.cat([per_projection["mlp.gate_proj"], per_projection["mlp.up_proj"]], dim=0),
        "down": per_projection["mlp.down_proj"],
    }


def merged_parts(base, made, scale, dims, layers):
    """float32 per-layer fused weights with W + scale * B @ A merged in (what a merged
    checkpoint holds, in row order q,k,v / gate,up)."""
    out = []
    for layer in range(layers):
        merged = {}
        for part in module_shapes(dims):
            a, b = made[f"body.layers.{layer}.{part}"]
            merged[part] = base[layer][part].float() + scale * (torch.from_numpy(b) @ torch.from_numpy(a))
        out.append(fuse(merged))
    return out


# ---- the format and the converter on the real files ----------------------------------------------


def real(name: str) -> Path:
    path = CAMPAIGNS / REAL_ADAPTERS[name]
    if not (path / "adapter_model.safetensors").is_file():
        pytest.skip(f"{path} is not on this machine")
    return path


@pytest.mark.parametrize("name", sorted(REAL_ADAPTERS))
def test_every_real_adapter_is_the_same_shape_of_thing(name: str) -> None:
    path = real(name)
    config = fmt.read_peft_config(str(path))
    assert (config["r"], config["lora_alpha"], config["bias"]) == (32, 64, "none")
    header = fmt.safetensors_header(str(path / "adapter_model.safetensors"))
    header.pop("__metadata__", None)
    assert len(header) == 504 and {e["dtype"] for e in header.values()} == {"F32"}
    modules = {fmt.canonical_name(key)[0] for key in header}
    assert len(modules) == 252
    assert {fmt.check_module(m)[0] for m in modules} == set(range(36))


def test_the_real_deathstalker_adapter_converts_exactly(tmp_path: Path) -> None:
    path = real("deathstalker")
    out = tmp_path / "ds"
    fmt.convert(str(path), str(out), base_pin=PIN, voice="deathstalker", step=3013, say=lambda _: None)
    adapter = fmt.load_adapter(str(out), check_sha=True)
    assert (adapter.rank, adapter.alpha, adapter.scale, adapter.dtype) == (32, 64.0, 2.0, "float32")
    assert len(adapter.targets) == 252
    assert adapter.targets["body.layers.17.self_attn.q_proj"] == {"in": 2560, "out": 4096}
    assert adapter.targets["body.layers.35.mlp.down_proj"] == {"in": 9728, "out": 2560}
    assert fmt.base_pin(adapter.meta) == PIN and fmt.pin_revision(PIN) == "239f63fb7b02b1aa085f98d9efae5e35cc5523e8"
    text_config = {"hidden_size": 2560, "num_hidden_layers": 36, "num_attention_heads": 32,
                   "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 9728}
    fmt.check_geometry(adapter, text_config)
    wrong = dict(text_config, intermediate_size=9216)
    with pytest.raises(fmt.AdapterError, match="the base wants"):
        fmt.check_geometry(adapter, wrong)
    # the tensors are the PEFT file's, renamed and nothing else
    from safetensors import safe_open

    with safe_open(str(path / "adapter_model.safetensors"), framework="np") as source, \
            safe_open(str(out / "adapter.safetensors"), framework="np") as made:
        for peft, ours in (
            ("base_model.model.layers.17.self_attn.k_proj.lora_B.weight",
             "body.layers.17.self_attn.k_proj.lora_B"),
            ("base_model.model.layers.3.mlp.up_proj.lora_A.weight", "body.layers.3.mlp.up_proj.lora_A"),
        ):
            assert np.array_equal(source.get_tensor(peft), made.get_tensor(ours))
    assert 264_000_000 < adapter.bytes_at(4) < 264_400_000        # the PEFT file is 264,305,872


@pytest.mark.parametrize("breakage,message", [
    ({"use_dora": True}, "use_dora"),
    ({"use_rslora": True}, "use_rslora"),
    ({"bias": "all"}, "bias"),
    ({"rank_pattern": {"q_proj": 8}}, "rank_pattern"),
    ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
    ({"target_modules": ["q_proj", "lm_head"]}, "not backbone projections"),
])
def test_a_peft_adapter_that_is_not_plain_lora_is_refused(tmp_path: Path, breakage, message) -> None:
    peft = tmp_path / "peft"
    peft.mkdir()
    config = {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none",
              "target_modules": ["q_proj"], **breakage}
    (peft / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(fmt.AdapterError, match=message):
        fmt.read_peft_config(str(peft))


def test_the_converter_maps_a_toy_peft_file_and_refuses_a_stray_tensor(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    peft = tmp_path / "peft"
    peft.mkdir()
    tensors = {}
    for layer in range(2):
        for part, (n_in, n_out) in module_shapes(TOY).items():
            base = f"base_model.model.layers.{layer}.{part}"
            tensors[f"{base}.lora_A.weight"] = rng.standard_normal((4, n_in)).astype(np.float32)
            tensors[f"{base}.lora_B.weight"] = rng.standard_normal((n_out, 4)).astype(np.float32)
    safetensors_numpy.save_file(tensors, str(peft / "adapter_model.safetensors"))
    (peft / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "bias": "none", "use_dora": False,
         "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}),
        encoding="utf-8")
    result = fmt.convert(str(peft), str(tmp_path / "out"), base_pin=PIN, say=lambda _: None)
    assert result["targets"] == 14
    adapter = fmt.load_adapter(str(tmp_path / "out"), check_sha=True)
    assert adapter.scale == 2.0 and adapter.parameter_count() == sum(
        4 * (i + o) for i, o in list(module_shapes(TOY).values()) * 2)
    tensors["base_model.model.layers.0.self_attn.q_proj.lora_embedding_A"] = np.zeros((1, 1), np.float32)
    safetensors_numpy.save_file(tensors, str(peft / "adapter_model.safetensors"))
    with pytest.raises(fmt.AdapterError, match="not one this converter knows"):
        fmt.convert(str(peft), str(tmp_path / "out2"), base_pin=PIN, say=lambda _: None)
    with pytest.raises(fmt.AdapterError, match="REPO@REVISION"):
        fmt.convert(str(peft), str(tmp_path / "out3"), base_pin="239f63fb", say=lambda _: None)


def test_a_damaged_adapter_is_refused_by_name(tmp_path: Path) -> None:
    write_adapter(tmp_path / "a")
    meta_path = tmp_path / "a" / "adapter.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for change, message in (
        ({"scale": 3.0}, "not alpha / rank"),
        ({"dtype": "float16"}, "not float32 or bfloat16"),
        ({"sha256": "0" * 64}, "hashes"),
        ({"targets": {"body.layers.0.lm_head": {"in": 1, "out": 1}}}, "not a Higgs v3 backbone module"),
    ):
        meta_path.write_text(json.dumps({**meta, **change}), encoding="utf-8")
        with pytest.raises(fmt.AdapterError, match=message):
            fmt.load_adapter(str(tmp_path / "a"), check_sha=True)


def real_tensor(directory: Path, name: str):
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    with safe_open(str(directory / index["weight_map"][name]), framework="pt") as handle:
        return handle.get_tensor(name)


@pytest.mark.parametrize("voice", ["deathstalker", "sigma"])
def test_the_merged_checkpoint_is_the_pinned_base_plus_this_adapter(voice: str) -> None:
    """THE BASE, PROVED ON THE BYTES: the installed merged voice's weights are the installed
    higgs-default weights (the pinned revision) plus scale * B @ A of the adapter the merge
    manifest names, row for row, for the projections that exercise every row-order case."""
    merged_dir, base_dir = VOICES / voice / "cuda-linux", VOICES / "higgs-default" / "cuda-linux"
    run = {"deathstalker": "deathstalker", "sigma": "sigma"}[voice]
    if not (merged_dir / "merge_manifest.json").is_file() or not (base_dir / "model.safetensors.index.json").is_file():
        pytest.skip("the installed voices are not reachable")
    path = real(run)
    pull = json.loads((base_dir / "crucible-pull.json").read_text(encoding="utf-8"))
    assert pull["revision"] == fmt.pin_revision(PIN)
    manifest = json.loads((merged_dir / "merge_manifest.json").read_text(encoding="utf-8"))
    assert Path(manifest["snapshot"]).name == pull["revision"]
    assert Path(manifest["lora"]).name == path.name
    from safetensors import safe_open

    with safe_open(str(path / "adapter_model.safetensors"), framework="pt") as peft:
        for part in ("self_attn.q_proj", "self_attn.k_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            layer = 5
            name = f"body.layers.{layer}.{part}.weight"
            key = f"base_model.model.layers.{layer}.{part}"
            a, b = peft.get_tensor(f"{key}.lora_A.weight"), peft.get_tensor(f"{key}.lora_B.weight")
            base, merged = real_tensor(base_dir, name).float(), real_tensor(merged_dir, name).float()
            expected = (base + 2.0 * (b @ a)).to(torch.bfloat16).float()      # the merge's own rounding
            moved = (merged - base).norm()
            assert moved > 0
            # what is left is the order the merge added in: a hair, against the delta it must
            # reproduce (a different base or a different scale is orders of magnitude more)
            assert (merged - expected).norm() / moved < 0.01, (voice, part)


# ---- the numeric equivalence: merged W + s B A  ==  base + the hook --------------------------------


def hooked_model(rt, base, dims, layers, directory: Path, dtype=torch.float32):
    backbone = Backbone([fuse(layer) for layer in base], dims)
    backbone.to(dtype)
    import os

    os.environ[rt.ENV] = str(directory)
    try:
        count = rt.attach_backbone(backbone)
    finally:
        os.environ.pop(rt.ENV, None)
    return backbone, count


def test_the_hooks_equal_the_merged_weights_at_toy_shapes(tmp_path: Path) -> None:
    rt = load_runtime()
    made = write_adapter(tmp_path / "ad", layers=2, rank=4, alpha=8.0)      # scale 2
    base = random_base(TOY, 2)
    backbone, count = hooked_model(rt, base, TOY, 2, tmp_path / "ad")
    assert count == 8                                  # qkv, o, gate_up, down per layer
    reference = Backbone(merged_parts(base, made, 2.0, TOY, 2), TOY)
    plain = Backbone([fuse(layer) for layer in base], TOY)
    x = torch.randn(5, TOY["hidden"], generator=torch.Generator().manual_seed(9))
    got, want = backbone(x), reference(x)           # the first forward runs the all-hooks check
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    assert (plain(x) - want).abs().max() > 1e-2       # and the adapter is not a no-op
    assert torch.allclose(backbone(x[:1]), reference(x[:1]), atol=1e-4, rtol=1e-4)


def hook_one(rt, adapter, weight, part_group, dtype):
    """One fused linear hooked by the runtime's own plan, outside any model."""
    layer = 0
    lin = Lin(weight.to(dtype))
    modules = {(layer, part_group): lin}
    paths = rt.plan_backbone(adapter, modules, dtype, torch.device("cpu"), 32)
    ((module, path),) = paths.values()
    module.register_forward_hook(rt._make_hook(path, set()))
    return lin


@pytest.mark.parametrize("group,parts", [
    ("self_attn.qkv_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("mlp.gate_up_proj", ("mlp.gate_proj", "mlp.up_proj")),
    ("self_attn.o_proj", ("self_attn.o_proj",)),
    ("mlp.down_proj", ("mlp.down_proj",)),
])
def test_the_hooks_equal_the_merged_weights_at_real_shapes_in_bf16(tmp_path: Path, group, parts) -> None:
    rt = load_runtime()
    made = write_adapter(tmp_path / "ad", dims=REAL, layers=1, rank=32, alpha=64.0, only=set(parts))
    adapter = rt.Adapter(str(tmp_path / "ad"))
    shapes = module_shapes(REAL)
    g = torch.Generator().manual_seed(5)
    separate = {p: torch.randn(shapes[p][1], shapes[p][0], generator=g) * 0.02 for p in parts}
    x = (torch.randn(7, shapes[parts[0]][0], generator=g)).to(torch.bfloat16)
    merged = torch.cat([separate[p].to(torch.bfloat16).float()
                        + 2.0 * (torch.from_numpy(made[f"body.layers.0.{p}"][1])
                                 @ torch.from_numpy(made[f"body.layers.0.{p}"][0])) for p in parts])
    want = x.float() @ merged.t()
    # the full output, over a random base
    lin = hook_one(rt, adapter, torch.cat([separate[p] for p in parts]), group, torch.bfloat16)
    got = lin(x)[0].float()
    assert (got - want).norm() / want.norm() < 1.5e-2
    # the low-rank path alone (a zero base), against the fp32 delta: the bf16 factors' own error
    lin = hook_one(rt, adapter, torch.zeros(merged.shape), group, torch.bfloat16)
    delta = x.float() @ (merged - torch.cat([separate[p].to(torch.bfloat16).float() for p in parts])).t()
    assert (lin(x)[0].float() - delta).norm() / delta.norm() < 1.5e-2


# ---- the fused-row placement, mirrored from the installed sglang ---------------------------------


def excerpt() -> str:
    return (FIXTURES / "sglang_0.5.18_qwen3_rows.txt").read_text(encoding="utf-8")


def mirrored_loader(dims, heads, kv_heads, head, parts, shards):
    """sglang's loaders, as the excerpt shows them: QKVParallelLinear narrows q at 0, k at
    num_heads*head_size, v at (num_heads+num_kv_heads)*head_size; MergedColumnParallelLinear
    narrows shard i at sum(output_sizes[:i]). `shards` maps a checkpoint projection to its
    weight; the result is the fused parameter."""
    if parts[0].endswith("q_proj"):
        offsets = {"self_attn.q_proj": 0, "self_attn.k_proj": heads * head,
                   "self_attn.v_proj": (heads + kv_heads) * head}
        total = (heads + 2 * kv_heads) * head
    else:
        sizes = [shards[p].shape[0] for p in parts]
        offsets = {p: sum(sizes[:i]) for i, p in enumerate(parts)}
        total = sum(sizes)
    param = torch.zeros(total, next(iter(shards.values())).shape[1])
    for p in parts:
        rows = shards[p].shape[0]
        param.narrow(0, offsets[p], rows).copy_(shards[p])
    return param


def test_the_excerpt_says_what_the_row_order_tests_assume() -> None:
    text = excerpt()
    for line in ('("qkv_proj", "q_proj", "q")', '("qkv_proj", "k_proj", "k")', '("qkv_proj", "v_proj", "v")',
                 '("gate_up_proj", "gate_proj", 0)', '("gate_up_proj", "up_proj", 1)',
                 "qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)",
                 '"k": self.num_heads * self.head_size,',
                 '"v": (self.num_heads + self.num_kv_heads) * self.head_size,',
                 "shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size",
                 "gate_up, _ = self.gate_up_proj(x)"):
        assert line in text, line
    installed = INSTALLED_SGLANG / "sglang/srt/layers/linear.py"
    if installed.is_file():
        body = installed.read_text(encoding="utf-8")
        assert '"k": self.num_heads * self.head_size,' in body
        assert "shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size" in body
        loader = (INSTALLED_SGLANG / "sglang/srt/models/qwen3.py").read_text(encoding="utf-8")
        assert '("qkv_proj", "q_proj", "q"),\n            ("qkv_proj", "k_proj", "k"),\n' \
               '            ("qkv_proj", "v_proj", "v"),\n            ("gate_up_proj", "gate_proj", 0),\n' \
               '            ("gate_up_proj", "up_proj", 1),' in loader


def test_the_runtimes_groups_are_the_loaders_stacking_order() -> None:
    rt = load_runtime()
    assert dict(rt.GROUPS)["self_attn.qkv_proj"] == ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
    assert dict(rt.GROUPS)["mlp.gate_up_proj"] == ("mlp.gate_proj", "mlp.up_proj")
    assert tuple(rt.GROUPS) == tuple(fmt.FUSED_GROUPS)


def test_b_rows_land_where_the_loader_puts_the_checkpoint_rows(tmp_path: Path) -> None:
    """The adapter hook's column ranges for q/k/v and gate/up are the loader's row blocks, at the
    real geometry (32 heads, 8 kv heads, head 128, intermediate 9728), and at a toy one: build
    the fused weight the way the loader does from W + s B A per projection, and the hook path
    on the fused base must reproduce it."""
    rt = load_runtime()
    made = write_adapter(tmp_path / "real", dims=REAL, layers=1, rank=2, alpha=4.0,
                         only={"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                               "mlp.gate_proj", "mlp.up_proj"})
    adapter = rt.Adapter(str(tmp_path / "real"))
    modules = {(0, "self_attn.qkv_proj"): Lin(torch.zeros(6144, 2560)),
               (0, "mlp.gate_up_proj"): Lin(torch.zeros(19456, 2560))}
    paths = rt.plan_backbone(adapter, modules, torch.float32, torch.device("cpu"), 32)
    qkv, gate_up = paths["layers.0.self_attn.qkv_proj"][1], paths["layers.0.mlp.gate_up_proj"][1]
    assert [(s[0], s[1]) for s in qkv.shards] == [(0, 4096), (4096, 5120), (5120, 6144)]
    assert [(s[0], s[1]) for s in gate_up.shards] == [(0, 9728), (9728, 19456)]
    assert [(s[2], s[3]) for s in qkv.shards] == [(0, 32), (32, 64), (64, 96)]      # A_cat row blocks
    # toy: loader-built fused merged weight == fused base + hook
    base = random_base(TOY, 1)[0]
    x = torch.randn(6, TOY["hidden"])
    qkv_parts = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
    gate_up_parts = ("mlp.gate_proj", "mlp.up_proj")
    qkv_shards = None
    for label, parts, group in (("qkv", qkv_parts, "self_attn.qkv_proj"),
                                ("gu", gate_up_parts, "mlp.gate_up_proj")):
        toy = write_adapter(tmp_path / label, dims=TOY, layers=1, rank=3, alpha=6.0, seed=7, only=set(parts))
        shards = {p: base[p] + 2.0 * (torch.from_numpy(toy[f"body.layers.0.{p}"][1])
                                      @ torch.from_numpy(toy[f"body.layers.0.{p}"][0])) for p in parts}
        fused_merged = mirrored_loader(TOY, 4, 2, 4, parts, shards)
        fused_base = mirrored_loader(TOY, 4, 2, 4, parts, {p: base[p] for p in parts})
        lin = hook_one(rt, rt.Adapter(str(tmp_path / label)), fused_base, group, torch.float32)
        assert torch.allclose(lin(x)[0], x @ fused_merged.t(), atol=1e-4), label
        if label == "qkv":
            qkv_shards = shards
    # a swapped order would NOT match the loader's (so the check above has teeth)
    wrong = torch.cat([qkv_shards["self_attn.q_proj"], qkv_shards["self_attn.v_proj"],
                       qkv_shards["self_attn.k_proj"]])
    assert not torch.allclose(wrong, mirrored_loader(TOY, 4, 2, 4, qkv_parts, qkv_shards))


# ---- the all-hooks check ---------------------------------------------------------------------------


def test_a_linear_the_backbone_never_calls_fails_the_forward_loudly(tmp_path: Path) -> None:
    rt = load_runtime()
    write_adapter(tmp_path / "ad", layers=1)
    base = random_base(TOY, 1)

    class Skips(Backbone):
        def forward(self, x):        # a packed path that never calls o_proj
            qkv, _ = self.layers[0].self_attn.qkv_proj(x)
            gate_up, _ = self.layers[0].mlp.gate_up_proj(x)
            down, _ = self.layers[0].mlp.down_proj(gate_up[:, : self.dims["inter"]])
            return down

    import os

    model = Skips([fuse(base[0])], TOY)
    os.environ[rt.ENV] = str(tmp_path / "ad")
    try:
        rt.attach_backbone(model)
    finally:
        os.environ.pop(rt.ENV, None)
    with pytest.raises(RuntimeError, match=r"did not run on 1 of 4 .*o_proj"):
        model(torch.randn(3, TOY["hidden"]))


# ---- hot swap: the buffers do not move -----------------------------------------------------------------


def buffers(rt):
    out = {}
    for name, (_, path) in rt._state["paths"].items():
        out[name] = [path.a_t.data_ptr()] + [s[4].data_ptr() for s in path.shards]
    return out


def test_a_swap_copies_into_the_same_buffers_and_renders_the_new_voice(tmp_path: Path) -> None:
    rt = load_runtime()
    made_a = write_adapter(tmp_path / "a", rank=4, alpha=8.0, seed=1)
    made_b = write_adapter(tmp_path / "b", rank=2, alpha=8.0, seed=2)        # scale 4, lower rank
    base = random_base(TOY, 2)
    backbone, _ = hooked_model(rt, base, TOY, 2, tmp_path / "a")
    x = torch.randn(4, TOY["hidden"], generator=torch.Generator().manual_seed(4))
    backbone(x)
    before = buffers(rt)
    shapes = {n: (p.a_t.shape, [s[4].shape for s in p.shards]) for n, (_, p) in rt._state["paths"].items()}
    facts = rt.swap(str(tmp_path / "b"))
    assert facts["rank"] == 2 and facts["capacity"] == 32 and facts["backbone"] == 8
    assert buffers(rt) == before                                              # NOT reallocated
    assert shapes == {n: (p.a_t.shape, [s[4].shape for s in p.shards]) for n, (_, p) in rt._state["paths"].items()}
    ref_b = Backbone(merged_parts(base, made_b, 4.0, TOY, 2), TOY)
    assert torch.allclose(backbone(x), ref_b(x), atol=1e-4, rtol=1e-4)
    rt.swap(str(tmp_path / "a"))
    ref_a = Backbone(merged_parts(base, made_a, 2.0, TOY, 2), TOY)
    assert torch.allclose(backbone(x), ref_a(x), atol=1e-4, rtol=1e-4)
    assert buffers(rt) == before


def test_a_swap_to_an_adapter_with_fewer_modules_zeroes_the_rest(tmp_path: Path) -> None:
    rt = load_runtime()
    write_adapter(tmp_path / "a", seed=1)
    write_adapter(tmp_path / "attn", seed=2, only={"self_attn.q_proj", "self_attn.k_proj",
                                                     "self_attn.v_proj", "self_attn.o_proj"})
    base = random_base(TOY, 2)
    backbone, _ = hooked_model(rt, base, TOY, 2, tmp_path / "a")
    backbone(torch.randn(2, TOY["hidden"]))
    rt.swap(str(tmp_path / "attn"))
    for name, (_, path) in rt._state["paths"].items():
        if "mlp" in name:
            assert not path.a_t.any() and not any(s[4].any() for s in path.shards)
        else:
            assert path.a_t.any()


def test_a_swap_that_cannot_fit_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    rt = load_runtime()
    write_adapter(tmp_path / "a", seed=1)
    base = random_base(TOY, 2)
    backbone, _ = hooked_model(rt, base, TOY, 2, tmp_path / "a")
    x = torch.randn(3, TOY["hidden"])
    first = backbone(x)
    snapshot = {n: p.a_t.clone() for n, (_, p) in rt._state["paths"].items()}
    cases = {
        "other base": (dict(pin=PIN.replace("239f63fb", "00000000")), "trained against"),
        "too big": (dict(rank=40, alpha=80.0), "above the 32"),
        "other shape": (dict(dims=dict(TOY, inter=28)), "another shape"),
        "more layers": (dict(layers=3), "no hook was built for"),
    }
    for label, (kwargs, why) in cases.items():
        write_adapter(tmp_path / label.replace(" ", "-"), seed=5, **kwargs)
        with pytest.raises(rt.SwapRefused, match=why):
            rt.swap(str(tmp_path / label.replace(" ", "-")))
    assert torch.equal(backbone(x), first)
    assert all(torch.equal(snapshot[n], p.a_t) for n, (_, p) in rt._state["paths"].items())


def test_the_mailbox_serves_a_swap_request_to_the_servers_backend(tmp_path: Path, monkeypatch) -> None:
    """The server's own watcher thread, driven by sgl_served's `swap_adapter`: request file in,
    result file out, the buffers swapped, an open request refused."""
    from crucible_higgs.engine.higgs import sgl_served

    monkeypatch.setattr(sgl_served, "_guest_form", lambda path: path)
    rt = load_runtime()
    write_adapter(tmp_path / "a", seed=1)
    made_b = write_adapter(tmp_path / "b", seed=2)
    base = random_base(TOY, 2)
    backbone, _ = hooked_model(rt, base, TOY, 2, tmp_path / "a")
    x = torch.randn(3, TOY["hidden"])
    backbone(x)
    backend = sgl_served.HiggsSglServedBackend.__new__(sgl_served.HiggsSglServedBackend)
    backend.lora_dir = str(tmp_path / "a")
    backend.swap_dir = str(tmp_path / "mailbox")
    backend._swap_lock = threading.Lock()
    backend._open_requests = 0
    backend._swapping = False
    backend._swap_serial = 0
    backend._proc = types.SimpleNamespace(poll=lambda: None, returncode=None)
    stop = threading.Event()
    watcher = threading.Thread(target=rt.serve_swap_requests, args=(backend.swap_dir, stop, 0.01), daemon=True)
    (tmp_path / "mailbox").mkdir()
    watcher.start()
    try:
        answer = backend.swap_adapter(str(tmp_path / "b"), timeout=30)
        assert answer["ok"] and answer["rank"] == 4 and backend.lora_dir == str(tmp_path / "b")
        ref_b = Backbone(merged_parts(base, made_b, 2.0, TOY, 2), TOY)
        assert torch.allclose(backbone(x), ref_b(x), atol=1e-4, rtol=1e-4)
        write_adapter(tmp_path / "bad", pin=PIN.replace("239f63fb", "11111111"))
        with pytest.raises(sgl_served.lora.SwapRefused, match="trained against"):
            backend.swap_adapter(str(tmp_path / "bad"), timeout=30)
        backend._open_requests = 1
        with pytest.raises(sgl_served.HiggsServerError, match="between requests"):
            backend.swap_adapter(str(tmp_path / "a"), timeout=30)
        backend._open_requests = 0
        real_dir, backend.swap_dir = backend.swap_dir, str(tmp_path / "no-mailbox")
        with pytest.raises(sgl_served.lora.SwapRefused, match="no swap mailbox"):    # patch not applied
            backend.swap_adapter(str(tmp_path / "a"), timeout=30)
        backend.swap_dir = real_dir
        backend._proc = None
        with pytest.raises(sgl_served.lora.SwapRefused, match="not running an adapter voice"):
            backend.swap_adapter(str(tmp_path / "a"), timeout=30)
    finally:
        stop.set()
        watcher.join(5)


# ---- the launch carries the adapter -------------------------------------------------------------------


def test_the_launch_states_the_adapter_and_a_merged_launch_clears_it(tmp_path: Path, monkeypatch) -> None:
    from crucible_higgs.engine.higgs import sgl_served

    monkeypatch.setattr(sgl_served, "_guest_form", lambda path: path)
    monkeypatch.delenv(sgl_served.BASE_URL_ENV, raising=False)
    monkeypatch.delenv(sgl_served.SERVE_SCRIPT_ENV, raising=False)
    monkeypatch.setenv("HIGGS_CONTEXT_LENGTH", "4096")
    adapter = tmp_path / "ad"
    write_adapter(adapter)
    lora = sgl_served.HiggsSglServedBackend(checkpoint_dir="/base", lora_dir=str(adapter), concurrency=4)
    exports = lora._launch_exports()
    import shlex

    assert f"HIGGS_SGL_LORA={shlex.quote(str(adapter))}" in exports and "HIGGS_SGL_SWAP_DIR=" in exports
    assert "HIGGS_MODEL_DIR=/base" in exports and "unset HIGGS_SGL_LORA" not in exports
    merged = sgl_served.HiggsSglServedBackend(checkpoint_dir="/merged", concurrency=4)
    assert "unset HIGGS_SGL_LORA HIGGS_SGL_SWAP_DIR;" in merged._launch_exports()
    assert "HIGGS_SGL_LORA=" not in merged._launch_exports()
    with pytest.raises(ValueError, match="needs the base weights"):
        sgl_served.HiggsSglServedBackend(lora_dir=str(adapter), concurrency=4)
    monkeypatch.setenv(sgl_served.BASE_URL_ENV, "http://127.0.0.1:1")
    with pytest.raises(ValueError, match="ATTACHED server"):
        sgl_served.HiggsSglServedBackend(checkpoint_dir="/base", lora_dir=str(adapter), concurrency=4)


# ---- the env patch on copies of the installed model.py -------------------------------------------------

REL = "lib/python3.12/site-packages/sglang_omni/models/higgs_tts"
STOCK = FIXTURES / "model.py.txt"
STALL_GUARDED = FIXTURES / "model.stall_guarded.py.txt"


def make_env(tmp: Path, source: Path = STALL_GUARDED, version: str = "0.1.4") -> Path:
    env = tmp / "env"
    package = env / REL
    package.mkdir(parents=True)
    (env / "lib/python3.12/site-packages/sglang_omni/__init__.py").write_text(
        f'__version__ = "{version}"\n', encoding="utf-8")
    with open(package / "model.py", "w", encoding="utf-8", newline="") as handle:
        handle.write(source.read_text(encoding="utf-8"))
    return env


def run_patch(env: Path, script: str = envpatches.HIGGS_LORA_SCRIPT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(PATCHES / script), str(env)],
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("source", [STOCK, STALL_GUARDED], ids=["stock", "stall-guarded"])
def test_the_patch_applies_to_the_installed_model_file(tmp_path: Path, source: Path) -> None:
    env = make_env(tmp_path, source)
    done = run_patch(env)
    assert done.returncode == 0 and "PATCHED " in done.stdout, done.stderr
    package = env / REL
    body = (package / "model.py").read_text(encoding="utf-8")
    compile(body, "model.py", "exec")
    assert body.count(envpatches.HIGGS_LORA_TAG) == 3
    stock = source.read_text(encoding="utf-8")
    kept = [line for line in body.splitlines() if envpatches.HIGGS_LORA_TAG not in line]
    assert kept == stock.splitlines()                         # the stock file plus exactly its lines
    assert body.index("from sglang_omni.models.higgs_tts import crucible_lora") < body.index(
        "class HiggsTTSModel")
    assert body.index("hidden_states = self.backbone.model(") < body.index(
        "crucible_lora.debug_capture(self, hidden_states, is_decode, forward_batch)") < body.index(
        "if (\n            not is_decode")
    assert body.index("self.backbone.load_weights(iter(backbone_weights))") < body.index(
        "crucible_lora.attach_backbone(self.backbone.model)")
    runtime = (package / "crucible_lora.py").read_text(encoding="utf-8")
    assert runtime == (PATCHES / "crucible_higgs_lora.py").read_text(encoding="utf-8")
    assert envpatches.HIGGS_LORA_RUNTIME_MARKER in runtime
    assert (package / "model.py.orig").read_text(encoding="utf-8") == stock
    rows = envpatches.check_patches(env, {"sglang-omni": "0.1.4"}, patches=envpatches.HIGGS_LORA_PATCHES)
    assert {row["status"] for row in rows} == {envpatches.APPLIED}


def test_the_patch_coexists_with_the_stall_guard_in_either_order(tmp_path: Path) -> None:
    for order in ("guard-first", "lora-first"):
        env = tmp_path / order
        package = env / "env" / REL
        package.mkdir(parents=True)
        (env / "env/lib/python3.12/site-packages/sglang_omni/__init__.py").write_text(
            '__version__ = "0.1.4"\n', encoding="utf-8")
        for name in ("model", "model_runner", "sampler"):
            with open(package / f"{name}.py", "w", encoding="utf-8", newline="") as handle:
                handle.write((FIXTURES / f"{name}.py.txt").read_text(encoding="utf-8"))
        scripts = [envpatches.STALL_GUARD_SCRIPT, envpatches.HIGGS_LORA_SCRIPT]
        for script in (scripts if order == "guard-first" else scripts[::-1]):
            done = run_patch(env / "env", script)
            assert done.returncode == 0 and "PATCHED" in done.stdout, (order, script, done.stderr)
        body = (package / "model.py").read_text(encoding="utf-8")
        compile(body, "model.py", "exec")
        assert envpatches.HIGGS_LORA_TAG in body and "crucible stall-guard" in body, order
        rows = envpatches.check_patches(
            env / "env", {"sglang-omni": "0.1.4"},
            patches=(*envpatches.STALL_GUARD_PATCHES, *envpatches.HIGGS_LORA_PATCHES))
        assert all(r["status"] in (envpatches.APPLIED, envpatches.NOT_APPLICABLE) for r in rows), (order, rows)


def test_the_patch_is_idempotent_refreshes_the_runtime_and_refuses_drift(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    assert run_patch(env).returncode == 0
    target = env / REL / "model.py"
    body = target.read_text(encoding="utf-8")
    again = run_patch(env)
    assert "ALREADY_PATCHED " in again.stdout and target.read_text(encoding="utf-8") == body
    (env / REL / "crucible_lora.py").write_text("# old runtime\n", encoding="utf-8")
    assert "RUNTIME_UPDATED " in run_patch(env).stdout
    rows = envpatches.check_patches(env, {"sglang-omni": "0.1.4"}, patches=envpatches.HIGGS_LORA_PATCHES)
    assert {r["status"] for r in rows} == {envpatches.APPLIED}
    (env / REL / "crucible_lora.py").write_text("# old runtime\n", encoding="utf-8")
    rows = envpatches.check_patches(env, {"sglang-omni": "0.1.4"}, patches=envpatches.HIGGS_LORA_PATCHES)
    assert envpatches.MISSING in {r["status"] for r in rows}          # a stale runtime is found
    other = make_env(tmp_path / "v", version="0.2.0")
    done = run_patch(other)
    assert done.returncode == 2 and "VERSION_MISMATCH" in done.stderr
    assert not (other / REL / "crucible_lora.py").exists()
    for anchor in ("self.backbone.load_weights(iter(backbone_weights))",
                   "            input_embeds,\n        )\n",
                   "from sglang_omni.models.higgs_tts.hf_config import HiggsMultimodalQwen3Config"):
        drift = make_env(tmp_path / f"d{abs(hash(anchor))}")
        path = drift / REL / "model.py"
        path.write_text(path.read_text(encoding="utf-8").replace(anchor, "# gone\n"), encoding="utf-8")
        before = path.read_text(encoding="utf-8")
        done = run_patch(drift)
        assert done.returncode == 2 and "ANCHOR_NOT_FOUND" in done.stderr, anchor
        assert path.read_text(encoding="utf-8") == before and not (drift / REL / "crucible_lora.py").exists()


def test_the_runtime_is_inert_without_its_variable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HIGGS_SGL_LORA", raising=False)
    rt = load_runtime()
    backbone = Backbone([fuse(random_base(TOY, 1)[0])], TOY)
    assert rt.attach_backbone(backbone) == 0 and not backbone.layers[0].self_attn.qkv_proj._forward_hooks
    monkeypatch.delenv("HIGGS_SGL_DEBUG_LOGITS", raising=False)
    assert rt.debug_capture(None, None, False, None) is None


def test_the_debug_dump_writes_the_last_rows_of_an_eager_prefill(tmp_path: Path, monkeypatch) -> None:
    rt = load_runtime()
    monkeypatch.setenv("HIGGS_SGL_DEBUG_LOGITS", str(tmp_path / "dump"))
    monkeypatch.setenv("HIGGS_SGL_DEBUG_ROWS", "3")
    owner = types.SimpleNamespace(modality_head=types.SimpleNamespace(weight=torch.randn(10, 16)))
    hidden = torch.randn(8, 16)
    rt.debug_capture(owner, hidden, True, types.SimpleNamespace(batch_size=1))       # decode: nothing
    assert not (tmp_path / "dump").exists()
    rt.debug_capture(owner, hidden, False, types.SimpleNamespace(batch_size=1))
    dumped = np.load(tmp_path / "dump" / "prefill-0000.npz")
    assert dumped["hidden"].shape == (3, 16) and dumped["logits"].shape == (3, 10)
    assert np.allclose(dumped["hidden"], hidden[-3:].numpy())


# ---- the MLX wrappers, with numpy stand-ins --------------------------------------------------------------


class NpLinear:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return x @ self.weight.T


class NpWrapper:
    def __init__(self, base, lora_a, lora_b, scale):
        self.base, self.lora_a, self.lora_b, self.scale = base, lora_a, lora_b, scale

    def __call__(self, x):
        y = self.base(x)
        return y + ((x @ self.lora_a.T) @ self.lora_b.T).astype(y.dtype)


def np_xp():
    """numpy as `mlx.core` for the wrappers' purposes (bf16 stands in as float32: the rounding
    is MLX's to do, the layout and the arithmetic are what is under test)."""
    return types.SimpleNamespace(zeros=np.zeros, concatenate=np.concatenate, float32=np.float32,
                                 bfloat16=np.float32)


def np_model(base, layers, prefix=("backbone", "layers")):
    """An object tree with `backbone.layers[i].self_attn.q_proj` ... numpy linears."""
    def node(**kwargs):
        return types.SimpleNamespace(**kwargs)

    block = []
    for layer in range(layers):
        block.append(node(
            self_attn=node(**{p.split(".")[1]: NpLinear(base[layer][p].numpy()) for p in base[layer]
                              if p.startswith("self_attn")}),
            mlp=node(**{p.split(".")[1]: NpLinear(base[layer][p].numpy()) for p in base[layer]
                        if p.startswith("mlp")})))
    if prefix == ("backbone", "layers"):
        return node(backbone=node(layers=block))
    return node(backbone=node(model=node(layers=block)))


def np_dims(base):
    return (base.weight.shape[1], base.weight.shape[0])


@pytest.mark.parametrize("prefix", [("backbone", "layers")])    # mlx-audio's own (read on the Mac)
def test_the_mlx_wrapper_is_base_plus_the_low_rank_path_and_swaps_in_place(tmp_path: Path, prefix) -> None:
    from crucible_higgs.engine.higgs import mlx_lora

    made_a = write_adapter(tmp_path / "a", rank=4, alpha=8.0, seed=1)
    made_b = write_adapter(tmp_path / "b", rank=2, alpha=8.0, seed=2)
    base = random_base(TOY, 2)
    model = np_model(base, 2, prefix)
    xp = np_xp()
    state = mlx_lora.apply_adapter(
        model, str(tmp_path / "a"), linear_class=NpWrapper, xp=xp, dims=np_dims,
        load=lambda path: safetensors_numpy.load_file(path))
    assert state["modules"] == 14 and state["rank"] == 32          # padded to the swap floor
    layers = model.backbone.layers if len(prefix) == 2 else model.backbone.model.layers
    x = np.random.default_rng(0).standard_normal((5, TOY["hidden"])).astype(np.float32)
    for layer in range(2):
        for part in module_shapes(TOY):
            group, name = part.split(".")
            wrapper = getattr(getattr(layers[layer], group), name)
            assert isinstance(wrapper, NpWrapper)
            a, b = made_a[f"body.layers.{layer}.{part}"]
            merged = base[layer][part].numpy() + 2.0 * (b @ a)
            n_in = module_shapes(TOY)[part][0]
            xi = x[:, :n_in] if n_in <= x.shape[1] else np.pad(x, ((0, 0), (0, n_in - x.shape[1])))
            assert np.allclose(wrapper(xi), xi @ merged.T, atol=1e-4)
    keep = {k: (w.lora_a.shape, w.lora_b.shape) for k, w in state["wrappers"].items()}
    base_w = {k: w.base for k, w in state["wrappers"].items()}
    facts = mlx_lora.swap_adapter(state, str(tmp_path / "b"), xp=xp,
                                  load=lambda path: safetensors_numpy.load_file(path))
    assert facts == {"rank": 2, "capacity": 32, "wrappers": 14}
    assert keep == {k: (w.lora_a.shape, w.lora_b.shape) for k, w in state["wrappers"].items()}
    assert all(state["wrappers"][k].base is base_w[k] for k in base_w)            # base untouched
    for module, wrapper in state["wrappers"].items():
        a, b = made_b[module]
        part = module.split(".", 3)[3]
        merged = wrapper.base.weight + 4.0 * (b @ a)
        xi = np.ones((2, merged.shape[1]), np.float32)
        assert np.allclose(wrapper(xi), xi @ merged.T, atol=1e-4)
    write_adapter(tmp_path / "far", seed=3, pin=PIN.replace("239f63fb", "22222222"))
    with pytest.raises(mlx_lora.SwapRefused, match="trained against"):
        mlx_lora.swap_adapter(state, str(tmp_path / "far"), xp=xp,
                              load=lambda path: safetensors_numpy.load_file(path))
    assert state["adapter"].directory == str(tmp_path / "b")


def test_the_mlx_wrapper_refuses_what_it_cannot_lay_over(tmp_path: Path) -> None:
    from crucible_higgs.engine.higgs import mlx_lora

    write_adapter(tmp_path / "a")
    xp, load = np_xp(), (lambda path: safetensors_numpy.load_file(path))
    base = random_base(TOY, 2)
    model = np_model(base, 2)
    model.backbone.layers[1].mlp.up_proj = NpLinear(np.zeros((9, 16), np.float32))      # another shape
    with pytest.raises(ValueError, match="up_proj"):
        mlx_lora.apply_adapter(model, str(tmp_path / "a"), linear_class=NpWrapper, xp=xp, dims=np_dims, load=load)
    assert not isinstance(model.backbone.layers[0].self_attn.q_proj, NpWrapper)       # nothing was wrapped
    short = np_model(base, 1)                                                          # one layer too few
    with pytest.raises(ValueError, match="is on none of"):
        mlx_lora.apply_adapter(short, str(tmp_path / "a"), linear_class=NpWrapper, xp=xp, dims=np_dims, load=load)


# ---- the manifest arm, the voices document and the engines' adapterDir rules ---------------------------

ARM = """
[voice]
id = "ds-lora"
display = "Deathstalker"
kind = "checkpoint"
narrator_engine = "higgs-v3"
language = "en"
sample_rate = 24000

[voice.pace]
target_chars = 700

[voice.serving]
max_num_seqs = 16
max_num_seqs_note = "the box's own"

[voice.backends.cuda-linux]
path = "{path}"
identity = "239f63fb7b02+lora-0123456789ab"
{extra}
memory_bytes_estimate = 19_400_000_000
estimate_basis = "declared"
estimate_note = "the base's declared estimate plus the adapter"
max_chars = 1000
max_chars_basis = "placeholder"
sampling = {{ temperature = 0.8, top_p = 0.95, top_k = 50 }}
"""


def arm(extra: str = 'adapter = "/srv/adapters/0123456789ab"', path: str = "/srv/base") -> str:
    return ARM.format(path=path, extra=extra)


@pytest.fixture()
def box():
    from tests.conftest import configure_box
    import os

    configure_box(Path(os.environ["CRUCIBLE_HOME"]))


def test_a_higgs_arm_names_its_base_and_its_adapter_and_round_trips(box) -> None:
    manifest = parse_voice(arm(), Path("ds-lora.toml"), "ds-lora")
    spec = manifest.spec("cuda-linux")
    assert spec.adapter == "/srv/adapters/0123456789ab" and spec.local_path == Path("/srv/base")
    document, _ = voice_document(manifest)
    again = parse_voice(__import__("tomli_w").dumps(document), Path("ds-lora.toml"), "ds-lora")
    assert again.spec("cuda-linux").adapter == spec.adapter
    assert parse_voice(arm(extra=""), Path("ds-lora.toml"), "ds-lora").spec("cuda-linux").adapter is None


@pytest.mark.parametrize("text,message", [
    (arm().replace('kind = "checkpoint"', 'kind = "zeroshot"'), "adapter IS a fine-tune|zeroshot|clips"),
    (arm(extra='adapter = "relative/dir"'), "not an absolute directory"),
    (arm().replace('narrator_engine = "higgs-v3"', 'narrator_engine = "s2pro"'), "s2pro|narrator_engine"),
])
def test_an_arm_that_cannot_be_an_adapter_voice_is_refused(box, text: str, message: str) -> None:
    with pytest.raises(VoiceError, match=message):
        parse_voice(text, Path("ds-lora.toml"), "ds-lora")


def adapter_voice_document(tmp_path: Path, adapter: Path, base: Path):
    from crucible.narratorvoices import voice_entry

    manifest = parse_voice(arm(extra=f'adapter = "{adapter.as_posix()}"', path=base.as_posix()),
                           Path("ds-lora.toml"), "ds-lora")
    entry = voice_entry(manifest, manifest.spec("cuda-linux"), base)
    path = tmp_path / "voices.json"
    path.write_text(json.dumps({"ds-lora": entry}), encoding="utf-8")
    return entry, path


def test_the_voices_document_carries_the_adapter_and_the_reader_takes_it(box, tmp_path: Path) -> None:
    from crucible_higgs.engine.higgs import config

    adapter, base = tmp_path / "ad", tmp_path / "base"
    write_adapter(adapter)
    base.mkdir()
    entry, path = adapter_voice_document(tmp_path, adapter, base)
    assert entry["kind"] == "checkpoint" and entry["checkpointDir"] == str(base)
    assert entry["loraDir"] == adapter.as_posix()
    voices = config.load_voices(str(path))
    voice = voices["ds-lora"]
    assert (voice.lora_dir, voice.base_dir, voice.checkpoint_dir) == (adapter.as_posix(), str(base), None)
    assert voice.sampling == {"temperature": 0.8, "top_p": 0.95, "top_k": 50}
    # the reader's refusals
    document = json.loads(path.read_text(encoding="utf-8"))
    for change, message in (
        ({"adapterDir": "/x"}, "stays refused"),
        ({"loraDir": "relative"}, "not an absolute"),
        ({"loraDir": str(tmp_path / "nothing")}, "has no adapter.json"),
        ({"kind": "default"}, "kind is \"checkpoint\""),
    ):
        broken = tmp_path / "broken.json"
        broken.write_text(json.dumps({"ds-lora": {**document["ds-lora"], **change}}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            config.load_voices(str(broken))
    # a merged checkpoint entry is untouched by all of it
    merged = tmp_path / "merged.json"
    merged.write_text(json.dumps({"m": {"kind": "checkpoint", "checkpointDir": str(base), "maxChars": 800}}),
                      encoding="utf-8")
    assert config.load_voices(str(merged))["m"].lora_dir is None


def test_adapterDir_on_a_load_is_accepted_only_as_an_adapter_voices_own_echo(box, tmp_path: Path, monkeypatch) -> None:
    from crucible_higgs.engine.higgs import mlx_backend, v3_engine

    adapter, base = tmp_path / "ad", tmp_path / "base"
    write_adapter(adapter)
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    _, path = adapter_voice_document(tmp_path, adapter, base)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["merged"] = {"kind": "checkpoint", "checkpointDir": str(base), "maxChars": 800}
    path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setenv("NARRATOR_HIGGS_VOICES", str(path))
    monkeypatch.setenv("HIGGS_STACK", "sglang-omni")
    monkeypatch.setenv("HIGGS_CONTEXT_LENGTH", "4096")
    config = v3_engine.higgs_v3_config_from_worker_kwargs(voice="ds-lora", adapter_dir=str(adapter))
    assert config.lora_dir == adapter.as_posix() and config.base_dir == str(base)
    assert config.checkpoint_dir is None
    assert config.model_dir == str(base) and config.stack == "sglang-omni"
    for engine in (v3_engine.HiggsV3Engine.resolve_load_voice, mlx_backend.HiggsV3MlxEngine.resolve_load_voice):
        assert engine("ds-lora", adapter_dir=str(adapter)) == "ds-lora"
        assert engine("ds-lora") == "ds-lora"
        with pytest.raises(ValueError, match="two directories for one voice"):
            engine("ds-lora", adapter_dir=str(tmp_path / "elsewhere"))
    with pytest.raises(ValueError, match="not an adapter voice"):
        v3_engine.HiggsV3Engine.resolve_load_voice("merged", adapter_dir=str(adapter))
    with pytest.raises(ValueError, match="not an adapter voice"):
        mlx_backend.HiggsV3MlxEngine.resolve_load_voice("merged", adapter_dir=str(adapter))
    with pytest.raises(ValueError, match="not an adapter voice"):
        v3_engine.higgs_v3_config_from_worker_kwargs(voice="merged", adapter_dir=str(adapter))
    # the vllm-omni stack has no way to run one
    monkeypatch.setenv("HIGGS_STACK", "vllm-omni")
    with pytest.raises(ValueError, match="SupportsLoRA"):
        v3_engine.higgs_v3_config_from_worker_kwargs(voice="ds-lora")


def test_a_served_engine_swaps_adapter_voices_and_refuses_the_rest(box, tmp_path: Path, monkeypatch) -> None:
    from crucible_higgs.engine.higgs import v3_engine
    from crucible_higgs.engine.higgs.lora import SwapRefused

    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    documents = {}
    for name in ("ds-lora", "mb-lora"):
        write_adapter(tmp_path / name, seed=len(name))
        manifest = parse_voice(
            arm(extra=f'adapter = "{(tmp_path / name).as_posix()}"', path=base.as_posix()).replace(
                'id = "ds-lora"', f'id = "{name}"'), Path(f"{name}.toml"), name)
        from crucible.narratorvoices import voice_entry
        documents[name] = voice_entry(manifest, manifest.spec("cuda-linux"), base)
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "generation_config.json").write_text(json.dumps(
        {"temperature": 1.0, "top_p": 0.95, "top_k": 50, "repetition_penalty": 1.0}), encoding="utf-8")
    documents["merged"] = {"kind": "checkpoint", "checkpointDir": str(merged), "maxChars": 800}
    path = tmp_path / "voices.json"
    path.write_text(json.dumps(documents), encoding="utf-8")
    monkeypatch.setenv("NARRATOR_HIGGS_VOICES", str(path))
    monkeypatch.setenv("HIGGS_STACK", "sglang-omni")
    monkeypatch.setenv("HIGGS_CONTEXT_LENGTH", "4096")

    class Server:
        def __init__(self):
            self.calls, self.refuse = [], None

        def swap_adapter(self, directory):
            self.calls.append(directory)
            if self.refuse:
                raise SwapRefused(self.refuse)
            return {"seconds": 0.2, "rank": 32}

    engine = object.__new__(v3_engine.HiggsV3Engine)
    engine.config = v3_engine.higgs_v3_config_from_worker_kwargs(voice="ds-lora")
    engine.server, engine.voice, engine.voice_ref = Server(), "ds-lora", engine.config.voice
    engine._budget = v3_engine.HiggsV3Budget(engine.config)
    assert engine.set_voice("ds-lora") is None and engine.server.calls == []
    facts = engine.set_voice("mb-lora")
    assert facts["from"] == "ds-lora" and facts["to"] == "mb-lora" and facts["rank"] == 32
    assert engine.server.calls == [(tmp_path / "mb-lora").as_posix()]
    assert engine.voice == "mb-lora" and engine.config.lora_dir == (tmp_path / "mb-lora").as_posix()
    with pytest.raises(ValueError, match="merged or clone voice"):
        engine.set_voice("merged")
    engine.server.refuse = "rank 40 is above the 32"
    with pytest.raises(ValueError, match="nothing changed"):
        engine.set_voice("ds-lora")
    assert engine.voice == "mb-lora"                       # the refusal changed nothing


def test_the_residency_swaps_higgs_adapter_voices_over_one_base_only(box, tmp_path: Path) -> None:
    from crucible.jobs.tts import common

    base = tmp_path / "base"
    base.mkdir()

    def voice(name: str, rank: int = 32, pin: str = PIN):
        directory = tmp_path / name
        write_adapter(directory, rank=rank, alpha=2.0 * rank, pin=pin, layers=1)
        text = arm(extra=f'adapter = "{directory.as_posix()}"', path=base.as_posix()).replace(
            'id = "ds-lora"', f'id = "{name}"')
        manifest = parse_voice(text, Path(f"{name}.toml"), name)
        return manifest, manifest.spec("cuda-linux")

    resident_manifest, resident_spec = voice("ds-lora")
    levers = {k: v for k, v in common.started_levers(resident_manifest, resident_spec).items()}
    record = types.SimpleNamespace(
        voice_id="ds-lora", narrator_engine="higgs-v3", backend="cuda-linux", adapter=resident_spec.adapter,
        base=str(base), levers=levers)
    residency = types.SimpleNamespace(resident_voice=record, voice_engine=object(), home=tmp_path)

    def why(name, **kwargs):
        manifest, spec = voice(name, **kwargs)
        return common.swap_refusal(residency, manifest, spec, base)

    assert why("mb-lora") is None
    assert "trained against" in why("other-base", pin=PIN.replace("239f63fb", "33333333"))
    assert "rank 48 is above the 32" in why("fat", rank=48)
    assert common.swap_refusal(residency, resident_manifest, resident_spec, tmp_path / "elsewhere") \
        == "it is already resident"
    manifest, spec = voice("mb-lora")
    assert "another base directory" in common.swap_refusal(residency, manifest, spec, tmp_path / "elsewhere")
    record.narrator_engine = "drama3"
    assert "one engine" in common.swap_refusal(residency, manifest, spec, base)


def test_the_server_start_requires_the_lora_patch_for_an_adapter_voice_only(box, tmp_path: Path) -> None:
    from crucible.engines.narrator import NarratorEngine

    engine = object.__new__(NarratorEngine)
    engine._voices = types.SimpleNamespace(voices={"a": {"kind": "checkpoint", "checkpointDir": "/b"}})
    assert engine._runs_adapter() is False
    engine._voices = types.SimpleNamespace(voices={"a": {"kind": "checkpoint", "checkpointDir": "/b",
                                                         "loraDir": "/ad"}})
    assert engine._runs_adapter() is True
    engine._voices = None
    assert engine._runs_adapter() is False


def test_the_installer_refuses_a_base_mismatch_and_a_foreign_adapter(box, tmp_path: Path) -> None:
    other = tmp_path / "other"
    write_adapter(other, pin=PIN.replace("239f63fb", "44444444"))
    fake = types.SimpleNamespace(home=tmp_path)
    with pytest.raises(higgslora.AdapterInstallError, match="base mismatch"):
        higgslora._base("cuda-linux", fake, fmt.load_adapter(str(other)).meta, fmt)
    assert higgslora.is_higgs_adapter(other)
    drama = tmp_path / "drama"
    drama.mkdir()
    (drama / "adapter.json").write_text(json.dumps({"format": "crucible-drama3-lora"}), encoding="utf-8")
    assert not higgslora.is_higgs_adapter(drama) and not higgslora.is_peft_dir(drama)
    assert higgslora.base_pin("cuda-linux") == PIN and higgslora.base_pin("mlx-darwin") == PIN

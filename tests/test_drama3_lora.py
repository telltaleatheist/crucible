"""Drama 3 LoRA adapters (opt-in alternative to a fused voice): the format and converter, the
manifest arm, the MLX wrappers' math (numpy stand-ins for MLX), the sglang runtime's math
(torch on the CPU) and the env patch applied to the stock 0.2.0 file.

Nothing here loads a model or touches a GPU.
"""
from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from crucible import envpatches  # noqa: E402
from crucible.voices import VoiceError, parse_voice, voice_document  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WORKER_ROOT = ROOT / "crucible/jobs/tts/higgs"
PATCHES = ROOT / "crucible/envs/tts/patches"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "sglang_omni_0.2.0_fishaudio_drama3"
REAL_LORA = Path("E:/training/_campaigns/2026-12-09-drama3-mixed-roomtone/run10h_ownbed/lora-02700.pt")
REAL_OVERLAY = Path(
    "E:/training/_campaigns/2026-12-09-drama3-mixed-roomtone/fused_10h_ownbed_02700_bf16/"
    "overlay.safetensors")

HIDDEN, Q_ROWS, KV_ROWS, RANK, ALPHA = 8, 12, 4, 2, 4.0   # scale 2.0


@pytest.fixture()
def fmt(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import lora
    return lora


@pytest.fixture()
def runtime():
    spec = importlib.util.spec_from_file_location(
        "crucible_lora_under_test", PATCHES / "crucible_drama3_lora.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._state["adapter"] = None
    yield module
    sys.modules.pop(spec.name, None)


# ---- a tiny synthetic training file in the real key format ---------------------------------

#: training key stem -> (in, out)
SHAPES = {
    "backbone.layers.0.linear_attn.in_proj_qkv": (HIDDEN, Q_ROWS),
    "backbone.layers.0.linear_attn.in_proj_z": (HIDDEN, KV_ROWS),
    "backbone.layers.0.linear_attn.out_proj": (KV_ROWS, HIDDEN),
    "backbone.layers.3.self_attn.q_proj": (HIDDEN, Q_ROWS),
    "backbone.layers.3.self_attn.k_proj": (HIDDEN, KV_ROWS),
    "backbone.layers.3.self_attn.v_proj": (HIDDEN, KV_ROWS),
    "backbone.layers.3.self_attn.o_proj": (KV_ROWS, HIDDEN),
    "shared.0.eh_proj": (2 * HIDDEN, HIDDEN),
    "shared.0.wqkv": (HIDDEN, Q_ROWS + KV_ROWS),
    "shared.0.wo": (KV_ROWS, HIDDEN),
    "shared.0.w1": (HIDDEN, 6),
    "shared.0.w2": (6, HIDDEN),
    "shared.0.w3": (HIDDEN, 6),
    "residual.1.wqkv": (HIDDEN, Q_ROWS + KV_ROWS),
}


def make_lora(path: Path, seed: int = 0, drop: str | None = None, rank: int = RANK) -> dict:
    gen = torch.Generator().manual_seed(seed)
    lora = {}
    for stem, (n_in, n_out) in SHAPES.items():
        lora[f"{stem}.lora.a"] = torch.randn(rank, n_in, generator=gen) * 0.3
        lora[f"{stem}.lora.b"] = torch.randn(n_out, rank, generator=gen) * 0.3
    if drop:
        del lora[drop]
    torch.save({"lora": lora, "rank": rank, "step": 7}, path)
    return lora


def canonical(fmt, stem: str) -> str:
    return fmt.canonical_name(stem + ".lora.a")[0]


@pytest.fixture()
def adapter_dir(fmt, tmp_path: Path):
    lora = make_lora(tmp_path / "lora-7.pt")
    out = tmp_path / "adapter"
    voice_json = tmp_path / "voice.json"
    voice_json.write_text(json.dumps({
        "voice": "t", "bases": {"cuda-linux": "x/y@" + "a" * 40}, "trained_against": "cuda-linux",
        "fused": {"rank": RANK, "alpha": ALPHA}}), encoding="utf-8")
    fmt.convert(str(tmp_path / "lora-7.pt"), str(out), alpha=ALPHA, voice_json=str(voice_json),
                say=lambda _line: None)
    return out, lora


# ---- format and converter ------------------------------------------------------------------


def test_the_converter_round_trips_a_training_file_exactly(fmt, adapter_dir) -> None:
    out, lora = adapter_dir
    adapter = fmt.load_adapter(str(out), check_sha=True)
    assert adapter.rank == RANK and adapter.scale == 2.0 and adapter.dtype == "float32"
    assert len(adapter.targets) == len(SHAPES)
    tensors = safetensors_torch.load_file(str(out / "adapter.safetensors"))
    for stem in SHAPES:
        module = canonical(fmt, stem)
        assert torch.equal(tensors[f"{module}.lora_A"], lora[f"{stem}.lora.a"])
        assert torch.equal(tensors[f"{module}.lora_B"], lora[f"{stem}.lora.b"])
    assert (out / "voice.json").is_file()
    assert adapter.meta["step"] == 7 and adapter.meta["bases"]["cuda-linux"].startswith("x/y@")


def test_training_names_map_to_the_checkpoints_names(fmt) -> None:
    pairs = {
        "backbone.layers.12.linear_attn.in_proj_qkv.lora.a":
            "model.language_model.layers.12.linear_attn.in_proj_qkv",
        "backbone.layers.3.self_attn.o_proj.lora.b": "model.language_model.layers.3.self_attn.o_proj",
        "shared.2.eh_proj.lora.a": "audio_decoder_mtp_shared.layers.2.eh_proj",
        "shared.1.wqkv.lora.a": "audio_decoder_mtp_shared.layers.1.transformer_layer.attention.wqkv",
        "residual.8.w2.lora.b": "audio_decoder_mtp.layers.8.transformer_layer.feed_forward.w2",
        "residual.0.wo.lora.a": "audio_decoder_mtp.layers.0.transformer_layer.attention.wo",
    }
    for key, expected in pairs.items():
        assert fmt.canonical_name(key)[0] == expected
        assert fmt.kind_of(expected) == fmt.DENSE
    assert fmt.canonical_name("backbone.layers.4.mlp.experts.down_proj.lora.b") == (
        "model.language_model.layers.4.mlp.experts.down_proj", "b")
    with pytest.raises(fmt.AdapterError, match="not one this converter knows"):
        fmt.canonical_name("backbone.layers.0.mlp.gate.lora.a")
    with pytest.raises(fmt.AdapterError, match="not a Drama 3 module"):
        fmt.kind_of("model.language_model.layers.0.input_layernorm")


def test_the_converter_refuses_what_it_cannot_map_or_pair(fmt, tmp_path: Path) -> None:
    lone = "shared.0.w1.lora.b"
    make_lora(tmp_path / "a.pt", drop=lone)
    with pytest.raises(fmt.AdapterError, match="only one of lora.a"):
        fmt.convert(str(tmp_path / "a.pt"), str(tmp_path / "o1"), alpha=ALPHA, say=lambda _l: None)
    raw = torch.load(tmp_path / "a.pt", weights_only=False)
    raw["lora"]["backbone.layers.0.mlp.gate.lora.a"] = torch.zeros(RANK, 4)
    torch.save(raw, tmp_path / "b.pt")
    with pytest.raises(fmt.AdapterError, match="not one this converter knows"):
        fmt.convert(str(tmp_path / "b.pt"), str(tmp_path / "o2"), alpha=ALPHA, say=lambda _l: None)
    make_lora(tmp_path / "c.pt", rank=3)
    raw = torch.load(tmp_path / "c.pt", weights_only=False)
    raw["rank"] = RANK
    torch.save(raw, tmp_path / "c.pt")
    with pytest.raises(fmt.AdapterError, match="do not make a rank-2 pair"):
        fmt.convert(str(tmp_path / "c.pt"), str(tmp_path / "o3"), alpha=ALPHA, say=lambda _l: None)
    make_lora(tmp_path / "d.pt")
    voice_json = tmp_path / "v.json"
    voice_json.write_text(json.dumps({"fused": {"rank": 16, "alpha": 32}}), encoding="utf-8")
    with pytest.raises(fmt.AdapterError, match="rank 16 alpha 32"):
        fmt.convert(str(tmp_path / "d.pt"), str(tmp_path / "o4"), alpha=ALPHA,
                    voice_json=str(voice_json), say=lambda _l: None)


def test_a_damaged_adapter_is_refused_by_name(fmt, adapter_dir, tmp_path: Path) -> None:
    out, _ = adapter_dir
    meta = json.loads((out / "adapter.json").read_text(encoding="utf-8"))
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "adapter.safetensors").write_bytes((out / "adapter.safetensors").read_bytes())
    for change, message in (
        ({"scale": 3.0}, "not alpha / rank"),
        ({"version": 9}, "this build reads"),
        ({"dtype": "float16"}, "not float32 or bfloat16"),
        ({"sha256": "0" * 64}, "hashes"),
    ):
        (bad / "adapter.json").write_text(json.dumps({**meta, **change}), encoding="utf-8")
        with pytest.raises(fmt.AdapterError, match=message):
            fmt.load_adapter(str(bad), check_sha=True)
    # a target adapter.json lists, whose tensors are not in the file
    extra = dict(meta["targets"])
    extra["model.language_model.layers.9.self_attn.q_proj"] = {"in": 8, "out": 8, "kind": "dense"}
    (bad / "adapter.json").write_text(json.dumps({**meta, "targets": extra}), encoding="utf-8")
    with pytest.raises(fmt.AdapterError, match="has no model.language_model.layers.9"):
        fmt.load_adapter(str(bad))


def test_bytes_and_parameter_count_follow_the_targets(fmt, adapter_dir) -> None:
    out, _ = adapter_dir
    adapter = fmt.load_adapter(str(out))
    expected = sum(RANK * (i + o) for i, o in SHAPES.values())
    assert adapter.parameter_count() == expected and adapter.bytes_at(2) == 2 * expected


@pytest.mark.skipif(not (REAL_LORA.is_file() and REAL_OVERLAY.is_file()),
                    reason="the training campaign's files are on the PC only")
def test_the_real_adapter_converts_onto_exactly_the_overlays_modules(fmt, tmp_path: Path) -> None:
    """lora-02700.pt: 208 modules, every one a module (and shape) the fused overlay carries."""
    fmt.convert(str(REAL_LORA), str(tmp_path / "real"), alpha=32.0, say=lambda _l: None)
    adapter = fmt.load_adapter(str(tmp_path / "real"))
    assert len(adapter.targets) == 208 and not adapter.has_experts and adapter.scale == 2.0
    with REAL_OVERLAY.open("rb") as handle:
        header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
    for module, target in adapter.targets.items():
        entry = header[f"{module}.weight"]
        assert entry["shape"] == [target["out"], target["in"]], module
    assert set(f"{m}.weight" for m in adapter.targets) == set(header) - {"__metadata__"}
    assert adapter.parameter_count() == 24_264_704


# ---- the manifest arm ----------------------------------------------------------------------

ARM = """
[voice]
id = "ds-lora"
display = "ds as an adapter"
kind = "checkpoint"
narrator_engine = "drama3"
language = "en"
sample_rate = 44100

[voice.pace]
target_chars = 400

[voice.backends.cuda-linux]
path = "{path}"
identity = "a6f588691a13+lora-0123456789ab"
{extra}
memory_bytes_estimate = 23_700_000_000
estimate_basis = "declared"
estimate_note = "the base's declared estimate plus the adapter"
max_chars = 500
sampling = {{ temperature = 1.0, top_p = 0.9, top_k = 4097 }}
"""


def arm(extra: str = 'adapter = "/srv/adapters/0123456789ab"', path: str = "/srv/base",
        head: str | None = None) -> str:
    text = ARM.format(path=path, extra=extra)
    return text if head is None else text.replace('kind = "checkpoint"', head)


def test_an_arm_names_its_base_and_its_adapter_and_round_trips() -> None:
    manifest = parse_voice(arm(), Path("ds-lora.toml"), "ds-lora")
    spec = manifest.spec("cuda-linux")
    assert spec.adapter == "/srv/adapters/0123456789ab" and spec.local_path == Path("/srv/base")
    assert manifest.fingerprint("cuda-linux") == "ds-lora@a6f588691a13+lora-0123456789ab"
    assert spec.to_dict()["adapter"] == "/srv/adapters/0123456789ab"
    document, _ = voice_document(manifest)
    assert document["voice"]["backends"]["cuda-linux"]["adapter"] == "/srv/adapters/0123456789ab"
    again = parse_voice(
        __import__("tomli_w").dumps(document), Path("ds-lora.toml"), "ds-lora")
    assert again.spec("cuda-linux").adapter == spec.adapter
    plain = parse_voice(arm(extra=""), Path("ds-lora.toml"), "ds-lora")
    assert plain.spec("cuda-linux").adapter is None
    assert "adapter" not in voice_document(plain)[0]["voice"]["backends"]["cuda-linux"]


@pytest.mark.parametrize("text,message", [
    (arm('adapter = "relative/dir"'), "not an absolute directory"),
    (arm('adapter = ""'), "not an absolute directory"),
    (arm('adapter = "/a"', head='kind = "zeroshot"'), "adapter IS a fine-tune|clips"),
    (arm('adapter = "/a"').replace('narrator_engine = "drama3"', 'narrator_engine = "higgs-v3"')
     .replace("temperature = 1.0, top_p = 0.9, top_k = 4097",
              "temperature = 0.8, top_p = 0.95, top_k = 50")
     + '\n[voice.serving]\nmax_num_seqs = 4\nmax_num_seqs_note = "measured width"\n',
     "only a drama3 voice"),
    (arm('adapter = "/a"').replace(
        'path = "/srv/base"\nidentity = "a6f588691a13+lora-0123456789ab"',
        'hf_repo = "akhaliq/drama-3-int4"\nrevision = "' + "a" * 40 + '"'), "pinned block"),
])
def test_an_arm_that_cannot_be_an_adapter_voice_is_refused(text: str, message: str) -> None:
    with pytest.raises(VoiceError, match=message):
        parse_voice(text, Path("ds-lora.toml"), "ds-lora")


def test_the_voices_document_carries_the_adapter_to_the_engine(tmp_path: Path) -> None:
    from crucible.narratorvoices import voice_entry

    manifest = parse_voice(arm(), Path("ds-lora.toml"), "ds-lora")
    entry = voice_entry(manifest, manifest.spec("cuda-linux"), tmp_path)
    assert entry["loraDir"] == "/srv/adapters/0123456789ab"
    assert entry["sglModelDir"] == str(tmp_path) and entry["checkpointDir"] == str(tmp_path)
    plain = parse_voice(arm(extra=""), Path("ds-lora.toml"), "ds-lora")
    assert "loraDir" not in voice_entry(plain, plain.spec("cuda-linux"), tmp_path)


# ---- the engine's config and the sglang server's launch ------------------------------------


def test_a_config_names_an_adapter_only_where_one_can_run(monkeypatch, adapter_dir, tmp_path) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine import protocol
    from crucible_higgs.engine.drama3 import engine

    out, _ = adapter_dir
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    voice = protocol.DefaultVoice(name="ds")
    config = engine.Drama3Config(
        voice=voice, gguf_path="", backend=engine.SGL_BACKEND, sgl_model_dir=str(base),
        lora_dir=str(out))
    assert config.lora_dir == str(out)
    with pytest.raises(ValueError, match="cannot apply one"):
        engine.Drama3Config(voice=voice, gguf_path=str(base / "x.gguf"), lora_dir=str(out))
    with pytest.raises(ValueError, match="one or the other"):
        engine.Drama3Config(voice=voice, gguf_path="", backend=engine.MLX_BACKEND,
                            mlx_dir=str(base), overlay_dir=str(base), lora_dir=str(out))
    with pytest.raises(ValueError, match="no LoRA adapter"):
        engine.Drama3Config(voice=voice, gguf_path="", backend=engine.SGL_BACKEND,
                            sgl_model_dir=str(base), lora_dir=str(base))


def test_the_server_gets_the_adapter_by_name_and_never_by_accident(
    monkeypatch, adapter_dir, tmp_path
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import sgl_served

    out, _ = adapter_dir
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    env_prefix = tmp_path / "env"
    env_prefix.mkdir()
    monkeypatch.setenv(sgl_served.LORA_ENV, "/stray")
    plain = sgl_served.SglServedBackend(
        env_prefix=str(env_prefix), model_dir=str(base), port=1, server_log=str(tmp_path / "l"))
    assert sgl_served.LORA_ENV not in plain.launch_environment()
    adapted = sgl_served.SglServedBackend(
        env_prefix=str(env_prefix), model_dir=str(base), port=1, server_log=str(tmp_path / "l"),
        lora_dir=str(out))
    assert adapted.launch_environment()[sgl_served.LORA_ENV] == str(out)
    assert "LoRA adapter" in adapted.spec.notes
    with pytest.raises(sgl_served.Drama3ServerError, match="no LoRA adapter"):
        sgl_served.SglServedBackend(env_prefix=str(env_prefix), model_dir=str(base), port=1,
                                    lora_dir=str(base))
    script = (WORKER_ROOT / "crucible_higgs/engine/higgs/launch/serve_drama3_sgl.sh").read_text(
        encoding="utf-8")
    assert "crucible drama3-lora" in script and "DRAMA3_SGL_LORA" in script
    assert sgl_served.LORA_ENV == envpatches.DRAMA3_LORA_ENV


def test_narrator_requires_the_lora_patch_only_for_an_adapter_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crucible.engines import Drama3Sgl
    from crucible.engines import narrator as narrator_module
    from crucible.engines.narrator import NarratorEngine
    from crucible.narratorengines import DRAMA3

    seen = []
    monkeypatch.setattr(narrator_module.envpatches, "ensure_applied",
                        lambda patches, env_dir, python, **kw: seen.append(patches))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "codec.pth").write_bytes(b"")
    env = tmp_path / "env"

    def narrator(lora):
        sgl = Drama3Sgl(env_prefix=env, model_dir=model, codec_dir=model, width=4, lora_dir=lora)
        return NarratorEngine(
            narrator_engine=DRAMA3, python=env / "bin/python", log_path=tmp_path / "n.log",
            serving_stack=None, max_num_seqs=None, mem_fraction=None, context_length=8192,
            stall_guard=None, voices=types.SimpleNamespace(
                path=tmp_path / "v.json", environment=lambda: {}),
            mlx_total_bytes=None, drama3_sgl=sgl)

    narrator(None)._require_drama3_patched(env)
    narrator(tmp_path / "adapter")._require_drama3_patched(env)
    assert seen[0] == envpatches.DRAMA3_SGL_PATCHES
    assert seen[1] == envpatches.DRAMA3_SGL_PATCHES + envpatches.DRAMA3_LORA_PATCHES
    assert envpatches.SGLANG_OMNI_DRAMA3_LORA not in envpatches.TTS_PATCHES


# ---- the sglang runtime: backbone hooks and the tower merge --------------------------------


class FakeLinear(torch.nn.Module):
    """What sglang's LinearBase looks like to a hook: called, returns (output, bias)."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.input_size, self.output_size = weight.shape[1], weight.shape[0]
        self.params_dtype = weight.dtype

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


class Holder(torch.nn.Module):
    pass


def fake_backbone(fused: bool, weights: dict) -> torch.nn.Module:
    """layers.0 (linear attention) and layers.3 (full attention) of an sglang backbone."""
    backbone = Holder()
    backbone.layers = torch.nn.ModuleList()
    for index in range(4):
        layer = Holder()
        if index == 3:
            layer.self_attn = Holder()
            layer.self_attn.qkv_proj = FakeLinear(weights["qkv"])
            layer.self_attn.o_proj = FakeLinear(weights["o"])
        else:
            layer.linear_attn = Holder()
            layer.linear_attn.in_proj_qkvz = FakeLinear(weights["qkvz"])
            layer.linear_attn.out_proj = FakeLinear(weights["out"])
        backbone.layers.append(layer)

    def forward(x):
        for layer in backbone.layers:
            if hasattr(layer, "self_attn"):
                qkv, _ = layer.self_attn.qkv_proj(x)
                layer.self_attn.o_proj(qkv[:, :KV_ROWS])
            else:
                z, _ = layer.linear_attn.in_proj_qkvz(x)
                layer.linear_attn.out_proj(z[:, :KV_ROWS])
        return x

    backbone.forward = forward
    return backbone


def base_weights(seed: int = 5) -> dict:
    gen = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=gen)          # noqa: E731
    return {"qkv": r(Q_ROWS + 2 * KV_ROWS, HIDDEN), "o": r(HIDDEN, KV_ROWS),
            "qkvz": r(Q_ROWS + KV_ROWS, HIDDEN), "out": r(HIDDEN, KV_ROWS)}


def merged(weights, lora, scale=2.0):
    """The fused model's weights: W + scale * B @ A, shard by shard in the fused order."""
    def delta(stem):
        return scale * (lora[f"{stem}.lora.b"] @ lora[f"{stem}.lora.a"])

    pre = "backbone.layers."
    return {
        "qkv": weights["qkv"] + torch.cat([delta(f"{pre}3.self_attn.{p}_proj") for p in "qkv"]),
        "o": weights["o"] + delta(f"{pre}3.self_attn.o_proj"),
        "qkvz": weights["qkvz"] + torch.cat([
            delta(f"{pre}0.linear_attn.in_proj_qkv"), delta(f"{pre}0.linear_attn.in_proj_z")]),
        "out": weights["out"] + delta(f"{pre}0.linear_attn.out_proj"),
    }


def test_the_backbone_path_equals_a_linear_with_the_adapter_merged_in(
    runtime, adapter_dir, monkeypatch
) -> None:
    out, lora = adapter_dir
    monkeypatch.setenv(runtime.ENV, str(out))
    weights = base_weights()
    backbone = fake_backbone(True, weights)
    # layers.0: in_proj_qkvz + out_proj; layers.3: qkv_proj + o_proj
    assert runtime.attach_backbone(backbone, torch.float32) == 4
    expected = merged(weights, lora)
    gen = torch.Generator().manual_seed(11)
    for rows in (1, 5, 64):
        x = torch.randn(rows, HIDDEN, generator=gen)
        for layer, name, key in (
            (backbone.layers[3].self_attn, "qkv_proj", "qkv"),
            (backbone.layers[3].self_attn, "o_proj", "o"),
            (backbone.layers[0].linear_attn, "in_proj_qkvz", "qkvz"),
            (backbone.layers[0].linear_attn, "out_proj", "out"),
        ):
            module = getattr(layer, name)
            xin = x if module.input_size == HIDDEN else torch.randn(
                rows, module.input_size, generator=gen)
            got, _ = module(xin)
            want = torch.nn.functional.linear(xin, expected[key])
            assert torch.allclose(got, want, atol=1e-5, rtol=1e-5), (name, rows)


def test_the_path_runs_in_bfloat16_to_float_rounding(runtime, adapter_dir, monkeypatch) -> None:
    out, lora = adapter_dir
    monkeypatch.setenv(runtime.ENV, str(out))
    weights = {k: v.to(torch.bfloat16) for k, v in base_weights().items()}
    backbone = fake_backbone(True, weights)
    runtime.attach_backbone(backbone)          # dtype comes from the linears' params_dtype
    module = backbone.layers[3].self_attn.qkv_proj
    x = torch.randn(7, HIDDEN).to(torch.bfloat16)
    got, _ = module(x)
    f32 = {k: v.float() for k, v in weights.items()}
    want = torch.nn.functional.linear(x.float(), merged(f32, lora)["qkv"])
    assert got.dtype == torch.bfloat16
    assert torch.allclose(got.float(), want, atol=0.15, rtol=0.03)


def test_every_hook_must_run_or_the_server_refuses_to_serve_the_base_voice(
    runtime, adapter_dir, monkeypatch
) -> None:
    out, _ = adapter_dir
    monkeypatch.setenv(runtime.ENV, str(out))
    plain = fake_backbone(True, base_weights())
    x = torch.randn(2, HIDDEN)

    class SkipsOne(Holder):
        """A forward that reaches layers.3's o_proj some way a hook cannot see (here: not at
        all), the way sglang might call quant_method.apply directly."""

        def forward(self, x):
            self.layers[3].self_attn.qkv_proj(x)
            self.layers[0].linear_attn.in_proj_qkvz(x)
            self.layers[0].linear_attn.out_proj(torch.randn(2, KV_ROWS))
            return x

    backbone = SkipsOne()
    backbone.layers = plain.layers
    runtime.attach_backbone(backbone, torch.float32)
    with pytest.raises(RuntimeError, match="did not run on 1 of 4"):
        backbone(x)


def test_the_once_only_check_passes_and_removes_itself(runtime, adapter_dir, monkeypatch) -> None:
    out, _ = adapter_dir
    monkeypatch.setenv(runtime.ENV, str(out))

    class Whole(Holder):
        def forward(self, x):
            return self._run(x)

    backbone = Whole()
    plain = fake_backbone(True, base_weights())
    backbone.layers = plain.layers
    backbone._run = plain.forward
    runtime.attach_backbone(backbone, torch.float32)
    assert len(backbone._forward_hooks) == 1
    backbone(torch.randn(3, HIDDEN))
    assert len(backbone._forward_hooks) == 0
    backbone(torch.randn(3, HIDDEN))                                  # and stays quiet


def test_a_partly_adapted_fused_linear_a_missing_module_and_experts_are_refused(
    runtime, fmt, tmp_path: Path, monkeypatch
) -> None:
    make_lora(tmp_path / "l.pt", drop="backbone.layers.3.self_attn.v_proj.lora.a")
    raw = torch.load(tmp_path / "l.pt", weights_only=False)
    del raw["lora"]["backbone.layers.3.self_attn.v_proj.lora.b"]
    torch.save(raw, tmp_path / "l.pt")
    fmt.convert(str(tmp_path / "l.pt"), str(tmp_path / "partial"), alpha=ALPHA,
                say=lambda _l: None)
    monkeypatch.setenv(runtime.ENV, str(tmp_path / "partial"))
    with pytest.raises(RuntimeError, match="takes all of them or none"):
        runtime.attach_backbone(fake_backbone(True, base_weights()), torch.float32)
    # the linear's size disagrees with the adapter
    make_lora(tmp_path / "m.pt")
    fmt.convert(str(tmp_path / "m.pt"), str(tmp_path / "full"), alpha=ALPHA, say=lambda _l: None)
    monkeypatch.setenv(runtime.ENV, str(tmp_path / "full"))
    wrong = base_weights()
    wrong["o"] = torch.randn(HIDDEN + 1, KV_ROWS)
    with pytest.raises(RuntimeError, match="sglang's linear is"):
        runtime.attach_backbone(fake_backbone(True, wrong), torch.float32)
    # experts: refused by name before anything is read
    meta = json.loads((tmp_path / "full" / "adapter.json").read_text(encoding="utf-8"))
    meta["targets"]["model.language_model.layers.1.mlp.experts.down_proj"] = {
        "in": 4, "out": 4, "kind": "experts", "experts": 2}
    (tmp_path / "full" / "adapter.json").write_text(json.dumps(meta), encoding="utf-8")
    runtime._state["adapter"] = None
    with pytest.raises(NotImplementedError, match="no LoRA yet"):
        runtime.attach_backbone(fake_backbone(True, base_weights()), torch.float32)


def test_with_no_adapter_named_the_runtime_changes_nothing(runtime, monkeypatch) -> None:
    monkeypatch.delenv(runtime.ENV, raising=False)
    weights = [("audio_decoder_mtp.layers.0.eh_proj.weight", torch.ones(2, 2))]
    assert runtime.merge_tower(weights) is weights
    backbone = fake_backbone(True, base_weights())
    assert runtime.attach_backbone(backbone, torch.float32) == 0
    assert not backbone.layers[0].linear_attn.in_proj_qkvz._forward_hooks


def test_the_tower_is_merged_as_it_loads_exactly_as_the_fused_export_computes(
    runtime, fmt, adapter_dir, monkeypatch
) -> None:
    out, lora = adapter_dir
    monkeypatch.setenv(runtime.ENV, str(out))
    gen = torch.Generator().manual_seed(3)
    names = {}
    for stem, (n_in, n_out) in SHAPES.items():
        if stem.startswith(("shared", "residual")):
            names[fmt.canonical_name(stem + ".lora.a")[0]] = torch.randn(
                n_out, n_in, generator=gen).to(torch.bfloat16)
    weights = [(f"{m}.weight", w) for m, w in names.items()]
    weights.append(("audio_decoder_mtp.layers.0.transformer_layer.attention_norm.weight",
                    torch.ones(4)))
    result = dict(runtime.merge_tower(list(weights)))
    for stem, (n_in, n_out) in SHAPES.items():
        if not stem.startswith(("shared", "residual")):
            continue
        module = canonical(fmt, stem)
        fused = (names[module].float()
                 + 2.0 * (lora[f"{stem}.lora.b"].float() @ lora[f"{stem}.lora.a"].float())
                 ).to(torch.bfloat16)
        assert torch.equal(result[f"{module}.weight"], fused), module
        assert result[f"{module}.weight"].dtype == torch.bfloat16
    assert torch.equal(result["audio_decoder_mtp.layers.0.transformer_layer.attention_norm.weight"],
                       torch.ones(4))
    with pytest.raises(RuntimeError, match="tower modules the checkpoint did not carry"):
        runtime.merge_tower(weights[:-3])
    bad = list(weights)
    bad[0] = (bad[0][0], torch.zeros(3, 3, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="the adapter's"):
        runtime.merge_tower(bad)


def test_the_hook_has_nothing_in_it_that_waits_for_the_card(runtime) -> None:
    """CUDA-graph capture forbids host syncs and data-dependent allocation: the hook body is
    matmuls, in-place adds and Python-side bookkeeping only."""
    import inspect

    source = inspect.getsource(runtime._make_hook)
    for forbidden in (".item(", ".cpu(", ".tolist(", "nonzero", "synchronize", ".numpy(",
                      "torch.zeros", "torch.empty", "torch.tensor", ".to("):
        assert forbidden not in source, forbidden


# ---- the MLX wrappers' math, with numpy standing in for MLX --------------------------------


def _fake_mlx(monkeypatch: pytest.MonkeyPatch):
    """Just enough of mlx.core / mlx.nn for mlx_lora, over numpy (bf16 is float32 here)."""
    mx = types.ModuleType("mlx.core")
    mx.float32 = np.float32
    mx.bfloat16 = np.float32
    mx.array = np.ndarray

    def gather_mm(a, b, lhs_indices=None, rhs_indices=None, sorted_indices=False):
        picked = b[rhs_indices]                       # [..., K, N] per index
        return np.matmul(a, picked)

    def load(path):
        from safetensors.numpy import load_file
        return load_file(path)

    mx.gather_mm, mx.load = gather_mm, load
    nn = types.ModuleType("mlx.nn")

    class Module(dict):
        pass

    class Linear(Module):
        def __init__(self, n_in, n_out, bias=False):
            super().__init__()
            self.weight = np.zeros((n_out, n_in), np.float32)

        def __call__(self, x):
            return x @ self.weight.T

    class QuantizedLinear(Module):
        def __init__(self, dense, bits=8):
            super().__init__()
            self.bits, self.group_size = bits, 64
            self.dense = dense
            self.weight = np.zeros((dense.shape[0], dense.shape[1] * bits // 32), np.uint32)

        def __call__(self, x):
            return x @ self.dense.T

    nn.Module, nn.Linear, nn.QuantizedLinear = Module, Linear, QuantizedLinear
    package = types.ModuleType("mlx")
    package.core, package.nn = mx, nn
    for name, module in (("mlx", package), ("mlx.core", mx), ("mlx.nn", nn)):
        monkeypatch.setitem(sys.modules, name, module)
    return mx, nn


class SwitchBase:
    """mlx-lm's SwitchLinear over numpy: y[..] = x[..] @ W[idx[..]]^T."""

    def __init__(self, weight):
        self.weight = weight
        self.input_dims, self.output_dims, self.num_experts = (
            weight.shape[2], weight.shape[1], weight.shape[0])

    def __call__(self, x, indices, sorted_indices=False):
        return np.matmul(x, self.weight[indices].swapaxes(-1, -2))


def test_the_mlx_dense_wrapper_equals_the_merged_linear_on_8bit_and_bf16_bases(
    fmt, adapter_dir, monkeypatch
) -> None:
    mx, nn = _fake_mlx(monkeypatch)
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import mlx_lora
    monkeypatch.setattr(mlx_lora, "_CLASSES", None)
    out, lora = adapter_dir
    rng = np.random.default_rng(1)
    adapter = fmt.load_adapter(str(out))
    model = types.SimpleNamespace(
        backbone=types.SimpleNamespace(model=types.SimpleNamespace(layers=[
            types.SimpleNamespace(linear_attn=types.SimpleNamespace(), self_attn=types.SimpleNamespace())
            for _ in range(4)])),
        tower=types.SimpleNamespace(
            shared_layers=[types.SimpleNamespace(
                eh_proj=None, transformer_layer=types.SimpleNamespace(
                    attention=types.SimpleNamespace(), feed_forward=types.SimpleNamespace()))],
            residual_layers=[types.SimpleNamespace(
                transformer_layer=types.SimpleNamespace(attention=types.SimpleNamespace())) for _ in range(2)]))
    dense = {}
    for module, target in adapter.targets.items():
        w = rng.standard_normal((target["out"], target["in"])).astype(np.float32)
        dotted = fmt.mlx_module_path(module)
        base = nn.QuantizedLinear(w) if "language_model" in module else nn.Linear(target["in"], target["out"])
        if not isinstance(base, nn.QuantizedLinear):
            base.weight = w
        parent = model
        parts = dotted.split(".")
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, list) else getattr(parent, part)
        if isinstance(parent, list):
            parent[int(parts[-1])] = base
        else:
            setattr(parent, parts[-1], base)
        dense[module] = w
    result = mlx_lora.apply_adapter(model, str(out))
    assert result["modules"] == len(SHAPES) and result["experts"] == 0
    for module, target in adapter.targets.items():
        stem = [s for s in SHAPES if canonical(fmt, s) == module][0]
        _, _, wrapped = __import__(
            "crucible_higgs.engine.drama3.mlx_fused", fromlist=["_resolve"])._resolve(
                model, fmt.mlx_module_path(module))
        assert type(wrapped).__name__ == "LoraLinear"
        x = rng.standard_normal((2, 3, target["in"])).astype(np.float32)
        fused = dense[module] + 2.0 * (lora[f"{stem}.lora.b"].numpy() @ lora[f"{stem}.lora.a"].numpy())
        np.testing.assert_allclose(wrapped(x), x @ fused.T, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError, match="already carries an adapter"):
        mlx_lora.apply_adapter(model, str(out))


def test_the_mlx_expert_wrapper_adds_the_low_rank_path_for_the_routed_experts_only(
    fmt, monkeypatch, tmp_path: Path
) -> None:
    mx, nn = _fake_mlx(monkeypatch)
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import mlx_lora
    monkeypatch.setattr(mlx_lora, "_CLASSES", None)
    experts, n_in, inter, rank, tokens, top_k = 5, 8, 6, 2, 7, 3
    rng = np.random.default_rng(2)
    a_gu = rng.standard_normal((experts, rank, n_in)).astype(np.float32)
    b_gu = rng.standard_normal((experts, 2 * inter, rank)).astype(np.float32)
    a_dn = rng.standard_normal((experts, rank, inter)).astype(np.float32)
    b_dn = rng.standard_normal((experts, n_in, rank)).astype(np.float32)
    module = "model.language_model.layers.0.mlp.experts."
    from safetensors.numpy import save_file
    adapter = tmp_path / "ex"
    adapter.mkdir()
    save_file({module + "gate_up_proj.lora_A": a_gu, module + "gate_up_proj.lora_B": b_gu,
               module + "down_proj.lora_A": a_dn, module + "down_proj.lora_B": b_dn},
              str(adapter / "adapter.safetensors"))
    sha = fmt.sha256_file(str(adapter / "adapter.safetensors"))
    (adapter / "adapter.json").write_text(json.dumps({
        "format": fmt.FORMAT, "version": 1, "rank": rank, "alpha": 2.0 * rank, "scale": 2.0,
        "dtype": "float32", "sha256": sha, "targets": {
            module + "gate_up_proj": {"in": n_in, "out": 2 * inter, "kind": "experts", "experts": experts},
            module + "down_proj": {"in": inter, "out": n_in, "kind": "experts", "experts": experts}},
    }), encoding="utf-8")
    loaded = fmt.load_adapter(str(adapter), check_sha=True)
    assert loaded.has_experts
    w_gate = rng.standard_normal((experts, inter, n_in)).astype(np.float32)
    w_up = rng.standard_normal((experts, inter, n_in)).astype(np.float32)
    w_down = rng.standard_normal((experts, n_in, inter)).astype(np.float32)
    mlp = types.SimpleNamespace(switch_mlp=types.SimpleNamespace(
        gate_proj=SwitchBase(w_gate), up_proj=SwitchBase(w_up), down_proj=SwitchBase(w_down)))
    model = types.SimpleNamespace(backbone=types.SimpleNamespace(model=types.SimpleNamespace(
        layers=[types.SimpleNamespace(mlp=mlp)])))
    assert fmt.mlx_expert_paths(module + "gate_up_proj", inter) == [
        ("backbone.model.layers.0.mlp.switch_mlp.gate_proj", 0, inter),
        ("backbone.model.layers.0.mlp.switch_mlp.up_proj", inter, 2 * inter)]
    result = mlx_lora.apply_adapter(model, str(adapter))
    assert result["experts"] == 3
    x = rng.standard_normal((tokens, 1, 1, n_in)).astype(np.float32)
    idx = rng.integers(0, experts, size=(tokens, top_k))
    # the router's choice for each token: y[t, k] = (W[e] + 2 B[e] A[e]) x[t],  e = idx[t, k]
    gate = mlp.switch_mlp.gate_proj(x, idx)
    fused_gate = w_gate + 2.0 * np.matmul(b_gu[:, :inter], a_gu)
    for t in range(tokens):
        for k in range(top_k):
            np.testing.assert_allclose(
                gate[t, k, 0], fused_gate[idx[t, k]] @ x[t, 0, 0], rtol=1e-4, atol=1e-4)
    up = mlp.switch_mlp.up_proj(x, idx)
    fused_up = w_up + 2.0 * np.matmul(b_gu[:, inter:], a_gu)
    h = rng.standard_normal((tokens, top_k, 1, inter)).astype(np.float32)
    down = mlp.switch_mlp.down_proj(h, idx)
    fused_down = w_down + 2.0 * np.matmul(b_dn, a_dn)
    for t in range(tokens):
        for k in range(top_k):
            np.testing.assert_allclose(
                up[t, k, 0], fused_up[idx[t, k]] @ x[t, 0, 0], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(
                down[t, k, 0], fused_down[idx[t, k]] @ h[t, k, 0], rtol=1e-4, atol=1e-4)
    # an expert nobody was routed to adds nothing to anybody
    assert not np.allclose(gate, np.matmul(x, w_gate[idx].swapaxes(-1, -2)))


# ---- the env patch on the stock 0.2.0 file -------------------------------------------------

DRAMA3_REL = "lib/python3.12/site-packages/sglang_omni/models/fishaudio_drama3"


def make_env(tmp: Path) -> Path:
    env = tmp / "env"
    package = env / DRAMA3_REL
    package.mkdir(parents=True)
    (env / "lib/python3.12/site-packages/sglang_omni/__init__.py").write_text(
        '__version__ = "0.2.0"\n', encoding="utf-8")
    with open(package / "sglang_model.py", "w", encoding="utf-8", newline="") as handle:
        handle.write((FIXTURES / "sglang_model.py.txt").read_text(encoding="utf-8"))
    return env


def run_patch(script: str, env: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(PATCHES / script), str(env)],
                          capture_output=True, text=True, timeout=60)


def test_the_lora_patch_applies_to_the_stock_file_beside_the_host_embed_patch(tmp_path: Path) -> None:
    stock = (FIXTURES / "sglang_model.py.txt").read_text(encoding="utf-8")
    for order in (("lora", "embed"), ("embed", "lora")):
        env = make_env(tmp_path / "-".join(order))
        for which in order:
            script = (envpatches.DRAMA3_LORA_SCRIPT if which == "lora"
                      else envpatches.DRAMA3_HOST_EMBED_SCRIPT)
            done = run_patch(script, env)
            assert done.returncode == 0 and "PATCHED " in done.stdout, done.stderr
        package = env / DRAMA3_REL
        body = (package / "sglang_model.py").read_text(encoding="utf-8")
        compile(body, "sglang_model.py", "exec")
        assert body.count(envpatches.DRAMA3_LORA_TAG) == 4
        assert body.index("crucible_lora.debug_capture(self, hidden_states, frames, forward_batch)") \
            < body.index("return hidden_states, self.logits_processor(")
        assert body.count(envpatches.DRAMA3_HOST_EMBED_TAG) == 4
        compile((package / "crucible_lora.py").read_text(encoding="utf-8"), "crucible_lora.py", "exec")
        assert (package / "crucible_lora.py").read_text(encoding="utf-8") == (
            PATCHES / "crucible_drama3_lora.py").read_text(encoding="utf-8")
        # the tower is merged between collecting the tensors and copying them in; the
        # backbone is hooked after both are loaded
        assert body.index("self.model.load_weights(backbone_weights())") < body.index(
            "crucible_lora.merge_tower(") < body.index(
            "load_audio_decoder_weights(self.audio_decoder, decoder_weights)") < body.index(
            "crucible_lora.attach_backbone(self.model)")
        assert "from sglang_omni.models.fishaudio_drama3 import crucible_lora" in body
    # alone, it is the stock file plus exactly its own lines
    env = make_env(tmp_path / "alone")
    run_patch(envpatches.DRAMA3_LORA_SCRIPT, env)
    patched = (env / DRAMA3_REL / "sglang_model.py").read_text(encoding="utf-8")
    kept = [line for line in patched.splitlines() if envpatches.DRAMA3_LORA_TAG not in line]
    assert kept == stock.splitlines()[: len(kept)] or set(kept) <= set(stock.splitlines())
    snapshot = env / DRAMA3_REL / "sglang_model.py.orig"
    assert snapshot.read_text(encoding="utf-8") == stock


def test_the_lora_patch_is_idempotent_refreshes_the_runtime_and_refuses_drift(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    assert run_patch(envpatches.DRAMA3_LORA_SCRIPT, env).returncode == 0
    target = env / DRAMA3_REL / "sglang_model.py"
    body = target.read_text(encoding="utf-8")
    again = run_patch(envpatches.DRAMA3_LORA_SCRIPT, env)
    assert "ALREADY_PATCHED " in again.stdout and target.read_text(encoding="utf-8") == body
    (env / DRAMA3_REL / "crucible_lora.py").write_text("# old runtime\n", encoding="utf-8")
    assert "RUNTIME_UPDATED " in run_patch(envpatches.DRAMA3_LORA_SCRIPT, env).stdout
    # another version, and a drifted anchor, write nothing
    other = make_env(tmp_path / "v")
    (other / "lib/python3.12/site-packages/sglang_omni/__init__.py").write_text(
        '__version__ = "0.2.1"\n', encoding="utf-8")
    done = run_patch(envpatches.DRAMA3_LORA_SCRIPT, other)
    assert done.returncode == 2 and "VERSION_MISMATCH" in done.stderr
    assert not (other / DRAMA3_REL / "crucible_lora.py").exists()
    drift = make_env(tmp_path / "d")
    path = drift / DRAMA3_REL / "sglang_model.py"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "load_audio_decoder_weights(self.audio_decoder, decoder_weights)",
        "load_audio_decoder_weights(self.audio_decoder, list(decoder_weights))"), encoding="utf-8")
    done = run_patch(envpatches.DRAMA3_LORA_SCRIPT, drift)
    assert done.returncode == 2 and "ANCHOR_NOT_FOUND" in done.stderr
    assert not (drift / DRAMA3_REL / "crucible_lora.py").exists()


def test_the_registry_knows_the_lora_patch_by_its_marker(tmp_path: Path) -> None:
    patch = envpatches.SGLANG_OMNI_DRAMA3_LORA
    assert patch.marker == envpatches.DRAMA3_LORA_TAG and patch.versions == ("0.2.0",)
    assert (envpatches.TTS_SCRIPTS_DIR / patch.script).is_file()
    env = make_env(tmp_path)
    pins = {"sglang-omni": "0.2.0"}
    before = envpatches.check_patches(env, pins, patches=envpatches.DRAMA3_LORA_PATCHES)
    assert [row["status"] for row in before] == [envpatches.MISSING, envpatches.NO_FILE]
    run_patch(patch.script, env)
    after = envpatches.check_patches(env, pins, patches=envpatches.DRAMA3_LORA_PATCHES)
    assert [row["status"] for row in after] == [envpatches.APPLIED, envpatches.APPLIED]
    # An env patched with an older runtime is refreshed by the same script (owens-pc, v2).
    runtime = env / DRAMA3_REL / "crucible_lora.py"
    runtime.write_text("# an older runtime\n", encoding="utf-8")
    stale = envpatches.check_patches(env, pins, patches=envpatches.DRAMA3_LORA_PATCHES)
    assert [row["status"] for row in stale] == [envpatches.APPLIED, envpatches.MISSING]
    done = run_patch(patch.script, env)
    assert "RUNTIME_UPDATED" in done.stdout
    assert envpatches.DRAMA3_LORA_RUNTIME_MARKER in runtime.read_text(encoding="utf-8")


def test_the_backbone_factors_go_where_the_adapted_linears_are(runtime) -> None:
    """Not the backbone's first parameter: the host-embed patch keeps the embedding on the
    CPU, and factors put there broke CUDA graph capture on owens-pc (2026-12-10)."""
    import torch
    linear = torch.nn.Linear(4, 4, bias=False, device="meta")
    linear.weight = torch.nn.Parameter(torch.zeros(4, 4, device="cpu"))
    meta_only = torch.nn.Linear(4, 4, bias=False, device="meta")
    assert runtime._module_device({"a": meta_only, "b": linear}) == torch.device("cpu")
    assert runtime._module_device({"a": meta_only}) == torch.device("cpu")


# ---- install-lora --------------------------------------------------------------------------


def test_install_lora_places_the_adapter_and_writes_an_adapter_arm(
    fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crucible import drama3fused, drama3lora
    from crucible.voices import VOICES_DIR_ENV, home_voice_path, parse_voice

    monkeypatch.setenv(VOICES_DIR_ENV, str(tmp_path / "voices"))
    make_lora(tmp_path / "lora-7.pt")
    voice_json = tmp_path / "voice.json"
    voice_json.write_text(json.dumps({
        "voice": "ds", "status": "test", "bases": {"cuda-linux": "x/y@" + "a" * 40},
        "fused": {"rank": RANK, "alpha": ALPHA}, "prompt": drama3fused.BUILTIN_PROMPT,
        "sampling": {"temperature": 0.8, "top_k": 30, "ras": drama3fused.COMPILED_RAS},
        "band_chars": None}), encoding="utf-8")
    out = tmp_path / "ad"
    fmt.convert(str(tmp_path / "lora-7.pt"), str(out), alpha=ALPHA, voice_json=str(voice_json),
                say=lambda _l: None)
    base = tmp_path / "base"
    base.mkdir()
    monkeypatch.setattr(drama3lora, "_base", lambda config, kind, doc: (base, "a" * 40, None))
    done = drama3lora.install(None, "cuda-linux", out, "ds-lora", say=lambda _l: None)
    sha = json.loads((out / "adapter.json").read_text(encoding="utf-8"))["sha256"]
    assert done.identity == f"{'a' * 12}+lora-{sha[:12]}" and done.copied
    assert (done.directory / "adapter.safetensors").is_file()
    path = home_voice_path("ds-lora")
    manifest = parse_voice(path.read_text(encoding="utf-8"), path, "ds-lora")
    spec = manifest.spec("cuda-linux")
    assert spec.adapter == str(done.directory) and spec.local_path == base
    assert spec.weights_identity == done.identity and manifest.kind == "checkpoint"
    assert spec.memory_bytes_estimate > 23_500_000_000 and spec.files == ()
    again = drama3lora.install(None, "cuda-linux", out, "ds-lora", say=lambda _l: None)
    assert not again.copied
    # a tampered adapter is refused before anything is placed
    raw = (out / "adapter.safetensors").read_bytes()
    (out / "adapter.safetensors").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(drama3lora.AdapterInstallError, match="hashes"):
        drama3lora.install(None, "cuda-linux", out, "ds-lora2", say=lambda _l: None)


# ---- row order: how sglang places shards, and the unprefixed layer layout ------------------


def sglang_place(shards: list[torch.Tensor]) -> torch.Tensor:
    """What sglang's stacked loaders do at tp=1 (sglang 0.5.10 srt/layers/linear.py:
    MergedColumnParallelLinear.weight_loader / QKVParallelLinear.weight_loader, and
    models/qwen3_5.py's `_make_packed_weight_loader`): `param_data.narrow(output_dim, offset,
    size).copy_(shard)` with offsets that are the running sum of the shard sizes, in the
    order q, k, v / (in_proj_qkv), z. No permutation: rows keep the checkpoint's order."""
    fused = torch.empty(sum(s.shape[0] for s in shards), shards[0].shape[1])
    offset = 0
    for shard in shards:
        fused.narrow(0, offset, shard.shape[0]).copy_(shard)
        offset += shard.shape[0]
    return fused


def test_placing_shards_then_adding_the_lora_equals_adding_it_to_the_placed_weight(
    runtime, adapter_dir, monkeypatch
) -> None:
    """The hook's B rows follow the loader's placement: place W shards and BA shards with the
    same loader, and the fused linear plus the hook equals the placed (W + BA)."""
    out, lora = adapter_dir
    monkeypatch.setenv(runtime.ENV, str(out))
    gen = torch.Generator().manual_seed(21)
    sizes = {"q": Q_ROWS, "k": KV_ROWS, "v": KV_ROWS}
    shards = {p: torch.randn(rows, HIDDEN, generator=gen) for p, rows in sizes.items()}
    z = torch.randn(KV_ROWS, HIDDEN, generator=gen)
    qkv = torch.randn(Q_ROWS, HIDDEN, generator=gen)
    ba = lambda stem: 2.0 * (lora[f"{stem}.lora.b"] @ lora[f"{stem}.lora.a"])    # noqa: E731
    pre = "backbone.layers.3.self_attn."
    placed_w = sglang_place([shards[p] for p in "qkv"])
    placed_ba = sglang_place([ba(f"{pre}{p}_proj") for p in "qkv"])
    zw = sglang_place([qkv, z])
    zba = sglang_place([ba("backbone.layers.0.linear_attn.in_proj_qkv"),
                        ba("backbone.layers.0.linear_attn.in_proj_z")])
    weights = base_weights()
    weights["qkv"], weights["qkvz"] = placed_w, zw
    backbone = fake_backbone(True, weights)
    runtime.attach_backbone(backbone, torch.float32)
    x = torch.randn(4, HIDDEN)
    got, _ = backbone.layers[3].self_attn.qkv_proj(x)
    assert torch.allclose(got, torch.nn.functional.linear(x, placed_w + placed_ba), atol=1e-5)
    got, _ = backbone.layers[0].linear_attn.in_proj_qkvz(x)
    assert torch.allclose(got, torch.nn.functional.linear(x, zw + zba), atol=1e-5)
    # a permuted placement (the failure this guards against) would NOT match
    wrong = sglang_place([ba(f"{pre}{p}_proj") for p in "kvq"])
    assert not torch.allclose(placed_w + wrong, placed_w + placed_ba)


def test_full_attention_linears_resolve_with_or_without_the_self_attn_prefix(
    runtime, adapter_dir, monkeypatch
) -> None:
    """sglang 0.5.10's attention layer holds qkv_proj / o_proj on the layer itself (the
    loader strips `.self_attn`); the version the env pins may keep the prefix."""
    out, lora = adapter_dir
    monkeypatch.setenv(runtime.ENV, str(out))
    weights = base_weights()
    backbone = fake_backbone(True, weights)
    layer = backbone.layers[3]
    flat = Holder()
    flat.qkv_proj, flat.o_proj = layer.self_attn.qkv_proj, layer.self_attn.o_proj
    backbone.layers[3] = flat
    assert runtime.attach_backbone(backbone, torch.float32) == 4
    x = torch.randn(2, HIDDEN)
    got, _ = flat.qkv_proj(x)
    want = torch.nn.functional.linear(x, merged(weights, lora)["qkv"])
    assert torch.allclose(got, want, atol=1e-5)


# ---- the live equivalence tool -------------------------------------------------------------


def test_compare_reports_agreement_and_refuses_runs_of_different_prompts(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import equiv

    rng = np.random.default_rng(0)
    semantic = rng.standard_normal((12, 50)).astype(np.float32) * 3
    heads = rng.standard_normal((9, 12, 40)).astype(np.float32) * 3
    rows = np.array([True] * 8 + [False] * 4)
    np.savez(tmp_path / "a.npz", semantic=semantic, heads=heads, head_rows=rows, rows=np.array(12))
    np.savez(tmp_path / "b.npz", semantic=semantic, heads=heads, head_rows=rows, rows=np.array(12))
    same = equiv.compare(str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), say=lambda _l: None)
    assert same["semantic"]["max_abs"] == 0 and same["semantic"]["top1_agree"] == 1.0
    assert len(same["heads"]) == 9 and same["heads"][0]["rows"] == 8     # only audio rows
    broken = semantic.copy()
    broken[:, :] = np.roll(broken, 1, axis=1)                           # a permuted order
    np.savez(tmp_path / "c.npz", semantic=broken, heads=heads, head_rows=rows, rows=np.array(12))
    lines = []
    bad = equiv.compare(str(tmp_path / "a.npz"), str(tmp_path / "c.npz"), say=lines.append)
    assert bad["semantic"]["top1_agree"] < 0.5 and any("top-1 agree" in line for line in lines)
    np.savez(tmp_path / "d.npz", semantic=semantic[:6], heads=heads[:, :6], head_rows=rows[:6],
             rows=np.array(6))
    with pytest.raises(ValueError, match="same prompt"):
        equiv.compare(str(tmp_path / "a.npz"), str(tmp_path / "d.npz"))
    assert (equiv.fixed_codes(5, 3) == equiv.fixed_codes(5, 3)).all()
    assert equiv.fixed_codes(5, 3).shape == (10, 5) and equiv.fixed_codes(5, 3).max() < 4096


def test_the_debug_dump_is_off_unless_asked_and_writes_teacher_forced_logits(
    runtime, monkeypatch, tmp_path: Path
) -> None:
    class Mode:
        EXTEND, DECODE = "extend", "decode"

    batch_info = types.ModuleType("sglang.srt.model_executor.forward_batch_info")
    batch_info.ForwardMode = Mode
    inputs = types.ModuleType("sglang_omni.models.fishaudio_drama3.model_inputs")

    def next_frame_labels(frames, last_rows, eos):
        nxt = frames.roll(-1, dims=0)
        nxt[last_rows] = 0
        nxt[last_rows, 0] = eos
        return nxt

    inputs.next_frame_labels = next_frame_labels
    for name, module in (("sglang", types.ModuleType("sglang")),
                         ("sglang.srt", types.ModuleType("sglang.srt")),
                         ("sglang.srt.model_executor", types.ModuleType("m")),
                         ("sglang.srt.model_executor.forward_batch_info", batch_info),
                         ("sglang_omni", types.ModuleType("sglang_omni")),
                         ("sglang_omni.models", types.ModuleType("sglang_omni.models")),
                         ("sglang_omni.models.fishaudio_drama3",
                          types.ModuleType("sglang_omni.models.fishaudio_drama3")),
                         ("sglang_omni.models.fishaudio_drama3.model_inputs", inputs)):
        monkeypatch.setitem(sys.modules, name, module)
    rows, dim, vocab, books = 7, 6, 11, 3

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = types.SimpleNamespace(head_count=2, kv_head_count=1, head_dim=3)

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_layers = torch.nn.ModuleList([Layer()])
            self.residual_layers = torch.nn.ModuleList([Layer() for _ in range(books)])
            self.codebook_heads = torch.nn.ModuleList(
                [torch.nn.Linear(dim, vocab, bias=False) for _ in range(books)])
            self.seen = []

        def is_semantic(self, tokens):
            return tokens >= 5

        def shared_input(self, frames):
            return frames.float()

        def run_shared_layers(self, hidden, c0, sem, shared, positions, attention):
            self.seen.append(("shared", c0.clone(), attention(0, hidden[:, :6], hidden[:, :3],
                                                              hidden[:, :3]).shape))
            return hidden

        def run_layer(self, layer, index, hidden, codes, sem, shared, positions, attention, dec):
            assert dec is False
            self.seen.append(("layer", index, codes.clone()))
            return hidden + 1

    owner = types.SimpleNamespace(
        config=types.SimpleNamespace(eos_token_id=99),
        lm_head=types.SimpleNamespace(weight=torch.randn(9, dim)),
        audio_decoder=Decoder())
    frames = torch.arange(rows * 4).view(rows, 4) % 9
    batch = types.SimpleNamespace(
        forward_mode=Mode.EXTEND, batch_size=1, extend_num_tokens=rows,
        extend_start_loc=torch.tensor([0]), extend_seq_lens=torch.tensor([rows]),
        positions=torch.arange(rows))
    hidden = torch.randn(rows + 2, dim)                       # padded rows are ignored
    monkeypatch.delenv(runtime.DEBUG_ENV, raising=False)
    runtime.debug_capture(owner, hidden, frames, batch)
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv(runtime.DEBUG_ENV, str(tmp_path / "dump"))
    monkeypatch.setenv(runtime.DEBUG_ROWS_ENV, "4")
    batch.forward_mode = Mode.DECODE
    runtime.debug_capture(owner, hidden, frames, batch)
    batch.forward_mode, batch.batch_size = Mode.EXTEND, 2
    runtime.debug_capture(owner, hidden, frames, batch)
    assert not (tmp_path / "dump").exists()
    batch.batch_size = 1
    runtime.debug_capture(owner, hidden, frames, batch)
    saved = np.load(tmp_path / "dump" / "prefill-0000.npz")
    assert saved["semantic"].shape == (4, 9) and saved["heads"].shape == (books, 4, vocab)
    assert saved["head_rows"].shape == (4,) and int(saved["rows"]) == rows
    np.testing.assert_allclose(
        saved["semantic"], (hidden[:rows] @ owner.lm_head.weight.T)[-4:].numpy(), rtol=1e-5, atol=1e-5)
    # the tower was teacher-forced with the NEXT frame's codes: row p gets frame p + 1, and the
    # last row the eos placeholder
    shared = owner.audio_decoder.seen[0]
    assert torch.equal(shared[1][:-1], frames[1:, 1]) and shared[1][-1] == 0
    assert torch.equal(owner.audio_decoder.seen[1][2][:-1], frames[1:, 1])
    assert shared[2] == (rows, 6)                             # the dense attention's output
    # head k sees the tower state after k + 1 residual layers (here: hidden + k + 1)
    expected = owner.audio_decoder.codebook_heads[2](hidden[:rows] + 3).detach().float()
    np.testing.assert_allclose(saved["heads"][2], expected[-4:].numpy(), rtol=1e-4, atol=1e-4)


def test_the_dense_attention_is_causal_gqa(runtime) -> None:
    decoder = types.SimpleNamespace(shared_layers=[types.SimpleNamespace(
        self_attn=types.SimpleNamespace(head_count=4, kv_head_count=2, head_dim=5))])
    attention = runtime._DenseAttention(decoder)
    gen = torch.Generator().manual_seed(4)
    rows = 6
    q, k, v = (torch.randn(rows, 20, generator=gen), torch.randn(rows, 10, generator=gen),
               torch.randn(rows, 10, generator=gen))
    got = attention(0, q, k, v)
    expected = torch.zeros(rows, 20)
    for head in range(4):
        kv = head // 2
        qh = q[:, head * 5:(head + 1) * 5]
        kh, vh = k[:, kv * 5:(kv + 1) * 5], v[:, kv * 5:(kv + 1) * 5]
        scores = (qh @ kh.T) / 5 ** 0.5
        scores = scores.masked_fill(torch.triu(torch.ones(rows, rows), 1).bool(), float("-inf"))
        expected[:, head * 5:(head + 1) * 5] = scores.softmax(-1) @ vh
    assert torch.allclose(got, expected, atol=1e-5)

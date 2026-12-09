"""A fused Drama 3 fine-tune: the per-voice GGUF build, the export's checks, the test voice."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from crucible import drama3fused
from crucible.voices import parse_voice

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"


@pytest.fixture()
def fused(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import fused as module
    return module


def _string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _base_gguf(path: Path) -> bytes:
    """A two-tensor audio.cpp GGUF: an anonymous Q8_0 [out 2, in 32] matrix named through
    audiocpp.tensor_names, then a directly named F32 vector."""
    names = ["model_weights/model.layers.0.proj.weight", "model_weights/model.norm.weight"]
    kv = _string("general.architecture") + struct.pack("<I", 8) + _string("audiocpp")
    kv += _string("audiocpp.tensor_names") + struct.pack("<IIQ", 9, 8, len(names))
    kv += b"".join(_string(n) for n in names)
    q8 = bytes(range(68))            # two Q8_0 blocks of 32
    f32 = np.arange(4, dtype=np.float32).tobytes()
    infos = (_string("_audiocpp.0") + struct.pack("<I", 2) + struct.pack("<QQ", 32, 2)
             + struct.pack("<IQ", 8, 0))
    infos += (_string(names[1]) + struct.pack("<I", 1) + struct.pack("<Q", 4)
              + struct.pack("<IQ", 0, 96))
    head = b"GGUF" + struct.pack("<IQQ", 3, 2, 2) + kv + infos
    head += b"\0" * (-len(head) % 32)
    data = q8 + b"\0" * (96 - 68) + f32
    path.write_bytes(head + data)
    return f32


def _overlay(path: Path, values: np.ndarray, name="model.layers.0.proj.weight", shape=(2, 32)):
    bf16 = (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
    header = json.dumps({name: {"dtype": "BF16", "shape": list(shape),
                                "data_offsets": [0, len(bf16)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + bf16)


def test_the_overlay_lands_f16_by_name_and_the_rest_is_copied(fused, tmp_path) -> None:
    f32 = _base_gguf(tmp_path / "base.gguf")
    values = np.linspace(-2, 2, 64, dtype=np.float32)
    _overlay(tmp_path / "o.safetensors", values)
    result = fused.build(str(tmp_path / "base.gguf"), str(tmp_path / "o.safetensors"),
                         str(tmp_path / "out.gguf"), say=lambda line: None)
    assert result["replaced"] == 1 and result["tensors"] == 2
    out = fused.Gguf(str(tmp_path / "out.gguf"))
    first, second = out.tensors
    assert first["logical"] == "model_weights/model.layers.0.proj.weight"
    assert first["type"] == fused.TYPE_F16 and first["dims"] == [32, 2]
    raw = (tmp_path / "out.gguf").read_bytes()
    got = np.frombuffer(raw[out.data_start + first["offset"]:][:128], dtype=np.float16)
    want = ((values.view(np.uint32) >> 16) << 16).view(np.float32).astype(np.float16)
    assert np.array_equal(got, want)
    assert raw[out.data_start + second["offset"]:][:16] == f32
    assert not (tmp_path / "out.gguf.partial").exists()


def test_an_overlay_the_base_does_not_hold_or_shapes_differently_is_refused(fused, tmp_path):
    _base_gguf(tmp_path / "base.gguf")
    values = np.zeros(64, dtype=np.float32)
    _overlay(tmp_path / "a.safetensors", values, name="model.layers.9.proj.weight")
    with pytest.raises(fused.FusedError, match="not in the base"):
        fused.build(str(tmp_path / "base.gguf"), str(tmp_path / "a.safetensors"),
                    str(tmp_path / "x.gguf"), say=lambda line: None)
    _overlay(tmp_path / "b.safetensors", values, shape=(32, 2))
    with pytest.raises(fused.FusedError, match="layouts disagree"):
        fused.build(str(tmp_path / "base.gguf"), str(tmp_path / "b.safetensors"),
                    str(tmp_path / "x.gguf"), say=lambda line: None)


def test_a_value_beyond_f16_is_refused(fused, tmp_path) -> None:
    _base_gguf(tmp_path / "base.gguf")
    values = np.zeros(64, dtype=np.float32)
    values[3] = 1e6
    _overlay(tmp_path / "o.safetensors", values)
    with pytest.raises(fused.FusedError, match="beyond f16"):
        fused.build(str(tmp_path / "base.gguf"), str(tmp_path / "o.safetensors"),
                    str(tmp_path / "x.gguf"), say=lambda line: None)


EXPORT = {
    "voice": "deathstalker", "status": "test",
    "bases": {"mlx-darwin": "x"}, "fused": {},
    "prompt": dict(drama3fused.BUILTIN_PROMPT),
    "sampling": {"temperature": 0.8, "top_p": 0.95, "top_k": 30,
                 "ras": dict(drama3fused.COMPILED_RAS)},
}


def test_the_export_must_match_what_the_mac_compiles_in() -> None:
    assert drama3fused.check_export(EXPORT) == ()
    other = json.loads(json.dumps(EXPORT))
    other["sampling"]["ras"]["window_frames"] = 32
    with pytest.raises(drama3fused.FusedInstallError, match="compiles in"):
        drama3fused.check_export(other)
    other = json.loads(json.dumps(EXPORT))
    other["prompt"]["instruction"] = "read this aloud"
    with pytest.raises(drama3fused.FusedInstallError, match="builds"):
        drama3fused.check_export(other)
    other = json.loads(json.dumps(EXPORT))
    other["sampling"]["top_k"] = 50
    assert "above 30" in drama3fused.check_export(other)[0]


TEST_VOICE = """
[voice]
id = "t-d3"
display = "t"
kind = "checkpoint"
narrator_engine = "drama3"
language = "en"
sample_rate = 44100
test = true

[voice.pace]

[voice.backends.mlx-darwin]
path = "/x/fused"
identity = "060acc8e5d9e+4d2fb40b1be7"
files = ["m.gguf"]
memory_bytes_estimate = 34_000_000_000
estimate_basis = "declared"
estimate_note = "n"
sampling = { temperature = 0.8, top_p = 0.95, top_k = 30 }
sampling_reason = "the fine-tune's own"
"""


def test_a_test_voice_is_never_offered(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from crucible import fit
    from crucible.jobs.tts import common

    voice = parse_voice(TEST_VOICE, Path("t-d3.toml"), "t-d3")
    assert voice.test is True
    candidates = fit.CatalogCandidates(load=lambda: {"t-d3": voice})
    assert candidates("mlx-darwin") == ()
    monkeypatch.setattr(common, "load_voices", lambda: {"t-d3": voice})
    monkeypatch.setattr(common, "unserved_pins", lambda: {})
    assert common.voice_rows(None, None, None) == []


def test_a_job_may_still_name_a_test_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from crucible.jobs.tts import common

    voice = parse_voice(TEST_VOICE, Path("t-d3.toml"), "t-d3")
    monkeypatch.setattr(common, "load_voices", lambda: {"t-d3": voice})
    monkeypatch.setattr(common.weights, "installed", lambda *a, **k: None)
    residency = SimpleNamespace(is_resident=lambda kind, model: False)
    config = SimpleNamespace(backend_kind="mlx-darwin")
    assert [d.id for d in common.describe_voices(config, residency)] == ["t-d3"]


def test_a_relative_export_is_read_from_the_callers_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from crucible.cli import voices as cli

    home, caller = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    caller.mkdir()
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.chdir(home)                       # what the launcher does
    monkeypatch.setenv("OLDPWD", str(caller))     # what sh leaves behind
    assert cli.caller_path("export") == (caller / "export").resolve()
    assert cli.caller_path(str(tmp_path / "abs")) == tmp_path / "abs"
    monkeypatch.chdir(caller)                     # run from a checkout: plain cwd
    assert cli.caller_path("export") == (caller / "export").resolve()


def _reinstall(monkeypatch, tmp_path, **flags):
    """install() for a cached build: the GGUF and its stamp are already there."""
    import hashlib

    monkeypatch.setenv("CRUCIBLE_HOME", str(tmp_path / "home"))
    export = tmp_path / "export"
    export.mkdir(exist_ok=True)
    (export / "overlay.safetensors").write_bytes(b"overlay")
    sha = hashlib.sha256(b"overlay").hexdigest()
    document = json.loads(json.dumps(EXPORT))
    document.update(status="release", fused={"sha256": sha}, band_chars=None)
    (export / "voice.json").write_text(json.dumps(document), encoding="utf-8")
    revision = "060acc8e5d9e5d16baf647c775dfe1a1438f5f35"
    base_file = "base.gguf"
    monkeypatch.setattr(drama3fused, "_base",
                        lambda config, doc: (tmp_path / base_file, revision, base_file))
    directory = tmp_path / "home" / "voices" / "_fused" / f"{revision[:12]}-{sha[:12]}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / base_file).write_bytes(b"GGUF")
    (directory / drama3fused.FUSED_STAMP).write_text("{}", encoding="utf-8")
    said = []
    drama3fused.install(None, "mlx-darwin", export, "ds", say=said.append, **flags)
    path = tmp_path / "home" / "voices" / "ds.toml"
    return parse_voice(path.read_text(encoding="utf-8"), path, "ds"), said, directory


def test_a_reinstall_keeps_the_cap_and_a_stated_target_replaces_the_old_band(
        monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    voice, _, directory = _reinstall(monkeypatch, tmp_path, max_chars=1000,
                                     max_chars_basis="placeholder")
    assert voice.history is None and (directory / "overlay.safetensors").is_file()
    assert voice.spec("mlx-darwin").max_chars == 1000
    # Owen, 2026-12-09: a Drama 3 fine-tune packs toward 400 unless told otherwise.
    assert voice.pace.target_chars == 400
    # an earlier install (or a hand edit) left a band; the next install keeps it...
    path = tmp_path / "home" / "voices" / "ds.toml"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("[voice.pace]\ntarget_chars = 400\n",
                                 "[voice.pace]\nsafe_min_chars = 300\n"
                                 "safe_max_chars = 1000\n", 1), encoding="utf-8")
    voice, _, _ = _reinstall(monkeypatch, tmp_path)
    assert (voice.pace.safe_min_chars, voice.pace.safe_max_chars) == (300, 1000)
    assert voice.spec("mlx-darwin").max_chars == 1000
    assert voice.spec("mlx-darwin").max_chars_basis == "placeholder"
    # ...until a target is stated, which replaces it.
    voice, said, _ = _reinstall(monkeypatch, tmp_path, target_chars=550)
    assert voice.pace.target_chars == 550 and voice.pace.safe_max_chars is None
    assert any("safe_max_chars" in line for line in said)


def test_a_first_install_packs_toward_400_under_500(monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path) -> None:
    voice, _, _ = _reinstall(monkeypatch, tmp_path)
    assert voice.pace.target_chars == 400
    assert voice.spec("mlx-darwin").max_chars == 500
    assert voice.spec("mlx-darwin").max_chars_basis == "placeholder"

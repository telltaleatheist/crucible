"""Drama 3 on sglang-omni 0.2.0, the PC's backend (CRU-56): the parts that run without a GPU."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from crucible.drama3options import SGLANG, resolve
from crucible.engines.narrator import Drama3Sgl, NarratorEngine
from crucible.envpatches import DRAMA3_HISTORY_MARK
from crucible.narratorengines import DRAMA3

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine import protocol
    from crucible_higgs.engine.drama3 import engine, sgl_served
    return engine, sgl_served, protocol


def _wav(path: Path, payload: bytes = b"RIFFxxxxWAVE") -> Path:
    path.write_bytes(payload)
    return path


def test_a_request_carries_sampling_no_seed_and_history_as_marked_references(
    worker, tmp_path: Path
) -> None:
    _, sgl_served, protocol = worker
    assert sgl_served.HISTORY_MARK == DRAMA3_HISTORY_MARK
    anchor = _wav(tmp_path / "a.wav", b"anchor")
    previous = _wav(tmp_path / "p.wav", b"previous")
    request = protocol.SpeechRequest(
        text="Now this.", voice=protocol.DefaultVoice(name="ds"), max_new_tokens=900,
        seed=7, sampling={"temperature": 1.0, "top_p": 0.9, "top_k": 4097.0})
    body = sgl_served.build_request_body(
        request, [("Anchor.", str(anchor)), ("Previous.", str(previous))])
    assert body["input"] == "Now this." and body["max_new_tokens"] == 900
    assert (body["temperature"], body["top_p"], body["top_k"]) == (1.0, 0.9, 4097)
    assert "seed" not in body                      # sglang-omni refuses one
    assert [r["text"] for r in body["references"]] == [
        DRAMA3_HISTORY_MARK + "Anchor.", DRAMA3_HISTORY_MARK + "Previous."]
    assert base64.b64decode(body["references"][0]["data"]) == b"anchor"
    assert body["references"][1]["media_type"] == "audio/wav"


def test_a_zero_shot_clip_leads_the_references_unmarked(worker, tmp_path: Path) -> None:
    _, sgl_served, protocol = worker
    clip = _wav(tmp_path / "ref.wav", b"clip")
    voice = protocol.ClipsVoice(
        clips=(protocol.ReferenceClip(path=str(clip), transcript="Hello there."),), name="z")
    request = protocol.SpeechRequest(text="Go.", voice=voice, max_new_tokens=10)
    body = sgl_served.build_request_body(request, [("Before.", str(clip))])
    assert [r["text"] for r in body["references"]] == [
        "Hello there.", DRAMA3_HISTORY_MARK + "Before."]
    no_history = sgl_served.build_request_body(request)
    assert len(no_history["references"]) == 1
    plain = sgl_served.build_request_body(
        protocol.SpeechRequest(text="Go.", voice=protocol.DefaultVoice(name="d"),
                               max_new_tokens=10))
    assert "references" not in plain and "temperature" not in plain


def test_the_context_floor_is_at_least_8192_rows(worker, monkeypatch) -> None:
    _, sgl_served, _ = worker
    monkeypatch.delenv(sgl_served.CONTEXT_ENV, raising=False)
    monkeypatch.setenv(sgl_served.CONTEXT_LENGTH_ENV, "4096")
    assert sgl_served.context_length() == 8192
    monkeypatch.setenv(sgl_served.CONTEXT_ENV, "12288")
    assert sgl_served.context_length() == 12288


def test_the_launcher_ships_and_states_every_flag(worker) -> None:
    _, sgl_served, _ = worker
    script = Path(sgl_served.launch_script()).read_text(encoding="utf-8")
    for flag in ("--vocoder.factory.decode_window_frames 8",
                 '--tts_engine.factory.max_running_requests "$WIDTH"',
                 '--tts_engine.factory.context_length "$CONTEXT"',
                 '--tts_engine.gpu_memory_fraction "$FRACTION"',
                 "crucible drama3-history:prompt.py",
                 "--preprocessing.factory.max_reference_audio_seconds 180",
                 "--tts_engine.factory.enable_async_decode true"):
        assert flag in script
    assert "kill -9" not in script and "SIGKILL" not in script


def test_the_worker_resolves_a_voice_to_the_sglang_model_dir(
    worker, tmp_path: Path, monkeypatch
) -> None:
    engine, sgl_served, _ = worker
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    doc = tmp_path / "voices.json"
    doc.write_text(json.dumps({"ds": {"kind": "checkpoint", "checkpointDir": str(model),
                                      "sglModelDir": str(model), "maxChars": 500}}),
                   encoding="utf-8")
    monkeypatch.setenv("NARRATOR_HIGGS_VOICES", str(doc))
    monkeypatch.setenv(engine.BACKEND_ENV, engine.SGL_BACKEND)
    monkeypatch.setenv(sgl_served.MODEL_ENV, str(model))
    config = engine.drama3_config_from_worker_kwargs(voice="ds")
    assert config.backend == engine.SGL_BACKEND and config.sgl_model_dir == str(model)
    assert config.model_dir == str(model) and config.context_tokens >= 8192
    monkeypatch.setenv(sgl_served.MODEL_ENV, str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="no sglang model directory"):
        engine.drama3_config_from_worker_kwargs(voice="ds")


def test_on_the_pc_the_options_are_sglang_with_its_limits_said() -> None:
    options = resolve(None, {"temperature": 1.0}, backend_kind="cuda-linux")
    assert options.engine == SGLANG and options.launch()["serving_env"] == SGLANG
    assert options.launch()["max_num_seqs"] == 6        # Owen, 2026-12-10
    shown = options.to_dict()
    assert shown["engine"] == {"value": SGLANG, "source": "machine"}
    assert shown["seed"]["value"] is None and "refuses a seed" in shown["seed"]["note"]
    assert shown["history_codes"] == {"value": "generated", "source": "default"}
    assert resolve(None, {}, backend_kind="cuda-linux",
                   history_codes="reencode").launch()["history_codes"] == "reencode"
    assert resolve(None, {}, backend_kind="cuda-linux", width=2).launch()["max_num_seqs"] == 2
    with pytest.raises(ValueError, match="doesn't run on this PC"):
        resolve(None, {}, backend_kind="cuda-linux", engine="mlx")
    with pytest.raises(ValueError, match="runs on cuda-linux"):
        resolve(None, {}, backend_kind="mlx-darwin", engine=SGLANG)


class _Voices:
    def __init__(self, root: Path) -> None:
        self.path = root / "voices.json"

    def environment(self) -> dict[str, str]:
        return {"NARRATOR_HIGGS_VOICES": str(self.path)}


def test_the_narrator_states_the_sglang_launch(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "codec.pth").write_bytes(b"")
    sgl = Drama3Sgl(env_prefix=tmp_path / "env", model_dir=model, codec_dir=model, width=4)
    narrator = NarratorEngine(
        narrator_engine=DRAMA3, python=tmp_path / "env/bin/python",
        log_path=tmp_path / "narrator.log", serving_stack=None, max_num_seqs=None,
        mem_fraction=None, context_length=8192, stall_guard=None, voices=_Voices(tmp_path),
        mlx_total_bytes=None, drama3_sgl=sgl)
    env = narrator.environment()
    assert env["DRAMA3_BACKEND"] == "sglang" and env["DRAMA3_SGL_WIDTH"] == "4"
    assert env["DRAMA3_SGL_MODEL"] == str(model) and env["DRAMA3_SGL_CODEC"] == str(model)
    assert int(env["DRAMA3_SGL_PORT"]) > 0 and env["DRAMA3_SERVER_LOG"].endswith("-sglang.log")
    assert "DRAMA3_AUDIOCPP_SERVER" not in env


def test_the_narrator_applies_missing_drama3_patches_before_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A release that adds a Drama 3 env patch reaches an env built before it (CRU-56:
    3.11.48 refused `ENV_UNPATCHED: crucible drama3-history` on the PC's first load)."""
    from crucible import envpatches
    from crucible.engines import narrator as narrator_module

    assert envpatches.SGLANG_OMNI_DRAMA3_HISTORY_PROMPT in envpatches.DRAMA3_SGL_PATCHES
    seen = []
    monkeypatch.setattr(narrator_module.envpatches, "ensure_applied",
                        lambda patches, env_dir, python, **kw: seen.append((patches, env_dir)))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    (model / "codec.pth").write_bytes(b"")
    env = tmp_path / "env"
    sgl = Drama3Sgl(env_prefix=env, model_dir=model, codec_dir=model, width=4)
    narrator = NarratorEngine(
        narrator_engine=DRAMA3, python=env / "bin/python", log_path=tmp_path / "n.log",
        serving_stack=None, max_num_seqs=None, mem_fraction=None, context_length=8192,
        stall_guard=None, voices=_Voices(tmp_path), mlx_total_bytes=None, drama3_sgl=sgl)
    narrator._require_drama3_patched(env)
    assert seen == [(envpatches.DRAMA3_SGL_PATCHES, env)]


def test_history_with_known_codes_sends_them_instead_of_the_audio(worker, tmp_path) -> None:
    _, sgl_served, protocol = worker
    anchor = _wav(tmp_path / "a.wav", b"anchor")
    previous = _wav(tmp_path / "p.wav", b"previous")
    request = protocol.SpeechRequest(text="Now.", voice=protocol.DefaultVoice(name="ds"),
                                     max_new_tokens=10)
    codes = [[1, 2, 3]] * 10
    body = sgl_served.build_request_body(
        request, [("Anchor.", str(anchor)), ("Previous.", str(previous))],
        {str(anchor.resolve()): codes})
    first, second = body["references"]
    assert first == {"vq_codes": codes, "text": DRAMA3_HISTORY_MARK + "Anchor."}
    assert "data" in second and "vq_codes" not in second      # no codes known: the audio


def test_the_backend_takes_the_codes_the_server_wrote_and_pins_them_to_the_take(
    worker, tmp_path, monkeypatch
) -> None:
    import numpy as np
    _, sgl_served, _ = worker
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv(sgl_served.HISTORY_CODES_ENV, raising=False)
    backend = sgl_served.SglServedBackend(env_prefix=str(tmp_path), model_dir=str(model),
                                         port=1)
    assert backend.history_codes == "generated"
    assert backend.launch_environment()[sgl_served.CODES_DIR_ENV] == backend.codes_dir
    import os
    os.makedirs(backend.codes_dir, exist_ok=True)
    written = np.arange(30, dtype=np.int16).reshape(10, 3)
    np.save(os.path.join(backend.codes_dir, "speech-abc.npy"), written)
    codes = backend._take_codes("speech-abc")
    assert codes == written.astype(int).tolist()
    assert not os.listdir(backend.codes_dir)                   # read once, removed
    audio = np.zeros(10, dtype=np.float32)
    backend._recent_codes.append((audio, codes))
    assert backend.note_take(str(tmp_path / "take-1.wav"), audio)
    assert backend._codes_by_path[str((tmp_path / "take-1.wav").resolve())] == codes
    assert not backend.note_take(str(tmp_path / "take-2.wav"), np.zeros(10, np.float32))
    monkeypatch.setenv(sgl_served.HISTORY_CODES_ENV, "reencode")
    off = sgl_served.SglServedBackend(env_prefix=str(tmp_path), model_dir=str(model), port=2)
    assert sgl_served.CODES_DIR_ENV not in off.launch_environment()
    assert off._take_codes("speech-abc") is None

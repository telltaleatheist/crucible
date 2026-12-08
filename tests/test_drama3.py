"""Fish Audio Drama 3 as a narrator engine (CRU-54): the Crucible side and the worker's."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from crucible import jobenv
from crucible.engines import EngineError, build_voice_engine
from crucible.engines.narrator import (
    AUDIOCPP_SERVER_VARIABLE,
    DRAMA3_CACHE_DIR_VARIABLE,
    DRAMA3_PORT_VARIABLE,
    DRAMA3_SERVER_LOG_VARIABLE,
    ENGINE_VARIABLE,
)
from crucible.narratorengines import (
    DRAMA3,
    HIGGS_V3,
    NARRATOR_ENGINE_EDGES,
    engine_unavailable,
    engines_on,
)
from crucible.narratorvoices import DOCUMENT_VARIABLE, not_served_here
from crucible.voicecatalog import engine_voices
from crucible.voicereference import ClipEntry
from crucible.voices import VoiceError, parse_voice

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"
GGUF = "drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf"

A_VOICE = f"""
[voice]
id = "d3"
display = "d3"
kind = "zeroshot"
narrator_engine = "drama3"
language = "en"
sample_rate = 44100

[voice.pace]

[voice.backends.mlx-darwin]
hf_repo = "Jmica/Drama-3-GGUF"
revision = "060acc8e5d9e5d16baf647c775dfe1a1438f5f35"
files = ["{GGUF}"]
memory_bytes_estimate = 40_000_000_000
estimate_basis = "declared"
estimate_note = "a note"
sampling = {{ temperature = 1.0, top_p = 0.9, top_k = 4097 }}
clips = "from-request"
"""


def _voice(text: str = A_VOICE):
    return parse_voice(text, Path("d3.toml"), "d3")


def test_drama3_runs_on_the_mac_and_is_refused_on_the_pc_by_name() -> None:
    assert DRAMA3 in engines_on("mlx-darwin")
    assert engines_on("cuda-linux") == (HIGGS_V3,)
    why = engine_unavailable(DRAMA3, "cuda-linux")
    assert why is not None and why.startswith("Drama 3 is not available on this PC yet")
    assert engine_unavailable(DRAMA3, "mlx-darwin") is None


def test_the_pc_has_no_drama3_env_and_says_why() -> None:
    with pytest.raises(jobenv.EnvError, match="not available on this PC yet"):
        jobenv.tts_env(DRAMA3, "cuda-linux")
    assert jobenv.tts_env(DRAMA3, "mlx-darwin").key == "tts"
    keys = [spec.key for spec in jobenv.every_env("cuda-linux") if spec.job_type == "tts"]
    assert not any("drama3" in key for key in keys)


def test_the_engine_row_pins_one_gguf_on_the_mac_and_has_no_pc_arm() -> None:
    voice = engine_voices()["drama3-zeroshot"]
    assert voice.narrator_engine == DRAMA3 and voice.sample_rate == 44100
    assert voice.serving is None
    assert not voice.supports("cuda-linux")
    spec = voice.spec("mlx-darwin")
    assert spec.files == (GGUF,) and spec.clips_from_request
    assert not_served_here(voice, "cuda-linux") == engine_unavailable(DRAMA3, "cuda-linux")


def test_a_drama3_pin_must_name_its_file() -> None:
    with pytest.raises(VoiceError, match="names no files"):
        _voice(A_VOICE.replace(f'files = ["{GGUF}"]\n', ""))


def test_a_higgs_arm_may_not_name_files() -> None:
    text = (A_VOICE.replace('narrator_engine = "drama3"', 'narrator_engine = "higgs-v3"')
            .replace("temperature = 1.0, top_p = 0.9, top_k = 4097",
                     "temperature = 0.8, top_p = 0.95, top_k = 50")
            .replace("[voice.pace]\n", "[voice.pace]\n\n[voice.serving]\n"
                     'max_num_seqs = 1\nmax_num_seqs_note = "n"\n'))
    with pytest.raises(VoiceError, match="serves its whole"):
        _voice(text)


def test_files_must_be_one_gguf_inside_the_repo() -> None:
    with pytest.raises(VoiceError, match="runs one GGUF"):
        _voice(A_VOICE.replace(f'files = ["{GGUF}"]', f'files = ["{GGUF}", "b.gguf"]'))
    with pytest.raises(VoiceError, match="relative and inside"):
        _voice(A_VOICE.replace(f'files = ["{GGUF}"]', 'files = ["../x.gguf"]'))


def test_the_document_names_the_gguf_and_the_reference(tmp_path: Path) -> None:
    voice = _voice()
    clip_path = tmp_path / "ref.wav"
    clip_path.write_bytes(b"RIFF")
    clip = ClipEntry(path=clip_path, transcript="Said in it.", seconds=8.5)
    from crucible.narratorvoices import voice_entry
    entry = voice_entry(voice, voice.spec("mlx-darwin"), tmp_path / "w", clip)
    assert entry["kind"] == "clips"
    assert entry["checkpointDir"] == str(tmp_path / "w")
    assert entry["ggufFile"] == GGUF
    assert entry["sampling"] == {"temperature": 1.0, "topP": 0.9, "topK": 4097}


def _document(tmp_path: Path):
    voice = _voice()
    from crucible.narratorvoices import VoicesDocument
    path = tmp_path / "doc.json"
    path.write_text("{}", encoding="utf-8")
    return VoicesDocument(path=path, voices={"d3": {}}, base_weights=None), voice


def test_the_worker_is_told_the_server_its_port_log_and_cache(tmp_path: Path) -> None:
    document, _ = _document(tmp_path)
    server = tmp_path / "audiocpp_server"
    server.write_bytes(b"")
    built = build_voice_engine(
        DRAMA3, tmp_path / "python", tmp_path / "drama3.log",
        serving_stack=None, max_num_seqs=None, mem_fraction=None, context_length=None,
        stall_guard=None, voices=document, mlx_total_bytes=None,
        audiocpp_server=server, drama3_cache_dir=tmp_path / "cache",
    )
    environment = built.environment()
    assert environment[ENGINE_VARIABLE] == DRAMA3
    assert environment[AUDIOCPP_SERVER_VARIABLE] == str(server)
    assert int(environment[DRAMA3_PORT_VARIABLE]) > 0
    assert environment[DRAMA3_SERVER_LOG_VARIABLE] == str(tmp_path / "drama3-audiocpp.log")
    assert environment[DRAMA3_CACHE_DIR_VARIABLE] == str(tmp_path / "cache")
    assert environment[DOCUMENT_VARIABLE] == str(document.path)
    assert not any(key.startswith("HIGGS_") for key in environment)


def test_a_drama3_worker_without_its_server_is_refused(tmp_path: Path) -> None:
    document, _ = _document(tmp_path)
    for server in (None, tmp_path / "absent"):
        with pytest.raises(EngineError, match="audio.cpp's server"):
            build_voice_engine(
                DRAMA3, tmp_path / "python", tmp_path / "drama3.log",
                serving_stack=None, max_num_seqs=None, mem_fraction=None,
                context_length=None, stall_guard=None, voices=document,
                mlx_total_bytes=None, audiocpp_server=server,
            )


def test_the_edges_match_the_workers() -> None:
    sys.path.insert(0, str(WORKER_ROOT))
    try:
        from crucible_higgs.engine.drama3 import Drama3Engine
    finally:
        sys.path.remove(str(WORKER_ROOT))
    edges = NARRATOR_ENGINE_EDGES[DRAMA3]
    assert edges["fade_in_ms"] == Drama3Engine.edge_fade.in_ms
    assert edges["fade_out_ms"] == Drama3Engine.edge_fade.out_ms
    assert edges["pads"] is Drama3Engine.pads


# ---- the worker ------------------------------------------------------------------------------


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine import drama3
    from crucible_higgs.engine.drama3 import engine, served
    return drama3, engine, served


def _clips_voice(tmp_path: Path, seconds: float = 8.5):
    from crucible_higgs.engine.protocol import ClipsVoice, ReferenceClip
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF")
    return ClipsVoice(clips=(ReferenceClip(path=str(ref), transcript="Said in it.",
                                           seconds=seconds),), name="d3")


def _config(worker, tmp_path: Path, **kwargs):
    _, engine, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    return engine.Drama3Config(voice=_clips_voice(tmp_path), gguf_path=str(gguf), **kwargs)


def test_the_request_carries_the_reference_by_path_and_one_generation(worker, tmp_path) -> None:
    _, _, served = worker
    from crucible_higgs.engine.protocol import SpeechRequest
    voice = _clips_voice(tmp_path)
    body = served.build_request_body(
        SpeechRequest(text="Hello there.", voice=voice, max_new_tokens=300, seed=1234,
                      sampling={"temperature": 0.9, "top_p": 0.9, "top_k": 4097}),
        text_chunk_size=13)
    assert body["model"] == "drama-3" and body["input"] == "Hello there."
    assert body["max_tokens"] == 300 and body["seed"] == 1234
    assert body["options"] == {"text_chunk_size": 13}
    assert body["voice_ref"] == {"type": "path", "path": str((tmp_path / "ref.wav").resolve())}
    assert body["reference_text"] == "Said in it."
    assert body["top_k"] == 4097 and isinstance(body["top_k"], int)
    with pytest.raises(ValueError, match="repetition_penalty"):
        served.build_request_body(
            SpeechRequest(text="x", voice=voice, max_new_tokens=1,
                          sampling={"repetition_penalty": 1.1}), text_chunk_size=2)


def test_the_server_config_is_the_proven_one(worker, monkeypatch) -> None:
    _, _, served = worker
    monkeypatch.delenv(served.SESSION_OPTIONS_ENV, raising=False)
    monkeypatch.delenv(served.THREADS_ENV, raising=False)
    config = served.server_config("/w/m.gguf", 8302, cache_dir="/c")
    model = config["models"][0]
    assert config["backend"] == "metal" and config["lazy_load"] is False and config["ui"] is False
    assert model["family"] == "fish_drama3" and model["mode"] == "offline"
    assert model["session_options"] == {
        "moe_cpu_expert_layers": 0, "fish_drama3.context_length": 4096,
        "fish_drama3.device_sampling": True,
        "fish_drama3.reference_cache_dir": "/c"}
    monkeypatch.setenv(served.SESSION_OPTIONS_ENV, '{"fish_drama3.reuse_reference_prefill": true}')
    monkeypatch.setenv(served.THREADS_ENV, "12")
    config = served.server_config("/w/m.gguf", 8302)
    assert config["threads"] == 12
    assert config["models"][0]["session_options"]["fish_drama3.reuse_reference_prefill"] is True


def test_the_frame_cap_fits_the_context_after_the_reference(worker, tmp_path) -> None:
    config = _config(worker, tmp_path)
    cap = config.cap_frames("x" * 300)
    # 300 chars at the slow edge is ~20.7 s; twice that plus 6 s at ~21.5 fps.
    assert 1000 < cap < 1100
    assert config.cap_frames("x" * 300) <= 4096 - 183 - 300 - 64
    with pytest.raises(ValueError, match="Shorten the chunk"):
        config.cap_frames("x" * 3000)
    assert config.applied_sampling() == {"temperature": 1.0, "top_p": 0.9, "top_k": 4097}
    assert config.served_sampling() == config.applied_sampling()


def test_a_voice_with_two_references_is_refused(worker, tmp_path) -> None:
    _, engine, _ = worker
    from crucible_higgs.engine.protocol import ClipsVoice
    one = _clips_voice(tmp_path)
    two = ClipsVoice(clips=one.clips * 2, name="d3")
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="conditions on one"):
        engine.Drama3Config(voice=two, gguf_path=str(gguf))


def test_a_render_is_one_request_measured_in_fish_frames(worker, tmp_path) -> None:
    _, engine, served = worker
    config = _config(worker, tmp_path)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config = config
    built.voice_ref = config.voice
    built.voice = config.voice.name
    built._budget = engine.HiggsV3Budget(config)
    asked = {}

    class Server:
        def speak(self, request, *, text_chunk_size):
            asked.update(request=request, size=text_chunk_size)
            return np.zeros(served.SAMPLES_PER_FRAME * 100, dtype=np.float32), 44100

    built.server = Server()
    audio, measure = built.render_audio_measured("[break]Hello there.", index=3)
    assert asked["request"].text == "Hello there." and asked["size"] == 13
    assert asked["request"].seed == 1234 + 3
    assert asked["request"].sampling == {"temperature": 1.0, "top_p": 0.9, "top_k": 4097}
    assert measure.frames == 100 and not measure.capped and not measure.counted


def test_the_config_comes_from_the_document(worker, tmp_path, monkeypatch) -> None:
    _, engine, _ = worker
    directory = tmp_path / "w"
    directory.mkdir()
    (directory / GGUF).write_bytes(b"GGUF")
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF")
    document = tmp_path / "voices.json"
    document.write_text(json.dumps({"d3": {
        "kind": "clips", "checkpointDir": str(directory), "ggufFile": GGUF,
        "clips": [{"path": str(ref), "transcript": "Said in it.", "seconds": 8.5}],
        "maxChars": 300, "sampling": {"temperature": 1.0, "topP": 0.9, "topK": 4097},
    }}), encoding="utf-8")
    monkeypatch.setenv("NARRATOR_HIGGS_VOICES", str(document))
    config = engine.drama3_config_from_worker_kwargs(voice="d3")
    assert config.gguf_path == str(directory / GGUF)
    assert config.max_chars == 300
    assert engine.Drama3Engine.resolve_load_voice("d3") == "d3"
    with pytest.raises(ValueError, match="modelDir"):
        engine.Drama3Engine.resolve_load_voice("d3", model_dir="/x")


def test_the_wav_decodes_to_float_mono(worker) -> None:
    _, _, served = worker
    import soundfile as sf
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros((441, 2), dtype=np.float32), 44100, format="WAV", subtype="PCM_16")
    audio, rate = served.decode_wav(buffer.getvalue())
    assert rate == 44100 and audio.ndim == 1 and audio.dtype == np.float32


def test_the_macs_automatic_voice_is_never_one_that_needs_a_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crucible.capabilityclasses import CLASSES
    from crucible.verdict import decide_capabilities

    monkeypatch.setenv("CRUCIBLE_HOME", str(tmp_path))
    tts = next(entry for entry in CLASSES if entry.name == "tts")
    found = tts.candidates("mlx-darwin")
    assert any(c.id == "drama3-zeroshot" and c.needs_reference for c in found)
    decision = decide_capabilities(
        tts, "mlx-darwin", total_bytes=64 * 2**30, desktop_allowance_bytes=3 * 2**30,
        gpu_vendor="apple", chosen=None, audio_low_vram=False)
    assert decision.selected not in ("drama3-zeroshot", "zeroshot")


def test_a_macs_group_members_come_from_ps(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import subprocess as sp

    from crucible import procgroup

    class Done:
        stdout = "  10   10 Ss\n  11   10 S\n  12   10 Z\n  13   99 S\n bad line\n"

    monkeypatch.setattr(procgroup.sys, "platform", "darwin")
    monkeypatch.setattr(procgroup.subprocess, "run", lambda *a, **k: Done())
    assert procgroup.group_members(10, proc=tmp_path / "no-proc") == [10, 11]
    assert sp.run is not None


def test_a_drama3_measurement_names_the_audiocpp_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    from crucible import hosttools, measurejobs

    monkeypatch.setattr(hosttools, "host_platform", lambda: "darwin-arm64")
    build = measurejobs.engine_build("tts", "drama3-zeroshot", "mlx-darwin")
    assert build == "drama3 audio.cpp v0.9.7-metal 10a56675e169"

"""CRU-74: the Drama 3 stall guard re-renders a take with a long interior pause."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from crucible.config import tts_engine_record
from crucible.drama3options import resolve
from crucible.narratorengines import DRAMA3, declared_tts_footprints

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"
RATE = 44100


def _engine_module():
    sys.path.insert(0, str(WORKER_ROOT))
    try:
        from crucible_higgs.engine.drama3 import engine
    finally:
        sys.path.remove(str(WORKER_ROOT))
    return engine


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _clip(*parts) -> np.ndarray:
    """A number is seconds of tone, ('s', n) is n seconds of silence."""
    return np.concatenate([_tone(p) if not isinstance(p, tuple)
                           else np.zeros(int(p[1] * RATE), np.float32) for p in parts])


STALLED = _clip(1.0, ("s", 4.0), 1.0)
CLEAN = _clip(1.0, ("s", 0.4), 1.0)


class FakeServer:
    def __init__(self, *clips):
        self.clips = list(clips)
        self.requests = []
        self.kwargs = []

    def speak(self, request, **kwargs):
        self.requests.append(request)
        self.kwargs.append(kwargs)
        return self.clips[min(len(self.requests) - 1, len(self.clips) - 1)], RATE


def _build(server, stall_guard_s=3.0, hook=None):
    module = _engine_module()
    built = module.Drama3Engine.__new__(module.Drama3Engine)
    built.server = server
    built.voice_ref = None
    built._codes_hooks = {} if hook is None else {7: hook}
    built.config = SimpleNamespace(
        stall_guard_s=stall_guard_s, context_tokens=4096, seed=1234, sampling=None,
        context_needed=lambda text, used: 100, cap_frames=lambda text, used: 5000,
        served_sampling=lambda: {"temperature": 1.0, "top_p": 0.9, "top_k": 30})
    return built


def _render(built):
    return built.render_audio_measured("Some words to say.", index=7)


def test_no_stall_is_one_speak_call():
    server = FakeServer(CLEAN)
    audio, _ = _render(_build(server))
    assert len(server.requests) == 1 and len(audio) == len(CLEAN)


def test_stall_then_clean_keeps_the_retake_with_a_new_seed():
    server = FakeServer(STALLED, CLEAN)
    audio, _ = _render(_build(server))
    assert len(server.requests) == 2 and len(audio) == len(CLEAN)
    assert server.requests[0].seed != server.requests[1].seed
    assert server.requests[1].sampling == server.requests[0].sampling


def test_three_stalls_keep_the_shortest_longest_pause():
    shorter = _clip(1.0, ("s", 3.5), 1.0)
    server = FakeServer(STALLED, shorter, _clip(1.0, ("s", 5.0), 1.0))
    audio, _ = _render(_build(server))
    assert len(server.requests) == 3 and len(audio) == len(shorter)
    assert server.requests[2].sampling["temperature"] <= 0.8
    assert len({r.seed for r in server.requests}) == 3


def test_retake_two_never_raises_a_cooler_temperature():
    built = _build(FakeServer(STALLED))
    built.config.served_sampling = lambda: {"temperature": 0.5, "top_p": 0.9, "top_k": 30}
    _render(built)
    assert built.server.requests[2].sampling["temperature"] == 0.5


def test_threshold_zero_never_checks():
    server = FakeServer(STALLED)
    audio, _ = _render(_build(server, stall_guard_s=0))
    assert len(server.requests) == 1 and len(audio) == len(STALLED)


def test_a_batch_guard_overrides_the_started_one_until_cleared():
    """CRU-94: a job's stall guard rides on its batch, so the resident engine serves it."""
    built = _build(FakeServer(STALLED), stall_guard_s=3.0)
    built.set_stall_guard(0)
    _render(built)
    assert len(built.server.requests) == 1, "guard 0 for this batch: never checked"
    built.set_stall_guard(None)
    _render(built)
    assert len(built.server.requests) > 2, "cleared: the started guard 3.0 retakes again"
    with pytest.raises(ValueError):
        built.set_stall_guard(-1)


def test_edge_silence_never_triggers():
    server = FakeServer(_clip(("s", 5.0), 1.0, ("s", 0.3), 1.0, ("s", 5.0)))
    _render(_build(server))
    assert len(server.requests) == 1


def test_the_codes_hook_goes_to_the_first_call_only():
    def hook(codes):
        return None

    server = FakeServer(STALLED, CLEAN)
    _render(_build(server, hook=hook))
    assert server.kwargs[0].get("on_codes") is hook
    assert "on_codes" not in server.kwargs[1]


def test_env_parse(monkeypatch):
    module = _engine_module()
    monkeypatch.delenv("DRAMA3_STALL_GUARD_S", raising=False)
    assert module.stall_guard_from_env() == 3.0
    monkeypatch.setenv("DRAMA3_STALL_GUARD_S", "0")
    assert module.stall_guard_from_env() == 0
    monkeypatch.setenv("DRAMA3_STALL_GUARD_S", "2.5")
    assert module.stall_guard_from_env() == 2.5
    for bad in ("soon", "-1"):
        monkeypatch.setenv("DRAMA3_STALL_GUARD_S", bad)
        with pytest.raises(ValueError, match="DRAMA3_STALL_GUARD_S"):
            module.stall_guard_from_env()


def test_a_voices_longest_pause_raises_the_guard_and_never_lowers_it():
    block = next(e for e in declared_tts_footprints("mlx-darwin") if e.engine == DRAMA3).to_dict()

    def stall(cap, machine=None, job=None):
        record = tts_engine_record(DRAMA3, {**block, **(
            {} if machine is None else {"stall_guard_s": machine, "stall_guard_s_note": "n"})})
        out = resolve(record, {}, stall_guard_s=job, pause_cap_s=cap).to_dict()
        return out["stall_guard_s"], out.get("pause_cap_s", {}).get("value")

    assert stall(5.1) == ({"value": 5.1, "source": "voice"}, 5.1)
    assert stall(1.5) == ({"value": 3.0, "source": "default"}, 1.5)
    assert stall(5.1, machine=6) == ({"value": 6.0, "source": "setting"}, 5.1)
    assert stall(5.1, machine=0) == ({"value": 0.0, "source": "setting"}, None)
    assert stall(5.1, job=2) == ({"value": 2.0, "source": "job"}, 5.1)
    assert stall(5.1, job=0) == ({"value": 0.0, "source": "job"}, None)
    assert stall(None) == ({"value": 3.0, "source": "default"}, None)


def test_the_pause_trim_is_part_of_the_guard_and_off_with_it():
    built = _build(FakeServer(CLEAN))
    built.config.pause_cap_s = 5.1
    assert built.pause_cap_seconds() == 5.1
    built.set_stall_guard(0)
    assert built.pause_cap_seconds() is None, "a raw batch is not trimmed"
    built.set_stall_guard(None)
    assert built.pause_cap_seconds() == 5.1
    built.config.stall_guard_s = 0
    assert built.pause_cap_seconds() is None


def test_options_job_over_machine_over_default():
    block = next(e for e in declared_tts_footprints("mlx-darwin") if e.engine == DRAMA3).to_dict()
    voice = {"temperature": 0.8, "top_p": 0.95, "top_k": 30}
    assert resolve(tts_engine_record(DRAMA3, dict(block)), voice).to_dict()["stall_guard_s"] == {
        "value": 3.0, "source": "default"}
    machine = tts_engine_record(DRAMA3, {**block, "stall_guard_s": 5, "stall_guard_s_note": "n"})
    assert resolve(machine, voice).launch()["stall_guard_s"] == 5.0
    job = resolve(machine, voice, stall_guard_s=0)
    assert job.launch()["stall_guard_s"] == 0.0
    assert job.to_dict()["stall_guard_s"]["source"] == "job"

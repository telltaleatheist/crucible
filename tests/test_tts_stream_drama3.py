"""CRU-90: a Drama 3 TTS stream's `history` and `anchors` (Owen 2026-12-16: "extension gets one
anchor and no history. it needs speed, not quality"): resolution with the stream's speed-first
defaults, the refusals, the open answer's `render_options`, and the anchor seeds reaching every
stream chunk through the worker and the engine."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest
from pydantic import ValidationError

from types import SimpleNamespace

from crucible.api.schemas import StreamOpen
from crucible.drama3options import resolve_stream
from crucible.errors import ApiError
from crucible.ttsstream import anchors as stream_anchors
from crucible.ttsstream.session import Row, StreamSession
from crucible.ttsstream.validate import require_stream_options
from crucible.voices import parse_voice

from .test_drama3_anchor_only import _engine, _voice_text, _wav, worker  # noqa: F401
from .test_drama3_anchor_recent import _stored_many


def _higgs():
    # Only what the refusal reads; a parsed higgs-v3 manifest needs a whole serving table.
    return SimpleNamespace(id="deathstalker", narrator_engine="higgs-v3", anchors=())


def _bare():
    return parse_voice(_voice_text("checkpoint"), Path("ft.toml"), "ft")


# ---- resolution ------------------------------------------------------------------------

def test_the_stream_defaults_are_one_anchor_and_anchor_history_when_the_voice_has_one() -> None:
    options = resolve_stream(available=3)
    assert (options.history, options.anchors, options.used) == ("anchor", 1, 1)
    assert options.sources == {"history": "default", "anchors": "default"}
    bare = resolve_stream(available=0)
    assert (bare.history, bare.anchors, bare.used) == ("none", 1, 0)


def test_the_request_wins_and_is_reported_as_the_source() -> None:
    every = resolve_stream(anchors="all", available=5)
    assert (every.history, every.used, every.sources["anchors"]) == ("anchor", 5, "request")
    assert every.sources["history"] == "default"
    off = resolve_stream(history="none", available=5)
    assert (off.history, off.used, off.sources["history"]) == ("none", 0, "request")
    assert resolve_stream(anchors=0, available=5).history == "none"   # nothing to feed
    assert resolve_stream(anchors=9, available=2).used == 2           # what it has
    assert resolve_stream(anchors=2, available=4).to_dict() == {
        "history": {"value": "anchor", "source": "default"},
        "anchors": {"value": 2, "source": "request", "available": 4, "used": 2},
        "anchor_layout": {"value": "history", "source": "voice"}}
    assert "anchor_layout" not in resolve_stream(history="none", available=4).to_dict()
    for bad in (-1, "max", True, 1.5):
        with pytest.raises(ValueError):
            resolve_stream(anchors=bad, available=1)


def test_the_open_body_takes_the_fields_and_checks_anchors_as_a_job_does() -> None:
    body = StreamOpen.model_validate({"voice": "ft", "language": "en", "history": "anchor",
                                      "anchors": "all"})
    assert (body.history, body.anchors) == ("anchor", "all")
    plain = StreamOpen.model_validate({"voice": "ft", "language": "en"})
    assert (plain.history, plain.anchors) == (None, None)
    for bad in ({"anchors": -1}, {"anchors": "max"}, {"history": "last"},
                {"history_chunks": 3}):
        with pytest.raises(ValidationError):
            StreamOpen.model_validate({"voice": "ft", "language": "en", **bad})


# ---- refusals --------------------------------------------------------------------------

def test_a_higgs_voice_refuses_the_fields_by_name() -> None:
    assert require_stream_options(_higgs(), None, None) is None
    assert require_stream_options(_higgs(), "none", None) is None
    with pytest.raises(ApiError) as refused:
        require_stream_options(_higgs(), "anchor", 1)
    assert refused.value.status_code == 400 and refused.value.code == "option_unsupported"
    assert refused.value.details["options"] == ["history", "anchors"]
    assert "history" in refused.value.message and "anchors" in refused.value.message
    with pytest.raises(ApiError) as only:
        require_stream_options(_higgs(), None, "all")
    assert only.value.details["options"] == ["anchors"]


def test_history_a_stream_cannot_keep_is_refused(tmp_path) -> None:
    voice = _stored_many(tmp_path, 2)
    for mode in ("previous", "anchor+previous", "anchor+recent"):
        with pytest.raises(ApiError) as refused:
            require_stream_options(voice, mode, None)
        assert refused.value.status_code == 400 and refused.value.code == "history_with_stream"
    with pytest.raises(ApiError) as zero:
        require_stream_options(voice, "anchor", 0)
    assert zero.value.code == "history_malformed"
    with pytest.raises(ApiError) as missing:
        require_stream_options(_bare(), "anchor", None)
    assert missing.value.code == "anchor_missing"


def test_a_drama3_voice_resolves_and_checks_only_the_anchors_it_feeds(tmp_path) -> None:
    voice = _stored_many(tmp_path, 3)
    options = require_stream_options(voice, None, None)
    assert options.to_dict() == {
        "history": {"value": "anchor", "source": "default"},
        "anchors": {"value": 1, "source": "default", "available": 3, "used": 1},
        "anchor_layout": {"value": "history", "source": "voice"}}
    assert require_stream_options(_bare(), None, None).history == "none"
    (tmp_path / "ft" / "anchor-3.wav").unlink()           # the third isn't fed: no matter
    assert require_stream_options(voice, "anchor", 2).used == 2
    with pytest.raises(ApiError) as broken:
        require_stream_options(voice, "anchor", "all")
    assert broken.value.code == "anchor_missing"


# ---- the seeds -------------------------------------------------------------------------

def test_anchor_seeds_are_converted_once_and_named_by_their_sha(tmp_path, monkeypatch) -> None:
    voice = _stored_many(tmp_path, 2)
    converted = []

    def convert(ffmpeg, source, target, name):
        converted.append(Path(source).name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    monkeypatch.setattr(stream_anchors, "_convert", convert)
    home = tmp_path / "home"
    seeds = stream_anchors.anchor_seeds(home, voice, 2, ffmpeg="ffmpeg")
    assert [seed["text"] for seed in seeds] == ["Words 0.", "Words 1."]
    assert all(seed["role"] == "anchor" and seed["chapter"] is None for seed in seeds)
    assert [Path(seed["path"]).stem for seed in seeds] == [a.sha256 for a in voice.anchors[:2]]
    again = stream_anchors.anchor_seeds(home, voice, 1, ffmpeg="ffmpeg")
    assert again == seeds[:1] and converted == ["anchor.wav", "anchor-2.wav"]
    assert stream_anchors.anchor_seeds(home, voice, 0) == []


class _Engine:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def converse(self, request, **_kwargs):
        self.requests.append(request)
        return iter(())


def _session(drama3=None, seeds=None, history_dir=None):
    engine = _Engine()
    loop = asyncio.new_event_loop()
    session = StreamSession(
        session_id="s", voice="ft", language="en", fingerprint="ft@x", sample_rate=44100,
        backend="cuda-linux", narrator_engine="drama3", client=None, engine=engine,
        residency=None, loop=loop, drama3=drama3, anchor_seeds=seeds,
        history_dir=history_dir)
    return session, engine, loop


def test_every_stream_batch_carries_the_anchor_seeds() -> None:
    seed = {"chapter": None, "text": "Words.", "path": "/a/x.wav", "role": "anchor"}
    session, engine, loop = _session(resolve_stream(available=1), [seed], "/a")
    try:
        assert session.render_options["anchors"]["used"] == 1
        for row_id in ("r1", "r2"):
            session._dispatch([Row(id=row_id, text="Hello.", take=0, sampling=None, slot=0)])
        assert len(engine.requests) == 2
        for request in engine.requests:
            assert request["history"] == "anchor" and request["previous"] == [seed]
            assert request["historyDir"] == "/a" and request["items"][0]["stream"] is True
            assert "anchorLayout" not in request                 # history layout: as before
    finally:
        loop.close()
    refs, engine, loop = _session(resolve_stream(available=1, anchor_layout="references"),
                                  [seed], "/a")
    try:
        assert refs.render_options["anchor_layout"]["value"] == "references"
        refs._dispatch([Row(id="r", text="Hello.", take=0, sampling=None, slot=0)])
        assert engine.requests[0]["anchorLayout"] == "references"
    finally:
        loop.close()
    plain, engine, loop = _session(resolve_stream(history="none", available=1))
    try:
        plain._dispatch([Row(id="r", text="Hello.", take=0, sampling=None, slot=0)])
        assert "history" not in engine.requests[0] and "previous" not in engine.requests[0]
    finally:
        loop.close()
    higgs, _, loop = _session()
    loop.close()
    assert higgs.render_options is None


# ---- the narrator side -----------------------------------------------------------------

def test_the_worker_lets_a_streaming_batch_carry_anchor_history_only(worker) -> None:
    _, _, _, serve_worker = worker

    class Drama:
        ENGINE_ID = "drama3"
        SUPPORTS_HISTORY = True

    seeds = [{"text": "Words.", "path": "/a.wav", "role": "anchor"}]
    assert serve_worker.parse_history("anchor", seeds, True, Drama()) == "anchor"
    for mode in ("previous", "anchor+previous", "anchor+recent"):
        with pytest.raises(serve_worker.BatchRefused) as refused:
            serve_worker.parse_history(mode, seeds, True, Drama())
        assert "history_with_stream" in str(refused.value) or \
            refused.value.args[0] == "history_with_stream"


def test_a_streaming_anchor_batch_streams_with_the_anchors_set(worker) -> None:
    _, _, _, serve_worker = worker
    calls: list[Any] = []

    class Orph:
        ENGINE_ID = "drama3"
        SUPPORTS_HISTORY = True
        history = None

        def set_history(self, mode, **kwargs):
            calls.append(("set", mode, kwargs.get("seeds")))
            self.history = mode

    server = serve_worker.StreamServer.__new__(serve_worker.StreamServer)
    server.orph = Orph()
    server._generate_batch_streaming = lambda items, language: calls.append(
        ("stream", server.orph.history, [it["text"] for it in items]))
    seeds = [{"text": "Words.", "path": "/a.wav", "role": "anchor"}]
    server.generate_batch([{"i": 0, "text": "Hello.", "stream": True, "take": 0}],
                          language="en", history="anchor", previous=seeds,
                          history_dir="/tmp/h")
    assert calls == [("set", "anchor", seeds), ("stream", "anchor", ["Hello."]),
                     ("set", None, None)]


def test_every_streamed_row_is_spoken_with_the_anchor(worker, tmp_path) -> None:
    built, asked = _engine(worker, tmp_path, width=1)
    clip = _wav(tmp_path / "anchor.wav", 1.0, rate=44100)
    built.set_history("anchor", seeds=[{"chapter": None, "text": "Words.", "path": str(clip),
                                        "role": "anchor"}], directory=str(tmp_path / "h"))
    rows: list[int] = []
    built.generate_batch_stream(["One.", "Two."], None, {0, 1}, lambda *_: None,
                                lambda row, audio: rows.append(row))
    built.set_history(None)
    assert sorted(rows) == [0, 1]
    assert [(text, [t for t, _ in takes]) for text, takes, _ in asked] == [
        ("One.", ["Words."]), ("Two.", ["Words."])]
    assert not (tmp_path / "h").exists() or not any((tmp_path / "h").iterdir())


def test_the_live_door_refuses_a_higgs_stream_s_drama3_fields_and_reports_none(
    streaming_server: Callable[..., Any], auth: dict[str, str]
) -> None:
    from .test_tts_stream import open_session, opened
    with streaming_server() as base:
        refused = open_session(base, auth, anchors=1)
        assert refused.status_code == 400, refused.text
        assert refused.json()["error"]["code"] == "option_unsupported"
        assert "anchors" in refused.json()["error"]["message"]
        body = opened(base, auth)
        assert body["render_options"] is None


from .test_tts_stream import (  # noqa: E402,F401 - fixtures this module uses
    fake_env,
    fake_weights,
    idle_card,
    quick_engine,
    streaming_server,
    tts_recipes,
)

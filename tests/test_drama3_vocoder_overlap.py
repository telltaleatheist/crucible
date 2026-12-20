"""Drama 3 on sglang: vocoder overlap (overlap.py). A fake sgl-omni server stands in for the
PC's: it "generates" for a while, writes the request's codes the way the drama3-codes-out /
codes-key patches do (a `.part` file renamed into place), "decodes" for a while, then answers
with a WAV and X-Request-Id. Nothing here touches a GPU or a real server."""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"
GGUF = "drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf"
RATE = 44100
KEY_MARK = "[crucible-codes-key] "
GENERATE_S = 0.25
DECODE_S = 0.2


@pytest.fixture()
def modules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    monkeypatch.delenv("DRAMA3_HISTORY_CODES", raising=False)
    from crucible_higgs.engine.drama3 import engine, history, overlap, sgl_served
    # The stall guard imports serve.pause_cap, whose package imports the worker, which sets
    # signal handlers: only the main thread may (the worker process is always main first).
    import crucible_higgs.serve.pause_cap  # noqa: F401
    return engine, history, overlap, sgl_served


def _wav(seconds: float) -> bytes:
    import soundfile as sf
    t = np.arange(int(seconds * RATE)) / RATE
    buffer = io.BytesIO()
    sf.write(buffer, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), RATE,
             subtype="PCM_16", format="WAV")
    return buffer.getvalue()


def _write_codes(directory: str, name: str, frames: int) -> None:
    """As the codes-out writer does: a temp name, then an atomic rename."""
    path = os.path.join(directory, name + ".npy")
    with open(path + ".part", "wb") as handle:
        np.save(handle, np.ones((10, frames), dtype=np.int16))
    os.replace(path + ".part", path)


class FakeSgl:
    """Records every body, and what was generating / decoding when each one arrived."""

    def __init__(self, codes_dir: str):
        self.codes_dir = codes_dir
        self.lock = threading.Lock()
        self.bodies: list = []
        self.generating = 0
        self.decoding = 0
        self.most_generating = 0
        #: Requests open at the server (generating or decoding). Without overlap a client
        #: of width W never has more than W open; with it, up to 2W.
        self.most_open = 0
        self.open_at_arrival: dict = {}
        self.arrivals = 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.serve(self, body)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def serve(self, handler, body):
        with self.lock:
            self.bodies.append(body)
            self.arrivals += 1
            self.open_at_arrival[body["input"]] = self.generating + self.decoding
            self.generating += 1
            self.most_generating = max(self.most_generating, self.generating)
            self.most_open = max(self.most_open, self.generating + self.decoding)
        time.sleep(GENERATE_S)
        rid = f"speech-{uuid.uuid4()}"
        text = body["input"]
        seconds = max(0.5, len(text) / 17.0)
        frames = int(seconds * 21.5)
        _write_codes(self.codes_dir, rid, frames)
        for ref in body.get("references", ()):
            if str(ref.get("text", "")).startswith(KEY_MARK):
                _write_codes(self.codes_dir, "key-" + ref["text"][len(KEY_MARK):].strip(),
                             frames)
        with self.lock:
            self.generating -= 1
            self.decoding += 1
        time.sleep(DECODE_S)
        with self.lock:
            self.decoding -= 1
        if "FAIL" in text:
            handler.send_response(500)
            handler.end_headers()
            handler.wfile.write(b"vocoder fell over")
            return
        payload = _wav(seconds)
        handler.send_response(200)
        handler.send_header("Content-Type", "audio/wav")
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("X-Request-Id", rid)
        handler.end_headers()
        handler.wfile.write(payload)

    def close(self):
        self.http.shutdown()


@pytest.fixture()
def fake(tmp_path):
    codes = tmp_path / "codes"
    codes.mkdir()
    server = FakeSgl(str(codes))
    yield server
    server.close()


def _engine(modules, fake, tmp_path, width: int):
    engine, _, _, sgl_served = modules
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    env = tmp_path / "env"
    env.mkdir(exist_ok=True)
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_text("{}")
    backend = sgl_served.SglServedBackend(env_prefix=str(env), model_dir=str(model),
                                          port=fake.port, width=width,
                                          server_log=str(tmp_path / "server.log"))
    backend.codes_dir = fake.codes_dir
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=8192)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    built.BATCH_SIZE = width
    built.server = backend
    return built


def _rows(count: int, fail=()):
    return [(i, f"Chunk {i} says a few plain words{' FAIL' if i in fail else ''}.")
            for i in range(count)]


def _seed(tmp_path, name="anchor") -> str:
    path = tmp_path / f"{name}.wav"
    path.write_bytes(_wav(1.0))
    return str(path)


def _strip_key(body: dict) -> dict:
    out = dict(body)
    refs = [r for r in body.get("references", ())
            if not str(r.get("text", "")).startswith(KEY_MARK)]
    out.pop("references", None)
    if refs:
        out["references"] = refs
    return out


def _bodies(fake) -> dict:
    return {body["input"]: body for body in fake.bodies}


def _run(built, rows, tracker=None, **kwargs):
    return sorted((index, audio is not None) for index, audio, *_ in
                  built.render_many(rows, tracker=tracker, **kwargs))


# ---- (a) overlap happens in the safe modes ------------------------------------------

def test_history_none_sends_on_codes_and_never_over_the_width(modules, fake, tmp_path,
                                                             capsys):
    built = _engine(modules, fake, tmp_path, width=2)
    rows = _rows(8)
    assert _run(built, rows, width=2) == [(i, True) for i in range(8)]
    assert fake.most_open > 2, "no chunk was sent while a take was decoding"
    assert fake.most_generating <= 2
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert "'s codes" in out and "vocoder overlap" in out
    assert built._gate is None


def test_history_anchor_overlaps(modules, fake, tmp_path):
    built = _engine(modules, fake, tmp_path, width=2)
    built.set_history("anchor", seeds=[{"chapter": None, "text": "A real line.",
                                        "path": _seed(tmp_path), "role": "anchor"}],
                      directory=str(tmp_path / "h"))
    assert _run(built, _rows(6), width=2) == [(i, True) for i in range(6)]
    assert fake.most_open > 2 and fake.most_generating <= 2


def test_anchor_recent_zero_overlaps_in_its_lanes(modules, fake, tmp_path, capsys):
    built = _engine(modules, fake, tmp_path, width=2)
    rows = _rows(8)
    built.set_history("anchor+recent", chapters={i: 1 for i in range(8)},
                      seeds=[{"chapter": 1, "text": "A real line.", "path": _seed(tmp_path),
                              "role": "anchor"}],
                      directory=str(tmp_path / "h"), recent=0)
    assert _run(built, rows, width=2) == [(i, True) for i in range(8)]
    assert fake.most_open > 2 and fake.most_generating <= 2
    captured = capsys.readouterr()
    assert "lane 1: sent chunk 1 on chunk 0's codes" in captured.out + captured.err
    for body in fake.bodies:                          # the anchor alone, every chunk
        refs = [r for r in _strip_key(body).get("references", ())]
        assert [r["text"] for r in refs] == ["[crucible-history] A real line."]


# ---- (b) no overlap where the next request depends on the current take ---------------

@pytest.mark.parametrize("mode,recent", [("previous", None), ("anchor+previous", None),
                                         ("anchor+recent", 2), ("anchor+recent", None)])
def test_modes_that_feed_earlier_takes_keep_strict_order(modules, mode, recent) -> None:
    engine, history, _, _ = modules
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    from types import SimpleNamespace
    built.server = SimpleNamespace(SUPPORTS_VOCODER_OVERLAP=True, history_codes="generated")
    chosen = history.ChapterHistory(mode, "/nowhere", RATE, recent=recent)
    assert built._overlap_mode(chosen, 4) is None
    assert built._overlap_mode(None, 4) == "pool"
    assert built._overlap_mode(history.ChapterHistory("anchor", "/x", RATE), 4) == "pool"
    assert built._overlap_mode(history.ChapterHistory("anchor+recent", "/x", RATE,
                                                      recent=0), 4) == "lanes"
    built.set_vocoder_overlap(False)                  # the job turned it off
    assert built._overlap_mode(None, 4) is None
    built.set_vocoder_overlap(None)
    built.server.history_codes = "reencode"           # no codes before the audio
    assert built._overlap_mode(None, 4) is None
    built.server = SimpleNamespace(SUPPORTS_EARLY_CODES=True, history_codes="generated")
    assert built._overlap_mode(None, 4) is None       # MLX: untouched


def test_previous_history_with_the_ladder_waits_for_each_audio(modules, fake, tmp_path):
    built = _engine(modules, fake, tmp_path, width=1)
    rows = _rows(4)
    built.set_history("previous", chapters={i: 1 for i in range(4)},
                      directory=str(tmp_path / "h"))
    outs = sorted((index, audio is not None) for index, audio, *_ in
                  built.render_many(rows, tracker=built._pace_tracker(), width=1))
    assert outs == [(i, True) for i in range(4)]
    assert fake.most_open == 1
    assert all(not str(r.get("text", "")).startswith(KEY_MARK)
               for body in fake.bodies for r in body.get("references", ()))


def test_a_primed_anchor_recent_lane_sends_its_first_chunk_in_order(modules, fake, tmp_path):
    """history_chunks 0, but the lane starts from a resume seed: its first chunk is fed that
    seed, and its second must wait to see whether the first was kept (a failed first chunk
    would leave the seed in place)."""
    built = _engine(modules, fake, tmp_path, width=1)
    rows = [(i, f"Chunk {i} says a few plain words.") for i in range(10, 13)]
    built.set_history("anchor+recent", chapters={i: 1 for i, _ in rows},
                      seeds=[{"chapter": 1, "text": "A real line.", "path": _seed(tmp_path),
                              "role": "anchor"},
                             {"chapter": 1, "text": "Chunk 9.", "path": _seed(tmp_path, "s9"),
                              "role": "previous", "before": 10}],
                      directory=str(tmp_path / "h"), recent=0)
    assert _run(built, rows, width=1) == [(10, True), (11, True), (12, True)]
    order = [body["input"] for body in fake.bodies]
    fed = {body["input"]: [r["text"] for r in _strip_key(body).get("references", ())]
           for body in fake.bodies}
    assert fed[order[0]][-1] == "[crucible-history] Chunk 9."
    assert fed[order[1]] == ["[crucible-history] A real line."]
    # chunk 11 was not sent until chunk 10 answered; chunk 12 could go on 11's codes
    assert [fake.open_at_arrival[text] for text in order] == [0, 0, 1]


# ---- (c) the requests are the same with and without overlap ----------------------------

@pytest.mark.parametrize("mode", ["none", "anchor", "anchor+recent"])
def test_request_bodies_are_identical_with_and_without_overlap(modules, tmp_path, mode):
    seen = {}
    for on in (True, False):
        codes = tmp_path / f"codes-{on}"
        codes.mkdir()
        server = FakeSgl(str(codes))
        try:
            built = _engine(modules, server, tmp_path, width=2)
            built.set_vocoder_overlap(None if on else False)
            if mode != "none":
                built.set_history(mode, chapters={i: 1 for i in range(6)},
                                  seeds=[{"chapter": 1, "text": "A real line.",
                                          "path": _seed(tmp_path), "role": "anchor"}],
                                  directory=str(tmp_path / f"h-{on}"),
                                  **({"recent": 0} if mode == "anchor+recent" else {}))
            # With the retake ladder on: without overlap every mode is strict (a batch
            # with retake false would send anchor+recent lanes on the codes already).
            assert _run(built, _rows(6), tracker=built._pace_tracker(),
                        width=2) == [(i, True) for i in range(6)]
            seen[on] = _bodies(server)
            assert (server.most_open > 2) is on and server.most_generating <= 2
        finally:
            server.close()
    assert set(seen[True]) == set(seen[False])
    for text, body in seen[False].items():
        assert _strip_key(body) == body               # no key without overlap
        with_overlap = seen[True][text]
        keys = [r for r in with_overlap["references"] if r["text"].startswith(KEY_MARK)]
        assert len(keys) == 1 and keys[0]["vq_codes"] == [[0]]
        assert _strip_key(with_overlap) == body       # and nothing else differs


# ---- (d) failure and cancellation ------------------------------------------------------

def test_a_failed_chunk_is_its_own_answer_and_the_rest_render(modules, fake, tmp_path):
    built = _engine(modules, fake, tmp_path, width=2)
    outs = _run(built, _rows(6, fail={2}), width=2)
    assert outs == [(0, True), (1, True), (2, False), (3, True), (4, True), (5, True)]
    assert fake.most_generating <= 2


def test_a_stopped_batch_sends_nothing_more(modules, fake, tmp_path):
    built = _engine(modules, fake, tmp_path, width=2)
    stream = built.render_many(_rows(12), tracker=None, width=2)
    first = next(stream)
    assert first[1] is not None
    gate = built._gate
    stream.close()                                     # the worker's stop
    assert gate.cancelled
    sent = gate.sent
    time.sleep(3 * (GENERATE_S + DECODE_S))
    assert gate.sent == sent and fake.arrivals == sent  # no request after the stop
    assert sent < 12


def test_the_job_switch_reaches_the_engine_only_when_off(modules):
    from crucible.jobs.tts.render import TtsParams, _batch_request
    params = {"language": "en", "take": 0, "chunks": [{"index": 0, "text": "One."}]}
    assert "vocoderOverlap" not in _batch_request(TtsParams.model_validate(params),
                                                  None, None, None)
    off = TtsParams.model_validate({**params, "vocoder_overlap": False})
    assert _batch_request(off, None, None, None)["vocoderOverlap"] is False

    from types import SimpleNamespace
    from crucible_higgs.serve import worker
    told, refused, ran = [], [], []
    host = SimpleNamespace(orph=SimpleNamespace(set_vocoder_overlap=told.append),
                           _refuse_batch=lambda items, why: refused.append(why))
    worker.StreamServer._with_vocoder_overlap(host, False, [], lambda: ran.append(1))
    assert told == [False, None] and ran == [1] and not refused
    worker.StreamServer._with_vocoder_overlap(host, None, [], lambda: ran.append(2))
    assert told == [False, None] and ran == [1, 2]      # absent: nothing set
    host.orph = SimpleNamespace()                       # an engine with no overlap
    worker.StreamServer._with_vocoder_overlap(host, False, [], lambda: ran.append(3))
    assert ran == [1, 2, 3] and not refused


def test_the_gate_gives_a_slot_back_once(modules):
    _, _, overlap, _ = modules
    gate = overlap.GenerationGate(1, log=None)
    ticket = gate.enter(0)
    ticket.on_codes()
    ticket.on_codes()
    ticket.done()
    second = gate.enter(1)                              # the one slot, freed once
    assert gate.overlapped == 0                         # chunk 0's audio was back
    second.on_codes()
    third = gate.enter(2)
    assert gate.overlapped == 1 and gate.codes_event(1).is_set()
    third.done()
    assert gate._free.qsize() == 1
    gate.cancel()
    with pytest.raises(overlap.GateCancelled):
        gate.enter(3)

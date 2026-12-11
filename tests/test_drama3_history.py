"""Drama 3 render history (CRU-62): none | previous | anchor+previous, by chapter."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from crucible.errors import ApiError
from crucible.jobs.tts.render import TtsParams, _batch_request, _require_history
from crucible.voices import VoiceError, parse_voice

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"
GGUF = "drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf"


def _voice_text(engine: str = "drama3", history: str | None = "previous",
                cap: str = "max_chars = 1000\nmax_chars_basis = \"measured\"") -> str:
    files = f'files = ["{GGUF}"]' if engine == "drama3" else ""
    repo = "Jmica/Drama-3-GGUF" if engine == "drama3" else "bosonai/higgs"
    sampling = ("{ temperature = 0.8, top_p = 0.95, top_k = 30 }" if engine == "drama3"
                else "{ temperature = 0.8, top_p = 0.95, top_k = 50 }")
    head = f'history = "{history}"\n' if history else ""
    return f"""
[voice]
id = "ft"
display = "ft"
kind = "checkpoint"
narrator_engine = "{engine}"
language = "en"
sample_rate = {44100 if engine == "drama3" else 24000}
{head}
[voice.pace]
target_chars = 550

[voice.backends.mlx-darwin]
hf_repo = "{repo}"
revision = "060acc8e5d9e5d16baf647c775dfe1a1438f5f35"
{files}
memory_bytes_estimate = 34_000_000_000
estimate_basis = "declared"
estimate_note = "a note"
{cap}
sampling = {sampling}
sampling_reason = "the fine-tune's own"
"""


def test_a_voice_states_its_history_and_its_cap_basis() -> None:
    voice = parse_voice(_voice_text(), Path("ft.toml"), "ft")
    assert voice.history == "previous" and voice.pace.target_chars == 550
    assert voice.spec("mlx-darwin").max_chars_basis == "measured"
    assert parse_voice(_voice_text(history=None), Path("ft.toml"), "ft").history is None
    with pytest.raises(VoiceError, match="not one of"):
        parse_voice(_voice_text(history="last"), Path("ft.toml"), "ft")
    with pytest.raises(VoiceError, match="only"):
        parse_voice(_voice_text(engine="higgs-v3"), Path("ft.toml"), "ft")
    with pytest.raises(VoiceError, match="max_chars_basis"):
        parse_voice(_voice_text(cap='max_chars = 900\nmax_chars_basis = "guessed"'),
                    Path("ft.toml"), "ft")


def _params(**kwargs) -> TtsParams:
    return TtsParams.model_validate({
        "language": "en", "take": 0,
        "chunks": [{"index": 0, "text": "One.", "chapter": 8},
                   {"index": 1, "text": "Two.", "chapter": 8},
                   {"index": 2, "text": "Three."}],
        **kwargs})


def test_history_is_off_unless_the_job_or_the_machine_turns_it_on() -> None:
    # CRU-63: a voice's `history` no longer sets it; absent is none.
    voice = parse_voice(_voice_text(), Path("ft.toml"), "ft")
    assert _require_history(voice, _params()) == "none"
    assert _require_history(voice, _params(history="previous")) == "previous"
    assert _require_history(voice, _params(history="none")) == "none"
    assert _require_history(voice, _params(history="anchor+previous")) == "anchor+previous"
    plain = parse_voice(_voice_text(history=None), Path("ft.toml"), "ft")
    assert _require_history(plain, _params()) == "none"
    with pytest.raises(ApiError) as refused:
        _require_history(plain, _params(previous=[{"text": "x", "input": "a.wav"}]))
    assert refused.value.code == "history_malformed"


def test_the_batch_carries_chapters_history_and_seeds() -> None:
    request = _batch_request(_params(), None, None, None, "previous",
                             [{"chapter": 8, "text": "Zero.", "path": "/s.wav", "role": "previous"}],
                             Path("/scratch/history"))
    assert request["history"] == "previous" and request["historyDir"].endswith("history")
    assert request["previous"][0]["path"] == "/s.wav"
    assert [it.get("chapter") for it in request["items"]] == [8, 8, None]
    bare = _batch_request(_params(), None, None, None)
    assert "history" not in bare and "previous" not in bare


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import engine, history, served
    from crucible_higgs.serve import worker as serve_worker
    return engine, history, served, serve_worker


def test_previous_takes_go_under_options_as_a_json_string(worker, tmp_path) -> None:
    _, _, served, _ = worker
    from crucible_higgs.engine.protocol import DefaultVoice, SpeechRequest
    body = served.build_request_body(
        SpeechRequest(text="Next.", voice=DefaultVoice(name="ft"), max_new_tokens=100, seed=1),
        text_chunk_size=6, previous_takes=[("Before.", str(tmp_path / "a.wav"))])
    assert "previous_takes" not in body
    taken = json.loads(body["options"]["previous_takes"])
    assert taken == [{"text": "Before.", "audio_path": str((tmp_path / "a.wav").resolve())}]


def test_history_resets_per_chapter_and_keeps_the_anchor(worker, tmp_path) -> None:
    _, history, _, _ = worker
    tone = np.zeros(4410, dtype=np.float32)
    h = history.ChapterHistory("anchor+previous", str(tmp_path), 44100)
    assert h.takes_for(1) == []
    a = h.accept(1, 0, "first", tone)
    assert h.takes_for(1) == [("first", a)]
    b = h.accept(1, 1, "second", tone)
    assert h.takes_for(1) == [("first", a), ("second", b)]
    assert h.takes_for(2) == []
    assert h.frames_for(1, 21.5) == (5, len("first") + len("second"))
    p = history.ChapterHistory("previous", str(tmp_path), 44100)
    p.accept(1, 0, "first", tone)
    p.accept(1, 1, "second", tone)
    assert [text for text, _ in p.takes_for(1)] == ["second"]
    seeded = history.ChapterHistory("previous", str(tmp_path), 44100)
    seeded.seed(7, "resumed", a, 0.1)
    assert seeded.takes_for(7) == [("resumed", a)]
    runs = history.chapter_runs([(3, "c"), (0, "a"), (2, "b"), (1, "x")], {0: 1, 1: 2, 2: 1, 3: 1})
    assert runs == [(1, [(0, "a"), (2, "b"), (3, "c")]), (2, [(1, "x")])]


def test_a_chapter_renders_in_order_each_chunk_with_the_last_take(worker, tmp_path) -> None:
    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=6144)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    asked = []

    class Server:
        SUPPORTS_HISTORY = True

        def speak(self, request, *, text_chunk_size, previous_takes=None, **_extra):
            asked.append((request.text, [t for t, _ in previous_takes or ()]))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    assert built.SUPPORTS_HISTORY
    built.set_history("previous", chapters={0: "a", 1: "b", 2: "a"}, lane_scope="chapter",
                      directory=str(tmp_path / "h"))
    out = [index for index, *_ in built.render_many(
        [(2, "Three."), (0, "One."), (1, "Two.")], tracker=None)]
    assert out == [0, 2, 1]
    assert asked == [("One.", []), ("Three.", ["One."]), ("Two.", [])]
    built.set_history(None)
    assert built._history is None


def test_the_worker_refuses_history_it_cannot_render(worker) -> None:
    _, _, _, serve_worker = worker

    class Plain:
        ENGINE_ID = "higgs-v3"

    class Drama:
        ENGINE_ID = "drama3"
        SUPPORTS_HISTORY = True

    assert serve_worker.parse_history(None, None, False, Plain()) is None
    assert serve_worker.parse_history("previous", [], False, Drama()) == "previous"
    for value, previous, streaming, engine, code in (
            ("previous", None, False, Plain(), "history_unsupported"),
            ("last", None, False, Drama(), "history_malformed"),
            ("previous", None, True, Drama(), "history_with_stream"),
            (None, [{"text": "x", "path": "/a"}], False, Drama(), "history_malformed"),
            ("previous", [{"text": "x"}], False, Drama(), "history_malformed")):
        with pytest.raises(serve_worker.BatchRefused) as refused:
            serve_worker.parse_history(value, previous, streaming, engine)
        assert code in str(refused.value) or refused.value.args[0] == code


def test_a_drama3_voice_can_log_pace_instead_of_retaking() -> None:
    text = _voice_text().replace('history = "previous"', 'history = "previous"\npace_guard = "log"')
    assert parse_voice(text, Path("ft.toml"), "ft").pace_guard == "log"
    assert parse_voice(_voice_text(), Path("ft.toml"), "ft").pace_guard is None
    higgs = _voice_text(engine="higgs-v3", history=None).replace(
        'sample_rate = 24000', 'sample_rate = 24000\npace_guard = "log"')
    with pytest.raises(VoiceError, match="pace_guard"):
        parse_voice(higgs, Path("ft.toml"), "ft")


def test_pace_guard_log_renders_one_take_at_the_voices_sampling(worker, tmp_path) -> None:
    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 30},
                                 pace_guard="log")
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    asked = []

    class Server:
        SUPPORTS_HISTORY = True

        def speak(self, request, *, text_chunk_size, previous_takes=None, **_extra):
            asked.append(dict(request.sampling))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    out = list(built.render_many([(0, "One two three.")],
                                 sampling_by_index={0: {"temperature": 1.3}},
                                 take_by_index={0: 2}, tracker=None))
    assert [o[0] for o in out] == [0] and out[0][2] is None
    assert asked == [{"temperature": 0.8, "top_p": 0.95, "top_k": 30}]


def test_chapters_render_side_by_side_each_in_order(worker, tmp_path) -> None:
    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=6144)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    built.BATCH_SIZE = 2
    asked = []

    class Server:
        SUPPORTS_HISTORY = True

        def speak(self, request, *, text_chunk_size, previous_takes=None, **_extra):
            asked.append((request.text, [t for t, _ in previous_takes or ()]))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    built.set_history("previous", chapters={0: 1, 1: 1, 2: 2, 3: 2}, lane_scope="chapter",
                      directory=str(tmp_path / "h"))
    out = sorted(index for index, *_ in built.render_many(
        [(0, "A1."), (1, "A2."), (2, "B1."), (3, "B2.")], tracker=None))
    assert out == [0, 1, 2, 3]
    seen = dict(asked)
    assert seen == {"A1.": [], "A2.": ["A1."], "B1.": [], "B2.": ["B1."]}
    assert [t for t, _ in asked if t.startswith("A")] == ["A1.", "A2."]


def test_drama3_trims_no_interior_pause_unless_its_voice_asks(worker, monkeypatch, tmp_path) -> None:
    engine, _, _, serve_worker = worker
    monkeypatch.delenv("NARRATOR_MAX_INTERIOR_PAUSE_S", raising=False)

    class Higgs:
        SAMPLE_RATE = 24000

    serve_worker.set_active_engine_audio(24000, False, engine=Higgs())
    assert serve_worker.render_pause_cap() == 1.5
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf))
    serve_worker.set_active_engine_audio(44100, False, engine=built)
    assert serve_worker.render_pause_cap() is None
    built.config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                       pause_cap_s=2.0)
    assert serve_worker.render_pause_cap() == 2.0
    serve_worker.set_active_engine_audio(24000, False)


def test_a_drama3_voice_may_turn_the_pause_cap_back_on() -> None:
    text = _voice_text().replace('history = "previous"', 'history = "previous"\npause_cap_s = 1.5')
    assert parse_voice(text, Path("ft.toml"), "ft").pause_cap_s == 1.5
    assert parse_voice(_voice_text(), Path("ft.toml"), "ft").pause_cap_s is None
    with pytest.raises(VoiceError, match="pause_cap_s"):
        parse_voice(text.replace("pause_cap_s = 1.5", "pause_cap_s = 0"), Path("ft.toml"), "ft")
    higgs = _voice_text(engine="higgs-v3", history=None).replace(
        'sample_rate = 24000', 'sample_rate = 24000\npause_cap_s = 1.5')
    with pytest.raises(VoiceError, match="pause_cap_s"):
        parse_voice(higgs, Path("ft.toml"), "ft")


def test_lanes_split_a_chapter_after_its_anchor_balanced_by_characters(worker) -> None:
    _, history, _, _ = worker
    rows = [(i, "x" * n) for i, n in enumerate([500, 400, 450, 500, 380, 420, 470, 410, 390])]
    one = history.plan_lanes(rows, {i: 8 for i in range(9)}, 4, min_lane=1)
    assert [(p["anchor"], p["lanes"]) for p in one] == [(0, [[1, 2], [3, 4], [5, 6], [7, 8]])]
    # Owen: lanes of 3-4 chunks; 8 left after the anchor make 2 lanes of 4, not 4 of 2.
    assert history.plan_lanes(rows, {i: 8 for i in range(9)}, 4)[0]["lanes"] == [
        [1, 2, 3, 4], [5, 6, 7, 8]]
    long = [(i, "x" * 450) for i in range(30)]
    assert [len(lane) for lane in history.plan_lanes(long, {i: 1 for i in range(30)}, 4)[0][
        "lanes"]] == [7, 7, 8, 7]
    assert [len(lane) for lane in history.plan_lanes(long, {i: 1 for i in range(30)}, 8)[0][
        "lanes"]] == [4, 3, 4, 3, 4, 4, 3, 4]
    two = history.plan_lanes(rows, {i: (1 if i < 3 else 2) for i in range(9)}, 4, min_lane=1)
    assert [p["anchor"] for p in two] == [0, 3]
    assert sum(len(p["lanes"]) for p in two) == 4
    assert [i for p in two for lane in p["lanes"] for i in lane] == [1, 2, 4, 5, 6, 7, 8]
    many = history.plan_lanes(rows, {i: i % 5 for i in range(9)}, 4)
    assert all(len(p["lanes"]) <= 1 for p in many)


def test_a_lane_starts_from_the_anchor_alone_then_carries_its_own_previous(worker, tmp_path) -> None:
    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=6144)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    built.BATCH_SIZE = 2
    asked = []

    class Server:
        SUPPORTS_HISTORY = True

        def speak(self, request, *, text_chunk_size, previous_takes=None, **_extra):
            asked.append((request.text, [t for t, _ in previous_takes or ()]))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    built.set_history("anchor+previous", chapters={i: 1 for i in range(5)}, lane_scope="chapter",
                      directory=str(tmp_path / "h"), min_lane=1)
    rows = [(0, "Anchor."), (1, "One."), (2, "Two."), (3, "Three."), (4, "Four.")]
    out = sorted(index for index, *_ in built.render_many(rows, tracker=None))
    assert out == [0, 1, 2, 3, 4]
    seen = dict(asked)
    assert seen["Anchor."] == []
    assert seen["One."] == ["Anchor."] and seen["Two."] == ["Anchor.", "One."]
    assert seen["Three."] == ["Anchor."] and seen["Four."] == ["Anchor.", "Three."]
    assert built.last_lane_layout == [{"chapter": 1, "anchor": 0, "lanes": [[1, 2], [3, 4]],
                                       "seams": [{"at": 3, "paragraph_start": False}],
                                       "anchor_tries": 1, "anchor_capped": [False],
                                       "scope": "chapter"}]


def test_seams_prefer_paragraph_starts_near_the_balanced_cut(worker) -> None:
    _, history, _, _ = worker
    rows = [(i, "x" * 450) for i in range(30)]
    chapters = {i: 1 for i in range(30)}
    plain = history.plan_lanes(rows, chapters, 4)[0]
    assert [seam["paragraph_start"] for seam in plain["seams"]] == [False, False, False]
    marked = history.plan_lanes(rows, chapters, 4, paragraph_starts={6, 13, 24})[0]
    assert marked["seams"] == [{"at": 6, "paragraph_start": True},
                               {"at": 15, "paragraph_start": False},
                               {"at": 24, "paragraph_start": True}]
    assert all(len(lane) >= 3 for lane in marked["lanes"])
    # a paragraph start beyond a third of a share stays unused
    far = history.plan_lanes(rows, chapters, 4, paragraph_starts={2})[0]
    assert far["lanes"] == plain["lanes"]


def test_the_batch_carries_paragraph_starts() -> None:
    params = TtsParams.model_validate({"language": "en", "take": 0, "chunks": [
        {"index": 0, "text": "One.", "chapter": 1, "paragraph_start": True},
        {"index": 1, "text": "Two.", "chapter": 1}]})
    items = _batch_request(params, None, None, None, "anchor+previous", [], Path("/h"))["items"]
    assert items[0]["paragraphStart"] is True and "paragraphStart" not in items[1]


def test_a_chapters_lanes_start_before_a_slower_chapters_anchor_finishes(worker, tmp_path) -> None:
    """Keep the slots full (Owen, 2026-12-10): no barrier after the anchors. Chapter 2's
    lanes run while chapter 1's anchor is still rendering, and every chunk still gets the
    history the lane plan gives it."""
    import threading

    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=6144)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    built.BATCH_SIZE = 3
    asked = []
    lane_of_two_started = threading.Event()

    class Server:
        SUPPORTS_HISTORY = True

        def speak(self, request, *, text_chunk_size, previous_takes=None, **_extra):
            if request.text == "One anchor.":
                # Chapter 1's anchor finishes only once chapter 2's lanes are running.
                assert lane_of_two_started.wait(10), "chapter 2 waited for chapter 1's anchor"
            if request.text.startswith("Two ") and request.text != "Two anchor.":
                lane_of_two_started.set()
            asked.append((request.text, [t for t, _ in previous_takes or ()]))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    chapters = {0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2}
    built.set_history("anchor+previous", chapters=chapters, lane_scope="chapter",
                      directory=str(tmp_path / "h"), min_lane=1)
    rows = [(0, "One anchor."), (1, "One a."), (2, "One b."),
            (3, "Two anchor."), (4, "Two a."), (5, "Two b.")]
    out = sorted(index for index, *_ in built.render_many(rows, tracker=None))
    assert out == [0, 1, 2, 3, 4, 5]
    seen = dict(asked)
    assert seen["Two a."] == ["Two anchor."]
    assert seen["One a."] == ["One anchor."]
    layout = {plan["chapter"]: plan for plan in built.last_lane_layout}
    for chapter, anchor_text in ((1, "One anchor."), (2, "Two anchor.")):
        for lane in layout[chapter]["lanes"]:
            first = rows[lane[0]][1]
            assert seen[first] == [anchor_text]


def test_book_lanes_group_whole_chapters_when_there_are_enough(worker) -> None:
    """Owen, 2026-12-10: at least `width` chapters -> whole chapters per lane, every seam a
    chapter start; fewer -> chunk lanes snapped to a chapter start when one is near."""
    _, history, _, _ = worker
    rows = [(i, "x" * 400) for i in range(100)]
    plan = history.plan_book_lanes(rows, {i: i // 10 for i in range(100)}, 6)[0]
    assert (plan["scope"], plan["mode"], plan["anchor"]) == ("book", "chapters", 0)
    assert len(plan["lanes"]) == 6 and all(s["chapter_start"] for s in plan["seams"])
    assert [i for lane in plan["lanes"] for i in lane] == list(range(1, 100))
    few = history.plan_book_lanes(rows[:36], {i: 8 + i // 12 for i in range(36)}, 6)[0]
    assert few["mode"] == "chunks" and len(few["lanes"]) == 6
    assert [i for lane in few["lanes"] for i in lane] == list(range(1, 36))
    # One chapter far longer than a lane's share: whole chapters would leave a lane over
    # 1.5x the average, so the plan splits by chunks.
    lopsided = {i: (0 if i < 60 else 1 + (i - 60) // 5) for i in range(100)}
    assert history.plan_book_lanes(rows, lopsided, 6)[0]["mode"] == "chunks"
    # No chapters, a short job: fewer lanes, none shorter than min_lane.
    short = history.plan_book_lanes(rows[:12], {}, 6)[0]
    assert short["mode"] == "chunks" and [len(l) for l in short["lanes"]] == [4, 3, 4]


def test_book_scope_has_one_anchor_and_a_lane_carries_previous_across_chapters(
    worker, tmp_path
) -> None:
    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=6144)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    built.BATCH_SIZE = 2
    asked = []

    class Server:
        SUPPORTS_HISTORY = True

        def speak(self, request, *, text_chunk_size, previous_takes=None, **_extra):
            asked.append((request.text, [t for t, _ in previous_takes or ()]))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    rows = [(0, "A0."), (1, "A1."), (2, "A2."), (3, "B0."), (4, "B1."), (5, "B2."), (6, "B3.")]
    built.set_history("anchor+previous", chapters={0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 2},
                      directory=str(tmp_path / "h"), min_lane=1)
    out = sorted(index for index, *_ in built.render_many(rows, tracker=None))
    assert out == list(range(7))
    seen = dict(asked)
    assert seen["A0."] == []                                   # the one anchor
    plan = built.last_lane_layout[0]
    assert plan["scope"] == "book" and plan["anchor"] == 0 and len(plan["lanes"]) == 2
    for lane in plan["lanes"]:
        texts = [rows[i][1] for i in lane]
        assert seen[texts[0]] == ["A0."]                       # chapter B gets no anchor of its own
        for before, after in zip(texts, texts[1:]):
            assert seen[after] == ["A0.", before]              # previous carries across chapters


@pytest.mark.parametrize("as_numpy", [False, True])  # sglang lists, MLX numpy
def test_a_lane_sends_its_next_chunk_on_the_previous_takes_codes(worker, tmp_path,
                                                                as_numpy) -> None:
    """Owen, 2026-12-10: with pace_guard log and history from the codes, a lane's next
    chunk goes out once the previous take's codes exist, before its audio; the prompts are
    exactly the ones the audio would have given."""
    import threading
    import time

    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=6144, pace_guard="log")
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    built.BATCH_SIZE = 1
    asked, overlap, in_flight = [], [], set()
    lock = threading.Lock()

    class Server:
        SUPPORTS_HISTORY = True
        SUPPORTS_EARLY_CODES = True
        history_codes = "generated"
        noted = {}

        def note_codes(self, path, codes):
            self.noted[path] = codes

        def speak(self, request, *, text_chunk_size, previous_takes=None, on_codes=None,
                  **_extra):
            with lock:
                if in_flight:
                    overlap.append((request.text, sorted(in_flight)))
                in_flight.add(request.text)
                asked.append((request.text, [t for t, _ in previous_takes or ()]))
            if on_codes is not None:
                codes = [[1] * 50] * 10
                on_codes(np.array(codes, dtype=np.int32) if as_numpy else codes)  # in ...
            time.sleep(0.2)                        # ... the audio comes later
            with lock:
                in_flight.discard(request.text)
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    rows = [(0, "Anchor."), (1, "One."), (2, "Two."), (3, "Three.")]
    built.set_history("previous", chapters={i: 1 for i in range(4)},
                      directory=str(tmp_path / "h"))
    outs = sorted((index, audio is not None) for index, audio, *_ in
                  built.render_many(rows, tracker=None))
    assert outs == [(0, True), (1, True), (2, True), (3, True)]
    seen = dict(asked)
    assert seen["One."] == ["Anchor."] and seen["Two."] == ["One."]
    assert seen["Three."] == ["Two."]
    assert overlap, "the next chunk waited for the previous take's audio"
    import os
    for path in Server.noted:                      # every take's audio is written
        assert os.path.isfile(path)



def test_retake_false_sends_on_codes_without_pace_guard_log(worker, tmp_path) -> None:
    """A batch sent with retake: false has no tracker, so nothing can retake a take, and the
    lane sends on the codes even on a voice whose pace_guard is the retake ladder."""
    engine, _, _, _ = worker
    from types import SimpleNamespace
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config = SimpleNamespace(pace_guard="retake")
    built.server = SimpleNamespace(SUPPORTS_EARLY_CODES=True, history_codes="generated")
    assert built._sends_on_codes(None) is True
    assert built._sends_on_codes(object()) is False          # a tracker can retake
    built.config.pace_guard = "log"
    assert built._sends_on_codes(object()) is True
    built.server.history_codes = "reencode"
    assert built._sends_on_codes(None) is False


def _wav_seed(tmp_path, name: str) -> str:
    import soundfile as sf
    path = tmp_path / f"{name}.wav"
    sf.write(path, np.zeros(4410, dtype=np.float32), 44100)
    return str(path)


def _gap_engine(worker, tmp_path, width: int):
    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=6144)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    built.BATCH_SIZE = width
    asked = []

    class Server:
        SUPPORTS_HISTORY = True

        def speak(self, request, *, text_chunk_size, previous_takes=None, **_extra):
            asked.append((request.text, [t for t, _ in previous_takes or ()]))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    return built, asked


def test_a_resume_by_gaps_starts_each_gap_from_its_own_seed(worker, tmp_path) -> None:
    """Owen, 2026-12-10: BookForge resumes the missing gaps; each gap continues its own
    history from the take before it, the book-wide anchor is a seed, and no anchor chunk
    renders."""
    built, asked = _gap_engine(worker, tmp_path, width=3)
    rows = [(5, "G5."), (6, "G6."), (7, "G7."), (20, "H20."), (21, "H21.")]
    seeds = [{"role": "anchor", "text": "A0.", "path": _wav_seed(tmp_path, "a")},
             {"role": "previous", "before": 5, "text": "P4.", "path": _wav_seed(tmp_path, "p4")},
             {"role": "previous", "before": 20, "text": "P19.", "path": _wav_seed(tmp_path, "p19")}]
    built.set_history("anchor+previous", chapters={i: 1 for i, _ in rows}, seeds=seeds,
                      directory=str(tmp_path / "h"), min_lane=1)
    out = sorted(index for index, *_ in built.render_many(rows, tracker=None))
    assert out == [5, 6, 7, 20, 21]
    seen = dict(asked)
    assert "A0." not in seen                                   # no anchor chunk rendered
    assert seen["G5."] == ["A0.", "P4."] and seen["H20."] == ["A0.", "P19."]
    assert seen["H21."] == ["A0.", "H20."]
    plan = built.last_lane_layout[0]
    assert (plan["mode"], plan["anchor"], plan["anchor_seeded"]) == ("gaps", None, True)
    assert plan["primed_lanes"] == 2
    lanes = plan["lanes"]
    assert all(not ({5, 6, 7} & set(lane) and {20, 21} & set(lane)) for lane in lanes)
    # The third lane splits the longer gap; its first chunk gets the anchor alone.
    split = [lane for lane in lanes if lane[0] not in (5, 20)]
    assert split and seen[dict(rows)[split[0][0]]] == ["A0."]


def test_without_an_anchor_seed_the_first_chunk_anchors_and_done_says_so(worker, tmp_path) -> None:
    built, asked = _gap_engine(worker, tmp_path, width=2)
    rows = [(51, "C51."), (52, "C52."), (53, "C53."), (70, "C70.")]
    seeds = [{"role": "previous", "before": 70, "text": "P69.", "path": _wav_seed(tmp_path, "p69")}]
    built.set_history("anchor+previous", chapters={i: 1 for i, _ in rows}, seeds=seeds,
                      directory=str(tmp_path / "h"), min_lane=1)
    assert sorted(i for i, *_ in built.render_many(rows, tracker=None)) == [51, 52, 53, 70]
    seen = dict(asked)
    plan = built.last_lane_layout[0]
    assert plan["anchor"] == 51 and "chunk 51" in plan["anchor_note"]
    assert seen["C51."] == [] and seen["C52."] == ["C51."]
    assert seen["C70."] == ["C51.", "P69."]

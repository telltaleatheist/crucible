"""CRU-88: several real anchors per voice, the `anchor+recent` history (every chunk gets the
voice's anchors, then its run's most recent accepted takes, trimmed oldest-first to a fixed
context), and the `history_chunks` / `anchors` render options."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crucible import voiceanchor
from crucible.config import ConfigError, tts_engine_record
from crucible.drama3options import anchors_used, resolve
from crucible.errors import ApiError
from crucible.jobs.tts.render import TtsParams, _anchor_seeds, _batch_request, _require_history
from crucible.narratorengines import DRAMA3, declared_tts_footprints
from crucible.voices import VoiceError, parse_voice, voice_document

from .test_drama3_anchor_only import _engine, _voice_text, _wav, worker  # noqa: F401


def _many(entries) -> str:
    return "".join(
        f'\n[[voice.anchor]]\nfile = "{name}"\ntranscript = "{text}"\nseconds = {seconds}\n'
        f'sha256 = "{sha}"\n' for name, text, seconds, sha in entries)


def _stored_many(tmp_path: Path, count: int = 3, seconds: float = 2.0):
    names = ["anchor.wav"] + [f"anchor-{n}.wav" for n in range(2, count + 1)]
    entries = []
    for n, name in enumerate(names):
        clip = _wav(tmp_path / "ft" / name, seconds + n)
        entries.append((name, f"Words {n}.", seconds + n, voiceanchor.sha256_of(clip)))
    return parse_voice(_voice_text("checkpoint", _many(entries)), tmp_path / "ft.toml", "ft")


def _params(**kwargs) -> TtsParams:
    return TtsParams.model_validate({
        "language": "en", "take": 0, "history": "anchor+recent",
        "chunks": [{"index": 0, "text": "One."}, {"index": 1, "text": "Two."}], **kwargs})


# ---- the manifest ----------------------------------------------------------------------

def test_a_single_anchor_table_still_reads_as_one_anchor() -> None:
    block = ('\n[voice.anchor]\nfile = "anchor.wav"\ntranscript = "Hi."\nseconds = 2.0\n'
             f'sha256 = "{"0" * 64}"\n')
    voice = parse_voice(_voice_text("checkpoint", block), Path("ft.toml"), "ft")
    assert len(voice.anchors) == 1 and voice.anchor is voice.anchors[0]
    assert voice.anchor.file == "anchor.wav" and voice.anchor_path().name == "anchor.wav"
    document, _ = voice_document(voice)
    assert isinstance(document["voice"]["anchor"], dict)      # written back as one table


def test_an_array_of_anchor_tables_keeps_order_and_caps_each_clip() -> None:
    entries = [(f"a{n}.wav", f"Text {n}.", 25.0, "0" * 64) for n in range(5)]
    voice = parse_voice(_voice_text("checkpoint", _many(entries)), Path("ft.toml"), "ft")
    assert [a.file for a in voice.anchors] == [f"a{n}.wav" for n in range(5)]
    assert voice.anchor.file == "a0.wav"                      # first = the original
    assert voice.to_dict()["anchors"][4]["file"] == "a4.wav"
    document, _ = voice_document(voice)                       # 125 s in all is fine
    assert [a["file"] for a in document["voice"]["anchor"]] == [f"a{n}.wav" for n in range(5)]
    over = entries[:1] + [("long.wav", "Long.", 31.0, "0" * 64)]
    with pytest.raises(VoiceError, match="at most 30"):
        parse_voice(_voice_text("checkpoint", _many(over)), Path("ft.toml"), "ft")
    with pytest.raises(VoiceError, match="more than one"):
        parse_voice(_voice_text("checkpoint", _many(entries[:1] * 2)), Path("ft.toml"), "ft")


def test_set_anchor_adds_any_number_and_replace_and_clear_tidy_up(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.delenv("CRUCIBLE_VOICES_DIR", raising=False)
    (home / "voices").mkdir(parents=True)
    (home / "voices" / "ft.toml").write_text(_voice_text(), encoding="utf-8")
    folder = home / "voices" / "ft"
    voice = voiceanchor.set_anchor("ft", _wav(tmp_path / "in" / "0.wav", 3.0), "Zero.")
    for n in range(1, 6):
        voice = voiceanchor.set_anchor("ft", _wav(tmp_path / "in" / f"{n}.wav", 3.0 + n),
                                       f"Clip {n}.", add=True)
    assert [a.file for a in voice.anchors] == ["anchor.wav"] + [
        f"anchor-{n}.wav" for n in range(2, 7)]
    assert [a.transcript for a in voice.anchors][:2] == ["Zero.", "Clip 1."]
    assert voiceanchor.verify_all(voice) == [voice.anchor_path(n) for n in range(6)]
    with pytest.raises(VoiceError, match="already keeps"):
        voiceanchor.set_anchor("ft", tmp_path / "in" / "3.wav", "Again.", add=True)
    voice = voiceanchor.set_anchor("ft", _wav(tmp_path / "in" / "new.wav", 2.0), "Only.")
    assert [a.file for a in voice.anchors] == ["anchor.wav"]
    assert sorted(p.name for p in folder.glob("*.wav")) == ["anchor.wav"]
    voiceanchor.set_anchor("ft", tmp_path / "in" / "1.wav", "One.", add=True)
    assert voiceanchor.clear_anchor("ft") is True and not list(folder.glob("*.wav"))


def test_a_reinstall_keeps_every_intact_anchor(tmp_path, monkeypatch) -> None:
    import tomllib

    from crucible.voices import write_home_voice

    home = tmp_path / "home"
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.delenv("CRUCIBLE_VOICES_DIR", raising=False)
    (home / "voices").mkdir(parents=True)
    (home / "voices" / "ft.toml").write_text(_voice_text(), encoding="utf-8")
    for n in range(3):
        voiceanchor.set_anchor("ft", _wav(tmp_path / "in" / f"{n}.wav", 2.0 + n), f"C{n}.",
                               add=n > 0)
    again = write_home_voice("ft", tomllib.loads(_voice_text()))
    assert [a.transcript for a in again.anchors] == ["C0.", "C1.", "C2."]


# ---- options ---------------------------------------------------------------------------

def _block(**extra):
    block = next(e for e in declared_tts_footprints("mlx-darwin") if e.engine == DRAMA3).to_dict()
    block.update(extra)
    return block


def test_history_chunks_and_anchors_resolve_job_over_setting_over_default() -> None:
    plain = resolve(tts_engine_record(DRAMA3, _block()), {})
    assert (plain.history_chunks, plain.anchors) == (3, 3)
    shown = plain.to_dict()
    assert shown["history_chunks"] == {"value": 3, "source": "default"}
    assert shown["anchors"] == {"value": 3, "source": "default"}
    footprint = tts_engine_record(DRAMA3, _block(
        history_chunks=5, history_chunks_note="A/B 2026-12-16", anchors="all",
        anchors_note="n"))
    assert (footprint.history_chunks, footprint.anchors) == (5, "all")
    setting = resolve(footprint, {})
    assert setting.to_dict()["history_chunks"] == {"value": 5, "source": "setting"}
    job = resolve(footprint, {}, history="anchor+recent", history_chunks=0, anchors=2)
    assert (job.history, job.history_chunks, job.anchors) == ("anchor+recent", 0, 2)
    assert job.to_dict()["anchors"]["source"] == "job"
    with pytest.raises(ValueError, match="history_chunks"):
        resolve(footprint, {}, history_chunks=-1)
    assert resolve(footprint, {}, anchors=0).anchors == 0      # history only (Owen 12-16)
    with pytest.raises(ValueError, match="anchors"):
        resolve(footprint, {}, anchors=-1)
    with pytest.raises(ConfigError, match="history_chunks"):
        tts_engine_record(DRAMA3, _block(history_chunks="lots", history_chunks_note="n"))
    with pytest.raises(ConfigError, match="note"):
        tts_engine_record(DRAMA3, _block(anchors=2))
    assert (anchors_used(3, 5), anchors_used(3, 1), anchors_used("all", 5)) == (3, 1, 5)


def test_the_job_params_take_the_new_mode_and_options() -> None:
    assert _params(history_chunks="max", anchors="all").anchors == "all"
    assert _params(history_chunks=4).history_chunks == 4
    assert _params(anchors=0).anchors == 0
    for bad in ({"history_chunks": -1}, {"anchors": -1}, {"history_chunks": "all"}):
        with pytest.raises(ValueError):
            _params(**bad)
    request = _batch_request(_params(), None, None, None, "anchor+recent", [], Path("/h"),
                             history_chunks=5)
    assert request["history"] == "anchor+recent" and request["historyChunks"] == 5
    assert "historyChunks" not in _batch_request(_params(), None, None, None, "previous", [],
                                                 Path("/h"), history_chunks=5)


def test_anchor_recent_needs_real_anchors_and_takes_resume_seeds(tmp_path) -> None:
    bare = parse_voice(_voice_text(), tmp_path / "ft.toml", "ft")
    with pytest.raises(ApiError) as refused:
        _require_history(bare, _params())
    assert refused.value.code == "anchor_missing"
    assert _require_history(_stored_many(tmp_path), _params()) == "anchor+recent"
    seeded = _params(previous=[{"role": "anchor", "text": "Real.", "input": "a.wav"},
                               {"role": "previous", "text": "Prev.", "input": "p.wav",
                                "before": 1}],
                     chunks=[{"index": 1, "text": "One."}])
    assert _require_history(bare, seeded) == "anchor+recent"


def test_the_job_s_own_anchor_seeds_are_cut_to_anchors_and_reported() -> None:
    from crucible.drama3options import Drama3Options
    options = Drama3Options(engine="mlx", width=1, context_length=4096,
                            history="anchor+recent", sampling={}, anchors=2)
    seeds = [{"role": "anchor", "text": f"A{n}", "path": f"/a{n}"} for n in range(3)]
    seeds.append({"role": "previous", "text": "P", "path": "/p", "before": 4})
    voice = parse_voice(_voice_text(), Path("ft.toml"), "ft")
    chosen, use = _anchor_seeds("ffmpeg", voice, Path("/s"), seeds, options)
    assert [s["text"] for s in chosen] == ["A0", "A1", "P"]
    assert (use["used"], use["available"], use["from"]) == (2, 3, "job")
    many = Drama3Options(engine="mlx", width=1, context_length=4096,
                         history="anchor+recent", sampling={}, anchors=5)
    chosen, use = _anchor_seeds("ffmpeg", voice, Path("/s"), seeds[:1], many)
    assert use["used"] == 1 and "note" in use                 # asked 5, had 1: said so


# ---- the history -----------------------------------------------------------------------

def _history(worker, tmp_path, recent=None, anchors=3):
    _, history, _, _ = worker
    h = history.ChapterHistory("anchor+recent", str(tmp_path / "h"), 44100, {0: None},
                               recent=recent)
    for n in range(anchors):
        h.seed(None, f"A{n}", str(_wav(tmp_path / f"a{n}.wav", 1.0)), 10.0, role="anchor")
    return h, history


def test_takes_are_the_anchors_then_the_newest_recent_takes(worker, tmp_path) -> None:
    h, history = _history(worker, tmp_path, recent=2)
    assert [t for t, _ in h.takes_for(None, 1)] == ["A0", "A1", "A2"]
    audio = np.zeros(44100, dtype=np.float32)
    for index in range(4):
        h.accept(None, index, f"T{index}", audio, lane=1)
    assert [t for t, _ in h.takes_for(None, 1)] == ["A0", "A1", "A2", "T2", "T3"]
    assert [t for t, _ in h.takes_for(None, 1, recent=1)] == ["A0", "A1", "A2", "T3"]
    assert [t for t, _ in h.takes_for(None, 1, recent=0)] == ["A0", "A1", "A2"]
    assert h.recent_kept(None, 1) == 2 and h.anchor_count() == 3
    assert not h._anchor                                       # never promoted to an anchor
    frames, chars = h.frames_for(None, 10.0, 1, recent=1)
    assert frames == 310 and chars == len("A0A1A2T3")
    # "max" keeps a bounded list.
    unbounded, _ = _history(worker, tmp_path / "m", recent=None, anchors=1)
    for index in range(history.MAX_RECENT + 5):
        unbounded.accept_codes(None, index, f"T{index}", 10, 10.0, lane=1)
    assert unbounded.recent_kept(None, 1) == history.MAX_RECENT
    assert unbounded.takes_for(None, 1)[-1][0] == f"T{history.MAX_RECENT + 4}"


def test_a_resume_primes_the_lane_and_the_report_counts_trimming(worker, tmp_path) -> None:
    h, _ = _history(worker, tmp_path, recent=5)
    h.seed(None, "Before", str(_wav(tmp_path / "b.wav")), 2.0, before=7)
    assert h.prime(None, 2, 7) and [t for t, _ in h.takes_for(None, 2)][-1] == "Before"
    with pytest.raises(ValueError, match="book-wide"):
        h.seed(None, "A", str(_wav(tmp_path / "x.wav")), 1.0, role="anchor", before=3)
    h.note_use(0, 0, 0)
    h.note_use(1, 5, 5)
    h.note_use(2, 5, 3)
    h.note_use(2, 5, 2)                                       # a retake replaces its entry
    report = h.report()
    assert (report["asked"], report["anchors"], report["chunks"]) == (5, 3, 3)
    assert (report["used_min"], report["used_median"], report["used_max"]) == (0, 2, 5)
    assert report["trimmed"] == 1 and report["trimmed_chunks"] == [2]


# ---- the engine ------------------------------------------------------------------------

def _anchor_seeds_for(tmp_path, count=3, seconds=1.0):
    return [{"role": "anchor", "text": f"A{n}", "path": str(_wav(tmp_path / f"a{n}.wav", seconds))}
            for n in range(count)]


def test_book_lanes_feed_anchors_plus_the_lane_s_recent_takes(worker, tmp_path) -> None:
    built, asked = _engine(worker, tmp_path, width=1)
    rows = [(n, f"Chunk {n}.") for n in range(5)]
    built.set_history("anchor+recent", chapters={n: "c" for n in range(5)},
                      seeds=_anchor_seeds_for(tmp_path), directory=str(tmp_path / "h"),
                      recent=2)
    out = [index for index, audio, *_ in built.render_many(rows, tracker=None, width=1)
           if audio is not None]
    assert out == [0, 1, 2, 3, 4]                              # in order, no anchor chunk
    texts = [[t for t, _ in takes] for _text, takes, _ in asked]
    assert texts[0] == ["A0", "A1", "A2"]
    assert texts[1] == ["A0", "A1", "A2", "Chunk 0."]
    assert texts[4] == ["A0", "A1", "A2", "Chunk 2.", "Chunk 3."]
    assert all(as_anchor for *_, as_anchor in asked)          # MLX prefix reuse on
    report = built.history_report()
    assert report["asked"] == 2 and report["trimmed"] == 0 and report["used_max"] == 2


def test_a_fixed_context_drops_the_oldest_recent_takes_never_an_anchor(worker, tmp_path) -> None:
    built, asked = _engine(worker, tmp_path, width=1)
    built.server.FIXED_CONTEXT = True
    built.server.ensure_context = lambda needed: pytest.fail("a fixed context never grows")
    built.set_history("anchor+recent", chapters={n: None for n in range(6)},
                      seeds=_anchor_seeds_for(tmp_path, 2, 10.0),
                      directory=str(tmp_path / "h"))
    _, _, served, _ = worker
    anchors_only = built._history.frames_for(None, served.FRAMES_PER_SECOND, 1, recent=0)
    # Room for the anchors, the chunk and about two of the ~58-row recent takes.
    built.config.context_tokens = built.config.context_needed("Chunk 5.", anchors_only) + 130
    rows = [(n, f"Chunk {n}.") for n in range(6)]
    list(built.render_many(rows, tracker=None, width=1))
    for _text, takes, _ in asked:
        assert [t for t, _ in takes][:2] == ["A0", "A1"]      # anchors always, first
    used = built._history.use
    assert used[1]["kept"] == 1
    trimmed = [entry for entry in used.values() if entry["used"] < entry["kept"]]
    assert trimmed, "2000 rows can't hold 2 x 10 s anchors plus every recent take"
    for entry in trimmed:
        # the oldest went: what was fed is the newest `used` of the lane's takes
        takes = [t for t, _ in asked[entry["index"]][1]][2:]
        assert takes == [f"Chunk {n}." for n in range(entry["index"] - entry["used"],
                                                       entry["index"])]
    assert built.history_report()["trimmed"] == len(trimmed)


def test_anchors_that_cannot_fit_fail_the_chunk_by_name(worker, tmp_path) -> None:
    built, _ = _engine(worker, tmp_path, width=1)
    built.server.FIXED_CONTEXT = True
    built.config.context_tokens = 600
    built.set_history("anchor+recent", chapters={0: None},
                      seeds=_anchor_seeds_for(tmp_path, 3, 10.0), directory=str(tmp_path / "h"))
    with pytest.raises(ValueError, match=r"anchor\+recent: chunk 0 cannot fit.*3 anchor"):
        built.render_audio_measured("A chunk of text.", index=0)


def test_without_a_fixed_context_every_kept_take_goes(worker, tmp_path) -> None:
    built, asked = _engine(worker, tmp_path, width=1)
    built.config.context_tokens = 2000          # a floor here: MLX / audio.cpp grow
    built.set_history("anchor+recent", chapters={n: None for n in range(6)},
                      seeds=_anchor_seeds_for(tmp_path, 2, 10.0), directory=str(tmp_path / "h"))
    list(built.render_many([(n, f"Chunk {n}.") for n in range(6)], tracker=None, width=1))
    assert len(asked[5][1]) == 2 + 5
    assert built.history_report()["trimmed"] == 0


def test_anchor_recent_without_anchors_is_history_only(worker, tmp_path) -> None:
    # Owen 2026-12-16: `anchors` 0 under anchor+recent feeds the recent takes alone.
    built, asked = _engine(worker, tmp_path, width=1)
    built.set_history("anchor+recent", chapters={n: None for n in range(4)},
                      directory=str(tmp_path / "h"), recent=2)
    list(built.render_many([(n, f"Chunk {n}.") for n in range(4)], tracker=None, width=1))
    assert len(asked[3][1]) == 2


def test_the_worker_takes_the_mode(worker) -> None:
    *_, serve_worker = worker
    assert "anchor+recent" in serve_worker.HISTORY_MODES
    _, history, _, _ = worker
    assert history.ANCHOR_RECENT in history.MODES
    from crucible.config import DRAMA3_HISTORY_MODES
    from crucible.drama3options import HISTORY_MODES
    from crucible.voices import HISTORY_MODES as VOICE_MODES
    assert all("anchor+recent" in m for m in (DRAMA3_HISTORY_MODES, HISTORY_MODES, VOICE_MODES))


# ---- anchor_layout: the anchors as system-block references ----------------------------

def _layout_voice(layout: str | None):
    line = "" if layout is None else f'anchor_layout = "{layout}"\n'
    text = _voice_text().replace('sample_rate = 44100\n', f'sample_rate = 44100\n{line}', 1)
    return parse_voice(text, Path("ft.toml"), "ft")


def test_the_manifest_takes_anchor_layout_and_refuses_anything_else() -> None:
    plain = _layout_voice(None)
    assert plain.anchor_layout is None and plain.effective_anchor_layout == "history"
    assert plain.to_dict()["anchor_layout"] == "history"
    assert "anchor_layout" not in voice_document(plain)[0]["voice"]   # nothing written
    refs = _layout_voice("references")
    assert refs.effective_anchor_layout == "references"
    assert voice_document(refs)[0]["voice"]["anchor_layout"] == "references"
    assert _layout_voice("history").effective_anchor_layout == "history"
    with pytest.raises(VoiceError, match="anchor_layout 'system' is not one of"):
        _layout_voice("system")


def test_anchor_layout_is_set_shown_and_kept_over_a_reinstall(tmp_path, monkeypatch) -> None:
    import tomllib

    from crucible.cli.voices import cmd_voices_anchor_layout
    from crucible.voices import write_home_voice

    home = tmp_path / "home"
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.delenv("CRUCIBLE_VOICES_DIR", raising=False)
    (home / "voices").mkdir(parents=True)
    (home / "voices" / "ft.toml").write_text(_voice_text(), encoding="utf-8")
    assert voiceanchor.set_anchor_layout("ft", "references").anchor_layout == "references"
    again = write_home_voice("ft", tomllib.loads(_voice_text()))
    assert again.anchor_layout == "references"                 # a retrained adapter keeps it
    assert voiceanchor.set_anchor_layout("ft", "history").anchor_layout is None
    assert "anchor_layout" not in (home / "voices" / "ft.toml").read_text(encoding="utf-8")
    with pytest.raises(VoiceError):
        voiceanchor.set_anchor_layout("ft", "turns")

    class Args:
        voice, layout = "ft", None
    assert cmd_voices_anchor_layout(Args()) == 0
    Args.layout = "references"
    assert cmd_voices_anchor_layout(Args()) == 0
    assert voiceanchor.load_voice("ft").anchor_layout == "references"


def test_the_batch_request_names_references_only_and_only_with_anchors() -> None:
    def build(history, layout):
        return _batch_request(_params(), None, None, None, history, [], Path("/h"),
                              anchor_layout=layout)
    assert build("anchor+recent", "references")["anchorLayout"] == "references"
    assert build("anchor", "references")["anchorLayout"] == "references"
    assert build("anchor+recent", "history") == build("anchor+recent", None)  # as before
    assert "anchorLayout" not in build("anchor+recent", "history")
    assert "anchorLayout" not in build("previous", "references")
    voice = _layout_voice("references")
    from crucible.drama3options import Drama3Options
    options = Drama3Options(engine="mlx", width=1, context_length=4096,
                            history="anchor+recent", sampling={}, anchors=2)
    seeds = [{"role": "anchor", "text": f"A{n}", "path": f"/a{n}"} for n in range(2)]
    _, use = _anchor_seeds("ffmpeg", voice, Path("/s"), seeds, options)
    assert use["layout"] == "references"


def _layout_engine(worker, tmp_path, supports=True):
    built, _ = _engine(worker, tmp_path, width=1)
    _, _, served, _ = worker
    asked = []

    class Server:
        SUPPORTS_HISTORY = True
        SUPPORTS_ANCHOR_REFERENCES = supports

        def speak(self, request, *, text_chunk_size, previous_takes=None, history_anchor=False,
                  reference_count=0, **_extra):
            asked.append(([t for t, _ in previous_takes or ()], reference_count, history_anchor))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    return built, asked


def test_references_send_the_anchors_first_as_references_and_the_rest_as_turns(
        worker, tmp_path) -> None:
    built, asked = _layout_engine(worker, tmp_path)
    built.set_history("anchor+recent", chapters={n: None for n in range(4)},
                      seeds=_anchor_seeds_for(tmp_path), directory=str(tmp_path / "h"),
                      recent=2, anchor_layout="references")
    list(built.render_many([(n, f"Chunk {n}.") for n in range(4)], tracker=None, width=1))
    assert asked[0] == (["A0", "A1", "A2"], 3, False)
    assert asked[3] == (["A0", "A1", "A2", "Chunk 1.", "Chunk 2."], 3, False)
    assert built.history_report()["anchor_layout"] == "references"
    # The default layout is today's: no reference_count, the anchor turn reused (MLX).
    (tmp_path / "p").mkdir()
    plain, asked = _layout_engine(worker, tmp_path / "p")
    plain.set_history("anchor+recent", chapters={0: None},
                      seeds=_anchor_seeds_for(tmp_path / "p"), directory=str(tmp_path / "ph"))
    list(plain.render_many([(0, "Chunk 0.")], tracker=None, width=1))
    assert asked == [(["A0", "A1", "A2"], 0, True)]


def test_references_still_count_in_the_fixed_context(worker, tmp_path) -> None:
    built, asked = _layout_engine(worker, tmp_path)
    built.server.FIXED_CONTEXT = True
    built.set_history("anchor+recent", chapters={n: None for n in range(6)},
                      seeds=_anchor_seeds_for(tmp_path, 2, 10.0),
                      directory=str(tmp_path / "h"), anchor_layout="references")
    _, _, served, _ = worker
    anchors_only = built._history.frames_for(None, served.FRAMES_PER_SECOND, 1, recent=0)
    built.config.context_tokens = built.config.context_needed("Chunk 5.", anchors_only) + 130
    list(built.render_many([(n, f"Chunk {n}.") for n in range(6)], tracker=None, width=1))
    assert all(takes[:2] == ["A0", "A1"] and count == 2 for takes, count, _ in asked)
    assert built.history_report()["trimmed"] > 0              # recent takes trimmed, not anchors


def test_a_backend_without_references_refuses_the_layout(worker, tmp_path) -> None:
    built, _ = _layout_engine(worker, tmp_path, supports=False)
    with pytest.raises(ValueError, match="anchor_layout references"):
        built.set_history("anchor+recent", chapters={0: None},
                          seeds=_anchor_seeds_for(tmp_path), directory=str(tmp_path / "h"),
                          anchor_layout="references")
    with pytest.raises(ValueError, match="not one of"):
        built.set_history("anchor", chapters={0: None}, seeds=_anchor_seeds_for(tmp_path),
                          directory=str(tmp_path / "h"), anchor_layout="system")


def test_sglang_body_leaves_the_anchors_unmarked_and_marks_the_rest(worker, tmp_path) -> None:
    from crucible_higgs.engine.drama3 import sgl_served
    from crucible_higgs.engine.protocol import DefaultVoice, SpeechRequest

    takes = [(f"T{n}", str(_wav(tmp_path / f"t{n}.wav", 0.1))) for n in range(4)]
    request = SpeechRequest(text="Hi.", voice=DefaultVoice(name="ft"), max_new_tokens=10)
    import os
    known = {os.path.abspath(takes[3][1]): [[1, 2]]}
    before = sgl_served.build_request_body(request, takes, known)
    assert before == sgl_served.build_request_body(request, takes, known, 0)  # unchanged
    assert all(r["text"].startswith(sgl_served.HISTORY_MARK) for r in before["references"])
    body = sgl_served.build_request_body(request, takes, known, 2)
    texts = [r["text"] for r in body["references"]]
    assert texts == ["T0", "T1", sgl_served.HISTORY_MARK + "T2", sgl_served.HISTORY_MARK + "T3"]
    assert body["references"][3]["vq_codes"] == [[1, 2]]


def test_mlx_rows_split_the_anchors_into_references(worker, tmp_path) -> None:
    from crucible_higgs.engine.drama3 import mlx_served
    from crucible_higgs.engine.protocol import DefaultVoice, SpeechRequest

    takes = [(f"T{n}", str(tmp_path / f"t{n}.wav")) for n in range(3)]
    request = SpeechRequest(text="Hi.", voice=DefaultVoice(name="ft"), max_new_tokens=10,
                            seed=1)
    row = mlx_served.row_request(request, takes, False, 2)
    assert [t for t, _ in row.references] == ["T0", "T1"]
    assert [t for t, _ in row.history] == ["T2"] and row.history_anchor is False
    plain = mlx_served.row_request(request, takes, True)
    assert plain.references == () and len(plain.history) == 3 and plain.history_anchor
    only = mlx_served.row_request(request, takes[:2], False, 2)
    assert only.history == () and only.history_anchor is False

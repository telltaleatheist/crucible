"""CRU-100: Drama 3 renders a chunk again when it is too short for its text."""

from __future__ import annotations

from pathlib import Path

import pytest

from .test_drama3_stall_guard import FakeServer, RATE, STALLED, _build, _tone

TEXT = "word " * 32                      # 160 characters: about 10 s at 16 characters a second
CUT, FULL = _tone(2.0), _tone(10.0)
FRAMES = 21.5


def _render(server, *, on=True, hook=None, text=TEXT, stall=0):
    built = _build(server, stall_guard_s=stall, hook=hook)
    built.set_truncation_guard(on)
    audio, _ = built.render_audio_measured(text, index=7)
    return built, audio


def test_a_full_length_chunk_renders_once():
    server = FakeServer(FULL)
    built, audio = _render(server)
    assert len(server.requests) == 1 and len(audio) == len(FULL)
    assert built.truncation_report() == []


def test_a_cut_chunk_is_rendered_again_at_a_new_seed():
    server = FakeServer(CUT, FULL)
    built, audio = _render(server)
    assert len(audio) == len(FULL) and len(server.requests) == 2
    assert server.requests[0].seed != server.requests[1].seed
    assert server.requests[1].sampling == server.requests[0].sampling
    (entry,) = built.truncation_report()
    assert (entry["index"], entry["first_seconds"], entry["seconds"]) == (7, 2.0, 10.0)
    assert entry["retakes"] == 1 and entry["still_short"] is False


def test_never_long_enough_keeps_the_longest_and_says_so():
    server = FakeServer(CUT, _tone(3.0), _tone(2.5), CUT)
    built, audio = _render(server)
    assert len(server.requests) == 4 and len(audio) == len(_tone(3.0))
    assert server.requests[3].sampling["temperature"] <= 0.8
    assert len({r.seed for r in server.requests}) == 4
    assert built.truncation_report()[0]["still_short"] is True


def test_off_renders_what_the_model_gives():
    for on in (None, False):
        server = FakeServer(CUT)
        built, audio = _render(server, on=on)
        assert len(server.requests) == 1 and len(audio) == len(CUT)
        assert built.truncation_report() is None


def test_a_short_line_is_not_judged():
    server = FakeServer(_tone(0.2))
    _render(server, text="Yes, sir. Right away.")
    assert len(server.requests) == 1


def test_the_pace_is_the_voices_own():
    """A fast voice's healthy chunk passes once its pace is known, and a slow one's cut is
    caught where the default pace would let it by."""
    server = FakeServer(_tone(6.0))
    built = _build(server, stall_guard_s=0)
    built.set_truncation_guard(True)
    for _ in range(11):
        built.render_audio_measured(TEXT, index=7)
    before = len(server.requests)
    built.render_audio_measured(TEXT, index=7)
    assert len(server.requests) == before + 1

    slow = _build(FakeServer(FULL), stall_guard_s=0)
    slow.set_truncation_guard(True)
    slow._history = None
    slow._spoken_pace = None
    slow.render_audio_measured(TEXT, index=7)
    for _ in range(10):
        slow._spoken_pace.spoke(160, 16.0)
    slow.render_audio_measured(TEXT, index=7)
    assert slow.truncation_report()[-1]["index"] == 7


class CodesServer(FakeServer):
    def speak(self, request, on_codes=None, **kwargs):
        audio, rate = super().speak(request, **kwargs)
        if on_codes is not None:
            on_codes([[len(self.requests)] * int(len(audio) / RATE * FRAMES)])
        return audio, rate


def test_a_cut_take_is_never_handed_to_the_next_chunk():
    seen = []
    _render(CodesServer(CUT, FULL), hook=seen.append)
    assert len(seen) == 1 and seen[0][0][0] == 2, "the second take's codes, once"
    seen.clear()
    _render(CodesServer(CUT), hook=seen.append)
    assert seen == [], "none long enough: the lane settles on the audio kept"


def test_a_stall_retake_that_is_cut_short_is_not_kept():
    from .test_drama3_stall_guard import _clip
    stalled = _clip(5.0, ("s", 4.0), 5.0)
    server = FakeServer(stalled, CUT, FULL)
    _, audio = _render(server, stall=3.0)
    assert len(audio) == len(FULL) and len(server.requests) == 3


@pytest.mark.parametrize("sent,asked", [({}, True), ({"truncation_guard": False}, False)])
def test_the_batch_asks_for_it_only_when_on(sent, asked):
    from crucible.jobs.tts.render import TtsParams, _batch_request
    params = TtsParams.model_validate(
        {"language": "en", "take": 0, "chunks": [{"index": 0, "text": "x"}], **sent})
    request = _batch_request(params, None, None, None,
                             truncation_guard=params.truncation_guard is not False)
    assert request.get("truncationGuard", False) is asked

"""Drama 3 reads `[...]` as a stage direction, so leftover square brackets reach the
model as parentheses; narrator's own markers are still stripped first."""
from __future__ import annotations

import sys
from pathlib import Path

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"


def _engine_module():
    sys.path.insert(0, str(WORKER_ROOT))
    try:
        from crucible_higgs.engine.drama3 import engine
    finally:
        sys.path.remove(str(WORKER_ROOT))
    return engine


def test_editorial_brackets_become_parentheses():
    engine = _engine_module()
    assert engine._brackets_to_parens("It was [the] end.") == "It was (the) end."


def test_clean_strips_markers_then_swaps_brackets():
    engine = _engine_module()
    clean = engine.Drama3Engine._clean_sentence_for_tts
    out = clean(object.__new__(engine.Drama3Engine), "[break]Bolshevism or [communism] is here.")
    assert out == "Bolshevism or (communism) is here."
    assert "[" not in out

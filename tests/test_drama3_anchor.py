"""A capped chapter anchor is rendered again (Owen, 2026-12-10: "Re-render it"), and Fish
sampling across Drama 3 (CRU-71)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from crucible.drama3options import AUDIOCPP_HEADS_NOTE, resolve

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import engine, history
    return engine, history


class _Parent:
    """render_many that answers each call with the next (capped?) take."""

    def __init__(self, capped: list[bool]) -> None:
        self.capped = list(capped)
        self.calls = 0

    def render_many(self, rows, *args, **kwargs):
        index, _ = rows[0]
        capped = self.capped[self.calls]
        self.calls += 1
        yield index, np.ones(4410, dtype=np.float32), None, SimpleNamespace(capped=capped)


def _run(worker, tmp_path: Path, capped: list[bool]):
    engine, history = worker
    eng = engine.Drama3Engine.__new__(engine.Drama3Engine)
    eng.server = SimpleNamespace()
    hist = history.ChapterHistory("anchor+previous", str(tmp_path), 44100, {0: 8, 1: 8})
    plan = {"chapter": 8, "anchor": 0, "lanes": [[1]]}
    parent = _Parent(capped)
    outs = list(eng._anchor_outputs(plan, {0: "Anchor.", 1: "Next."}, hist, parent,
                                    None, None, None, None))
    return plan, outs, parent, hist


def test_a_clean_anchor_renders_once(worker, tmp_path: Path) -> None:
    plan, outs, parent, hist = _run(worker, tmp_path, [False])
    assert parent.calls == 1 and plan["anchor_tries"] == 1
    assert plan["anchor_capped"] == [False] and "anchor_failed" not in plan
    assert len(outs) == 1 and outs[0][1] is not None
    assert hist.takes_for(8, 1)[0][0] == "Anchor."        # accepted as the anchor


def test_a_capped_anchor_is_rendered_again(worker, tmp_path: Path) -> None:
    plan, outs, parent, hist = _run(worker, tmp_path, [True, False])
    assert parent.calls == 2 and plan["anchor_tries"] == 2
    assert plan["anchor_capped"] == [True, False] and "anchor_failed" not in plan
    assert len(outs) == 1 and outs[0][3].capped is False   # the capped take never yields


def test_three_capped_tries_fail_the_chapter_and_accept_nothing(worker, tmp_path: Path) -> None:
    plan, outs, parent, hist = _run(worker, tmp_path, [True, True, True])
    assert parent.calls == 3 and plan["anchor_capped"] == [True, True, True]
    assert "all 3 tries" in plan["anchor_failed"]
    assert outs == [(0, None, None, None)]
    assert hist.takes_for(8, 1) == []                      # no broken anchor kept


def test_audiocpp_says_its_heads_are_uncapped() -> None:
    shown = resolve(None, {"temperature": 1.0, "top_p": 0.9, "top_k": 4097}).to_dict()
    assert shown["engine"]["value"] == "audiocpp"
    assert shown["sampling"]["top_k"]["note"] == AUDIOCPP_HEADS_NOTE
    mlx = resolve(None, {"top_k": 4097}, engine="mlx").to_dict()
    assert "note" not in mlx["sampling"]["top_k"]


def test_install_fused_writes_fish_sampling() -> None:
    from crucible import drama3fused
    assert drama3fused.FISH_SAMPLING == {"temperature": 1.0, "top_p": 0.9, "top_k": 4097}

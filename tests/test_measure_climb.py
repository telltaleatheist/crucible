from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from crucible import measure, measureclimb
from crucible.api.schemas import TaskCreate
from crucible.errors import ApiError
from crucible.measureclimb import FITS, Candidate, Step

# CRU-27: climb from the largest likely fit to this machine's upper bound, infer the rest.

GIB = 1024**3


def cand(model: str, need_gib: float, installed: bool = True) -> Candidate:
    return Candidate(model, None, 16384, int(need_gib * GIB), installed, 1.0, 4)


ORDERED = [cand("a", 4), cand("b", 8), cand("c", 12), cand("d", 18), cand("e", 22)]


def measured_by(results: dict[str, tuple[str, float | None]]):
    taken: list[str] = []

    def measure_one(candidate: Candidate) -> Step:
        taken.append(candidate.model)
        outcome, gib = results[candidate.model]
        return Step(candidate.model, None, candidate.context, outcome,
                    None if gib is None else int(gib * GIB))

    return measure_one, taken


def test_the_climb_starts_at_the_largest_the_arithmetic_says_fits() -> None:
    assert measureclimb.start_index(ORDERED, 20 * GIB) == 3
    assert measureclimb.start_index(ORDERED, 2 * GIB) == 0


def test_it_climbs_while_each_fits_with_room_and_stops_at_the_first_that_does_not() -> None:
    one, taken = measured_by({
        "c": (FITS, 12), "d": (FITS, 16), "e": (measureclimb.DOES_NOT_FIT, 23),
    })
    steps = measureclimb.climb(ORDERED, 2, one, free_bytes=22 * GIB, margin=0.10)
    assert taken == ["c", "d", "e"]
    assert measureclimb.upper_bound(steps).model == "d"


def test_a_fit_without_room_to_spare_is_the_upper_bound() -> None:
    one, taken = measured_by({"d": (FITS, 21)})
    measureclimb.climb(ORDERED, 3, one, free_bytes=22 * GIB, margin=0.10)
    assert taken == ["d"]


def test_when_the_first_does_not_fit_it_steps_down_until_one_does() -> None:
    one, taken = measured_by({
        "d": (measureclimb.DOES_NOT_FIT, 20), "c": (measureclimb.REFUSED, None),
        "b": (FITS, 7),
    })
    steps = measureclimb.climb(ORDERED, 3, one, free_bytes=22 * GIB)
    assert taken == ["d", "c", "b"]
    assert measureclimb.upper_bound(steps).model == "b"


def test_the_climb_ends_with_the_list_or_at_a_failure() -> None:
    one, taken = measured_by({"d": (FITS, 10), "e": (FITS, 11)})
    measureclimb.climb(ORDERED, 3, one, free_bytes=22 * GIB)
    assert taken == ["d", "e"]
    one, taken = measured_by({"d": (measureclimb.FAILED, None)})
    measureclimb.climb(ORDERED, 3, one, free_bytes=22 * GIB)
    assert taken == ["d"]


def _row(tmp_path: Path, model: str, gib: float, **extra: Any) -> None:
    path = tmp_path / "measurements.json"
    document = json.loads(path.read_text()) if path.exists() else {}
    document[f"{model}|cuda-linux|"] = {
        "model": model, "backend": "cuda-linux", "form": None, "context": 16384,
        "card_bytes": int(gib * GIB), "host_bytes": GIB, "basis": "measured",
        "engine": "nonesuch", "engine_build": "x", "date": "2026-12-07", **extra,
    }
    path.write_text(json.dumps(document))


def test_everything_needing_no_more_than_the_largest_fit_is_inferred(tmp_path: Path) -> None:
    _row(tmp_path, "c", 13)
    rows = {row["model"]: row for row in measureclimb.table(tmp_path, ORDERED, "cuda-linux")}
    assert rows["c"]["status"] == FITS and rows["c"]["basis"] == "measured"
    for model in ("a", "b"):
        assert rows[model]["status"] == measureclimb.INFERRED
        assert rows[model]["basis"] == "inferred"
        assert rows[model]["inferred_from"] == {"model": "c", "form": None}
    assert rows["d"]["status"] == measureclimb.UNTESTED


def test_a_changed_weights_revision_marks_the_result_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(measure, "current_revision", lambda model, backend, form: "f" * 40)
    _row(tmp_path, "c", 13, weights={"revision": "a" * 40})
    row = measureclimb.table(tmp_path, ORDERED, "cuda-linux")[2]
    assert row["measured"]["stale"] is True
    assert "weights aaaaaaaaaaaa" in row["measured"]["stale_reason"]
    monkeypatch.setattr(measure, "current_revision", lambda model, backend, form: "a" * 40)
    assert measureclimb.table(tmp_path, ORDERED, "cuda-linux")[2]["measured"]["stale"] is False


def test_a_new_driver_marks_the_result_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(measure, "current_driver", lambda: "591.44")
    _row(tmp_path, "c", 13, driver="581.80")
    reason = measureclimb.table(tmp_path, ORDERED, "cuda-linux")[2]["measured"]["stale_reason"]
    assert "driver 581.80" in reason and "591.44" in reason


def test_the_climb_is_kept_and_read_back(tmp_path: Path) -> None:
    steps = [Step("d", None, 16384, FITS, 16 * GIB), Step("e", None, 16384, "does not fit")]
    measureclimb.keep_climb(tmp_path, "cuda-linux", steps, margin=0.1, free_bytes=22 * GIB,
                            stopped=None)
    last = measureclimb.last_climb(tmp_path)
    assert last["upper_bound"]["model"] == "d" and len(last["steps"]) == 2


def test_the_estimate_counts_loads_from_the_start_up_and_one_down() -> None:
    assert measureclimb.estimate(ORDERED, 3) == {"loads": 3, "minutes": 9}
    assert measureclimb.estimate([], 0) == {"loads": 0, "minutes": 0}


def test_a_climb_never_starts_without_consent() -> None:
    from crucible.tasks.validate import validate_measure_climb

    with pytest.raises(ApiError) as refused:
        validate_measure_climb(None, None, {"type": "measure-climb", "consent": None})  # type: ignore[arg-type]
    assert refused.value.code == "consent_required"
    validate_measure_climb(None, None, {"type": "measure-climb", "consent": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TaskCreate(type="measure-climb")
    assert TaskCreate(type="measure-climb", consent=True, margin=0.2).request()["margin"] == 0.2


def test_the_shipped_candidates_rank_by_computed_need_not_by_parameters() -> None:
    ordered = measureclimb.candidates("cuda-linux", lambda manifest, spec: True)
    needs = [c.need_bytes for c in ordered]
    assert needs == sorted(needs) and len(ordered) >= 3
    assert {c.model for c in ordered} >= {"qwen3.5-9b", "qwen4-35b-a3b"}


def test_the_cli_lists_the_table_with_inferred_and_stale_rows() -> None:
    from crucible.cli.measure_cmd import table_lines

    view = {"rows": [
        {"model": "a", "form": None, "need_bytes": 4 * GIB, "status": "fits (inferred)",
         "inferred_from": {"model": "c", "form": None}, "measured": None, "installed": True},
        {"model": "c", "form": "q8", "need_bytes": 12 * GIB, "status": "fits",
         "inferred_from": None, "installed": False, "measured": {
             "total_bytes": 13 * GIB, "context": 16384, "stale": True,
             "stale_reason": "new driver"}},
    ]}
    lines = table_lines(view)
    assert "fits (inferred) from c" in lines[0]
    assert "took 13.0 GiB at 16,384" in lines[1] and "not installed" in lines[1]
    assert lines[1].endswith("STALE: new driver")


def test_the_server_serves_the_table_and_refuses_a_climb_without_consent(
    make_client: Any, auth: dict[str, str],
) -> None:
    with make_client(enable_llm=True) as client:
        view = client.get("/v1/measurements", headers=auth)
        assert view.status_code == 200, view.text
        body = view.json()
        assert body["rows"] and {"status", "need_bytes", "installed"} <= set(body["rows"][0])
        assert "minutes" in body["climb"]["consent"] or body["climb"]["start"] is None
        refused = client.post("/v1/tasks", headers=auth, json={"type": "measure-climb"})
        assert refused.status_code in (400, 422), refused.text


def test_a_load_the_card_refused_in_the_last_climb_shows_as_computed_not_to_fit(
    tmp_path: Path,
) -> None:
    last = {"steps": [{"model": "e", "form": None, "context": 16384,
                       "outcome": measureclimb.REFUSED, "detail": "context_over_limit"}]}
    row = measureclimb.table(tmp_path, ORDERED, "cuda-linux", last)[4]
    assert row["status"] == measureclimb.REFUSED and row["basis"] == "computed"
    assert row["limit"]["message"] == "context_over_limit"


# ---- "download what's needed" (CRU-31) ------------------------------------------------------


def test_a_climb_takes_models_not_here_only_when_downloads_are_ticked() -> None:
    here = Candidate("a", None, 16384, 4 * GIB, True, 1.0, 4)
    away = Candidate("b", None, 16384, 8 * GIB, False, 1.0, 4, download_bytes=5 * 10**9)
    vectors = Candidate("e", None, 16384, 2 * GIB, False, 1.0, 4, chats=False)
    assert [c.model for c in (here, away, vectors) if c.climbable_with(False)] == ["a"]
    assert [c.model for c in (here, away, vectors) if c.climbable_with(True)] == ["a", "b"]


def test_the_downloads_a_climb_may_make_are_counted_with_their_size_and_time() -> None:
    ordered = [Candidate("a", None, 16384, 4 * GIB, True, 1.0, 4),
               Candidate("b", None, 16384, 8 * GIB, False, 1.0, 4, download_bytes=6 * 10**9),
               Candidate("c", None, 16384, 12 * GIB, False, 1.0, 4, download_bytes=12 * 10**9)]
    found = measureclimb.downloads(ordered, 2)
    assert found["models"] == 2 and found["bytes"] == 18 * 10**9
    assert found["minutes"] == 18 * 10**9 // measureclimb.DOWNLOAD_BYTES_PER_S // 60 + 1
    assert measureclimb.downloads([], 0) == {"models": 0, "bytes": 0, "minutes": 0}


def test_the_table_offers_a_climb_with_downloads_beside_the_plain_one(
    make_client: Any, auth: dict[str, str],
) -> None:
    with make_client(enable_llm=True) as client:
        view = client.get("/v1/measurements", headers=auth).json()
        assert view["climb"]["download"] is False and view["climb"]["downloads"]["models"] == 0
        with_downloads = view["climb_with_downloads"]
        assert with_downloads["download"] is True
        if with_downloads["downloads"]["models"]:
            assert "download" in with_downloads["consent"]
        refused = client.post("/v1/tasks", headers=auth,
                              json={"type": "measure-climb", "download": True})
        assert refused.status_code in (400, 422)

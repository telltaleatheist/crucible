from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from crucible.jobs import sidelane
from crucible.jobs.sidelane import OnTheLane, weigh

# CRU-48: a second job beside the lane's when its measured peak fits and the GPU is not pinned.

GB = 1_000_000_000


def _weigh(**changes: Any) -> sidelane.Weighed:
    options: dict[str, Any] = dict(
        enabled=True, side_busy=False, job_type="rvc", model="sigma",
        peak_bytes=2 * GB, allowance_bytes=400_000_000,
        on_lane=OnTheLane("j1", "rvc", "deathstalker-rvc-v3", 2 * GB),
        free_bytes=lambda: 18 * GB, utilization=lambda: [40.0, 55.0, 61.0], pinned_pct=98.0,
    )
    options.update(changes)
    return weigh(**options)


def test_two_rvc_jobs_fit_when_both_peaks_and_the_allowance_are_free() -> None:
    found = _weigh()
    assert found.fits and found.need_bytes == 2_400_000_000
    assert found.room_bytes == 18 * GB - 2 * GB - sidelane.MARGIN_BYTES


def test_a_job_without_a_measured_peak_never_runs_beside_another() -> None:
    assert not _weigh(peak_bytes=None).fits
    assert "no peak measured" in _weigh(peak_bytes=None).why
    unmeasured_lane = OnTheLane("j1", "rvc", "girlfriend", None)
    assert not _weigh(on_lane=unmeasured_lane).fits


def test_it_waits_when_the_room_or_the_gpu_says_so() -> None:
    assert not _weigh(free_bytes=lambda: 4 * GB).fits  # 4 - 2 - margin < 2.4
    pinned = _weigh(utilization=lambda: [60.0, 99.0, 70.0])
    assert not pinned.fits and "pinned" in pinned.why
    assert not _weigh(utilization=lambda: [None, 50.0]).fits  # unreadable counts as pinned
    assert not _weigh(utilization=lambda: []).fits
    assert not _weigh(free_bytes=lambda: None).fits


def test_the_switch_the_allowance_and_the_types_are_honoured() -> None:
    assert "off" in _weigh(enabled=False).why
    assert not _weigh(side_busy=True).fits
    assert "allowance" in _weigh(allowance_bytes=None).why
    assert not _weigh(job_type="image").fits
    assert "lane is free" in _weigh(on_lane=None).why


def test_a_job_on_a_resident_preallocated_model_grows_by_nothing(monkeypatch: Any) -> None:
    monkeypatch.setattr(sidelane, "_served_here", lambda home, model: True)
    store = SimpleNamespace(running=SimpleNamespace(id="j1", type="tts", model="sigma"),
                            resident_at_start="sigma")
    residency = SimpleNamespace(warming=None, is_resident=lambda kind, model: True)
    assert sidelane.on_the_lane(store, residency, None, "cuda-linux").growth_bytes == 0
    store.resident_at_start = None  # the job loaded the voice itself, and it is loaded now
    assert sidelane.on_the_lane(store, residency, None, "cuda-linux").growth_bytes == 0
    residency.warming = "sigma"  # still loading: its growth is not known yet
    assert sidelane.on_the_lane(store, residency, None, "cuda-linux").growth_bytes is None
    residency.warming = None
    monkeypatch.setattr(sidelane, "_served_here", lambda home, model: False)
    assert sidelane.on_the_lane(store, residency, None, "cuda-linux").growth_bytes is None


def _status(client: TestClient, auth: dict[str, str], job_id: str) -> str:
    return client.get(f"/v1/jobs/{job_id}", headers=auth).json()["status"]


def test_a_side_job_runs_beside_the_lane_s_job_and_settles_nothing(
    client: TestClient, auth: dict[str, str],
) -> None:
    store = client.app.state.store
    first = client.post("/v1/jobs", headers=auth, json={
        "type": "echo", "params": {"delay_ms": 3000}, "queue": False,
        "inputs": {"x.bin": {"inline_base64": "bGFuZQ=="}}}).json()["job_id"]
    deadline = time.monotonic() + 10
    while _status(client, auth, first) != "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    side = store.create("echo", None, {"delay_ms": 1000})
    (side.dir / "inputs" / "x.bin").write_bytes(b"side")

    async def start() -> None:
        store.start_side(side)

    client.portal.call(start)
    state = client.get(f"/v1/jobs/{side.id}", headers=auth).json()
    assert state["status"] == "running", state.get("error")
    activity = client.get("/v1/activity", headers=auth).json()
    assert activity["slots"]["side"]["busy"] == 1
    assert {row["job_id"] for row in activity["running"]} == {first, side.id}
    deadline = time.monotonic() + 10
    while _status(client, auth, side.id) != "done" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _status(client, auth, side.id) == "done"
    assert _status(client, auth, first) == "running"  # the lane's job goes on
    assert store.side_free
    while _status(client, auth, first) != "done" and time.monotonic() < deadline + 10:
        time.sleep(0.01)
    assert _status(client, auth, first) == "done"


def test_the_allowance_is_what_an_empty_gpu_worker_took(tmp_path: Any, monkeypatch: Any) -> None:
    import sys
    from pathlib import Path

    from crucible import measure, measurejobs

    monkeypatch.setitem(measurejobs._ALLOWANCE_PROBE, "torch",
                        "import sys\nprint('ready', flush=True)\nsys.stdin.read()\n")
    monkeypatch.setattr(measurejobs, "ALLOWANCE_SETTLE_S", 0.6)
    reads = iter([2_000_000_000] + [2_380_000_000] * 50)
    machine = measure.Machine(
        name="test-pc", backend="cuda-linux", card_used=lambda: next(reads),
        free_bytes=lambda: 20 * GB, pids=lambda: [], host_available=lambda: 10 * GB,
        idle_reason=lambda: None, resident_models=lambda: [],
        system=lambda: {"os": "Linux-test", "driver": "581.80"},
    )
    record = measurejobs.measure_allowance(
        machine, home=tmp_path, backend="cuda-linux", crucible_version="9",
        pythons=[(Path(sys.executable), "torch")],
    )
    assert record["total_bytes"] == 380_000_000 and record["of"] == "card"
    assert measurejobs.read_allowance(tmp_path, "cuda-linux") == 380_000_000


def test_a_mac_worker_s_peak_is_how_far_available_memory_fell(tmp_path: Any) -> None:
    """On a Mac a never-resident worker (RVC, transcription) is not among the machine's
    pids: its figure is the fall in available memory while it ran."""
    from crucible import measure, measurejobs
    from crucible.measurejobs import JobRun

    available = {"now": 40 * GB}

    class Door:
        def job(self, body: dict[str, Any]) -> JobRun:
            available["now"] = 40 * GB - 3 * GB  # the worker holds 3 GB while it runs
            time.sleep(0.2)
            available["now"] = 40 * GB
            return JobRun({"status": "done"}, {}, [], 6.0)

    machine = measure.Machine(
        name="mac", backend="mlx-darwin", card_used=None, free_bytes=lambda: 40 * GB,
        pids=lambda: [], host_available=lambda: available["now"],
        idle_reason=lambda: None, resident_models=lambda: [],
        system=lambda: {"os": "macOS", "driver": None},
    )
    record = measurejobs.run("rvc", "sigma", machine, Door(), home=tmp_path,
                             backend="mlx-darwin", crucible_version="9", sample_s=0.02,
                             guard_interval_s=0.02)
    assert record["total_bytes"] == 3 * GB
    assert all(point["host_bytes"] == 3 * GB for point in record["points"])

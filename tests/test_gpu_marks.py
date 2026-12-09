"""The advisory GPU tracker (CRU-67): marks, liveness, the line, the push, the mirror file."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from crucible.gpumarks import MANUAL, PROCESS_EXITED, GpuMarks

from .test_queue import free_the_lane, occupy_the_lane


def _events(marks: GpuMarks) -> list[tuple[str, dict]]:
    seen: list[tuple[str, dict]] = []
    marks.listen(lambda event, data: seen.append((event, data)))
    return seen


def test_a_mark_whose_process_is_gone_is_released_by_the_sweep(tmp_path: Path) -> None:
    alive = {4242: True}
    marks = GpuMarks(tmp_path, space="wsl", alive=lambda pid: alive[pid])
    seen = _events(marks)
    kept = marks.add("trainer", "finetune", 4242, None, None, None)
    gone = marks.add("other-box", "from windows", 99, "windows", None, None)
    marks.sweep()
    assert {m["id"] for m in marks.picture()["marks"]} == {kept.id, gone.id}
    alive[4242] = False
    marks.sweep()
    # The windows pid is not this server's to look at, so it stays until released.
    assert [m["id"] for m in marks.picture()["marks"]] == [gone.id]
    released = [data for event, data in seen if event == "mark_released"]
    assert released[0]["reason"] == PROCESS_EXITED and released[0]["who"] == "trainer"
    shown = marks.picture()["marks"][0]
    assert shown["liveness"] == "watched by the Windows host"


def test_anyone_releases_any_mark_and_the_mirror_follows(tmp_path: Path) -> None:
    marks = GpuMarks(tmp_path, space="mac")
    mark = marks.add("bench", "timing", None, None, None, None)
    assert json.loads((tmp_path / "gpu.json").read_text())["marks"][0]["who"] == "bench"
    marks.release(mark.id)
    assert json.loads((tmp_path / "gpu.json").read_text())["marks"] == []
    assert json.loads((tmp_path / "gpu.json").read_text())["free"] is True


def test_a_mark_past_its_until_is_stale_not_removed(tmp_path: Path) -> None:
    from datetime import timedelta

    from crucible import clock

    marks = GpuMarks(tmp_path, space="mac")
    seen = _events(marks)
    marks.add("late", None, None, None, None, clock.now() - timedelta(minutes=1))
    marks.sweep()
    marks.sweep()
    assert marks.picture()["marks"][0]["stale"] is True
    assert [event for event, _ in seen].count("mark_expired") == 1


def test_the_line_is_fifo_and_one_waiter_is_told_per_free_gpu(tmp_path: Path) -> None:
    marks = GpuMarks(tmp_path, space="mac")
    seen = _events(marks)
    mark = marks.add("holder", None, None, None, None, None)
    first, second = marks.join("a", None), marks.join("b", None)
    marks.sweep()
    assert not [e for e, _ in seen if e == "gpu_free"]
    marks.release(mark.id, MANUAL)
    marks.sweep()
    told = [data["waiter"]["id"] for event, data in seen if event == "gpu_free"]
    assert told == [first.id]
    marks.sweep()
    told = [data["waiter"]["id"] for event, data in seen if event == "gpu_free"]
    assert told == [first.id, second.id]


def test_crucible_busy_holds_back_gpu_free(tmp_path: Path) -> None:
    marks = GpuMarks(tmp_path, space="mac")
    seen = _events(marks)
    busy = {"busy": True}
    marks.crucible_use = lambda: busy
    marks.join("a", None)
    marks.sweep()
    assert not [e for e, _ in seen if e == "gpu_free"]
    busy["busy"] = False
    marks.sweep()
    assert [e for e, _ in seen if e == "gpu_free"]


def test_the_api_marks_releases_and_shows_crucibles_own_use(
    client: TestClient, auth: dict[str, str]
) -> None:
    made = client.post("/v1/gpu/marks", headers=auth, json={"who": "bench", "why": "timing"})
    assert made.status_code == 201, made.text
    mark_id = made.json()["id"]
    assert client.post("/v1/gpu/marks", headers=auth, json={"why": "no who"}).status_code == 400
    refreshed = client.put(f"/v1/gpu/marks/{mark_id}", headers=auth, json={"why": "still timing"})
    assert refreshed.json()["mark"]["why"] == "still timing"
    state = client.get("/v1/gpu", headers=auth).json()
    assert [m["who"] for m in state["marks"]] == ["bench"]
    assert state["free"] is False and state["crucible"]["busy"] is False
    assert client.get("/v1/activity", headers=auth).json()["gpu_marks"][0]["id"] == mark_id

    holder = occupy_the_lane(client, auth)
    assert client.get("/v1/gpu", headers=auth).json()["crucible"]["running"][0]["job_id"] == holder
    free_the_lane(client, auth, holder)

    assert client.delete(f"/v1/gpu/marks/{mark_id}", headers=auth).status_code == 200
    assert client.delete(f"/v1/gpu/marks/{mark_id}", headers=auth).status_code == 404
    assert client.get("/v1/gpu", headers=auth).json()["marks"] == []


def test_the_websocket_pushes_a_snapshot_then_each_change(
    client: TestClient, auth: dict[str, str]
) -> None:
    with client.websocket_connect("/v1/gpu/events", headers=auth) as socket:
        assert socket.receive_json()["event"] == "snapshot"
        waiter = client.post("/v1/gpu/waiters", headers=auth, json={"who": "w"}).json()["id"]
        assert socket.receive_json()["event"] == "waiter_added"
        mark_id = client.post("/v1/gpu/marks", headers=auth, json={"who": "m"}).json()["id"]
        assert socket.receive_json()["event"] == "mark_added"
        client.delete(f"/v1/gpu/marks/{mark_id}", headers=auth)
        assert socket.receive_json()["event"] == "mark_released"
        client.app.state.gpu.sweep()
        pushed = socket.receive_json()
        assert pushed["event"] == "gpu_free" and pushed["data"]["waiter"]["id"] == waiter


def test_the_windows_host_releases_dead_windows_marks_through_the_api(
    client: TestClient, auth: dict[str, str], monkeypatch
) -> None:
    from urllib.parse import urlsplit

    from crucible.host import gpuwatch

    dead = client.post("/v1/gpu/marks", headers=auth,
                       json={"who": "w", "pid": 7, "pid_space": "windows"}).json()["id"]
    live = client.post("/v1/gpu/marks", headers=auth,
                       json={"who": "w2", "pid": 8, "pid_space": "windows"}).json()["id"]

    def fake_request(url: str, *, token: str, method: str = "GET") -> dict:
        parts = urlsplit(url)
        return client.request(method, f"{parts.path}?{parts.query}", headers=auth).json()

    monkeypatch.setattr(gpuwatch, "request", fake_request)
    assert gpuwatch.sweep("t", alive=lambda pid: pid == 8) == [dead]
    assert [m["id"] for m in client.get("/v1/gpu", headers=auth).json()["marks"]] == [live]

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

from crucible import updatepending

# CRU-45: Update now on a working server waits for the work to finish, then updates; it never
# stops a job, and a cancel leaves the server as it was.


class World:
    def __init__(self) -> None:
        self.busy = ["job 1f (tts) 40% done"]
        self.holds = 0
        self.released = 0
        self.installed = threading.Event()
        self.log: list[tuple[str, dict[str, Any]]] = []
        self.fail = False

    def install(self) -> None:
        if self.fail:
            raise RuntimeError("no disk")
        self.installed.set()

    def pending(self) -> updatepending.PendingUpdate:
        return updatepending.PendingUpdate(
            working=lambda: list(self.busy), hold=self._hold, release_hold=self._release,
            install=self.install, log=lambda event, **facts: self.log.append((event, facts)),
            poll_s=0.01,
        )

    def _hold(self) -> None:
        self.holds += 1

    def _release(self) -> None:
        self.released += 1


def _until(check: Any, seconds: float = 2.0) -> None:
    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        time.sleep(0.01)


def test_it_waits_while_work_runs_then_installs_once_it_ends() -> None:
    world = World()
    pending = world.pending()
    found = pending.wait_then_install("3.3.2", "desktop", world.busy)
    assert found["words"] == "updates to 3.3.2 when the current work finishes"
    _until(lambda: world.holds >= 3)
    assert not world.installed.is_set() and pending.current() is not None
    world.busy = []
    assert world.installed.wait(2.0)
    _until(lambda: pending.current() is None)
    assert [event for event, _ in world.log] == ["waiting", "waited"]
    assert world.log[0][1]["working"] == ["job 1f (tts) 40% done"]
    assert world.released == 0  # the install's restart ends the hold, not this


def test_a_second_ask_while_one_waits_answers_with_the_one_waiting() -> None:
    world = World()
    pending = world.pending()
    first = pending.wait_then_install("3.3.2", "desktop", world.busy)
    assert pending.wait_then_install("3.3.2", "operator", world.busy) == first
    pending.cancel()


def test_a_cancel_lets_the_hold_go_and_installs_nothing() -> None:
    world = World()
    pending = world.pending()
    pending.wait_then_install("3.3.2", "desktop", world.busy)
    was = pending.cancel()
    assert was is not None and was["release"] == "3.3.2"
    world.busy = []
    time.sleep(0.1)
    assert not world.installed.is_set() and pending.current() is None
    assert world.released == 1
    assert [event for event, _ in world.log] == ["waiting", "waiting_cancelled"]
    assert pending.cancel() is None


def test_an_install_that_fails_lets_the_server_take_work_again() -> None:
    world = World()
    world.fail = True
    world.busy = []
    pending = world.pending()
    pending.wait_then_install("3.3.2", "desktop", ["a chat in flight"])
    _until(lambda: world.released == 1)
    assert pending.last_error == "RuntimeError: no disk"
    assert [event for event, _ in world.log] == ["waiting", "waited", "failed"]


def test_the_route_waits_on_a_working_server_and_a_delete_cancels(
    make_client: Any, auth: dict[str, str], monkeypatch: Any,
) -> None:
    from crucible import selfupdate
    from crucible.api.routes import update as route

    busy = ["task 9a (measure)"]
    installs: list[int] = []
    monkeypatch.setattr(route, "working", lambda ctx: list(busy))
    monkeypatch.setattr(selfupdate, "start_install", lambda state: installs.append(1) or {})
    with make_client() as client:
        state = client.app.state.selfupdate
        state.found = SimpleNamespace(available=True)
        state.state.update(latest="9.9.9")
        refused = client.post("/v1/update/install", headers=auth)
        assert refused.status_code == 409
        assert '{"when": "idle"}' in refused.json()["error"]["message"]
        waiting = client.post("/v1/update/install", headers=auth, json={"when": "idle"})
        assert waiting.status_code == 202
        assert waiting.json()["pending"]["waiting_for"] == busy
        shown = client.get("/v1/update", headers=auth).json()
        assert shown["pending"]["words"] == "updates to 9.9.9 when the current work finishes"
        assert client.get("/v1/activity", headers=auth).json()["updating"] is not None
        cancelled = client.delete("/v1/update/install", headers=auth).json()
        assert cancelled["cancelled"] is True
        assert client.get("/v1/update", headers=auth).json()["pending"] is None
        assert client.get("/v1/activity", headers=auth).json()["updating"] is None
        assert installs == []
        bad = client.post("/v1/update/install", headers=auth, json={"when": "later"})
        assert bad.status_code == 400


def test_only_the_running_task_s_own_steps_pass_a_waiting_update(
    make_client: Any, auth: dict[str, str], monkeypatch: Any,
) -> None:
    """A measure's later steps reach the server like any app, from 127.0.0.1; only the
    running task's key lets them through the hold, never the address."""
    from crucible.updating import TASK_KEY_HEADER

    with make_client() as client:
        tasks = client.app.state.tasks
        key = ["k" * 32]
        monkeypatch.setattr(tasks, "running_key", lambda: key[0])
        client.app.state.updating.begin(seconds=60, release="9.9.9", by="test") \
            if hasattr(client.app.state, "updating") else None
        hold = _hold_of(client)
        hold.begin(seconds=60, release="9.9.9", by="test")
        body = {"type": "echo", "params": {"message": "hi"}}

        def code(headers: dict[str, str]) -> str | None:
            answer = client.post("/v1/jobs", headers={**auth, **headers}, json=body)
            return None if answer.status_code < 400 else answer.json()["error"]["code"]

        assert code({}) == "server_updating"  # a plain local client waits
        assert code({TASK_KEY_HEADER: "x" * 32}) == "server_updating"  # a wrong key
        assert code({TASK_KEY_HEADER: key[0]}) != "server_updating"  # the task's own step
        key[0] = None  # the task ended: its key no longer opens anything
        assert code({TASK_KEY_HEADER: "k" * 32}) == "server_updating"


def _hold_of(client: Any) -> Any:
    return client.app.state.tasks.updating  # the one hold every owner of work shares


def test_a_task_s_connection_carries_its_key() -> None:
    from crucible.client import transport
    from crucible.client.connection import Connection

    sent: dict[str, Any] = {}

    def fake_open_url(origin: str, method: str, path: str, **kwargs: Any) -> None:
        sent.update(kwargs["extra_headers"] or {})

    connection = Connection(url="http://127.0.0.1:1", token=None, name=None, source="loopback",
                            headers=(("X-Crucible-Task-Key", "abc"),))
    original = transport.open_url
    transport.open_url = fake_open_url  # type: ignore[assignment]
    try:
        transport.open_connection(connection, "GET", "/v1/ping", extra_headers={"A": "1"})
    finally:
        transport.open_url = original  # type: ignore[assignment]
    assert sent == {"X-Crucible-Task-Key": "abc", "A": "1"}

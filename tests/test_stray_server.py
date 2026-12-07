from __future__ import annotations

import signal
from pathlib import Path
from typing import Any

import pytest

from crucible import local, service
from crucible.controller_client import LocalError

# CRU-30: a server started outside its service holds the port and blocks every upgrade.


def _cgroup(tmp_path: Path, path: str) -> Path:
    found = tmp_path / "cgroup"
    found.write_text(f"0::{path}\n")
    return found


@pytest.mark.parametrize(("path", "supervised"), [
    ("/system.slice/crucible.service", True),
    ("/system.slice/crucible.service/server", True),
    ("/user.slice/user-1000.slice/user@1000.service/app.slice/crucible.service", True),
    ("/init.scope", False),
])
def test_a_server_knows_whether_its_service_runs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, supervised: bool,
) -> None:
    monkeypatch.setattr(service, "installed_scope", lambda home: "system")
    assert service.supervision(tmp_path, cgroup_file=_cgroup(tmp_path, path),
                               platform="linux") is supervised


def test_no_service_installed_or_another_system_is_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service, "installed_scope", lambda home: None)
    assert service.supervision(tmp_path, cgroup_file=_cgroup(tmp_path, "/init.scope"),
                               platform="linux") is None
    assert service.supervision(tmp_path, platform="darwin") is None  # no agent installed
    assert service.supervision(tmp_path, platform="win32") is None


def test_a_mac_server_is_the_agent_s_when_launchd_marked_it(tmp_path: Path) -> None:
    plist = service.plist_path(tmp_path)
    plist.parent.mkdir(parents=True)
    plist.write_text("<plist/>")
    launchd = {"XPC_SERVICE_NAME": "com.crucible.serve"}
    by_hand = {"XPC_SERVICE_NAME": "0"}
    assert service.supervision(tmp_path, environ=launchd, platform="darwin") is True
    assert service.supervision(tmp_path, environ=by_hand, platform="darwin") is False
    assert service.supervision(tmp_path, environ={}, platform="darwin") is False


class Server:
    """A fake server answering ping and activity until it is sent SIGTERM."""

    def __init__(self, supervised: bool | None, activity: dict[str, Any] | None = None,
                 ends: bool = True) -> None:
        self.supervised = supervised
        self.activity = activity or {"resident": None, "running": []}
        self.ends = ends
        self.alive = True
        self.killed: list[tuple[int, int]] = []

    def request(self, url: str, **options: Any) -> dict[str, Any]:
        if not self.alive:
            raise ConnectionRefusedError("nothing listens")
        if url.endswith("/v1/ping"):
            return {"crucible": True, "name": "crucible@test", "pid": 4242,
                    "supervised": self.supervised}
        return self.activity

    def kill(self, pid: int, sig: int) -> None:
        self.killed.append((pid, sig))
        if self.ends:
            self.alive = False


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch):
    def make(server: Server) -> Server:
        monkeypatch.setattr(local, "connection",
                            lambda home: ("http://127.0.0.1:7100", "crucible@test", "tok"))
        monkeypatch.setattr(local, "request", server.request)
        return server
    return make


def test_an_idle_stray_server_is_sent_sigterm_and_waited_for(tmp_path: Path, fake: Any) -> None:
    server = fake(Server(supervised=False))
    assert local.stop_a_stray_server(tmp_path, kill=server.kill, wait_s=5) == 4242
    assert server.killed == [(4242, signal.SIGTERM)]


def test_the_service_s_own_server_is_left_to_the_service(tmp_path: Path, fake: Any) -> None:
    server = fake(Server(supervised=True))
    assert local.stop_a_stray_server(tmp_path, kill=server.kill) is None
    assert server.killed == []
    server = fake(Server(supervised=None))
    assert local.stop_a_stray_server(tmp_path, kill=server.kill) is None


def test_a_busy_stray_server_is_left_running_and_said(tmp_path: Path, fake: Any) -> None:
    server = fake(Server(supervised=False, activity={"resident": {"model": "x"}, "running": []}))
    with pytest.raises(LocalError) as refused:
        local.stop_a_stray_server(tmp_path, kill=server.kill)
    assert "outside its service (pid 4242" in str(refused.value)
    assert server.killed == []


def test_a_stray_that_does_not_end_is_never_killed_harder(tmp_path: Path, fake: Any) -> None:
    server = fake(Server(supervised=False, ends=False))
    with pytest.raises(LocalError) as refused:
        local.stop_a_stray_server(tmp_path, kill=server.kill, wait_s=0.3)
    assert "it was not killed" in str(refused.value)
    assert server.killed == [(4242, signal.SIGTERM)]


def test_doctor_reports_a_stray_server(tmp_path: Path, fake: Any) -> None:
    from crucible.cli import doctor

    fake(Server(supervised=False))
    host = doctor.Host(home=tmp_path, backend=None, backend_refusal=None,
                       config=object(), config_refusal=None, ladder=None)  # type: ignore[arg-type]
    section = doctor.check_server(host)
    assert section.facts["server"]["supervised"] is False
    assert section.findings[0].code == "stray_server"
    assert "pid 4242, started by hand?" in section.findings[0].message

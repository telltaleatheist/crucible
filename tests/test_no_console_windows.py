from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from crucible import selfupdate

# CRU-51: nothing Crucible starts on Windows opens a console window.

PYTHONW = r"C:\Users\o\AppData\Local\Crucible\host\pythonw.exe"


def _winpath(path: Path) -> str:
    return "C:\\wsl" + str(path).replace("/", "\\")


def test_a_pc_update_starts_through_the_host_s_windowless_python(tmp_path: Path) -> None:
    state = tmp_path / "update"
    (tmp_path / selfupdate.HOST_RECORD).write_text(json.dumps({"pythonw": PYTHONW}),
                                                   encoding="utf-8")
    command = selfupdate.installer_command(
        state, "3.11.0", state / "install.ps1", wsl=True, winpath=_winpath,
        linuxpath=lambda p: "/mnt/c/Users/o/AppData/Local/Crucible/host/pythonw.exe")
    assert command[:3] == ["/mnt/c/Users/o/AppData/Local/Crucible/host/pythonw.exe", "-c",
                           selfupdate.WINDOWLESS_LAUNCH]
    assert "creationflags=0x08000000" in selfupdate.WINDOWLESS_LAUNCH  # CREATE_NO_WINDOW
    log = _winpath(state / selfupdate.INSTALL_OUTPUT)
    assert command[3:5] == [f"{log}.window", f"{log}.window.err"]  # the same output files
    # The helper's arguments are exactly the PowerShell launch's: window, version, reopen.
    assert command[5:] == ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                           _winpath(state / "update-window.ps1"), "-Installer",
                           _winpath(state / "install.ps1"), "-Release", "3.11.0", "-Log", log,
                           "-Port", "7100"]
    assert "WindowStyle" not in " ".join(command)


def test_without_the_host_s_record_it_falls_back_and_says_so(tmp_path: Path) -> None:
    import updatekit

    state = tmp_path / "update"
    said: list[str] = []
    command = selfupdate.installer_command(state, "3.11.0", state / "install.ps1", wsl=True,
                                           winpath=_winpath, say=said.append)
    assert command[0] == "powershell.exe" and "Start-Process" in command[4]
    assert said and selfupdate.HOST_RECORD in said[0]
    assert updatekit.install.read_log(state)[-1]["event"] == "note"


def test_the_host_writes_its_pythonw_into_the_guest(tmp_path: Path) -> None:
    from crucible.host.app import Host

    ran: list[list[str]] = []
    logged: list[str] = []
    runner = SimpleNamespace(run=lambda argv, timeout_s: ran.append(list(argv))
                             or SimpleNamespace(ok=True, output_tail=lambda: ""))
    context = SimpleNamespace(runner=runner, home=tmp_path,
                              watcher=SimpleNamespace(distro="crucible"),
                              log=SimpleNamespace(write=logged.append))
    host = Host.__new__(Host)
    host.context = context
    host._publish_host_pointer()
    script = ran[0][-1]
    found = re.search(r"printf %s (\S+) \| base64 -d", script)
    assert found is not None
    record = json.loads(base64.b64decode(found.group(1)))
    assert record["pythonw"].lower().endswith("pythonw.exe")
    assert script.endswith(f'/{selfupdate.HOST_RECORD}"') and "crucible" in ran[0]
    assert "names" in logged[0]


def test_the_window_s_repair_opens_no_console(tmp_path: Path, monkeypatch: Any) -> None:
    from crucible.desktop_app import host as desktop_host

    seen: dict[str, Any] = {}

    def run(argv: list[str], **options: Any) -> Any:
        seen.update(options)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    target = desktop_host.LocalHost.__new__(desktop_host.LocalHost)
    target.home = tmp_path
    target._service_install()
    assert seen["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)

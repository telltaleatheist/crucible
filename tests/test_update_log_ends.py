from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import updatekit
from crucible import selfupdate

# CRU-47: on a PC the update log ends with how the update ended.


def test_the_new_version_writes_finished_once_at_its_start(tmp_path: Path) -> None:
    updatekit.install.append_log(tmp_path, "waited", release="3.8.2", waited_s=194.1)
    updatekit.install.append_log(tmp_path, "starting", release="v3.8.2")
    updatekit.install.append_log(tmp_path, "started", release="v3.8.2")
    assert selfupdate.record_finished(tmp_path, "3.8.1") is False  # the old version: not yet
    assert selfupdate.record_finished(tmp_path, "3.8.2") is True
    assert selfupdate.record_finished(tmp_path, "3.8.2") is False  # once
    events = [entry["event"] for entry in updatekit.install.read_log(tmp_path)]
    assert events == ["waited", "starting", "started", "finished"]
    assert updatekit.install.read_log(tmp_path)[-1]["release"] == "v3.8.2"


def test_nothing_is_written_without_an_update_or_after_a_failure(tmp_path: Path) -> None:
    assert selfupdate.record_finished(tmp_path, "3.8.2") is False
    updatekit.install.append_log(tmp_path, "failed", release="v3.8.2", why="exited 3")
    assert selfupdate.record_finished(tmp_path, "3.8.2") is False


@pytest.mark.skipif(sys.platform != "win32" or shutil.which("powershell.exe") is None,
                    reason="runs the PC's PowerShell helper")
def test_a_failed_pc_install_leaves_failed_with_its_exit_code(tmp_path: Path) -> None:
    installer = tmp_path / "install.ps1"
    installer.write_text("Write-Output 'unpacking'\nWrite-Error 'no room on C:'\nexit 3\n",
                         encoding="utf-8")
    updatekit.install.append_log(tmp_path, "started", release="v9.9.9")
    helper = selfupdate.HELPERS / selfupdate.WINDOW_HELPER
    done = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(helper),
         "-Installer", str(installer), "-Release", "9.9.9",
         "-Log", str(tmp_path / "install-output.log"), "-NoWindow",
         "-LockDir", str(tmp_path / "lock")],
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 3, done.stderr
    last = updatekit.install.read_log(tmp_path)[-1]
    assert last["event"] == "failed" and last["release"] == "v9.9.9" and last["exit_code"] == 3
    assert "unpacking" in last["output"] and "install.ps1" in last["output"]  # its own words
    assert not (tmp_path / "lock" / "update-lock.json").exists()
    assert json.loads(json.dumps(last))  # one JSON line, readable by the server

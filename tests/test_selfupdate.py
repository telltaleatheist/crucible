from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

import updatekit
from crucible import selfupdate

# CRU-37: the server says when a newer Crucible is out, from the apps catalog (updatekit).

REPO = Path(__file__).resolve().parents[1]


def _catalog() -> updatekit.Catalog:
    import json

    return updatekit.read(json.loads((REPO / "catalog" / "apps.json").read_text()))


def _release(tag: str) -> dict[str, Any]:
    return {"tag_name": tag, "body": f"what changed in {tag}", "html_url": f"https://p/{tag}",
            "assets": [{"name": n, "browser_download_url": f"https://d/{tag}/{n}"}
                       for n in ("install.ps1", "install.sh", "SHA256SUMS")]}


def _checker(listed: list[dict[str, Any]]):
    import json

    def check(catalog: Any, key: str, current: str, platform_key: Any = None) -> Any:
        return updatekit.check(catalog, key, current, platform_key=platform_key,
                               get=lambda url, headers: json.dumps(listed).encode())
    return check


def _updater(tmp_path: Path, version: str, listed: list[dict[str, Any]], **options: Any):
    return selfupdate.SelfUpdate(
        tmp_path, version=version, checkout=False, sources=("https://catalog",),
        fetch=lambda sources, cache: (_catalog(), sources[0]), check=_checker(listed),
        platform=("windows", "x64"), **options,
    )


def test_an_older_machine_sees_the_newer_release_and_every_note_between(tmp_path: Path) -> None:
    state = _updater(tmp_path, "2.0.75", [_release("v2.0.77"), _release("v2.0.76"),
                                          _release("v2.0.75")]).check_now()
    assert state["available"] is True and state["latest"] == "2.0.77"
    assert [n["version"] for n in state["notes"]] == ["2.0.77", "2.0.76"]
    assert state["error"] is None and state["source"] == "https://catalog"


def test_a_current_machine_shows_nothing_to_do(tmp_path: Path) -> None:
    state = _updater(tmp_path, "2.0.77", [_release("v2.0.77")]).check_now()
    assert state["available"] is False and state["latest"] == "2.0.77" and state["notes"] == []


def test_a_failed_check_keeps_the_last_answer_and_says_why(tmp_path: Path) -> None:
    updater = _updater(tmp_path, "2.0.75", [_release("v2.0.77")])
    updater.check_now()

    def down(sources: Any, cache: Any) -> Any:
        raise updatekit.CatalogError("no catalog could be read: offline")

    updater._fetch = down
    state = updater.check_now()
    assert state["available"] is True and "offline" in state["error"]


def test_a_checkout_says_so_and_offers_nothing(tmp_path: Path) -> None:
    updater = selfupdate.SelfUpdate(tmp_path, checkout=True,
                                    fetch=lambda *a: pytest.fail("no network for a checkout"))
    state = updater.check_now()
    assert state["checkout"] is True and state["available"] is False
    assert "git checkout" in state["error"]
    assert selfupdate.from_checkout(REPO / "crucible" / "selfupdate.py") is True


def test_the_catalogs_come_from_config_or_the_built_in_list(tmp_path: Path) -> None:
    assert selfupdate.catalogs(tmp_path) == selfupdate.DEFAULT_CATALOGS
    (tmp_path / "config.toml").write_text('[update]\ncatalogs = ["https://elsewhere/c.json"]\n')
    assert selfupdate.catalogs(tmp_path) == ("https://elsewhere/c.json",)
    assert selfupdate.DEFAULT_CATALOGS[0] == "https://owenmorgan.com/apps/catalog.json"


def test_the_server_answers_get_update(make_client: Any, auth: dict[str, str]) -> None:
    with make_client() as client:
        answer = client.get("/v1/update", headers=auth)
        assert answer.status_code == 200, answer.text
        assert answer.json()["checkout"] is True  # the tests run from the checkout


# ---- "Update now" (CRU-38) -------------------------------------------------------------------


def test_a_pc_runs_the_windows_install_hidden_outside_the_service(tmp_path: Path) -> None:
    command = selfupdate.installer_command(
        tmp_path, "2.0.78", tmp_path / "install.ps1", wsl=True,
        winpath=lambda path: r"\\wsl.localhost\Ubuntu" + str(path).replace("/", "\\"),
    )
    assert command[:4] == ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    assert "Start-Process -WindowStyle Hidden" in command[4]
    assert "'-Release','2.0.78'" in command[4] and "install-output.log" in command[4]
    # CRU-46: through the window helper, copied beside the log, which runs install.ps1.
    assert "update-window.ps1" in command[4] and "'-Installer'" in command[4]
    assert (tmp_path / "update-window.ps1").read_bytes() == (
        selfupdate.HELPERS / "update-window.ps1").read_bytes()


def test_a_mac_runs_install_sh_for_the_release_between_two_notifications(tmp_path: Path) -> None:
    assert selfupdate.installer_command(tmp_path, "2.0.78", tmp_path / "install.sh", wsl=False) == [
        "sh", str(tmp_path / "update-notify.sh"), str(tmp_path / "install.sh"), "2.0.78",
        str(tmp_path / "update-lock.json")]
    assert (tmp_path / "update-notify.sh").is_file()


def test_the_mac_helper_runs_the_install_holds_the_lock_and_passes_its_code(tmp_path: Path) -> None:
    import shutil
    import subprocess

    if shutil.which("sh") is None or sys.platform == "win32":
        pytest.skip("runs the Mac helper with a POSIX sh")
    seen = tmp_path / "seen.txt"
    install = tmp_path / "install.sh"
    lock = tmp_path / "update" / "update-lock.json"
    install.write_text(f'[ -f "{lock}" ] && echo locked > "{seen}"; '
                       f'echo "$@" >> "{seen}"; exit 3\n', encoding="utf-8")
    command = selfupdate.installer_command(tmp_path, "9.9.9", install, wsl=False)
    command[-1] = str(lock)
    done = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert done.returncode == 3
    assert seen.read_text().split() == ["locked", "--release", "9.9.9"]
    assert not lock.exists()


def test_nothing_installs_without_a_newer_release(tmp_path: Path) -> None:
    updater = _updater(tmp_path, "2.0.77", [_release("v2.0.77")])
    updater.check_now()
    with pytest.raises(selfupdate.NothingToInstall):
        selfupdate.start_install(updater)


def test_the_install_s_progress_and_the_installer_s_output_are_read_back(tmp_path: Path) -> None:
    state = tmp_path / selfupdate.STATE_DIR
    updatekit.install.append_log(state, "failed", release="v2.0.78", why="exited 1")
    (state / selfupdate.INSTALL_OUTPUT).write_text("step 1\nstep_failed: no disk\n")
    found = selfupdate.install_status(state)
    assert found["event"] == "failed" and "no disk" in found["installer_output"]


def test_update_now_on_a_checkout_is_refused_by_name(make_client: Any, auth: dict[str, str]) -> None:
    with make_client() as client:
        answer = client.post("/v1/update/install", headers=auth)
        assert answer.status_code == 409 and answer.json()["error"]["code"] == "no_update"


def test_the_pulse_is_a_two_second_sine_between_dark_ember_and_ember() -> None:
    from crucible.desktop_app import theme

    assert theme.pulse_level(0) == pytest.approx(0.0)
    assert theme.pulse_level(1000) == pytest.approx(1.0)
    assert theme.pulse_level(2000) == pytest.approx(0.0)
    assert theme.pulse_colour("#d66a30", 1.0) == "#d66a30"
    assert theme.pulse_colour("#d66a30", 0.0) == "#8b451f"


def test_the_desktop_offers_the_update_and_asks_before_sending(tmp_path: Path) -> None:
    from crucible.desktop_app.controller import Controller

    sent: list[tuple[str, str]] = []

    class Api:
        def send(self, method: str, path: str, body: Any = None) -> Any:
            sent.append((method, path))

    asked: list[str] = []
    controller = Controller(Api(), None, lambda question: asked.append(question) or True,
                            run=lambda work: work(), choose=lambda *a: None)
    controller.docs["update"] = {"available": True, "latest": "2.0.78", "checkout": False,
                                 "notes": [{"version": "2.0.78", "notes":
                                            "## What changed\n\n- **Faster loads.** More.\n"}]}
    assert controller.update_available() == "2.0.78"
    controller.update_now()
    question: Any = asked[0]  # a themed screens.Question since fa96ebed
    shown = " ".join((question.title, *question.lines, *question.bullets, *question.after))
    assert "Update Crucible to 2.0.78" in shown and "Faster loads" in shown
    assert sent == [("POST", "/v1/update/install")]
    controller.docs["update"] = {"available": False}
    assert controller.update_available() is None


def test_an_update_the_restart_cut_off_reads_as_finished_once_its_version_runs(tmp_path: Path) -> None:
    updatekit.install.append_log(tmp_path, "started", release="v2.0.78")
    assert selfupdate.install_status(tmp_path, "2.0.78")["event"] == "finished"
    assert selfupdate.install_status(tmp_path, "2.0.77")["event"] == "started"

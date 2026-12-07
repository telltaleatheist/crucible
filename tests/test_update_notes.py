from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from crucible.desktop_app import updatenotes

# CRU-46: the window says an update is running, and says it is done when the person asked.


def test_a_fresh_lock_with_its_helper_alive_says_crucible_is_updating(tmp_path: Path) -> None:
    lock = tmp_path / "update-lock.json"
    lock.write_text(json.dumps({"release": "3.5.4", "started": 1000, "pid": 4321}),
                    encoding="utf-8-sig")  # PowerShell writes a BOM
    found = updatenotes.updating(tmp_path, now=1060, alive=lambda pid: True)
    assert found is not None and found.release == "3.5.4"
    assert updatenotes.updating_words(found) == (
        "Crucible is updating to 3.5.4 and reopens by itself.")
    assert updatenotes.updating(tmp_path, now=1060, alive=lambda pid: False) is None
    assert updatenotes.updating(tmp_path, now=1000 + updatenotes.STALE_S + 1,
                                alive=lambda pid: True) is None


def test_the_mac_helper_s_lock_is_read_too(tmp_path: Path) -> None:
    (tmp_path / "update").mkdir()
    (tmp_path / "update" / "update-lock.json").write_text(
        '{"release": "3.6.0", "started": 50, "pid": 7}\n', encoding="utf-8")
    assert updatenotes.updating(tmp_path, now=60, alive=lambda pid: True).release == "3.6.0"
    assert updatenotes.updating(tmp_path / "nowhere", now=60) is None


def test_a_pressed_update_is_said_once_when_the_server_runs_it(tmp_path: Path) -> None:
    updatenotes.note_asked(tmp_path, "3.5.4", ["Faster loads"], now=100)
    assert updatenotes.take_updated(tmp_path, "3.5.3", now=200) is None  # not yet
    assert updatenotes.take_updated(tmp_path, "3.5.4", now=300) == ("3.5.4", ["Faster loads"])
    assert updatenotes.take_updated(tmp_path, "3.5.4", now=301) is None  # said once
    updatenotes.note_asked(tmp_path, "3.6.0", [], now=100)
    assert updatenotes.take_updated(tmp_path, "3.5.4", now=100 + updatenotes.ASKED_FOR_S + 1) is None
    assert not (tmp_path / updatenotes.ASKED_NAME).exists()  # an update that never came


def test_the_window_comes_forward_with_what_s_new_only_after_a_pressed_update(tmp_path: Path) -> None:
    from crucible.desktop_app.controller import Controller

    asked: list[Any] = []
    controller = Controller(None, None, lambda question: asked.append(question) or True,
                            run=lambda work: work(), choose=lambda *a: None)
    controller.app_home = tmp_path
    controller.docs["update"] = {"current": "3.5.4", "available": False}
    assert controller.check_updated() is False and asked == []  # nobody pressed anything
    updatenotes.note_asked(tmp_path, "3.5.5", ["The window says when it updated"])
    controller.docs["update"] = {"current": "3.5.4", "available": True, "latest": "3.5.5"}
    assert controller.check_updated() is False  # the same version: not read again
    controller.docs["update"] = {"current": "3.5.5", "available": False}
    assert controller.check_updated() is True
    assert asked[0].title == "Crucible is updated to 3.5.5"
    assert asked[0].bullets == ("The window says when it updated",) and asked[0].no == ""
    assert controller.update_available() is None  # the sidebar button is gone

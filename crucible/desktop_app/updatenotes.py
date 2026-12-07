"""What the window says around an update it asked for (CRU-46).

Owen, 2026-12-07, after the PC went 3.5.2 to 3.5.3 through Update now and he concluded "it
didnt update": nothing told him what had happened. So:

- **While an update runs**, the update helper keeps a lock file (crucible/updatehelper): on a
  PC `%LOCALAPPDATA%\\Crucible\\update-lock.json`, on a Mac `~/.crucible/update/update-lock.json`.
  A Crucible window opened meanwhile says "Crucible is updating to X and reopens by itself"
  instead of starting. A lock older than STALE_S, or whose helper has gone, is ignored.
- **When the person presses Update now**, the window notes the release and its plain-words
  changes (`asked`). The window that starts after the update reads that note once: when the
  server runs that release, it comes to the front and says "Crucible is updated to X" with
  what's new. Nothing is said, and nothing comes to the front, when nobody pressed anything.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOCK_NAME = "update-lock.json"
ASKED_NAME = "update-asked.json"
# An update that has not ended in this long did not end cleanly: the lock no longer counts.
STALE_S = 20 * 60
# A note of a pressed update that never arrived is dropped after this long.
ASKED_FOR_S = 2 * 3600


@dataclass(frozen=True)
class Updating:
    release: str
    started: float


def lock_paths(home: Path) -> tuple[Path, ...]:
    """Where an update's lock can be: the Windows helper's (the host's home) and the Mac
    helper's (the server's update folder under the same home)."""
    return (home / LOCK_NAME, home / "update" / LOCK_NAME)


def _alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return True  # no pid said: the age decides
    if sys.platform == "win32":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # type: ignore[attr-defined]
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def updating(home: Path, *, now: float | None = None, alive: Any = _alive) -> Updating | None:
    """The update running now, from its helper's lock; None when none is."""
    now = time.time() if now is None else now
    for path in lock_paths(home):
        try:
            found = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        started = found.get("started")
        if not isinstance(started, (int, float)) or now - started > STALE_S:
            continue
        if not alive(found.get("pid")):
            continue
        return Updating(str(found.get("release") or "a newer version"), float(started))
    return None


def updating_words(found: Updating) -> str:
    return f"Crucible is updating to {found.release} and reopens by itself."


def note_asked(home: Path, release: str, changes: list[str], *, now: float | None = None) -> None:
    """The person pressed Update now for `release`: kept for the window after the update."""
    try:
        home.mkdir(parents=True, exist_ok=True)
        (home / ASKED_NAME).write_text(json.dumps({
            "release": release, "changes": list(changes)[:6],
            "asked": time.time() if now is None else now,
        }), encoding="utf-8")
    except OSError:
        pass  # a courtesy: the update goes on without it


def take_updated(home: Path, current: str | None, *, now: float | None = None
                 ) -> tuple[str, list[str]] | None:
    """(release, changes) once, when the server runs the release the person asked for; the
    note is then gone. A note older than ASKED_FOR_S is dropped unsaid."""
    path = home / ASKED_NAME
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    now = time.time() if now is None else now
    release = str(found.get("release") or "")
    if current is not None and current.lstrip("v") == release.lstrip("v"):
        path.unlink(missing_ok=True)
        return release, [str(change) for change in found.get("changes") or []]
    if now - float(found.get("asked") or 0) > ASKED_FOR_S:
        path.unlink(missing_ok=True)
    return None


__all__ = ["ASKED_NAME", "LOCK_NAME", "Updating", "lock_paths", "note_asked", "take_updated",
           "updating", "updating_words"]

"""The GPU tracker (CRU-67): who is using this machine's GPU, why, since when, until when.

Advisory only. A mark blocks nothing, not Crucible's own jobs and not other programs; it is a
record any program can write and any program can release. Owen, 2026-12-09: "it isnt a hard
limit ... its just a method of keeping track of who's using what and when."

- A mark may name a `pid` (and which side of the machine it lives on, `pid_space`). A sweep
  every `[gpu] check_s` seconds (default 30) releases the marks whose process is gone. A mark
  with no pid, or one this server cannot look at, ends at its `until` (shown as stale, never
  removed by itself) or by a manual release.
- Waiters join a FIFO. When the GPU is free (no marks, no running Crucible job, no claim, no
  update hold) the head of the line is told `gpu_free` and leaves the line. Nothing is reserved.
- Every change goes to the listeners (the websocket at /v1/gpu/events) and the whole picture is
  mirrored to `<home>/gpu.json` for anything that cannot call the API.

Windows pids on the PC: this server runs in WSL, and the only ways to ask Windows from there
whether a pid lives (tasklist.exe, powershell.exe) can put a console window on screen, which
stole focus from Owen's game (CRU-51). So the Windows host (crucible/host/gpuwatch.py), a
Windows process, checks "windows" marks natively and releases the dead ones through the
ordinary DELETE. With no host running they end by `until` or a manual release.
"""

from __future__ import annotations

import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from . import accelerator, clock
from .atomicjson import write_json
from .errors import ApiError

DEFAULT_CHECK_S = 30
MIRROR_NAME = "gpu.json"
PID_SPACES = ("windows", "wsl", "mac")
PROCESS_EXITED = "process exited"
MANUAL = "released by hand"


def native_space() -> str:
    """Which pid space this server's own process table is."""
    if sys.platform == "win32":
        return "windows"
    return "mac" if sys.platform == "darwin" else "wsl"


@dataclass
class Mark:
    id: str
    who: str
    why: str | None
    pid: int | None
    pid_space: str | None
    host_process: str | None
    since: datetime
    until: datetime | None
    expired_told: bool = False

    def watched(self, space: str) -> bool:
        return self.pid is not None and self.pid_space == space

    def liveness(self, space: str) -> str:
        if self.pid is None:
            return "not watched"
        if self.pid_space == space:
            return "watched"
        # A Windows pid seen from the WSL engine is the Windows host's to check.
        return "watched by the Windows host" if self.pid_space == "windows" else "not watched"

    def to_dict(self, space: str, now: datetime) -> dict[str, Any]:
        return {
            "id": self.id,
            "who": self.who,
            "why": self.why,
            "pid": self.pid,
            "pid_space": self.pid_space,
            "host_process": self.host_process,
            "since": self.since.isoformat(),
            "until": None if self.until is None else self.until.isoformat(),
            "stale": self.until is not None and now >= self.until,
            "liveness": self.liveness(space),
        }


@dataclass
class Waiter:
    id: str
    who: str
    why: str | None
    since: datetime = field(default_factory=clock.now)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "who": self.who, "why": self.why, "since": self.since.isoformat()}


class GpuMarks:
    def __init__(self, home: Path, *, space: str | None = None,
                 alive: Callable[[int], bool] = accelerator.process_alive) -> None:
        self._home = Path(home)
        self.space = space or native_space()
        self._alive = alive
        self._lock = threading.Lock()
        self._marks: dict[str, Mark] = {}
        self._waiters: list[Waiter] = []
        self._listeners: list[Callable[[str, dict[str, Any]], None]] = []
        self.crucible_use: Callable[[], dict[str, Any]] = lambda: {"busy": False}

    # -- reading ---------------------------------------------------------------------------

    def picture(self) -> dict[str, Any]:
        """The marks and the waiters; the route adds Crucible's own use."""
        now = clock.now()
        with self._lock:
            return {
                "marks": [m.to_dict(self.space, now) for m in self._marks.values()],
                "waiters": [w.to_dict() for w in self._waiters],
            }

    def body(self) -> dict[str, Any]:
        use = self.crucible_use()
        marks = self.picture()
        return {**marks, "crucible": use,
                "free": not marks["marks"] and not use.get("busy")}

    # -- marks -----------------------------------------------------------------------------

    def add(self, who: str, why: str | None, pid: int | None, pid_space: str | None,
            host_process: str | None, until: datetime | None) -> Mark:
        if pid is not None and pid_space is None:
            pid_space = self.space
        mark = Mark(uuid.uuid4().hex[:12], who, why, pid, pid_space, host_process,
                    clock.now(), until)
        with self._lock:
            self._marks[mark.id] = mark
        self._tell("mark_added", self.row(mark))
        return mark

    def update(self, mark_id: str, why: str | None, until: datetime | None) -> Mark:
        with self._lock:
            mark = self._marks.get(mark_id)
            if mark is None:
                raise _not_found(mark_id)
            if why is not None:
                mark.why = why
            if until is not None:
                mark.until, mark.expired_told = until, False
        self._tell("mark_updated", self.row(mark))
        return mark

    def release(self, mark_id: str, reason: str = MANUAL) -> Mark:
        with self._lock:
            mark = self._marks.pop(mark_id, None)
        if mark is None:
            raise _not_found(mark_id)
        self._tell("mark_released", {**self.row(mark), "reason": reason})
        return mark

    # -- the line --------------------------------------------------------------------------

    def join(self, who: str, why: str | None) -> Waiter:
        waiter = Waiter(uuid.uuid4().hex[:12], who, why)
        with self._lock:
            self._waiters.append(waiter)
        self._tell("waiter_added", waiter.to_dict())
        return waiter

    def leave(self, waiter_id: str) -> Waiter:
        with self._lock:
            found = next((w for w in self._waiters if w.id == waiter_id), None)
            if found is None:
                raise ApiError(404, "waiter_not_found", f"nobody in the line has id {waiter_id!r}")
            self._waiters.remove(found)
        self._tell("waiter_removed", found.to_dict())
        return found

    # -- the sweep -------------------------------------------------------------------------

    def sweep(self) -> None:
        """Release marks whose process is gone, say which ones ran past their `until`, tell
        the head of the line when the GPU is free, and refresh the mirror file."""
        now = clock.now()
        with self._lock:
            marks = list(self._marks.values())
        for mark in marks:
            if mark.watched(self.space) and not self._alive(mark.pid):
                try:
                    self.release(mark.id, PROCESS_EXITED)
                except ApiError:
                    pass  # released by hand while we looked
            elif mark.until is not None and now >= mark.until and not mark.expired_told:
                mark.expired_told = True
                self._tell("mark_expired", self.row(mark))
        self._tell_if_free()
        self.write_mirror()

    def _tell_if_free(self) -> None:
        use = self.crucible_use()
        with self._lock:
            if self._marks or use.get("busy") or not self._waiters:
                return
            head = self._waiters.pop(0)
        self._tell("gpu_free", {"waiter": head.to_dict()})

    # -- telling ---------------------------------------------------------------------------

    def listen(self, listener: Callable[[str, dict[str, Any]], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(listener)

        def stop() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return stop

    def row(self, mark: Mark) -> dict[str, Any]:
        return mark.to_dict(self.space, clock.now())

    def _tell(self, event: str, data: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event, data)
            except Exception:  # one dead socket must not stop the rest
                pass
        self.write_mirror()

    def write_mirror(self) -> None:
        """`<home>/gpu.json`: the same picture as GET /v1/gpu, for anything that cannot call
        the API. Never raises: the tracker must not fail because a disk write did."""
        try:
            write_json(self._home / MIRROR_NAME, {**self.body(), "at": clock.utcnow()})
        except Exception:
            pass


def _not_found(mark_id: str) -> ApiError:
    return ApiError(404, "mark_not_found",
                    f"no GPU mark {mark_id!r}: it was released, or its process exited",
                    {"mark_id": mark_id})


def parse_until(value: str | None) -> datetime | None:
    """An ISO time (a naive one is read as UTC)."""
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ApiError(400, "invalid_until",
                       f"`until` is an ISO 8601 time like 2026-12-09T18:30:00Z, not {value!r}"
                       ) from None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=clock.now().tzinfo)


__all__ = ["DEFAULT_CHECK_S", "GpuMarks", "MANUAL", "PID_SPACES", "PROCESS_EXITED",
           "native_space", "parse_until"]

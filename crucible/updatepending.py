"""An update that waits for the work to finish (CRU-45).

Owen, 2026-12-07, after Update now was refused because a measure job was running: "we dont
want it to force quit to update and kill jobs. maybe we can queue the update to start after
the last job finishes?"

`POST /v1/update/install` with `{"when": "idle"}` on a working server records the update as
pending and answers at once. From that moment the updating hold stands (crucible/updating.py):
every door that creates work refuses a retryable `503 server_updating`, so a steady stream of
calls cannot put the update off forever. The work already admitted (the running job, the
queue, a chat in flight) finishes as it would have. When nothing is working, the install
starts by itself, exactly as Update now starts it on an idle server. A cancel lets the hold
go, and the server takes work again as before. Nothing here ever stops or cancels a job.

The update log (updatekit's, in the update state dir) says `waiting` with what it waited
for, then `waited` with how long, before the install's own entries; or `waiting_cancelled`.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

# How often the waiting update asks whether the work is done, and renews its hold so the
# hold never lapses while it waits (a hold lasts at most updating.MAX_HOLD_S).
POLL_S = 2.0


@dataclass
class Pending:
    release: str | None
    by: str | None
    since: str
    started: float
    waiting_for: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        target = "the newest release" if not self.release else self.release
        return {
            "release": self.release,
            "by": self.by,
            "since": self.since,
            "waiting_for": list(self.waiting_for),
            "words": f"updates to {target} when the current work finishes",
        }


class PendingUpdate:
    """At most one update waiting for the work to end, watched on its own thread."""

    def __init__(
        self, *, working: Callable[[], list[str]], hold: Callable[[], None],
        release_hold: Callable[[], None], install: Callable[[], Any],
        log: Callable[..., None], poll_s: float = POLL_S,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._working = working
        self._hold = hold
        self._release_hold = release_hold
        self._install = install
        self._log = log
        self._poll_s = poll_s
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._pending: Pending | None = None
        self._cancel = threading.Event()
        self.last_error: str | None = None

    def current(self) -> dict[str, Any] | None:
        with self._lock:
            return None if self._pending is None else self._pending.to_dict()

    def wait_then_install(self, release: str | None, by: str | None,
                          busy: list[str]) -> dict[str, Any]:
        """Record the update as pending (the caller has taken the hold) and watch for the
        work to end. A second ask while one waits answers with the one already waiting."""
        with self._lock:
            if self._pending is not None:
                return self._pending.to_dict()
            self._pending = Pending(
                release=release, by=by,
                since=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                started=self._monotonic(), waiting_for=list(busy),
            )
            self._cancel = threading.Event()
            cancel = self._cancel
            found = self._pending.to_dict()
        self.last_error = None
        self._log("waiting", release=release, working=busy, by=by)
        threading.Thread(target=self._watch, args=(cancel,), name="crucible-update-pending",
                         daemon=True).start()
        return found

    def cancel(self) -> dict[str, Any] | None:
        """Let the waiting update go: the hold ends and work is taken again. None when no
        update was waiting."""
        with self._lock:
            was, self._pending = self._pending, None
            self._cancel.set()
        if was is None:
            return None
        self._release_hold()
        self._log("waiting_cancelled", release=was.release,
                  waited_s=round(self._monotonic() - was.started, 1))
        return was.to_dict()

    def _watch(self, cancel: threading.Event) -> None:
        while not cancel.is_set():
            busy = self._working()
            with self._lock:
                if cancel.is_set() or self._pending is None:
                    return
                if busy:
                    self._pending.waiting_for = list(busy)
            if busy:
                self._hold()
                cancel.wait(self._poll_s)
                continue
            with self._lock:
                if cancel.is_set() or self._pending is None:
                    return
                was, self._pending = self._pending, None
            self._log("waited", release=was.release,
                      waited_s=round(self._monotonic() - was.started, 1))
            try:
                self._install()
            except Exception as exc:  # said in GET /v1/update; the server takes work again
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._release_hold()
                self._log("failed", release=was.release, error=self.last_error)
            return


__all__ = ["POLL_S", "Pending", "PendingUpdate"]

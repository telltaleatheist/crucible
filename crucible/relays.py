"""The requests Crucible itself has open to a local engine, so that stopping the engine can end
them.

2026-12-06 (CRU-21, found live on owens-pc): a measuring run's guard ended a vLLM engine while
the run's own chat was in flight to it. The engine's API server shut down, but uvicorn's
graceful shutdown waits for every open connection to close, and the one it waited on was
Crucible's own relay of that chat (a local engine has no read timeout, because it may read a
long prompt before its first byte). Crucible waited on the engine for the answer, the engine
on Crucible to hang up, for ten minutes, until the service was restarted. So whatever stops a
local engine (an unload, an eviction, a guard) first aborts the relays it has open to it, and
their callers get `engine_stopped`, not a wait.

A relay registers where it opens (`open`, with the engine's base URL and how to abort it from
any thread) and closes the handle when it ends. The server's event loop owns the requests;
`abort` may be called from a job's thread.
"""
from __future__ import annotations

import asyncio
import threading
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit


class Handle:
    def __init__(self, relays: "Relays", prefix: str, abort: Callable[[], None]) -> None:
        self._relays = relays
        self.prefix = prefix
        self._abort = abort
        self.reason: str | None = None

    def close(self) -> None:
        self._relays._forget(self)

    def abort(self, reason: str) -> None:
        self.reason = reason
        self._abort()


class Relays:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: list[Handle] = []

    def open(self, prefix: str, abort: Callable[[], None]) -> Handle:
        handle = Handle(self, prefix, abort)
        with self._lock:
            self._open.append(handle)
        return handle

    def _forget(self, handle: Handle) -> None:
        with self._lock:
            if handle in self._open:
                self._open.remove(handle)

    def abort(self, prefix: str, reason: str) -> int:
        """Abort every relay open to an engine at `prefix`; how many."""
        with self._lock:
            held = [h for h in self._open if _same_engine(h.prefix, prefix)]
        for handle in held:
            handle.abort(reason)
        return len(held)

    def count(self, prefix: str = "") -> int:
        with self._lock:
            return sum(1 for h in self._open if not prefix or _same_engine(h.prefix, prefix))


def _same_engine(a: str, b: str) -> bool:
    """Whether two URLs name the same engine: same scheme, host and port. Not a string
    prefix, which would take port 3967 for port 39673."""
    ua, ub = urlsplit(a), urlsplit(b)
    return (ua.scheme, ua.hostname, ua.port) == (ub.scheme, ub.hostname, ub.port)


RELAYS = Relays()


def engine_stopped_message(model_id: str, reason: str) -> str:
    return (
        f"the engine serving {model_id!r} was stopped while this request was in flight "
        f"({reason}); send it again once a model is loaded"
    )


async def abortable(url: str, work: Awaitable[Any], relays: Relays | None = None) -> Any:
    """Await `work` (a request to the engine at `url`) so that stopping that engine
    cancels it. Raises `asyncio.CancelledError` as cancelled by the caller does; an abort
    by the engine's stop raises `EngineStopped`."""
    relays = RELAYS if relays is None else relays
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(work)
    handle = relays.open(url, lambda: loop.call_soon_threadsafe(task.cancel))
    try:
        return await task
    except asyncio.CancelledError:
        if handle.reason is not None and not _caller_cancelled():
            raise EngineStopped(handle.reason) from None
        raise
    finally:
        handle.close()


def _caller_cancelled() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


class EngineStopped(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason

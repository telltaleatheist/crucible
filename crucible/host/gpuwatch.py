"""The Windows host's half of the GPU tracker's liveness (CRU-67).

The engine runs in WSL and cannot ask Windows whether a pid lives without tasklist.exe or
powershell.exe, which can put a console on screen (CRU-51). This host is a Windows process, so
it asks natively (accelerator.process_alive, ctypes, no console) and releases the engine's
marks whose `pid_space` is "windows" and whose process is gone. Marks of the other spaces are
the engine's own to watch.
"""
from __future__ import annotations

import threading
from typing import Any, Callable

from ..accelerator import process_alive
from ..controller_client import request
from ..platform.paths import engine_url

CHECK_S = 30.0
EXITED = "process exited"


def sweep(token: str, *, alive: Callable[[int], bool] = process_alive) -> list[str]:
    """Release the dead Windows marks on the engine; the ids released."""
    marks: list[dict[str, Any]] = request(engine_url("/v1/gpu"), token=token).get("marks", [])
    gone = [m["id"] for m in marks
            if m.get("pid_space") == "windows" and m.get("pid") and not alive(int(m["pid"]))]
    for mark_id in gone:
        request(engine_url(f"/v1/gpu/marks/{mark_id}?reason=process%20exited"),
                token=token, method="DELETE")
    return gone


def watch(stop: threading.Event, token: Callable[[], str | None], note: Callable[[str], None],
          every: float = CHECK_S) -> None:
    """Sweep every `every` seconds until `stop`. A failure (the engine is down or starting)
    is skipped; the next round tries again."""
    while not stop.wait(every):
        found = token()
        if not found:
            continue
        try:
            released = sweep(found)
        except Exception:
            continue
        if released:
            note(f"gpu: released marks whose Windows process exited: {', '.join(released)}")

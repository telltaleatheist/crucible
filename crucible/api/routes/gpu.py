"""`/v1/gpu`: the advisory GPU tracker (CRU-67; crucible/gpumarks.py has the why).

A mark blocks nothing. It says who is using the GPU, why, since when and until when, beside
Crucible's own use (resident model, claim, update hold, running jobs). `GET /v1/gpu/events`
is a websocket that pushes the changes and `gpu_free` to whoever is waiting.
"""

from __future__ import annotations

import asyncio
import secrets
from typing import Any, Literal

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field

from ...config import AUTH_NONE
from ...gpumarks import MANUAL, parse_until
from ..context import AppContext, Routers
from .activity import _resident_brief


class MarkCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    who: str = Field(min_length=1, max_length=200)
    """Who is using the GPU: a program or agent name a person can read."""
    why: str | None = Field(default=None, max_length=500)
    """What for, in a few words."""
    pid: int | None = Field(default=None, gt=0)
    """The process to watch. When it is gone the mark is released ("process exited"). Leave it
    out and the mark ends by `until` or by being released."""
    pid_space: Literal["windows", "wsl", "mac"] | None = None
    """Whose process table `pid` is from. Defaults to this server's own (`wsl` on Linux, `mac`
    on macOS). A pid from another space is recorded but not watched."""
    host_process: str | None = Field(default=None, max_length=200)
    """The process's name, for people (for instance `python.exe`)."""
    until: str | None = None
    """When the user expects to be done, ISO 8601. Past it the mark shows as `stale`; it is not
    removed."""


class MarkUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    why: str | None = Field(default=None, max_length=500)
    """A new reason."""
    until: str | None = None
    """A new expected end, ISO 8601."""


class WaiterCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    who: str = Field(min_length=1, max_length=200)
    """Who is waiting for the GPU."""
    why: str | None = Field(default=None, max_length=500)
    """What for."""


def crucible_use(ctx: AppContext) -> dict[str, Any]:
    """What Crucible itself is doing with the GPU. `busy` is what holds back `gpu_free`: a
    running job, a claim or an update hold. A model left resident is shown but is idle."""
    residency = ctx.residency
    holding = ctx.updating.current()
    running = [{"job_id": job.id, "type": job.type, "model": job.model, "client": job.client}
               for job in ctx.store.running_jobs()]
    claim = residency.claimed_by
    return {
        "resident": _resident_brief(residency.resident),
        "claim": None if claim is None else {"held_by": claim},
        "updating": None if holding is None else holding.to_dict(),
        "running": running,
        "busy": bool(running or claim or holding),
    }


def _token_ok(ctx: AppContext, socket: WebSocket) -> bool:
    if ctx.config.auth == AUTH_NONE:
        return True
    header = socket.headers.get("authorization", "")
    presented = header.partition(" ")[2].strip() or socket.query_params.get("token", "")
    return bool(presented) and secrets.compare_digest(presented, ctx.config.token)


def register(routers: Routers, ctx: AppContext) -> None:
    private, gpu = routers.private, ctx.gpu
    gpu.crucible_use = lambda: crucible_use(ctx)

    @private.get("/gpu")
    async def gpu_state() -> dict[str, Any]:
        """Who is using this machine's GPU: `marks` (anyone's, advisory), `crucible` (its
        resident model, claim, update hold and running jobs), `waiters` (the FIFO told when
        it frees), and `free`: no marks and Crucible not busy. Nothing here blocks anything."""
        return await asyncio.to_thread(gpu.body)

    @private.post("/gpu/marks", status_code=201)
    async def add_mark(body: MarkCreate) -> dict[str, Any]:
        """Mark the GPU as in use and say who you are. Advisory: it blocks no one. Answers
        `{id, mark}`; keep the id to release or refresh it."""
        mark = gpu.add(body.who, body.why, body.pid, body.pid_space, body.host_process,
                       parse_until(body.until))
        return {"id": mark.id, "mark": gpu.row(mark)}

    @private.put("/gpu/marks/{mark_id}")
    async def update_mark(mark_id: str, body: MarkUpdate) -> dict[str, Any]:
        """Refresh a mark's `until` or `why`."""
        mark = gpu.update(mark_id, body.why, parse_until(body.until))
        return {"id": mark.id, "mark": gpu.row(mark)}

    @private.delete("/gpu/marks/{mark_id}")
    async def release_mark(mark_id: str, reason: str = MANUAL) -> dict[str, Any]:
        """Release a mark. Anyone may release any mark, whoever set it. `reason` is what the
        `mark_released` event says (default "released by hand"; the Windows host sends
        "process exited")."""
        mark = gpu.release(mark_id, reason[:100])
        return {"released": gpu.row(mark)}

    @private.post("/gpu/waiters", status_code=201)
    async def join_line(body: WaiterCreate) -> dict[str, Any]:
        """Join the FIFO. When the GPU is free the head of the line gets a `gpu_free` event on
        /v1/gpu/events naming it, and leaves the line. It reserves nothing."""
        waiter = gpu.join(body.who, body.why)
        return {"id": waiter.id, "waiter": waiter.to_dict()}

    @private.delete("/gpu/waiters/{waiter_id}")
    async def leave_line(waiter_id: str) -> dict[str, Any]:
        """Leave the line."""
        return {"left": gpu.leave(waiter_id).to_dict()}

    @routers.public.websocket("/gpu/events")
    async def gpu_events(socket: WebSocket) -> None:
        """Websocket: `{"event": "snapshot", "data": <GET /v1/gpu>}` first, then
        `{"event", "data"}` for `mark_added`, `mark_updated`, `mark_released` (with
        `reason`), `mark_expired`, `waiter_added`, `waiter_removed` and `gpu_free`
        (`data.waiter` is who is told). Send the bearer token as `Authorization: Bearer` or
        `?token=`."""
        if not _token_ok(ctx, socket):
            await socket.close(code=4401)
            return
        await socket.accept()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        stop = gpu.listen(lambda event, data: loop.call_soon_threadsafe(
            queue.put_nowait, {"event": event, "data": data}))
        try:
            await socket.send_json({"event": "snapshot", "data": await asyncio.to_thread(gpu.body)})
            while True:
                await socket.send_json(await queue.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            stop()

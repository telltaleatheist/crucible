from __future__ import annotations

import asyncio
import time
from typing import Any

from ... import VERSION, accelerator, clock
from ...backend import CUDA_LINUX
from ...errors import ApiError
from ...jobs.queue import JobStore
from ...protocol import API_VERSION
from ..context import AppContext, Routers
from ..proxy import chat_limit_of
from ..responses import Activity


def _activity_row(store: JobStore, job: Any) -> dict[str, Any]:
    line = store.line
    waiting = None if line is None else line.get(job.id)
    if waiting is not None and (waiting.is_call or waiting.is_session):
        return _call_row(waiting)
    row = _lane_row(store, job)
    if waiting is not None:
        row["waited_s"] = waiting.waited_s(clock.now())
        row["max_wait_s"] = waiting.max_wait_s
        row["waiting_for"] = waiting.waiting_for()
    return row


def _call_row(waiting: Any) -> dict[str, Any]:
    call = waiting.job
    return {
        "job_id": call.id,
        "type": call.type,
        "model": call.model,
        "status": call.status,
        "position": waiting.position,
        "progress": 0.0,
        "message": None,
        "created": waiting.submitted.isoformat(),
        "started": None,
        "client": call.client,
        "waited_s": waiting.waited_s(clock.now()),
        "max_wait_s": waiting.max_wait_s,
        "kind": waiting.kind,
        "waiting_for": waiting.waiting_for(),
    }


def _lane_row(store: JobStore, job: Any) -> dict[str, Any]:
    # A running job whose client cancelled it (a closed session, a DELETE) is the
    # server's to finish stopping, not the client's: the PC showed a cancelled load as
    # "for foundry@owens-pc" for 3 minutes after Foundry had let go (2026-10-03).
    cancelling = bool(job.cancel_requested) and job.status == "running"
    return {
        "job_id": job.id,
        "type": job.type,
        "model": job.model,
        "status": job.status,
        "position": store.position(job),
        "progress": job.progress,
        "message": (
            f"cancelled by {job.client or 'its client'}; Crucible is stopping it"
            if cancelling else job.message
        ),
        "created": job.created,
        "started": job.started,
        "client": job.client,
        "cancelling": cancelling,
    }


def _unattributed(state: Any, allowance: int) -> int | None:
    if state.backend != CUDA_LINUX:
        return None
    return accelerator.unattributed_bytes(state, allowance)


def _resident_brief(resident: Any) -> dict[str, Any] | None:
    if resident is None:
        return None
    return {
        "kind": resident.kind,
        "id": resident.id,
        "since": resident.loaded_at,
        "memory_bytes_estimate": resident.memory_bytes_estimate,
    }


def _holder_rows(state: Any, owned: Any) -> list[dict[str, Any]]:
    return [
        {
            "pid": holder.pid,
            "name": holder.name,
            "bytes": holder.used_bytes,
            "owned_by_crucible": holder.pid in owned,
        }
        for holder in state.compute_apps
    ]


def _accelerator_body(ctx: AppContext, state: Any) -> dict[str, Any]:
    config, backend = ctx.config, ctx.backend
    return {
        "backend": state.backend,
        "gpu": {
            "vendor": backend.gpu.vendor,
            "name": backend.gpu.name,
            "total_bytes": state.total_bytes,
        },
        "free_bytes": state.free_bytes,
        "used_bytes": state.used_bytes,
        "desktop_allowance_bytes": config.desktop_allowance_bytes,
        "unattributed_bytes": _unattributed(state, config.desktop_allowance_bytes),
        "resident": _resident_brief(ctx.residency.resident),
        "holders": _holder_rows(state, ctx.residency.owned_pids()),
        "detail": state.detail,
    }


def _accelerator_state_handler(ctx: AppContext):
    async def accelerator_state() -> dict[str, Any]:
        """What is on the card right now and which holders are Crucible's own processes.
        Reports only; it never evicts anything.
        """
        try:
            state = await asyncio.to_thread(
                accelerator.read_state, ctx.backend.kind, ctx.config.desktop_allowance_bytes
            )
        except accelerator.ProbeError as exc:
            raise ApiError(
                503,
                "accelerator_unreadable",
                f"this server cannot read its accelerator: {exc}",
            ) from None
        return _accelerator_body(ctx, state)

    return accelerator_state


def _server_section(ctx: AppContext) -> dict[str, Any]:
    return {
        "name": ctx.config.name,
        "version": VERSION,
        "api_version": API_VERSION,
        "backend": ctx.backend.kind,
        "uptime_s": round(time.monotonic() - ctx.started_at, 3),
    }


def _resident_section(ctx: AppContext) -> dict[str, Any] | None:
    residency = ctx.residency
    resident = residency.resident
    if resident is None:
        return None
    held = ctx.settlement.held_by()
    unclaimed = ctx.settlement.unheld_since()
    return {
        **_resident_brief(resident),
        "engine_exit_code": residency.engine_exit_code,
        "reference": getattr(resident, "reference", None),
        "held_by": (None if held is None else held.to_dict()),
        "unclaimed_since": (None if unclaimed is None else unclaimed.isoformat()),
    }


def _streaming_section(ctx: AppContext) -> dict[str, Any] | None:
    session = ctx.streams.session
    if session is None:
        return None
    owner = ctx.sessions.of_stream_session(session.id)
    return {
        "session_id": session.id,
        "voice": session.voice,
        "language": session.language,
        "narrator_engine": session.narrator_engine,
        "since": session.opened_at,
        "client": session.client,
        "queue_session_id": None if owner is None else owner.id,
        # CRU-90: Drama 3's history and anchors (values, sources, anchors used); null otherwise.
        "render_options": session.render_options,
        "progress": None,
        **session.progress_report(),
    }


def _chat_section(ctx: AppContext) -> dict[str, Any]:
    inflight = ctx.inflight
    chat_limit, chat_limit_basis = chat_limit_of(ctx.residency)
    return {
        "in_flight": len(inflight),
        "max_in_flight": chat_limit,
        "max_in_flight_basis": chat_limit_basis,
        "rows": inflight.rows(),
    }


def _slots_section(ctx: AppContext) -> dict[str, Any]:
    store = ctx.store
    running = store.running
    return {
        "accelerated": {
            "busy": 0 if running is None else 1,
            "of": 1,
            "queue_depth": store.queue_depth,
            "accepts_work": (
                running is None
                and ctx.residency.claimed_by is None
                and len(ctx.line) == 0
                and ctx.sessions.current() is None
            ),
        },
        # CRU-48: one RVC or ASR job beside the lane's, when its measured peak fits and the
        # GPU is not pinned (crucible/jobs/sidelane.py); `on` follows `[jobs] side_lane`.
        "side": {
            "busy": 0 if store.side_running is None else 1,
            "of": 1,
            "on": bool(getattr(ctx.config, "side_lane", False)),
        },
    }


def _budget_section(ctx: AppContext) -> dict[str, Any]:
    """What is on the card and what it is counted at (CRU-48): the resident model at what
    unloading it gives back (its measured load or its estimate), each running job at its peak
    measured here (null where none is), one per-process allowance for each job beside the
    lane's, and the room the card has for all of it (its size less the desktop's share).
    The arithmetic the side lane places by; no probe, so it costs nothing to read."""
    from ... import measurejobs
    from ...jobs.sidelane import SIDE_TYPES

    home, kind = ctx.config.home, ctx.backend.kind
    store, residency = ctx.store, ctx.residency
    total = int(ctx.backend.gpu.vram_bytes)
    desktop = int(getattr(ctx.config, "desktop_allowance_bytes", 0) or 0)
    allowance = measurejobs.read_allowance(home, kind)
    items: list[dict[str, Any]] = []
    resident = residency.resident
    if resident is not None:
        items.append({"what": "resident", "kind": resident.kind, "id": resident.id,
                      "bytes": residency.reclaimable_bytes() or None})
    side = store.side_running
    for job in store.running_jobs():
        peak = None
        if job.type in SIDE_TYPES and job.model is not None:
            found = measurejobs.read(home, job.type, job.model, kind)
            peak = None if found is None else found.get("total_bytes")
        items.append({"what": "job", "lane": "side" if job is side else "lane",
                      "job_id": job.id, "type": job.type, "id": job.model,
                      "bytes": peak})
    if side is not None and allowance is not None:
        items.append({"what": "allowance", "id": "one more process on the GPU",
                      "bytes": allowance})
    counted = sum(int(item["bytes"] or 0) for item in items)
    return {
        "total_bytes": total,
        "desktop_bytes": desktop,
        "room_bytes": max(0, total - desktop),
        "counted_bytes": counted,
        "allowance_bytes": allowance,
        "unknown": [item["id"] for item in items if item["bytes"] is None],
        "items": items,
    }


def _updating_section(ctx: AppContext) -> dict[str, Any] | None:
    holding = ctx.updating.current()
    return None if holding is None else holding.to_dict()


def activity_body(ctx: AppContext) -> dict[str, Any]:
    residency = ctx.residency
    store = ctx.store
    queued = store.queued(calls=True)
    queue_session = ctx.sessions.current()
    from ... import orphans

    left = orphans.find()
    return {
        **({"orphans": left} if left else {}),
        "server": _server_section(ctx),
        "resident": _resident_section(ctx),
        "stopping": (
            None if residency.stopping is None else residency.stopping.to_dict()
        ),
        "warming": residency.warming,
        "claim": (
            None if residency.claimed_by is None else {"held_by": residency.claimed_by}
        ),
        "streaming": _streaming_section(ctx),
        "chat": _chat_section(ctx),
        "settings": {"writes": ctx.settings_history.rows()},
        "catalog": {"removals": ctx.removals.rows()},
        "session": (
            None if queue_session is None else ctx.sessions.state(queue_session)
        ),
        "slots": _slots_section(ctx),
        "budget": _budget_section(ctx),
        "updating": _updating_section(ctx),
        "gpu_marks": ctx.gpu.picture()["marks"],
        "running": [_activity_row(store, job) for job in store.running_jobs()],
        "queued": [_activity_row(store, job) for job in queued],
    }


async def _accelerator_probe(ctx: AppContext) -> dict[str, Any]:
    allowance = ctx.config.desktop_allowance_bytes
    try:
        state = await asyncio.to_thread(accelerator.read_state, ctx.backend.kind, allowance)
    except accelerator.ProbeError as exc:
        return {"error": f"{exc}"}
    return {
        "total_bytes": state.total_bytes,
        "free_bytes": state.free_bytes,
        "used_bytes": state.used_bytes,
        "unattributed_bytes": _unattributed(state, allowance),
    }


def _activity_handler(ctx: AppContext):
    async def activity(accelerator_probe: bool = False) -> dict[str, Any]:
        """What this server is doing and how far along, in one read with no job id. A
        display and a preflight, never admission; `?accelerator_probe=true` adds a live
        card probe.
        """
        body = activity_body(ctx)
        if accelerator_probe:
            body["accelerator"] = await _accelerator_probe(ctx)
        return body

    return activity


def register(routers: Routers, ctx: AppContext) -> None:
    private = routers.private
    private.get("/accelerator")(_accelerator_state_handler(ctx))
    private.get("/activity", response_model=Activity, response_model_exclude_unset=True)(
        _activity_handler(ctx)
    )

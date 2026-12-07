"""GET /v1/update and POST /v1/update/check: whether a newer Crucible is out (CRU-37)."""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import Request

import updatekit

from ... import selfupdate, updatepending
from ...errors import ApiError
from ...updating import MAX_HOLD_S
from ..caller import client_agent
from ..context import AppContext, Routers
from .updating import _working_refusal, working


def _pending(ctx: AppContext) -> updatepending.PendingUpdate:
    """The update waiting for the work to end (CRU-45), made on first use."""
    found = getattr(ctx.app.state, "pending_update", None)
    if found is None:
        state = ctx.app.state.selfupdate

        def hold() -> None:
            current = ctx.updating.current()
            ctx.updating.begin(seconds=MAX_HOLD_S,
                               release=None if current is None else current.release,
                               by=None if current is None else current.by)

        found = updatepending.PendingUpdate(
            working=lambda: working(ctx), hold=hold, release_hold=ctx.updating.end,
            install=lambda: selfupdate.start_install(state),
            log=lambda event, **facts: updatekit.install.append_log(
                state.state_dir, event, **facts),
        )
        ctx.app.state.pending_update = found
    return found


async def _when(request: Request) -> str:
    """`when` from the body: `now` (the default, and an empty body) or `idle`."""
    raw = await request.body()
    if not raw.strip():
        return "now"
    try:
        body = await request.json()
    except ValueError:
        raise ApiError(400, "invalid_request", "the body is JSON: {\"when\": \"idle\"}") from None
    if not isinstance(body, dict) or set(body) - {"when"}:
        raise ApiError(400, "invalid_request", "the body takes only `when`")
    when = body.get("when", "now")
    if when not in ("now", "idle"):
        raise ApiError(400, "invalid_request",
                       f"`when` is \"now\" or \"idle\", not {when!r}")
    return str(when)


def register(routers: Routers, ctx: AppContext) -> None:
    private = routers.private

    @private.get("/update")
    async def update_state() -> dict[str, Any]:
        """Whether a newer Crucible release is out for this machine: `current`, `latest`,
        `available`, `notes` (each newer release's `version`, `notes` and `page`, newest
        first), `checked_at`, `error` (why the last check failed, kept until one succeeds) and
        `checkout` (a server running from a git checkout offers no update), and `skipped`
        (the newest release passed over, and why). Checked at start and whenever asked (POST
        /v1/update/check), never on a timer, from the apps catalog (docs/catalog.md);
        nothing that names the machine is sent. Nothing installs by itself."""
        found = ctx.app.state.selfupdate.snapshot()
        pending = _pending(ctx)
        found["pending"] = pending.current()
        found["pending_error"] = pending.last_error
        install = found.get("install") or {}
        if (install.get("event") in ("failed", "refused") and found["pending"] is None
                and ctx.updating.current() is not None):
            # A failed update lets the server take work again at once, not when the hold
            # lapses (CRU-38).
            ctx.updating.end()
        return found

    @private.post("/update/check")
    async def update_check() -> dict[str, Any]:
        """Check for a newer Crucible now (the operator page's "Check for updates") and
        answer as GET /v1/update does."""
        return await asyncio.to_thread(ctx.app.state.selfupdate.check_now)


    @private.post("/update/install", status_code=202)
    async def update_install(request: Request) -> dict[str, Any]:
        """Update this machine to the newest release (CRU-38: the "Update now" button), if
        nothing is working. The updating hold is taken first, so nothing is admitted while
        it starts; a working server lets it go and refuses `409 server_working`, naming the
        work. The release's own installer is downloaded, checked against the release's
        SHA256SUMS, and started detached: on a PC the Windows install, which also updates
        WSL; on a Mac install.sh. Both restart Crucible through its service. Answers `202`;
        GET /v1/update's `install` follows it (`starting`, `started`, `finished`, `failed`
        with why), and the server that comes back says its new `current`. Refused
        `409 no_update` when no newer release is known, `409 update_refused` when the
        download does not check out.

        With `{"when": "idle"}` a working server does not refuse (CRU-45): it records the
        update as pending and answers `202` with `pending` (GET /v1/update shows it, with
        what it is waiting for). The hold stands from that moment, so no new work is
        admitted (`503 server_updating`, retryable); the work already admitted finishes as
        it would have, and when nothing is working the install starts by itself. Nothing is
        ever stopped or cancelled for it. `DELETE /v1/update/install` cancels a pending
        update, and the server takes work again."""
        when = await _when(request)
        state = ctx.app.state.selfupdate
        latest = state.snapshot().get("latest")
        pending = _pending(ctx)
        if pending.current() is not None:
            return {"pending": pending.current()}
        by = client_agent(request)
        ctx.updating.begin(seconds=selfupdate.HOLD_S, release=latest, by=by)
        busy = working(ctx)
        if busy and when == "idle":
            if state.found is None or not state.found.available:
                ctx.updating.end()
                raise ApiError(409, "no_update",
                               "no newer release is known; check for updates first")
            ctx.updating.begin(seconds=MAX_HOLD_S, release=latest, by=by)
            return {"pending": pending.wait_then_install(latest, by, busy)}
        if busy:
            ctx.updating.end()
            refusal = _working_refusal(busy, "updated")
            refusal.message += '. Send {"when": "idle"} to update when it finishes instead'
            raise refusal
        try:
            return await asyncio.to_thread(selfupdate.start_install, state)
        except selfupdate.NothingToInstall as exc:
            ctx.updating.end()
            raise ApiError(409, "no_update", str(exc)) from None
        except updatekit.UpdateRefused as exc:
            ctx.updating.end()
            raise ApiError(409, "update_refused", str(exc)) from None

    @private.delete("/update/install")
    async def update_install_cancel() -> dict[str, Any]:
        """Cancel the update waiting for the work to finish (CRU-45): the hold ends and the
        server takes work again, as it was. `cancelled` is false when none was waiting."""
        was = _pending(ctx).cancel()
        return {"cancelled": was is not None, "pending": was}

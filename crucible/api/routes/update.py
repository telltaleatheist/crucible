"""GET /v1/update and POST /v1/update/check: whether a newer Crucible is out (CRU-37)."""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import Request

import updatekit

from ... import selfupdate
from ...errors import ApiError
from ..caller import client_agent
from ..context import AppContext, Routers
from .updating import _working_refusal, working


def register(routers: Routers, ctx: AppContext) -> None:
    private = routers.private

    @private.get("/update")
    async def update_state() -> dict[str, Any]:
        """Whether a newer Crucible release is out for this machine: `current`, `latest`,
        `available`, `notes` (each newer release's `version`, `notes` and `page`, newest
        first), `checked_at`, `error` (why the last check failed, kept until one succeeds) and
        `checkout` (a server running from a git checkout offers no update). Checked at
        start and every six hours, from the apps catalog (docs/catalog.md); nothing that
        names the machine is sent. Nothing installs by itself."""
        found = ctx.app.state.selfupdate.snapshot()
        install = found.get("install") or {}
        if install.get("event") in ("failed", "refused") and ctx.updating.current() is not None:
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
        download does not check out."""
        state = ctx.app.state.selfupdate
        latest = state.snapshot().get("latest")
        ctx.updating.begin(seconds=selfupdate.HOLD_S, release=latest, by=client_agent(request))
        busy = working(ctx)
        if busy:
            ctx.updating.end()
            raise _working_refusal(busy, "updated")
        try:
            return await asyncio.to_thread(selfupdate.start_install, state)
        except selfupdate.NothingToInstall as exc:
            ctx.updating.end()
            raise ApiError(409, "no_update", str(exc)) from None
        except updatekit.UpdateRefused as exc:
            ctx.updating.end()
            raise ApiError(409, "update_refused", str(exc)) from None

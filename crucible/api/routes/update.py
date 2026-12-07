"""GET /v1/update and POST /v1/update/check: whether a newer Crucible is out (CRU-37)."""
from __future__ import annotations

import asyncio
from typing import Any

from ..context import AppContext, Routers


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
        return ctx.app.state.selfupdate.snapshot()

    @private.post("/update/check")
    async def update_check() -> dict[str, Any]:
        """Check for a newer Crucible now (the operator page's "Check for updates") and
        answer as GET /v1/update does."""
        return await asyncio.to_thread(ctx.app.state.selfupdate.check_now)

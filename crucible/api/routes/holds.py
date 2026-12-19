"""Residency leases (POST /v1/holds): a client keeps a model on the card while it works, and the
model leaves when the client says so, stops renewing, or the user unloads it.

Owen, 2026-12-05: "itll sit on 22 gb until the user unloads it in crucible OR until that claude
window comes down. or until it finishes its task in bookforge. the goal is to never have a stray
model sitting in memory unless its intended by the user."
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field

from ...errors import ApiError
from ...jobs.tts.common import is_voice
from ...manifests import ManifestError, load_manifest
from ..caller import client_agent
from ..context import AppContext, Routers

DEFAULT_TTL_S = 180.0
MIN_TTL_S = 10.0
MAX_TTL_S = 3600.0


class HoldCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    model: str = Field(min_length=1)
    """The Crucible model id, or voice id (GET /v1/voices), to keep on the card. It need not
    be resident yet: the lease holds it whenever it is."""
    client: str | None = Field(default=None, max_length=200)
    """Who holds it, as shown in /v1/activity and in why the card is held; defaults to the
    caller's client name."""
    ttl_s: float = Field(default=DEFAULT_TTL_S, ge=MIN_TTL_S, le=MAX_TTL_S)
    """Seconds the lease lives without a renewal (10 to 3600, default 180). Renew well inside
    it (the launchers renew every 60 s); a client that dies stops renewing, and the lease
    lapses."""


def _not_found(hold_id: str) -> ApiError:
    return ApiError(
        404,
        "hold_not_found",
        f"no live lease {hold_id!r}: it was released, it lapsed (not renewed within its "
        "ttl_s), or an unload-model or unload-voice job for its model ended it. Open a new one with POST "
        "/v1/holds if the model is still wanted",
        {"hold_id": hold_id},
    )


def register(routers: Routers, ctx: AppContext) -> None:
    private = routers.private

    async def settle(trigger: str) -> None:
        await asyncio.to_thread(ctx.settlement.settle_quietly, trigger)

    @private.post("/holds", status_code=201)
    async def open_hold(request: Request, body: HoldCreate) -> dict[str, Any]:
        """Open a lease on a model's or a TTS voice's residency. While any live lease names
        the resident model or voice, the card is not cleared for it after its calls or jobs
        (a voice stays loaded between back-to-back `tts` jobs), as it otherwise is; it still
        gives way at once to anything else waiting for the card or memory (a job, a chat or
        a queue session for another model). The lease ends when released (DELETE), when it
        is not renewed (POST /v1/holds/{hold_id}) within `ttl_s`, or when an unload-model
        (unload-voice, for a voice) job for it is submitted, which is the way down a user's
        "unload" button uses: POST /v1/jobs {"type": "unload-model", "model": "<id>"}. When
        the last lease ends and nothing else holds the card, it is unloaded."""
        try:
            load_manifest(body.model)
        except ManifestError:
            if not is_voice(body.model):
                raise ApiError(
                    404, "unknown_model",
                    f"{body.model!r} is not a model or voice this server knows",
                    {"model": body.model},
                ) from None
        lease = ctx.settlement.open_lease(
            body.model, body.client or client_agent(request), body.ttl_s
        )
        return lease.to_dict()

    @private.post("/holds/{hold_id}")
    async def renew_hold(hold_id: str) -> dict[str, Any]:
        """Renew a lease for another `ttl_s`. A lease that already ended answers 404
        `hold_not_found`; open a new one."""
        lease = ctx.settlement.renew_lease(hold_id)
        if lease is None:
            raise _not_found(hold_id)
        return lease.to_dict()

    @private.delete("/holds/{hold_id}")
    async def release_hold(hold_id: str) -> dict[str, Any]:
        """Release a lease. When it was the last one on its model and nothing else holds the
        card, the model is unloaded now."""
        lease = ctx.settlement.release_lease(hold_id)
        if lease is None:
            raise _not_found(hold_id)
        await settle(f"the lease of {lease.client or lease.id} was released")
        return {"released": lease.to_dict()}

    @private.get("/holds")
    async def list_holds() -> dict[str, Any]:
        """The live leases, oldest first."""
        return {"holds": [lease.to_dict() for lease in ctx.settlement.leases()]}

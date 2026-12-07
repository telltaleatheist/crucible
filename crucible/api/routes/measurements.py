"""GET /v1/measurements: this machine's measured table and what measuring it would take (CRU-27).
POST /v1/tasks {"type": "measure-climb", "consent": true} starts the climb itself."""

from __future__ import annotations

import asyncio
from typing import Any

from ... import catalog, manifests, measureclimb, measurejobs, weights
from ..context import AppContext, Routers


def measurements_view(ctx: AppContext) -> dict[str, Any]:
    kind = ctx.backend.kind
    ordered = measureclimb.candidates(
        kind, lambda manifest, spec: weights.installed(ctx.config, manifest, spec) is not None
    )
    installed = [c for c in ordered if c.climbable]
    host = manifests.host_fit(kind)
    budget = host.available_bytes if host is not None else ctx.backend.gpu.vram_bytes
    start = measureclimb.start_index(installed, budget) if installed else 0
    return {
        "backend": kind,
        "card": ctx.backend.gpu.name,
        "available_bytes": budget,
        "rows": measureclimb.table(
            ctx.config.home, ordered, kind, measureclimb.last_climb(ctx.config.home)
        ),
        "climb": {
            "start": None if not installed else {
                "model": installed[start].model, "form": installed[start].form,
            },
            **measureclimb.estimate(installed, start),
            "margin": measureclimb.DEFAULT_MARGIN,
            "consent": (
                "Measuring this machine loads one model after another"
                + ("" if not installed else
                   f", about {measureclimb.estimate(installed, start)['loads']} of them")
                + f": your {ctx.backend.gpu.name} will be busy for about "
                f"{measureclimb.estimate(installed, start)['minutes']} minutes. It starts "
                "once nothing else is loaded; apps' requests that arrive meanwhile wait "
                "their turn. Stop ends the model being measured and keeps every result."
            ),
        },
        "last_climb": measureclimb.last_climb(ctx.config.home),
        "other_rows": measurejobs.table(ctx.config.home, _other_subjects(ctx), kind),
    }


def _other_subjects(ctx: AppContext) -> list[tuple[str, str, bool]]:
    """The voices, music and image models on this backend (CRU-28), each measured by its own
    load job and one representative job. A zeroshot voice needs a reference clip to load, so
    it is not offered."""
    from ...voicecatalog import load_all_voices

    zeroshot = {voice.id for voice in load_all_voices().values() if voice.kind == "zeroshot"}
    found = []
    for subject in catalog.subjects(ctx.config, ctx.backend):
        if subject.job_type not in measurejobs.KINDS or subject.id in zeroshot:
            continue
        found.append((subject.job_type, subject.id, subject.installed() is not None))
    return found


def register(routers: Routers, ctx: AppContext) -> None:
    private = routers.private

    @private.get("/measurements")
    async def measurements() -> dict[str, Any]:
        """This machine's measured table (CRU-27): one row per model and form on this
        backend, ranked by what Crucible computes each needs at its served context, with its
        `status`: `fits` (measured here), `does not fit` (a guard stopped it), `fits
        (inferred)` (its computed need is at most the measured total of the largest model
        that fit; `inferred_from` names it) or `untested`. A measured row carries its
        memory, largest context, speeds and recall, and the engine build, driver, OS and
        weights revision it ran under, with `stale` and `stale_reason` when one of those has
        changed. `climb` says where a climb would start, about how many loads and minutes it
        takes, and the sentence to ask the person before starting it
        (POST /v1/tasks {"type": "measure-climb", "consent": true}); `last_climb` is the
        last one's steps and upper bound."""
        return await asyncio.to_thread(measurements_view, ctx)

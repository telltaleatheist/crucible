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
    others = other_subjects(ctx.config, ctx.backend)
    host = manifests.host_fit(kind)
    budget = host.available_bytes if host is not None else ctx.backend.gpu.vram_bytes
    return {
        "backend": kind,
        "card": ctx.backend.gpu.name,
        "available_bytes": budget,
        "rows": measureclimb.table(
            ctx.config.home, ordered, kind, measureclimb.last_climb(ctx.config.home)
        ),
        "climb": _climb_view(ctx, installed, budget, download=False),
        # The same climb with "download what's needed" ticked (CRU-31): models not here are
        # climbed too, pulled when it reaches them.
        "climb_with_downloads": _climb_view(
            ctx, [c for c in ordered if c.climbable_with(True)], budget, download=True
        ),
        "last_climb": measureclimb.last_climb(ctx.config.home),
        "other_rows": measurejobs.table(ctx.config.home, others, kind),
        # What one more process on the GPU takes here (CRU-48); null until measured.
        "allowance": measurejobs.read(
            ctx.config.home, measurejobs.ALLOWANCE_KIND, measurejobs.ALLOWANCE_MODEL, kind
        ),
        "kind_climbs": {
            name: _kind_climb(ctx, name, others, budget) for name in measurejobs.KINDS
        },
    }


# One model of a kind is two loads and two jobs; a Higgs voice loads in about 90 s on
# owens-pc (2026-12-07), so about 4 minutes a model.
MINUTES_PER_KIND_MODEL = 4


def _kind_climb(ctx: AppContext, kind: str, others: list[tuple[str, str, bool]],
                budget: int) -> dict[str, Any]:
    """Where a climb of one kind would start, about how long it takes, the sentence to ask
    first, and the last one's record (CRU-32)."""
    ordered = measurejobs.candidates(kind, others, ctx.backend.kind)
    start = measureclimb.start_index(ordered, budget) if ordered else 0
    loads = measureclimb.estimate(ordered, start)["loads"]
    noun = {"tts": "voices", "image": "image models", "audio": "audio models",
            "asr": "transcribers", "embed": "embedding models",
            "rerank": "rerank models", "rvc": "RVC voices"}[kind]
    return {
        "start": None if not ordered else ordered[start].model,
        "models": loads,
        "minutes": loads * MINUTES_PER_KIND_MODEL,
        "consent": (
            f"Measuring this machine's {noun} loads about {loads} of them, each twice, and "
            f"runs a small and a larger job on each: your {ctx.backend.gpu.name} will be busy "
            f"for about {loads * MINUTES_PER_KIND_MODEL} minutes. It starts once nothing else "
            "is loaded; apps' requests that arrive meanwhile wait their turn. Stop ends the "
            "model being measured and keeps every result."
        ),
        "last": measureclimb.last_climb(ctx.config.home, kind),
    }


def _climb_view(ctx: AppContext, ordered: list[Any], budget: int, *,
                download: bool) -> dict[str, Any]:
    """Where a climb over `ordered` would start, about how long it takes, what it may download,
    and the sentence to ask the person before it starts."""
    start = measureclimb.start_index(ordered, budget) if ordered else 0
    estimate = measureclimb.estimate(ordered, start)
    pulls = measureclimb.downloads(ordered, start) if download else {
        "models": 0, "bytes": 0, "minutes": 0}
    fetching = "" if not pulls["models"] else (
        f" It may first download {pulls['models']} model(s) it does not have, about "
        f"{pulls['bytes'] / 1e9:.0f} GB, roughly {pulls['minutes']} more minutes at "
        f"{measureclimb.DOWNLOAD_BYTES_PER_S // 1_000_000} MB/s, into Crucible's model store."
    )
    return {
        "start": None if not ordered else {
            "model": ordered[start].model, "form": ordered[start].form,
        },
        **estimate,
        "downloads": pulls,
        "download": download,
        "margin": measureclimb.DEFAULT_MARGIN,
        "consent": (
            "Measuring this machine loads one model after another"
            + ("" if not ordered else f", about {estimate['loads']} of them")
            + f": your {ctx.backend.gpu.name} will be busy for about "
            f"{estimate['minutes']} minutes.{fetching} It starts once nothing else is loaded; "
            "apps' requests that arrive meanwhile wait their turn. Stop ends the model being "
            "measured and keeps every result."
        ),
    }


def other_subjects(config: Any, backend: Any) -> list[tuple[str, str, bool]]:
    """The voices, music, image, ASR, embedding and rerank models on this backend (CRU-28,
    CRU-33), each measured by its own load job (where it has one) and one representative job. A zeroshot voice needs a reference clip to load, so
    it is not offered."""
    from ...voicecatalog import load_all_voices

    zeroshot = {voice.id for voice in load_all_voices().values() if voice.kind == "zeroshot"}
    found = []
    for subject in catalog.subjects(config, backend):
        kind = subject.job_type
        if kind == "llm" and subject.kind == "model":
            # An embedding or rerank model is a chat engine's model (CRU-33).
            try:
                kind = measurejobs.kind_of_chat_manifest(manifests.load_manifest(subject.id))
            except manifests.ManifestError:
                kind = None
        if kind not in measurejobs.KINDS or subject.id in zeroshot:
            continue
        if kind == measurejobs.KIND_RVC and measurejobs.engine_of(
            kind, subject.id, backend.kind
        ) is None:
            continue  # the shared RVC base assets, not a voice (CRU-48)
        found.append((kind, subject.id, subject.installed() is not None))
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

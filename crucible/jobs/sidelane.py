"""A second job beside the one on the lane, when it fits (CRU-48).

Owen, 2026-12-07: "if the user wants to load two models at once, and theyll both fit at the
same time, they should be able to. like running two RVC models at once, or one RVC and one
qwen ASR ... add the measurements up and make sure they both fit, and if they do, allow it."

RVC and ASR jobs make nothing resident: each starts its own worker, which leaves the card
when the job ends. What kept two of them apart was the one job lane. A job of those types
may now run on the *side lane*, beside the job on the lane, when every one of these holds:

- the side lane is on (`[jobs] side_lane`, on by default) and free;
- both jobs have a peak measured on this machine (crucible/measurejobs.py): a job with no
  measured peak never runs beside another. The job on the lane is either such a worker (it
  may still grow to its measured peak, so all of it is counted) or a job on a model that is
  resident and done loading, that has served here, and whose engine took its memory at load
  (a chat model or a voice: what is free now already has it);
- no queue session is open: its client has the server to itself;
- what is free on the card now (on a Mac, the memory available now), less what the job on
  the lane may still take and a margin, holds the side job's measured peak plus one
  per-process allowance (the GPU runtime's own context, measured on this machine:
  `measure` with `kind` `allowance`);
- the GPU is not pinned: no read of its utilization over the last few seconds reaches
  gpubusy.PINNED_PCT. A GPU that cannot be read counts as pinned.

Otherwise the job waits for the lane, as before. A side job never settles the card: it
neither loads nor unloads anything, and what is resident belongs to the lane.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

SIDE_TYPES = frozenset({"asr", "rvc"})
"""Per-job workers: nothing made resident, nothing taken off the card."""

PREALLOCATED_KINDS = frozenset({"llm", "tts"})
"""Resident kinds whose engine takes its memory when it loads (llama.cpp, vLLM, SGLang): a job
on one does not grow on the card while it runs."""

MARGIN_BYTES = 512 * 1024 * 1024
UTILIZATION_READS = 3


@dataclass(frozen=True)
class OnTheLane:
    """The job on the lane, as the side lane weighs it."""

    job_id: str
    type: str
    model: str | None
    # What it may still take on the card: its measured peak for a worker, 0 for a job on a
    # model that was resident (and preallocated) when it started; None when unknown.
    growth_bytes: int | None


@dataclass(frozen=True)
class Weighed:
    fits: bool
    why: str
    need_bytes: int | None = None
    room_bytes: int | None = None


def weigh(
    *, enabled: bool, side_busy: bool, job_type: str, model: str | None,
    peak_bytes: int | None, allowance_bytes: int | None, on_lane: OnTheLane | None,
    free_bytes: Callable[[], int | None], utilization: Callable[[], list[float | None]],
    pinned_pct: float, card_free: bool = False,
) -> Weighed:
    """Whether `job_type` on `model` may run beside the job on the lane now, and why not.

    `card_free` is a job that takes nothing from the card (resemble-denoise on the CPU,
    CRU-79): it has no memory to fit and no GPU to find busy, so only the lane's own rules
    apply (the side lane is on and free, and the lane is busy)."""
    if not enabled:
        return Weighed(False, "the side lane is off ([jobs] side_lane = false)")
    if side_busy:
        return Weighed(False, "the side lane already runs a job")
    if on_lane is None:
        return Weighed(False, "the lane is free; the job takes the lane")
    if card_free:
        return Weighed(True, f"{job_type} {model} runs on the CPU and takes nothing from the "
                             f"card, so it runs beside {on_lane.type} {on_lane.model}")
    if job_type not in SIDE_TYPES:
        return Weighed(False, f"a {job_type} job uses the card's resident model; it takes "
                              "the lane")
    if peak_bytes is None:
        return Weighed(False, f"{job_type} {model} has no peak measured on this machine, so it "
                              "never runs beside another job (measure it first)")
    if allowance_bytes is None:
        return Weighed(False, "the per-process allowance is not measured on this machine "
                              "(measure kind allowance)")
    if on_lane.growth_bytes is None:
        return Weighed(False, f"the job on the lane ({on_lane.type} {on_lane.model}) has no "
                              "measured peak, or is loading a model")
    free = free_bytes()
    if free is None:
        return Weighed(False, "the card's free memory cannot be read")
    need = peak_bytes + allowance_bytes
    room = free - on_lane.growth_bytes - MARGIN_BYTES
    if need > room:
        return Weighed(False, f"{job_type} {model} needs {need / 1e9:.2f} GB beside the job on "
                              f"the lane and {max(room, 0) / 1e9:.2f} GB is free for it",
                       need, room)
    reads = utilization()
    if not reads or any(read is None for read in reads):
        return Weighed(False, "the GPU's utilization cannot be read, so it counts as pinned",
                       need, room)
    busiest = max(read for read in reads if read is not None)
    if busiest >= pinned_pct:
        return Weighed(False, f"the GPU is pinned ({busiest:.0f}% busy); the job waits its "
                              "turn", need, room)
    return Weighed(True, f"fits beside {on_lane.type} {on_lane.model}: needs "
                         f"{need / 1e9:.2f} GB of {room / 1e9:.2f} GB free, the GPU at "
                         f"{busiest:.0f}%", need, room)


def _measured_peak(home: Any, backend: str, job_type: str, model: str | None) -> int | None:
    from .. import measurejobs

    if model is None:
        return None
    found = measurejobs.read(home, job_type, model, backend)
    total = None if found is None else found.get("total_bytes")
    return int(total) if isinstance(total, int) and total > 0 else None


def _served_here(home: Any, model: str) -> bool:
    from .. import footprints

    try:
        return any(print_.model == model for print_ in footprints.read_every(home))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _card_free_job(store: Any, job: Any) -> bool:
    plugin = getattr(store, "registry", {}).get(job.type)
    check = getattr(plugin, "card_free", None)
    try:
        return bool(check is not None and check(job.model, job.params))
    except Exception:
        return False


def on_the_lane(store: Any, residency: Any, home: Any, backend: str) -> OnTheLane | None:
    """The lane's running job as the side lane weighs it; None when none runs."""
    from ..jobtypes import CARD_EFFECTS

    job = store.running
    if job is None:
        return None
    if job.type in SIDE_TYPES:
        growth = _measured_peak(home, backend, job.type, job.model)
    elif _card_free_job(store, job):
        # A job on the CPU (resemble-denoise, CRU-79) takes nothing from the card.
        growth = 0
    else:
        effect = CARD_EFFECTS.get(job.type)
        kind = None if effect is None else effect.makes_resident
        # On the card and done loading: its engine took its memory at load (whether it was
        # resident when the job started or the job loaded it), so what is free now has it.
        resident_already = (
            kind in PREALLOCATED_KINDS and job.model is not None
            and residency.warming is None
            and residency.is_resident(kind, job.model)
            and _served_here(home, job.model)
        )
        growth = 0 if resident_already else None
    return OnTheLane(job.id, job.type, job.model, growth)


def _free_bytes(backend: str) -> Callable[[], int | None]:
    def read() -> int | None:
        try:
            if backend == "mlx-darwin":
                from ..procmemory import host_memory

                return host_memory()[0]
            from ..accelerator import probe_vram

            return probe_vram()[0]
        except Exception:
            return None

    return read


def _utilization(backend: str, reads: int = UTILIZATION_READS,
                 gap_s: float = 0.7) -> Callable[[], list[float | None]]:
    def read() -> list[float | None]:
        import time

        from ..gpubusy import reader_for

        reader, _ = reader_for(backend)
        if reader is None:
            return []
        found: list[float | None] = []
        for index in range(reads):
            if index:
                time.sleep(gap_s)
            found.append(reader())
        return found

    return read


def weigh_here(store: Any, residency: Any, config: Any, backend: str, job_type: str,
               model: str | None, *, card_free: bool = False) -> Weighed:
    """`weigh` with this machine's figures. It reads the card, so it runs off the loop."""
    from .. import measurejobs
    from ..gpubusy import PINNED_PCT

    return weigh(
        enabled=bool(getattr(config, "side_lane", False)),
        side_busy=not store.side_free,
        job_type=job_type, model=model,
        peak_bytes=_measured_peak(config.home, backend, job_type, model),
        allowance_bytes=measurejobs.read_allowance(config.home, backend),
        on_lane=on_the_lane(store, residency, config.home, backend),
        free_bytes=_free_bytes(backend), utilization=_utilization(backend),
        pinned_pct=PINNED_PCT, card_free=card_free,
    )


__all__ = ["MARGIN_BYTES", "OnTheLane", "PREALLOCATED_KINDS", "SIDE_TYPES", "Weighed", "weigh",
           "weigh_here"]

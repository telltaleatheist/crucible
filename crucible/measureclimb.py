"""Measure this machine: climb from the largest model Crucible's arithmetic says fits until it
finds the upper bound, and infer that everything smaller fits (CRU-27).

Owen, 2026-12-06: "there should be a testing mode that the user consents to and says basically
'yes, now is a fine time to test' ... peoples' indivudal systems should still be tested because
it might be different on their platforms/systems", and "itll measure the highest model it
thinks will fit. if it does fit with room to spare, measure the next highest ... until we get
the upper bound or we run out of available big models ... anything under the biggest model we
measure is guaranteed to fit. i.e. if a 27b 4 bit fits, a 4b 16 bit will fit. thatll save some
measurements".

The candidates are ranked by what Crucible computes each needs at the context it serves, not by
parameters: a mixture of experts, a small model at a huge context or another engine breaks a
parameter order. Each step is one measuring run (crucible/measure.py) at the model's served
context; a guard's stop and the card's own refusal are results. The climb never starts by
itself: a task for it is refused without `consent`.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import measure

CLIMB_NAME = "measure-climb.json"

# Room to spare after a fit, as a fraction of what was free when the climb began, below
# which the next larger model is not tried (the page's margin).
DEFAULT_MARGIN = 0.10

# What one step takes, about: a load at the served context, one chat, the speed steps and the
# unload (owens-pc 2026-12-07: 70 to 82 s for two loads with speeds; a 200K context loads
# slower). For the consent's "about N minutes".
MINUTES_PER_LOAD = 3

FITS = "fits"
DOES_NOT_FIT = "does not fit"
REFUSED = "computed not to fit"
FAILED = "failed"
INFERRED = "fits (inferred)"
UNTESTED = "untested"


@dataclass(frozen=True)
class Candidate:
    """One model and form on this backend, with what it is computed to need at the context it
    serves."""

    model: str
    form: str | None
    context: int
    need_bytes: int
    installed: bool
    params_b: float
    bits: int | None
    # It answers a chat, which a measuring run serves; an embedding or reranking model does
    # not, so the climb passes it by (CRU-28 measures those).
    chats: bool = True
    # About what pulling it downloads (its weights' size), for the consent's "about N GB"
    # (CRU-31); None where the manifest does not say.
    download_bytes: int | None = None

    @property
    def climbable(self) -> bool:
        return self.installed and self.chats

    def climbable_with(self, download: bool) -> bool:
        """It can be climbed: it answers a chat, and it is here or may be pulled (CRU-31)."""
        return self.chats and (self.installed or download)


@dataclass(frozen=True)
class Step:
    """What measuring one candidate found."""

    model: str
    form: str | None
    context: int
    outcome: str
    total_bytes: int | None = None
    detail: str | None = None

    @property
    def fits(self) -> bool:
        return self.outcome == FITS


def _need(manifest: Any, spec: Any, context: int) -> int:
    if spec.memory is None:
        return int(spec.memory_bytes_estimate)
    return int(spec.memory.bytes_for(context=context, concurrency=1))


def candidates(
    backend_kind: str, installed: Callable[[Any, Any], bool]
) -> list[Candidate]:
    """Every model and form this backend has a block for, smallest computed need first. The
    need is the manifest's own (its block as stated, not this machine's measured terms), so a
    measurement does not reorder what it is compared with."""
    from . import manifests

    found: list[Candidate] = []
    for manifest in manifests.load_all_manifests().values():
        if not manifest.supports(backend_kind):
            continue
        block = manifest.block(backend_kind)
        forms = [entry.name for entry in block.forms] or [None]
        context = manifest.context_for(backend_kind)
        for form in forms:
            spec = block if form is None else block.with_form(form, manifest.id)
            found.append(Candidate(
                model=manifest.id, form=form, context=context,
                need_bytes=_need(manifest, spec, context),
                installed=installed(manifest, spec),
                params_b=manifest.params_b, bits=spec.bits,
                chats=manifest.embed is None and manifest.rerank is None,
                download_bytes=(
                    spec.memory.weights_bytes if spec.memory is not None
                    else int(spec.memory_bytes_estimate) or None
                ),
            ))
    return sorted(
        found, key=lambda c: (c.need_bytes, c.params_b, c.bits or 0, c.model, c.form or "")
    )


def start_index(ordered: list[Candidate], budget_bytes: int) -> int:
    """The largest candidate the arithmetic says fits `budget_bytes`; the smallest when none
    does (the climb then finds out by measuring, stepping down from nothing)."""
    best = 0
    for index, candidate in enumerate(ordered):
        if candidate.need_bytes <= budget_bytes:
            best = index
    return best


def climb(
    ordered: list[Candidate],
    start: int,
    measure_one: Callable[[Candidate], Step],
    *,
    free_bytes: int,
    margin: float = DEFAULT_MARGIN,
    said: Callable[[str], None] = lambda text: None,
) -> list[Step]:
    """Measure from `start`: up while each one fits with `margin` of `free_bytes` to spare,
    down while each one does not fit. Stops at the upper bound, at the end of the list, or at
    a step that failed for another reason (that is not a bound, so nothing is guessed past
    it)."""
    steps: list[Step] = []
    index = start
    direction = 0
    while 0 <= index < len(ordered):
        step = measure_one(ordered[index])
        steps.append(step)
        if step.outcome == FAILED:
            said(f"{step.model} failed ({step.detail}); the climb stops there")
            break
        if step.fits:
            if direction < 0:
                break
            spare = free_bytes - (step.total_bytes or 0)
            if spare < margin * free_bytes:
                said(f"{step.model} fits with {spare / measure.GIB:.1f} GiB to spare, under "
                     f"the {margin:.0%} margin: the upper bound")
                break
            direction = 1
            index += 1
        else:
            if direction > 0:
                break
            direction = -1
            index -= 1
    return steps


def upper_bound(steps: list[Step]) -> Step | None:
    fits = [step for step in steps if step.fits]
    return max(fits, key=lambda step: step.total_bytes or 0) if fits else None


# ---- the record of the last climb, beside measurements.json ---------------------------------


def climb_path(home: Path, kind: str = "llm") -> Path:
    """The last climb's record: one file for the chat models, one for each other kind."""
    name = CLIMB_NAME if kind == "llm" else CLIMB_NAME.replace(".json", f"-{kind}.json")
    return Path(home) / name


def keep_climb(home: Path, backend: str, steps: list[Step], *, margin: float,
               free_bytes: int, stopped: str | None, kind: str = "llm") -> dict[str, Any]:
    bound = upper_bound(steps)
    record = {
        "backend": backend,
        "kind": kind,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "margin": margin,
        "free_bytes": free_bytes,
        "steps": [asdict(step) for step in steps],
        "upper_bound": None if bound is None else asdict(bound),
        "stopped": stopped,
    }
    path = climb_path(home, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    writing = path.with_name(path.name + ".writing")
    writing.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(writing, path)
    return record


def last_climb(home: Path, kind: str = "llm") -> dict[str, Any] | None:
    try:
        return json.loads(climb_path(home, kind).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---- this machine's table ----------------------------------------------------------------------


def _measured(row: dict[str, Any]) -> dict[str, Any]:
    total = row["card_bytes"] if row.get("card_bytes") is not None else row.get("host_bytes")
    terms = row.get("terms") or {}
    speed = row.get("speed") or {}
    reason = measure.stale_reason(row)
    return {
        "context": row.get("context"),
        "total_bytes": total,
        "card_bytes": row.get("card_bytes"),
        "host_bytes": row.get("host_bytes"),
        "cache_bytes": row.get("cache_bytes"),
        "mapped_bytes": row.get("mapped_bytes"),
        "max_context": terms.get("max_context"),
        "date": row.get("date"),
        "machine": row.get("machine"),
        "engine_build": row.get("engine_build"),
        "driver": row.get("driver"),
        "os": row.get("os"),
        "weights_revision": (row.get("weights") or {}).get("revision"),
        "write_alone": (speed.get("write_alone") or {}).get("tok_s"),
        "write_at_4": (speed.get("write_at_4") or {}).get("tok_s"),
        "read": (speed.get("read") or {}).get("tok_s"),
        "recall": None if not speed.get("recall") else
        f"{speed['recall']['found']}/{speed['recall']['of']} at {speed['recall']['tokens']:,}",
        "stale": reason is not None,
        "stale_reason": reason,
    }


def table(
    home: Path, ordered: list[Candidate], backend: str, last: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """One row per candidate: fits (measured), does not fit (a guard stopped it), fits
    (inferred) from the largest measured fit whose measured total is at least its computed
    need, computed not to fit (the last climb's load was refused by the card's arithmetic),
    or untested. A stale measurement still counts, flagged; a model is not measured until the
    user measures it, so an inferred row says which model it rests on."""
    refused = {
        (step["model"], step["form"]): step for step in (last or {}).get("steps") or []
        if step["outcome"] == REFUSED
    }
    rows: list[dict[str, Any]] = []
    for candidate in ordered:
        fit = measure.read(home, candidate.model, backend, candidate.form)
        stopped = measure.read(home, candidate.model, backend, candidate.form, limit=True)
        status = FITS if fit is not None else DOES_NOT_FIT if stopped is not None else UNTESTED
        rows.append({
            "model": candidate.model, "form": candidate.form,
            "context": candidate.context, "need_bytes": candidate.need_bytes,
            "installed": candidate.installed, "params_b": candidate.params_b,
            "bits": candidate.bits, "status": status,
            "basis": "measured" if status != UNTESTED else None,
            "inferred_from": None,
            "measured": None if fit is None else _measured(fit),
            "limit": None if stopped is None else {
                "message": stopped.get("message"), "context": stopped.get("context"),
                "date": stopped.get("date"),
            },
        })
    for row in rows:
        step = refused.get((row["model"], row["form"]))
        if row["status"] == UNTESTED and step is not None:
            row["status"] = REFUSED
            row["basis"] = "computed"
            row["limit"] = {"message": step["detail"], "context": step["context"], "date": None}
    fits = [row for row in rows if row["status"] == FITS and row["measured"]["total_bytes"]]
    if fits:
        best = max(fits, key=lambda row: row["measured"]["total_bytes"])
        for row in rows:
            if row["status"] == UNTESTED and row["need_bytes"] <= best["measured"]["total_bytes"]:
                row["status"] = INFERRED
                row["basis"] = "inferred"
                row["inferred_from"] = {"model": best["model"], "form": best["form"]}
    return rows


# What a download is reckoned at for the consent's "about N minutes" (CRU-31): a home
# connection's steady rate from Hugging Face. Said as an assumption, never as a promise.
DOWNLOAD_BYTES_PER_S = 40 * 1000 * 1000


def downloads(ordered: list[Candidate], start: int) -> dict[str, int]:
    """What a climb with downloads may pull: the models not here from its start up, and the
    one below in case it steps down (the same span `estimate` counts), their size and about
    how long that takes."""
    if not ordered:
        return {"models": 0, "bytes": 0, "minutes": 0}
    span = ordered[max(0, start - 1):]
    missing = [c for c in span if not c.installed]
    total = sum(c.download_bytes or 0 for c in missing)
    return {"models": len(missing), "bytes": total,
            "minutes": -(-total // DOWNLOAD_BYTES_PER_S // 60) if total else 0}


def estimate(ordered: list[Candidate], start: int) -> dict[str, int]:
    """About how many loads and minutes a climb takes: from the start up to the largest, and
    one more in case it steps down."""
    loads = min(len(ordered), len(ordered) - start + 1) if ordered else 0
    return {"loads": loads, "minutes": loads * MINUTES_PER_LOAD}

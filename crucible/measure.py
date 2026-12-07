"""`crucible measure`: load a model through Crucible, serve one real chat, and record what it
really took on this machine.

Owen, 2026-12-06: "we should have a measurement tool that will actually measure whats
available at that moment and fill in the model card to find out what it actually uses ... we
cant judge by its size whether itll fit necessarily. we need a way to actually measure", and
"we should have something like that already that we can just modify" (CRU-16, CRU-20). The
sampler is footprints.Watch (card and host memory per residency) read at `SAMPLE_S` instead of
every five seconds, and host memory is procmemory's (Pss, the Mac's footprint, the Windows
working set). The load, the chat and the unload go through Crucible's own doors, as an app's
would, so what is measured is what an app gets.

Where a measurement lives. A manifest is a package file shipped in a release; a measurement
taken on a user's machine cannot edit it and should not: it is true of that machine, that
engine build and those launch flags. So each run is kept beside footprints.json, in
`measurements.json` under the Crucible home, one row per model, backend and form. `GET
/v1/models` and `GET /v1/resolve` merge it into the card as `card.measured_memory`: on this
machine the machine's own figure stands before anything a manifest says. The manifest's
`[backends.<kind>.memory]` terms stay the fit source: one whole-load figure at one context
cannot be split into weights, overhead and a per-token cost (a second context does that, which
is CRU-22's climb), and the fit check already weighs a model against what it last took
(footprints.py). Our own measurements for the shipped manifests are pasted in by a person from
the snippet `snippet()` prints; this module writes no repo file.

A measurement is refused while anything is resident or queued, so the baseline is the machine
at rest and the peak is the model's alone; and it is refused when the card says the load
cannot fit what is free, so a measuring run never starts what the fit check would have refused.
A load that fails leaves nothing resident (the load job's own rule); a run that fails after the
load unloads the model before it ends.
"""
from __future__ import annotations

import functools
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from . import accelerator, enginebuild, footprints, memorycap, procgroup, procmemory
from .backend import CUDA_LINUX, LLAMA_WINDOWS
from .errors import ApiError, CrucibleError
from .memorybudget import GIB, MIB, gib_text

MEASUREMENTS_NAME = "measurements.json"

# An engine held at its memory cap this long, the throttle count rising every round, is
# stopped as over its cap (CRU-41): a throttled engine may never pass the watchdog's own read.
THROTTLE_TRIP_S = 3.0

# How often the card and the model's host memory are read while a measuring run is resident
# (footprints.SAMPLE_S is 5 s for every ordinary residency).
SAMPLE_S = 0.5

# The chat that is served while sampling: about a thousand tokens in, about two hundred out,
# thinking off, so what is measured is the model working and not the length of its thoughts.
PROMPT_PARAGRAPH = (
    "The harbour town of Merrow sits where the river Alder meets the sea. Its fishing fleet "
    "leaves before dawn and returns at dusk, and the market on the quay opens as soon as the "
    "first boats are tied up. The lighthouse keeper, a retired schoolteacher named Ines "
    "Calloway, logs every vessel that passes, along with the weather, the tide and anything "
    "unusual she sees from the lamp room. Her logbooks go back thirty years and are kept in "
    "the old customs house, where the town's historians sometimes read them. In the winter "
    "storms the harbour wall is wet with spray and the fleet stays in port, and the keeper "
    "writes longer entries about the sky. "
)
PROMPT_REPEATS = 7
PROMPT_QUESTION = (
    "Summarise this passage in about 150 words, then list three questions a historian "
    "might ask the keeper."
)
REPLY_TOKENS = 200

MIN_CONTEXT = 2048

# The guards (CRU-21). Owen, 2026-12-06: "i dont want to OOM the user's system while trying to
# measure". One watchdog on every system, reading the engine's own memory (procmemory's Pss,
# footprint or working set) and the machine's every 250 ms and ending the engine when a guard
# trips. A cgroup MemoryMax would be a harder cap, but it is not there to be had: on owens-pc's
# WSL (2026-12-06) systemd is pid 1 yet there is no user bus (`systemd-run --user` fails with
# "Failed to connect to bus"), /sys/fs/cgroup is root-owned and not delegated (mkdir is
# refused) and sudo asks for a password, so a user's Crucible cannot make one; `prlimit --as`
# limits address space, which CUDA reserves far past what it uses. The watchdog needs nothing
# from the system and is the same code on the Mac and Windows.
GUARD_INTERVAL_S = 0.25

# What must stay free of the machine's memory: the Mac's floor is Owen's (CRU-16: ~15 %); the
# others' is lower because MemAvailable and the working set already count what can be given
# back. `--free-floor` changes it.
FREE_FLOOR_MAC = 0.15
FREE_FLOOR_OTHER = 0.08

# Swap that grows by more than this during the run ends it: the machine is paging.
SWAP_GROWTH_BYTES = 512 * MIB

# The cap on the engine's own host memory: what was free when the run began, less a margin.
CAP_MARGIN_BYTES = 2 * GIB
CAP_MARGIN_FRACTION = 0.10
CAP_LEAST_BYTES = 1 * GIB

# How long an engine has to end after SIGTERM (resent every procgroup.RESEND_SECONDS). A
# Mac's engine is then SIGKILLed; an engine that may hold CUDA never is.
KILL_DEADLINE_S = 120.0

# After a guard trips, how long the run waits for a door call it has open (the load, or the
# chat) to come back by itself before it abandons the call, and how long it gives the unload.
# 2026-12-06: an in-server guard's chat waited ten minutes on an engine that was waiting on it.
ABANDON_AFTER_TRIP_S = 20.0
UNLOAD_WAIT_S = 120.0

# macOS's `kern.memorystatus_vm_pressure_level`: a run is ended at critical, not at warn (a
# big model on the Mac sits at warn for as long as it is loaded; 2026-12-05 Qwen4 at 1M).
PRESSURE_CRITICAL = 4

# One setting lets a CUDA engine spend system memory as if it were VRAM: llama.cpp's
# GGML_CUDA_ENABLE_UNIFIED_MEMORY. A measuring run never starts with it on.
UNIFIED_MEMORY_ENV = "GGML_CUDA_ENABLE_UNIFIED_MEMORY"


class MeasureError(CrucibleError):
    ...


class Cancelled(MeasureError):
    ...


class Door(Protocol):
    """Crucible's own doors, as an app uses them. `load` and `unload` return when the job
    has ended; every refusal is an ApiError or raises."""

    def load(self, model: str, form: str | None, context: int) -> dict[str, Any]: ...

    def chat(self, model: str, prompt: str, max_tokens: int) -> dict[str, Any]: ...

    def timed_chat(self, model: str, prompt: str, max_tokens: int) -> "Timed":
        """The chat streamed and timed (the speed steps, CRU-23); a refusal is an ApiError."""
        ...

    def unload(self, model: str) -> None: ...


@dataclass(frozen=True)
class Plan:
    model: str
    backend: str
    form: str | None
    context: int
    need_bytes: int | None = None


@dataclass(frozen=True)
class Machine:
    """What this machine is at the moment the run starts, and how to read it."""

    name: str
    backend: str
    card_used: Callable[[], int] | None
    free_bytes: Callable[[], int]
    pids: Callable[[], Iterable[int]]
    host_available: Callable[[], int]
    idle_reason: Callable[[], str | None]
    resident_models: Callable[[], list[str]]
    # What the guards read and do, one reader per system (crucible/procmemory.py).
    host_memory: Callable[[], tuple[int, int]] = procmemory.host_memory
    engine_bytes: Callable[[Iterable[int]], int] = procmemory.process_bytes
    # What the engine holds as cache it can give back, and how much of its weights it keeps
    # mapped from disk (CRU-25); None where this system does not separate them.
    cache_bytes: Callable[[Iterable[int]], int | None] = procmemory.cache_bytes
    mapped_bytes: Callable[[Iterable[int]], int | None] = procmemory.mapped_weights_bytes
    swap_used: Callable[[], int | None] = procmemory.swap_used_bytes
    pressure: Callable[[], int | None] = procmemory.mac_pressure_level
    # The engine's own log, where one that preallocates its KV pool reports its size.
    engine_log: Callable[[], Path | None] = lambda: None
    # Called when a guard trips, before the engine is ended: a server aborts the requests it has
    # open to the engine (crucible/relays.py) so its shutdown never waits on them.
    on_trip: Callable[[], None] = lambda: None
    # Ends the engine; False when it is still ending (never SIGKILLed unless `escalate`).
    kill: "Callable[[Iterable[int]], bool | None]" = lambda pids: kill_processes(pids)
    # How many chats the resident model's engine admits at once (engines.chat_admission), or
    # None for no limit: the speed steps send no more than this together.
    chat_width: Callable[[], int | None] = lambda: None
    # How far a capped engine sits above its cap, which is when the kernel throttles it
    # (memorycap.over_cap); None where there is no cap to read.
    over_cap: Callable[[], int | None] = memorycap.over_cap
    # The OS and GPU driver this machine runs (system_identity), recorded with each run.
    system: Callable[[], dict[str, Any]] = lambda: {}


@dataclass(frozen=True)
class Guards:
    """What ends a run: the engine's host memory above `cap_bytes`, the machine's free
    memory under `free_floor` of its total, swap grown by `swap_growth_bytes`, or (a Mac)
    memory pressure at critical."""

    cap_bytes: int | None
    free_floor: float
    swap_growth_bytes: int = SWAP_GROWTH_BYTES


@dataclass(frozen=True)
class Stop:
    """Which guard ended a run, what it read and what it allowed."""

    guard: str
    observed_bytes: int | None
    limit_bytes: int | None
    detail: str


@dataclass(frozen=True)
class Limit:
    """A stopped run, which is a result: this model did not fit at this context here."""

    model: str
    backend: str
    form: str | None
    context: int
    guard: str
    observed_bytes: int | None
    limit_bytes: int | None
    detail: str
    machine: str
    date: str
    measured_at: str
    engine: str
    engine_build: str
    launch_flags: tuple[str, ...]
    crucible_version: str
    # Models still resident when the run ended: an engine that had not finished ending, left
    # to Crucible's own stop (never SIGKILLed).
    left_resident: tuple[str, ...] = ()
    # Which weights were loaded (`weights_identity`), so a changed model can be told from the
    # one measured (CRU-27).
    weights: "dict[str, Any] | None" = None
    os: str | None = None
    driver: str | None = None

    @property
    def message(self) -> str:
        at = "" if self.observed_bytes is None else f" at {gib_text(self.observed_bytes, 2)}"
        left = (
            ""
            if not self.left_resident
            else f"; {', '.join(self.left_resident)} is still ending and is left to "
            "Crucible's normal stop"
        )
        return (
            f"did not fit at context {self.context:,}: stopped by {self.guard}{at} "
            f"({self.detail}){left}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "limit",
            "model": self.model,
            "backend": self.backend,
            "form": self.form,
            "context": self.context,
            "guard": self.guard,
            "observed_bytes": self.observed_bytes,
            "limit_bytes": self.limit_bytes,
            "detail": self.detail,
            "message": self.message,
            "basis": "measured",
            "machine": self.machine,
            "date": self.date,
            "measured_at": self.measured_at,
            "engine": self.engine,
            "engine_build": self.engine_build,
            "launch_flags": list(self.launch_flags),
            "crucible_version": self.crucible_version,
            "left_resident": list(self.left_resident),
            "weights": self.weights,
            "os": self.os,
            "driver": self.driver,
        }


@dataclass(frozen=True)
class Measurement:
    """What one run found: peak minus baseline, with where, when and under what."""

    model: str
    backend: str
    form: str | None
    context: int
    card_bytes: int | None
    host_bytes: int | None
    card_before_bytes: int | None
    host_available_before_bytes: int
    reads: int
    sample_s: float
    prompt_tokens: int | None
    reply_tokens: int | None
    basis: str
    machine: str
    date: str
    measured_at: str
    engine: str
    engine_build: str
    launch_flags: tuple[str, ...]
    crucible_version: str
    # What an engine that preallocates its KV pool says it set aside, and for how many tokens
    # (vLLM's log); None for an engine that allocates by context.
    engine_kv_bytes: int | None = None
    engine_kv_tokens: int | None = None
    # Which weights were loaded (`weights_identity`), so a changed model can be told from the
    # one measured (CRU-27).
    weights: "dict[str, Any] | None" = None
    # The speed steps' figures (`speed_figures`), on the run that took them; None for a run
    # that took none.
    speed: "dict[str, Any] | None" = None
    # Cache, not required (CRU-25): the file-backed pages the model's processes had resident
    # after the chat, which the system takes back under pressure, and how much of its weight
    # files the engine keeps mapped and reads from disk as it needs them (the page cache it
    # benefits from: Qwen4's engram). Neither is in host_bytes. None where not read.
    cache_bytes: int | None = None
    mapped_bytes: int | None = None
    # The OS and GPU driver it ran under (CRU-27); a new driver marks it stale.
    os: str | None = None
    driver: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "form": self.form,
            "context": self.context,
            "engine_kv_bytes": self.engine_kv_bytes,
            "engine_kv_tokens": self.engine_kv_tokens,
            "card_bytes": self.card_bytes,
            "host_bytes": self.host_bytes,
            "card_before_bytes": self.card_before_bytes,
            "host_available_before_bytes": self.host_available_before_bytes,
            "reads": self.reads,
            "sample_s": self.sample_s,
            "prompt_tokens": self.prompt_tokens,
            "reply_tokens": self.reply_tokens,
            "basis": self.basis,
            "machine": self.machine,
            "date": self.date,
            "measured_at": self.measured_at,
            "engine": self.engine,
            "engine_build": self.engine_build,
            "launch_flags": list(self.launch_flags),
            "crucible_version": self.crucible_version,
            "weights": self.weights,
            "speed": self.speed,
            "cache_bytes": self.cache_bytes,
            "mapped_bytes": self.mapped_bytes,
            "os": self.os,
            "driver": self.driver,
        }

    @property
    def total_bytes(self) -> int | None:
        """The model's whole take: the card's rise where there is a card, else host memory
        (a Mac's one pool)."""
        return self.card_bytes if self.card_bytes is not None else self.host_bytes


# ---- the record beside footprints.json -----------------------------------------------------

_LOCK = threading.Lock()

LIMIT_SUFFIX = "|limit"


def measurements_path(home: Path) -> Path:
    return Path(home) / MEASUREMENTS_NAME


def _key(model: str, backend: str, form: str | None) -> str:
    return f"{model}|{backend}|{form or ''}"


def _read_all(home: Path) -> dict[str, Any]:
    path = measurements_path(home)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    document = json.loads(text)
    if not isinstance(document, dict):
        raise ValueError(f"{path} is not a JSON object")
    return document


def keep(home: Path, measurement: Measurement) -> None:
    """Replace this model, backend and form's row with `measurement`: the latest run on this
    machine is the one that stands, since the engine or flags may have changed since."""
    with _LOCK:
        document = _read_all(home)
        key = _key(measurement.model, measurement.backend, measurement.form)
        held = document.get(key) or {}
        document[key] = measurement.to_dict()
        if held.get("terms") is not None:
            document[key]["terms"] = held["terms"]
        # A run that took no speeds (a climb's first load, --no-speed) leaves the last ones;
        # each figure says which run it came from.
        if measurement.speed is None and held.get("speed") is not None:
            document[key]["speed"] = held["speed"]
        # A run that fit at a context makes a limit at that context or below stale.
        held_limit = document.get(key + LIMIT_SUFFIX)
        if held_limit is not None and held_limit["context"] <= measurement.context:
            del document[key + LIMIT_SUFFIX]
        path = measurements_path(home)
        path.parent.mkdir(parents=True, exist_ok=True)
        writing = path.with_name(path.name + ".writing")
        writing.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(writing, path)


def keep_limit(home: Path, limit: Limit) -> None:
    """Keep the stopped run, unless a smaller context is already known not to fit (the
    smaller failure is the tighter bound)."""
    with _LOCK:
        document = _read_all(home)
        key = _key(limit.model, limit.backend, limit.form) + LIMIT_SUFFIX
        held = document.get(key)
        if held is None or limit.context <= held["context"]:
            document[key] = limit.to_dict()
        path = measurements_path(home)
        path.parent.mkdir(parents=True, exist_ok=True)
        writing = path.with_name(path.name + ".writing")
        writing.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(writing, path)


def read(
    home: Path, model: str, backend: str, form: str | None, *, limit: bool = False
) -> dict[str, Any] | None:
    try:
        with _LOCK:
            return _read_all(home).get(
                _key(model, backend, form) + (LIMIT_SUFFIX if limit else "")
            )
    except (OSError, ValueError):
        return None


def stale_reason(row: dict[str, Any]) -> str | None:
    """Why a kept run no longer speaks for this machine, or None: its engine build is not the
    one Crucible places on its backend now (CRU-24, crucible/enginebuild.py), its weights are
    not the revision the manifest names now, or the card's driver has changed since (CRU-27).
    A run that did not record one of these is not called stale for it. The OS is recorded
    but not compared: a kernel patch would mark every figure stale for nothing."""
    reasons = [
        enginebuild.stale_reason(
            row.get("engine") or "", row.get("backend") or "", row.get("engine_build")
        ),
        _weights_changed(row),
        _driver_changed(row),
    ]
    found = [reason for reason in reasons if reason is not None]
    return "; ".join(found) if found else None


@functools.lru_cache(maxsize=512)
def current_revision(model: str, backend: str, form: str | None) -> str | None:
    """The weights revision the manifest names for this model, backend and form now; None
    where it names none here. Manifests are package files, fixed for the process's life."""
    from . import manifests

    try:
        manifest = manifests.load_manifest(model)
        if not manifest.supports(backend):
            return None
        return manifest.spec(backend, form).revision
    except (manifests.ManifestError, manifests.UnknownForm):
        return None


def _weights_changed(row: dict[str, Any]) -> str | None:
    recorded = (row.get("weights") or {}).get("revision")
    if not recorded or not row.get("model") or not row.get("backend"):
        return None
    now = current_revision(row["model"], row["backend"], row.get("form") or None)
    if now is None or now == recorded:
        return None
    return f"measured with weights {recorded[:12]}; the model is now {now[:12]}"


@functools.lru_cache(maxsize=1)
def current_driver() -> str | None:
    """This machine's GPU driver version (nvidia-smi), or None where there is none to read.
    A new driver needs a restart of the machine, and so of this process: read once."""
    found = shutil.which("nvidia-smi") or (
        "/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else None
    )
    if found is None:
        return None
    try:
        done = subprocess.run(
            [found, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    line = done.stdout.strip().splitlines()[0].strip() if done.stdout.strip() else ""
    return line or None


def system_identity() -> dict[str, str | None]:
    """The OS and GPU driver a run is taken under (CRU-27)."""
    return {"os": platform.platform(), "driver": current_driver()}


def _driver_changed(row: dict[str, Any]) -> str | None:
    recorded = row.get("driver")
    if not recorded:
        return None
    now = current_driver()
    if now is None or now == recorded:
        return None
    return f"measured under driver {recorded}; this machine now runs {now}"


def _with_staleness(figures: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    reason = stale_reason(row)
    return {**figures, "stale": reason is not None, "stale_reason": reason}


def measured_memory(row: dict[str, Any]) -> dict[str, Any]:
    """The part of a kept run an API card carries (`card.measured_memory`), with `stale` and
    `stale_reason`. A stale run is still shown and its terms still stand in the fit (see
    terms_for); the flag says to re-measure it."""
    return _with_staleness({
        key: row.get(key)
        for key in (
            "basis", "machine", "date", "context", "card_bytes", "host_bytes",
            "cache_bytes", "mapped_bytes", "os", "driver",
            "engine", "engine_build", "launch_flags", "crucible_version", "terms", "weights",
        )
    }, row)


def merge_card(
    home: Path, model: str, backend: str, form: str | None, card: dict[str, Any] | None
) -> dict[str, Any] | None:
    """`card` (a manifest card's dict, or None) with this machine's own measurement of the
    model's memory laid over it as `measured_memory`; `card` unchanged where nothing is
    measured here. This machine's figure stands before the manifest's."""
    row = read(home, model, backend, form)
    stopped = read(home, model, backend, form, limit=True)
    if row is None and stopped is None:
        return card
    base = card if card is not None else {
        "write_alone": None, "write_at_4": None, "read": None, "recall": None,
    }
    merged = dict(base)
    if row is not None:
        merged["measured_memory"] = measured_memory(row)
        # This machine's own speeds stand before the manifest's, figure by figure, as its
        # memory does (CRU-23).
        speed = row.get("speed") or {}
        for name in SPEED_FIGURES:
            figure = speed.get(name)
            if figure is not None:
                merged[name] = _with_staleness(
                    dict(figure), {**figure, "backend": row.get("backend")}
                )
    if stopped is not None:
        merged["measured_limit"] = _with_staleness({
            key: stopped.get(key)
            for key in (
                "message", "context", "guard", "observed_bytes", "limit_bytes", "machine",
                "date", "engine_build", "launch_flags", "crucible_version",
            )
        }, stopped)
    return merged


def weights_identity(spec: Any) -> dict[str, Any]:
    """Which weights a run loaded, from the spec it loaded: the repo, its revision (a full
    commit, which fixes every byte of every file) and the files the engine opens. Recorded
    with each run so that a model whose weights change can be marked stale (CRU-27); nothing
    reads it yet."""
    return {
        "repo": spec.hf_repo, "revision": spec.revision, "files": list(spec.files),
    }


def _cache_comment(measurement: Measurement) -> list[str]:
    if not measurement.mapped_bytes:
        return []
    return [
        f"# Cache, not required: {measurement.mapped_bytes:_} B "
        f"({gib_text(measurement.mapped_bytes)}) of its weights stay mapped from disk and are "
        "read as needed; the page cache holds what fits."
    ]


def snippet(measurement: Measurement) -> str:
    """What a person pastes into a shipped manifest for our own measurement of it: the
    figure and its provenance as a comment, and the number that replaces the estimate. The
    terms (weights, overhead, KV per token) are left to a second context's reading."""
    total = measurement.total_bytes
    where = f"[backends.{measurement.backend}]" + (
        f" form {measurement.form}" if measurement.form else ""
    )
    return "\n".join([
        f"# Measured on {measurement.machine}, {measurement.date}, through Crucible "
        f"{measurement.crucible_version} at -c {measurement.context}: the model took "
        f"{total:_} B ({gib_text(total)}) of "
        f"{'the card' if measurement.card_bytes is not None else 'host memory'}"
        + (
            f" and {measurement.host_bytes:_} B of host memory"
            if measurement.card_bytes is not None and measurement.host_bytes is not None
            else ""
        )
        + f"; engine {measurement.engine_build}.",
        f"# Launch flags: {' '.join(measurement.launch_flags) or '(none)'}",
        *_cache_comment(measurement),
        f"# For {where}: memory_bytes_estimate = {total}"
        " (its [memory] terms need a second context to split)",
    ]) if total is not None else "# nothing was read; no figure to paste"


# ---- speed and recall, on the run's last load (CRU-23) ----------------------------------------

# The method is Owen's bench of 2026-12-05/06 (docs/MEASUREMENTS.md): a streamed answer of 400
# tokens with thinking off, timed from its first token to its last; the same with several sent
# together, as their total over the same window; and three facts at 10, 50 and 90 % of a long
# document, asked for at the end, whose wait for the first token is also the prompt reading
# speed. They run on the load the memory steps already made (no extra load), through the chat
# door an app uses, with the guards still on.
WRITE_TOKENS = 400
AT_ONCE = 4
RECALL_TOKENS = 30_000
RECALL_DEPTHS = (0.10, 0.50, 0.90)
RECALL_REPLY_TOKENS = 120
# What is kept back of the load's context for the questions and the answer.
RECALL_HEADROOM = 1024
RECALL_LEAST = 1024
# The document is sized in characters; English runs about four to a token, so 3.5 leaves room
# under the load's context. What it really came to is the engine's own count.
CHARS_PER_TOKEN = 3.5
# The speed steps all together. Owen's ~15 minutes is for the whole measure, loads included; a
# step that would start after this is skipped, and one still running at it is abandoned.
SPEED_BUDGET_S = 600.0
SPEED_FIGURES = ("write_alone", "write_at_4", "read", "recall")

# How long the hold a measuring load takes on its model lives (POST /v1/holds): longer than a
# whole run, which the unload job ends.
HOLD_TTL_S = 1800.0

WRITE_PROMPT = (
    "Write a long story, at least 600 words, about the lighthouse keeper of a harbour town "
    "and one winter storm. Start at once, with no title."
)

# The three facts and the word in an answer that shows each was found.
RECALL_FACTS = (
    ("The spare key to the lamp room is hidden under the blue heron statue.",
     "Where is the spare key to the lamp room hidden?", "heron"),
    ("The ferry captain's parrot is called Pistachio.",
     "What is the ferry captain's parrot called?", "pistachio"),
    ("The door of the old bell tower is painted saffron yellow.",
     "What colour is the door of the old bell tower?", "saffron"),
)
_WHO = (
    "The keeper", "A fisherman", "The harbour master", "A visiting painter", "The baker",
    "Two children", "The customs clerk", "An old sailor", "The net mender", "A gull",
    "The night watchman",
)
_DID = (
    "walked the length of the quay before dawn and counted the boats.",
    "wrote a long note about the colour of the sky over the headland.",
    "mended a torn sail while the tide went out.",
    "watched the fog roll in from the sea and settle over the market.",
    "carried a basket of bread to the boats tied up at the wall.",
    "complained about the wind and the price of rope.",
    "sat on the steps of the customs house and read the old logbooks.",
    "noticed that the river ran high after the rain in the hills.",
    "trimmed the wick of the great lamp and polished its lens.",
    "heard the bell of the church across the water ring for evening prayers.",
    "saw a ship far out on the horizon that did not come in.",
    "swept the salt from the lamp room floor.",
    "talked with the ferry crew about the storms of past winters.",
)


@dataclass(frozen=True)
class Timed:
    """One streamed chat, timed from when it was sent: seconds to its first token and to its
    last, the tokens the engine counted, and the reply's text."""

    prompt_tokens: int | None
    reply_tokens: int | None
    first_s: float | None
    last_s: float | None
    text: str = ""


def write_rate(timed: Timed) -> float | None:
    """Tokens a second from the first token to the last (the first one's wait is reading)."""
    if (
        timed.reply_tokens is None or timed.reply_tokens < 2 or timed.first_s is None
        or timed.last_s is None or timed.last_s <= timed.first_s
    ):
        return None
    return (timed.reply_tokens - 1) / (timed.last_s - timed.first_s)


def batch_rate(sent: list[tuple[float, Timed]]) -> float | None:
    """The total of several chats sent together, each (when it was sent, its timing): every
    token after each one's first, over the window from the first of them to the last."""
    firsts = [at + t.first_s for at, t in sent if t.first_s is not None]
    lasts = [at + t.last_s for at, t in sent if t.last_s is not None]
    tokens = sum(max(0, (t.reply_tokens or 0) - 1) for _, t in sent)
    if not firsts or not lasts or tokens == 0:
        return None
    window = max(lasts) - min(firsts)
    return None if window <= 0 else tokens / window


def recall_prompt(tokens: int, salt: str) -> str:
    """A harbour log of about `tokens` tokens with the three facts at 10, 50 and 90 % of it,
    then the three questions. No digits in the log: a Qwen tokenizer spends a token on each."""
    chars = int(tokens * CHARS_PER_TOKEN)
    lines: list[str] = []
    length = 0
    index = 0
    while length < chars:
        line = f"{_WHO[index % len(_WHO)]} {_DID[(index * 7) % len(_DID)]}"
        lines.append(line)
        length += len(line) + 1
        index += 1
    count = len(lines)
    for depth, (fact, _, _) in sorted(zip(RECALL_DEPTHS, RECALL_FACTS), reverse=True):
        lines.insert(int(count * depth), fact)
    questions = "\n".join(
        f"{number}. {question}" for number, (_, question, _) in enumerate(RECALL_FACTS, 1)
    )
    return (
        f"Harbour log {salt}. Read the log, then answer the questions after it.\n\n"
        + " ".join(lines)
        + f"\n\nAnswer each question in a few words, one line each.\n{questions}"
    )


def recall_found(text: str) -> int:
    said = text.lower()
    return sum(1 for _, _, word in RECALL_FACTS if word in said)


def take_speeds(
    model: str,
    door: "Door",
    guard: "Guard",
    figures: dict[str, Any],
    notes: list[str],
    *,
    context: int,
    width: int | None,
    step: Callable[[str], None] = lambda text: None,
    cancelled: Callable[[], bool] = lambda: False,
    budget_s: float = SPEED_BUDGET_S,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Writing speed alone and with several at once, prompt reading speed and a three-fact
    recall check, into `figures` (each a card figure without its provenance) and `notes`, as
    each is taken: a guard that stops the engine part way leaves what was taken. A step that
    fails on its own is noted and the next one runs; a guard's stop and a cancel are raised."""
    began = clock()
    salts = iter(range(1, 1_000_000))

    def attempt(name: str, work: Callable[[], None]) -> None:
        _raise_if(cancelled)
        left = budget_s - (clock() - began)
        if left <= 0:
            notes.append(f"{name}: skipped, the speed steps had used their {budget_s:.0f} s")
            return
        step(f"measure {name.replace('_', ' ')}")
        try:
            _bounded(work, guard, deadline_s=left)
        except Cancelled:
            raise
        except Exception as exc:
            if guard.tripped is not None:
                raise
            notes.append(f"{name}: {exc}")

    def write_alone() -> None:
        timed = door.timed_chat(model, f"({next(salts)}) {WRITE_PROMPT}", WRITE_TOKENS)
        rate = write_rate(timed)
        if rate is None:
            notes.append("write_alone: the reply had no tokens to time")
            return
        figures["write_alone"] = {
            "tok_s": round(rate, 1),
            "note": f"one request, {timed.reply_tokens} tokens written, thinking off",
        }

    at_once = AT_ONCE if width is None else max(1, min(AT_ONCE, width))

    def write_at_once() -> None:
        sent: list[tuple[float, Timed]] = []
        failed: list[BaseException] = []
        lock = threading.Lock()
        prompts = [f"({next(salts)}) {WRITE_PROMPT}" for _ in range(at_once)]

        def one(prompt: str) -> None:
            at = clock()
            try:
                timed = door.timed_chat(model, prompt, WRITE_TOKENS)
            except BaseException as exc:
                with lock:
                    failed.append(exc)
                return
            with lock:
                sent.append((at, timed))

        threads = [
            threading.Thread(target=one, args=(prompt,), name="measure-at-once", daemon=True)
            for prompt in prompts
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failed:
            raise failed[0]
        rate = batch_rate(sent)
        if rate is None:
            notes.append("write_at_4: the replies had no tokens to time")
            return
        note = f"{at_once} requests at once, the total, thinking off"
        if at_once < AT_ONCE:
            note += f"; the engine admits {at_once} at a time, so {at_once}, not {AT_ONCE}"
        figures["write_at_4"] = {"tok_s": round(rate, 1), "note": note}

    def recall() -> None:
        size = min(RECALL_TOKENS, context - RECALL_HEADROOM)
        if size < RECALL_LEAST:
            notes.append(f"recall: skipped, a load at {context:,} tokens leaves no room")
            return
        try:
            timed = door.timed_chat(
                model, recall_prompt(size, str(next(salts))), RECALL_REPLY_TOKENS
            )
        except ApiError as exc:
            if guard.tripped is not None or exc.status_code != 400:
                raise
            # Over the load's context after all (a tokenizer denser than the estimate).
            size //= 2
            timed = door.timed_chat(
                model, recall_prompt(size, str(next(salts))), RECALL_REPLY_TOKENS
            )
        tokens = timed.prompt_tokens
        figures["recall"] = {
            "tokens": tokens if tokens is not None else size,
            "found": recall_found(timed.text),
            "of": len(RECALL_FACTS),
            "note": "three facts at 10, 50 and 90 % of a harbour log, asked for at the end",
        }
        if tokens and timed.first_s:
            figures["read"] = {
                "tok_s": round(tokens / timed.first_s, 1),
                "note": f"a {tokens:,}-token prompt, timed to its first token",
            }

    attempt("write_alone", write_alone)
    attempt("write_at_4", write_at_once)
    attempt("recall", recall)


def speed_figures(
    figures: dict[str, Any], notes: list[str], provenance: dict[str, Any]
) -> dict[str, Any]:
    """What a run keeps of its speed steps: each figure with where, when and under what it
    was taken (so a figure kept from an earlier run still says so), and the notes."""
    kept: dict[str, Any] = {
        name: {**figures[name], **provenance} for name in SPEED_FIGURES if name in figures
    }
    kept["notes"] = list(notes)
    return kept


# ---- the run -------------------------------------------------------------------------------


def prompt_text() -> str:
    return PROMPT_PARAGRAPH * PROMPT_REPEATS + "\n\n" + PROMPT_QUESTION


def _hard_cap(machine: Machine, guards: Guards) -> int | None:
    try:
        total = machine.host_memory()[1]
    except accelerator.ProbeError:
        return None
    return memorycap.hard_cap_for(guards.cap_bytes, total)


def _cache_reads(machine: Machine, say: Callable[[str], None]) -> tuple[int | None, int | None]:
    """(cache, mapped) for the model's processes now; a read that fails is said and left
    out, never taken as zero."""
    pids = list(machine.pids())
    found: list[int | None] = []
    for what, reader in (("cache", machine.cache_bytes), ("mapped weights", machine.mapped_bytes)):
        try:
            found.append(reader(pids))
        except accelerator.ProbeError as exc:
            say(f"could not read the model's {what} ({exc}); it is left out")
            found.append(None)
    return found[0], found[1]


def refuse_unless_idle(machine: Machine) -> None:
    reason = machine.idle_reason()
    if reason is not None:
        raise ApiError(
            409,
            "machine_not_idle",
            f"a measurement needs the machine at rest so the baseline is the machine and "
            f"the peak is the model: {reason}. Try again when it is free",
            {"reason": reason},
        )


def refuse_unless_it_fits(plan: Plan, machine: Machine) -> None:
    """The card's own computed need against what is free now. The sanity gate CRU-16 asks
    for is wider (CRU-21); this one only never starts what the fit check would refuse."""
    if plan.need_bytes is None:
        return
    free = machine.free_bytes()
    if plan.need_bytes > free:
        raise ApiError(
            409,
            "measure_will_not_fit",
            f"{plan.model} at {plan.context} tokens needs about {gib_text(plan.need_bytes)} "
            f"by its card and {gib_text(free)} is free here now; not loading it to find "
            "out. Measure at a smaller --context",
            {"need_bytes": plan.need_bytes, "free_bytes": free, "context": plan.context},
        )


def kill_processes(
    pids: Iterable[int], *, escalate: bool = False, deadline_s: float = KILL_DEADLINE_S
) -> bool:
    """End `pids` with SIGTERM, resent every `procgroup.RESEND_SECONDS`. True when they have
    all ended. Past `deadline_s` they are still ending: with `escalate` (a Mac) SIGKILL
    follows; without it never, and False is returned. A process that may hold CUDA is never
    SIGKILLed (crucible/procgroup.py: a killed CUDA process in a WSL2 GPU wait wedges the
    distro until Windows reboots)."""
    mine = os.getpid()
    named = [pid for pid in pids if pid > 0 and pid != mine]
    started = time.monotonic()
    last_sent: float | None = None
    while True:
        if not any(accelerator.process_alive(pid) for pid in named):
            return True
        now = time.monotonic()
        if last_sent is None or now - last_sent >= procgroup.RESEND_SECONDS:
            last_sent = now
            for pid in named:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
        if now - started >= deadline_s:
            break
        time.sleep(0.2)
    if not escalate:
        return False
    hard = getattr(signal, "SIGKILL", signal.SIGTERM)
    for pid in named:
        if accelerator.process_alive(pid):
            try:
                os.kill(pid, hard)
            except OSError:
                pass
    return True


def default_guards(
    machine: Machine, available_bytes: int, *, cap_bytes: int | None, free_floor: float | None
) -> Guards:
    """The cap is what was free when the run began less a margin (the larger of 2 GiB and a
    tenth), never under 1 GiB; the floor is the system's default unless one is given."""
    if cap_bytes is None:
        margin = max(CAP_MARGIN_BYTES, int(available_bytes * CAP_MARGIN_FRACTION))
        cap_bytes = max(CAP_LEAST_BYTES, available_bytes - margin)
    if free_floor is None:
        free_floor = FREE_FLOOR_MAC if machine.backend == "mlx-darwin" else FREE_FLOOR_OTHER
    return Guards(cap_bytes=cap_bytes, free_floor=free_floor)


class Guard:
    """Reads the engine's host memory and the machine's every `GUARD_INTERVAL_S` while a
    run is on, and ends the engine the first time a guard trips. `tripped` says which."""

    def __init__(
        self,
        machine: Machine,
        guards: Guards,
        say: Callable[[str], None],
        interval: float = GUARD_INTERVAL_S,
    ) -> None:
        self._machine = machine
        self._guards = guards
        self._say = say
        self._interval = interval
        self._swap_before: int | None = None
        # Since when the engine's cgroup has sat above its cap (CRU-41).
        self._throttled_since: float | None = None
        self._stop = threading.Event()
        self._complained: set[str] = set()
        self.tripped: Stop | None = None
        # The engine's pids when SIGTERM alone had not ended it by the deadline.
        self.still_ending: list[int] = []
        self._thread = threading.Thread(target=self._loop, name="measure-guard", daemon=True)

    def start(self) -> None:
        try:
            self._swap_before = self._machine.swap_used()
        except accelerator.ProbeError as exc:
            self._complain("swap", exc)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=KILL_DEADLINE_S + 5)

    def _complain(self, what: str, exc: BaseException) -> None:
        if what not in self._complained:
            self._complained.add(what)
            self._say(f"the guard could not read {what} ({exc}); that guard is not watching")

    def check(self) -> Stop | None:
        """One round of reads; the Stop of the first guard that trips, else None."""
        machine, guards = self._machine, self._guards
        pids = list(machine.pids())
        try:
            engine = machine.engine_bytes(pids) if pids else 0
        except accelerator.ProbeError as exc:
            self._complain("the engine's memory", exc)
            engine = 0
        if guards.cap_bytes is not None and engine > guards.cap_bytes:
            return Stop(
                "memory cap", engine, guards.cap_bytes,
                f"the engine held {gib_text(engine, 2)} of host memory, over its "
                f"{gib_text(guards.cap_bytes, 2)} cap",
            )
        try:
            available, total = machine.host_memory()
        except accelerator.ProbeError as exc:
            self._complain("host memory", exc)
            available = total = 0
        if total and available < guards.free_floor * total:
            return Stop(
                "free-memory floor", available, int(guards.free_floor * total),
                f"{gib_text(available, 2)} of {gib_text(total, 2)} free, under the "
                f"{guards.free_floor:.0%} floor",
            )
        try:
            swap = machine.swap_used()
        except accelerator.ProbeError as exc:
            self._complain("swap", exc)
            swap = None
        if swap is not None and self._swap_before is not None:
            grown = swap - self._swap_before
            if grown > guards.swap_growth_bytes:
                return Stop(
                    "swap growth", grown, guards.swap_growth_bytes,
                    f"swap grew by {gib_text(grown, 2)} during the run",
                )
        try:
            level = machine.pressure()
        except accelerator.ProbeError as exc:
            self._complain("memory pressure", exc)
            level = None
        if level is not None and level >= PRESSURE_CRITICAL:
            return Stop("memory pressure", None, None, "the system reports critical pressure")
        return self._throttle_check()

    def _throttle_check(self) -> Stop | None:
        """The engine held above its cap (`memory.high`), the kernel throttling it, every
        round for THROTTLE_TRIP_S. owens-pc, 2026-12-07: vLLM sat throttled at a 3 GiB cap for
        two and a half minutes while its own count (Pss) stayed under the watchdog's cap, so
        no other guard tripped (CRU-41). Cache being reclaimed never keeps it above."""
        try:
            over = self._machine.over_cap()
        except Exception as exc:  # an unreadable reading is no reading, never a trip
            self._complain("the engine's memory cap", exc)
            return None
        now = time.monotonic()
        if not over:
            self._throttled_since = None
            return None
        if self._throttled_since is None:
            self._throttled_since = now
        if now - self._throttled_since < THROTTLE_TRIP_S:
            return None
        return Stop(
            "memory cap", over, self._guards.cap_bytes,
            f"the kernel has held the engine above its memory cap for "
            f"{now - self._throttled_since:.0f} s, throttling it",
        )

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            if self.tripped is None:
                found = self.check()
                if found is None:
                    continue
                self.tripped = found
                self._say(f"stopping the engine: {found.guard}: {found.detail}")
                try:
                    # The engine's own shutdown is not throttled by its cap (CRU-41).
                    memorycap.relax()
                except Exception as exc:
                    self._say(f"could not lift the engine's memory cap: {exc}")
                try:
                    self._machine.on_trip()
                except Exception as exc:
                    self._say(f"could not abort the requests open to the engine: {exc}")
            # Once tripped, every process the engine has is ended as it appears: a guard
            # that trips before the engine is up (a raised floor) must not let it start.
            pids = list(self._machine.pids())
            if pids and not self.still_ending:
                if self._machine.kill(pids) is False:
                    self.still_ending = pids
                    self._say(
                        f"the engine (pid {', '.join(map(str, pids))}) is still ending after "
                        f"{KILL_DEADLINE_S:.0f} s of SIGTERM. It is never SIGKILLed here: "
                        "a killed CUDA process can wedge WSL2 until Windows restarts. Wait "
                        f"for it, or `kill {' '.join(map(str, pids))}` (not -9)"
                    )


def refuse_if_spill_is_on(plan: Plan, environ: "dict[str, str] | os._Environ[str]") -> None:
    """A CUDA engine started with llama.cpp's unified-memory switch on spends system memory
    as if it were VRAM, so a model that does not fit the card would run slow instead of
    failing. A measuring run does not start with it set. (The Windows driver's own sysmem
    fallback is a driver setting Crucible does not change; see docs/MEASUREMENTS.md.)"""
    if plan.backend in (CUDA_LINUX, LLAMA_WINDOWS) and environ.get(UNIFIED_MEMORY_ENV, "0") not in (
        "", "0",
    ):
        raise ApiError(
            409,
            "measure_spill_risk",
            f"{UNIFIED_MEMORY_ENV} is set in this server's environment, which lets a CUDA "
            "engine spill VRAM into system memory; a measurement would read the spill as "
            "the model. Unset it and restart Crucible",
            {"env": UNIFIED_MEMORY_ENV},
        )


def run(
    plan: Plan,
    machine: Machine,
    door: Door,
    *,
    home: Path,
    engine: str,
    engine_build: str,
    launch_flags: tuple[str, ...],
    crucible_version: str,
    step: Callable[[str], None] = lambda text: None,
    cancelled: Callable[[], bool] = lambda: False,
    sample_s: float = SAMPLE_S,
    cap_bytes: int | None = None,
    free_floor: float | None = None,
    guard_interval_s: float = GUARD_INTERVAL_S,
    environ: "dict[str, str] | os._Environ[str] | None" = None,
    weights: "dict[str, Any] | None" = None,
    speed: bool = False,
    speed_only_if_pool: bool = False,
    speed_budget_s: float = SPEED_BUDGET_S,
    hard_cap_bytes: int | None = None,
) -> "Measurement | Limit":
    """Measure `plan` on `machine` through `door`: a Measurement, or a Limit when a guard
    ended the run (a result too; both are kept). Raises ApiError (a refusal), Cancelled, or
    whatever the doors raise; the model is unloaded in every case where it loaded.

    With `speed`, the same load then takes the speed steps (take_speeds) after the memory's
    peak is read, so they do not raise it; with `speed_only_if_pool` too, only when the engine
    said it preallocated its pool (a vLLM load, the climb's only one). A guard that stops the
    engine during them keeps the memory and whatever speeds were taken, not a limit: the
    model fit at this context."""
    if plan.context < MIN_CONTEXT:
        raise ApiError(400, "invalid_request", f"context must be at least {MIN_CONTEXT}")
    step("check the machine is at rest")
    refuse_unless_idle(machine)
    refuse_unless_it_fits(plan, machine)
    refuse_if_spill_is_on(plan, os.environ if environ is None else environ)

    step("take the baseline")
    card_before = None if machine.card_used is None else machine.card_used()
    host_before = machine.host_available()
    guards = default_guards(
        machine, host_before, cap_bytes=cap_bytes, free_floor=free_floor
    )

    def say(message: str) -> None:
        step(message)

    watch = footprints.Watch(
        home=home,
        model=plan.model,
        estimate_bytes=plan.need_bytes or 0,
        card_before=card_before,
        card_used=machine.card_used or (lambda: 0),
        pids=machine.pids,
        working=lambda: True,
        say=say,
        sample_s=sample_s,
        keep_run=False,
    )
    guard = Guard(machine, guards, say, guard_interval_s)
    # `hard_cap_bytes` sets the kernel's cap by itself, for testing it (CRU-26): with the
    # watchdog's cap set high, the cgroup's own out-of-memory kill is what stops the engine.
    hard_cap = hard_cap_bytes if hard_cap_bytes is not None else _hard_cap(machine, guards)
    loaded = False
    engine_kv: tuple[int, int] | None = None
    reply: dict[str, Any] = {}
    peaks: tuple[int | None, int | None] | None = None
    cache: tuple[int | None, int | None] = (None, None)
    figures: dict[str, Any] = {}
    notes: list[str] = []
    took_speeds = False
    try:
        step(f"load {plan.model} at {plan.context} tokens")
        watch.start()
        guard.start()
        loaded = True
        # The engine starts under a cap at the watchdog's (crucible/memorycap.py): past it
        # the kernel throttles the engine, never kills it, and the watchdog SIGTERMs it.
        with memorycap.Armed(hard_cap):
            _bounded(lambda: door.load(plan.model, plan.form, plan.context), guard)
        _raise_if(cancelled)
        if engine == "vllm":
            engine_kv = kv_from_log(machine.engine_log())
        step("serve one chat while sampling")
        reply = _bounded(lambda: door.chat(plan.model, prompt_text(), REPLY_TOKENS), guard)
        _raise_if(cancelled)
        watch.sample()
        peaks = (watch.card_peak, watch.ram_peak)
        cache = _cache_reads(machine, say)
        if speed and (engine_kv is not None or not speed_only_if_pool):
            took_speeds = True
            take_speeds(
                plan.model, door, guard, figures, notes, context=plan.context,
                width=machine.chat_width(), step=step, cancelled=cancelled,
                budget_s=speed_budget_s,
            )
    except Cancelled:
        raise
    except Exception:
        # An engine a guard ended fails the load or the chat; that is the result, not an
        # error. Anything else is an error.
        if guard.tripped is None:
            raise
    finally:
        step(f"unload {plan.model}")
        guard.stop()
        watch.finish()
        left: list[str] = []
        if loaded:
            left = _unload_for_sure(door, machine, plan.model, tripped=guard.tripped is not None)
    now = datetime.now(timezone.utc)
    identity = machine.system()
    if guard.tripped is not None and peaks is None:
        stopped = guard.tripped
        limit = Limit(
            model=plan.model, backend=plan.backend, form=plan.form, context=plan.context,
            guard=stopped.guard, observed_bytes=stopped.observed_bytes,
            limit_bytes=stopped.limit_bytes, detail=stopped.detail, machine=machine.name,
            date=now.date().isoformat(), measured_at=now.isoformat(), engine=engine,
            engine_build=engine_build, launch_flags=launch_flags,
            crucible_version=crucible_version, left_resident=tuple(left), weights=weights,
            os=identity.get("os"), driver=identity.get("driver"),
        )
        keep_limit(home, limit)
        return limit
    assert peaks is not None
    if guard.tripped is not None:
        stopped = guard.tripped
        notes.append(
            f"stopped by {stopped.guard} during the speed steps ({stopped.detail}); the "
            "figures before it are kept"
            + ("" if not left else f"; {', '.join(left)} is left to Crucible's normal stop")
        )
    usage = reply.get("usage") or {}
    measurement = Measurement(
        model=plan.model,
        backend=plan.backend,
        form=plan.form,
        context=plan.context,
        card_bytes=peaks[0],
        # No process found to read is not a model that holds nothing: it is no reading.
        host_bytes=peaks[1] or None,
        card_before_bytes=card_before,
        host_available_before_bytes=host_before,
        reads=watch.reads,
        sample_s=sample_s,
        prompt_tokens=usage.get("prompt_tokens"),
        reply_tokens=usage.get("completion_tokens"),
        basis="measured",
        machine=machine.name,
        date=now.date().isoformat(),
        measured_at=now.isoformat(),
        engine=engine,
        engine_build=engine_build,
        launch_flags=launch_flags,
        crucible_version=crucible_version,
        engine_kv_bytes=None if engine_kv is None else engine_kv[0],
        engine_kv_tokens=None if engine_kv is None else engine_kv[1],
        weights=weights,
        cache_bytes=cache[0],
        mapped_bytes=cache[1],
        os=identity.get("os"),
        driver=identity.get("driver"),
        speed=None if not took_speeds else speed_figures(figures, notes, {
            "basis": "measured", "machine": machine.name, "date": now.date().isoformat(),
            "engine": engine, "engine_build": engine_build, "weights": weights,
            "context": plan.context,
        }),
    )
    if measurement.total_bytes is None:
        raise MeasureError(
            "the card and host memory could not be read during the run; there is nothing "
            "to record"
        )
    keep(home, measurement)
    return measurement


# ---- the climb: fixed cost, per-token cost, the largest context that fits (CRU-22) -------------

# Owen, 2026-12-06: "context has been cracked largely. it isnt really the thing that's dragging
# models down anymore ... so context might not be the lever we need". So the climb is short:
# two loads, the small one at SMALL_CONTEXT and a larger one, and the arithmetic; a third load
# at the computed maximum only when asked. The resident (fixed) cost is the main figure; the
# per-token cost is kept for every model because it is what separates Qwen4's few KB a token
# from a dense model's tens of KB.
SMALL_CONTEXT = 4096
BIG_FACTOR = 4

# What is kept back of what was free when the run began, when the largest context is worked out.
FIT_MARGIN = 0.05

# A card-memory gap between the two loads under this is inside what the card's own reads move
# by from one load to the next, so the per-token cost it gives is marked low confidence and not
# used in place of the manifest's.
LOW_GAP_BYTES = 96 * MIB

# The cost of a token that stands in a fit must be within this factor either way of the
# manifest's; further off, the manifest's stands and the measurement is only shown.
PLAUSIBLE_RATE = (0.25, 4.0)

# Contexts are rounded down to this.
CONTEXT_STEP = 1024

_KV_RESERVED = re.compile(r"reserved ([\d.]+) GiB memory for KV Cache")
_KV_AVAILABLE = re.compile(r"Available KV cache memory: ([\d.]+) GiB")
_KV_TOKENS = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
LOG_TAIL_BYTES = 8 * MIB


def kv_from_log(path: Path | None) -> tuple[int, int] | None:
    """What vLLM says it set aside for its KV pool and for how many tokens, from the last load
    in its log: (bytes, tokens). vLLM preallocates the pool (Crucible sizes it by context), so
    its per-token cost is the engine's own report, not a difference of two memory readings
    (docs/MEASUREMENTS.md, 2026-09-18). None when the log does not say."""
    if path is None:
        return None
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - LOG_TAIL_BYTES))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    reserved = _KV_RESERVED.findall(text) or _KV_AVAILABLE.findall(text)
    tokens = _KV_TOKENS.findall(text)
    if not reserved or not tokens:
        return None
    return int(float(reserved[-1]) * GIB), int(tokens[-1].replace(",", ""))


@dataclass(frozen=True)
class Terms:
    """What two loads say about a model here: the fixed cost (weights and overhead), the cost
    of a token of context, and the largest context that fits what was free."""

    fixed_bytes: int
    kv_bytes_per_token: int
    kv_source: str
    small_context: int
    big_context: int
    small_bytes: int
    big_bytes: int
    confidence: str
    budget_bytes: int
    margin: float
    max_context: int
    limited_by: str
    confirmed: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixed_bytes": self.fixed_bytes,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "kv_source": self.kv_source,
            "small_context": self.small_context,
            "big_context": self.big_context,
            "small_bytes": self.small_bytes,
            "big_bytes": self.big_bytes,
            "confidence": self.confidence,
            "budget_bytes": self.budget_bytes,
            "margin": self.margin,
            "max_context": self.max_context,
            "limited_by": self.limited_by,
            "confirmed": self.confirmed,
        }


def split_fixed(fixed: int, manifest_weights: int | None) -> tuple[int, int]:
    """(weights, overhead) for a fixed cost: a load cannot tell the two apart, so the weights
    are the manifest's where the fixed cost holds them, and the rest is overhead."""
    if manifest_weights is not None and 0 < manifest_weights < fixed:
        return manifest_weights, fixed - manifest_weights
    return max(1, int(fixed * 0.9)), fixed - max(1, int(fixed * 0.9))


def largest_context(fixed: int, per_token: int, budget: int, ceiling: int) -> tuple[int, str]:
    """The most tokens of KV pool whose fixed + per-token cost fits `budget`, at most
    `ceiling`, rounded down to `CONTEXT_STEP`, and what limited it. With a unified pool one
    request may use all of it, so this is also the longest single context."""
    if per_token <= 0 or fixed + per_token * ceiling <= budget:
        return ceiling, "max_context"
    fits = max(0, (budget - fixed) // per_token)
    return (fits // CONTEXT_STEP) * CONTEXT_STEP, "card"


def derive_terms(
    small: Measurement, big: Measurement, *, budget_bytes: int, ceiling_context: int,
    margin: float = FIT_MARGIN, pool_for: Callable[[int], int] = lambda context: context,
    slot_share: int = 1,
) -> Terms:
    """The terms two loads of an engine that allocates by context say: the cost of a token is
    the difference over the pool tokens the two loads hold, the fixed cost what is left."""
    small_total, big_total = small.total_bytes, big.total_bytes
    assert small_total is not None and big_total is not None
    gap = pool_for(big.context) - pool_for(small.context)
    if gap <= 0:
        raise ApiError(
            400, "invalid_request",
            f"loads at {small.context:,} and {big.context:,} tokens take the same KV pool "
            "here (both are at the model's maximum); there is nothing to climb. Ask for a "
            "smaller `context`",
        )
    difference = big_total - small_total
    per_token = max(0, int(difference / gap))
    fixed = max(0, small_total - per_token * pool_for(small.context))
    pool_most, limited = largest_context(fixed, per_token, budget_bytes, ceiling_context)
    return Terms(
        fixed_bytes=fixed, kv_bytes_per_token=per_token, kv_source="difference",
        small_context=small.context, big_context=big.context, small_bytes=small_total,
        big_bytes=big_total, confidence="ok" if difference >= LOW_GAP_BYTES else "low",
        budget_bytes=budget_bytes, margin=margin, max_context=pool_most // slot_share,
        limited_by=limited,
    )


def derive_terms_from_pool(
    point: Measurement, *, budget_bytes: int, ceiling_context: int, margin: float = FIT_MARGIN
) -> Terms:
    """The terms one load of an engine that preallocates its KV pool says (vLLM). Its card use
    is set by `--gpu-memory-utilization` and is the same at any context (2026-12-06, qwen3.5-9b:
    21,712,863,232 B at 4,096 and 21,711,814,656 B at 16,384), so a second load adds nothing.
    What the engine says it set aside, and for how many tokens, is the cost of a token; the
    fixed cost is the card use less that pool."""
    total = point.total_bytes
    assert total is not None and point.engine_kv_bytes and point.engine_kv_tokens
    per_token = int(point.engine_kv_bytes / point.engine_kv_tokens)
    fixed = max(0, total - point.engine_kv_bytes)
    biggest, limited = largest_context(fixed, per_token, budget_bytes, ceiling_context)
    return Terms(
        fixed_bytes=fixed, kv_bytes_per_token=per_token, kv_source="engine log",
        small_context=point.context, big_context=point.context, small_bytes=total,
        big_bytes=total, confidence="ok", budget_bytes=budget_bytes, margin=margin,
        max_context=biggest, limited_by=limited,
    )


def keep_terms(home: Path, model: str, backend: str, form: str | None, terms: Terms) -> None:
    """Add `terms` to this model's kept row (the last run's)."""
    with _LOCK:
        document = _read_all(home)
        row = document.get(_key(model, backend, form))
        if row is None:
            return
        row["terms"] = terms.to_dict()
        path = measurements_path(home)
        writing = path.with_name(path.name + ".writing")
        writing.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(writing, path)


_TERMS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _kept_rows(home: Path) -> dict[str, Any]:
    path = measurements_path(home)
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return {}
    cached = _TERMS_CACHE.get(str(path))
    if cached is not None and cached[0] == stamp:
        return cached[1]
    try:
        document = _read_all(home)
    except (OSError, ValueError):
        return {}
    _TERMS_CACHE[str(path)] = (stamp, document)
    return document


def terms_for(
    home: Path, model: str, backend: str, form: str | None, manifest: Any
) -> Any:
    """This machine's own measured memory terms for the model as a MemoryTerms, to stand in
    the fit and the admission before the manifest's (crucible/manifests.py use_measured_terms),
    or None. Only a run that is measured, of an engine that allocates by context, with a
    per-token cost the two loads separated from noise: a vLLM block states its KV in blocks,
    which one rate cannot say, and a low-confidence rate is no better than the manifest's.

    A run measured under an older engine build (stale, CRU-24) still stands here; its card
    says it is stale. It is this machine's own reading, where the manifest's is another
    machine's or a computation; a newer build is usually no bigger, and refusing a load on a
    guess would be worse than a figure that is a release old. The load's own guards stand
    behind it either way."""
    from .manifests import MemoryTerms

    if manifest is None or manifest.kv_blocks is not None:
        return None
    row = _kept_rows(home).get(_key(model, backend, form))
    terms = None if row is None else row.get("terms")
    if (
        terms is None or row.get("basis") != "measured" or terms["confidence"] != "ok"
        or terms["kv_source"] != "difference" or terms["kv_bytes_per_token"] <= 0
    ):
        return None
    # A rate far from the manifest's is not the same quantity measured better (a load whose
    # pool the climb did not model, 2026-12-06: 5x Qwen4's, and a load refused as too big).
    ratio = terms["kv_bytes_per_token"] / manifest.kv_bytes_per_token
    if not PLAUSIBLE_RATE[0] <= ratio <= PLAUSIBLE_RATE[1]:
        return None
    weights, overhead = split_fixed(terms["fixed_bytes"], manifest.weights_bytes)
    return MemoryTerms(
        weights_bytes=weights, overhead_bytes=overhead,
        kv_bytes_per_token=terms["kv_bytes_per_token"], basis="measured",
        measured_at_context=terms["big_context"],
    )


def terms_snippet(measurement: Measurement, terms: Terms, manifest_weights: int | None) -> str:
    """The [memory] table a person pastes into a shipped manifest for our own measurement."""
    weights, overhead = split_fixed(terms.fixed_bytes, manifest_weights)
    block = f"[backends.{measurement.backend}" + (
        f".forms.memory]  # form {measurement.form}" if measurement.form else ".memory]"
    )
    lines = [
        f"# Measured on {measurement.machine}, {measurement.date}, through Crucible "
        f"{measurement.crucible_version}: loads at {terms.small_context:,} and "
        f"{terms.big_context:,} tokens took {terms.small_bytes:_} and {terms.big_bytes:_} B "
        f"({terms.kv_source}); engine {measurement.engine_build}.",
        f"# Launch flags: {' '.join(measurement.launch_flags) or '(none)'}",
        *_cache_comment(measurement),
        f"# Largest context that fits within {terms.margin:.0%} of what was free: "
        f"{terms.max_context:,} (limited by {terms.limited_by})"
        + ("" if terms.confirmed is None else f"; confirmed by a load: {terms.confirmed}"),
    ]
    if terms.confidence != "ok":
        lines.append("# LOW CONFIDENCE: the two loads differ by less than the reads' noise; "
                     "measure at a larger --context before using this rate")
    lines += [block, f"weights_bytes = {weights}", f"overhead_bytes = {overhead}"]
    if terms.kv_source == "engine log":
        lines.append(
            f"# vLLM states its KV as kv_blocks (tokens, bytes, state_blocks); its log reads "
            f"{terms.kv_bytes_per_token} B per token of the pool it set aside"
        )
    else:
        lines.append(f"kv_bytes_per_token = {terms.kv_bytes_per_token}")
    lines += ['basis = "measured"', f"measured_at_context = {terms.big_context}"]
    return "\n".join(lines)


@dataclass(frozen=True)
class Climb:
    """What a climb found: the measurements it took, the terms they give, and the limit that
    ended it where a guard did."""

    points: tuple[Measurement, ...]
    terms: Terms | None
    limit: Limit | None
    confirmation: "Measurement | Limit | None" = None


def _wait_until_idle(machine: Machine, seconds: float) -> None:
    """The unload that ended one load has returned; the lane takes a moment to say so."""
    deadline = time.monotonic() + seconds
    while machine.idle_reason() is not None and time.monotonic() < deadline:
        time.sleep(0.25)


# The context the speed steps want of the load they run on: room for the recall document.
SPEED_CONTEXT = 32_768


def climb_contexts(
    engine: str, ceiling: int, asked: int | None, *, speed: bool
) -> tuple[int, int | None]:
    """(small, big) contexts of a climb. Without the speed steps, SMALL_CONTEXT and what was
    asked (None: climb's own default). With them, the load they run on is made big enough
    for a recall of RECALL_TOKENS where the model serves it: the larger load, unless asked;
    and for vLLM, whose only load is the small one and whose pool is the same size at any
    context, the small one too (owens-pc 2026-12-07: at 4,096 the recall was 2,457 tokens)."""
    if not speed:
        return SMALL_CONTEXT, asked
    room = min(SPEED_CONTEXT, ceiling)
    if engine == "vllm":
        small = max(SMALL_CONTEXT, min(SPEED_CONTEXT, ceiling // 2) // 1024 * 1024)
        return small, asked
    if asked is not None or room <= SMALL_CONTEXT:
        return SMALL_CONTEXT, asked
    return SMALL_CONTEXT, room


def climb(
    base: Plan,
    machine: Machine,
    door: Door,
    *,
    need_for: Callable[[int], int | None],
    ceiling_context: int,
    small_context: int = SMALL_CONTEXT,
    big_context: int | None = None,
    confirm: bool = False,
    pool_for: Callable[[int], int] = lambda context: context,
    slot_share: int = 1,
    load_context_for: Callable[[int], int] = lambda context: context,
    **run_options: Any,
) -> Climb:
    """Two loads (a small context and a larger one) and the arithmetic; with `confirm`, a
    third at the computed maximum. Every load is a `run`, with the guards running. A run a
    guard stops ends the climb and keeps what had been measured. With `speed` in
    `run_options`, the speed steps run on the climb's last measuring load: the larger one, or
    the only one for an engine that preallocates its pool. A confirming load is a check of
    the arithmetic and takes none, so a confirm that does not fit costs no speeds."""
    speed = bool(run_options.pop("speed", False))
    if big_context is None:
        big_context = min(ceiling_context, BIG_FACTOR * small_context)
    if big_context <= small_context:
        raise ApiError(
            400, "invalid_request",
            f"a climb needs a larger context than {small_context}; {big_context} is not",
        )
    budget = int(machine.free_bytes() * (1 - FIT_MARGIN))

    def plan_at(context: int) -> Plan:
        return replace(base, context=context, need_bytes=need_for(context))

    first = run(
        plan_at(small_context), machine, door, speed=speed, speed_only_if_pool=True,
        **run_options,
    )
    if isinstance(first, Limit):
        return Climb((), None, first)
    if first.engine_kv_bytes and first.engine_kv_tokens:
        # An engine that preallocates its pool says what it set aside: one load is enough.
        terms = derive_terms_from_pool(
            first, budget_bytes=budget, ceiling_context=ceiling_context
        )
        keep_terms(run_options["home"], base.model, base.backend, base.form, terms)
        return Climb((first,), terms, None)
    _wait_until_idle(machine, 30.0)
    second = run(plan_at(big_context), machine, door, speed=speed, **run_options)
    if isinstance(second, Limit):
        return Climb((first,), None, second)
    terms = derive_terms(
        first, second, budget_bytes=budget, ceiling_context=ceiling_context,
        pool_for=pool_for, slot_share=slot_share,
    )
    keep_terms(run_options["home"], base.model, base.backend, base.form, terms)
    if not confirm or terms.max_context <= big_context:
        return Climb((first, second), terms, None)
    _wait_until_idle(machine, 30.0)
    third = run(plan_at(load_context_for(terms.max_context)), machine, door, **run_options)
    terms = replace(terms, confirmed=not isinstance(third, Limit))
    if isinstance(third, Limit):
        return Climb((first, second), terms, third, third)
    keep_terms(run_options["home"], base.model, base.backend, base.form, terms)
    return Climb((first, second, third), terms, None, third)


def _raise_if(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise Cancelled("the measurement was cancelled")


class Abandoned(MeasureError):
    ...


def _bounded(
    call: Callable[[], Any], guard: "Guard", deadline_s: float | None = None
) -> Any:
    """Run a door call on a thread and wait for it, but once a guard has tripped give it
    `ABANDON_AFTER_TRIP_S` to come back by itself, then leave it (it is a daemon thread that
    ends when the server's side of it does) and carry on to record the limit. With
    `deadline_s`, a call still running after that long is left the same way."""
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = call()
        except BaseException as exc:  # handed back to the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=work, name="measure-door", daemon=True)
    thread.start()
    started = time.monotonic()
    tripped_at: float | None = None
    while thread.is_alive():
        thread.join(0.1)
        if guard.tripped is not None:
            tripped_at = tripped_at or time.monotonic()
            if time.monotonic() - tripped_at >= ABANDON_AFTER_TRIP_S:
                raise Abandoned("a door call did not come back after the guard stopped the engine")
        elif deadline_s is not None and time.monotonic() - started >= deadline_s:
            raise Abandoned(f"did not finish within {deadline_s:.0f} s, so it was left")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _unload_for_sure(
    door: Door, machine: Machine, model: str, *, tripped: bool = False
) -> list[str]:
    """Unload what the run loaded, for at most `UNLOAD_WAIT_S`; a load that failed left
    nothing, so an unload that finds nothing is not an error. What is still resident
    afterwards is returned: after a guard it is reported with the limit and left to
    Crucible's normal stop; otherwise it is an error."""
    done = threading.Event()

    def unload() -> None:
        try:
            door.unload(model)
        except (ApiError, OSError):
            pass
        finally:
            done.set()

    threading.Thread(target=unload, name="measure-unload", daemon=True).start()
    done.wait(UNLOAD_WAIT_S)
    left = machine.resident_models()
    if left and not tripped:
        raise MeasureError(
            f"{', '.join(left)} is still resident after the measurement; unload it with "
            "`crucible api job submit` unload-model before anything else loads"
        )
    return left


# ---- the HTTP door -------------------------------------------------------------------------


# The server's refusals that mean the card's own arithmetic says a load does not fit here.
DOES_NOT_FIT_CODES = frozenset({
    "measure_will_not_fit", "context_over_limit", "insufficient_kv_cache", "model_does_not_fit",
})


def refusal_of(exc: Any, what: str) -> ApiError:
    """An HTTP refusal from Crucible as the ApiError it was raised as, code and message."""
    try:
        error = json.loads(exc.read().decode("utf-8", "replace")).get("error") or {}
    except (ValueError, AttributeError, OSError):
        error = {}
    return ApiError(
        exc.code, str(error.get("code") or "refused"),
        f"{what}: {error.get('message') or exc.reason}", error.get("details"),
    )


class HttpDoor:
    """Crucible's doors over HTTP: the job queue for the load and unload, the chat door for
    the chat. The same door whether the caller is the server's own measure task (over
    loopback) or a client on the machine."""

    CHAT_PATH = "/v1/openai/chat/completions"

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def _job(self, body: dict[str, Any]) -> dict[str, Any]:
        import urllib.error

        from .client.transport import call, follow

        try:
            accepted = call(self._connection, "POST", "/v1/jobs", json_body=body)
        except urllib.error.HTTPError as exc:
            # A load the server refuses at the door (context_over_limit: the card's own
            # arithmetic) is a refusal by name, not a broken request (owens-pc 2026-12-07,
            # qwen3.5-9b-vl at 16,384 on a card that affords 14,256).
            raise refusal_of(exc, f"{body['type']} {body.get('model')}") from None
        job_id = accepted["job_id"]
        for _ in follow(self._connection, f"/v1/jobs/{job_id}/events"):
            pass
        state = call(self._connection, "GET", f"/v1/jobs/{job_id}")
        if state.get("status") != "done":
            error = state.get("error") or {}
            raise ApiError(
                409,
                str(error.get("code") or "job_failed"),
                f"{body['type']} {body.get('model')}: "
                f"{error.get('message') or state.get('status')}",
            )
        return state

    def load(self, model: str, form: str | None, context: int) -> dict[str, Any]:
        """Hold the model (POST /v1/holds), then load it. Without the hold Crucible unloads
        a model the moment its last chat finishes, so every chat after the first loaded it
        again at its default context, and the reading speed timed a load (owens-pc,
        2026-12-07: qwen3.5-9b "read" 43.9 tok/s, four engine starts in one run). The
        unload job ends the hold; a load that fails releases it."""
        from .client.transport import call

        params: dict[str, Any] = {"context": context}
        if form is not None:
            params["form"] = form
        hold = call(
            self._connection, "POST", "/v1/holds",
            json_body={"model": model, "client": "crucible measure", "ttl_s": HOLD_TTL_S},
        )
        try:
            return self._job({"type": "load-model", "model": model, "params": params})
        except BaseException:
            try:
                call(self._connection, "DELETE", f"/v1/holds/{hold['hold_id']}")
            except Exception:  # it may already have ended with the load; it lapses anyway
                pass
            raise

    def chat(self, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
        from .client.transport import call

        return call(
            self._connection,
            "POST",
            self.CHAT_PATH,
            json_body={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def timed_chat(self, model: str, prompt: str, max_tokens: int) -> Timed:
        """The chat streamed through the same door, timed from when it was sent to its first
        token and its last; the usage is the engine's own count where it sends one (asked
        for with `stream_options.include_usage`), else the content frames are counted."""
        import urllib.error

        from .client.transport import chat_frames

        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        sent = time.monotonic()
        first: float | None = None
        last: float | None = None
        frames = 0
        usage: dict[str, Any] = {}
        text: list[str] = []
        try:
            for frame in chat_frames(self._connection, self.CHAT_PATH, body, None):
                if frame.get("usage"):
                    usage = frame["usage"]
                for choice in frame.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content")
                    if piece:
                        now = time.monotonic() - sent
                        first = now if first is None else first
                        last = now
                        frames += 1
                        text.append(delta.get("content") or "")
        except urllib.error.HTTPError as exc:
            raise ApiError(
                exc.code, "chat_refused", exc.read().decode("utf-8", "replace")[:500]
            ) from None
        return Timed(
            prompt_tokens=usage.get("prompt_tokens"),
            reply_tokens=usage.get("completion_tokens") or frames or None,
            first_s=first,
            last_s=last,
            text="".join(text),
        )

    def unload(self, model: str) -> None:
        self._job({"type": "unload-model", "model": model})


# ---- the machine, read with this system's own counts -----------------------------------------


def resident_chat_width(resident: Any) -> int | None:
    """How many chats the resident model's engine admits at once, as the chat queue counts
    it (engines.chat_admission over the args it was started with); None for no limit or no
    model."""
    if resident is None:
        return None
    from .engines import chat_admission
    from .errors import EngineError

    try:
        return chat_admission(resident.engine, resident.engine_args)[0]
    except EngineError:  # an engine that states no width is sent the full AT_ONCE
        return None


def machine_here(
    *,
    name: str,
    backend: str,
    pids: Callable[[], Iterable[int]],
    idle_reason: Callable[[], str | None],
    resident_models: Callable[[], list[str]],
    on_trip: Callable[[], None] = lambda: None,
    engine_log: Callable[[], Path | None] = lambda: None,
    chat_width: Callable[[], int | None] = lambda: None,
) -> Machine:
    has_card = backend in (CUDA_LINUX, LLAMA_WINDOWS)

    def card_used() -> int:
        free, total = accelerator.probe_vram()
        return total - free

    def free_bytes() -> int:
        if has_card:
            return accelerator.probe_vram()[0]
        return procmemory.host_memory()[0]

    return Machine(
        name=name,
        backend=backend,
        card_used=card_used if has_card else None,
        free_bytes=free_bytes,
        pids=pids,
        host_available=lambda: procmemory.host_memory()[0],
        idle_reason=idle_reason,
        resident_models=resident_models,
        on_trip=on_trip,
        engine_log=engine_log,
        chat_width=chat_width,
        system=system_identity,
        kill=lambda pids: kill_processes(pids, escalate=backend == "mlx-darwin"),
    )

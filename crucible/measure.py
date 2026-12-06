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

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from . import accelerator, footprints, procmemory
from .backend import CUDA_LINUX, LLAMA_WINDOWS
from .errors import ApiError, CrucibleError
from .memorybudget import gib_text

MEASUREMENTS_NAME = "measurements.json"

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


class MeasureError(CrucibleError):
    ...


class Cancelled(MeasureError):
    ...


class Door(Protocol):
    """Crucible's own doors, as an app uses them. `load` and `unload` return when the job
    has ended; every refusal is an ApiError or raises."""

    def load(self, model: str, form: str | None, context: int) -> dict[str, Any]: ...

    def chat(self, model: str, prompt: str, max_tokens: int) -> dict[str, Any]: ...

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "form": self.form,
            "context": self.context,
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
        }

    @property
    def total_bytes(self) -> int | None:
        """The model's whole take: the card's rise where there is a card, else host memory
        (a Mac's one pool)."""
        return self.card_bytes if self.card_bytes is not None else self.host_bytes


# ---- the record beside footprints.json -----------------------------------------------------

_LOCK = threading.Lock()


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
        document[_key(measurement.model, measurement.backend, measurement.form)] = (
            measurement.to_dict()
        )
        path = measurements_path(home)
        path.parent.mkdir(parents=True, exist_ok=True)
        writing = path.with_name(path.name + ".writing")
        writing.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(writing, path)


def read(home: Path, model: str, backend: str, form: str | None) -> dict[str, Any] | None:
    try:
        with _LOCK:
            return _read_all(home).get(_key(model, backend, form))
    except (OSError, ValueError):
        return None


def measured_memory(row: dict[str, Any]) -> dict[str, Any]:
    """The part of a kept run an API card carries (`card.measured_memory`)."""
    return {
        key: row.get(key)
        for key in (
            "basis", "machine", "date", "context", "card_bytes", "host_bytes",
            "engine", "engine_build", "launch_flags", "crucible_version",
        )
    }


def merge_card(
    home: Path, model: str, backend: str, form: str | None, card: dict[str, Any] | None
) -> dict[str, Any] | None:
    """`card` (a manifest card's dict, or None) with this machine's own measurement of the
    model's memory laid over it as `measured_memory`; `card` unchanged where nothing is
    measured here. This machine's figure stands before the manifest's."""
    row = read(home, model, backend, form)
    if row is None:
        return card
    base = card if card is not None else {
        "write_alone": None, "write_at_4": None, "read": None, "recall": None,
    }
    return {**base, "measured_memory": measured_memory(row)}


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
        f"# For {where}: memory_bytes_estimate = {total}"
        " (its [memory] terms need a second context to split)",
    ]) if total is not None else "# nothing was read; no figure to paste"


# ---- the run -------------------------------------------------------------------------------


def prompt_text() -> str:
    return PROMPT_PARAGRAPH * PROMPT_REPEATS + "\n\n" + PROMPT_QUESTION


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
) -> Measurement:
    """Measure `plan` on `machine` through `door`. Raises ApiError (a refusal), Cancelled,
    or whatever the doors raise; the model is unloaded in every case where it loaded."""
    if plan.context < MIN_CONTEXT:
        raise ApiError(400, "invalid_request", f"context must be at least {MIN_CONTEXT}")
    step("check the machine is at rest")
    refuse_unless_idle(machine)
    refuse_unless_it_fits(plan, machine)

    step("take the baseline")
    card_before = None if machine.card_used is None else machine.card_used()
    host_before = machine.host_available()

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
    loaded = False
    reply: dict[str, Any] = {}
    try:
        step(f"load {plan.model} at {plan.context} tokens")
        watch.start()
        loaded = True
        door.load(plan.model, plan.form, plan.context)
        _raise_if(cancelled)
        step("serve one chat while sampling")
        reply = door.chat(plan.model, prompt_text(), REPLY_TOKENS)
        _raise_if(cancelled)
        watch.sample()
    finally:
        step(f"unload {plan.model}")
        watch.finish()
        if loaded:
            _unload_for_sure(door, machine, plan.model)
    usage = reply.get("usage") or {}
    now = datetime.now(timezone.utc)
    measurement = Measurement(
        model=plan.model,
        backend=plan.backend,
        form=plan.form,
        context=plan.context,
        card_bytes=watch.card_peak,
        # No process found to read is not a model that holds nothing: it is no reading.
        host_bytes=watch.ram_peak or None,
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
    )
    if measurement.total_bytes is None:
        raise MeasureError(
            "the card and host memory could not be read during the run; there is nothing "
            "to record"
        )
    keep(home, measurement)
    return measurement


def _raise_if(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise Cancelled("the measurement was cancelled")


def _unload_for_sure(door: Door, machine: Machine, model: str) -> None:
    """Unload what the run loaded; a load that failed left nothing, so an unload that
    finds nothing is not an error. What is still resident afterwards is said."""
    try:
        door.unload(model)
    except (ApiError, OSError):
        pass
    left = machine.resident_models()
    if left:
        raise MeasureError(
            f"{', '.join(left)} is still resident after the measurement; unload it with "
            "`crucible api job submit` unload-model before anything else loads"
        )


# ---- the HTTP door -------------------------------------------------------------------------


class HttpDoor:
    """Crucible's doors over HTTP: the job queue for the load and unload, the chat door for
    the chat. The same door whether the caller is the server's own measure task (over
    loopback) or a client on the machine."""

    CHAT_PATH = "/v1/openai/chat/completions"

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def _job(self, body: dict[str, Any]) -> dict[str, Any]:
        from .client.transport import call, follow

        accepted = call(self._connection, "POST", "/v1/jobs", json_body=body)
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
        params: dict[str, Any] = {"context": context}
        if form is not None:
            params["form"] = form
        return self._job({"type": "load-model", "model": model, "params": params})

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

    def unload(self, model: str) -> None:
        self._job({"type": "unload-model", "model": model})


# ---- the machine, read with this system's own counts -----------------------------------------


def machine_here(
    *,
    name: str,
    backend: str,
    pids: Callable[[], Iterable[int]],
    idle_reason: Callable[[], str | None],
    resident_models: Callable[[], list[str]],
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
    )

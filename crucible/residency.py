from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator

from . import accelerator, footprints, procmemory, relays
from .accelerator import (
    ProcessIdentity,
    ask_pid_to_stop,
    forget_leftover,
    leftovers,
    note_leftover,
    process_alive,
    process_identity,
)
from .backend import CUDA_LINUX, LLAMA_WINDOWS
from .cardkinds import (
    KIND_ALIGN,
    KIND_AUDIO,
    KIND_DENOISE,
    KIND_IMAGE,
    KIND_LLM,
    KIND_NOUNS,
    KIND_SCORE,
    KIND_SEGMENT,
    KIND_TTS,
    KIND_VIDEO,
)
from .clock import utcnow
from .config import Config
from .engines import (
    STOP_TIMEOUT_SECONDS,
    EngineError,
    NarratorEngine,
    SubprocessEngine,
    engine_log_path,
)
from .errors import ApiError, JobError
from .events import CARD, EventHub
from .manifests import NO_DEFAULTS, ModelDefaults, fingerprint
from .workers import WorkerSession

__all__ = [
    "CLEARANCE_MARGIN_SECONDS",
    "CLEARANCE_TIMEOUT_SECONDS",
    "DEFAULT_READY_TIMEOUT_SECONDS",
    "DyingResident",
    "Occupant",
    "Residency",
    "Resident",
    "ResidentAligner",
    "ResidentAudio",
    "ResidentImage",
    "ResidentModel",
    "ResidentScorer",
    "ResidentSegmenter",
    "ResidentSeparator",
    "ResidentVideo",
    "ResidentVoice",
    "describe_resident",
    "resident_record_path",
    "say_to",
    "stop_budget_of",
]

DEFAULT_READY_TIMEOUT_SECONDS = 900.0

CLEARANCE_MARGIN_SECONDS = 30.0

CLEARANCE_TIMEOUT_SECONDS = STOP_TIMEOUT_SECONDS + CLEARANCE_MARGIN_SECONDS

RESIDENT_RECORD_NAME = "resident.json"

LEFTOVER_POLL_SECONDS = 1.0


def resident_record_path(home: Path) -> Path:
    return Path(home) / "run" / RESIDENT_RECORD_NAME


def stop_budget_of(engine: object) -> float:
    return float(getattr(engine, "stop_budget_seconds", STOP_TIMEOUT_SECONDS))


@dataclass(frozen=True)
class ResidentModel:
    kind = KIND_LLM

    model_id: str
    backend: str
    engine: str
    engine_model_name: str
    base_url: str
    port: int
    revision: str
    max_model_len: int
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    engine_args: tuple[str, ...]
    defaults: ModelDefaults = NO_DEFAULTS
    keeps_calls_together: bool = False
    # Which form of the model's block is on the card (docs/FITS-AND-THE-CARD.md section 8);
    # None for a block with one form.
    form: str | None = None

    @property
    def id(self) -> str:
        return self.model_id

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.model_id, self.revision)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "backend": self.backend,
            "engine": self.engine,
            "engine_model_name": self.engine_model_name,
            "base_url": self.base_url,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "max_model_len": self.max_model_len,
            "defaults": self.defaults.to_dict(),
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
            "form": self.form,
        }


def serves_model(resident: Any, model: str, form: str | None = None) -> bool:
    """Whether the resident model answers a call for `model`: the same id, and, where the
    call names a form, that form. A call naming no form takes whichever form is on the
    card; naming another form is a reload, as naming another model is."""
    return (
        resident is not None
        and resident.model_id == model
        and (form is None or resident.form == form)
    )


@dataclass(frozen=True)
class ResidentVoice:
    kind = KIND_TTS

    voice_id: str
    backend: str
    narrator_engine: str
    revision: str
    fingerprint: str
    sample_rate: int
    max_chars: int | None
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    keeps_calls_together: bool = False
    reference: dict[str, Any] | None = None
    # The config's [tts.<engine>] numbers this voice's engine was started with
    # (memory_bytes_estimate, max_num_seqs, mem_fraction, context_length): Settings
    # compares them with the file to say a voice on the card is running older ones.
    levers: dict[str, Any] | None = None
    # A Drama 3 adapter voice: the adapter directory the engine runs and the base directory
    # under it. Another adapter voice with the same `base`, backend and levers is swapped in
    # place instead of reloaded (jobs/tts/common.py try_swap_voice).
    adapter: str | None = None
    base: str | None = None

    @property
    def id(self) -> str:
        return self.voice_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice": self.voice_id,
            "backend": self.backend,
            "narrator_engine": self.narrator_engine,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "sample_rate": self.sample_rate,
            "max_chars": self.max_chars,
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
            "reference": self.reference,
        }


@dataclass(frozen=True)
class ResidentAligner:
    kind = KIND_ALIGN

    aligner_id: str
    backend: str
    revision: str
    fingerprint: str
    device: str
    dtype: str
    max_audio_s: float
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    keeps_calls_together: bool = False

    @property
    def id(self) -> str:
        return self.aligner_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "aligner": self.aligner_id,
            "backend": self.backend,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "device": self.device,
            "dtype": self.dtype,
            "max_audio_s": self.max_audio_s,
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
        }


@dataclass(frozen=True)
class ResidentSeparator:
    kind = KIND_DENOISE

    separator_id: str
    backend: str
    model_filename: str
    revision: str
    fingerprint: str
    sample_rate: int
    use_autocast: bool
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    keeps_calls_together: bool = False

    @property
    def id(self) -> str:
        return self.separator_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "separator": self.separator_id,
            "backend": self.backend,
            "model_filename": self.model_filename,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "sample_rate": self.sample_rate,
            "use_autocast": self.use_autocast,
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
        }


@dataclass(frozen=True)
class ResidentImage:
    kind = KIND_IMAGE

    model_id: str
    backend: str
    engine: str
    revision: str
    fingerprint: str
    device: str
    dtype: str
    versions: dict[str, Any]
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    keeps_calls_together: bool = False

    @property
    def id(self) -> str:
        return self.model_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_model": self.model_id,
            "backend": self.backend,
            "engine": self.engine,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "device": self.device,
            "dtype": self.dtype,
            "versions": dict(self.versions),
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
        }


@dataclass(frozen=True)
class ResidentAudio:
    kind = KIND_AUDIO

    model_id: str
    backend: str
    engine: str
    revision: str
    fingerprint: str
    device: str
    dtype: str
    versions: dict[str, Any]
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    keeps_calls_together: bool = False

    @property
    def id(self) -> str:
        return self.model_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_model": self.model_id,
            "backend": self.backend,
            "engine": self.engine,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "device": self.device,
            "dtype": self.dtype,
            "versions": dict(self.versions),
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
        }


@dataclass(frozen=True)
class ResidentSegmenter:
    kind = KIND_SEGMENT

    model_id: str
    backend: str
    engine: str
    revision: str
    fingerprint: str
    device: str
    dtype: str
    versions: dict[str, Any]
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    keeps_calls_together: bool = False

    @property
    def id(self) -> str:
        return self.model_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_model": self.model_id,
            "backend": self.backend,
            "engine": self.engine,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "device": self.device,
            "dtype": self.dtype,
            "versions": dict(self.versions),
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
        }



@dataclass(frozen=True)
class ResidentVideo:
    kind = KIND_VIDEO

    model_id: str
    backend: str
    engine: str
    revision: str
    fingerprint: str
    device: str
    dtype: str
    versions: dict[str, Any]
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    keeps_calls_together: bool = False

    @property
    def id(self) -> str:
        return self.model_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_model": self.model_id,
            "backend": self.backend,
            "engine": self.engine,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "device": self.device,
            "dtype": self.dtype,
            "versions": dict(self.versions),
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
        }


@dataclass(frozen=True)
class ResidentScorer:
    kind = KIND_SCORE

    model_id: str
    backend: str
    engine: str
    revision: str
    fingerprint: str
    device: str
    dtype: str
    versions: dict[str, Any]
    memory_bytes_estimate: int
    log_path: Path
    loaded_at: str
    keeps_calls_together: bool = False

    @property
    def id(self) -> str:
        return self.model_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_model": self.model_id,
            "backend": self.backend,
            "engine": self.engine,
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "device": self.device,
            "dtype": self.dtype,
            "versions": dict(self.versions),
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "log_path": str(self.log_path),
            "loaded_at": self.loaded_at,
        }


# Every resident carries `keeps_calls_together`: what its manifest declared
# (`keep_calls_together` in [model]; only audio manifests declare it so far). The queue
# reads it to run the queued calls on it back to back before anything that would take it
# off the card (crucible/keeptogether.py).
Resident = (
    ResidentModel
    | ResidentVoice
    | ResidentAligner
    | ResidentSeparator
    | ResidentImage
    | ResidentAudio
    | ResidentSegmenter
    | ResidentVideo
    | ResidentScorer
)


@dataclass(frozen=True)
class DyingResident:
    subject_id: str
    kind: str
    engine: SubprocessEngine | None
    session: WorkerSession | None
    pids: frozenset[int]
    since: str
    log_path: Path | None = None
    engine_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.subject_id,
            "since": self.since,
            "pids": sorted(self.pids),
        }

    def change(self) -> dict[str, Any]:
        return {
            **_card_change(self.subject_id, self.kind, self.engine_name),
            "since": self.since,
            "pids": sorted(self.pids),
        }


def engine_name(resident: "Resident") -> str | None:
    """The engine serving `resident`, by name: an aligner or a separator is a worker
    session with no named engine, so None."""
    if isinstance(resident, ResidentVoice):
        return resident.narrator_engine
    if isinstance(resident, (ResidentAligner, ResidentSeparator)):
        return None
    return resident.engine


def _card_change(subject_id: str, kind: str | None, engine: str | None) -> dict[str, Any]:
    return {"subject": subject_id, "kind": kind, "engine": engine}


@dataclass(frozen=True)
class Occupant:
    resident: Resident
    engine: SubprocessEngine | None = None
    session: WorkerSession | None = None
    base_url: str | None = None

    @property
    def pids(self) -> frozenset[int]:
        pids: frozenset[int] = frozenset()
        if self.engine is not None:
            pids |= self.engine.pids
        if self.session is not None:
            pids |= self.session.pids
        return pids

    def stop(self) -> None:
        if self.engine is not None:
            self.engine.stop()
        if self.session is not None:
            self.session.stop()


def say_to(on_progress: Callable[[str], None] | None) -> Callable[[str], None]:
    def say(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    return say


def describe_resident(residency: "Residency", kind: str, absent: str) -> str:
    resident = residency.resident
    if resident is None:
        return absent
    if resident.kind == kind:
        return f"{resident.id!r} is"
    return f"the resident {KIND_NOUNS[resident.kind]} is {resident.id!r}"


class Residency:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._resident: Resident | None = None
        # What the resident's load took off the card, read from the card itself (cuda-linux
        # only): the manifest's estimate is not what an engine holds once it sizes itself
        # to the card (vLLM's KV pool takes the free room, so qwen3.5-4b-bside's 13.4 GB
        # estimate held 19 GB). None where nothing was measured.
        self._measured: int | None = None
        # The resident's footprint as it serves (crucible/footprints.py): what it holds on
        # the card and in host memory at its highest, kept per machine once it has served.
        self._watch: footprints.Watch | None = None
        # Whether Crucible has work in flight: set by the app from its store, its calls and
        # its streams; a footprint is kept only from a residency that served work.
        self.working: Callable[[], bool] = lambda: False
        self._engine: SubprocessEngine | None = None
        self._session: WorkerSession | None = None
        self._dying: DyingResident | None = None
        self._warming: str | None = None
        self._warming_kind: str | None = None
        self.events = EventHub()
        self._claim: str | None = None
        self._claim_thread: int | None = None
        self._claim_clears = False
        self._cleared: str | None = None
        self._claim_lock = threading.Condition()
        self._asking_again = threading.Lock()
        self._record_lock = threading.Lock()


    @property
    def claimed_by(self) -> str | None:
        return self._claim

    @contextmanager
    def claimed(self, holder: str, *, may_mutate: bool) -> Iterator[None]:
        self.claim(holder, may_mutate=may_mutate)
        try:
            yield
        finally:
            self.release(holder)

    def claim(self, holder: str, *, may_mutate: bool, clears: bool = False) -> None:
        self.refuse_if_stopping(f"give the card to {holder!r}")
        with self._claim_lock:
            if self._claim is not None:
                raise JobError(
                    "engine_in_use",
                    f"the resident engine is held by {self._claim!r} and "
                    f"{holder!r} cannot have it at the same time. narrator has "
                    "one stdin and one stdout, so two conversations on it read "
                    "each other's replies",
                )
            self._claim = holder
            self._claim_thread = threading.get_ident() if may_mutate else None
            self._claim_clears = clears

    def release(self, holder: str) -> None:
        with self._claim_lock:
            if self._claim != holder:
                raise JobError(
                    "engine_in_use",
                    f"{holder!r} tried to release the card, which is held by "
                    f"{self._claim!r}",
                )
            self._claim = None
            self._claim_thread = None
            self._claim_clears = False
            self._claim_lock.notify_all()


    def being_cleared(self, subject_id: str) -> bool:
        with self._claim_lock:
            return self._being_cleared(subject_id)

    def _being_cleared(self, subject_id: str) -> bool:
        resident = self._resident
        if resident is None:
            return self._cleared == subject_id
        return self._claim_clears and resident.id == subject_id

    def clearance_timeout(self) -> float:
        dying = self._dying
        engine = self._engine or (None if dying is None else dying.engine)
        budget = getattr(engine, "stop_budget_seconds", None)
        if budget is None:
            return CLEARANCE_TIMEOUT_SECONDS
        return float(budget) + CLEARANCE_MARGIN_SECONDS

    def await_clearance(
        self, subject_id: str, *, timeout: float | None = None
    ) -> bool:
        if timeout is None:
            timeout = self.clearance_timeout()
        with self._claim_lock:
            if not self._being_cleared(subject_id):
                return False

            def wedged(holder: str | None) -> Exception:
                return JobError(
                    "engine_in_use",
                    f"waited {timeout:.0f}s for the card to be cleared of "
                    f"{subject_id!r} and it has not been. It is still held "
                    f"by {holder!r}, which is longer than the engine's "
                    "own SIGTERM deadline: something is wedged, and "
                    "unloading on top of it would make it worse",
                )

            self._wait_out_clearance(timeout, wedged)
            return self._resident is None and self._cleared == subject_id


    def _clearing_elsewhere(self) -> bool:
        return self._claim_clears and self._claim_thread != threading.get_ident()

    def _wait_out_clearance(
        self, timeout: float, wedged: Callable[[str | None], Exception]
    ) -> None:
        deadline = time.monotonic() + timeout
        while self._clearing_elsewhere():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise wedged(self._claim)
            self._claim_lock.wait(remaining)

    def await_settled(self, what: str, *, timeout: float) -> None:
        with self._claim_lock:

            def wedged(holder: str | None) -> Exception:
                return ApiError(
                    409,
                    "engine_in_use",
                    f"{what} waited {timeout:.0f}s for the settlement to finish "
                    f"clearing the card and it has not. The card is still held "
                    f"by {holder!r}, which is longer than the engine's own "
                    "SIGTERM deadline: something is wedged, and starting work on "
                    "top of an engine that will not stop would make it worse",
                    {"held_by": holder},
                )

            self._wait_out_clearance(timeout, wedged)

    @asynccontextmanager
    async def settled_for(
        self,
        what: str,
        *,
        same_intent: Callable[[], bool] | None = None,
    ) -> AsyncIterator[None]:
        timeout = self.clearance_timeout()
        deadline = time.monotonic() + timeout
        while True:
            self._claim_lock.acquire()
            if not self._clearing_elsewhere():
                break
            if same_intent is not None and same_intent():
                break
            self._claim_lock.release()
            await asyncio.to_thread(
                self.await_settled,
                what,
                timeout=max(0.0, deadline - time.monotonic()),
            )
        try:
            yield
        finally:
            self._claim_lock.release()

    def claim_to_clear(self, holder: str, *, held: Callable[[], object]) -> bool:
        with self._claim_lock:
            if held() is not None:
                return False
            if self._resident is None or self._claim is not None:
                return False
            self.claim(holder, may_mutate=True, clears=True)
            return True

    def refuse_if_claimed(self, what: str) -> None:
        holder = self._claim
        if holder is None:
            return
        raise ApiError(
            409,
            "engine_in_use",
            f"{what} needs the card, which is held by {holder!r}. The card has "
            "one holder at a time, and both ways past that are damage: narrator "
            "has one stdin and one stdout, so a second conversation reads the "
            "first one's replies, and a job that loads or unloads would take the "
            "engine off the card mid-sentence",
            {"held_by": holder},
        )

    def _refuse_mutation_if_claimed(self, what: str) -> None:
        holder = self._claim
        if holder is not None and self._claim_thread != threading.get_ident():
            raise JobError(
                "engine_in_use",
                f"cannot {what}: the resident engine is held by {holder!r}. "
                "Taking it off the card now would end that conversation "
                "mid-sentence",
            )

    def refuse_if_stopping(self, what: str) -> None:
        dying = self._dying
        if dying is None:
            return
        if not self._still_running(dying):
            self._let_go_of(dying)
            return
        second_stop: Exception | None = None
        if self._asking_again.acquire(blocking=False):
            try:
                self._stop_the_dying()
            except Exception as exc:
                second_stop = exc
            finally:
                self._asking_again.release()
                self._record_residents()
        dying = self._dying
        if dying is None:
            return
        running = self._still_running(dying)
        if not running:
            self._let_go_of(dying)
            return
        pids = " ".join(str(pid) for pid in running)
        log = "its log" if dying.log_path is None else str(dying.log_path)
        said = "" if second_stop is None else f" The second stop said: {second_stop}"
        raise JobError(
            "engine_still_stopping",
            f"cannot {what}: {dying.subject_id} (the {KIND_NOUNS[dying.kind]} "
            f"that was resident) was asked to stop at {dying.since}, and asked "
            f"again just now, and pid(s) {pids} are still running on the card. "
            "Crucible does not SIGKILL a process holding CUDA — that wedges "
            "WSL2 until Windows reboots — and loading now would put a second "
            f"engine on a card that is already full. Run `kill {pids}` (never "
            "-9) and try again once it has exited; Crucible notices the exit "
            f"by itself, no restart needed. Why it hangs is in {log}.{said}",
        )

    @staticmethod
    def _still_running(dying: DyingResident) -> list[int]:
        return sorted(pid for pid in dying.pids if process_alive(pid))

    def _let_go_of(self, dying: DyingResident) -> None:
        if self._dying is not dying:
            return
        self._dying = None
        self.events.publish(CARD, "card.unloaded", dying.change())
        print(
            f"crucible: {dying.subject_id}'s pid(s) {sorted(dying.pids)} have "
            f"exited since the stop at {dying.since}; the card is free again",
            file=sys.stderr,
        )
        self._record_residents()


    @property
    def resident(self) -> Resident | None:
        return self._resident

    @property
    def resident_id(self) -> str | None:
        return None if self._resident is None else self._resident.id

    @property
    def resident_kind(self) -> str | None:
        return None if self._resident is None else self._resident.kind

    @property
    def engine_exit_code(self) -> int | None:
        engine = self._engine
        if engine is None or not isinstance(self._resident, ResidentModel):
            return None
        return engine.exit_code

    @property
    def resident_model(self) -> ResidentModel | None:
        return self._resident if isinstance(self._resident, ResidentModel) else None

    @property
    def resident_voice(self) -> ResidentVoice | None:
        return self._resident if isinstance(self._resident, ResidentVoice) else None

    @property
    def voice_engine(self) -> NarratorEngine | None:
        if not isinstance(self._resident, ResidentVoice):
            return None
        engine = self._engine
        if not isinstance(engine, NarratorEngine):
            raise EngineError(
                f"a voice is resident but the engine holding the card is "
                f"{type(engine).__name__}, not a narrator"
            )
        return engine

    @property
    def resident_aligner(self) -> ResidentAligner | None:
        return self._resident if isinstance(self._resident, ResidentAligner) else None

    @property
    def aligner_session(self) -> "WorkerSession | None":
        return None if self.resident_aligner is None else self._session

    @property
    def resident_separator(self) -> ResidentSeparator | None:
        return (
            self._resident if isinstance(self._resident, ResidentSeparator) else None
        )

    @property
    def separator_session(self) -> "WorkerSession | None":
        return None if self.resident_separator is None else self._session

    @property
    def resident_image(self) -> ResidentImage | None:
        return self._resident if isinstance(self._resident, ResidentImage) else None

    @property
    def image_session(self) -> "WorkerSession | None":
        return None if self.resident_image is None else self._session

    @property
    def resident_audio(self) -> ResidentAudio | None:
        return self._resident if isinstance(self._resident, ResidentAudio) else None

    @property
    def audio_session(self) -> "WorkerSession | None":
        return None if self.resident_audio is None else self._session

    @property
    def resident_segmenter(self) -> ResidentSegmenter | None:
        return self._resident if isinstance(self._resident, ResidentSegmenter) else None

    @property
    def segment_session(self) -> "WorkerSession | None":
        return None if self.resident_segmenter is None else self._session

    @property
    def resident_video(self) -> ResidentVideo | None:
        return self._resident if isinstance(self._resident, ResidentVideo) else None

    @property
    def video_session(self) -> "WorkerSession | None":
        return None if self.resident_video is None else self._session

    @property
    def resident_scorer(self) -> ResidentScorer | None:
        return self._resident if isinstance(self._resident, ResidentScorer) else None

    @property
    def score_session(self) -> "WorkerSession | None":
        return None if self.resident_scorer is None else self._session

    @property
    def warming(self) -> str | None:
        return self._warming

    def ids(self) -> list[str]:
        return [] if self._resident is None else [self._resident.id]

    def is_resident(self, kind: str, subject_id: str) -> bool:
        return (
            self._resident is not None
            and self._resident.kind == kind
            and self._resident.id == subject_id
        )

    def begin_warming(self, subject_id: str, kind: str) -> None:
        was, self._warming, self._warming_kind = self._warming, subject_id, kind
        if was != subject_id:
            self.events.publish(CARD, "card.warming", _card_change(subject_id, kind, None))

    def end_warming(self) -> None:
        was, self._warming = self._warming, None
        if was is not None:
            self.events.publish(
                CARD, "card.warming_ended", _card_change(was, self._warming_kind, None)
            )

    @property
    def stopping(self) -> DyingResident | None:
        return self._dying

    def owned_pids(self) -> frozenset[int]:
        pids: frozenset[int] = frozenset()
        if self._engine is not None:
            pids |= self._engine.pids
        if self._session is not None:
            pids |= self._session.pids
        if self._dying is not None:
            pids |= self._dying.pids
        return pids

    def reclaimable_bytes(self, excluding: str | None = None) -> int:
        """What unloading the resident would give back: the larger of its estimate and
        what its load was measured to take. Counting only the estimate made the rest of
        an engine's real footprint read as a process Crucible did not start, and a load
        that would have evicted it was refused as accelerator_busy (B-Side, 2026-10-06:
        an image item waited 18 min behind its own session's LLM)."""
        if self._resident is None or self._resident.id == excluding:
            return 0
        estimate = self._resident.memory_bytes_estimate
        return estimate if self._measured is None else max(estimate, self._measured)

    def reclaimable_ram_bytes(self, excluding: str | None = None) -> int:
        """What unloading the resident would give back in host memory: what its processes
        held at the last read (0 where nothing is read)."""
        if self._resident is None or self._resident.id == excluding or self._watch is None:
            return 0
        held = self._watch.ram_now
        return 0 if held is None else held

    def _card_used_or_raise(self) -> int:
        free, total = accelerator.probe_vram()
        return total - free

    def _resident_pids(self) -> frozenset[int]:
        pids: frozenset[int] = frozenset()
        if self._engine is not None:
            pids |= self._engine.pids
        if self._session is not None:
            pids |= self._session.pids
        return procmemory.with_children(pids)

    def _watch_footprint(self, resident: Resident, card_before: int | None) -> None:
        """Every backend is watched. The card is read where it is a card of its own
        (``card_before`` is None on a Mac, whose one pool is the host memory read)."""

        def say(message: str) -> None:
            print(f"crucible: {message}", file=sys.stderr)

        self._watch = footprints.Watch(
            home=self._config.home,
            model=resident.id,
            estimate_bytes=resident.memory_bytes_estimate,
            card_before=card_before,
            card_used=self._card_used_or_raise,
            pids=self._resident_pids,
            working=lambda: self.working(),
            say=say,
        )
        self._watch.start()

    def _keep_footprint(self) -> None:
        """Take the leaving resident's last reads, before its processes stop."""
        watch, self._watch = self._watch, None
        if watch is None:
            return
        try:
            watch.finish()
        except (OSError, ValueError) as exc:
            print(
                f"crucible: could not keep the footprint of the leaving model in "
                f"{footprints.footprints_path(self._config.home)}: "
                f"{type(exc).__name__}: {exc}; the next load of it is weighed by its "
                "estimate and the runs kept before",
                file=sys.stderr,
            )

    def _card_used_bytes(self, say: Callable[[str], None]) -> int | None:
        if self._config.backend_kind not in (CUDA_LINUX, LLAMA_WINDOWS):
            return None
        try:
            free, total = accelerator.probe_vram()
        except accelerator.ProbeError as exc:
            say(f"could not read the card to measure this load ({exc}); its estimate stands")
            return None
        return total - free


    def _evict(self, say: Callable[[str], None], incoming: str) -> None:
        if self._resident is None:
            return
        previous = self._resident
        say(
            f"unloading {previous.id} (the resident {previous.kind}) to make room "
            f"for {incoming} — one resident engine at a time, of either kind"
        )
        self.unload(previous.id)

    @property
    def home(self) -> Path:
        return self._config.home

    def log_path_for(self, subject_id: str) -> Path:
        return engine_log_path(self._config.home, subject_id)

    def occupy(
        self,
        kind: str,
        subject_id: str,
        start: Callable[[], Occupant],
        *,
        say: Callable[[str], None],
    ) -> Resident:
        self._refuse_mutation_if_claimed(f"load {subject_id}")
        self.refuse_if_stopping(f"load {subject_id}")
        self._evict(say, subject_id)
        self.begin_warming(subject_id, kind)
        try:
            before = self._card_used_bytes(say)
            occupant = start()
        finally:
            self.end_warming()
        resident = occupant.resident
        if resident.kind != kind or resident.id != subject_id:
            occupant.stop()
            raise EngineError(
                f"loading the {kind} {subject_id!r} started the {resident.kind} "
                f"{resident.id!r} instead; it was stopped. That is a bug in the "
                f"job package that built it: report it with {resident.log_path}"
            )
        after = None if before is None else self._card_used_bytes(say)
        self._engine = occupant.engine
        self._session = occupant.session
        self._resident = resident
        self._measured = None if after is None else max(0, after - before)
        self._watch_footprint(resident, before)
        at = "" if occupant.base_url is None else f" at {occupant.base_url}"
        say(f"{subject_id} is resident{at}")
        self._record_residents()
        self.events.publish(CARD, "card.loaded", {
            **_card_change(resident.id, resident.kind, engine_name(resident)),
            "memory_bytes_estimate": resident.memory_bytes_estimate,
            "measured_bytes": self._measured,
            "since": resident.loaded_at,
        })
        return resident

    def swap_resident(
        self,
        kind: str,
        subject_id: str,
        swap: Callable[[Resident], Resident],
        *,
        say: Callable[[str], None],
    ) -> Resident:
        """Make `subject_id` the resident by changing what the resident engine holds IN
        PLACE (a Drama 3 adapter swapped over the loaded base), with no process stopped.

        The same gates as `occupy`: nothing may hold the engine (a render job or a stream
        mid-conversation refuses this by name, and a job that holds it for itself may swap
        from its own thread), and nothing is stopping. `swap(previous)` does the work and
        returns the new resident record; when it raises, the previous record stands and the
        caller falls back to a full load."""
        self._refuse_mutation_if_claimed(f"swap to {subject_id}")
        self.refuse_if_stopping(f"swap to {subject_id}")
        previous = self._resident
        if previous is None or previous.kind != kind or self._engine is None:
            raise EngineError(f"nothing of kind {kind} is resident to swap {subject_id} into")
        self.begin_warming(subject_id, kind)
        try:
            resident = swap(previous)
        finally:
            self.end_warming()
        if resident.kind != kind or resident.id != subject_id:
            raise EngineError(
                f"swapping to the {kind} {subject_id!r} produced the {resident.kind} "
                f"{resident.id!r}; that is a bug in the job package that built it")
        self._resident = resident
        say(f"{subject_id} is resident (swapped in place from {previous.id}; nothing restarted)")
        self._record_residents()
        self.events.publish(CARD, "card.loaded", {
            **_card_change(resident.id, resident.kind, engine_name(resident)),
            "memory_bytes_estimate": resident.memory_bytes_estimate,
            "measured_bytes": self._measured,
            "since": resident.loaded_at,
            "swapped_from": previous.id,
        })
        return resident

    def unload(self, subject_id: str) -> Resident:
        self._refuse_mutation_if_claimed(f"unload {subject_id}")
        resident = self._resident
        if resident is None or resident.id != subject_id:
            raise KeyError(subject_id)
        self._keep_footprint()
        base_url = getattr(resident, "base_url", None)
        if base_url:
            # The requests Crucible has open to this engine end first, so the engine's own
            # graceful shutdown never waits on Crucible (crucible/relays.py).
            relays.RELAYS.abort(base_url, f"{resident.id} was unloaded")
        leaving = Occupant(resident, self._engine, self._session)
        self._resident = None
        self._measured = None
        self._engine = None
        self._session = None
        self._dying = DyingResident(
            subject_id=resident.id,
            kind=resident.kind,
            engine=leaving.engine,
            session=leaving.session,
            pids=leaving.pids,
            since=utcnow(),
            log_path=resident.log_path,
            engine_name=engine_name(resident),
        )
        self.events.publish(CARD, "card.unloading", self._dying.change())
        with self._claim_lock:
            self._cleared = subject_id if self._claim_clears else None
        try:
            self._stop_the_dying()
        finally:
            self._record_residents()
        return resident

    def _stop_the_dying(self) -> None:
        dying = self._dying
        if dying is None:
            return
        if dying.engine is not None:
            dying.engine.stop()
        if dying.session is not None:
            dying.session.stop()
        self._dying = None
        self.events.publish(CARD, "card.unloaded", dying.change())

    def shutdown(self) -> None:
        try:
            self._stop_the_dying()
        finally:
            self._record_residents()
        if self._resident is not None:
            self.unload(self._resident.id)

    @property
    def record_path(self) -> Path:
        return resident_record_path(self._config.home)

    def _stop_budget(self) -> float:
        dying = self._dying
        engine = self._engine or (None if dying is None else dying.engine)
        return stop_budget_of(engine)

    def _record_residents(self) -> None:
        with self._record_lock:
            self._write_record()

    def _write_record(self) -> None:
        path = self.record_path
        identities: dict[int, ProcessIdentity] = {}
        for pid in sorted(self.owned_pids()):
            identity = process_identity(pid)
            if identity is not None:
                identities[pid] = identity
        for left in leftovers():
            identities.setdefault(left.identity.pid, left.identity)
        try:
            if not identities:
                path.unlink(missing_ok=True)
                return
            dying = self._dying
            document = {
                "crucible_pid": os.getpid(),
                "recorded_at": utcnow(),
                "subject": self.resident_id
                or (None if dying is None else dying.subject_id),
                "stop_budget_seconds": self._stop_budget(),
                "processes": [identity.to_dict() for identity in identities.values()],
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            writing = path.with_name(path.name + ".writing")
            writing.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            os.replace(writing, path)
        except OSError as exc:
            print(
                f"crucible: could not record the resident engine's pids in "
                f"{path}: {type(exc).__name__}: {exc}. If Crucible crashes now, "
                "the next start cannot ask that engine to stop",
                file=sys.stderr,
            )

    def start_reclaiming(self) -> threading.Thread:
        worker = threading.Thread(
            target=self.reclaim_leftovers, name="crucible-reclaim", daemon=True
        )
        worker.start()
        return worker

    def reclaim_leftovers(self) -> list[int]:
        path = self.record_path
        recorded = self._read_record(path)
        if recorded is None:
            return []
        document, processes = recorded
        crucible_pid = document.get("crucible_pid")
        if isinstance(crucible_pid, int) and process_alive(crucible_pid):
            print(
                f"crucible: {path} belongs to Crucible pid {crucible_pid}, which "
                "is still running; its engines are its own and were left alone",
                file=sys.stderr,
            )
            return []
        asked: list[ProcessIdentity] = []
        for wanted in processes:
            found = process_identity(wanted.pid)
            if found is None or not found.same_process_as(wanted):
                continue
            asked_at = utcnow()
            if ask_pid_to_stop(found.pid):
                print(
                    f"crucible: a previous Crucible left pid {found.pid} "
                    f"({found.command}) running; asked it to stop (SIGTERM) at "
                    f"{asked_at}",
                    file=sys.stderr,
                )
            else:
                print(
                    f"crucible: a previous Crucible left pid {found.pid} "
                    f"({found.command}) running and it could not be signalled; "
                    f"stop it with `kill {found.pid}` (never -9)",
                    file=sys.stderr,
                )
            note_leftover(found, asked_at)
            asked.append(found)
        budget = document.get("stop_budget_seconds")
        deadline = time.monotonic() + (
            float(budget) if isinstance(budget, (int, float)) else STOP_TIMEOUT_SECONDS
        )
        while any(process_alive(each.pid) for each in asked):
            if time.monotonic() >= deadline:
                break
            time.sleep(LEFTOVER_POLL_SECONDS)
        reclaimed = []
        for each in asked:
            if process_alive(each.pid):
                print(
                    f"crucible: pid {each.pid} ({each.command}) from a previous "
                    "Crucible did not exit after SIGTERM and was left running; "
                    f"stop it with `kill {each.pid}` (never -9). Loads wait in the "
                    "line until it is gone (one sent with \"queue\": false is "
                    "refused accelerator_busy)",
                    file=sys.stderr,
                )
                continue
            forget_leftover(each.pid)
            reclaimed.append(each.pid)
        if reclaimed:
            print(
                f"crucible: reclaimed the card from a previous Crucible's "
                f"engine(s): pid(s) {reclaimed} exited on SIGTERM",
                file=sys.stderr,
            )
        self._record_residents()
        return reclaimed

    @staticmethod
    def _read_record(
        path: Path,
    ) -> tuple[dict[str, Any], list[ProcessIdentity]] | None:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            print(
                f"crucible: could not read {path}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return None
        try:
            document = json.loads(text)
            processes = [
                ProcessIdentity(
                    pid=int(entry["pid"]),
                    command=str(entry["command"]),
                    started=str(entry["started"]),
                )
                for entry in document["processes"]
            ]
        except (ValueError, KeyError, TypeError) as exc:
            quarantine = path.with_name(
                f"{path.name}.bad-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
            )
            try:
                os.replace(path, quarantine)
            except OSError:
                quarantine = path
            print(
                f"crucible: {path} was not a resident record ({exc}); moved it "
                f"to {quarantine} and went on. If an engine from a previous "
                "Crucible is still on the card, the load refusal will name it",
                file=sys.stderr,
            )
            return None
        return document, processes

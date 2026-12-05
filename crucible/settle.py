from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Callable

from .clock import now
from .errors import JobError
from .jobs.base import DONE
from .jobtypes import JOB_TYPE_SPECS

if TYPE_CHECKING:
    from .inflight import InFlight
    from .queuesessions import QueueSessions
    from .residency import Residency

SETTLEMENT_HOLDER = "the settlement clearing the card"

LEAVES_IT_RESIDENT: frozenset[str] = frozenset(
    spec.name for spec in JOB_TYPE_SPECS if spec.leaves_it_resident
)


@dataclass(frozen=True)
class Held:
    fact: str
    who: str
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.fact} holds it: {self.who}"

    def to_dict(self) -> dict[str, Any]:
        return {"fact": self.fact, "who": self.who, "details": self.details}


@dataclass(frozen=True)
class Warm:
    """A model kept on the card for a while after a call that will likely be followed by
    another (the Messages door: Claude Code's next turn comes seconds later, and a reload is
    half a minute). It holds nothing while anything else waits."""

    model: str
    until: datetime
    who: str
    seconds: float


@dataclass(frozen=True)
class Settled:
    subject_id: str
    kind: str
    trigger: str

    @property
    def line(self) -> str:
        return (
            f"unloaded {self.subject_id} (the resident {self.kind}): nothing "
            f"holds it — {self.trigger}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": self.line,
            "unloaded": self.subject_id,
            "kind": self.kind,
            "trigger": self.trigger,
        }


def _to_stderr(message: str) -> None:
    print(f"crucible: {message}", file=sys.stderr)


class Settlement:
    def __init__(
        self,
        *,
        residency: "Residency",
        store: Any,
        sessions: "QueueSessions",
        inflight: "InFlight",
        waiting_calls: Callable[[], dict[str, int]] = dict,
        kept_together: Callable[[], tuple[str, int] | None] = lambda: None,
        log: Callable[[str], None] = _to_stderr,
    ) -> None:
        self._waiting_calls = waiting_calls
        self._kept_together = kept_together
        self._residency = residency
        self._store = store
        self._sessions = sessions
        self._inflight = inflight
        self._log = log
        self._unheld_since: datetime | None = None
        self._lock = threading.Lock()
        self._warm: Warm | None = None
        self._warm_lock = threading.Lock()
        # Told when a hold is set or extended, so the server's sweep sleeps until it ends.
        self.on_warm: Callable[[], None] = lambda: None


    def holder(self, *, excluding_job: str | None = None) -> Held | None:
        job = self._store.occupied_by_anything_but(excluding_job)
        if job is not None:
            return Held(
                "a job", f"{job.type} {job.id} ({job.status})", job.busy_details()
            )
        session = self._sessions.current()
        if session is not None:
            return Held("a session", session.describe(), session.busy_details())
        claim = self._residency.claimed_by
        if claim is not None and claim != SETTLEMENT_HOLDER:
            return Held("the claim", claim, {"held_by": claim})
        chats = len(self._inflight)
        if chats:
            return Held(
                "a chat", f"{chats} completion(s) in flight", {"in_flight": chats}
            )
        models = self._waiting_calls()
        resident = None if not models else self._residency.resident
        waiting = 0 if resident is None else models.get(resident.id, 0)
        if waiting:
            return Held(
                "a queued call",
                f"{waiting} chat(s), decision(s) or session(s) waiting for it in the "
                "queue",
                {"waiting": waiting},
            )
        kept = self._kept_together()
        if kept is not None:
            model, next_on_it = kept
            return Held(
                "a queued call",
                f"{next_on_it} queued call(s) run on {model} next, and it keeps its "
                "calls together (crucible/keeptogether.py)",
                {"waiting": next_on_it, "model": model, "kept_together": True},
            )
        return self._warm_holder()

    def keep_warm(self, model: str, seconds: float, who: str) -> None:
        """Keep ``model`` on the card for ``seconds`` after this call, unless something
        else waits for the card. A later call extends it. Nothing here ends it: the
        server's sweep (``warm_ran_out``, then ``settle``, from the event loop through
        ``asyncio.to_thread`` like every chat's settlement) clears the card once it has run
        out. A ``threading.Timer`` did that in 2.0.44 and on owens-pc never did: Qwen4 stayed
        on the card from 01:41 to 10:49 on 2026-12-05."""
        until = now() + timedelta(seconds=seconds)
        with self._warm_lock:
            self._warm = Warm(model=model, until=until, who=who, seconds=seconds)
        self.on_warm()

    def warm_ends_in(self) -> float | None:
        """Seconds until the current warm hold runs out (0 when it already has); None when
        there is none."""
        warm = self._warm
        if warm is None:
            return None
        return max(0.0, (warm.until - now()).total_seconds())

    def warm_ran_out(self) -> Warm | None:
        """The warm hold that has run out while its model is still the resident one: the
        sweep settles the card for it. None while it runs, or when there is none, or when
        its model has already left the card (then it is forgotten)."""
        with self._warm_lock:
            warm = self._warm
            if warm is None:
                return None
            resident = self._residency.resident
            if resident is None or resident.id != warm.model:
                self._warm = None
                return None
            if now() < warm.until:
                return None
            return warm

    def settle_ran_out(self) -> Settled | None:
        """Settle the card for a warm hold that has run out (the server's sweep calls this
        through ``asyncio.to_thread``). The hold is forgotten once its model is off the
        card; while something else still holds the card it is kept, and the next sweep
        tries again."""
        warm = self.warm_ran_out()
        if warm is None:
            return None
        settled = self.settle_quietly(f"the warm hold on {warm.model} for {warm.who} ran out")
        with self._warm_lock:
            resident = self._residency.resident
            if self._warm is warm and (resident is None or resident.id != warm.model):
                self._warm = None
        return settled

    def _warm_holder(self) -> Held | None:
        warm = self._warm
        if warm is None or now() >= warm.until:
            return None
        resident = self._residency.resident
        if resident is None or resident.id != warm.model:
            return None
        queued = getattr(self._store, "queued", None)
        if queued is not None and queued(calls=True):
            return None
        left = int((warm.until - now()).total_seconds())
        return Held(
            "a warm hold",
            f"{warm.who} asked of {warm.model} recently and its next call is likely near; "
            f"kept for {left}s more unless anything else waits for the card",
            {"model": warm.model, "until": warm.until.isoformat(), "seconds": warm.seconds},
        )


    def settle(
        self, trigger: str, *, excluding_job: str | None = None
    ) -> Settled | None:
        with self._lock:
            try:
                claimed = self._residency.claim_to_clear(
                    SETTLEMENT_HOLDER,
                    held=lambda: self.holder(excluding_job=excluding_job),
                )
            except JobError:
                return None
            if not claimed:
                return None
            try:
                resident = self._residency.resident
                if resident is None:
                    return None
                self._residency.unload(resident.id)
            finally:
                self._residency.release(SETTLEMENT_HOLDER)
        settled = Settled(
            subject_id=resident.id, kind=resident.kind, trigger=trigger
        )
        self._log(settled.line)
        return settled

    def unheld_since(self) -> datetime | None:
        if self.holder() is not None:
            return None
        if self._residency.resident is None:
            return None
        return self._unheld_since

    @property
    def resident_id(self) -> str | None:
        """What is on the card now, as the residency says."""
        resident = self._residency.resident
        return None if resident is None else resident.id

    def held_by(self) -> Held | None:
        return self.holder()

    def settle_quietly(self, trigger: str) -> Settled | None:
        try:
            return self.settle(trigger)
        except Exception as exc:
            self._log(
                f"could not clear the card ({trigger}): {type(exc).__name__}: {exc}"
            )
            return None

    def settle_for_job(self, job: Any, outcome: str) -> Settled | None:
        if job.type in LEAVES_IT_RESIDENT and outcome == DONE:
            self._unheld_since = now()
            return None
        return self.settle(
            f"job {job.id} ({job.type}) finished", excluding_job=job.id
        )

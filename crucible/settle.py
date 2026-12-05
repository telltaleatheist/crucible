from __future__ import annotations

import sys
import threading
import uuid
from dataclasses import dataclass, field, replace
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
class Lease:
    """A client's claim on a model's residency (POST /v1/holds): while it lives and the model is
    on the card, the card is held for it, except that it gives way at once to anything else
    waiting for the card or memory. It ends when released, when it is not renewed within its
    ``ttl_s``, or when an unload-model job for its model is submitted. Owen, 2026-12-05: "the goal
    is to never have a stray model sitting in memory unless its intended by the user"."""

    id: str
    model: str
    client: str | None
    ttl_s: float
    opened: datetime
    expires: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.id,
            "model": self.model,
            "client": self.client,
            "ttl_s": self.ttl_s,
            "opened_at": self.opened.isoformat(),
            "expires_at": self.expires.isoformat(),
        }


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
        self._leases: dict[str, Lease] = {}
        self._lease_lock = threading.Lock()
        # Told when a lease is opened, renewed or ended, so the server's sweep sleeps until the
        # next one is due.
        self.on_lease: Callable[[], None] = lambda: None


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
        return self._lease_holder()

    def open_lease(self, model: str, client: str | None, ttl_s: float) -> Lease:
        at = now()
        lease = Lease(
            id=uuid.uuid4().hex, model=model, client=client, ttl_s=ttl_s, opened=at,
            expires=at + timedelta(seconds=ttl_s),
        )
        with self._lease_lock:
            self._leases[lease.id] = lease
        self.on_lease()
        return lease

    def renew_lease(self, lease_id: str) -> Lease | None:
        """The lease with a new expiry, or None when it has ended (released, lapsed or ended
        by an unload): the client opens a new one."""
        with self._lease_lock:
            lease = self._leases.get(lease_id)
            if lease is None or now() >= lease.expires:
                self._leases.pop(lease_id, None)
                return None
            lease = replace(lease, expires=now() + timedelta(seconds=lease.ttl_s))
            self._leases[lease_id] = lease
        self.on_lease()
        return lease

    def release_lease(self, lease_id: str) -> Lease | None:
        with self._lease_lock:
            lease = self._leases.pop(lease_id, None)
        self.on_lease()
        return lease

    def end_leases(self, model: str | None = None) -> list[Lease]:
        """End every lease on ``model`` (every lease, for None): the unload-model job's way
        down, which a lease never outlives."""
        with self._lease_lock:
            ended = [
                lease for lease in self._leases.values()
                if model is None or lease.model == model
            ]
            for lease in ended:
                del self._leases[lease.id]
        self.on_lease()
        return ended

    def leases(self) -> list[Lease]:
        with self._lease_lock:
            return sorted(self._leases.values(), key=lambda lease: lease.opened)

    def lapsed_leases(self) -> list[Lease]:
        """Remove and answer the leases not renewed in time."""
        at = now()
        with self._lease_lock:
            lapsed = [lease for lease in self._leases.values() if at >= lease.expires]
            for lease in lapsed:
                del self._leases[lease.id]
        return lapsed

    def next_lease_due_in(self) -> float | None:
        """Seconds until the next lease would lapse; None with no lease."""
        with self._lease_lock:
            if not self._leases:
                return None
            soonest = min(lease.expires for lease in self._leases.values())
        return max(0.0, (soonest - now()).total_seconds())

    def _lease_holder(self) -> Held | None:
        resident = self._residency.resident
        if resident is None:
            return None
        at = now()
        with self._lease_lock:
            live = [
                lease for lease in self._leases.values()
                if lease.model == resident.id and at < lease.expires
            ]
        if not live:
            return None
        queued = getattr(self._store, "queued", None)
        if queued is not None and queued(calls=True):
            return None
        who = ", ".join(sorted({lease.client or "a client" for lease in live}))
        return Held(
            "a lease",
            f"{who} holds {resident.id} ({len(live)} lease(s), POST /v1/holds); it gives way to "
            "anything else waiting for the card or memory, and an unload-model job ends it",
            {"model": resident.id, "holds": [lease.id for lease in live]},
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

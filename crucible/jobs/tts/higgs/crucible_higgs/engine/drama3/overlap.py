"""Drama 3 on sglang: send the next chunk on the current one's codes (vocoder overlap).

The PC's sglang-omni server generates a chunk's codes, then decodes them to audio in its
vocoder stage (~2.7 s a chunk on owens-pc, ds-9800 width 4, 2026-12-19). A lane that waits
for the audio before it sends its next chunk leaves its generation slot idle for that tail
(~25% of the wall time). With overlap on, a request gives its slot back the moment its
codes exist (the drama3-codes-key patch writes them, before the vocoder runs), so the next
chunk generates while the previous one's audio is still being decoded and returned.

ONLY WHERE NO REQUEST CAN DEPEND ON WHETHER AN EARLIER TAKE IS KEPT (Owen: "Drama 3:
quality first"): history none, history anchor (the seeded real anchors alone), and
anchor+recent with `history_chunks` 0 while the run holds no recent take. Every other mode
feeds the previous take into the next prompt and keeps its strict order. A request is
built exactly as it would be without overlap; only when it is sent moves.

`GenerationGate` keeps at most `width` requests generating at once (sglang's
max_running_requests is the width): a request takes a slot before it is sent and gives it
back on its codes, or when its answer comes, whichever is first, exactly once. At most
`width` more are in the vocoder stage, which drains on its own: nothing on this side waits
for the server while holding what the server needs, so nothing can deadlock. A cancelled
gate refuses every request still waiting for a slot, so a stopped job sends nothing more.
"""
from __future__ import annotations

import queue
import threading
from typing import Callable, Optional

POLL_SECONDS = 0.05


class GateCancelled(RuntimeError):
    """The batch this request belonged to has stopped; it was never sent."""


class Ticket:
    """One request's hold on a generation slot."""

    __slots__ = ('gate', 'index', 'slot', 'released', 'early', 'finished')

    def __init__(self, gate: 'GenerationGate', index: int, slot: int):
        self.gate, self.index, self.slot = gate, int(index), int(slot)
        self.released = False       # the slot went back (codes, or the answer)
        self.early = False          # ... on the codes, before the answer
        self.finished = False       # the answer (or the failure) came back

    def on_codes(self) -> None:
        """The request's codes exist: its generation is over, the slot goes back now."""
        self.gate._release(self, early=True)

    def done(self) -> None:
        """The request answered or failed: the slot goes back if the codes didn't free it."""
        self.gate._release(self, early=False)


class GenerationGate:
    """`width` generation slots shared by one batch's requests (see the module doc)."""

    def __init__(self, width: int, *, announce: bool = True,
                 log: Optional[Callable[..., None]] = None):
        if int(width) < 1:
            raise ValueError(f'a generation gate needs a width >= 1; got {width}.')
        self.width = int(width)
        #: Pool mode names the slot as the lane in the overlap line; a lane driver logs its
        #: own lane instead.
        self.announce = bool(announce)
        self._log = log
        self._free: queue.Queue = queue.Queue()
        for slot in range(1, self.width + 1):
            self._free.put(slot)
        self._lock = threading.Lock()
        #: slot -> the ticket that held it last.
        self._last: dict = {}
        #: chunk index -> set when one of its requests' codes exist.
        self._codes: dict = {}
        self._cancelled = threading.Event()
        self.sent = 0               # requests let through
        self.overlapped = 0         # ... while an earlier take's audio was still coming
        self.generating = 0         # holding a slot right now
        self.most_generating = 0

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        """The batch is over or stopped: every request still waiting for a slot is refused
        (GateCancelled) instead of being sent."""
        self._cancelled.set()

    def codes_event(self, index: int) -> threading.Event:
        """Set once any request of chunk `index` has its codes (a lane waits on it)."""
        with self._lock:
            return self._codes.setdefault(int(index), threading.Event())

    def enter(self, index: int) -> Ticket:
        """Wait for a free slot and take it for chunk `index`'s next request. Raises
        GateCancelled, sending nothing, once the gate is cancelled."""
        while True:
            if self._cancelled.is_set():
                raise GateCancelled(f'chunk {index}: the batch stopped before it was sent')
            try:
                slot = self._free.get(timeout=POLL_SECONDS)
                break
            except queue.Empty:
                continue
        if self._cancelled.is_set():
            self._free.put(slot)
            raise GateCancelled(f'chunk {index}: the batch stopped before it was sent')
        ticket = Ticket(self, index, slot)
        with self._lock:
            before = self._last.get(slot)
            self._last[slot] = ticket
            tailing = before is not None and before.early and not before.finished
            self.sent += 1
            self.overlapped += 1 if tailing else 0
            self.generating += 1
            self.most_generating = max(self.most_generating, self.generating)
        if tailing and self.announce and self._log is not None:
            self._log(f"[DRAMA3] lane {slot}: sent chunk {ticket.index} on chunk "
                      f"{before.index}'s codes", flush=True)
        return ticket

    def _release(self, ticket: Ticket, *, early: bool) -> None:
        with self._lock:
            if not early:
                ticket.finished = True
            if ticket.released:
                return
            ticket.released = True
            ticket.early = early
            self.generating -= 1
            event = self._codes.setdefault(ticket.index, threading.Event()) if early else None
        if event is not None:
            event.set()
        self._free.put(ticket.slot)

    def summary(self) -> str:
        return (f'{self.overlapped} of {self.sent} request(s) sent on an earlier take\'s '
                f'codes while its audio was still decoding; at most {self.most_generating} '
                f'of {self.width} generating at once')

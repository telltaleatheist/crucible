"""Drama 3's truncation guard (CRU-100): is a take too short for its text?

Owen, 2026-12-22: "this drama 3 model is susceptible to truncations too, and crucible pc 1
needs to activate a truncation detector/guard, same as higgs". Higgs's ladder judges a take
against a band measured for the voice; no Drama 3 voice has one, so its jobs went unjudged.
This judges by the voice's own pace instead: its anchors' until PACE_WARMUP_CHUNKS takes have
been spoken, then the running median of what it spoke.

Measured on three 1,793-chunk renders of one book (thirdreich-drama3, 2026-12-17 to 20;
median 16.0 to 16.3 chars/s): the clear truncations read 2.1x to 7.6x the median, and all
but 1 to 3 of the other chunks of 40 characters or more under 1.3x. It sees length, not
words: a few words missing from a long chunk pass."""

from __future__ import annotations

import statistics
import threading
from collections import deque
from typing import Optional

#: A take read faster than this many times the voice's pace is too short for its text.
TOO_FAST = 1.3
#: With no anchor and nothing spoken yet, the pace is DEFAULT_PACE (Drama 3's own on the
#: Mac, CRU-52) and only a gross truncation is called.
DEFAULT_PACE = 16.6
TOO_FAST_UNKNOWN_PACE = 1.7
#: A shorter chunk's length is mostly the silence around it.
MIN_CHARS = 40
#: Chunks shorter than this say little about pace.
PACE_MIN_CHARS = 150
PACE_WARMUP_CHUNKS = 10
PACE_WINDOW = 200
#: A new seed, another, then a cooler temperature.
RETAKES = 3


class SpokenPace:
    """One voice's pace in characters a second. Thread-safe: lanes share it."""

    def __init__(self) -> None:
        self._spoken: deque = deque(maxlen=PACE_WINDOW)
        self._lock = threading.Lock()

    def spoke(self, chars: int, seconds: float) -> None:
        if chars >= PACE_MIN_CHARS and seconds > 0:
            with self._lock:
                self._spoken.append(chars / seconds)

    def limit(self, anchor_pace: Optional[float]) -> tuple:
        """(the voice's pace, the characters a second above which a take is too short)."""
        with self._lock:
            if len(self._spoken) >= PACE_WARMUP_CHUNKS:
                pace = statistics.median(self._spoken)
                return pace, pace * TOO_FAST
        if anchor_pace:
            return anchor_pace, anchor_pace * TOO_FAST
        return DEFAULT_PACE, DEFAULT_PACE * TOO_FAST_UNKNOWN_PACE


def too_short(chars: int, seconds: float, limit: float) -> bool:
    if chars < MIN_CHARS:
        return False
    return seconds <= 0 or chars / seconds > limit

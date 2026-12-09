"""Drama 3 render history (CRU-62, Owen's decision #585).

Each chunk can be generated with earlier ACCEPTED takes of its chapter fed back as
history, text and audio, so the voice carries across chunk joins:

  none             each chunk alone (what every render did before)
  previous         the chapter's previous accepted take
  anchor+previous  the chapter's first accepted take, then the previous one

History never crosses a chapter: it resets at each chapter, and the anchor is the
chapter's first chunk. Within a chapter the chunks therefore render IN ORDER, one after
another; only different chapters may render at the same time.

A resumed render states the chapter's last accepted take (and, for anchor+previous, its
anchor) as `previous` seeds: Crucible writes the audio to a file and names it here.

Nothing in this module imports MLX or talks to a server; the backends take the
(text, wav path) pairs `takes_for` returns.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

NONE = 'none'
PREVIOUS = 'previous'
ANCHOR_PREVIOUS = 'anchor+previous'
MODES = (NONE, PREVIOUS, ANCHOR_PREVIOUS)
ROLES = ('anchor', 'previous')


def parse_mode(value) -> str:
    if value is None:
        return NONE
    if value not in MODES:
        raise ValueError(f'history {value!r} is not one of {list(MODES)}.')
    return value


class _Take:
    __slots__ = ('text', 'path', 'seconds')

    def __init__(self, text: str, path: str, seconds: float):
        self.text, self.path, self.seconds = text, path, float(seconds)


class ChapterHistory:
    """The accepted takes a chapter's next chunk is generated with."""

    def __init__(self, mode: str, directory: str, sample_rate: int,
                 chapters: Optional[Dict[int, object]] = None):
        self.mode = parse_mode(mode)
        self.directory = directory
        self.sample_rate = int(sample_rate)
        #: chunk index -> chapter (None: the batch is one chapter).
        self.chapters = dict(chapters or {})
        #: CRU-66: chunk index -> lane within its chapter (None: the chapter's own run).
        self.lanes: Dict[int, object] = {}
        self._anchor: Dict[object, _Take] = {}
        #: (chapter, lane) -> that run's last accepted take.
        self._previous: Dict[object, _Take] = {}

    @property
    def active(self) -> bool:
        return self.mode != NONE

    def chapter_of(self, index: int):
        return self.chapters.get(index)

    def lane_of(self, index: int):
        return self.lanes.get(int(index))

    def seed(self, chapter, text: str, path: str, seconds: float, role: str = 'previous') -> None:
        """A take accepted before this render (a resume). `role` anchor or previous."""
        if role not in ROLES:
            raise ValueError(f'a history seed is {list(ROLES)}, not {role!r}.')
        if not os.path.isfile(path):
            raise ValueError(f'history seed for chapter {chapter!r}: no audio at {path}.')
        take = _Take(text, path, seconds)
        if role == 'anchor':
            self._anchor[chapter] = take
        else:
            self._previous[(chapter, None)] = take
            self._anchor.setdefault(chapter, take)

    def takes_for(self, chapter, lane=None) -> List[Tuple[str, str]]:
        """(text, wav path) pairs, oldest first, for the next chunk of the chapter's run
        (`lane`, CRU-66; None is the chapter's own)."""
        return [(t.text, t.path) for t in self._takes(chapter, lane)]

    def frames_for(self, chapter, frames_per_second: float, lane=None) -> Tuple[int, int]:
        """(audio frames, text characters) the history adds to the next prompt."""
        takes = self._takes(chapter, lane)
        return (int(sum(t.seconds for t in takes) * frames_per_second + 0.999),
                sum(len(t.text) for t in takes))

    def _takes(self, chapter, lane=None) -> List[_Take]:
        if self.mode == NONE:
            return []
        previous = self._previous.get((chapter, lane))
        anchor = self._anchor.get(chapter)
        if self.mode == PREVIOUS:
            return [] if previous is None else [previous]
        if previous is None:
            # A lane's first chunk (CRU-66): the chapter's anchor alone.
            return [] if anchor is None else [anchor]
        if anchor is None or anchor is previous:
            return [previous]
        return [anchor, previous]

    def accept(self, chapter, index: int, text: str, audio, lane=None) -> str:
        """Keep a chunk's accepted take as the chapter's history; returns its wav path."""
        import soundfile as sf
        os.makedirs(self.directory, exist_ok=True)
        path = os.path.join(self.directory, f'take-{int(index)}.wav')
        sf.write(path, audio, self.sample_rate, subtype='PCM_16')
        take = _Take(text, path, len(audio) / float(self.sample_rate))
        self._anchor.setdefault(chapter, take)
        self._previous[(chapter, lane)] = take
        return path


def chapter_runs(rows, chapters: Dict[int, object]):
    """`rows` ((index, text) pairs) grouped by chapter: [(chapter, [rows in index order])],
    chapters in the order of their first index."""
    groups: Dict[object, list] = {}
    order: list = []
    for row in sorted(rows, key=lambda r: int(r[0])):
        chapter = chapters.get(int(row[0]))
        if chapter not in groups:
            groups[chapter] = []
            order.append(chapter)
        groups[chapter].append(row)
    return [(chapter, groups[chapter]) for chapter in order]


#: The shortest lane a chapter is split into (Owen, 2026-12-09: "stretch length of 3-4
#: chunks is fine"); a lane of PREFERRED_LANE_CHUNKS is used where that still fills the width.
MIN_LANE_CHUNKS = 3
PREFERRED_LANE_CHUNKS = 4


def plan_lanes(rows, chapters: Dict[int, object], width: int,
               min_lane: int = MIN_LANE_CHUNKS):
    """CRU-66: lay a history batch out in lanes so `width` rows can run at once.

    Each chapter's first chunk is its ANCHOR and renders first, alone. The rest of the
    chapter splits into contiguous lanes, balanced by characters, cut only at chunk
    boundaries; every lane renders in order with the anchor plus its own previous take,
    and a lane's first chunk gets the anchor alone. Lanes are shared out over the chapters
    in proportion to their characters, at least one each, and never so many that a lane
    is shorter than `min_lane` chunks: floor(remaining / 4) lanes where that fills the
    width, else floor(remaining / min_lane). With as many chapters as the width, each
    chapter is one lane (no split).

    Returns [{'chapter', 'anchor': index, 'lanes': [[index, ...], ...]}] in chapter order.
    """
    runs = chapter_runs(rows, chapters)
    plans = []
    for chapter, chapter_rows in runs:
        rest = chapter_rows[1:]
        plans.append({'chapter': chapter, 'anchor': int(chapter_rows[0][0]), 'rest': rest,
                      'chars': sum(len(text) for _, text in rest), 'count': 1 if rest else 0})
    min_lane = max(1, int(min_lane))
    preferred = max(min_lane, PREFERRED_LANE_CHUNKS)

    def caps(per_lane):
        return [max(1, len(plan['rest']) // per_lane) if plan['rest'] else 0
                for plan in plans]

    cap = caps(preferred)
    if sum(cap) < int(width):
        cap = caps(min_lane)
    for plan, most in zip(plans, cap):
        plan['cap'] = most
    spare = max(0, int(width) - sum(plan['count'] for plan in plans))
    while spare > 0:
        best = max((plan for plan in plans if plan['count'] < plan['cap']),
                   key=lambda plan: plan['chars'] / max(plan['count'], 1), default=None)
        if best is None:
            break
        best['count'] += 1
        spare -= 1
    out = []
    for plan in plans:
        lanes = _split(plan['rest'], plan['count']) if plan['rest'] else []
        out.append({'chapter': plan['chapter'], 'anchor': plan['anchor'],
                    'lanes': [[int(index) for index, _ in lane] for lane in lanes]})
    return out


def _split(rows, count: int):
    """`rows` into `count` contiguous, non-empty parts with characters as even as the chunk
    boundaries allow: each part closes at the boundary nearest its share of the total."""
    count = max(1, min(int(count), len(rows)))
    total = sum(len(text) for _, text in rows)
    parts, current, running = [], [], 0
    for at, row in enumerate(rows):
        cuts_left = count - len(parts) - 1
        rows_left = len(rows) - at          # this row included
        if current and cuts_left > 0:
            target = total * (len(parts) + 1) / count
            overshoot = running + len(row[1]) - target
            if overshoot > target - running or rows_left == cuts_left:
                parts.append(current)
                current = []
        current.append(row)
        running += len(row[1])
    if current:
        parts.append(current)
    return parts

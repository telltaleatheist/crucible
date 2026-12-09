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
        self._anchor: Dict[object, _Take] = {}
        self._previous: Dict[object, _Take] = {}

    @property
    def active(self) -> bool:
        return self.mode != NONE

    def chapter_of(self, index: int):
        return self.chapters.get(index)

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
            self._previous[chapter] = take
            self._anchor.setdefault(chapter, take)

    def takes_for(self, chapter) -> List[Tuple[str, str]]:
        """(text, wav path) pairs, oldest first, for the chapter's next chunk."""
        return [(t.text, t.path) for t in self._takes(chapter)]

    def frames_for(self, chapter, frames_per_second: float) -> Tuple[int, int]:
        """(audio frames, text characters) the history adds to the next prompt."""
        takes = self._takes(chapter)
        return (int(sum(t.seconds for t in takes) * frames_per_second + 0.999),
                sum(len(t.text) for t in takes))

    def _takes(self, chapter) -> List[_Take]:
        if self.mode == NONE:
            return []
        previous = self._previous.get(chapter)
        if previous is None:
            return []
        if self.mode == PREVIOUS:
            return [previous]
        anchor = self._anchor.get(chapter)
        if anchor is None or anchor is previous:
            return [previous]
        return [anchor, previous]

    def accept(self, chapter, index: int, text: str, audio) -> str:
        """Keep a chunk's accepted take as the chapter's history; returns its wav path."""
        import soundfile as sf
        os.makedirs(self.directory, exist_ok=True)
        path = os.path.join(self.directory, f'take-{int(index)}.wav')
        sf.write(path, audio, self.sample_rate, subtype='PCM_16')
        take = _Take(text, path, len(audio) / float(self.sample_rate))
        self._anchor.setdefault(chapter, take)
        self._previous[chapter] = take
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

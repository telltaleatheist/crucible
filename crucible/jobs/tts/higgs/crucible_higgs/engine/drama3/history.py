"""Drama 3 render history (CRU-62, Owen's decision #585).

Each chunk can be generated with earlier ACCEPTED takes of its chapter fed back as
history, text and audio, so the voice carries across chunk joins:

  none             each chunk alone (what every render did before)
  previous         the chapter's previous accepted take
  anchor+previous  the chapter's first accepted take, then the previous one
  anchor           the seeded real recordings alone (CRU-75)
  anchor+recent    the seeded real recordings, then the run's last N accepted takes (CRU-88)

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
#: CRU-75: every chunk is generated with the anchor (a real recording, never a take of this
#: model) as its ONLY earlier take: no previous take, no lanes, nothing accepted into history.
ANCHOR = 'anchor'
#: CRU-88 (Owen 2026-12-16, after an A/B: 3 anchors + ~5 recent chunks clearly beat 1 anchor
#: + the previous chunk): every chunk is generated with ALL the seeded real anchors (book-wide,
#: never dropped, never a generated take) followed by the most recent N accepted takes of its
#: run, oldest first. Lanes as anchor+previous, with no anchor chunk rendered.
ANCHOR_RECENT = 'anchor+recent'
MODES = (NONE, PREVIOUS, ANCHOR_PREVIOUS, ANCHOR, ANCHOR_RECENT)
ROLES = ('anchor', 'previous')
#: The modes whose anchors are real recordings, seeded, never a take of this model.
REAL_ANCHORS = (ANCHOR, ANCHOR_RECENT)
#: Where the real anchors go in the prompt (the voice's `[voice] anchor_layout`): `history`
#: lays each in as a user/assistant turn ahead of the recent takes (as before); `references`
#: as numbered references in the system block (Fish's layout; voices finetuned that way).
ANCHOR_LAYOUTS = ('history', 'references')
#: `history_chunks` "max" keeps at most this many recent takes per run (CRU-88: a bounded
#: list, so memory doesn't grow over a book); the fixed context trims below it.
MAX_RECENT = 16


def parse_recent(value) -> Optional[int]:
    """`history_chunks` off the wire: None or 'max' -> None (as many as fit, from the last
    MAX_RECENT); else an int >= 0."""
    if value is None or value == 'max':
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'history_chunks {value!r} is a number of recent takes (0 or more) '
                         'or "max".')
    return int(value)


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
                 chapters: Optional[Dict[int, object]] = None, recent=None):
        self.mode = parse_mode(mode)
        #: CRU-88: anchor+recent's recent takes per chunk; None is "max".
        self.recent = parse_recent(recent)
        #: The seeded real anchors (anchor, anchor+recent), in order, book-wide.
        self._anchors: List[_Take] = []
        #: anchor+recent: (chapter, lane) -> that run's kept recent takes, oldest first.
        self._recent: Dict[object, List[_Take]] = {}
        #: anchor+recent: chunk index -> {index, kept, used}: recent takes it had vs was fed
        #: (a retake of the chunk replaces its entry).
        self.use: Dict[int, dict] = {}
        self.directory = directory
        self.sample_rate = int(sample_rate)
        #: chunk index -> chapter (None: the batch is one chapter).
        self.chapters = dict(chapters or {})
        #: CRU-66: chunk index -> lane within its chapter (None: the chapter's own run).
        self.lanes: Dict[int, object] = {}
        self._anchor: Dict[object, _Take] = {}
        #: (chapter, lane) -> that run's last accepted take.
        self._previous: Dict[object, _Take] = {}
        #: A resume by gaps: chunk index -> the take that immediately precedes it.
        self.before: Dict[int, _Take] = {}
        #: ANCHOR_LAYOUTS; set by the engine (`set_history(anchor_layout=...)`).
        self.anchor_layout = 'history'

    @property
    def reference_count(self) -> int:
        """How many leading takes of `takes_for` go in the system block as references: the
        real anchors under the `references` layout, else none."""
        if self.anchor_layout == 'references' and self.mode in REAL_ANCHORS:
            return len(self._anchors)
        return 0

    @property
    def active(self) -> bool:
        return self.mode != NONE

    def chapter_of(self, index: int):
        return self.chapters.get(index)

    def lane_of(self, index: int):
        return self.lanes.get(int(index))

    def seed(self, chapter, text: str, path: str, seconds: float, role: str = 'previous',
             before=None) -> None:
        """A take accepted before this render (a resume). `role` anchor or previous;
        `before` (book lanes, a resume by gaps): the chunk this take immediately precedes."""
        if role not in ROLES:
            raise ValueError(f'a history seed is {list(ROLES)}, not {role!r}.')
        if not os.path.isfile(path):
            raise ValueError(f'history seed for chapter {chapter!r}: no audio at {path}.')
        take = _Take(text, path, seconds)
        if self.mode in REAL_ANCHORS and role == 'anchor':
            # CRU-88: every anchor seed is kept, in order, book-wide (whatever its chapter).
            if before is not None:
                raise ValueError('an anchor seed is book-wide and names no `before`.')
            self._anchors.append(take)
            return
        if self.mode == ANCHOR:
            raise ValueError('history anchor takes only an anchor seed (one or more), not a '
                             'previous take.')
        if before is not None:
            if role != 'previous':
                raise ValueError('the anchor seed is book-wide and names no `before`.')
            self.before[int(before)] = take
            return
        if self.mode == ANCHOR_RECENT:
            # A resumed run's earlier takes, oldest first; never promoted to an anchor.
            self._keep((chapter, None), take)
        elif role == 'anchor':
            self._anchor[chapter] = take
        else:
            self._previous[(chapter, None)] = take
            self._anchor.setdefault(chapter, take)

    @property
    def recent_limit(self) -> int:
        """How many recent takes a run keeps (CRU-88): `history_chunks`, or MAX_RECENT."""
        return MAX_RECENT if self.recent is None else int(self.recent)

    def _keep(self, key, take: _Take) -> None:
        """A run's newest accepted take: anchor+recent appends it to the run's bounded list
        of recent takes; the other modes keep it as the run's previous."""
        if self.mode == ANCHOR_RECENT:
            kept = self._recent.setdefault(key, [])
            kept.append(take)
            del kept[:max(0, len(kept) - self.recent_limit)]
        else:
            self._previous[key] = take

    def recent_kept(self, chapter, lane=None) -> int:
        """anchor+recent: how many recent takes the run's next chunk may be fed."""
        return len(self._recent.get((chapter, lane), ()))

    def anchor_count(self) -> int:
        return len(self._anchors)

    def anchor_pace(self) -> Optional[float]:
        """The real anchors' characters a second, or None with none (CRU-100)."""
        seconds = sum(t.seconds for t in self._anchors)
        return sum(len(t.text) for t in self._anchors) / seconds if seconds > 0 else None

    def takes_for(self, chapter, lane=None, recent=None) -> List[Tuple[str, str]]:
        """(text, wav path) pairs, oldest first, for the next chunk of the chapter's run
        (`lane`, CRU-66; None is the chapter's own). `recent` (anchor+recent, CRU-88): feed
        only the newest that many recent takes (None: all kept); the anchors always go."""
        return [(t.text, t.path) for t in self._takes(chapter, lane, recent)]

    def frames_for(self, chapter, frames_per_second: float, lane=None,
                   recent=None) -> Tuple[int, int]:
        """(audio frames, text characters) the history adds to the next prompt."""
        takes = self._takes(chapter, lane, recent)
        return (int(sum(t.seconds for t in takes) * frames_per_second + 0.999),
                sum(len(t.text) for t in takes))

    def note_use(self, index: int, kept: int, used: int) -> None:
        """anchor+recent: chunk `index` had `kept` recent takes and was fed `used`."""
        self.use[int(index)] = {'index': int(index), 'kept': int(kept), 'used': int(used)}

    def report(self) -> Optional[dict]:
        """anchor+recent's summary for the job's `done` (CRU-88): what was asked, how many
        anchors went with every chunk, and the recent takes used per chunk (min, median,
        max); `trimmed` counts chunks fed fewer than their run had (the fixed context)."""
        if self.mode != ANCHOR_RECENT:
            return None
        entries = sorted(self.use.values(), key=lambda entry: entry['index'])
        used = sorted(entry['used'] for entry in entries)
        trimmed = [entry for entry in entries if entry['used'] < entry['kept']]
        middle = (None if not used else used[len(used) // 2] if len(used) % 2
                  else (used[len(used) // 2 - 1] + used[len(used) // 2]) / 2)
        return {'asked': 'max' if self.recent is None else int(self.recent),
                'kept_limit': self.recent_limit, 'anchors': len(self._anchors),
                'anchor_layout': self.anchor_layout,
                'chunks': len(used), 'used_min': used[0] if used else None,
                'used_median': middle, 'used_max': used[-1] if used else None,
                'trimmed': len(trimmed),
                'trimmed_chunks': [entry['index'] for entry in trimmed][:50]}

    def _takes(self, chapter, lane=None, recent=None) -> List[_Take]:
        if self.mode == NONE:
            return []
        if self.mode == ANCHOR:
            # The seeded anchors alone, book-wide (CRU-88: every one, in order).
            return list(self._anchors)
        if self.mode == ANCHOR_RECENT:
            kept = self._recent.get((chapter, lane), [])
            count = len(kept) if recent is None else max(0, min(int(recent), len(kept)))
            return list(self._anchors) + (list(kept[len(kept) - count:]) if count else [])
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

    def has_anchor(self, chapter=None) -> bool:
        if self.mode in REAL_ANCHORS:
            return bool(self._anchors)
        return chapter in self._anchor

    def prime(self, chapter, lane, index: int) -> bool:
        """A lane that starts at chunk `index` takes the seed that precedes it (a resume by
        gaps) as its previous; True when there was one."""
        take = self.before.get(int(index))
        if take is None:
            return False
        if self.mode == ANCHOR_RECENT:
            self._recent[(chapter, lane)] = [take]
        else:
            self._previous[(chapter, lane)] = take
        return True

    def adopt(self, chapter, lane) -> bool:
        """anchor+recent: a lane not primed by a `before` seed takes the run's resumed takes
        (previous seeds with no `before`, keyed on the run itself); True when it did."""
        if self.mode != ANCHOR_RECENT or (chapter, lane) in self._recent:
            return False
        kept = self._recent.pop((chapter, None), None)
        if not kept:
            return False
        self._recent[(chapter, lane)] = kept
        return True

    def accept_codes(self, chapter, index: int, text: str, frames: int,
                     frames_per_second: float, lane=None) -> str:
        """Keep a take as the run's previous from its CODES, before its audio exists (send-on-
        codes, Owen 2026-12-10): the prompt carries the codes, and `write_audio` lays the
        file at the returned path when the audio comes. Never a chapter's anchor."""
        if self.mode == ANCHOR:
            raise ValueError('history anchor never accepts a generated take.')
        os.makedirs(self.directory, exist_ok=True)
        path = os.path.join(self.directory, f'take-{int(index)}.wav')
        self._keep((chapter, lane), _Take(text, path, frames / float(frames_per_second)))
        return path

    def write_audio(self, path: str, audio) -> None:
        """The audio of a take kept by `accept_codes` (for a resume and the re-encode path)."""
        import soundfile as sf
        sf.write(path, audio, self.sample_rate, subtype='PCM_16')

    def accept(self, chapter, index: int, text: str, audio, lane=None) -> str:
        """Keep a chunk's accepted take as the chapter's history; returns its wav path."""
        if self.mode == ANCHOR:
            raise ValueError('history anchor never accepts a generated take.')
        import soundfile as sf
        os.makedirs(self.directory, exist_ok=True)
        path = os.path.join(self.directory, f'take-{int(index)}.wav')
        sf.write(path, audio, self.sample_rate, subtype='PCM_16')
        take = _Take(text, path, len(audio) / float(self.sample_rate))
        if self.mode != ANCHOR_RECENT:
            # anchor+previous's anchor is the chapter's first generated take; anchor+recent's
            # are the real recordings only (CRU-88: a generated take is never promoted).
            self._anchor.setdefault(chapter, take)
        self._keep((chapter, lane), take)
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


#: How far (a fraction of a lane's share of characters) a seam moves to land on a chapter
#: start (Owen, 2026-12-10: book lanes, a seam at a chapter start loses nothing).
CHAPTER_SNAP = 0.10
#: Lane plans: `chapter` (CRU-66, one anchor and its lanes per chapter) or `book` (Owen,
#: 2026-12-10: one anchor for the whole job, `width` lanes over all of it).
LANE_SCOPES = ('chapter', 'book')


def plan_lanes(rows, chapters: Dict[int, object], width: int,
               min_lane: int = MIN_LANE_CHUNKS, paragraph_starts=None, chapter_starts=None):
    """CRU-66: lay a history batch out in lanes so `width` rows can run at once.

    Each chapter's first chunk is its ANCHOR and renders first, alone. The rest of the
    chapter splits into contiguous lanes, balanced by characters, cut only at chunk
    boundaries; every lane renders in order with the anchor plus its own previous take,
    and a lane's first chunk gets the anchor alone. Lanes are shared out over the chapters
    in proportion to their characters, at least one each, and never so many that a lane
    is shorter than `min_lane` chunks: floor(remaining / 4) lanes where that fills the
    width, else floor(remaining / min_lane). With as many chapters as the width, each
    chapter is one lane (no split).

    `paragraph_starts` (chunk indices BookForge marked `paragraph_start`): a seam (the
    start of a chapter's 2nd, 3rd... lane) moves to a paragraph start when one lies within
    a third of a lane's share of characters of the balanced cut and the min-lane rule allows it.
    None or empty is no preference. A seam never crosses a chapter.

    `chapter_starts` (book lanes: the job is ONE run, `chapters` all None): a seam moves to
    a chapter start first, when one lies within CHAPTER_SNAP of a lane's share of the
    balanced cut, before it looks for a paragraph start.

    Returns [{'chapter', 'anchor': index, 'lanes': [[index, ...], ...],
    'seams': [{'at': index, 'paragraph_start': bool}, ...]}] in chapter order.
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
    starts = {int(i) for i in (paragraph_starts or ())}
    heads = {int(i) for i in (chapter_starts or ())}
    out = []
    for plan in plans:
        lanes = (_split(plan['rest'], plan['count'], min_lane, starts, heads)
                 if plan['rest'] else [])
        indices = [[int(index) for index, _ in lane] for lane in lanes]
        out.append({'chapter': plan['chapter'], 'anchor': plan['anchor'], 'lanes': indices,
                    'seams': [{'at': lane[0], 'paragraph_start': lane[0] in starts,
                               **({'chapter_start': lane[0] in heads}
                                  if chapter_starts is not None else {})}
                              for lane in indices[1:]]})
    return out


#: Whole-chapter lanes fall back to splitting by chunks when one lane would carry more than
#: this many times the average lane's characters (Owen, 2026-12-10).
CHAPTER_LANE_LIMIT = 1.5


def _runs(rows):
    """`rows` (index order) split where the indices jump: the job's contiguous runs."""
    runs, current = [], []
    for row in rows:
        if current and int(row[0]) != int(current[-1][0]) + 1:
            runs.append(current)
            current = []
        current.append(row)
    if current:
        runs.append(current)
    return runs


def plan_gap_lanes(rows, chapters: Dict[int, object], width: int,
                   min_lane: int = MIN_LANE_CHUNKS, paragraph_starts=None,
                   anchor_seeded: bool = False):
    """A resume by gaps (Owen, 2026-12-10): the job's chunks are runs of indices (the gaps
    a book still needs). Each run starts a lane at its first chunk, with the seed that
    precedes it; a long run splits into further lanes (balanced by characters, seams moved
    to a chapter start, else a paragraph start, as book lanes are) until the lanes fill the
    width, and no lane crosses from one run into another. With an anchor seed no anchor
    chunk renders; without one the job's first chunk is the anchor (`anchor_note` says so)."""
    ordered = sorted(rows, key=lambda r: int(r[0]))
    if not ordered:
        return []
    starts = {int(i) for i in (paragraph_starts or ())}
    heads = {int(index) for n, (index, _) in enumerate(ordered)
             if n and chapters.get(int(index)) != chapters.get(int(ordered[n - 1][0]))}
    note = None
    if anchor_seeded:
        anchor, rest = None, ordered
    else:
        anchor, rest = int(ordered[0][0]), ordered[1:]
        if int(ordered[0][0]) != 0:
            note = (f'no anchor seed and the job starts at chunk {ordered[0][0]}, so that '
                    'chunk is the anchor')
    runs = _runs(rest)
    gap_starts = {int(run[0][0]) for run in _runs(ordered)}
    min_lane = max(1, int(min_lane))
    counts = [1] * len(runs)
    caps = [max(1, len(run) // min_lane) for run in runs]
    chars = [sum(len(t) for _, t in run) for run in runs]
    spare = max(0, int(width) - len(runs))
    while spare > 0:
        open_runs = [n for n in range(len(runs)) if counts[n] < caps[n]]
        if not open_runs:
            break
        best = max(open_runs, key=lambda n: chars[n] / counts[n])
        counts[best] += 1
        spare -= 1
    lanes = []
    for run, count in zip(runs, counts):
        lanes += _split(run, count, min_lane, starts, heads)
    indices = [[int(index) for index, _ in lane] for lane in lanes if lane]
    plan = {'chapter': None, 'scope': 'book', 'mode': 'gaps', 'anchor': anchor,
            'anchor_seeded': bool(anchor_seeded), 'lanes': indices,
            'seams': [{'at': lane[0], 'gap_start': lane[0] in gap_starts,
                       'chapter_start': lane[0] in heads,
                       'paragraph_start': lane[0] in starts} for lane in indices[1:]]}
    if note:
        plan['anchor_note'] = note
    return [plan]


def plan_book_lanes(rows, chapters: Dict[int, object], width: int,
                    min_lane: int = MIN_LANE_CHUNKS, paragraph_starts=None):
    """Owen, 2026-12-10: ONE anchor for the whole job (its first chunk) and `width` lanes over
    the rest, each lane in order with the anchor plus its own previous take, carried across
    a chapter boundary inside it.

      chapters  (at least as many chapters after the anchor as lanes) whole chapters are
                grouped into contiguous lanes balanced by characters, so every seam is a
                chapter start; when that leaves a lane over CHAPTER_LANE_LIMIT times the
                average, the plan falls back to chunks;
      chunks    (fewer chapters, none, or that fallback) the rest is cut into lanes balanced
                by characters at chunk boundaries, a seam moving to a chapter start within
                CHAPTER_SNAP of a lane's share, else a paragraph start within a third.

    The lane count is plan_lanes' for one run (floor(rest / 4) lanes where that fills the
    width, else floor(rest / min_lane), at most `width`). Returns the one plan in a list:
    {'chapter': None, 'scope': 'book', 'mode', 'anchor', 'lanes', 'seams'}.
    """
    ordered = sorted(rows, key=lambda r: int(r[0]))
    if not ordered:
        return []
    anchor, rest = int(ordered[0][0]), ordered[1:]
    starts = {int(i) for i in (paragraph_starts or ())}
    heads = set()
    for n, (index, _) in enumerate(ordered):
        if n and chapters.get(int(index)) != chapters.get(int(ordered[n - 1][0])):
            heads.add(int(index))
    one = plan_lanes(ordered, {int(i): None for i, _ in ordered}, width, min_lane)
    count = len(one[0]['lanes']) if one else 0
    groups, current = [], []
    for index, text in rest:
        if current and int(index) in heads:
            groups.append(current)
            current = []
        current.append((index, text))
    if current:
        groups.append(current)
    mode, lanes = 'chunks', None
    if count and len(groups) >= count:
        bins = _split([(g[0][0], ''.join(t for _, t in g)) for g in groups], count, 1)
        packed, at = [], 0
        for part in bins:
            packed.append([row for g in groups[at:at + len(part)] for row in g])
            at += len(part)
        sizes = [sum(len(t) for _, t in lane) for lane in packed]
        if max(sizes) <= CHAPTER_LANE_LIMIT * (sum(sizes) / len(sizes)):
            mode, lanes = 'chapters', packed
    if lanes is None:
        lanes = _split(rest, count, min_lane, starts, heads) if count else []
    indices = [[int(index) for index, _ in lane] for lane in lanes]
    return [{'chapter': None, 'scope': 'book', 'mode': mode, 'anchor': anchor,
             'lanes': indices,
             'seams': [{'at': lane[0], 'chapter_start': lane[0] in heads,
                        'paragraph_start': lane[0] in starts} for lane in indices[1:]]}]


def _split(rows, count: int, min_lane: int = 1, starts=frozenset(), heads=frozenset()):
    """`rows` into `count` contiguous parts, each at least `min_lane` rows where the count
    allows, with characters as even as the chunk boundaries allow. Each cut goes to the
    boundary nearest its share of the total; with paragraph starts given, to the nearest
    paragraph start instead when one lies within a third of a share of that point."""
    count = max(1, min(int(count), len(rows)))
    floor = max(1, min(int(min_lane), len(rows) // count))
    total = sum(len(text) for _, text in rows)
    share = total / count
    cumulative = [0]
    for _, text in rows:
        cumulative.append(cumulative[-1] + len(text))
    cuts, previous = [], 0
    for k in range(1, count):
        lowest = previous + floor                       # this part keeps `floor` rows
        highest = len(rows) - floor * (count - k)       # the parts after it keep theirs
        target = share * k
        allowed = range(lowest, highest + 1)
        nearest = min(allowed, key=lambda j: (abs(cumulative[j] - target), j))
        chaptered = [j for j in allowed if int(rows[j][0]) in heads
                     and abs(cumulative[j] - target) <= share * CHAPTER_SNAP]
        marked = [j for j in allowed if int(rows[j][0]) in starts
                  and abs(cumulative[j] - target) <= share / 3]
        closest = lambda js: min(js, key=lambda j: (abs(cumulative[j] - target), j))  # noqa: E731
        cut = (closest(chaptered) if chaptered else closest(marked) if marked else nearest)
        cuts.append(cut)
        previous = cut
    bounds = [0, *cuts, len(rows)]
    return [rows[a:b] for a, b in zip(bounds, bounds[1:])]

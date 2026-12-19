"""Batched Drama 3 decoding in MLX: several lines per forward pass (CRU-60).

mlx-audio's `fish_drama3.Model.generate` renders one sequence at a time. This module
drives the SAME model objects (backbone, semantic head, tower, codec, prompt builder and
per-row prefill are mlx-audio's own) through a batched decode loop of its own, the way
`engine/higgs/mlx_backend.py` batches Higgs:

  prefill    PER ROW, with mlx-audio's own `_start_caches` / `_prefill` (the voice's
             system block is prefilled once and copied), so a row's caches are exactly
             what the single-sequence path would hold.
  join       the row's caches are merged into the batch: full-attention KV (backbone and
             tower) into a left-padded `BatchKVCache`, Gated DeltaNet conv/recurrent state
             (`ArraysCache`) concatenated on the batch axis. A row may join while others
             are mid-sentence (continuous batching).
  step       one forward for every active row: semantic head, RAS, the 13-layer tower
             (codebooks 1..9), and the backbone on the new frame. The MoE gathers each
             row's 8 experts in one `gather_qmm`.
  sampling   PER ROW. Every row draws from its OWN key chain, seeded by its own seed, in
             the order mlx-audio's global RNG would draw for it alone (main, RAS retry,
             codebooks 1..9), so a row's tokens do not depend on what it is batched with
             (up to float differences between batch shapes; see `width_match` in the
             CRU-60 log). Rows with different sampling share a step: only the sampling ops
             are grouped.
  retire     a row ends on EOS or on its own frame cap, independently; its codes are
             decoded at once with the fp32 codec and handed over while the rest go on.

Sampling matches mlx-audio 0.6.8 (which matches sglang-omni 0.2.0): RAS over the last 16
main tokens, exact id, EOS exempt, a repeat redrawn at 1.0 / top_k 30 / top_p 0.95; the
main token's top_p keeps the crossing token; codebook heads use top_k min(request, 30).

PIPELINED like mlx-audio's `_frames`: step n+1 is queued before step n's tokens are read,
so the GPU never waits on the host. A row that ended at step n has one wasted step in
n+1, and is dropped from the caches before n+2 is built.

Importing this module costs no MLX: everything MLX is imported inside the functions, so
the worker's registry can import it on any machine.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

#: Draws per row per step, in mlx-audio's order: main, RAS retry, codebooks 1..9.
DRAWS_PER_STEP = 11

#: CRU-65: encoded takes and anchor-prefix snapshots kept. A snapshot is the KV of the
#: system block plus one ~30 s take (roughly 100 MB); one per chapter in flight is enough.
#: CRU-88: 256 codes (each a few tens of KB): anchor+recent feeds every lane its anchors
#: plus up to 16 recent takes, and a take's generated codes evicted early would be
#: re-encoded from its audio instead, a different prompt.
CODES_CACHE_SIZE = 256
PREFIX_CACHE_SIZE = 16

#: CRU-67: sample every row of a step with one vmapped draw instead of one categorical per
#: row (DRAMA3_MLX_FAST_SAMPLING=1). Off by default: it changes the tokens a seed gives.
import os as _os
FAST_SAMPLING = (_os.environ.get('DRAMA3_MLX_FAST_SAMPLING') or '').strip() == '1'
#: CRU-67: decode a retired row's codes on a second thread and MLX stream, so the batch keeps
#: stepping instead of stalling every row for the codec (DRAMA3_MLX_DECODE_THREAD=1).
#: On by default; DRAMA3_MLX_DECODE_THREAD=0 decodes on the batch thread again.
DECODE_THREAD = (_os.environ.get('DRAMA3_MLX_DECODE_THREAD') or '1').strip() != '0'
#: CRU-67: prefill a new row on a second thread and stream while the batch keeps stepping;
#: the row joins at the next step after its prefill is done (DRAMA3_MLX_PREFILL_THREAD=1).
PREFILL_THREAD = (_os.environ.get('DRAMA3_MLX_PREFILL_THREAD') or '').strip() == '1'

#: Frames per codec call when a row is decoded (mlx-audio's DECODE_FRAMES): the codec's
#: working set grows with the frames of one call.
DECODE_FRAMES = 64


@dataclass
class RowRequest:
    """One line to render. `max_frames` is the row's own cap (Crucible's `cap_frames`)."""

    text: str
    seed: int
    max_frames: int
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: float = 0.9
    ref_audio: object = None
    ref_text: Optional[str] = None
    tag: object = None
    #: CRU-62: (text, wav path) of earlier accepted takes, oldest first.
    history: tuple = ()
    #: CRU-65: the first history take is the chapter's anchor (anchor+previous), so the
    #: prompt through its turn is the same for every chunk of the chapter and is reused.
    history_anchor: bool = False
    #: anchor_layout `references`: (text, wav path) of the real anchors, in order, laid into
    #: the system block as `[Reference n]` blocks after the voice's own clip (if any).
    references: tuple = ()
    #: Send-on-codes (Owen, 2026-12-10): called once with the row's codes when it retires,
    #: before the codec decodes them (from the batch thread).
    on_codes: Optional[Callable] = None

    def sampling_key(self):
        return (float(self.temperature), _norm_top_k(self.top_k), float(self.top_p))


@dataclass
class RowResult:
    """What a retired row hands over."""

    request: RowRequest
    codes: object                 # np.int32 [num_codebooks, frames]
    audio: Optional[np.ndarray]   # float32 mono, or None when decoding was not asked for
    frames: int
    ended: str                    # 'eos' or 'cap'
    mains: List[int] = field(default_factory=list)   # every sampled main token, EOS included
    prefill_s: float = 0.0
    wall_s: float = 0.0           # from admission to retirement
    decode_s: float = 0.0
    error: Optional[BaseException] = None   # the decode failed (decode thread only)


def _norm_top_k(top_k):
    if top_k is None:
        return None
    top_k = int(top_k)
    return None if top_k <= 0 else top_k


class FrameKeeper:
    """mlx-audio's per-row frame bookkeeping (`Model._frames`), without MLX.

    The model often ends a turn with <|semantic:0|> right before EOS; that frame decodes
    to a click, so it is held back one step and dropped when EOS follows.
    """

    def __init__(self, max_frames: int, eos_id: int, semantic_begin: int):
        self.max_frames = int(max_frames)
        self.eos_id = int(eos_id)
        self.semantic_begin = int(semantic_begin)
        self.kept: list = []
        self.held = None
        self.steps = 0
        self.ended: Optional[str] = None

    def take(self, token: int, frame) -> bool:
        """Record step `self.steps`' main token and its frame; True when the row is done."""
        if self.ended:
            raise RuntimeError('FrameKeeper.take after the row ended')
        self.steps += 1
        if int(token) == self.eos_id:
            self.held = None
            self.ended = 'eos'
            return True
        if self.held is not None:
            self.kept.append(self.held)
        self.held = frame
        if int(token) != self.semantic_begin:
            self.kept.append(self.held)
            self.held = None
        if self.steps >= self.max_frames:
            if self.held is not None:
                self.kept.append(self.held)
                self.held = None
            self.ended = 'cap'
            return True
        return False


def patch_tower_attention() -> None:
    """Let the tower's attention take a left-padded batch cache.

    mlx-audio's `TowerAttention` passes no mask at one position and uses the cache's
    offset for RoPE. With rows of different lengths in one `BatchKVCache`, the offset is
    per row (mx.fast.rope takes an array) and the padding must be masked. For a plain
    KVCache, and for a batch with no padding, the call is exactly mlx-audio's.
    """
    import mlx.core as mx
    from mlx_audio.tts.models.fish_drama3 import tower as tower_mod

    if getattr(tower_mod.TowerAttention, '_crucible_batched', False):
        return

    def __call__(self, x, cache):
        B, T, _ = x.shape
        splits = [self.q_width, 2 * self.q_width, 2 * self.q_width + self.kv_width]
        q, gate, k, v = mx.split(self.wqkv(x), splits, axis=-1)
        q = self.q_norm(q.reshape(B, T, self.n_head, self.head_dim))
        k = self.k_norm(k.reshape(B, T, self.n_kv, self.head_dim))
        v = v.reshape(B, T, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        q = self._rope(q.transpose(0, 2, 1, 3), cache.offset)
        k = self._rope(k.transpose(0, 2, 1, 3), cache.offset)
        if isinstance(cache, RowsKVCache):
            mask = cache.make_mask(T)
        else:
            mask = 'causal' if T > 1 else None
        k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim ** -0.5, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, self.q_width)
        return self.wo(out * mx.sigmoid(gate))

    tower_mod.TowerAttention.__call__ = __call__
    tower_mod.TowerAttention._crucible_batched = True


def _rows_kv_cache_class():
    """`RowsKVCache`, built on first use so this module imports without MLX."""
    global RowsKVCache
    if RowsKVCache is not None:
        return RowsKVCache
    from mlx_audio.lm.models.cache import BatchKVCache, create_causal_mask
    import mlx.core as mx

    class _RowsKVCache(BatchKVCache):
        """mlx-lm's BatchKVCache with the padding mirrored on the host.

        Upstream's `filter` reads the minimum padding with `.item()`, which waits for
        the step already queued and stalls the pipeline; here the padding is known on
        the host. A batch with no padding at one position gets NO mask, exactly as a
        plain KVCache would, so a width-1 batch computes what mlx-audio computes.
        """

        def __init__(self, left_padding):
            super().__init__(left_padding)
            self.pads = [int(p) for p in left_padding]

        def make_mask(self, N, return_array=False, **kwargs):
            if N == 1 and not any(self.pads):
                return None
            return create_causal_mask(N, offset=self._idx, left_padding=self.left_padding,
                                      **kwargs)

        def filter(self, keep):
            keep = [int(i) for i in keep]
            index = mx.array(keep, dtype=mx.int32)
            if self.keys is not None:
                self.keys = self.keys[index]
                self.values = self.values[index]
            self.offset = self.offset[index]
            self.left_padding = self.left_padding[index]
            self.pads = [self.pads[i] for i in keep]
            shift = min(self.pads) if self.pads else 0
            if shift > 0:
                if self.keys is not None:
                    self.keys = self.keys[..., shift:, :]
                    self.values = self.values[..., shift:, :]
                self._idx -= shift
                self.left_padding = self.left_padding - shift
                self.pads = [p - shift for p in self.pads]

        def extend(self, other):
            top = max(self._idx, other._idx)
            mine = [p + top - self._idx for p in self.pads]
            theirs = [p + top - other._idx for p in other.pads]
            super().extend(other)
            self.pads = mine + theirs

    RowsKVCache = _RowsKVCache
    return RowsKVCache


RowsKVCache = None


def _to_batch(cache):
    """One row's prefill cache (KVCache or ArraysCache) as a batch-of-one cache."""
    from mlx_audio.lm.models.cache import ArraysCache, KVCache
    if isinstance(cache, KVCache):
        return _rows_kv_cache_class().merge([cache])
    if isinstance(cache, ArraysCache):
        return cache
    raise TypeError(f'unexpected cache type {type(cache).__name__}')


def _filter(cache, keep: list) -> None:
    import mlx.core as mx
    from mlx_audio.lm.models.cache import ArraysCache
    if isinstance(cache, ArraysCache):
        index = mx.array(keep, dtype=mx.int32)
        cache.cache = [c[index] if c is not None else None for c in cache.cache]
    else:
        cache.filter(keep)


def _extend(cache, other) -> None:
    from mlx_audio.lm.models.cache import ArraysCache
    if isinstance(cache, ArraysCache):
        import mlx.core as mx
        cache.cache = [mx.concatenate([a, b]) for a, b in zip(cache.cache, other.cache)]
    else:
        cache.extend(other)


def _cache_arrays(caches) -> list:
    """Every array a list of mlx-lm caches holds (their `state`, Nones skipped)."""
    import mlx.core as mx
    out, stack = [], [c.state for c in caches]
    while stack:
        item = stack.pop()
        if isinstance(item, mx.array):
            out.append(item)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return out


class _Row:
    """A row in flight."""

    def __init__(self, request: RowRequest, keeper: FrameKeeper, key, admitted: float,
                 prefill_s: float):
        self.request = request
        self.keeper = keeper
        self.key = key
        self.admitted = admitted
        self.prefill_s = prefill_s
        self.mains: list = []
        self.frames: list = []     # (step frame array [B,1,11], position) per step


class Drama3Batcher:
    """Drives one loaded mlx-audio fish_drama3 `Model` at up to `width` rows per step.

    Single-threaded: every MLX call happens in the thread that calls `run`. A server
    feeds it through `pull` (a callable returning the next RowRequest or None).
    """

    def __init__(self, model, width: int, decode: bool = True, log: Callable = None):
        if width < 1:
            raise ValueError(f'Drama3Batcher width {width}: at least 1 row.')
        self.model = model
        self.width = int(width)
        self.decode = bool(decode)
        self._log = log or (lambda *_a, **_k: None)
        patch_tower_attention()
        _rows_kv_cache_class()
        self.steps = 0
        self.row_steps = 0
        # CRU-65: a chapter's anchor never changes, so its codes and the KV of the prompt
        # through its turn are kept (bounded; least recently used goes first).
        self._codes_cache: "OrderedDict" = OrderedDict()
        self._codes_lock = threading.Lock()
        self._early_codes: dict = {}
        self.history_codes_reused = 0
        self._prefix_cache: "OrderedDict" = OrderedDict()
        #: anchor_layout `references`: the voice with the anchors added to its references,
        #: one per (voice, anchors), so its system-block prefill is kept as a voice's is.
        self._anchored_voices: "OrderedDict" = OrderedDict()
        self.prefix_hits = 0
        self.prefix_misses = 0
        # CRU-67: where the batch thread's time goes; prefill and decode stall every row.
        self.time_prefill = 0.0
        self.time_decode = 0.0
        self.time_encode = 0.0
        self._decoder = None          # (executor, [stream]) when DECODE_THREAD
        self._preparer = None         # (executor, [stream]) when PREFILL_THREAD

    # ---- sampling ---------------------------------------------------------------

    @staticmethod
    def _sample_rows(logits, temperature, top_k, top_p, keep_crossing, keys):
        """mlx-audio's `sample_top_k_top_p` over rows [b, V], each row drawing its own
        categorical with its own key. Every op but the draw is row-wise, so a row's
        candidates are what the single-row call computes."""
        import mlx.core as mx
        from mlx_audio.tts.models.fish_drama3.drama3 import MIN_TEMPERATURE
        x = logits.astype(mx.float32) / max(temperature, MIN_TEMPERATURE)
        x = x - x.max(axis=-1, keepdims=True)
        k = x.shape[-1] if top_k is None or top_k <= 0 else min(top_k, x.shape[-1])
        ids = mx.argpartition(-x, kth=k - 1, axis=-1)[..., :k]
        values = mx.take_along_axis(x, ids, axis=-1)
        order = mx.argsort(-values, axis=-1)
        values = mx.take_along_axis(values, order, axis=-1)
        ids = mx.take_along_axis(ids, order, axis=-1)
        probs = mx.exp(values - mx.logsumexp(x, axis=-1, keepdims=True))
        passed = mx.cumsum(probs, axis=-1, inclusive=not keep_crossing)
        dropped = (passed > top_p) & (mx.arange(k) > 0)
        masked = mx.where(dropped, -mx.inf, values)
        if masked.shape[0] == 1:
            choice = mx.random.categorical(masked, key=keys[0])
        elif FAST_SAMPLING:
            # CRU-67: one draw for every row: each row's own Gumbel noise (vmapped over the
            # row keys, so a row still depends only on its seed) and one argmax. Not
            # mlx-audio's categorical, so not token-identical to width 1.
            noise = mx.vmap(lambda key: mx.random.gumbel(shape=(masked.shape[1],), key=key))(
                mx.stack(list(keys)))
            choice = mx.argmax(masked + noise, axis=-1)
        else:
            choice = mx.concatenate([
                mx.random.categorical(masked[i:i + 1], key=keys[i])
                for i in range(masked.shape[0])])
        return mx.take_along_axis(ids, choice[..., None], axis=-1)[..., 0]

    def _sample_grouped(self, logits, groups, keys, keep_crossing, head):
        """Sample every row of `logits` [B, V]: rows that share a sampling are sampled
        together. `groups` maps sampling -> row positions; `head` selects the codebook
        top_k rule."""
        import mlx.core as mx
        from mlx_audio.tts.models.fish_drama3.drama3 import CODEBOOK_TOP_K
        if len(groups) == 1:
            (temperature, top_k, top_p), _positions = next(iter(groups.items()))
            if head:
                top_k = CODEBOOK_TOP_K if top_k is None else min(top_k, CODEBOOK_TOP_K)
            return self._sample_rows(logits, temperature, top_k, top_p, keep_crossing, keys)
        out = [None] * logits.shape[0]
        for (temperature, top_k, top_p), positions in groups.items():
            if head:
                top_k = CODEBOOK_TOP_K if top_k is None else min(top_k, CODEBOOK_TOP_K)
            index = mx.array(positions, dtype=mx.int32)
            ids = self._sample_rows(logits[index], temperature, top_k, top_p,
                                    keep_crossing, [keys[i] for i in positions])
            for j, position in enumerate(positions):
                out[position] = ids[j:j + 1]
        return mx.concatenate(out)

    def _draw_keys(self, rows):
        """DRAWS_PER_STEP subkeys per row, advancing each row's chain the way the global
        RNG advances: split, keep [0] as the state, use [1]."""
        import mlx.core as mx
        state = mx.stack([row.key for row in rows])
        split = mx.vmap(lambda key: mx.random.split(key))
        subs = []
        for _ in range(DRAWS_PER_STEP):
            pair = split(state)
            state = pair[:, 0]
            subs.append(pair[:, 1])
        for i, row in enumerate(rows):
            row.key = state[i]
        # subs[d][i] is row i's d-th key this step.
        return [[subs[d][i] for i in range(len(rows))] for d in range(DRAWS_PER_STEP)]

    # ---- one step ---------------------------------------------------------------

    def _step(self, hidden, frame, history, rows):
        """One frame for every row: (frame [B,1,11], next hidden, history [B,16], main [B])."""
        import mlx.core as mx
        from mlx_audio.tts.models.fish_drama3.drama3 import (
            RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P)
        model = self.model
        groups = {}
        for position, row in enumerate(rows):
            groups.setdefault(row.request.sampling_key(), []).append(position)
        keys = self._draw_keys(rows)
        logits = model.semantic_head(hidden[:, 0]).astype(mx.float32)
        first = model._candidate_ids[
            self._sample_grouped(logits, groups, keys[0], True, False)]
        retry = model._candidate_ids[
            self._sample_rows(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, True, keys[1])]
        repeated = (history == first[:, None]).any(axis=-1)
        main = mx.where(repeated & model.tower.is_semantic(first), retry, first)
        c0 = mx.clip(main - model.semantic_begin, 0, model.tower.vocab_size - 1)
        semantic = model.tower.is_semantic(main)[:, None]
        draw = [2]

        def sample(head_logits):
            ids = self._sample_grouped(head_logits[:, 0], groups, keys[draw[0]], False, True)
            draw[0] += 1
            return ids[:, None]

        codes = model.tower.residual_codes(
            hidden, c0[:, None], semantic, frame, self._tower_cache, sample)
        new_frame = mx.concatenate([main[:, None], *codes], axis=-1)
        new_frame = new_frame[:, None, :].astype(mx.int32)
        next_hidden = model.backbone.model(
            None, cache=self._backbone_cache, input_embeddings=model._embed(new_frame))
        history = mx.concatenate([history[:, 1:], main[:, None]], axis=1)
        return new_frame, next_hidden, history, main

    # ---- rows in and out ----------------------------------------------------------

    def _prefill(self, request: RowRequest):
        """mlx-audio's own prompt and prefill for one row."""
        import mlx.core as mx
        from mlx_audio.tts.models.fish_drama3.chunking import validate_text
        from mlx_audio.tts.models.fish_drama3.drama3 import RAS_WINDOW
        model = self.model
        validate_text(request.text, 'text')
        voice = model._voice(request.ref_audio, request.ref_text)
        # CRU-62: earlier accepted takes, as audio.cpp's `previous_takes` takes them: each
        # take's AUDIO re-encoded by the codec (fish_drama3 session.cpp conditioning_take)
        # and laid in as a user/assistant turn before this chunk's (prompt.cpp; mlx-audio's
        # build_frames lays `history` out the same way).
        turns = [(text, self._codes_of(path)) for text, path in (request.history or ())]
        if request.references:
            voice = self._anchored_voice(
                voice, [(text, self._codes_of(path)) for text, path in request.references])
        frames, system_rows = model.build_frames(voice.references, turns, request.text)
        if request.history_anchor and turns:
            caches, start = self._anchor_caches(voice, turns, request.text, frames, system_rows)
        else:
            caches, start = model._start_caches(frames, system_rows, voice), system_rows
        hidden = model._prefill(frames, caches, start, frames.shape[0])
        history = frames[-RAS_WINDOW:, 0][None]
        return caches, hidden, frames[None, -1:], history

    def _anchored_voice(self, voice, anchors):
        """anchor_layout `references`: `voice` with `anchors` [(text, codes)] after its own
        references, as mlx-audio's own voice object, so build_frames lays them in the system
        block and `_start_caches` keeps that block's prefill on it (bounded, LRU)."""
        from mlx_audio.tts.models.fish_drama3.drama3 import _Voice
        key = (id(voice), tuple(text for text, _ in voice.references)) + tuple((text, tuple(codes.shape), int(codes.sum().item()))
                                   for text, codes in anchors)
        found = self._anchored_voices.pop(key, None)
        if found is None:
            found = _Voice(list(voice.references) + list(anchors))
        self._anchored_voices[key] = found
        while len(self._anchored_voices) > PREFIX_CACHE_SIZE:
            self._anchored_voices.popitem(last=False)
        return found

    def _codes_of(self, path: str):
        """A take's codes, encoded once per file (CRU-65): the anchor is fed back with every
        chunk of its chapter."""
        import os
        model = self.model
        with self._codes_lock:
            early = self._early_codes.get(os.path.abspath(path))
        if early is not None:
            # A take kept from its codes before its audio existed (send-on-codes).
            return early
        stat = os.stat(path)
        key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
        with self._codes_lock:
            codes = self._codes_cache.pop(key, None)
        if codes is None:
            import mlx.core as mx
            started = time.perf_counter()
            codes = model._encode_audio(model._samples(path))
            mx.eval(codes)
            self.time_encode += time.perf_counter() - started
        self._keep_codes(key, codes)
        return codes

    def _keep_codes(self, key, codes) -> None:
        with self._codes_lock:
            self._codes_cache[key] = codes
            while len(self._codes_cache) > CODES_CACHE_SIZE:
                self._codes_cache.popitem(last=False)

    def remember_early_codes(self, path: str, codes) -> None:
        """Send-on-codes: the codes of a take that will be written to `path`, before the file
        exists; later chunks are prompted with them (any thread)."""
        import os
        import mlx.core as mx
        with self._codes_lock:
            self._early_codes[os.path.abspath(path)] = mx.array(np.asarray(codes, dtype=np.int32))
            while len(self._early_codes) > CODES_CACHE_SIZE:
                self._early_codes.pop(next(iter(self._early_codes)))
        self.history_codes_reused += 1

    def remember_codes(self, path: str, codes) -> None:
        """CRU-67: a take written to `path` from a row this batcher generated is fed back
        as those codes instead of the codec's re-encoding of its audio (any thread)."""
        import os
        import mlx.core as mx
        stat = os.stat(path)
        self._keep_codes((os.path.abspath(path), stat.st_mtime_ns, stat.st_size),
                         mx.array(np.asarray(codes, dtype=np.int32)))
        self.history_codes_reused += 1

    def _anchor_caches(self, voice, turns, text, frames, system_rows):
        """Caches holding the prompt through the anchor turn (the first history turn), and
        the row this chunk's prefill starts at (CRU-65).

        The prefix is the same rows in the same order as the full prompt: the system block,
        then the anchor's user/assistant turn. It is prefilled once per chapter from THIS
        prompt's frames, as mlx-audio prefills a voice's system block: the tower is
        teacher-forced up to the turn's last row with the next row's label, which is the
        `<|im_start|>` of the following turn in every chunk's prompt. Each chunk copies it and
        prefills only the rest (the previous take and its own text)."""
        from mlx_audio.tts.models.fish_drama3.drama3 import _copy_cache
        model = self.model
        anchor_text, anchor_codes = turns[0]
        with_anchor, _ = model.build_frames(voice.references, turns[:1], text)
        without, _ = model.build_frames(voice.references, [], text)
        end = system_rows + (with_anchor.shape[0] - without.shape[0])
        key = (id(voice), anchor_text, tuple(anchor_codes.shape),
               int(anchor_codes.sum().item()), end)
        snapshot = self._prefix_cache.pop(key, None)
        if snapshot is None:
            self.prefix_misses += 1
            caches = model._start_caches(frames, system_rows, voice)
            model._prefill(frames, caches, system_rows, end)
            snapshot = tuple([_copy_cache(c) for c in group] for group in caches)
        else:
            self.prefix_hits += 1
        self._prefix_cache[key] = snapshot
        while len(self._prefix_cache) > PREFIX_CACHE_SIZE:
            self._prefix_cache.popitem(last=False)
        return tuple([_copy_cache(c) for c in group] for group in snapshot), end

    def forget_prefixes(self) -> int:
        """Drop the kept prompt-prefix KV snapshots: they were computed through the weights a
        swapped-out adapter made, and a prompt prefilled through another adapter is not this
        voice's. The anchors' codes (the codec's, adapter-free) stay. Returns how many."""
        dropped = len(self._prefix_cache) + len(self._anchored_voices)
        self._prefix_cache.clear()
        self._anchored_voices.clear()     # their system-block prefill is the old adapter's
        return dropped

    def _join(self, request: RowRequest):
        started = time.perf_counter()
        prepared = self._prefill(request)
        return self._join_prepared(request, prepared, started, time.perf_counter() - started)

    def _prepare_aside(self, request: RowRequest):
        """CRU-67: `_prefill` on the prefill thread, evaluated there in its own stream.
        One worker: the codes and anchor caches are only touched by it."""
        import mlx.core as mx
        if self._preparer is None:
            from concurrent.futures import ThreadPoolExecutor
            self._preparer = (ThreadPoolExecutor(1, thread_name_prefix='drama3-prefill'), [])
        executor, streams = self._preparer
        submitted = time.perf_counter()

        def work():
            if not streams:              # MLX streams belong to the thread that made them
                streams.append(mx.new_stream(mx.default_device()))
            started = time.perf_counter()
            with mx.stream(streams[0]):
                prepared = self._prefill(request)
                (backbone, tower), hidden, frame, history = prepared
                mx.eval(hidden, frame, history, _cache_arrays(backbone), _cache_arrays(tower))
            return prepared, time.perf_counter() - started

        return request, submitted, executor.submit(work)

    def _join_prepared(self, request: RowRequest, prepared, started: float, prefill_s: float):
        import mlx.core as mx
        (backbone, tower), hidden, frame, history = prepared
        backbone = [_to_batch(c) for c in backbone]
        tower = [_to_batch(c) for c in tower]
        if not self._rows:
            self._backbone_cache, self._tower_cache = backbone, tower
            self._state = (hidden, frame, history)
        else:
            for mine, theirs in zip(self._backbone_cache, backbone):
                _extend(mine, theirs)
            for mine, theirs in zip(self._tower_cache, tower):
                _extend(mine, theirs)
            h, f, hist = self._state
            self._state = (mx.concatenate([h, hidden]), mx.concatenate([f, frame]),
                           mx.concatenate([hist, history]))
        self.time_prefill += prefill_s
        keeper = FrameKeeper(request.max_frames, self.model.eos_id, self.model.semantic_begin)
        row = _Row(request, keeper, mx.random.key(int(request.seed)), started, prefill_s)
        self._rows.append(row)
        return row

    def _drop(self, keep: list) -> None:
        import mlx.core as mx
        for cache in self._backbone_cache:
            _filter(cache, keep)
        for cache in self._tower_cache:
            _filter(cache, keep)
        index = mx.array(keep, dtype=mx.int32)
        self._state = tuple(a[index] for a in self._state)
        self._rows = [self._rows[i] for i in keep]

    def _codes(self, row: _Row):
        import mlx.core as mx
        kept = row.keeper.kept
        if not kept:
            return np.zeros((self.model.num_codebooks, 0), dtype=np.int32)
        stacked = mx.stack([frame[position, 0, 1:] for frame, position in kept], axis=1)
        return np.array(stacked).astype(np.int32)

    def decode_codes(self, codes: np.ndarray) -> np.ndarray:
        """mlx-audio's `_result` decode: the codec from a reset streaming state, 64
        frames per call, fp32."""
        import mlx.core as mx
        codec = self.model.codec
        codec.reset_streaming_state()
        pieces = []
        frames = codes.shape[1]
        for begin in range(0, frames, DECODE_FRAMES):
            chunk = mx.array(codes[:, begin:begin + DECODE_FRAMES])[None]
            pieces.append(codec.streaming_step(chunk)[0, 0])
            mx.eval(pieces[-1])
        audio = mx.concatenate(pieces) if pieces else mx.zeros((0,), mx.float32)
        mx.eval(audio)
        return np.array(audio, dtype=np.float32)

    def _retire(self, row: _Row, on_retire) -> None:
        codes = self._codes(row)
        early = getattr(row.request, 'on_codes', None)
        if early is not None:
            try:
                early(codes)
            except Exception as exc:          # noqa: BLE001 - the render goes on regardless
                self._log(f'[DRAMA3] on_codes failed: {exc}', flush=True)
        audio, decode_s = None, 0.0
        if self.decode and DECODE_THREAD:
            self._decode_aside(row, codes, on_retire)
            return
        if self.decode:
            started = time.perf_counter()
            audio = self.decode_codes(codes)
            decode_s = time.perf_counter() - started
            self.time_decode += decode_s
        on_retire(RowResult(
            request=row.request, codes=codes, audio=audio, frames=int(codes.shape[1]),
            ended=row.keeper.ended, mains=list(row.mains), prefill_s=row.prefill_s,
            wall_s=time.perf_counter() - row.admitted, decode_s=decode_s))

    def _decode_aside(self, row: _Row, codes, on_retire) -> None:
        """CRU-67: decode on one worker thread with its own stream; the result goes to
        `on_retire` from that thread. One worker keeps the codec's streaming state single."""
        import mlx.core as mx
        if self._decoder is None:
            from concurrent.futures import ThreadPoolExecutor
            self._decoder = (ThreadPoolExecutor(1, thread_name_prefix='drama3-decode'), [])
        executor, streams = self._decoder

        def work():
            started = time.perf_counter()
            audio, error = None, None
            try:
                if not streams:              # MLX streams belong to the thread that made them
                    streams.append(mx.new_stream(mx.default_device()))
                with mx.stream(streams[0]):
                    audio = self.decode_codes(codes)
            except BaseException as exc:     # noqa: BLE001 - handed to the caller
                error = exc
            decode_s = time.perf_counter() - started
            self.time_decode += decode_s
            on_retire(RowResult(
                request=row.request, codes=codes, audio=audio, frames=int(codes.shape[1]),
                ended=row.keeper.ended, mains=list(row.mains), prefill_s=row.prefill_s,
                wall_s=time.perf_counter() - row.admitted, decode_s=decode_s, error=error))

        executor.submit(work)

    # ---- the loop -----------------------------------------------------------------

    def run(self, pull: Callable[[], Optional[RowRequest]], on_retire: Callable,
            should_stop: Callable[[], bool] = None, idle: Callable[[], bool] = None) -> None:
        """Render until `pull` has nothing and every row has retired.

        `pull()` returns the next RowRequest or None; it is asked whenever a slot is
        free. `on_retire(RowResult)` is called the moment a row ends. `idle()`, when
        given, is called with no rows in flight and nothing to pull; returning True keeps
        the loop alive (a server waits there), False ends it. `should_stop()` true
        abandons every row in flight (no on_retire for them).
        """
        import mlx.core as mx
        self._rows: List[_Row] = []
        self._backbone_cache = self._tower_cache = None
        self._state = None
        pending = None     # (main, frame, rows at that step)
        preparing: list = []   # (request, submitted, future) on the prefill thread
        while True:
            if should_stop is not None and should_stop():
                self._rows, pending = [], None
                return
            if PREFILL_THREAD:
                while len(self._rows) + len(preparing) < self.width:
                    request = pull()
                    if request is None:
                        break
                    preparing.append(self._prepare_aside(request))
                # Join what is ready, in order; with nothing else to step, wait for it.
                while preparing and (preparing[0][2].done()
                                     or (not self._rows and pending is None)):
                    request, submitted, future = preparing.pop(0)
                    prepared, prefill_s = future.result()
                    self._join_prepared(request, prepared, submitted, prefill_s)
            else:
                while len(self._rows) < self.width:
                    request = pull()
                    if request is None:
                        break
                    self._join(request)
            built = None
            if self._rows:
                rows = list(self._rows)
                hidden, frame, history = self._state
                new_frame, next_hidden, history, main = self._step(hidden, frame, history, rows)
                self._state = (next_hidden, new_frame, history)
                mx.async_eval(new_frame, next_hidden, history, main,
                              [row.key for row in rows])
                built = (main, new_frame, rows)
                self.steps += 1
                self.row_steps += len(rows)
            if pending is not None:
                main_prev, frame_prev, rows_prev = pending
                tokens = np.array(main_prev).tolist()
                done = []
                for position, (row, token) in enumerate(zip(rows_prev, tokens)):
                    if row.keeper.ended:
                        continue   # ended at an earlier step; this was its wasted step
                    row.mains.append(int(token))
                    if row.keeper.take(token, (frame_prev, position)):
                        done.append(row)
                if done:
                    ended = {id(row) for row in done}
                    keep = [i for i, row in enumerate(self._rows) if id(row) not in ended]
                    if keep:
                        self._drop(keep)
                    else:
                        self._rows = []
                        self._backbone_cache = self._tower_cache = None
                        self._state = None
                    for row in done:
                        self._retire(row, on_retire)
            pending = built
            if pending is None and not self._rows and not preparing:
                if idle is not None and idle():
                    continue
                return

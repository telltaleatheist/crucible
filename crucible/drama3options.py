"""Drama 3's render options for one tts job, and where each came from (CRU-63).

Owen, 2026-12-09: every Drama 3 render setting is a machine default anyone can change
through Crucible (`PUT /v1/settings/tts/drama3`), and a job may override each one. Nothing
falls back to a voice's manifest for history, and nothing is a hand edit.

  engine    job `engine` > `[tts.drama3] serving_env` ("mlx"; unset is audio.cpp) > audiocpp
  width     job `width` > `max_num_seqs` > 1. audio.cpp always renders 1 at a time.
  context   job `context_length` > `context_length` > 4096, as a FLOOR: the worker sizes
            each chunk's context to what it needs and only memory limits it.
  history   job `history` > `history` > anchor+previous (Owen, 2026-12-09, replacing
            decision #585: "anchor+history enabled, chunks about 300 - 500 chars each")
  history_chunks  job > `history_chunks` > "max" (CRU-88): recent takes under anchor+recent
  anchors   job > `anchors` > 3 (CRU-88): how many of the voice's anchors to feed
  sampling  per key, job `sampling` > `temperature`/`top_p`/`top_k` > the voice's own

The `done` event reports each value with its source: job, setting, voice or default.

A TTS stream (CRU-90) takes `history` and `anchors` too, with its own speed-first defaults
(`resolve_stream`): request > default, history none or anchor only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .narratorengines import DRAMA3_CONTEXT_LENGTH, DRAMA3_MLX_SERVING_ENV

AUDIOCPP = "audiocpp"
MLX = DRAMA3_MLX_SERVING_ENV
#: CRU-56: the PC's engine, sglang-omni 0.2.0 on the card; the only one on cuda-linux.
SGLANG = "sglang"
ENGINES = (AUDIOCPP, MLX, SGLANG)
#: Which engines run on which machine kind.
ENGINES_ON = {"mlx-darwin": (AUDIOCPP, MLX), "cuda-linux": (SGLANG,)}
#: The engines that batch (width > 1).
BATCHED = (MLX, SGLANG)
#: What sglang-omni can't do, said in render_options (CRU-56).
#: sglang's width when neither the job nor the machine says: CRU-57's measured 4 (6.1x
#: realtime with the int8 fine-tune) on the 3090 Ti.
SGLANG_DEFAULT_WIDTH = 6
#: Anchor+previous lane plans (Owen, 2026-12-10): `book`, one anchor for the job and
#: `width` lanes over all of it; `chapter`, the CRU-66 plan of an anchor and lanes per chapter.
LANE_SCOPES = ("book", "chapter")
DEFAULT_LANE_SCOPE = "book"
#: audio.cpp has one top_k for the main token and the codebook heads (CRU-71): Fish's
#: "main uncapped, heads 30" can't be had there, and 4097 uncaps the heads too.
AUDIOCPP_HEADS_NOTE = ("audio.cpp applies one top_k to the main token and the codebook "
                       "heads, so the heads are uncapped here too (mlx and sglang cap them "
                       "at 30)")
SGLANG_NO_SEED = "sglang-omni refuses a seed, so a PC take can't be reproduced"

HISTORY_MODES = ("none", "previous", "anchor+previous", "anchor", "anchor+recent")
#: CRU-88 (Owen 2026-12-16, after an A/B: 3 anchors + ~5 recent chunks clearly beat 1 anchor
#: + the previous chunk): under anchor+recent, how many of the run's most recent accepted
#: takes each chunk is fed after the anchors: an int >= 0, or "max" (as many as fit the
#: context, from a bounded list: drama3/history.py MAX_RECENT). Owen 2026-12-16: default 3
#: (BookForge offers 0/1/2/3 switches for anchors and history chunks, both defaulting to 3).
DEFAULT_HISTORY_CHUNKS = 3
#: CRU-88 (Owen 2026-12-16: voices store five or more, a render won't always use them all):
#: how many of the voice's anchors (manifest order, first = most preferred) anchor and
#: anchor+recent feed: an int >= 0, or "all". 0 is anchor+recent with history only (history
#: `anchor` needs at least 1).
DEFAULT_ANCHORS = 3
#: Drama 3's history when neither the job nor the machine says. Owen, 2026-12-11, after A/B
#: renders: "i wont be using history or anchor. theyre slower and make it worse in my
#: opinion" (was anchor+previous since 2026-12-09).
DEFAULT_HISTORY = "none"
#: The shortest lane an anchor+previous chapter splits into (CRU-66; Owen: "3-4 chunks").
DEFAULT_MIN_LANE_CHUNKS = 3
SAMPLING_KEYS = ("temperature", "top_p", "top_k")
#: CRU-67, Owen 2026-12-09 ("D sounded fine to me. we can keep D for speed"): a fine-tune's
#: MLX overlay runs with its backbone re-quantized to 8 bits and its tower (the codebook
#: heads, the fine acoustic detail) at bf16. overlay_bits 16 is bf16 throughout.
DEFAULT_OVERLAY_BITS = 8
DEFAULT_OVERLAY_SCOPE = "backbone"
OVERLAY_BITS = (4, 8, 16)
OVERLAY_SCOPES = ("backbone", "all")
#: CRU-67, Owen 2026-12-09 ("F sounds fine to me"): on MLX a chunk's history turns carry the
#: codes the earlier takes were generated from; reencode re-encodes their audio (audio.cpp's way).
DEFAULT_HISTORY_CODES = "generated"
HISTORY_CODES = ("generated", "reencode")
#: CRU-74: a chunk with an interior pause longer than this many seconds is re-rendered.
DEFAULT_STALL_GUARD_S = 3.0
#: Which MLX weights Drama 3 runs: the 4-bit build (the default) or the 8-bit (A/B listening).
DEFAULT_MLX_WEIGHTS = "4bit"
MLX_WEIGHTS = ("4bit", "8bit", "int4")


@dataclass(frozen=True)
class Drama3Options:
    engine: str
    width: int
    context_length: int
    history: str
    sampling: dict[str, float]
    sources: dict[str, Any] = field(default_factory=dict)
    min_lane_chunks: int = 3
    lane_scope: str = "book"
    overlay_bits: int = DEFAULT_OVERLAY_BITS
    overlay_scope: str = DEFAULT_OVERLAY_SCOPE
    history_codes: str = DEFAULT_HISTORY_CODES
    #: CRU-88: an int >= 0 or "max"; an int >= 1 or "all".
    history_chunks: int | str = DEFAULT_HISTORY_CHUNKS
    anchors: int | str = DEFAULT_ANCHORS
    stall_guard_s: float = DEFAULT_STALL_GUARD_S
    mlx_weights: str = DEFAULT_MLX_WEIGHTS
    #: The voice's `[voice] pause_cap_s`: pauses over it are trimmed to it after the stall
    #: guard's retakes, unless the guard is off (0). None: the voice states none.
    pause_cap_s: float | None = None

    @property
    def serving_env(self) -> str | None:
        return self.engine if self.engine in BATCHED else None

    def launch(self) -> dict[str, Any]:
        """What the narrator process is started with: a resident voice whose launch
        differs is reloaded (the way a voice switch is)."""
        return {"serving_env": self.serving_env,
                "max_num_seqs": self.width if self.engine in BATCHED else 1,
                "context_length": self.context_length,
                "overlay_bits": self.overlay_bits if self.engine == MLX else None,
                "overlay_scope": self.overlay_scope if self.engine == MLX else None,
                "history_codes": self.history_codes if self.engine in BATCHED else None,
                "stall_guard_s": self.stall_guard_s,
                "mlx_weights": self.mlx_weights if self.engine == MLX else None}

    def to_dict(self) -> dict[str, Any]:
        """The `done` event's `render_options`: each value and where it came from."""
        return {
            "engine": {"value": self.engine, "source": self.sources["engine"]},
            "width": {"value": self.width if self.engine in BATCHED else 1,
                      "source": (self.sources["width"] if self.engine in BATCHED
                                 else "engine")},
            "context_length": {"value": self.context_length,
                               "source": self.sources["context_length"],
                               "note": "a floor; each chunk's context is sized to its need"},
            "history": {"value": self.history, "source": self.sources["history"]},
            "history_chunks": {"value": self.history_chunks,
                               "source": self.sources.get("history_chunks", "default")},
            "anchors": {"value": self.anchors,
                        "source": self.sources.get("anchors", "default")},
            "min_lane_chunks": {"value": self.min_lane_chunks,
                                "source": self.sources["min_lane_chunks"]},
            "lane_scope": {"value": self.lane_scope, "source": self.sources["lane_scope"]},
            "overlay_bits": {"value": self.overlay_bits if self.engine == MLX else None,
                             "source": self.sources["overlay_bits"]},
            "overlay_scope": {"value": self.overlay_scope if self.engine == MLX else None,
                              "source": self.sources["overlay_scope"]},
            "history_codes": {"value": self.history_codes if self.engine in BATCHED else None,
                              "source": self.sources["history_codes"]},
            "stall_guard_s": {"value": self.stall_guard_s,
                              "source": self.sources["stall_guard_s"]},
            **({} if self.pause_cap_s is None else {"pause_cap_s": {
                "value": self.pause_cap_s if self.stall_guard_s else None,
                "source": "voice" if self.stall_guard_s else self.sources["stall_guard_s"]}}),
            "mlx_weights": {"value": self.mlx_weights if self.engine == MLX else None,
                            "source": self.sources["mlx_weights"]},
            "sampling": {key: {"value": value, "source": self.sources["sampling"][key],
                               **({"note": AUDIOCPP_HEADS_NOTE}
                                  if key == "top_k" and self.engine == AUDIOCPP
                                  and value > 30 else {})}
                         for key, value in self.sampling.items()},
            **({"seed": {"value": None, "source": "engine", "note": SGLANG_NO_SEED}}
               if self.engine == SGLANG else {}),
        }


def resolve(footprint: Any, voice_sampling: dict[str, Any], *, engine: str | None = None,
            width: int | None = None, context_length: int | None = None,
            history: str | None = None, sampling: dict[str, Any] | None = None,
            min_lane_chunks: int | None = None,
            lane_scope: str | None = None,
            overlay_bits: int | None = None,
            overlay_scope: str | None = None,
            history_codes: str | None = None,
            stall_guard_s: float | None = None,
            pause_cap_s: float | None = None,
            mlx_weights: str | None = None,
            backend_kind: str | None = None,
            history_chunks: int | str | None = None,
            anchors: int | str | None = None) -> Drama3Options:
    """The job's options over the machine's `[tts.drama3]` (`footprint`, or None) over
    the defaults; sampling over the voice's own (`voice_sampling`, the take's).
    `backend_kind` cuda-linux (CRU-56) runs sglang whatever the setting says; a job that
    names another engine there is refused.
    `pause_cap_s` is the voice's own longest pause: with no job value, the stall guard never
    renders again for a pause within it (it raises the machine's limit, never lowers it, and
    a machine that turned the guard off keeps it off)."""
    sources: dict[str, Any] = {}

    def pick(name, job, setting, default):
        if job is not None:
            sources[name] = "job"
            return job
        if setting is not None:
            sources[name] = "setting"
            return setting
        sources[name] = "default"
        return default

    setting_engine = None
    if footprint is not None:
        setting_engine = MLX if footprint.serving_env == MLX else AUDIOCPP
        if footprint.serving_env is None:
            setting_engine = None
    if backend_kind == "cuda-linux":
        if engine is not None and engine != SGLANG:
            raise ValueError(
                f"engine {engine!r} doesn't run on this PC; Drama 3 runs on {SGLANG!r} here")
        chosen_engine = SGLANG
        sources["engine"] = "job" if engine is not None else "machine"
    else:
        if engine == SGLANG:
            raise ValueError(
                f"engine {SGLANG!r} runs on cuda-linux; this machine runs "
                f"{list(ENGINES_ON.get(backend_kind or 'mlx-darwin', (AUDIOCPP, MLX)))}")
        chosen_engine = pick("engine", engine, setting_engine, AUDIOCPP)
    if chosen_engine not in ENGINES:
        raise ValueError(f"engine {chosen_engine!r} is not one of {list(ENGINES)}")
    chosen_width = int(pick("width", width,
                            None if footprint is None else footprint.max_num_seqs,
                            SGLANG_DEFAULT_WIDTH if chosen_engine == SGLANG else 1))
    chosen_context = int(pick("context_length", context_length,
                              None if footprint is None else footprint.context_length,
                              DRAMA3_CONTEXT_LENGTH))
    chosen_history = pick("history", history,
                          None if footprint is None else footprint.history,
                          DEFAULT_HISTORY)
    if chosen_history not in HISTORY_MODES:
        raise ValueError(f"history {chosen_history!r} is not one of {list(HISTORY_MODES)}")
    merged: dict[str, float] = {}
    sources["sampling"] = {}
    for key in SAMPLING_KEYS:
        job_value = (sampling or {}).get(key)
        setting_value = None if footprint is None else getattr(footprint, key, None)
        if job_value is not None:
            merged[key], sources["sampling"][key] = job_value, "job"
        elif setting_value is not None:
            merged[key], sources["sampling"][key] = setting_value, "setting"
        elif voice_sampling.get(key) is not None:
            merged[key], sources["sampling"][key] = voice_sampling[key], "voice"
    unknown = sorted(set(sampling or {}) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(f"sampling takes {list(SAMPLING_KEYS)}; got {unknown}")
    chosen_scope_lanes = pick("lane_scope", lane_scope,
                              None if footprint is None
                              else getattr(footprint, "lane_scope", None),
                              DEFAULT_LANE_SCOPE)
    if chosen_scope_lanes not in LANE_SCOPES:
        raise ValueError(f"lane_scope {chosen_scope_lanes!r} is book or chapter")
    chosen_lane = int(pick("min_lane_chunks", min_lane_chunks,
                           None if footprint is None
                           else getattr(footprint, "min_lane_chunks", None),
                           DEFAULT_MIN_LANE_CHUNKS))
    chosen_bits = pick("overlay_bits", overlay_bits,
                       None if footprint is None else getattr(footprint, "overlay_bits", None),
                       DEFAULT_OVERLAY_BITS)
    if int(chosen_bits) not in OVERLAY_BITS:
        raise ValueError(f"overlay_bits {chosen_bits!r} is 8, 4, or 16 for bf16")
    chosen_scope = pick("overlay_scope", overlay_scope,
                        None if footprint is None else getattr(footprint, "overlay_scope", None),
                        DEFAULT_OVERLAY_SCOPE)
    if chosen_scope not in OVERLAY_SCOPES:
        raise ValueError(f"overlay_scope {chosen_scope!r} is backbone or all")
    chosen_codes = pick("history_codes", history_codes,
                        None if footprint is None else getattr(footprint, "history_codes", None),
                        DEFAULT_HISTORY_CODES)
    if chosen_codes not in HISTORY_CODES:
        raise ValueError(f"history_codes {chosen_codes!r} is generated or reencode")
    chosen_stall = pick("stall_guard_s", stall_guard_s,
                        None if footprint is None else getattr(footprint, "stall_guard_s", None),
                        DEFAULT_STALL_GUARD_S)
    if isinstance(chosen_stall, bool) or not isinstance(chosen_stall, (int, float))             or chosen_stall < 0:
        raise ValueError(f"stall_guard_s {chosen_stall!r} is a number of seconds, 0 for off")
    if (pause_cap_s is not None and sources["stall_guard_s"] != "job"
            and 0 < chosen_stall < pause_cap_s):
        chosen_stall, sources["stall_guard_s"] = pause_cap_s, "voice"
    chosen_weights = pick("mlx_weights", mlx_weights,
                          None if footprint is None else getattr(footprint, "mlx_weights", None),
                          DEFAULT_MLX_WEIGHTS)
    if chosen_weights not in MLX_WEIGHTS:
        raise ValueError(f"mlx_weights {chosen_weights!r} is 4bit, 8bit or int4")
    chosen_chunks = check_history_chunks(pick(
        "history_chunks", history_chunks,
        None if footprint is None else getattr(footprint, "history_chunks", None),
        DEFAULT_HISTORY_CHUNKS))
    chosen_anchors = check_anchors(pick(
        "anchors", anchors,
        None if footprint is None else getattr(footprint, "anchors", None),
        DEFAULT_ANCHORS))
    return Drama3Options(history_chunks=chosen_chunks, anchors=chosen_anchors,
                         engine=chosen_engine, mlx_weights=chosen_weights, width=chosen_width,
                         context_length=chosen_context, history=chosen_history,
                         sampling=merged, sources=sources, min_lane_chunks=chosen_lane,
                         lane_scope=chosen_scope_lanes,
                         overlay_bits=int(chosen_bits), overlay_scope=chosen_scope,
                         history_codes=chosen_codes, stall_guard_s=float(chosen_stall),
                         pause_cap_s=None if pause_cap_s is None else float(pause_cap_s))


def check_history_chunks(value: Any) -> int | str:
    """CRU-88: `history_chunks` is an int >= 0 or "max"; a ValueError says so otherwise."""
    if value == "max":
        return "max"
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"history_chunks {value!r} is a number of recent takes (0 or more) "
                         "or \"max\" (as many as fit)")
    return int(value)


def check_anchors(value: Any) -> int | str:
    """CRU-88: `anchors` is an int >= 0 or "all"; a ValueError says so otherwise."""
    if value == "all":
        return "all"
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"anchors {value!r} is how many of the voice's anchors to feed (0 or "
                         "more) or \"all\"")
    return int(value)


def anchors_used(asked: int | str, have: int) -> int:
    """How many anchors a render feeds: what `anchors` asks for, at most what it has."""
    return have if asked == "all" else min(int(asked), int(have))


#: CRU-90 (Owen 2026-12-16: "extension gets one anchor and no history. it needs speed, not
#: quality"): a TTS stream's Drama 3 defaults, speed first. One anchor, and history `anchor`
#: when the voice stores one, else `none`. The `[tts.drama3]` settings are the book render's
#: and don't reach a stream (a book's `anchors` 3 or `anchor+recent` would slow it or refuse
#: it); the request is the only override.
STREAM_DEFAULT_ANCHORS = 1
#: What a stream may render with: each stream chunk is generated on its own, so only the
#: modes whose history is fixed for the whole run (real anchors, or nothing) fit. previous /
#: anchor+previous / anchor+recent feed a chunk the previous accepted take, which a stream
#: (rows spoken as they arrive, cancelled and restarted at will) doesn't keep.
STREAM_HISTORY_MODES = ("none", "anchor")


@dataclass(frozen=True)
class StreamDrama3Options:
    """A Drama 3 stream's history and anchors (CRU-90), each with its source (request or
    default), and how many anchors the voice stores (`available`) and every chunk is fed
    (`used`)."""
    history: str
    anchors: int | str
    available: int
    used: int
    sources: dict[str, str] = field(default_factory=dict)
    #: The voice's `[voice] anchor_layout`: `history` (turns) or `references` (system block).
    anchor_layout: str = "history"

    def to_dict(self) -> dict[str, Any]:
        """The open answer's (and /v1/activity's) `render_options`; `anchor_layout` while
        anchors are fed (history `anchor`)."""
        return {
            "history": {"value": self.history, "source": self.sources["history"]},
            "anchors": {"value": self.anchors, "source": self.sources["anchors"],
                        "available": self.available, "used": self.used},
            **({"anchor_layout": {"value": self.anchor_layout, "source": "voice"}}
               if self.history == "anchor" and self.used else {}),
        }


def resolve_stream(*, history: str | None = None, anchors: int | str | None = None,
                   available: int = 0, anchor_layout: str = "history") -> StreamDrama3Options:
    """CRU-90: a stream's request over STREAM_DEFAULT_ANCHORS and the speed-first history
    default (`anchor` when `available` > 0 and the anchors asked for aren't 0, else `none`).
    Values are checked as a job's are (`check_anchors`, HISTORY_MODES); whether the stream can
    render the mode, and whether the voice has the anchors, is ttsstream/validate.py's."""
    sources: dict[str, str] = {}
    if anchors is not None:
        chosen_anchors = check_anchors(anchors)
        sources["anchors"] = "request"
    else:
        chosen_anchors = STREAM_DEFAULT_ANCHORS
        sources["anchors"] = "default"
    if history is not None:
        chosen_history = history
        sources["history"] = "request"
    else:
        chosen_history = ("anchor" if anchors_used(chosen_anchors, available) > 0
                          else "none")
        sources["history"] = "default"
    if chosen_history not in HISTORY_MODES:
        raise ValueError(f"history {chosen_history!r} is not one of {list(HISTORY_MODES)}")
    used = anchors_used(chosen_anchors, available) if chosen_history == "anchor" else 0
    return StreamDrama3Options(history=chosen_history, anchors=chosen_anchors,
                               available=int(available), used=used, sources=sources,
                               anchor_layout=anchor_layout)

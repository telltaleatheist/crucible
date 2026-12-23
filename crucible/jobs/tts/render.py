from __future__ import annotations

import base64
import binascii
import subprocess
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ... import hosttools, jobenv
from ...cardkinds import KIND_TTS
from ...config import Config
from ...engines import EngineError, EngineWouldNotStop, NarratorEngine
from ...errors import ApiError, JobCancelled, JobError
from ...jobtypes import TTS_JOB
from ...narratorvoices import take_sampling
from ...residency import Residency, describe_resident
from ...narratorengines import DRAMA3
from ...ttsplan import drama3_sglang
from ... import voiceanchor
from ...voices import HISTORY_ENGINES, VoiceError, VoiceManifest
from ..base import Job, JobContext, JobTypeStatus, ModelDescriptor
from ..template import as_job_error, card_guard, parse_params, require_model, run_model
from .common import (
    describe_voices,
    known_voice,
    occupy_voice,
    require_loadable,
    stored_reference,
    voice_load_plan,
    voice_provenance,
    voice_rows,
)

__all__ = ["TtsChunk", "TtsJobType", "TtsParams"]

JOB_TYPE = TTS_JOB.name

RENDER_SILENCE_TIMEOUT_SECONDS = 600.0

ENCODE_TIMEOUT_SECONDS = 120.0

DURATION_TOLERANCE_SECONDS = 0.05


class TtsChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(
        ge=0,
        description="The chunk's number, 0 or more and unique in the job; its "
        "artifact is `<index>.flac`.",
    )
    text: str = Field(description="The text to speak; not blank.")
    chapter: int | str | None = Field(
        default=None,
        description="The chapter (any group id) this chunk belongs to. Render history "
        "resets at each chapter, and a chapter's chunks render in index order; null puts "
        "the chunk in one chapter with every other null.",
    )
    paragraph_start: bool | None = Field(
        default=None,
        description="True when this chunk starts a paragraph. Drama 3 lanes (anchor+previous "
        "history, width above 1) prefer to start a lane here, within the min-lane rule and "
        "the character balance; absent is no preference.",
    )

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError(
                "a chunk's text must not be blank; narrator refuses an empty "
                "generate with a whole-request error, which would end the batch"
            )
        return value


class DramaSampling(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, gt=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=1)


class HistorySeed(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chapter: int | str | None = Field(
        default=None, description="The chapter this take belongs to (as on the chunks)."
    )
    text: str = Field(description="The text the take speaks; not blank.")
    input: str = Field(
        description="The name of the take's audio among the job's `inputs` (any format "
        "ffmpeg decodes)."
    )
    role: Literal["previous", "anchor"] = Field(
        default="previous",
        description="`previous`: the chapter's last accepted take. `anchor`: its first "
        "(anchor+previous), or a real recording (history `anchor` and `anchor+recent`, "
        "CRU-88: send several, most preferred first; they replace the voice's stored "
        "anchors).",
    )
    before: int | None = Field(
        default=None,
        ge=0,
        description="A resume by gaps (book lanes): the job chunk index this take "
        "immediately precedes. role `previous` with `before` is that chunk's previous take; "
        "the chunk must start a run of the job's indices (its index - 1 is not in the job). "
        "role `anchor` without `before` is the book-wide anchor: no anchor chunk is "
        "rendered.",
    )

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError("a history seed's text must not be blank")
        return value


class TtsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: str = Field(
        description="The language narrator renders in, e.g. `en`; not blank."
    )
    take: int = Field(
        ge=0,
        description="The rung of the voice's retake ladder to render at (`takes` on "
        "GET /v1/voices); no default. A take past the ladder's end renders at the "
        "voice's own sampling in that take's seed lane.",
    )
    chunks: list[TtsChunk] = Field(
        min_length=1,
        description="The text to render, one FLAC per chunk; at least one, indexes "
        "unique.",
    )
    retake: bool = Field(
        default=False,
        description="true renders through the guarded arm, which re-rolls a chunk "
        "whose pace falls outside `band`; it then needs `band` "
        "(`retake_without_band`). false renders bare.",
    )
    band: dict[str, Any] | None = Field(
        default=None,
        description="The pace band in characters per second: `pace_chars_per_sec`, "
        "`min_chars_per_sec`, `max_chars_per_sec`, all three, positive, min < pace < "
        "max (`band_malformed`). Never read off the voice: the caller states it.",
    )
    width: int | None = Field(
        default=None,
        ge=1,
        description="How many chunks are in flight at once. Null sends none, and the "
        "engine renders at the width it was started at; on cuda-linux a width above "
        "the voice's serving width is refused `width_over_serving`. A Drama 3 voice "
        "resident at a wider width renders this job at this width without a restart; "
        "a narrower one is restarted at this width.",
    )
    history: Literal["none", "previous", "anchor+previous", "anchor",
                     "anchor+recent"] | None = Field(
        default=None,
        description="Render history (Drama 3): `previous` generates each chunk with its "
        "chapter's previous accepted take, text and audio; `anchor+previous` adds the "
        "chapter's first; `anchor` generates every chunk with REAL recordings of the "
        "narrator as its only earlier takes (`previous` seeds with role `anchor`, else the "
        "voice's stored anchor clips; neither is refused `anchor_missing`), no previous take, "
        "no lanes; `anchor+recent` feeds every chunk those real recordings and then the most "
        "recent `history_chunks` accepted takes of its run (lanes as anchor+previous, no "
        "anchor chunk); `none` renders each chunk alone. Null uses `[tts.drama3] "
        "history` (default none). A voice of another engine refuses anything but none "
        "(`history_unsupported`).",
    )
    history_chunks: int | Literal["max"] | None = Field(
        default=None,
        description="Drama 3 with `anchor+recent` (CRU-88): how many of the run's most "
        "recent accepted takes each chunk is fed after the anchors, 0 or more, or `max` (as "
        "many as fit, from the last 16). Where the context is fixed (sglang) the oldest are "
        "dropped until the chunk fits. Null uses `[tts.drama3] history_chunks`, else 3.",
    )
    anchors: int | Literal["all"] | None = Field(
        default=None,
        description="Drama 3 with `anchor` or `anchor+recent` (CRU-88): how many of the "
        "voice's anchors to feed, in manifest order (first = most preferred), 0 or more, or "
        "`all`; 0 under `anchor+recent` is history only (`anchor` needs 1). More than the voice has uses what it has (`done.history_use` says so). Null "
        "uses `[tts.drama3] anchors`, else 3.",
    )
    engine: Literal["mlx", "audiocpp"] | None = Field(
        default=None,
        description="Drama 3 on a Mac: render on `mlx` (batched, in-process) or `audiocpp`. "
        "Null uses `[tts.drama3] serving_env` (GET /v1/settings). A resident voice on the "
        "other engine is reloaded first, as a voice switch is.",
    )
    sampling: DramaSampling | None = Field(
        default=None,
        description="Drama 3: `temperature`, `top_p`, `top_k` for this job, each over "
        "`[tts.drama3]`'s default, over the voice's own. top_k means different things per "
        "engine: on mlx it caps the main token and the codebook heads take min(top_k, 30); "
        "on audiocpp one top_k caps both. 4097 is every main-token candidate (uncapped).",
    )
    context_length: int | None = Field(
        default=None,
        ge=256,
        description="Drama 3: the context floor for this job, in frames. Null uses "
        "`[tts.drama3] context_length` (else 4096). Each chunk's context is sized to what "
        "it needs above this floor; only memory limits it.",
    )
    overlay_bits: Literal[4, 8, 16] | None = Field(
        default=None,
        description="Drama 3 on mlx, a fused fine-tune: the precision its overlay runs at, "
        "8 (the default), 4, or 16 for bf16 as trained (slower). Null uses `[tts.drama3] "
        "overlay_bits`, else 8. A resident voice at another precision is reloaded.",
    )
    overlay_scope: Literal["backbone", "all"] | None = Field(
        default=None,
        description="Drama 3 on mlx: which overlay linears `overlay_bits` re-quantizes: "
        "`backbone` (the default; the tower, the fine acoustic detail, stays bf16) or "
        "`all`. Null uses `[tts.drama3] overlay_scope`, else backbone.",
    )
    history_codes: Literal["generated", "reencode"] | None = Field(
        default=None,
        description="Drama 3 on mlx with history: how earlier takes are fed back, as the "
        "codes they were generated from (`generated`, the default, faster) or their audio "
        "re-encoded (`reencode`, as audio.cpp does). Null uses `[tts.drama3] history_codes`, "
        "else generated. A resident voice started the other way is reloaded.",
    )
    stall_guard_s: float | None = Field(
        default=None, ge=0,
        description="Drama 3 stall guard: a chunk whose longest pause inside the speech "
        "(not the lead or tail silence) is over this many seconds is re-rendered, up to twice "
        "(a new seed, then a cooler temperature), and the best take is kept. 0 turns it off. "
        "A voice that states its narrator's longest pause (`pause_cap_s`) raises the limit to "
        "that, and a pause still over it after the retakes is trimmed to it (the `chunk` "
        "event's `pause_cuts`); 0 turns the trimming off too. "
        "Null uses `[tts.drama3] stall_guard_s`, else 3 seconds. A resident voice started "
        "at another guard renders this job at this one, without a restart.",
    )
    truncation_guard: bool | None = Field(
        default=None,
        description="Drama 3 truncation guard: a chunk (40 characters or more) read over "
        "1.3 times faster than the voice's own pace stopped early, so it is rendered again, "
        "up to three times (two new seeds, then a cooler temperature); the first take long "
        "enough is kept, else the longest. The pace is the voice's anchors', then the "
        "running median of what it has spoken. It judges length, not words. The `done` "
        "event's `truncation` lists the chunks rendered again. Null is on; false renders "
        "every chunk once, as the model gives it.",
    )
    vocoder_overlap: bool | None = Field(
        default=None,
        description="Drama 3 on sglang (the PC): send a lane's next chunk as soon as the "
        "current chunk's codes exist, while its audio is still being decoded. Only with "
        "history none, anchor, or anchor+recent with history_chunks 0, where no request can "
        "depend on whether an earlier take is kept; every request is built exactly as "
        "without it. Null is on; false keeps every lane waiting for its audio.",
    )
    mlx_weights: Literal["4bit", "8bit", "int4"] | None = Field(
        default=None,
        description="Drama 3 on mlx: which weights it runs, the 4-bit build (`4bit`, the "
        "default, 22 GB), the 8-bit (`8bit`, about 42 GB, pulled with `crucible install "
        "tts --narrator-engine drama3-mlx --mlx-weights 8bit`), or the 4-bit build with the "
        "PC's exact int4 dense and tower layers over it (`int4`, the trained base adapter "
        "voices already run on). Null uses `[tts.drama3] "
        "mlx_weights`, else 4bit. A resident voice running the other weights is reloaded "
        "(a zero-shot voice is refused: load it again with load-voice, which uses the "
        "machine's setting). Adapter voices run 4bit only.",
    )
    lane_scope: Literal["book", "chapter"] | None = Field(
        default=None,
        description="Drama 3 with anchor+previous: the lane plan. `book` (the default): one "
        "anchor, the job's first chunk, and `width` lanes over the whole job, balanced by "
        "characters, each seam moved to a chapter start within 10% of a lane, else a "
        "paragraph start; a lane's previous take carries across a chapter inside it. "
        "`chapter`: an anchor and its lanes per chapter. Null uses `[tts.drama3] "
        "lane_scope`, else book.",
    )
    min_lane_chunks: int | None = Field(
        default=None,
        ge=1,
        description="Drama 3 with anchor+previous: the shortest lane a chapter is split "
        "into after its anchor. Null uses `[tts.drama3] min_lane_chunks` (default 3); "
        "lanes of 4 are preferred where they still fill the width.",
    )
    previous: list[HistorySeed] | None = Field(
        default=None,
        description="Resuming a chapter part-way: its last accepted take (and, for "
        "anchor+previous, its anchor), each as text plus an audio file among the job's "
        "inputs (an upload or a held artifact). Needs history on.",
    )

    @field_validator("language")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError("language must not be blank")
        return value

    @field_validator("history_chunks")
    @classmethod
    def history_chunks_in_range(cls, value: Any) -> Any:
        from ...drama3options import check_history_chunks
        return None if value is None else check_history_chunks(value)

    @field_validator("anchors")
    @classmethod
    def anchors_in_range(cls, value: Any) -> Any:
        from ...drama3options import check_anchors
        return None if value is None else check_anchors(value)

    @model_validator(mode="after")
    def indices_are_unique(self) -> "TtsParams":
        seen: set[int] = set()
        duplicates: set[int] = set()
        for chunk in self.chunks:
            if chunk.index in seen:
                duplicates.add(chunk.index)
            seen.add(chunk.index)
        if duplicates:
            raise ValueError(
                f"chunk index(es) {sorted(duplicates)} appear more than once. An index is "
                "an artifact name, so two chunks sharing one would be two renders "
                "writing the same FLAC and one of them winning silently"
            )
        return self


FFMPEG_WHY = (
    "encodes every chunk through it: narrator returns base64 PCM16 and the "
    "artifact BookForge's assembly expects is a mono FLAC. The alternative is "
    "linking libsndfile into the server's own interpreter, which is a "
    "compiled audio dependency in a process that deliberately imports no "
    "engine at all."
)


_BAND_ON_THE_WIRE: dict[str, str] = {
    "pace_chars_per_sec": "paceCharsPerSec",
    "max_chars_per_sec": "maxCharsPerSec",
    "min_chars_per_sec": "minCharsPerSec",
}


def _require_band(params: TtsParams) -> dict[str, float] | None:
    band = params.band
    if band is None:
        if params.retake:
            raise _retake_without_band()
        return None
    _require_band_keys(band)
    rates = {key: _band_rate(band, key) for key in _BAND_ON_THE_WIRE}
    _require_band_order(band, rates)
    return {wire: rates[key] for key, wire in _BAND_ON_THE_WIRE.items()}


def _retake_without_band() -> ApiError:
    return ApiError(
        400,
        "retake_without_band",
        "retake is true and this request states no band. The guarded "
        "arm re-rolls a chunk against a pace band, and the band is the "
        "caller's to state: Crucible does not read one off the voice, "
        "because an inherited band is indistinguishable from a measured "
        "one at the point of use (deathstalker carried pace 16.64 onto "
        "weights that measured 15.91). Send `band` "
        f"{{{', '.join(_BAND_ON_THE_WIRE)}}}, or render bare",
        {"retake": True},
    )


def _require_band_keys(band: dict[str, Any]) -> None:
    missing = sorted(set(_BAND_ON_THE_WIRE) - set(band))
    unknown = sorted(set(band) - set(_BAND_ON_THE_WIRE))
    if missing or unknown:
        raise ApiError(
            400,
            "band_malformed",
            f"band is {band!r}. A band is the measured pace and the two edges "
            f"derived from it, and it travels as one statement: "
            f"{sorted(_BAND_ON_THE_WIRE)}, all three"
            + (f". Missing {missing}" if missing else "")
            + (f". Unknown {unknown}" if unknown else ""),
            {"band": band},
        )


def _band_rate(band: dict[str, Any], key: str) -> float:
    value = band[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(
            400,
            "band_malformed",
            f"band.{key} is {value!r}, which is not a rate in characters "
            "per second",
            {"band": band, "field": key},
        )
    if value <= 0:
        raise ApiError(
            400,
            "band_malformed",
            f"band.{key} is {value}. Every rate is characters per second "
            "and positive; a zero or a negative is a band nobody finished "
            "writing, not a band with no floor",
            {"band": band, "field": key},
        )
    return float(value)


def _require_band_order(band: dict[str, Any], rates: dict[str, float]) -> None:
    if not (
        rates["min_chars_per_sec"]
        < rates["pace_chars_per_sec"]
        < rates["max_chars_per_sec"]
    ):
        raise ApiError(
            400,
            "band_malformed",
            f"band is min {rates['min_chars_per_sec']}, pace "
            f"{rates['pace_chars_per_sec']}, max {rates['max_chars_per_sec']}, "
            "which are out of order; the band is min < pace < max, because "
            "narrator keeps only the band's RATIOS and re-centres them on the "
            "book's running median",
            {"band": band},
        )


def _require_width(
    manifest: VoiceManifest, spec: Any, params: TtsParams
) -> int | None:
    if params.width is None:
        return None
    serving = manifest.serving
    if serving is None:
        return params.width
    if jobenv.tts_env(manifest.narrator_engine, spec.backend).serving_stack is None:
        return params.width
    if params.width > serving.max_num_seqs:
        raise ApiError(
            400,
            "width_over_serving",
            f"this job asks for {params.width} chunk(s) in flight and "
            f"{manifest.id!r} was configured for {serving.max_num_seqs} "
            f"([voice.serving].max_num_seqs, which is the server's admission "
            f"width and the width of narrator's own batch). A job cannot run "
            f"wider than the engine was started; ask for "
            f"{serving.max_num_seqs} or fewer, or change the voice's serving "
            f"width and reload it. Never clamped: a job that thought it was "
            f"running {params.width} wide and was not would report a number "
            f"nobody can reproduce",
            {"width": params.width, "max_num_seqs": serving.max_num_seqs},
        )
    return params.width


def _drama3_only(manifest: VoiceManifest, params: TtsParams) -> None:
    stated = [name for name in ("engine", "sampling", "context_length", "min_lane_chunks",
                                "lane_scope",
                                "overlay_bits", "overlay_scope", "history_codes", "stall_guard_s",
                                "mlx_weights", "history_chunks", "anchors", "vocoder_overlap",
                                "truncation_guard")
              if getattr(params, name) is not None]
    if stated and manifest.narrator_engine != DRAMA3:
        raise ApiError(
            400,
            "option_unsupported",
            f"{stated} are Drama 3 render options, and {manifest.id!r} is a "
            f"{manifest.narrator_engine} voice",
            {"options": stated, "narrator_engine": manifest.narrator_engine},
        )


def _drama3_options(config: Config, backend_kind: str, manifest: VoiceManifest,
                    spec: Any, params: TtsParams) -> Any:
    """The job's Drama 3 options over the machine's `[tts.drama3]` (CRU-63), or None."""
    if manifest.narrator_engine != DRAMA3:
        return None
    from ...config import tts_engine_footprints
    from ...drama3options import resolve

    voice = {} if spec is None else manifest.applied_sampling(backend_kind, params.take)
    try:
        return resolve(
            tts_engine_footprints(config.home).get(DRAMA3), voice,
            engine=params.engine, width=params.width,
            context_length=params.context_length, history=params.history,
            min_lane_chunks=params.min_lane_chunks, overlay_bits=params.overlay_bits,
            lane_scope=params.lane_scope,
            overlay_scope=params.overlay_scope, history_codes=params.history_codes,
            stall_guard_s=params.stall_guard_s, pause_cap_s=manifest.pause_cap_s,
            mlx_weights=params.mlx_weights,
            history_chunks=params.history_chunks, anchors=params.anchors,
            backend_kind=backend_kind,
            sampling=None if params.sampling is None
            else params.sampling.model_dump(exclude_none=True),
        )
    except ValueError as exc:
        raise ApiError(400, "option_malformed", str(exc), {}) from None


def _require_renderable(
    config: Config, backend: Any, voice_id: str, params: TtsParams, resident: bool
) -> tuple[VoiceManifest, Any, Any, dict[str, float] | None, int | None, Any]:
    first = known_voice(voice_id)
    _drama3_only(first, params)
    engine_choice = (
        _drama3_options(config, backend.kind, first, None, params).engine
        if first.narrator_engine == DRAMA3 else None
    )
    manifest, spec, interpreter = require_loadable(
        config, backend, voice_id, drama3_engine=engine_choice)
    options = _drama3_options(config, backend.kind, manifest, spec, params)
    if options is not None and spec is not None:
        from .common import adapter_8bit_refusal

        refusal = adapter_8bit_refusal(spec.adapter, options.launch().get("mlx_weights"))
        if refusal is not None:
            raise ApiError(400, "option_malformed", refusal, {})

    if manifest.kind == "zeroshot" and not resident and manifest.anchor is None:
        raise ApiError(
            400,
            "voice_kind_unsupported",
            f"voice {voice_id!r} is a zeroshot voice and is not resident. A "
            "render job loads its own voice, and a zero-shot load needs the "
            "reference clip only `load-voice` carries (`params.reference`): "
            "rendering without it would be a whole book in the base model's "
            "voice, reported as success. Load it first, then render. The end of "
            "a job takes it off the card unless something holds it: to render "
            "several jobs on one load, open a queue session "
            "(POST /v1/queue/sessions) and load-voice inside it",
            {"voice": voice_id, "kind": manifest.kind, "resident": False},
        )


    return (
        manifest, spec, interpreter,
        _require_band(params),
        None if options is not None else _require_width(manifest, spec, params),
        options,
    )


def _require_history(
    manifest: VoiceManifest, params: TtsParams, options: Any = None
) -> str:
    """The job's render history: a Drama 3 job's resolved option (job > setting > none),
    else what the job states, else none. A voice's manifest no longer sets it (CRU-63)."""
    history = options.history if options is not None else (params.history or "none")
    if history != "none" and manifest.narrator_engine not in HISTORY_ENGINES:
        raise ApiError(
            400,
            "history_unsupported",
            f"history {history!r} on {manifest.id!r}, a {manifest.narrator_engine} voice. "
            f"Only {sorted(HISTORY_ENGINES)} renders a chunk with earlier takes fed back; "
            "send history none, or leave it out",
            {"history": history, "narrator_engine": manifest.narrator_engine},
        )
    if params.previous and history == "none":
        raise ApiError(
            400,
            "history_malformed",
            "`previous` resumes a chapter's history, and this job renders with none "
            f"(history {params.history!r} and no setting turns it on)",
            {"history": history},
        )
    _require_gap_seeds(params)
    asked_anchors = 3 if options is None else options.anchors
    if asked_anchors == 0 and history == "anchor":
        raise ApiError(
            400, "history_malformed",
            "history `anchor` feeds only real anchors, and `anchors` is 0; ask for 1 or more, "
            "or use `anchor+recent` for history alone",
            {"history": history, "anchors": 0})
    if history == "anchor" or (history == "anchor+recent" and asked_anchors != 0):
        # CRU-88, Owen 2026-12-16: anchor+recent with `anchors` 0 is history only.
        _require_anchor(manifest, params, recent=history == "anchor+recent",
                        count=_anchor_count(options, len(manifest.anchors)))
    return history


def _anchor_count(options: Any, have: int) -> int:
    """CRU-88: how many anchors this job feeds, `anchors` (job > setting > 3) at most `have`."""
    from ...drama3options import DEFAULT_ANCHORS, anchors_used
    return anchors_used(DEFAULT_ANCHORS if options is None else options.anchors, have)


def _require_anchor(manifest: VoiceManifest, params: TtsParams, recent: bool = False,
                    count: int | None = None) -> None:
    """CRU-75: history `anchor` needs a REAL recording: the job's anchor seeds, else the
    voice's stored anchor clips, else the job is refused `anchor_missing`. No previous take is
    allowed. CRU-88: `anchor+recent` (`recent`) needs the same, and takes previous seeds too
    (a resume), as anchor+previous does. `count` stored anchors are checked (None: all)."""
    mode = "anchor+recent" if recent else "anchor"
    for at, seed in enumerate(params.previous or ()):
        if not recent and (seed.role != "anchor" or seed.before is not None):
            raise ApiError(
                400, "history_malformed",
                f"previous[{at}] is a {seed.role!r} seed; history `anchor` renders every chunk "
                "with real recordings and no earlier take, so `previous` may carry only "
                "role `anchor` (and no `before`)",
                {"seed": at})
    if any(seed.role == "anchor" for seed in params.previous or ()):
        return
    if not manifest.anchors:
        raise ApiError(
            400, "anchor_missing",
            f"history `{mode}` on {manifest.id!r}: the job carries no `previous` seed with "
            "role `anchor` and the voice has no stored anchor clip. Send the recording as a "
            "seed ({role: 'anchor', text, input}), or store one on the voice: `crucible "
            f"voices set-anchor {manifest.id} <clip.wav> --text \"<exact transcript>\"`",
            {"voice": manifest.id})
    try:
        voiceanchor.verify_all(manifest, count)
    except VoiceError as exc:
        raise ApiError(400, "anchor_missing", str(exc), {"voice": manifest.id}) from exc


def _stored_anchor_seeds(ffmpeg: str, manifest: VoiceManifest, scratch: Path,
                         count: int) -> list[dict[str, Any]]:
    """CRU-88: the voice's first `count` stored anchors as history seeds, in order."""
    return [_stored_anchor_seed(ffmpeg, manifest, scratch, at) for at in range(count)]


def _anchor_seeds(ffmpeg: str, manifest: VoiceManifest, scratch: Path,
                  seeds: list[dict[str, Any]], options: Any
                  ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """CRU-88 (Owen 2026-12-16): the anchors `anchor` / `anchor+recent` feed every chunk, in
    order, ahead of the job's other seeds: the job's own role-`anchor` seeds when it sends
    any, else the voice's stored clips; the first `anchors` of them (job > setting > 3), or
    all it has when it has fewer. Returns the seeds and what was used, for `done`."""
    from ...drama3options import DEFAULT_ANCHORS, anchors_used

    asked = DEFAULT_ANCHORS if options is None else options.anchors
    own = [seed for seed in seeds if seed.get("role") == "anchor"]
    rest = [seed for seed in seeds if seed.get("role") != "anchor"]
    available = len(own) if own else len(manifest.anchors)
    used = anchors_used(asked, available)
    chosen = own[:used] if own else _stored_anchor_seeds(ffmpeg, manifest, scratch, used)
    wanted = available if asked == "all" else int(asked)
    use = {"asked": asked, "asked_count": wanted, "available": available, "used": used,
           "layout": manifest.effective_anchor_layout,
           "from": "job" if own else "voice",
           "source": "the job's own seeds" if own else f"{manifest.id!r}'s stored clips"}
    if used < wanted:
        use["note"] = (f"asked for {wanted} anchor(s) and {use['source']} hold {available}; "
                       f"used {used}")
    return [*chosen, *rest], use


def _history_notes(history: str, seeds: list[dict[str, Any]], options: Any,
                   anchor_use: dict[str, Any] | None) -> list[str]:
    """The job's notes on how its history renders (split out of `_render` for CRU-88)."""
    notes = []
    gaps = sum(1 for seed in seeds if seed.get("before") is not None)
    if anchor_use is not None and anchor_use["used"] < anchor_use["asked_count"]:
        notes.append(f"anchors {anchor_use['asked']}: {anchor_use['source']} hold only "
                     f"{anchor_use['available']}, so {anchor_use['used']} are used")
    if history == "anchor":
        notes.append(f"history anchor: every chunk is generated with {anchor_use['used']} "
                     "anchor recording(s) as its only earlier takes (no previous take, no "
                     f"lanes); the anchors are {anchor_use['source']}")
    elif history == "anchor+recent":
        notes.append(f"history anchor+recent: every chunk is generated with "
                     f"{anchor_use['used']} anchor recording(s) ({anchor_use['source']}"
                     + ("; as system-block references"
                        if anchor_use.get("layout") == "references" else "")
                     + "), then "
                     f"up to {options.history_chunks} of its run's most recent accepted takes, "
                     "the oldest dropped first where the context is fixed"
                     + (f"; resuming {gaps} gap(s) from their seeds" if gaps else ""))
    elif history != "none":
        scope = None if options is None else options.lane_scope
        notes.append(
            (f"history {history}, lanes by book: each lane renders in order, every chunk "
             + ("with the book's anchor and its lane's last accepted take"
                if history == "anchor+previous" else "with its lane's last accepted take")
             + " (lanes carry across chapters)" if scope == "book" else
             f"history {history}, lanes by chapter: each chapter renders in order, every "
             "chunk with its chapter's accepted takes")
            + (f"; resuming {gaps} gap(s) from their seeds" if gaps else
               f"; resuming from {len(seeds)} take(s)" if seeds else "")
        )
    return notes


def _stored_anchor_seed(ffmpeg: str, manifest: VoiceManifest, scratch: Path,
                        at: int = 0) -> dict[str, Any]:
    """A stored anchor as a history seed (44.1 kHz mono wav), as a job's own seed is."""
    source = voiceanchor.verify(manifest, at)
    target = scratch / "history" / ("stored-anchor.wav" if at == 0
                                    else f"stored-anchor-{at + 1}.wav")
    target.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source),
         "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", "-y", str(target)],
        capture_output=True, timeout=ENCODE_TIMEOUT_SECONDS,
    )
    if done.returncode != 0 or not target.is_file():
        raise JobError(
            "anchor_missing",
            f"the stored anchor of {manifest.id!r} does not decode: "
            + done.stderr.decode("utf-8", "replace").strip())
    return {"chapter": None, "text": manifest.anchors[at].transcript, "path": str(target),
            "role": "anchor"}


def _require_gap_seeds(params: TtsParams) -> None:
    """A resume by gaps (Owen, 2026-12-10): each `before` names a chunk of this job that
    starts a run of its indices, at most once; an anchor seed carries no `before`."""
    indices = {chunk.index for chunk in params.chunks}
    seen: set[int] = set()
    for at, seed in enumerate(params.previous or ()):
        if seed.before is None:
            continue
        if seed.role == "anchor":
            raise ApiError(
                400, "history_malformed",
                f"previous[{at}] is an anchor and names `before` {seed.before}; an anchor "
                "is book-wide, so it carries no `before`",
                {"seed": at, "before": seed.before})
        if seed.before not in indices:
            raise ApiError(
                400, "history_seed_not_in_job",
                f"previous[{at}] seeds chunk {seed.before}, which is not one of this job's "
                "chunks",
                {"seed": at, "before": seed.before})
        if seed.before - 1 in indices:
            raise ApiError(
                400, "history_seed_not_a_gap_start",
                f"previous[{at}] seeds chunk {seed.before}, and chunk {seed.before - 1} is in "
                "this job too, so its previous take is rendered here; `before` names the "
                "first chunk of a run",
                {"seed": at, "before": seed.before})
        if seed.before in seen:
            raise ApiError(
                400, "history_malformed",
                f"previous[{at}] seeds chunk {seed.before} a second time",
                {"seed": at, "before": seed.before})
        seen.add(seed.before)


def _history_seeds(
    ffmpeg: str, params: TtsParams, inputs: dict[str, Path], scratch: Path
) -> list[dict[str, Any]]:
    """Each resume seed's audio as a 44.1 kHz mono WAV the engine can read, with its
    chapter, text and role."""
    seeds = []
    for at, seed in enumerate(params.previous or ()):
        source = inputs.get(seed.input)
        if source is None:
            raise JobError(
                "history_seed_input_missing",
                f"previous[{at}] names input {seed.input!r}, and the job's inputs are "
                f"{sorted(inputs)}",
            )
        target = scratch / "history" / f"seed-{at}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source),
             "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", "-y", str(target)],
            capture_output=True, timeout=ENCODE_TIMEOUT_SECONDS,
        )
        if done.returncode != 0 or not target.is_file():
            raise JobError(
                "history_malformed",
                f"previous[{at}] ({seed.input}) does not decode: "
                + done.stderr.decode("utf-8", "replace").strip(),
            )
        seeds.append({"chapter": seed.chapter, "text": seed.text, "path": str(target),
                      "role": seed.role,
                      **({} if seed.before is None else {"before": int(seed.before)})})
    return seeds


def _require_item_take(engine: NarratorEngine, take: int, sampling: Any) -> None:
    if take > 0 and not engine.announces_item_take():
        raise JobError(
            "sampling_not_wired",
            f"take {take} resolves to sampling {sampling}, and the "
            f"narrator serving this voice did not announce `itemTake` "
            f"on its ready line — it has no per-item rung channel, so it "
            f"would render take 0, in take 0's seed lane, and this job "
            f"would report take {take}. Re-resolve the tts env's "
            f"narrator pin (envs/tts/*.txt) to a bookforge commit that "
            f"carries narrator/engine/item_sampling.py, reinstall the env, "
            f"and reload the voice. Take 0 renders on this narrator as it "
            f"is.",
        )


def _served_inside(lever: str, started: Any, wanted: Any) -> bool:
    """CRU-94: whether a Drama 3 engine started at `started` serves a job's `wanted` launch
    lever without a restart. The stall guard is sent with the batch (`stallGuardS`); a
    narrower width is the batch's own `width` (narrator's `parse_width`: at most the started
    width); a context floor at or under the started one is already met (the engine grows
    past its floor when a chunk needs it). Anything else (the engine, its weights, history
    codes, a wider width, a higher floor) is the engine's own and still reloads it.
    2026-12-19 on owens-pc: a session's load-voice started ds-9800 at the machine's stall
    guard 3.0, the first job asked 0.0, and the voice loaded twice."""
    if lever == "stall_guard_s":
        return True
    if lever in ("max_num_seqs", "context_length"):
        return (isinstance(started, int) and isinstance(wanted, int)
                and wanted <= started)
    return False


def _inside_the_engine(levers: dict[str, Any], launch: dict[str, Any] | None) -> dict[str, Any]:
    """What a job running inside a resident Drama 3 engine started otherwise tells it on
    the batch (CRU-94): its narrower `width` and its own `stallGuardS`. Empty when the
    engine was started as the job asks, so such a batch is byte-identical to before."""
    if launch is None:
        return {}
    told: dict[str, Any] = {}
    started, wanted = levers.get("max_num_seqs"), launch.get("max_num_seqs")
    if isinstance(started, int) and isinstance(wanted, int) and wanted < started:
        told["width"] = wanted
    guard = launch.get("stall_guard_s")
    if guard is not None and guard != levers.get("stall_guard_s"):
        told["stallGuardS"] = float(guard)
    return told


def _batch_request(
    params: TtsParams,
    sampling: Any,
    band: dict[str, float] | None,
    width: int | None,
    history: str = "none",
    seeds: list[dict[str, Any]] | None = None,
    history_dir: Path | None = None,
    min_lane_chunks: int | None = None,
    lane_scope: str | None = None,
    history_chunks: int | str | None = None,
    anchor_layout: str | None = None,
    truncation_guard: bool = False,
) -> dict[str, Any]:
    on = history != "none"
    return {
        "action": "generate_batch",
        "language": params.language,
        "retake": params.retake,
        **({} if band is None else {"band": band}),
        **({} if width is None else {"width": width}),
        **({} if not on else {"history": history, "previous": list(seeds or ()),
                              "historyDir": str(history_dir)}),
        **({} if not on or min_lane_chunks is None
           else {"minLaneChunks": int(min_lane_chunks)}),
        **({} if not on or lane_scope is None else {"laneScope": lane_scope}),
        # CRU-88: anchor+recent's recent takes per chunk (an int, or "max").
        **({} if history != "anchor+recent" or history_chunks is None
           else {"historyChunks": history_chunks}),
        # The voice's `anchor_layout`, only when it is `references` (the anchors go in the
        # system block): a `history` voice's request is byte-identical to before.
        **({} if history not in ("anchor", "anchor+recent") or anchor_layout != "references"
           else {"anchorLayout": anchor_layout}),
        # Vocoder overlap is on unless the job turns it off: a default batch is unchanged.
        **({"truncationGuard": True} if truncation_guard else {}),
        **({"vocoderOverlap": False} if params.vocoder_overlap is False else {}),
        "items": [
            {"i": chunk.index, "text": chunk.text, "take": params.take}
            | ({} if sampling is None else {"sampling": sampling})
            | ({} if chunk.chapter is None else {"chapter": chunk.chapter})
            | ({} if chunk.paragraph_start is None
               else {"paragraphStart": bool(chunk.paragraph_start)})
            for chunk in params.chunks
        ],
    }


_QUIET_BATCH_MESSAGES = frozenset({"batch_done", "stopped"})


class _BatchTally:

    def __init__(self, expected: set[int], total: int) -> None:
        self.expected = expected
        self.total = total
        self.answered: set[int] = set()
        self.failures: list[dict[str, Any]] = []
        self.rendered = 0

    def counts(self) -> dict[str, int]:
        return {"rendered": self.rendered, "failed": len(self.failures), "total": self.total}

    def claim(self, message: dict[str, Any]) -> int | None:
        kind = message["type"]
        if kind in _QUIET_BATCH_MESSAGES:
            return None
        if kind != "batch_item":
            raise JobError(
                "narrator_protocol",
                f"narrator sent a {kind!r} message during a non-streamed "
                "generate_batch; this door asked for whole rows and knows "
                "only batch_item and batch_done",
            )
        try:
            index = _row_index(message, self.expected)
        except EngineError as exc:
            raise JobError("narrator_protocol", str(exc)) from None
        if index in self.answered:
            raise JobError(
                "narrator_protocol",
                f"narrator answered row {index} twice. One answer per row is "
                "narrator's own guarantee, and two would mean one FLAC "
                "overwriting another",
            )
        self.answered.add(index)
        return index

    def record(self, index: int, failed: str | None) -> None:
        if failed is None:
            self.rendered += 1
        else:
            self.failures.append({"index": index, "message": failed})

    def row_line(self, index: int, failed: str | None) -> str:
        head = (
            f"chunk {index} failed: {failed}"
            if failed is not None
            else f"{self.rendered} of {self.total} chunk(s) rendered"
        )
        return head + (f"; {len(self.failures)} failed so far" if self.failures else "")

    def require_complete(self) -> None:
        missing = sorted(self.expected - self.answered)
        if missing:
            raise JobError(
                "narrator_protocol",
                f"narrator said batch_done with {len(missing)} row(s) unanswered: "
                f"{missing[:20]}. One answer per row is its own guarantee, so a "
                "short batch is not a short answer",
            )

    def final_line(self) -> str:
        return f"{self.rendered} of {self.total} chunk(s) rendered" + (
            f"; {len(self.failures)} failed" if self.failures else ""
        )


def encode_flac(ffmpeg: str, pcm: bytes, sample_rate: int, destination: Path) -> None:
    completed = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-f", "s16le",
            "-ar", str(sample_rate),
            "-ac", "1",
            "-i", "pipe:0",
            "-c:a", "flac",
            "-y",
            str(destination),
        ],
        input=pcm,
        capture_output=True,
        timeout=ENCODE_TIMEOUT_SECONDS,
    )
    if completed.returncode != 0:
        raise JobError(
            "flac_encode_failed",
            f"ffmpeg exited {completed.returncode} encoding {destination.name}: "
            + (completed.stderr.decode("utf-8", "replace").strip() or "no output"),
        )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise JobError(
            "flac_encode_failed",
            f"ffmpeg exited 0 but wrote no {destination.name}",
        )


class _RowFailure(Exception):
    ...


def _row_index(row: dict[str, Any], expected: set[int]) -> int:
    index = row.get("i")
    if not isinstance(index, int) or isinstance(index, bool):
        raise EngineError(
            f"narrator sent a batch_item whose `i` is {index!r}, which is not a "
            "row index. Rows retire out of order, so `i` is the only thing that "
            "says which chunk a reply is about"
        )
    if index not in expected:
        raise EngineError(
            f"narrator sent a batch_item for row {index}, which this job did not "
            f"ask for. It asked for {len(expected)} chunk(s)"
        )
    return index


def _pcm_of(row: dict[str, Any], index: int, sample_rate: int) -> tuple[bytes, float]:
    if row.get("format") != "pcm16":
        raise _RowFailure(
            f"narrator sent format {row.get('format')!r}, not 'pcm16'; Crucible "
            "encodes signed 16-bit little-endian mono and will not guess at "
            "another layout"
        )
    reported_rate = row.get("sampleRate")
    if reported_rate != sample_rate:
        raise _RowFailure(
            f"narrator rendered this row at {reported_rate!r} Hz while the voice "
            f"was loaded at {sample_rate}. The bytes are at one rate and the FLAC "
            "header would claim the other; Crucible refuses rather than resamples"
        )
    payload = row.get("data")
    if not isinstance(payload, str):
        raise _RowFailure(f"narrator sent no base64 audio for row {index}")
    try:
        pcm = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise _RowFailure(f"narrator's audio for row {index} is not base64: {exc}")
    if not pcm:
        raise _RowFailure(f"narrator returned no audio for row {index}")
    if len(pcm) % 2:
        raise _RowFailure(
            f"narrator returned {len(pcm)} bytes for row {index}, which is not a "
            "whole number of 16-bit samples"
        )
    measured = len(pcm) / 2 / sample_rate
    reported = row.get("duration")
    if not isinstance(reported, (int, float)) or isinstance(reported, bool):
        raise _RowFailure(
            f"narrator reported duration {reported!r} for row {index}, which is "
            "not a duration"
        )
    if abs(measured - float(reported)) > DURATION_TOLERANCE_SECONDS:
        raise _RowFailure(
            f"narrator reported {float(reported):.3f}s for row {index} but sent "
            f"{measured:.3f}s of audio. A reply that describes audio other than "
            "the audio attached to it is not a measurement"
        )
    return pcm, measured


def _optional_int(row: dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise _RowFailure(f"narrator sent {key}={value!r}, which is not a count")
    return value


def _optional_bool(row: dict[str, Any], key: str) -> bool | None:
    value = row.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise _RowFailure(f"narrator sent {key}={value!r}, which is not a flag")
    return value


def _seconds_of(cut: dict[str, Any], key: str, at: int) -> float:
    value = cut.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise _RowFailure(
            f"narrator sent pauseCuts[{at}].{key}={value!r}, which is not a number "
            "of seconds"
        )
    return float(value)


def _pause_cuts_of(row: dict[str, Any]) -> list[dict[str, float]] | None:
    """The interior pauses narrator cut down in this chunk ({atS, fromS, toS}, seconds;
    [] when it cut none), or None when narrator did not say (an older narrator)."""
    cuts = row.get("pauseCuts")
    if cuts is None:
        return None
    if not isinstance(cuts, list):
        raise _RowFailure(f"narrator sent pauseCuts={cuts!r}, which is not a list")
    read = []
    for at, cut in enumerate(cuts):
        if not isinstance(cut, dict):
            raise _RowFailure(f"narrator sent pauseCuts[{at}]={cut!r}, which is not an object")
        read.append({
            "at_s": _seconds_of(cut, "atS", at),
            "from_s": _seconds_of(cut, "fromS", at),
            "to_s": _seconds_of(cut, "toS", at),
        })
    return read


def _guard_of(row: dict[str, Any]) -> dict[str, Any] | None:
    guard = row.get("guard")
    if guard is None:
        return None
    if not isinstance(guard, dict):
        raise _RowFailure(
            f"narrator sent guard={guard!r}, which is not an object. Crucible "
            "forwards the verdict verbatim and reads nothing inside it, but the "
            "`chunk` event's field is an object or null and this is neither"
        )
    return guard


class TtsJobType:
    name = JOB_TYPE

    def __init__(self, config: Config, backend: Any, residency: Residency) -> None:
        self._config = config
        self._backend = backend
        self._residency = residency

    @property
    def residency(self) -> Residency:
        return self._residency


    def describe_models(self) -> list[ModelDescriptor]:
        return describe_voices(self._config, self._residency)

    def model_provenance(self, model: str | None) -> dict[str, Any] | None:
        return voice_provenance(self._config.backend_kind, model)

    def vram_estimate(self, model: str | None) -> int:
        manifest = known_voice(run_model(model, self.name, "a voice"))
        if not manifest.supports(self._config.backend_kind):
            return 0
        return manifest.spec(self._config.backend_kind).memory_bytes_estimate

    def check(self, backend: Any) -> JobTypeStatus:
        if hosttools.ffmpeg_path() is None:
            return JobTypeStatus(
                ready=False,
                detail=(
                    "there is no ffmpeg on PATH, and tts encodes every chunk "
                    "through it. " + hosttools.searched_note()
                ),
            )
        rows = voice_rows(self._config, backend, self._residency)
        ready = [row["id"] for row in rows if row["loadable"]]
        if not ready:
            blocked = sorted(
                {
                    row["reason"]
                    for row in rows
                    if row["reason"] is not None and row["backend_supported"]
                }
            )
            return JobTypeStatus(
                ready=False,
                detail=(
                    "no voice is renderable here: "
                    + ("; ".join(blocked) if blocked else "this build ships none")
                ),
            )
        return JobTypeStatus(ready=True, detail=f"renderable: {ready}")


    def requirements(
        self, voice_id: str, params: TtsParams, resident: bool
    ) -> tuple[str, VoiceManifest, Any, Any, dict[str, float] | None, int | None, Any]:
        ffmpeg = hosttools.require_ffmpeg(JOB_TYPE, FFMPEG_WHY)
        return (
            ffmpeg,
            *_require_renderable(self._config, self._backend, voice_id, params, resident),
        )

    def _guard(self, manifest: VoiceManifest, spec: Any) -> tuple[Any, Any]:
        plan = voice_load_plan(self._config, self._backend, manifest, spec)
        state = card_guard(
            self._config,
            model=manifest.id,
            need_bytes=plan.need_bytes,
            owned_pids=self._residency.owned_pids(),
            reclaimable_bytes=self._residency.reclaimable_bytes(excluding=manifest.id),
            reclaimable_ram_bytes=self._residency.reclaimable_ram_bytes(excluding=manifest.id),
            card_measured=not drama3_sglang(manifest, self._backend.kind),
        )
        return plan, state

    def preflight(self, model: str | None, params: dict[str, Any]) -> None:
        model = require_model(model, self.name, "a voice")
        checked = parse_params(TtsParams, params, self.name)
        self._residency.refuse_if_claimed("a tts render")
        resident = self._residency.is_resident(KIND_TTS, model)
        _, manifest, spec, _, _, _, options = self.requirements(model, checked, resident)
        _require_history(manifest, checked, options)
        if not resident:
            self._guard(manifest, spec)

    def run(self, job: Job, ctx: JobContext) -> None:
        params = TtsParams.model_validate(job.params)
        voice_id = run_model(job.model, self.name, "a voice")
        ffmpeg, manifest, spec, (python, installed), band, width, options = as_job_error(
            self.requirements,
            voice_id,
            params,
            self._residency.is_resident(KIND_TTS, voice_id),
        )

        with self._residency.claimed(f"tts job {job.id}", may_mutate=True):
            engine = self._make_resident(
                ctx, manifest, spec, installed.path, python,
                None if options is None else options.launch())
            resident = self._residency.resident_voice
            if resident is None:
                raise JobError(
                    "voice_not_resident",
                    f"{voice_id!r} was loaded but nothing is resident; "
                    + describe_resident(self._residency, KIND_TTS, "no voice is"),
                )
            try:
                self._render(
                    ctx, params, engine, resident.sample_rate, ffmpeg,
                    manifest, spec, band, width, options,
                    _inside_the_engine(resident.levers or {},
                                       None if options is None else options.launch()),
                )
            except EngineWouldNotStop as exc:
                ctx.note(str(exc))
                self._residency.unload(voice_id)
                raise JobCancelled(
                    f"job {job.id} was cancelled and {voice_id!r} had to be "
                    "taken off the card to make it stop"
                ) from None

    def _make_resident(
        self,
        ctx: JobContext,
        manifest: VoiceManifest,
        spec: Any,
        weights_dir: Path,
        python: Path,
        launch: dict[str, Any] | None = None,
    ) -> NarratorEngine:
        if launch is not None and self._residency.is_resident(KIND_TTS, manifest.id):
            # CRU-63: a resident Drama 3 voice started on another engine, width or context
            # floor is reloaded for this job, the way a voice switch is.
            resident = self._residency.resident_voice
            levers = (resident.levers or {}) if resident is not None else {}
            differs = {k: (levers.get(k), v) for k, v in launch.items() if levers.get(k) != v}
            # CRU-94: what the running engine serves itself (a narrower width, a lower
            # context floor, another stall guard) is no reason to restart it.
            served = {k: d for k, d in differs.items() if _served_inside(k, *d)}
            if served:
                ctx.warming(f"keeping the resident {manifest.id}; this job's "
                            + ", ".join(f"{k} {b!r}" for k, (_, b) in served.items())
                            + " run inside it")
                differs = {k: d for k, d in differs.items() if k not in served}
            if differs and manifest.kind == "zeroshot":
                # CRU-68: a zero-shot voice can't come back without load-voice's clip, so it
                # is never unloaded for a job's options: a width or context floor runs inside
                # the resident engine; another engine is refused by name.
                if "mlx_weights" in differs:
                    raise JobError(
                        "voice_options_differ",
                        f"{manifest.id!r} is resident on mlx_weights "
                        f"{differs['mlx_weights'][0]!r} and this job asks for "
                        f"{differs['mlx_weights'][1]!r}. A zeroshot voice is not reloaded "
                        "for a job (that needs load-voice's reference clip): load it again "
                        "with `[tts.drama3] mlx_weights` set to the weights you want "
                        "(load-voice takes no render options), or drop the job's mlx_weights",
                    )
                if "serving_env" in differs:
                    raise JobError(
                        "voice_options_differ",
                        f"{manifest.id!r} is resident on serving_env "
                        f"{differs['serving_env'][0]!r} and this job asks for "
                        f"{differs['serving_env'][1]!r}. A zeroshot voice is not reloaded "
                        "for a job (that needs load-voice's reference clip): load it again "
                        "on the engine you want, or drop the job's engine",
                    )
                ctx.warming(f"keeping the resident zeroshot {manifest.id}; this job's "
                            + ", ".join(f"{k} {b!r}" for k, (_, b) in differs.items())
                            + " run inside it")
                differs = {}
            if differs:
                ctx.warming(f"reloading {manifest.id} for this job's Drama 3 options "
                            + ", ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in differs.items()))
                self._residency.unload(manifest.id)
        if self._residency.is_resident(KIND_TTS, manifest.id):
            engine = self._residency.voice_engine
            if engine is None:
                raise JobError(
                    "voice_not_resident",
                    f"{manifest.id!r} is recorded as resident but there is no "
                    "narrator process serving it",
                )
            ctx.progress(0.0, f"{manifest.id} is already resident")
            return engine

        ctx.warming(f"checking the accelerator for {manifest.id}")
        plan, state = as_job_error(self._guard, manifest, spec)
        ctx.warming(state.detail)

        try:
            occupy_voice(
                self._residency,
                manifest,
                spec,
                weights_dir,
                python,
                # A zero-shot voice with a stored clip loads on it (None for other kinds).
                reference=as_job_error(stored_reference, manifest),
                on_progress=ctx.warming,
                cancelled=lambda: ctx.cancelled,
                serving_width=plan.width,
                launch=launch,
            )
        except EngineError as exc:
            raise JobError("engine_failed", str(exc)) from None
        engine = self._residency.voice_engine
        if engine is None:
            raise JobError(
                "engine_failed", f"{manifest.id} loaded but published no engine"
            )
        ctx.progress(0.0, f"{manifest.id} is resident")
        return engine

    def _render(
        self,
        ctx: JobContext,
        params: TtsParams,
        engine: NarratorEngine,
        sample_rate: int,
        ffmpeg: str,
        manifest: VoiceManifest,
        spec: Any,
        band: dict[str, float] | None,
        width: int | None,
        options: Any = None,
        inside: dict[str, Any] | None = None,
    ) -> None:
        sampling = take_sampling(manifest, params.take)
        if options is not None and options.sampling:
            # The job's (or the machine's) sampling, over the voice's own at this take.
            wire = {"temperature": "temperature", "top_p": "topP", "top_k": "topK"}
            sampling = {wire[k]: (int(v) if k == "top_k" else float(v))
                        for k, v in options.sampling.items()}
        _require_item_take(engine, params.take, sampling)
        history = as_job_error(_require_history, manifest, params, options)
        seeds = (
            _history_seeds(ffmpeg, params, ctx.inputs(), ctx.scratch)
            if history != "none" and params.previous else []
        )
        anchor_use = None
        if history in ("anchor", "anchor+recent"):
            seeds, anchor_use = _anchor_seeds(ffmpeg, manifest, ctx.scratch, seeds, options)
        by_index = {chunk.index: chunk for chunk in params.chunks}
        lanes = None
        history_use = None
        guarded = manifest.narrator_engine == DRAMA3 and params.truncation_guard is not False
        retaken: list[dict[str, Any]] = []
        tally = _BatchTally(expected=set(by_index), total=len(params.chunks))
        request = _batch_request(
            params, sampling, band, width, history, seeds, ctx.scratch / "history",
            None if options is None else options.min_lane_chunks,
            None if options is None else options.lane_scope,
            None if options is None else options.history_chunks,
            manifest.effective_anchor_layout,
            truncation_guard=guarded,
        ) | (inside or {})
        for line in _history_notes(history, seeds, options, anchor_use):
            ctx.note(line)

        ctx.expect_chunks(tally.total)
        ctx.progress(
            0.0,
            f"rendering {tally.total} chunk(s) at take {params.take}",
            **tally.counts(),
        )
        for message in engine.converse(
            request,
            terminal=frozenset({"batch_done"}),
            silence_timeout=RENDER_SILENCE_TIMEOUT_SECONDS,
            cancelled=lambda: ctx.cancelled,
        ):
            if message.get("type") == "batch_done" and message.get("lanes"):
                lanes = message["lanes"]
            if message.get("type") == "batch_done" and message.get("historyUse"):
                history_use = message["historyUse"]
            if message.get("type") == "batch_done" and message.get("truncation"):
                retaken = message["truncation"]
            index = tally.claim(message)
            if index is None:
                continue
            failed = self._one_row(
                ctx, by_index[index], message, sample_rate, ffmpeg, params.take
            )
            tally.record(index, failed)
            ctx.progress(
                len(tally.answered) / tally.total,
                tally.row_line(index, failed),
                **tally.counts(),
            )

        tally.require_complete()
        ctx.progress(1.0, tally.final_line(), **tally.counts())
        short = [entry["index"] for entry in retaken if entry["still_short"]]
        if retaken:
            ctx.note(
                f"truncation guard: {len(retaken)} chunk(s) stopped early and were rendered "
                f"again" + (f"; still too short for their text, listen to them: {short}"
                            if short else "; all came out full length")
            )
        ctx.done_extra(
            rendered=tally.rendered,
            failed=tally.failures,
            take=params.take,
            sample_rate=sample_rate,
            sampling=(
                {**manifest.applied_sampling(spec.backend, params.take), **options.sampling}
                if options is not None
                else manifest.applied_sampling(spec.backend, params.take)
            ),
            voice={
                "id": manifest.id,
                "identity": spec.weights_identity,
                "identity_basis": spec.identity_basis,
            },
            width=width,
            history=history,
            **({} if options is None else {"render_options": {
                **options.to_dict(),
                **({} if anchor_use is None else {"anchor_layout": {
                    "value": anchor_use["layout"], "source": "voice"}}),
            }}),
            **({} if lanes is None else {"lanes": lanes}),
            **({} if manifest.narrator_engine != DRAMA3 else {"truncation": {
                "guard": guarded, "retaken": retaken, "still_short": short}}),
            # CRU-88: the anchors fed (of those asked and had) and the recent takes per chunk.
            **({} if anchor_use is None and history_use is None else {"history_use": {
                **({} if anchor_use is None else {"anchors": anchor_use}),
                **({} if history_use is None else {"recent": history_use}),
            }}),
        )

    def _one_row(
        self,
        ctx: JobContext,
        chunk: TtsChunk,
        row: dict[str, Any],
        sample_rate: int,
        ffmpeg: str,
        take: int,
    ) -> str | None:
        if "message" in row:
            return str(row["message"])

        try:
            pcm, seconds = _pcm_of(row, chunk.index, sample_rate)
            tokens = _optional_int(row, "tokens")
            capped = _optional_bool(row, "capped")
            guard = _guard_of(row)
            pause_cuts = _pause_cuts_of(row)
        except _RowFailure as exc:
            return str(exc)

        destination = ctx.scratch / f"{chunk.index}.flac"
        encode_flac(ffmpeg, pcm, sample_rate, destination)
        ctx.artifact(destination.name, destination, index=chunk.index)

        chars = len(chunk.text)
        ctx.chunk(
            index=chunk.index,
            seconds=seconds,
            chars=chars,
            chars_per_sec=chars / seconds,
            tokens=tokens,
            capped=capped,
            take=take,
            guard=guard,
            pause_cuts=pause_cuts,
        )
        return None

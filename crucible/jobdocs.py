"""What every job type does, what it takes and what it gives back - served by the server.

Owen, 2026-10-04: "every command should have documentation to go along with it, and
crucible should have a list of every verb/command so nobody has to ask you how to do
something, they can just check the documentation on the running server."

`GET /docs` (a page) and `GET /v1/docs` (JSON) read this table; tests/test_api_docs.py
refuses a job type declared in crucible/jobtypes.py without an entry here, so a new
verb cannot ship undocumented. The params table is not written here: it is read off
the job type's own pydantic model, the one its submit is validated with, so it cannot
drift from what the server accepts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from .jobs.align import AlignParams
from .jobs.alignlongform import AlignLongformParams
from .jobs.asr import AsrParams
from .jobs.audio import LoadAudioParams
from .jobs.audio.params import AudioParams
from .jobs.denoise import DenoiseParams
from .jobs.echo import EchoParams
from .jobs.image import ImageParams, LoadImageParams
from .jobs.llm import LoadParams
from .jobs.rvc import RvcParams
from .jobs.score import LoadScoreParams
from .jobs.score.params import ScoreParams
from .jobs.segment import LoadSegmentParams
from .jobs.segment.params import SegmentParams
from .jobs.tts import LoadVoiceParams
from .jobs.tts.render import TtsParams
from .jobs.unload import UnloadParams
from .jobs.video import LoadVideoParams
from .jobs.video.params import VideoParams

# A job type's done event reports `resident` as the queue writes it, after the
# settlement (crucible/settle.py) has cleared a card nothing holds.
RESIDENT_AFTER_A_JOB = (
    "(what is on the card as the job ends: the model while a session, a claim, a "
    "chat or a waiting call holds the card, otherwise null, because the server "
    "took it off first and said so in a `note`)"
)


@dataclass(frozen=True)
class JobDoc:
    """One job type, as a client author needs it."""

    # One sentence: what the job does.
    summary: str
    # What `model` names, or None when the job takes no model.
    model: str | None
    # The pydantic model the submit's `params` is validated with; None when it takes none.
    params: type[BaseModel] | None
    # What `inputs` must hold: how many files, which formats, how they are named.
    inputs: str
    # What comes back: the artifacts (names, formats) and the fields of the `done` event.
    returns: str
    # A whole `POST /v1/jobs` body that works.
    example: dict[str, Any]
    # Anything else a caller trips on (limits, refusals by name, what is never done).
    notes: tuple[str, ...] = field(default=())


BLOB = {"blob_id": "<from POST /v1/uploads>"}

INSTALLS_ON_SUBMIT = (
    "A model or env not installed yet is installed on submit where the server allows "
    "it: the submit answers 409 `installing`; submit again when it is done."
)

UNHELD_AFTER_THE_JOB = (
    "The model comes off the card when the job ends unless something holds it. To run "
    "several jobs without a reload between them, open a queue session first "
    "(POST /v1/queue/sessions, docs/QUEUE.md) and close it at the end."
)

LOAD_STAYS = (
    "A load that ends `done` leaves the subject resident and held by nothing: the next "
    "job to end, a queue session closing or the last chat returning takes it off unless "
    "something holds it. Load inside a queue session to keep it for the session."
)

ENGINE_IN_USE = (
    "Refused 409 `engine_in_use` while something holds the card (a TTS stream session); "
    "the refusal names the holder."
)


def _load(
    job_type: str, params: type[BaseModel], noun: str, model: str, example_model: str
) -> JobDoc:
    return JobDoc(
        summary=f"Puts {_article(noun)} on the card and leaves it there, so the first "
        "job that uses it starts at once. Nothing is generated.",
        model=model,
        params=params,
        inputs="None.",
        returns=f"No artifacts. The `done` event gives `resident`, the {noun} now on "
        "the card.",
        example={"type": job_type, "model": example_model, "params": {}},
        notes=(LOAD_STAYS, INSTALLS_ON_SUBMIT, ENGINE_IN_USE),
    )


def _unload(job_type: str, noun: str, loaded_by: str, example_model: str) -> JobDoc:
    code = f"{noun.replace(' ', '_')}_not_resident"
    return JobDoc(
        summary=f"Takes the resident {noun} off the card now, whichever job put it "
        f"there ({loaded_by}).",
        model=f"The id of the {noun} that is resident (GET /v1/activity's `resident`, "
        "or the resident rows of GET /v1/catalog).",
        params=UnloadParams,
        inputs="None.",
        returns="No artifacts. The `done` event gives `resident`: what is on the card "
        "afterwards, normally null.",
        example={"type": job_type, "model": example_model, "params": {}},
        notes=(
            f"Refused 409 `{code}` when that id is not the resident {noun}; the "
            "refusal says what is resident instead.",
            ENGINE_IN_USE,
            "An unload of the subject the server is already clearing is admitted and "
            "ends `done`.",
        ),
    )


def _article(noun: str) -> str:
    return f"{'an' if noun[0] in 'aeiou' else 'a'} {noun}"


JOB_DOCS: dict[str, JobDoc] = {
    "echo": JobDoc(
        summary="Copies every input to an artifact of the same name after a delay. "
        "The smoke test: it proves submit, events and artifact download without a GPU.",
        model=None,
        params=EchoParams,
        inputs="Any number of files, any names and formats.",
        returns="One artifact per input, byte for byte the same, under the input's name.",
        example={
            "type": "echo",
            "params": {"delay_ms": 25},
            "inputs": {"hello.txt": {"inline_base64": "aGVsbG8="}},
        },
    ),
    "load-model": JobDoc(
        summary="Starts an LLM engine for a model and leaves it resident, so the chat "
        "door (POST /v1/openai/chat/completions) and POST /v1/decide can use it. "
        "Loading the resident model again at a new `context` is a reload.",
        model="An LLM id (GET /v1/catalog, or GET /v1/models for the ones this server "
        "holds), e.g. `qwen3.5-9b`.",
        params=LoadParams,
        inputs="None.",
        returns="No artifacts. The `done` event gives `resident`, the model now on the "
        "card.",
        example={
            "type": "load-model",
            "model": "qwen3.5-9b",
            "params": {"context": 65536},
        },
        notes=(
            "There is no `llm` job type: chat and decide never load a model "
            "(`model_not_resident`), so load it here first.",
            "`context` (at least 2048) is refused above this host's ceiling "
            "(`context_over_limit`; GET /v1/capability's `generate` row lists it per "
            "model); without it the model's own default is used. A plan that leaves "
            "too little KV cache is refused 409 `insufficient_kv_cache`.",
            "`form` loads one form of a model that comes in more than one (GET "
            "/v1/models, the row's `forms`); without it, the form this card takes. "
            "An unknown name is 400 `unknown_form`; a form this card does not take and "
            "that is not pulled is 409 `form_not_installed`, with its pull command "
            "(docs/FITS-AND-THE-CARD.md section 8).",
            LOAD_STAYS,
            INSTALLS_ON_SUBMIT,
            ENGINE_IN_USE,
        ),
    ),
    "unload-model": _unload("unload-model", "model", "load-model", "qwen3.5-9b"),
    "load-voice": JobDoc(
        summary="Starts narrator with a TTS voice and leaves it resident, for `tts` "
        "jobs and serialized TTS streams. A `zeroshot` voice can only be loaded "
        "this way, because only this job carries its reference clip.",
        model="A voice id (GET /v1/voices; each row gives its `kind` and `takes`), "
        "e.g. `deathstalker`.",
        params=LoadVoiceParams,
        inputs="None. A zeroshot voice's reference clip travels in `params.reference`, "
        "not as an input.",
        returns="No artifacts. The `done` event gives `resident` (the voice id), "
        "`fingerprint`, and `reference` (the clip's name, sha256 and seconds, or null).",
        example={"type": "load-voice", "model": "deathstalker", "params": {}},
        notes=(
            "A `zeroshot` voice needs `reference`: `{\"data\": \"<base64 WAV, no data: "
            "prefix>\", \"transcript\": \"<the exact words spoken in it>\"}`, at most "
            "30 s and 32 MiB (`reference_required`, `reference_malformed`). Any other "
            "kind of voice refuses one (`reference_not_allowed`).",
            LOAD_STAYS,
            INSTALLS_ON_SUBMIT,
            ENGINE_IN_USE,
        ),
    ),
    "unload-voice": _unload("unload-voice", "voice", "load-voice or tts", "deathstalker"),
    "tts": JobDoc(
        summary="Renders a batch of text chunks with a TTS voice, one FLAC per chunk. "
        "It loads the voice itself when it is not resident.",
        model="A voice id (GET /v1/voices), e.g. `deathstalker`. For Higgs a voice is "
        "the merged checkpoint, so the voice id is the model.",
        params=TtsParams,
        inputs="None, unless `params.previous` resumes a chapter's history: then each "
        "seed's audio, named by its `input`. The text is in `params.chunks`.",
        returns="`<index>.flac` per chunk that rendered: mono FLAC at the voice's own "
        "rate. A `chunk` event per row gives `seconds`, `chars`, `chars_per_sec`, "
        "`tokens`, `capped`, `take`, `guard` and `pause_cuts`. The `done` event gives "
        "`rendered` (a count), `failed` (a list of `{index, message}`), `take`, "
        "`sample_rate`, `sampling` (the full triple applied), `voice` (`id`, "
        "`identity`, `identity_basis`), `width` (the width you sent, or null) and "
        "`history` (the history it rendered with). A Drama 3 job's `done` also gives "
        "`render_options`: `engine`, `width`, `context_length`, `history`, "
        "`history_chunks`, `anchors` and each "
        "`sampling` key as `{value, source}`, the source being `job`, `setting`, `voice` "
        "or `default`; and, when anchor+previous history ran in lanes, `lanes`: per "
        "chapter `{chapter, anchor, lanes: [[index, ...], ...], seams: [{at, "
        "paragraph_start}]}`. On a cuda-linux machine Drama 3 runs on `sglang` "
        "(sglang-omni, source `machine`): it takes no seed, so `render_options.seed` is "
        "null and a take can't be reproduced. History sends the codes the earlier takes "
        "were generated from (`history_codes` `generated`, the default; `reencode` sends "
        "their audio for the server to encode). The stall guard (`stall_guard_s`, 3 seconds "
        "by default, 0 is off) re-renders a chunk with a pause longer than that inside its "
        "speech, up to twice, and keeps the best take. A voice's own `pause_cap_s` (its "
        "narrator's longest pause; `crucible voices pause-cap <voice> <seconds>`) raises that "
        "limit, source `voice`, and a pause still over it is trimmed to it, listed in the "
        "chunk's `pause_cuts`; with the stall guard off nothing is trimmed. The truncation guard "
        "(`truncation_guard`, on by default, false is off) re-renders a chunk too short for "
        "its text, up to three times; `done`'s `truncation` is `{guard, retaken: [{index, "
        "chars, first_seconds, seconds, usual_chars_per_sec, retakes, still_short}], "
        "still_short: [index, ...]}`. On a Mac, `mlx_weights` (`4bit`, the "
        "default, or `8bit`) picks the MLX weights Drama 3 runs.",
        example={
            "type": "tts",
            "model": "deathstalker",
            "params": {
                "language": "en",
                "take": 0,
                "chunks": [
                    {"index": 41, "text": "He had been walking for some time."},
                    {"index": 42, "text": "The road did not appear to end."},
                ],
            },
        },
        notes=(
            "`take` has no default: it is a rung of the voice's retake ladder "
            "(`takes` on GET /v1/voices). Chunk indexes must be unique and text not "
            "blank.",
            "`history` (Drama 3) renders each chapter's chunks in order, each one "
            "generated with the chapter's accepted takes so far (`previous`: the last; "
            "`anchor+previous`: the first and the last). Chunks carry `chapter`; history "
            "never crosses one. Null uses `[tts.drama3] history` (PUT /v1/settings/tts/"
            "drama3), default none; GET /v1/voices lists the `history_modes` a voice takes "
            "and `target_chars`, the length to pack toward. Resume a chapter with "
            "`previous`: its last accepted take as text plus an input file. Resume a book "
            "by gaps (lane_scope book) by sending only the missing chunks: `previous` "
            "holds one `{role: anchor}` seed (the book-wide anchor; no anchor chunk is "
            "rendered) and, per gap, a `{role: previous, before: <the gap's first index>}` "
            "seed. Each gap starts a lane from its seed; a long gap splits into further "
            "lanes (their first chunk gets the anchor alone); no lane crosses gaps. A "
            "`before` not in the job is refused `history_seed_not_in_job`, one that is not "
            "a gap's first chunk `history_seed_not_a_gap_start`, and a seed whose input is "
            "missing `history_seed_input_missing`. Without an anchor seed the job's first "
            "chunk is the anchor, and `done.lanes[].anchor_note` says so.",
            "`history` `anchor` generates EVERY chunk with one real recording of the narrator "
            "as its only earlier take: never a generated take, no previous take, no lanes, "
            "all chunks independent and as wide as `width` allows. The recording is the "
            "job's `previous` seed with role `anchor` (text plus an input file; no other "
            "seed is allowed), else the voice's stored anchor clip (GET /v1/voices `anchor`: "
            "`seconds`, `sha256`, `transcript_preview`; set with `crucible voices "
            "set-anchor <voice> <wav> --text \"<exact transcript>\"`, removed with "
            "`clear-anchor`; a wav of at most 30 s kept in the voice's own folder, allowed "
            "on checkpoint, adapter and zeroshot voices), else the job is refused "
            "`anchor_missing`. A curated zero-shot voice is a zeroshot manifest with stored "
            "`clips`; `anchor` works on it too.",
            "`history` `anchor+recent` (CRU-88) generates every chunk with the voice's REAL "
            "anchor recordings (book-wide, never dropped, never a generated take) followed "
            "by the most recent `history_chunks` accepted takes of its run, oldest first. A "
            "voice keeps any number of anchors, most preferred first (`[[voice.anchor]]`; "
            "`crucible voices set-anchor <voice> <wav> --text \"...\" --add` appends one, "
            "each clip at most 30 s); `anchors` (an int >= 0 or `all`, default 3; 0 under "
            "`anchor+recent` is history only) says how "
            "many of them a render feeds, to `anchor` and `anchor+recent` alike; asking for "
            "more than the voice has uses what it has. `history_chunks` is an int >= 0 or "
            "`max` (as many as fit, from the last 16), default 3. Both are `[tts.drama3]` "
            "settings a job may override. Where the context is fixed (sglang on the PC, "
            "`[tts.drama3] context_length`) the OLDEST recent takes are dropped until the "
            "anchors, the recent takes, the chunk's text and its frame cap fit; a chunk the "
            "anchors alone leave no room for fails by name. Lanes and resume seeds work as "
            "for `anchor+previous` (a lane's first chunk gets the anchors plus its `before` "
            "seed), with no anchor chunk rendered: job seeds with role `anchor` replace the "
            "stored anchors. `done.history_use` reports the anchors used of those asked and "
            "had, and the recent takes asked vs used per chunk (min, median, max, how many "
            "chunks were trimmed).",
            "A TTS stream (POST /v1/tts/stream, CRU-90) takes `history` and `anchors` too, "
            "for a Drama 3 voice only, with its own speed-first defaults and no "
            "`[tts.drama3]` setting: `anchors` 1, and history `anchor` when the voice stores "
            "an anchor, else `none`. A stream keeps no accepted takes, so it takes only "
            "`none` or `anchor` (`previous`, `anchor+previous` and `anchor+recent` are "
            "refused `history_with_stream`) and no `history_chunks`. Every row is generated "
            "with the anchors; the open answer's `render_options` (and /v1/activity's "
            "`streaming.render_options`) give each value, its source (`request` or "
            "`default`), and the anchors `available` and `used`.",
            "Drama 3 render options, each a machine default in `[tts.drama3]` (PUT "
            "/v1/settings/tts/drama3, with a note) that a job may override: `engine` "
            "(`mlx` | `audiocpp`; setting `serving_env`, unset is audiocpp), `width` (the "
            "MLX batch; setting `max_num_seqs`; audiocpp renders one at a time), "
            "`context_length` (a floor; each chunk's context is sized to what it needs and "
            "only memory limits it), `history` and `sampling` (`temperature`, `top_p`, "
            "`top_k`, over the voice's own). A resident voice started on another engine, "
            "width or context floor is reloaded first. top_k is not the same on the two "
            "engines: on mlx it caps the main token and the codebook heads take "
            "min(top_k, 30); on audiocpp one top_k caps both. 4097 is every main-token "
            "candidate. Other engines refuse these options (`option_unsupported`).",
            "With `anchor+previous` and a width above 1 the job renders in lanes. "
            "`lane_scope` `book` (the default; `[tts.drama3] lane_scope`, a job may override "
            "it): the job's first chunk is the ONE anchor; the rest splits into `width` "
            "contiguous lanes, each in order with the anchor plus its own previous take, "
            "which carries across a chapter boundary inside a lane. With at least as many "
            "chapters as lanes, whole chapters are grouped into lanes balanced by characters, "
            "so every seam is a chapter start (mode `chapters`), unless a lane would carry "
            "over 1.5x the average, when it splits by chunks instead; otherwise lanes are cut "
            "between chunks, balanced by characters, a seam moving to a chapter start within "
            "10% of a lane's share, else to a chunk marked `paragraph_start: true` within a "
            "third (mode `chunks`). `lane_scope` `chapter`: each chapter renders its own "
            "anchor and splits the rest into lanes (the width shared over the chapters by "
            "length). No lane is shorter than `min_lane_chunks` (`[tts.drama3]`, default 3, "
            "a job may override it; lanes of 4 are used where they still fill the width). "
            "`done.lanes` gives the plan: `scope`, `mode` (book), `anchor`, `lanes` and "
            "`seams` (`{at, chapter_start, paragraph_start}`).",
            "A chunk that fails is listed in `failed` and does not fail the job; "
            "re-submit only those indexes, at the next take if you like.",
            "`retake: true` needs `band` (`pace_chars_per_sec`, `min_chars_per_sec`, "
            "`max_chars_per_sec`, min < pace < max): `retake_without_band`, "
            "`band_malformed`.",
            "`width` (chunks in flight) above the voice's serving width is refused "
            "`width_over_serving` on cuda-linux; left out, the engine runs at the width "
            "it was started with.",
            "A `zeroshot` voice must be loaded with `load-voice` first "
            "(`voice_kind_unsupported`); to keep it for several jobs, load it inside a "
            "queue session. A resident zeroshot voice is never reloaded for a job's "
            "Drama 3 options; another `engine` than it runs on is refused "
            "`voice_options_differ`.",
            "Needs ffmpeg on the server (`ffmpeg_missing`).",
            UNHELD_AFTER_THE_JOB,
            INSTALLS_ON_SUBMIT,
            ENGINE_IN_USE,
        ),
    ),
    "asr": JobDoc(
        summary="Transcribes one audio file to timed text with Whisper (faster-whisper "
        "on cuda-linux, mlx-whisper on a Mac) or Qwen3-ASR.",
        model="An ASR id (GET /v1/catalog), e.g. `qwen3-asr-1.7b`, "
        "`whisper-large-v3-turbo`, or `qwen3-asr-1.7b-mlx` on a Mac.",
        params=AsrParams,
        inputs="Exactly one audio file in any format ffmpeg decodes (m4b, mp3, FLAC, "
        "WAV, …); the server decodes it.",
        returns="`transcript.json`: the model and revision, the language, "
        "`duration_s`, and `segments` (`start`, `end` in seconds, `text`, and `words` "
        "with their own times when `word_timestamps` is true); with `speech_only`, the "
        "stretches taken out are listed in `removed`. Qwen3-ASR with word timestamps "
        "first publishes `transcript.text.json` (each piece's text before alignment). "
        "A Qwen3-ASR job's `done` event gives `context_echo_pieces` and "
        "`decode_loop_pieces`.",
        example={
            "type": "asr",
            "model": "qwen3-asr-1.7b",
            "params": {"language": "en", "vad_filter": False, "word_timestamps": True},
            "inputs": {"chapter.m4b": BLOB},
        },
        notes=(
            "`language`, `vad_filter` and `word_timestamps` are required. Qwen3-ASR "
            "takes one of en, de, fr, es, it, pt, ru, ja, ko, zh, yue "
            "(`language_unsupported_by_engine`); `\"auto\"` is Whisper's only.",
            "Engine-specific knobs are refused on the other engine by name: "
            "`initial_prompt` is Whisper's, `context`, `piece_s` and `overlap_s` "
            "Qwen3-ASR's; `vad_filter: true` only on faster-whisper; `overlap_s` > 0 "
            "needs `word_timestamps`.",
            "`speech_only` (Crucible's speech detector) defaults to the opposite of "
            "`vad_filter`, so it is ON unless you send `vad_filter: true`; send "
            "`speech_only: false` to transcribe every stretch. Its knobs "
            "(`speech_threshold`, `speech_pad_s`, `speech_min_gap_s`) are refused "
            "without it.",
            "Qwen3-ASR keeps a resume journal: the submit answers `resume_id` beside "
            "`job_id`; after a failure or cancel, submit the same job with "
            "`params.resume` set to it (docs/RESUMABLE-JOBS.md). Whisper refuses "
            "`resume` (`resume_unsupported`).",
            "More than one input is `invalid_inputs`.",
            "Pieces decode 8 at a time on cuda-linux and one at a time on a Mac; each "
            "job loads its own engine. See Throughput.",
            INSTALLS_ON_SUBMIT,
        ),
    ),
    "align": JobDoc(
        summary="Forced alignment: places known text in time inside short audio "
        "windows with Qwen3-ForcedAligner, one window per chunk, all in one job.",
        model="An aligner id (GET /v1/catalog): `qwen3-aligner`.",
        params=AlignParams,
        inputs="One audio file per chunk, named `<index>.<ext>` (e.g. `0.flac`), each "
        "at most 300 s, any format ffmpeg decodes. Every chunk needs a file and every "
        "file a chunk.",
        returns="`alignment.json`: model, revision, language, and `chunks`, each "
        "`{index, items: [{text, start, end}]}` in seconds from that window's start, or "
        "`{index, error}`. Items are the model's own tokens, not your words. A `cue` "
        "event goes out as each chunk lands. The `done` event gives `chunks`, `failed` "
        "(the failed indexes) and `resident` " + RESIDENT_AFTER_A_JOB + ".",
        example={
            "type": "align",
            "model": "qwen3-aligner",
            "params": {
                "language": "en",
                "chunks": [{"index": 0, "text": "He had been walking for some time."}],
            },
            "inputs": {"0.flac": BLOB},
        },
        notes=(
            "`language` is one of en, de, fr, es, it, pt, ru, ja, ko, zh, yue; there "
            "is no fallback to English.",
            "A chunk that fails is reported alone in `failed`; the job still ends "
            "`done`.",
            "Cutting a long recording into windows is the caller's job; for a whole "
            "audiobook use `align-longform`.",
            "Needs ffmpeg on the server (`ffmpeg_missing`).",
            UNHELD_AFTER_THE_JOB,
            INSTALLS_ON_SUBMIT,
            ENGINE_IN_USE,
        ),
    ),
    "unload-aligner": _unload("unload-aligner", "aligner", "align", "qwen3-aligner"),
    "align-longform": JobDoc(
        summary="Aligns a whole audiobook to its book text: a rough faster-whisper "
        "transcript places each sentence, then Qwen3-ForcedAligner places the words, "
        "and out comes a WebVTT with one cue per sentence.",
        model="The aligner id (GET /v1/catalog): `qwen3-aligner`. The rough pass's "
        "Whisper model is `params.rough_model`.",
        params=AlignLongformParams,
        inputs="Exactly one audio file, the whole audiobook (the m4b as it is). The "
        "book never crosses: its sentences are in `params.sentences`.",
        returns="`alignment.vtt` (a cue per placed sentence; `kind: \"heading\"` cues "
        "carry a `NOTE heading`) and `align-report.json` (`sentences`, `placed`, "
        "`dropped`, `rate_tokens_per_second`, `chunks`, `capped`, `duration_s`, "
        "`rough_model`, `aligner`). Progress events name the stage: `transcribe`, "
        "`coarse-align`, `align`, `write`.",
        example={
            "type": "align-longform",
            "model": "qwen3-aligner",
            "params": {
                "language": "en",
                "rough_model": "whisper-large-v3-turbo",
                "sentences": [
                    {"index": 0, "text": "Chapter One", "kind": "heading"},
                    {"index": 1, "text": "He had been walking for some time."},
                ],
            },
            "inputs": {"book.m4b": BLOB},
        },
        notes=(
            "Send `rough_model`: it names a faster-whisper ASR manifest installed on "
            "this server (e.g. `whisper-large-v3-turbo`, `whisper-tiny`). The default, "
            "`small`, names no manifest this build ships, so leaving it out is refused "
            "`unknown_rough_model`; `rough_model_not_installed` and "
            "`rough_model_not_on_this_backend` are the other refusals.",
            "Sentence indexes must be unique and in reading order, and text not blank.",
            "`chunk_s` (default 240) is at most 300, the aligner's window.",
            "`nothing_narrated` / `no_cues` mean no sentence could be placed: the "
            "wrong book or the wrong language.",
        ),
    ),
    "rvc": JobDoc(
        summary="Voice conversion: re-voices every input through an RVC model, "
        "keeping each input's container, sample format and exact duration.",
        model="An RVC voice id (GET /v1/catalog), e.g. `sigma`, "
        "`deathstalker-rvc-v3`.",
        params=RvcParams,
        inputs="One or more audio files of any length (WAV, FLAC, OGG, MP3 or AIFF, "
        "read from the bytes, so names need no extension). Each is converted on its "
        "own.",
        returns="One artifact per input, under the input's name, in its container and "
        "sample format (a WAV past 4 GiB comes back RF64), at `output_rate` "
        "(`native`: max of the input rate and the model's, 48 kHz for the published "
        "models; `input`: the input's) and `output_channels` (`input` or `mono`). The "
        "`done` event gives `files`, `pieces`, `model_name`, and `outputs`: per input "
        "its `frames`, `sample_rate`, `channels`, `format` and `subtype`.",
        example={
            "type": "rvc",
            "model": "sigma",
            "params": {
                "index_rate": 0.3,
                "protect_rate": 0.1,
                "n_semitones": -2,
                "f0_method": "rmvpe",
            },
            "inputs": {"c000.flac": BLOB},
        },
        notes=(
            "`index_rate`, `protect_rate` and `n_semitones` are required. "
            "`protect_rate` is inverted: lower protects more, 0.5 turns protection "
            "off.",
            "A model with no .index refuses `index_rate` above 0 "
            "(`model_has_no_index`).",
            "Long inputs are cut at quiet points into pieces of `piece_s` (default "
            "60, 10 to 600) with `overlap_s` each side (default 0.5, under half a "
            "piece) and joined with a `crossfade_s` fade (default 0.02, at most twice "
            "the overlap), so a 12-hour master can be sent whole.",
            "A stereo input gets one converted voice in both channels; it is not a "
            "per-channel conversion.",
            "If any input produces no output the job fails `rvc_output_missing`, "
            "naming them.",
            "Needs ffmpeg and ffprobe on the server (`ffmpeg_missing`).",
            "Send many files as one job: up to 96 pieces share one conversion process "
            "and one load of the voice. See Throughput.",
            INSTALLS_ON_SUBMIT,
        ),
    ),
    "denoise": JobDoc(
        summary="Separates audio into stems with a source-separation model: "
        "`vocals-roformer` splits vocals from the instrumental, "
        "`instrumental-roformer-becruily` and `instrumental-roformer-unwa-v1e` split the "
        "instrumental from the vocals (the instrumental is their target), "
        "`bleed-suppressor-roformer` cleans the voice left in an instrumental, and "
        "`denoise-roformer` splits dry speech from noise. `resemble-denoise` is not a "
        "separator: it is Resemble Enhance's denoiser stage, one mono FLAC of the "
        "speech with the noise taken out, on the GPU or the CPU.",
        model="A separator id: `vocals-roformer`, `instrumental-roformer-becruily`, "
        "`instrumental-roformer-unwa-v1e`, `bleed-suppressor-roformer`, "
        "`denoise-roformer` or `resemble-denoise` (GET /v1/catalog lists them and whether "
        "each is installed).",
        params=DenoiseParams,
        inputs="Exactly one audio file in any format ffmpeg decodes (WAV, FLAC, mp3, m4a, "
        "a video's sound...) at any rate. A WAV or FLAC at the separator's own rate "
        "(44100 Hz) goes to it as sent; anything else is decoded with the server's ffmpeg "
        "and resampled to 44100 Hz first. Another job's held artifact is an input as it "
        "is: `{\"artifact\": {\"job_id\", \"name\"}}`.",
        returns="Stems at the input's own sample rate and exactly its frame count, so "
        "they line up sample for sample with what was sent (a 48 kHz song comes back "
        "48 kHz). `stems: \"primary\"` (the default) returns only the primary stem; "
        "`stems: \"all\"` returns every stem, the primary first. The stems by separator, "
        "primary then the other: `vocals-roformer` `…_(vocals)_…` (the vocals) then "
        "`…_(other)_…` (the instrumental); `instrumental-roformer-becruily` "
        "`…_(Instrumental)_…` then `…_(Vocals)_…`; `instrumental-roformer-unwa-v1e` "
        "`…_(other)_…` (the instrumental) then `…_(vocals)_…`; "
        "`bleed-suppressor-roformer` `…_(Instrumental)_…` (cleaned) then `…_(Bleed)_…` "
        "(what it took out); `denoise-roformer` `…_(dry)_…` then `…_(other)_…`. `format` "
        "is every stem's container: `wav` (the default), `flac` or `mp3`, encoded as an "
        "audio job's are. The `done` event names `primary_stem`, says what it and the "
        "other stem are (`primary_is`, `secondary_is`), lists `stems`, and gives "
        "`format`, `sample_rate`, `frames`, `input` (codec, container, rate, frames, "
        "channels), `separated` (the rate and frames the separator worked at, whether the "
        "input was decoded and resampled, and that said in a sentence; `hop_s` the run "
        "used, `hop_s_default`, the model's `window_s`, and `windows_said`), "
        "`separate_seconds` and `load_seconds`. `resemble-denoise` returns one stem, "
        "`…_(denoised)_resemble-denoise.flac`: mono, 24-bit FLAC, at the input's own "
        "rate with exactly its frame count when `rate` is `\"input\"` (the default; a "
        "stereo input is averaged to mono, and the job fails `denoise_length_changed` "
        "rather than return another length), or at 44100 Hz with the model's own frame "
        "count when `rate` is `44100`. Its `done` event has the same `primary_stem`, "
        "`stems`, `sample_rate`, `frames`, `channels`, `format` (always `flac`), "
        "`input` and `load_seconds`, with `denoised` (`device` it ran on, `device_asked`, "
        "`rate`, the `model_rate` and `model_frames` before the rate was restored, "
        "whether it was `decoded` and `downmixed`, the answer's `peak` before clipping, "
        "and `said` in a sentence) and `separate_seconds` for the time in the model.",
        example={
            "type": "denoise",
            "model": "vocals-roformer",
            "params": {"stems": "all", "format": "mp3"},
            "inputs": {"song.flac": {"artifact": {"job_id": "<a held audio job>",
                                                  "name": "audio.flac"}}},
        },
        notes=(
            "The separator always works on lossless audio at its own rate; the one "
            "lossy encode (`format: \"mp3\"`) is of the finished stem. A resampled input "
            "has every stem resampled back to its rate and frames.",
            "Needs ffmpeg and ffprobe on the server (`ffmpeg_missing`); `crucible install "
            "rvc` places them.",
            "A stem the separator finds silent (a clean instrumental's vocals) comes back "
            "as digital silence, named in `separated.silent_stems`.",
            "A model not installed yet is installed on submit where the server allows "
            "it: the submit answers 409 `installing`; submit again when it is done.",
            "`vocals` means every voice in the track, singing included.",
            "A YuE2 instrumental: a separator checks it, it never fixes it. "
            "`vocals-roformer` reliably says whether a seed sang (its `(vocals)` stem is "
            "silent, in `separated.silent_stems`, when nothing was sung). A seed that sang "
            "is rendered again with another seed. Removing the voice with a separator does "
            "not fix the track: never keep a separator's instrumental stem in its place.",
            "`hop_s` trades time for quality: the separator runs on one window at a time "
            "(11 s; 8 s for `denoise-roformer` and `bleed-suppressor-roformer`), one every "
            "`hop_s` seconds, and averages where they overlap. The default (8) puts about "
            "1.4 windows over each sample of an 11 s model; 2 puts 5.5 and takes about 4x "
            "as long. From 0.5 to the separator's default; anything else is refused "
            "`denoise_hop_out_of_range`. It is the job's, so one loaded separator serves "
            "jobs at different hops with no reload.",
            "`bleed-suppressor-roformer` is a second pass: send it an instrumental another "
            "separator made (by reference to a held denoise job's stem) and keep its "
            "`(Instrumental)`.",
            "The instrumental separators and the bleed suppressor state no licence of "
            "their own; the mirror they are pinned from is MIT-tagged as a whole. Each "
            "manifest's `licence` says exactly that.",
            "The separator stays loaded between jobs; send a file whole rather than "
            "in chunks. See Throughput.",
            "`resemble-denoise` (Resemble Enhance's denoiser stage; its generative "
            "`enhance` stage is never run, it distorts a voice) takes `device` and `rate` "
            "and refuses `stems`, `hop_s` and any `format` but `flac` by name "
            "(`denoise_param_unsupported`); the separators refuse `rate` and `device: "
            "\"cpu\"` the same way. It works in mono at 44.1 kHz, takes any rate ffmpeg "
            "decodes, and resamples inside the job: `rate: \"input\"` (the default) "
            "answers at the input's rate and exactly its frame count, `rate: 44100` at "
            "the model's.",
            "`device: \"gpu\"` (the default) is CUDA on cuda-linux and MPS on mlx-darwin. "
            "There is no `auto` and no fallback: with the card busy the job waits in the "
            "queue like any GPU job, and never runs on the CPU. `device: \"cpu\"` runs in "
            "a worker of its own that cannot see the GPU, makes nothing resident, counts "
            "against no card budget and does not clear the card after it, so it runs "
            "beside a GPU job (the side lane, with no memory or utilization weighing) and "
            "while the GPU must stay idle. Beside a job the side lane does not take "
            "(an LLM, a voice) it still waits for the lane; only one job runs beside the "
            "lane's at a time.",
            "`resemble-denoise` shares the `rvc` env (`crucible install rvc`; an env built "
            "before CRU-79 needs it run again) and its weights are pulled with `crucible "
            "denoise pull resemble-denoise` (713 MB, MIT).",
        ),
    ),
    "unload-denoiser": _unload(
        "unload-denoiser", "separator", "denoise", "vocals-roformer"
    ),
    "image": JobDoc(
        summary="Makes one picture from a prompt (text-to-image), redraws an input "
        "picture (image-to-image), or regenerates the masked region of one "
        "(inpainting and outpainting).",
        model="An image model id (GET /v1/catalog): `qwen-image-2.1`, or "
        "`dreamshaper-xl-lightning` (CUDA, 8 GiB cards). Leave it out for the model this "
        "server registered for the verb, the biggest its card holds.",
        params=ImageParams,
        inputs="None for text-to-image. Exactly one PNG, JPEG or WebP with "
        "`image_strength`. With `mask`, exactly two: the image and the mask, `mask` "
        "naming the mask input; the mask is the image's exact size, white (128 and "
        "up) is regenerated.",
        returns="`image.png`, and with a mask also `generated.png` (the model's "
        "picture before the paste-back). The `done` event gives `image`, every "
        "effective parameter (seed included) plus timings and memory, and "
        "`resident` " + RESIDENT_AFTER_A_JOB + ".",
        example={
            "type": "image",
            "model": "qwen-image-2.1",
            "params": {
                "prompt": "An ordinary documentary photograph of a kitchen table with "
                "one red apple on it, natural window light. No text.",
                "width": 1280,
                "height": 720,
                "seed": 1,
                "steps": 40,
            },
        },
        notes=(
            "Width and height are 256 to 2048 and multiples of 16 (32 on cuda-linux, "
            "`image_size_not_supported`), at most 1,048,576 pixels "
            "(`image_too_large`). Left out (both), the model's native size.",
            "Steps, guidance and the negative prompt default to the model's "
            "(GET /v1/playground, each image page's `facts`). Guidance above 1.0 needs a "
            "negative prompt, sent or the model's default, and a negative prompt needs "
            "guidance above 1.0; `mask_blur` needs `mask`.",
            "`dreamshaper-xl-lightning` takes no input image or mask "
            "(`image_to_image_unsupported`, `inpaint_unsupported`).",
            "Inputs that do not match the mode are `invalid_inputs`; a mask of a "
            "different size is `mask_size_mismatch`, one with no white `mask_empty`.",
            "The seed reproduces a picture on the same backend only.",
            UNHELD_AFTER_THE_JOB,
            INSTALLS_ON_SUBMIT,
        ),
    ),
    "unload-image": _unload(
        "unload-image", "generator", "image or load-image", "qwen-image-2.1"
    ),
    "load-image": _load(
        "load-image",
        LoadImageParams,
        "image model",
        "An image model id (GET /v1/catalog): `qwen-image-2.1` or "
        "`dreamshaper-xl-lightning`; left out, the one this server registered.",
        "qwen-image-2.1",
    ),
    "audio": JobDoc(
        summary="Makes sound from words: sound effects and instrumental music with "
        "Stable Audio 3, songs with sung vocals (or instrumentals) with YuE2.",
        model="An audio model id (GET /v1/catalog): `stable-audio-3-small-sfx` (sound "
        "effects), `stable-audio-3-medium` (music), `yue2-3b` (songs).",
        params=AudioParams,
        inputs="None, except a YuE2 cover: exactly one input, the score `score` names "
        "(YuE2's two-voice ABC, uploaded or `{\"artifact\": {\"job_id\", \"name\"}}` of "
        "a held job). Any other input is `invalid_inputs`.",
        returns="`audio.flac` (24-bit, the default), `audio.wav` or `audio.mp3` (192 "
        "kbps), per `format`; a song adds `score.abc`, the score YuE2 rendered, and a "
        "cover `given-score.abc`, the score as it was sent. "
        "The `done` event gives `audio`, every effective parameter (seed included) "
        "plus timings and memory, and `resident` " + RESIDENT_AFTER_A_JOB + ".",
        example={
            "type": "audio",
            "model": "stable-audio-3-small-sfx",
            "params": {
                "prompt": "TrackType: SFX. A heavy oak door creaks open slowly in a "
                "stone hallway, close mic, dry",
                "duration_s": 4,
                "seed": 1,
            },
        },
        notes=(
            "Which params a model takes is its own: Stable Audio reads `prompt` and "
            "takes `duration_s` and `steps`; YuE2 reads `tags` and `lyrics` (sections "
            "like `[Verse]`, optional with `instrumental: true`) and takes `cfg`. "
            "Anything else is refused `audio_param_unsupported` with the list it "
            "does take; a missing one `audio_param_missing`.",
            "An instrumental sent without `lyrics` plans its score from words it never "
            "sings, so its melody has a sung song's bounded phrases: the client's "
            "`planning_lyrics`, or a set from YuE2's pool picked by the seed (set number "
            "seed mod the pool's size), so the same params and seed plan the same song. "
            "`audio.planning_lyrics` in the `done` event (and `settled.planning_lyrics` in "
            "a kept request) says which: `{source: pool|request, id, requested, lyrics}` "
            "(docs/AUDIO.md). `planning_set` names a pool set instead (its ids are the "
            "`planning_set` options in GET /v1/playground; an unknown one is "
            "`planning_set_unknown` with the ids).",
            "A cover renders a given score instead of planning one (docs/AUDIO.md "
            "\"Covers\"): `score` names the input, `instrumental: true` moves its Vocal "
            "melody to the instrument and sings nothing (no `lyrics`), and without it the "
            "melody is sung with `lyrics` the client wrote to the score's phrases. `chords` "
            "(`keep` or `strip`; null keeps them for an instrumental, strips them for a "
            "sung cover) decides cot `full` or `melody`. `planning_lyrics`, `planning_set` "
            "and a length range are refused beside a score (`audio_param_conflict`). A "
            "score the skill's parser refuses fails the job `score_invalid` before YuE2 "
            "loads; one longer than 360 s `score_too_long`; one past the 4096-token "
            "planning budget `score_too_many_tokens`. `audio.cover` records the kind, "
            "source (`upload` or `reference`), cot, chords, `score_tokens` and "
            "`score_seconds`.",
            "With `cfg` above 1 YuE2 composes against a negative branch: its stock one is "
            "its instruction and the score alone. `negative_tags` and `negative_lyrics` "
            "(YuE2, either alone) write it instead: the song's own request with those tags "
            "and lyrics in place of its own, the same score, cot and seed (the one not sent "
            "is empty). The words are the client's; Crucible composes none. Sent with cfg "
            "1, where no negative branch runs, they are refused `audio_param_conflict`. "
            "`audio.negative` is `{tags, lyrics}`, or null for the stock negative, and "
            "`audio.negative_prefix_tokens` that branch's length (null at cfg 1) "
            "(docs/AUDIO.md \"The negative branch\").",
            "`key`, `meter` and `bpm` (YuE2, any alone, a planned song only) fix the score's "
            "header before YuE2 plans the rest: its `K:` line (one of the 15 major and 15 "
            "minor keys ABC spells, e.g. `Em`, `F#m`, `Bb`, `D`; no modes), `M:` line (`n/d`, "
            "1 to 16 beats over 2, 4, 8 or 16) and `Q:1/4=` line (40 to 240). They are "
            "written into the one scoring pass as those lines begin, and YuE2 writes "
            "everything else - one pass, never a re-plan. Invalid syntax is "
            "`invalid_params`; beside `score` (a cover's score has its own header) "
            "`audio_param_conflict`. The client parses its own tags; Crucible reads no style "
            "text. `audio.header` is `{key, meter, bpm}` as fixed (null where not sent) with "
            "`score`: the `K:`, `M:` and `Q:` the rendered score states "
            "(docs/AUDIO.md \"Key, meter and tempo\").",
            "Past a model's ceiling: `audio_too_long` (120 s sfx, 380 s music), "
            "`audio_param_out_of_range`. A song's length follows its lyrics; "
            "`min_duration_s` and `max_duration_s` (YuE2, either alone, 30 to 360 s) are a "
            "length to aim at, never a guarantee: an instrumental planned from the pool has "
            "its set grown or cut by whole sections toward the range before its one score; "
            "any other song is made from its words as sent and the range only recorded. A "
            "song is always made in one pass and a range never fails it. Every YuE2 song's "
            "`done` event carries `audio.length` (`score_seconds`, its score's bars at its "
            "tempo; the range; `sized`; the structure; `in_range`) (docs/AUDIO.md "
            "\"Song length\").",
            "A host with `[audio] low_vram = true` in its config holds only half of YuE2 "
            "on the card at a time; Crucible turns it on by itself on a card too small "
            "to hold YuE2 whole (an 8 GiB card), and `audio.low_vram` in the `done` "
            "event says which ran (docs/AUDIO.md).",
            "A song's `done` event says how each token stage ended: `audio.decode_stages` "
            "gives `scoring` and `composing` their tokens, `cap`, `ended` (`eos`, or `cap` "
            "when the model never ended the stage), execution path, `low_vram` and "
            "tokens per second, and `audio.stages_at_cap` names the stages that ran to "
            "their cap (`[]` when none; null for Stable Audio). A stage at its cap still "
            "finishes the job and is never re-run (docs/AUDIO.md).",
            "The Stable Audio repos are gated: until the licence is accepted on "
            "Hugging Face and the server has a token, `409 model_gated` says what to "
            "do (docs/AUDIO.md).",
            UNHELD_AFTER_THE_JOB,
            INSTALLS_ON_SUBMIT,
        ),
    ),
    "unload-audio": _unload(
        "unload-audio", "audio generator", "audio or load-audio", "stable-audio-3-medium"
    ),
    "load-audio": _load(
        "load-audio",
        LoadAudioParams,
        "audio model",
        "An audio model id (GET /v1/catalog), e.g. `stable-audio-3-small-sfx`.",
        "stable-audio-3-small-sfx",
    ),
    "segment": JobDoc(
        summary="Makes a mask from a picture: the main subject by itself (`birefnet`, "
        "background removal), or the object under your points or inside your box "
        "(`sam2.1-hiera-large`).",
        model="A segment model id (GET /v1/catalog): `birefnet` or "
        "`sam2.1-hiera-large`.",
        params=SegmentParams,
        inputs="Exactly one PNG, JPEG or WebP of at most 40,000,000 pixels.",
        returns="`mask.png` (8-bit grey, 255 = selected; soft edges from birefnet, "
        "hard from SAM) and `cutout.png` (the input as RGBA with the mask as alpha), "
        "both at the input's size. The `done` event gives `segment` (effective "
        "parameters, `score`, `coverage`, timings, memory) and `resident` "
        + RESIDENT_AFTER_A_JOB + ".",
        example={
            "type": "segment",
            "model": "sam2.1-hiera-large",
            "params": {"points": [{"x": 412, "y": 300, "label": 1}]},
            "inputs": {"photo.jpg": BLOB},
        },
        notes=(
            "`birefnet` takes no params (`segment_param_unsupported`); "
            "`sam2.1-hiera-large` needs `points` (1 to 64, `label` 1 keeps, 0 leaves "
            "out), `box` `[x0, y0, x1, y1]`, or both (`segment_param_missing`).",
            "Coordinates are the input's stored pixels from the top-left; EXIF "
            "orientation is not applied. Outside the picture is "
            "`segment_prompt_outside_picture`.",
            UNHELD_AFTER_THE_JOB,
            INSTALLS_ON_SUBMIT,
        ),
    ),
    "unload-segment": _unload(
        "unload-segment", "segmenter", "segment or load-segment", "birefnet"
    ),
    "load-segment": _load(
        "load-segment",
        LoadSegmentParams,
        "segment model",
        "A segment model id (GET /v1/catalog): `birefnet` or `sam2.1-hiera-large`.",
        "birefnet",
    ),
    "video": JobDoc(
        summary="Makes a video clip with its own sound from a prompt (text-to-video), "
        "or brings a start picture to life (image-to-video), with LTX-2.5; on a Mac also "
        "makes the picture to a supplied soundtrack (audio-to-video), lips in sync, or "
        "(`ltx-2.3-dubit`) re-makes a reference video so its speaker says a new line (lip-dub).",
        model="A video model id (GET /v1/catalog): `ltx-2.5-distilled`, or `ltx-2.3-dubit` "
        "(lip-dub, the Mac only).",
        params=VideoParams,
        inputs="Told apart by their bytes, names free: at most one PNG, JPEG or WebP "
        "picture (the first frame, cropped to the clip's shape and resized) and at most "
        "one WAV, FLAC, MP3 or Ogg soundtrack (the clip's sound, held fixed while the "
        "picture is made to it; the Mac only). None for text-to-video. A lip-dub model "
        "takes exactly one MP4, MOV, WebM or Matroska reference video, with its sound.",
        returns="`video.mp4`: H.264 (yuv420p) with AAC stereo at 48 kHz, faststart. "
        "The `done` event gives `video`, every effective parameter (mode, size, "
        "`num_frames`, `fps`, `duration_s`, seed, …) plus timings and GPU-busy "
        "figures, `soundtrack` (what of a supplied soundtrack the clip used: `total_s`, "
        "`used_s`; null without one), and `resident` " + RESIDENT_AFTER_A_JOB + ".",
        example={
            "type": "video",
            "model": "ltx-2.5-distilled",
            "params": {
                "prompt": "A red fox trots through fresh snow at dawn, the camera "
                "tracking alongside at knee height; each step crunches.",
                "width": 1280,
                "height": 704,
                "duration_s": 5,
            },
        },
        notes=(
            "Send `width` and `height` together or neither (default 1280x704); "
            "`duration_s` or `num_frames`, not both. `num_frames` is 8k+1 "
            "(`video_frames_not_supported`).",
            "Every limit is refused by name before anything loads: "
            "`video_size_not_supported` (multiples of 32, 64 on a Mac; sides 256 to "
            "1280), `video_too_large`, `video_too_long`, and "
            "`video_param_unsupported` (`negative_prompt`, `steps` other than 8, "
            "`fps` other than 24 or 25). docs/VIDEO.md has the per-backend figures.",
            "With a soundtrack and no `duration_s` or `num_frames` the clip is as long as "
            "the soundtrack, rounded down to the frame grid; a shorter clip uses its first "
            "part. Refused by name: `audio_to_video_unsupported` (the PC's arm), "
            "`video_soundtrack_too_short` (a clip longer than its soundtrack), "
            "`video_param_unsupported` (`audio` false with a soundtrack), `invalid_inputs` "
            "(two pictures, two soundtracks, or anything else).",
            "Lip-dub (`ltx-2.3-dubit`): the clip is the reference's frame count rounded "
            "down to 8k+1 at its own frame rate, at most 193 frames; refused by name: "
            "`video_reference_too_long` (never cut), `video_reference_too_short`, "
            "`video_reference_no_audio`, `video_reference_no_video`, "
            "`video_param_unsupported` (`duration_s`, `num_frames`, `fps`, `audio` false), "
            "and `backend_unsupported` on the PC. `done.video.reference` and `lora` say what "
            "it kept and ran with.",
            "The model repo is gated: `409 model_gated` says how to accept the "
            "licence.",
            UNHELD_AFTER_THE_JOB,
            INSTALLS_ON_SUBMIT,
        ),
    ),
    "unload-video": _unload(
        "unload-video", "video generator", "video or load-video", "ltx-2.5-distilled"
    ),
    "load-video": _load(
        "load-video",
        LoadVideoParams,
        "video model",
        "A video model id (GET /v1/catalog): `ltx-2.5-distilled`.",
        "ltx-2.5-distilled",
    ),
    "score": JobDoc(
        summary="Transcribes a recorded song into a YuE2-native ABC score with "
        "SheetSage2: the melodies (and, with `keep_harmony`, the chords), YuE2's section "
        "labels, and the form YuE2 plays an instrumental cover from.",
        model="A score model id (GET /v1/catalog): `sheetsage2`.",
        params=ScoreParams,
        inputs="Exactly one recording in any format ffmpeg decodes (WAV, FLAC, MP3, "
        "M4A, OGG, a video's audio track), at most 360 s after `start_s` and "
        "`max_seconds` crop it.",
        returns="`score.abc` (the YuE2-native score, its Vocal voice singing), "
        "`instrumental.abc` (the same with the sung melody moved to the instrument "
        "voice; the form YuE2's validator passed), `sheetsage2.abc` (SheetSage2's score "
        "as it came out), `transcription.mid` (SheetSage2's playback MIDI) and "
        "`score.json` (the report). The `done` event gives `score`, the same report: "
        "SheetSage2's warnings, each window's tokens and whether it reached its "
        "5,120-token limit, every label decision, the checks, each score's nominal "
        "seconds, bars and characters, peak memory and seconds; and `resident` "
        + RESIDENT_AFTER_A_JOB + ".",
        example={
            "type": "score",
            "model": "sheetsage2",
            "params": {"keep_harmony": False},
            "inputs": {"song.mp3": BLOB},
        },
        notes=(
            "Refused by name before the model loads: `invalid_inputs` (not exactly one "
            "input), `audio_undecodable` (ffmpeg cannot read it), `audio_too_short` "
            "(less than SheetSage2's 1,025 samples, e.g. `start_s` past the end), "
            "`audio_too_long` (past 360 s, the longest song YuE2 composes; also "
            "`max_seconds` above it). Needs ffmpeg on the server (`ffmpeg_missing`).",
            "SheetSage2's section labels (`silence`, `post-chorus`, `rap`, `solo`, ...) "
            "are mapped onto YuE2's eight and repeats merged; every decision is in "
            "`score.yue2_native.labels`. A score that cannot be made native fails "
            "`score_label_unknown` or `score_not_yue2_native`, and one SheetSage2 could "
            "not write fails `score_not_transcribed`; `sheetsage2.abc` (when there is "
            "one) and `score.json` stay with the failed job.",
            "Loading it takes whatever is resident off the card, a YuE2 included.",
            "SheetSage2 and its encoder are CC BY-NC 4.0: non-commercial use only "
            "(docs/SCORE.md).",
            UNHELD_AFTER_THE_JOB,
            INSTALLS_ON_SUBMIT,
        ),
    ),
    "unload-score": _unload(
        "unload-score", "score transcriber", "score or load-score", "sheetsage2"
    ),
    "load-score": _load(
        "load-score",
        LoadScoreParams,
        "score model",
        "A score model id (GET /v1/catalog): `sheetsage2`.",
        "sheetsage2",
    ),
}


__all__ = ["JOB_DOCS", "JobDoc"]

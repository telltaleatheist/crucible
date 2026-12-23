"""Drama3Engine - Fish Audio Drama 3 behind the same seam as Higgs v3 (CRU-54).

Registry id `drama3`. A SUBCLASS of `HiggsV3Engine` because everything above
`render_audio_measured` is not Higgs's but the worker's: the truncation ladder and
its pace band (`render_many`, `GuardPlan`), the batch-stream contract, the take
lanes, the per-item sampling rungs and the file sink. Only what sits below the seam
changes, and that is this module and `served.py`:

  backend     audio.cpp's `audiocpp_server` (served.AudiocppServedBackend), started
              on the voice's GGUF, one session, width 1. No HIGGS_* variable is read.
  rate        44.1 kHz, Fish's DAC at ~21.5 frames per second.
  voice       a reference clip with its transcript (zero-shot, `clips`), or a
              fine-tune's own GGUF (`checkpoint`, no reference).
  sampling    temperature / top_p / top_k, audio.cpp's defaults unless the voice or
              a rung says otherwise. No repetition penalty: Drama 3's own
              repetition-aware resampling (RAS) is compiled into the server.

BACKEND-NEUTRAL ABOVE `server`. The PC will run a leaner torch engine for Drama 3
(the finetuning session is building it); that is a second backend class with the
same `speak(request, text_chunk_size=)`, chosen in `__init__`, and nothing above it
changes.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional

from ..higgs import truncation
from . import length_guard
from ..higgs.codec import FrameMeasure
from ..higgs.v3_engine import HiggsV3Budget, HiggsV3Engine
from ..log import log
from ..protocol import BackendSpec, ClipsVoice, DefaultVoice, EdgeFade, SpeechRequest, StopPolicy
from . import served
from .history import (
    ANCHOR,
    ANCHOR_LAYOUTS,
    ANCHOR_PREVIOUS,
    ANCHOR_RECENT,
    LANE_SCOPES,
    plan_book_lanes,
    plan_gap_lanes,
    MIN_LANE_CHUNKS,
    ChapterHistory,
    chapter_runs,
    plan_lanes,
)

ENGINE_ID = 'drama3'


def _brackets_to_parens(text: str) -> str:
    """Square brackets to parentheses (Drama 3 takes `[...]` as a direction)."""
    return text.replace('[', '(').replace(']', ')')

BACKEND_NAME = 'audiocpp'
#: CRU-60: mlx-audio's fish_drama3 model in this process, several lines per step.
MLX_BACKEND = 'mlx'
#: CRU-56: sglang-omni 0.2.0 on a CUDA card (the PC), several requests in flight.
SGL_BACKEND = 'sglang'
BACKENDS = (BACKEND_NAME, MLX_BACKEND, SGL_BACKEND)
#: Which backend a worker runs: unset is audio.cpp, exactly as before.
BACKEND_ENV = 'DRAMA3_BACKEND'


def backend_choice() -> str:
    value = (os.environ.get(BACKEND_ENV) or '').strip() or BACKEND_NAME
    if value not in BACKENDS:
        raise ValueError(f'{BACKEND_ENV}={value!r} is not one of {BACKENDS}.')
    return value


class Drama3Defaults:
    """Every Drama 3 number, and where it came from."""

    ENGINE_ID = ENGINE_ID
    SAMPLE_RATE = served.SAMPLE_RATE
    FRAMES_PER_SECOND = served.FRAMES_PER_SECOND
    #: The packer's chunk when a voice states none. 300 is what Higgs's delivered render
    #: used; Drama 3's own safe length is still to be measured.
    MAX_CHARS = 300
    #: Higgs's measured band, carried as the starting band (the ladder re-centres on the
    #: book's own pace). Drama 3 read 133 chars in 8.03 s on the Mac (16.6 chars/s,
    #: CRU-52), inside it.
    MAX_CHARS_PER_SEC = 20.0
    MIN_CHARS_PER_SEC = 14.5
    #: Higgs's windows, declared: narratorengines.NARRATOR_ENGINE_EDGES['drama3'] holds the
    #: same pair. Unmeasured on Fish's codec.
    EDGE_FADE = EdgeFade(10.0, 25.0)
    MAX_REFERENCE_SECONDS = 30.0
    #: audio.cpp's own sampling for fish_drama3 (model_specs/fish_drama3.json, v0.9.7).
    SAMPLING = {'temperature': 1.0, 'top_p': 0.9, 'top_k': 4097}
    CONTEXT_TOKENS = served.DEFAULT_CONTEXT_LENGTH
    READY_TIMEOUT_SECONDS = served.READY_TIMEOUT_SECONDS
    #: Frames kept free of the context for the text and the prompt scaffold, beyond the
    #: reference's own frames.
    CONTEXT_MARGIN_FRAMES = 64


def reference_frames(voice) -> int:
    """The context a reference clip takes, in acoustic frames (0 with no reference)."""
    if not isinstance(voice, ClipsVoice):
        return 0
    seconds = 0.0
    for clip in voice.clips:
        if clip.seconds is None:
            raise ValueError(
                f"Drama 3 voice '{voice.name}': clip {clip.path} states no duration, and "
                'its context cost cannot be counted without one.')
        seconds += float(clip.seconds)
    return int(math.ceil(seconds * served.FRAMES_PER_SECOND))


@dataclass
class Drama3Config:
    """What one Drama3Engine is built from. Shaped like `HiggsV3Config` where the shared
    driver reads it (`voice`, `seed`, the band, `max_chars`, the sampling calls,
    `cap_frames`), and nothing else."""

    voice: object
    gguf_path: str
    sampling: Optional[dict] = None
    seed: Optional[int] = 1234
    sentences_dir: Optional[str] = None
    process_dir: Optional[str] = None
    audio_format: str = 'flac'
    max_chars: int = Drama3Defaults.MAX_CHARS
    max_chars_per_sec: float = Drama3Defaults.MAX_CHARS_PER_SEC
    min_chars_per_sec: float = Drama3Defaults.MIN_CHARS_PER_SEC
    context_tokens: int = Drama3Defaults.CONTEXT_TOKENS
    ready_timeout: float = Drama3Defaults.READY_TIMEOUT_SECONDS
    stack: str = BACKEND_NAME
    checkpoint_dir: Optional[str] = None
    #: 'audiocpp' (the default) or 'mlx' (CRU-60: in-process MLX, batched).
    backend: str = BACKEND_NAME
    #: The mlx-audio fish_drama3 directory, and a fused fine-tune's overlay (mlx only).
    mlx_dir: Optional[str] = None
    overlay_dir: Optional[str] = None
    #: The sglang model directory (sglang only): the int4 base, or a fine-tune's overlay dir.
    sgl_model_dir: Optional[str] = None
    #: A LoRA adapter directory (see `lora`) applied at runtime over the base: mlx_dir's
    #: weights on MLX, sgl_model_dir's on sglang. The opt-in alternative to a fused voice.
    lora_dir: Optional[str] = None
    #: `[voice] pace_guard` (CRU-62): 'retake' (the shared ladder, as before) or 'log' (one
    #: take per chunk at the voice's own sampling, pace logged only).
    pace_guard: str = 'retake'
    #: `[voice] pause_cap_s` (CRU-63): the longest interior pause the render door keeps;
    #: None (the default) trims nothing - no Higgs protection runs on Drama 3 unasked.
    pause_cap_s: Optional[float] = None
    #: CRU-74: a take with an interior pause longer than this many seconds is rendered again
    #: (a new seed, then a cooler temperature) and the best take kept. None or 0 is off.
    stall_guard_s: Optional[float] = 3.0

    def __post_init__(self):
        if not isinstance(self.voice, (ClipsVoice, DefaultVoice)):
            raise ValueError(
                'Drama3Config(voice=...) takes a ClipsVoice (a reference clip with its '
                f'transcript) or a DefaultVoice (a fine-tune); got {type(self.voice).__name__}.')
        if not (self.voice.name or '').strip():
            raise ValueError('Drama3Config needs a NAMED voice.')
        if isinstance(self.voice, ClipsVoice):
            if len(self.voice.clips) != 1:
                raise ValueError(
                    f"Drama 3 voice '{self.voice.name}' carries {len(self.voice.clips)} "
                    'reference clips; this engine conditions on one.')
            total = sum(float(c.seconds or 0) for c in self.voice.clips)
            if total > Drama3Defaults.MAX_REFERENCE_SECONDS:
                raise ValueError(
                    f"Drama 3 voice '{self.voice.name}': {total:.1f} s of reference is over "
                    f'the {Drama3Defaults.MAX_REFERENCE_SECONDS:.0f} s this engine takes.')
        if self.backend not in BACKENDS:
            raise ValueError(f'Drama 3 backend {self.backend!r} is not one of {BACKENDS}.')
        if self.lora_dir:
            if self.backend not in (MLX_BACKEND, SGL_BACKEND):
                raise ValueError(
                    f"Drama 3 voice '{self.voice.name}' is a LoRA adapter voice, and the "
                    f'{self.backend} backend cannot apply one: only MLX and sglang do.')
            if self.overlay_dir:
                raise ValueError(
                    f"Drama 3 voice '{self.voice.name}' names a fused overlay and a LoRA "
                    'adapter; a voice is one or the other.')
            if not os.path.isfile(os.path.join(self.lora_dir, 'adapter.json')):
                raise ValueError(
                    f"Drama 3 voice '{self.voice.name}': no LoRA adapter (adapter.json) in "
                    f'{self.lora_dir}.')
        if self.backend == SGL_BACKEND:
            if not self.sgl_model_dir or not os.path.isfile(
                    os.path.join(self.sgl_model_dir, 'config.json')):
                raise ValueError(
                    f"Drama 3 voice '{self.voice.name}': no sglang model directory at "
                    f'{self.sgl_model_dir!r}.')
        elif self.backend == MLX_BACKEND:
            if not self.mlx_dir or not os.path.isfile(os.path.join(self.mlx_dir, 'config.json')):
                raise ValueError(
                    f"Drama 3 voice '{self.voice.name}': no mlx-audio weights at "
                    f'{self.mlx_dir!r} (the MLX backend needs a fish_drama3 directory).')
            if self.overlay_dir and not os.path.isdir(self.overlay_dir):
                raise ValueError(
                    f"Drama 3 voice '{self.voice.name}': no fine-tune overlay at {self.overlay_dir}.")
        elif not os.path.isfile(self.gguf_path):
            raise ValueError(f"Drama 3 voice '{self.voice.name}': no GGUF at {self.gguf_path}.")

    @property
    def model_dir(self):
        if self.backend == MLX_BACKEND:
            return self.mlx_dir
        if self.backend == SGL_BACKEND:
            return self.sgl_model_dir
        return os.path.dirname(self.gguf_path)

    def applied_sampling(self) -> dict:
        resolved = dict(Drama3Defaults.SAMPLING)
        resolved.update(self.sampling or {})
        return resolved

    def served_sampling(self) -> dict:
        """Always the full triple: audio.cpp would otherwise apply its own defaults, and a
        rung laid over a partial dict must not leave a lever to the server's choice."""
        return self.applied_sampling()

    def want_frames(self, text: str) -> int:
        """The frames a chunk may generate: twice the slowest-band duration plus 6 s."""
        expected = len(text) / float(self.min_chars_per_sec)
        return int(math.ceil((2.0 * expected + 6.0) * served.FRAMES_PER_SECOND))

    def context_needed(self, text: str, history: tuple = (0, 0)) -> int:
        """The context one chunk needs (CRU-63): the reference, the history's audio frames
        and text, the chunk's text, the frames it may generate, and a margin."""
        history_frames, history_chars = history
        return (reference_frames(self.voice) + int(history_frames) + int(history_chars)
                + len(text) + self.want_frames(text) + Drama3Defaults.CONTEXT_MARGIN_FRAMES)

    def cap_frames(self, text: str, history: tuple = (0, 0)) -> int:
        """`max_tokens` for one chunk: twice the slowest-band duration plus 6 s, inside
        what the context leaves after the reference and any render history (CRU-62:
        `history` is the (audio frames, text characters) the earlier takes add). Refused
        by name when the context leaves less than 1.2x the expected speech."""
        expected = len(text) / float(self.min_chars_per_sec)
        want = self.want_frames(text)
        history_frames, history_chars = history
        room = (int(self.context_tokens) - reference_frames(self.voice)
                - int(history_frames) - int(history_chars)
                - len(text) - Drama3Defaults.CONTEXT_MARGIN_FRAMES)
        floor = int(math.ceil(1.2 * expected * served.FRAMES_PER_SECOND))
        if room < floor:
            raise ValueError(
                f'Drama 3: a {len(text)}-character chunk needs about {floor} frames and the '
                f'{self.context_tokens}-frame context leaves {room} after the reference'
                + (f' and {history_frames} frames of history' if history_frames else '')
                + '. Shorten the chunk or the reference, or raise [tts.drama3] '
                'context_length.')
        return max(1, min(want, room))


def drama3_stop_policy(config: Drama3Config) -> StopPolicy:
    return StopPolicy(
        max_new_tokens=config.cap_frames('x' * int(config.max_chars)),
        eos_reliable=True,
        resplit_on_cap=False,
        max_chars_per_sec=float(config.max_chars_per_sec),
        min_chars_per_sec=float(config.min_chars_per_sec),
        levers={k: float(v) for k, v in config.applied_sampling().items()},
        coverage_check='asr',
    )


def _index_runs(rows):
    """How many contiguous runs of chunk indices `rows` holds (a resume sends gaps)."""
    ordered = sorted(int(index) for index, _ in rows)
    return [n for n, index in enumerate(ordered) if n == 0 or index != ordered[n - 1] + 1]


class Drama3Engine(HiggsV3Engine):
    """One audiocpp_server, owned, behind the Higgs v3 render surface."""

    ENGINE_ID = ENGINE_ID
    SAMPLE_RATE = Drama3Defaults.SAMPLE_RATE
    pads = False
    edge_fade = Drama3Defaults.EDGE_FADE
    SUPPORTS_BATCH = True
    CONTINUOUS_BATCH = True
    BATCH_SIZE = 1
    #: The worker's warmup batch widths (serve/worker.py `_warmup`): none, one session.
    WARMUP_WIDTHS = ()
    ITEM_SAMPLING_LEVERS = ('temperature', 'topP', 'topK')

    def __init__(self, config: Drama3Config):  # noqa: D401 - replaces Higgs's on purpose
        if not isinstance(config, Drama3Config):
            raise ValueError(f'Drama3Engine(config) takes a Drama3Config; got {type(config).__name__}.')
        self.config = config
        self.backend = config.backend
        self.voice_ref = config.voice
        self.voice = config.voice.name
        self._budget = HiggsV3Budget(config)
        self.params = {'samplerate': self.SAMPLE_RATE}
        self.BATCH_SIZE = 1
        self.batch_pool_size = 2
        if config.backend == MLX_BACKEND:
            # CRU-60: one in-process MLX batch. The shared render pool keeps BATCH_SIZE
            # requests in flight, and every one becomes a row of the running batch.
            from . import mlx_served
            width = mlx_served.batch_width()
            self.BATCH_SIZE = width
            self.batch_pool_size = 2 * width
            self.server = mlx_served.MlxBatchedBackend(
                model_dir=config.mlx_dir, width=width, overlay_dir=config.overlay_dir,
                adapter_dir=config.lora_dir)
            self.load_engine()
            return
        if config.backend == SGL_BACKEND:
            # CRU-56: one sgl-omni server; the render pool keeps `width` requests in
            # flight and the server batches them.
            from . import sgl_served
            width = sgl_served.width()
            self.BATCH_SIZE = width
            self.batch_pool_size = 2 * width
            port = (os.environ.get(sgl_served.PORT_ENV) or '').strip()
            if not port:
                raise ValueError(
                    f'{sgl_served.PORT_ENV} is not set: Crucible picks a free port for the '
                    'server (crucible/engines/narrator.py) and there is no default.')
            fraction = (os.environ.get(sgl_served.FRACTION_ENV) or '').strip()
            self.server = sgl_served.SglServedBackend(
                env_prefix=(os.environ.get(sgl_served.ENV_PREFIX_ENV) or '').strip(),
                model_dir=config.sgl_model_dir, port=int(port),
                codec_dir=(os.environ.get(sgl_served.CODEC_ENV) or '').strip() or None,
                width=width, fraction=float(fraction) if fraction else None,
                lora_dir=config.lora_dir,
                server_log=(os.path.join(config.process_dir, sgl_served.SERVER_LOG_NAME)
                            if config.process_dir
                            else (os.environ.get(sgl_served.SERVER_LOG_ENV) or '').strip()
                            or None))
            self.load_engine()
            return
        server =(os.environ.get(served.SERVER_ENV) or '').strip()
        port = (os.environ.get(served.PORT_ENV) or '').strip()
        if not port:
            raise ValueError(
                f'{served.PORT_ENV} is not set: Crucible picks a free port for the server '
                '(crucible/engines/narrator.py) and there is no default.')
        self.server = served.AudiocppServedBackend(
            server=server, model_path=config.gguf_path, port=int(port),
            server_log=(os.path.join(config.process_dir, served.SERVER_LOG_NAME)
                        if config.process_dir
                        else (os.environ.get(served.SERVER_LOG_ENV) or '').strip() or None),
            cache_dir=(os.environ.get(served.CACHE_DIR_ENV) or '').strip() or None)
        self.load_engine()

    def load_engine(self):
        self.server.start()
        try:
            if not self.server.wait_ready(self.config.ready_timeout):
                raise served.Drama3ServerError(
                    f'Drama 3 ({self.backend}) at {self.server.base_url or "this process"} '
                    'did not answer '
                    f'{served.HEALTH_PATH} within {self.config.ready_timeout:.0f}s; its log '
                    f'is {self.server.server_log}')
        except BaseException:
            self.server.stop()
            raise
        return self.server

    @classmethod
    def detect_backend(cls) -> str:
        return backend_choice()

    @classmethod
    def resolve_load_voice(cls, voice, model_dir=None, adapter_dir=None, base_dir=None) -> str:
        if model_dir or base_dir or adapter_dir:
            raise ValueError(
                'Drama 3 load carried modelDir/baseDir/adapterDir; a Drama 3 voice names its '
                'GGUF in the NARRATOR_HIGGS_VOICES document.')
        name = (voice or '').strip()
        if not name:
            raise ValueError('Drama 3 load has no voice name.')
        drama3_config_from_worker_kwargs(voice=name, check_only=True)
        return name

    def backend_spec(self) -> BackendSpec:
        return self.server.spec

    def codec(self):
        raise NotImplementedError('Drama 3 decodes server-side; there is no codec here.')

    def stop_policy(self, voice=None) -> StopPolicy:
        if voice is not None and voice != self.voice:
            raise ValueError(f"Drama3Engine.stop_policy({voice!r}): this engine serves '{self.voice}'.")
        return drama3_stop_policy(self.config)

    def set_voice(self, voice: str, adapter_dir: str = None):
        """The same voice is a no-op. Another ADAPTER voice on the same base, backend and
        engine is swapped in place (`swap_to`: the base stays loaded) and answered with the
        swap's facts; anything else is refused by name, and the caller reloads.

        The worker's request loop runs one action at a time, so this runs between requests:
        every generate before it has answered."""
        want = (voice or '').strip()
        if want == self.voice and not adapter_dir:
            return None
        return self.swap_to(want)

    def swap_refusal_for(self, new: 'Drama3Config') -> Optional[str]:
        """Why `new` (another voice's config) cannot take this engine's place without a
        reload, or None: both are adapter voices on one backend over one base."""
        old = self.config
        server = self.server
        if not old.lora_dir or not new.lora_dir:
            return 'a fused or base voice is a different set of weights'
        if not callable(getattr(server, 'swap_adapter', None)) or not getattr(
                server, 'swappable', False):
            return f'the {old.backend} backend is not running an adapter it can swap'
        if new.backend != old.backend:
            return f'it runs on {new.backend}, this engine on {old.backend}'
        if new.overlay_dir or old.overlay_dir:
            return 'a voice with an overlay is a different set of weights'
        if (new.mlx_dir, new.sgl_model_dir) != (old.mlx_dir, old.sgl_model_dir):
            return 'it runs over another base directory'
        return None

    def swap_to(self, want: str) -> dict:
        """Swap the loaded adapter for voice `want`'s, over the same loaded base (CRU-72)."""
        import time as _time
        started = _time.perf_counter()
        try:
            new = drama3_config_from_worker_kwargs(voice=want)
        except Exception as exc:
            raise ValueError(f"Drama3Engine cannot switch to '{want}': {exc}") from None
        why = self.swap_refusal_for(new)
        if why is not None:
            raise ValueError(
                f"Drama3Engine cannot switch voice in place: this engine serves "
                f"'{self.voice}', and '{want}' needs a new one ({why}).")
        from .lora import SwapFatal, SwapRefused
        try:
            facts = self.server.swap_adapter(new.lora_dir)
        except SwapRefused as exc:
            raise ValueError(
                f"Drama3Engine cannot switch voice in place: swap refused for '{want}' "
                f"(nothing changed): {exc}") from None
        except SwapFatal as exc:
            raise served.Drama3ServerError(
                f"swap_fatal: the adapter swap to '{want}' failed after weights were replaced "
                f"({exc}); this engine must be restarted") from None
        # The new voice's own config, with what this engine has grown to.
        new.context_tokens = max(int(new.context_tokens), int(self.config.context_tokens))
        previous = self.voice
        self.config = new
        self.voice_ref = new.voice
        self.voice = new.voice.name
        self._budget = HiggsV3Budget(new)
        self._pace = None
        self._spoken_pace = None
        self._history = None
        seconds = _time.perf_counter() - started
        log(f"[DRAMA3] voice '{previous}' -> '{want}' by adapter swap in {seconds:.2f} s "
            f"(server {facts.get('seconds', '?')} s)", flush=True)
        return {**facts, 'from': previous, 'to': want, 'total_seconds': round(seconds, 3)}

    def _apply_voice_caps(self, voice: str, caps: dict) -> None:
        if caps:
            raise ValueError(f'Drama 3 load for {voice!r} carried caps={sorted(caps)}; it takes none.')

    def _clean_sentence_for_tts(self, sentence: str) -> str:
        """The shared SML strip, then any square brackets left become parentheses.

        Drama 3 reads `[...]` as a stage direction (Fish's inline tags), so an
        editorial "[the]" would be acted on or skipped instead of read. Owen,
        2026-12-10: "we can probably trade out square brackets for parentheses if
        they ever appear in a book". Narrator's own markers ([break], [heading],
        [pause:X] ...) are already gone by then; only leftover brackets change."""
        return _brackets_to_parens(super()._clean_sentence_for_tts(sentence))

    def render_audio_measured(self, text: str, seed=None, index: int = 0,
                              sampling=None, take: int = 0):
        clean = self._clean_sentence_for_tts(text)
        if not clean:
            raise ValueError(
                'Drama3Engine.render_audio(): the chunk has no text once its markers are '
                f'stripped ({(text or "").strip()!r}).')
        history = getattr(self, '_history', None)
        chapter = history.chapter_of(index) if history is not None else None
        lane = history.lane_of(index) if history is not None else None
        fixed = False
        if history is not None and history.mode == ANCHOR_RECENT:
            takes, used, fixed = self._fit_recent(history, chapter, lane, clean, index)
        else:
            takes = history.takes_for(chapter, lane) if history is not None else []
            used = (history.frames_for(chapter, served.FRAMES_PER_SECOND, lane) if takes
                    else (0, 0))
        # CRU-63: the context is sized to the chunk, never a refusal. The configured
        # context is a floor: MLX has no fixed context, and an audio.cpp server that was
        # started smaller is restarted larger (served.ensure_context) before this request.
        # Memory is the only limit (the Mac's free-memory guard). CRU-88: anchor+recent on a
        # fixed-context backend (sglang, Owen: locked at [tts.drama3] context_length) trims
        # its recent takes to fit instead, and never restarts the server larger.
        needed = self.config.context_needed(clean, used)
        grow = getattr(self.server, 'ensure_context', None)
        if callable(grow) and not fixed:
            self.config.context_tokens = max(int(self.config.context_tokens), int(grow(needed)))
        cap = self.config.cap_frames(clean, used)
        # sglang-omni refuses max_new_tokens over its own limit (2048) with a 400, which
        # failed every chunk of a number-dense book index (2026-12-19, job da955d70: the
        # spelled-out page numbers asked 2170-3670). The cap is headroom (twice the slowest
        # pace + 6 s), so the server's limit is the ceiling.
        server_max = getattr(self.server, 'MAX_NEW_TOKENS', None)
        if server_max and cap > int(server_max):
            log(f'[DRAMA3] chunk {index}: frame cap {cap} is over the server\'s '
                f'{int(server_max)}; asking {int(server_max)}.')
            cap = int(server_max)
        request = SpeechRequest(
            text=clean, voice=self.voice_ref, max_new_tokens=cap,
            seed=self._request_seed(seed, index, take),
            sampling=self._sampling_for(sampling))
        hook = getattr(self, '_codes_hooks', {}).get(int(index))
        # history_anchor: MLX reuses the prefix through the first turn, which in these modes
        # is the same for every chunk of a run (anchor+recent's: the first real anchor).
        history_kwargs = ({'previous_takes': takes,
                           'history_anchor': history.mode in ('anchor+previous', ANCHOR)
                           or (history.mode == ANCHOR_RECENT and history.anchor_count() > 0)}
                          if takes else {})
        references = history.reference_count if takes else 0
        if references:
            # anchor_layout `references`: the first `references` takes (the real anchors) go
            # in the system block, the rest stay turns. The system block is the reused prefix
            # then (MLX), so no turn is an anchor turn.
            history_kwargs.update(reference_count=references, history_anchor=False)
        if getattr(self, '_truncation', None) is None:
            audio, _rate = self._speak(request, index, hook, text_chunk_size=len(clean) + 1,
                                       **history_kwargs)
            limit = None
        else:
            audio, limit = self._truncation_guarded(request, clean, index, seed, take,
                                                    history_kwargs, hook)
        audio = self._stall_guarded(audio, request, clean, index, seed, take,
                                    history_kwargs, hook is not None, limit)
        frames = len(audio) // served.SAMPLES_PER_FRAME
        return audio, FrameMeasure(frames=frames, cap=cap, capped=frames + 2 >= cap,
                                   counted=False)

    def _fit_recent(self, history, chapter, lane, clean, index):
        """CRU-88: anchor+recent's takes for one chunk: every anchor, then the run's recent
        takes, newest kept. Where the backend's context is fixed (`FIXED_CONTEXT`: sglang),
        the OLDEST recent takes are dropped until the anchors, the recent takes, the chunk's
        text and the frames it may generate fit (`context_needed`, the same count every
        chunk is sized by); the anchors are never dropped, and count the same whether they go
        in as turns or as system-block references (anchor_layout). Elsewhere (MLX; audio.cpp grows)
        every kept take goes. Returns (takes, (frames, chars), fixed)."""
        fps = served.FRAMES_PER_SECOND
        kept = history.recent_kept(chapter, lane)
        fixed = bool(getattr(self.server, 'FIXED_CONTEXT', False))
        count = kept
        limit = int(self.config.context_tokens)
        if fixed:
            while count > 0 and self.config.context_needed(
                    clean, history.frames_for(chapter, fps, lane, recent=count)) > limit:
                count -= 1
        used = history.frames_for(chapter, fps, lane, recent=count)
        if fixed and count == 0:
            need = self.config.context_needed(clean, used)
            if need > limit:
                # The anchors alone leave the chunk short of its full frame allowance:
                # cap_frames still renders it inside what is left, or refuses it by name.
                try:
                    self.config.cap_frames(clean, used)
                except ValueError:
                    raise ValueError(
                        f'Drama 3 anchor+recent: chunk {index} cannot fit. Its '
                        f'{history.anchor_count()} anchor(s) take {used[0]} frames and '
                        f'{used[1]} characters, the chunk is {len(clean)} characters and may '
                        f'generate {self.config.want_frames(clean)} frames, and the voice '
                        f'reference {reference_frames(self.voice)}: {need} rows in all, over '
                        f'the fixed {limit}-row context ([tts.drama3] context_length). Feed '
                        'fewer anchors (the `anchors` option), store shorter anchor clips, '
                        'or shorten the chunks.') from None
                log(f'[DRAMA3] anchor+recent: chunk {index}: the anchors alone leave less '
                    f'than its full frame allowance ({need} > {limit} rows); its frame cap is '
                    'cut to fit', flush=True)
        history.note_use(index, kept, count)
        asked = 'max' if history.recent is None else history.recent
        log(f'[DRAMA3] anchor+recent: chunk {index}: {history.anchor_count()} anchor(s) '
            + ('as references ' if history.reference_count else '') + '+ '
            f'{count} of {kept} recent take(s) (history_chunks {asked})'
            + (f', {kept - count} dropped to fit {limit} rows' if count < kept else ''),
            flush=True)
        return history.takes_for(chapter, lane, recent=count), used, fixed

    def history_report(self):
        """CRU-88: the batch's anchor+recent summary for `batch_done` (None otherwise)."""
        history = getattr(self, '_history', None)
        return history.report() if history is not None else None

    def _longest_interior_pause(self, audio) -> float:
        """Seconds of the longest silent run with speech on both sides (the lead and tail
        silence are not counted): pause_cap's own detector."""
        from ...serve.pause_cap import interior_pauses
        runs = interior_pauses(audio, int(self.SAMPLE_RATE))
        return max((e - s for s, e in runs), default=0) / float(self.SAMPLE_RATE)

    def _truncation_guarded(self, request, clean, index, seed, take, history_kwargs, hook):
        """CRU-100: the chunk's take, rendered again while it is too short for its text
        (length_guard), up to RETAKES times: new seeds, then the same sampling at no more
        than temperature 0.8. The first take long enough wins; if none is, the longest, and
        the job's result names the chunk. Returns (audio, the pace limit it was held to).

        A lane's codes hook is held back from a take that is too short, so the next chunk is
        never prompted with a truncated one; with none long enough it never fires, and the
        lane settles on the audio kept."""
        pace = getattr(self, '_spoken_pace', None)
        if pace is None:
            pace = self._spoken_pace = length_guard.SpokenPace()
        history = getattr(self, '_history', None)
        usual, limit = pace.limit(history.anchor_pace() if history is not None else None)
        chars, rate = len(clean), float(self.SAMPLE_RATE)
        handed_on = []

        def on_codes(codes):
            seconds = len(codes[0]) / served.FRAMES_PER_SECOND if len(codes) else 0.0
            if not handed_on and not length_guard.too_short(chars, seconds, limit):
                handed_on.append(True)
                hook(codes)

        passed = None if hook is None else on_codes
        best, first, tries = None, None, 0
        for n in range(length_guard.RETAKES + 1):
            asked = request
            if n:
                sampling = dict(request.sampling or {})
                if n == length_guard.RETAKES:
                    sampling['temperature'] = min(
                        float(sampling.get('temperature', STALL_COOL_TEMPERATURE)),
                        STALL_COOL_TEMPERATURE)
                asked = SpeechRequest(
                    text=request.text, voice=request.voice,
                    max_new_tokens=request.max_new_tokens,
                    seed=self._request_seed(
                        seed, index,
                        TRUNCATION_TAKE_BASE + length_guard.RETAKES * take + n - 1),
                    sampling=sampling)
            audio, _rate = self._speak(asked, index, passed, text_chunk_size=chars + 1,
                                       **history_kwargs)
            tries = n
            seconds = len(audio) / rate
            if n == 0:
                first = seconds
            if best is None or len(audio) > len(best):
                best = audio
            if handed_on or not length_guard.too_short(chars, seconds, limit):
                best = audio
                break
            log(f'[DRAMA3] truncation guard: chunk {index}: {seconds:.2f} s for {chars} '
                f'characters ({chars / max(seconds, 0.01):.1f} chars/s, over {limit:.1f}); '
                + (f'retake {n + 1}' if n < length_guard.RETAKES else 'kept the longest take, '
                   'still short'), flush=True)
        kept = len(best) / rate
        if tries:
            self._truncation.append({
                'index': int(index), 'chars': chars, 'first_seconds': round(first, 2),
                'seconds': round(kept, 2), 'usual_chars_per_sec': round(usual, 2),
                'retakes': tries,
                'still_short': length_guard.too_short(chars, kept, limit)})
        pace.spoke(chars, kept)
        return best, limit

    def set_truncation_guard(self, on) -> None:
        """The next batch's truncation guard (CRU-100), off unless a batch asks for it; None
        turns it off again (the worker does, after every batch)."""
        if on is not None and not isinstance(on, bool):
            raise ValueError(f'truncation guard {on!r} is true or false')
        self._truncation = [] if on else None

    def truncation_report(self):
        """The guarded batch's retaken chunks for `batch_done`, or None when it was off."""
        found = getattr(self, '_truncation', None)
        return None if found is None else sorted(found, key=lambda entry: entry['index'])

    def _stall_guarded(self, audio, request, clean, index, seed, take, history_kwargs,
                       had_hook, pace_limit=None):
        """CRU-74 (Owen: re-render at a different setting if there is a pause over 3
        seconds): a take whose longest interior pause is over `stall_guard_s` is rendered
        again, up to STALL_RETAKES times: a new seed, then the same sampling at no more than
        temperature 0.8. The first take under the threshold wins; if none is, the take with
        the shortest longest pause. Retakes never carry the codes hook: it fired on the
        first take and the lane has moved on."""
        limit = self._stall_limit()
        if not limit or limit <= 0:
            return audio
        longest = self._longest_interior_pause(audio)
        if longest <= limit:
            return audio
        best, best_longest, best_n = audio, longest, 0
        for n in range(1, STALL_RETAKES + 1):
            how = 'new seed' if n == 1 else 'cooler temperature'
            log(f'[DRAMA3] stall guard: chunk {index}: {longest:.2f} s interior pause > '
                f'{limit:g} s, retake {n} ({how})', flush=True)
            sampling = dict(request.sampling or {})
            if n == 2:
                sampling['temperature'] = min(
                    float(sampling.get('temperature', STALL_COOL_TEMPERATURE)),
                    STALL_COOL_TEMPERATURE)
            retake = SpeechRequest(
                text=request.text, voice=request.voice,
                max_new_tokens=request.max_new_tokens,
                seed=self._request_seed(seed, index, STALL_TAKE_BASE + 2 * take + n - 1),
                sampling=sampling)
            again, _rate = self._speak(retake, index, None, text_chunk_size=len(clean) + 1,
                                       **history_kwargs)
            longest = self._longest_interior_pause(again)
            if pace_limit is not None and length_guard.too_short(
                    len(clean), len(again) / float(self.SAMPLE_RATE), pace_limit):
                log(f'[DRAMA3] stall guard: chunk {index}: retake {n} was cut short; not kept',
                    flush=True)
                longest = float('inf')
                continue
            if longest < best_longest:
                best, best_longest, best_n = again, longest, n
            if longest <= limit:
                break
        if best_n:
            log(f'[DRAMA3] stall guard: chunk {index}: kept retake {best_n} (longest pause '
                f'{best_longest:.2f} s)', flush=True)
            if had_hook:
                log(f'[DRAMA3] stall guard: chunk {index}: the next chunk in its lane was '
                    "already sent with the first take's codes as history", flush=True)
        else:
            log(f'[DRAMA3] stall guard: chunk {index}: no retake beat the first take '
                f'(longest pause {best_longest:.2f} s); kept it', flush=True)
        return best

    def set_stall_guard(self, seconds) -> None:
        """CRU-94: the next batch's stall guard (seconds, 0 off) over the one this engine
        started with (`DRAMA3_STALL_GUARD_S`), so a job asking another guard renders on the
        resident engine instead of restarting it. None goes back to the started one (the
        worker clears it after every batch)."""
        if seconds is not None and (isinstance(seconds, bool)
                                    or not isinstance(seconds, (int, float)) or seconds < 0):
            raise ValueError(f'stall guard {seconds!r} is a number of seconds, 0 for off')
        self._stall_guard_batch = None if seconds is None else float(seconds)

    # ---- vocoder overlap (overlap.py) ----------------------------------------------

    def _speak(self, request, index, hook=None, **kwargs):
        """One request to the backend. Under a batch's generation gate (vocoder overlap) it
        waits for a slot first and gives the slot back on its codes or its answer, whichever
        is first; the request itself is built exactly as without the gate. `hook` is a
        lane's send-on-codes callback (`_lane_on_codes`), passed on unchanged."""
        gate = getattr(self, '_gate', None)
        if gate is None:
            return self.server.speak(request, **kwargs,
                                     **({'on_codes': hook} if hook is not None else {}))
        ticket = gate.enter(index)

        def on_codes(codes, ticket=ticket, hook=hook):
            ticket.on_codes()
            if hook is not None:
                hook(codes)

        try:
            return self.server.speak(request, on_codes=on_codes, **kwargs)
        finally:
            ticket.done()

    def set_vocoder_overlap(self, on) -> None:
        """The next batch's vocoder overlap: None (the default) is on wherever it is safe
        (`_overlap_mode`), False keeps every lane waiting for its audio. The worker clears it
        after every batch."""
        if on is not None and not isinstance(on, bool):
            raise ValueError(f'vocoder overlap {on!r} is true or false')
        self._vocoder_overlap_batch = on

    def _overlap_mode(self, history, width) -> Optional[str]:
        """'pool' (history none or anchor: the shared render pool, slots as lanes), 'lanes'
        (anchor+recent with history_chunks 0: each lane may run one chunk ahead) or None
        (strict order). Only on a backend that reports a take's codes before its audio and
        decodes in a separate stage (sglang, SUPPORTS_VOCODER_OVERLAP) with history from the
        generated codes (the drama3-codes-key patch writes them then). Never where the next
        request could depend on whether the current take is kept: previous, anchor+previous
        and anchor+recent with recent takes keep their order."""
        if getattr(self, '_vocoder_overlap_batch', None) is False:
            return None
        server = getattr(self, 'server', None)
        if (not getattr(server, 'SUPPORTS_VOCODER_OVERLAP', False)
                or getattr(server, 'history_codes', None) != 'generated'
                or int(width) < 1):
            return None
        if history is None or history.mode == ANCHOR:
            return 'pool'
        if history.mode == ANCHOR_RECENT and history.recent == 0:
            return 'lanes'
        return None

    # ---- render history (CRU-62) -------------------------------------------------

    @property
    def SUPPORTS_HISTORY(self) -> bool:     # noqa: N802 - read like the other flags
        """The worker asks before it sends a batch with history (serve/worker.py)."""
        return getattr(self.server, 'SUPPORTS_HISTORY', False)

    def set_history(self, mode, chapters=None, seeds=None, directory=None,
                    min_lane=None, paragraph_starts=None, lane_scope=None,
                    recent=None, anchor_layout=None) -> None:
        """The next `render_many`'s history: `mode` none | previous | anchor+previous |
        anchor | anchor+recent, `chapters` {chunk index: chapter}, `seeds` [{chapter, text,
        path, role}] for a resumed chapter (and the real anchors). `recent` (CRU-88): how
        many recent takes anchor+recent feeds, an int or 'max'/None. `anchor_layout` (the
        voice's): `history` (None) or `references`, the real anchors in the system block.
        None clears it (the worker does, after every batch)."""
        if mode is None:
            self._history = None
            return
        import tempfile
        if directory is None:
            directory = tempfile.mkdtemp(prefix='drama3-history-')
        scope = lane_scope or 'book'
        if scope not in LANE_SCOPES:
            raise ValueError(f'lane_scope {scope!r} is not one of {list(LANE_SCOPES)}.')
        chapters = dict(chapters or {})
        chapter_starts = None
        book_chapters = dict(chapters)
        if scope == 'book':
            # Owen, 2026-12-10: one anchor for the whole job and `width` lanes over all of
            # it; a lane's previous take carries across a chapter boundary inside it. The
            # chapters only steer where a seam falls.
            order = sorted(int(i) for i in chapters)
            chapter_starts = {i for n, i in enumerate(order)
                              if n == 0 or chapters[i] != chapters[order[n - 1]]}
            chapters = {i: None for i in chapters}
            seeds = [{**seed, 'chapter': None} for seed in seeds or ()]
        elif any(seed.get('before') is not None for seed in seeds or ()):
            raise ValueError('a resume by gaps (`before` seeds) needs lane_scope book.')
        layout = anchor_layout or 'history'
        if layout not in ANCHOR_LAYOUTS:
            raise ValueError(f'anchor_layout {layout!r} is not one of {list(ANCHOR_LAYOUTS)}.')
        if layout == 'references' and not getattr(self.server, 'SUPPORTS_ANCHOR_REFERENCES',
                                                  False):
            raise ValueError(
                f'anchor_layout references: this Drama 3 backend ({type(self.server).__name__}) '
                'conditions on one reference clip and cannot take the anchors as system-block '
                "references; render on sglang or MLX, or set the voice's anchor_layout to "
                'history (`crucible voices anchor-layout <voice> history`).')
        history = ChapterHistory(mode, directory, self.SAMPLE_RATE, chapters, recent=recent)
        history.anchor_layout = layout
        history.min_lane = int(min_lane) if min_lane else MIN_LANE_CHUNKS
        history.paragraph_starts = set(paragraph_starts or ())
        history.lane_scope = scope
        history.chapter_starts = chapter_starts
        history.book_chapters = book_chapters
        for seed in seeds or ():
            import soundfile as sf
            seconds = sf.info(seed['path']).duration
            history.seed(seed.get('chapter'), seed['text'], seed['path'], seconds,
                         seed.get('role', 'previous'), before=seed.get('before'))
        if history.mode == ANCHOR and not history.has_anchor(None):
            raise ValueError('history anchor needs an anchor seed (a real recording and its '
                             'text); none was sent.')
        # CRU-88 (Owen 2026-12-16): anchor+recent with no anchor seeds is history only
        # (`anchors` 0); Crucible's job checks the voice has the anchors a job asks for.
        self._history = history if history.active else None
        if self._history is not None:
            # The book's own chapters (book scope keys history on one run, so counting
            # history.chapters there always said 1: CRU-56, the 841-chunk book of 2026-12-10).
            log(f'[DRAMA3] history {mode}, lanes by {scope}: '
                f'{len(set(book_chapters.values()) or {None})} chapter(s), '
                f'{len(seeds or ())} resume seed(s), takes under {directory}'
                + (f'; {history.anchor_count()} anchor(s) as system-block references'
                   if history.reference_count else ''), flush=True)

    def render_many(self, rows, in_flight=None, sampling_by_index=None,
                    take_by_index=None, *, tracker, width=None):
        """With history on, each chapter's chunks render IN ORDER, each one generated
        with the chapter's accepted takes so far (`history.ChapterHistory`), through the
        same guarded driver one chunk at a time. Without history this is Higgs's driver,
        unchanged.

        `pace_guard = 'log'` on the voice (CRU-62): no retakes and no rung sampling. Each
        chunk is rendered once at the voice's own sampling (its take's seed lane still
        applies), and its pace against the batch's band is logged, never acted on."""
        if getattr(self.config, 'pace_guard', 'retake') != 'log':
            yield from self._render_rows(rows, in_flight, sampling_by_index, take_by_index,
                                         tracker, width)
            return
        band = None
        if tracker is not None:
            band = (tracker.seed_pace / tracker.long_ratio, tracker.seed_pace,
                    tracker.seed_pace * tracker.short_ratio)
        log('[DRAMA3] pace_guard log: one take per chunk at the voice\'s sampling, no '
            'retakes' + (f'; pace logged against {band[0]:.2f}-{band[2]:.2f} chars/s'
                         if band else ''), flush=True)
        texts = {int(index): text for index, text in rows}
        for out in self._render_rows(rows, in_flight, None, take_by_index, None, width):
            index, audio = out[0], out[1]
            if audio is not None and len(audio):
                pace = len(texts.get(index, '')) / (len(audio) / float(self.SAMPLE_RATE))
                where = ('' if band is None else
                         ' (slow)' if pace < band[0] else ' (fast)' if pace > band[2]
                         else ' (in band)')
                log(f'[DRAMA3] pace chunk {index}: {pace:.2f} chars/s{where}', flush=True)
            yield out

    def _render_rows(self, rows, in_flight, sampling_by_index, take_by_index, tracker, width):
        """The batch's driver, under a generation gate when vocoder overlap applies
        (`_overlap_mode`, overlap.py); otherwise exactly as before."""
        history = getattr(self, '_history', None)
        workers = int(width or self.BATCH_SIZE or 1)
        mode = self._overlap_mode(history, workers)
        if mode is None:
            self._gate = None
            yield from self._render_rows_inner(rows, in_flight, sampling_by_index,
                                               take_by_index, tracker, width)
            return
        from .overlap import GenerationGate
        gate = GenerationGate(workers, announce=mode == 'pool', log=log)
        self._gate = gate
        log(f'[DRAMA3] vocoder overlap on ({mode}): a chunk is sent as soon as an earlier '
            f"take's codes exist, at most {workers} generating", flush=True)
        finished = False
        try:
            yield from self._render_rows_inner(rows, in_flight, sampling_by_index,
                                               take_by_index, tracker, width, overlap=mode)
            finished = True
        finally:
            # A stop or a dead server: every request still waiting for a slot is refused,
            # never sent. The cancelled gate stays in place for any thread still winding
            # down; a finished batch has joined every thread, so it is cleared.
            gate.cancel()
            log(f'[DRAMA3] vocoder overlap: {gate.summary()}', flush=True)
            if finished:
                self._gate = None

    def _render_rows_inner(self, rows, in_flight, sampling_by_index, take_by_index, tracker,
                           width, overlap=None):
        history = getattr(self, '_history', None)
        self.last_lane_layout = None
        # Vocoder overlap in the shared pool: twice the width of requests may be out, the
        # gate keeps `width` of them generating; the rest are in the vocoder stage.
        pool_width = (2 * int(width or self.BATCH_SIZE or 1) if overlap == 'pool'
                      else width)
        if history is None:
            yield from super().render_many(
                rows, in_flight, sampling_by_index, take_by_index,
                tracker=tracker, width=pool_width)
            return
        parent = super()
        if history.mode == ANCHOR:
            # CRU-75: every chunk alone, the real anchor its only earlier take
            # (render_audio_measured reads it from `history`); nothing is accepted, there
            # are no lanes, and the rows run as wide as `width` allows, as with none.
            yield from parent.render_many(
                rows, in_flight, sampling_by_index, take_by_index,
                tracker=tracker, width=pool_width)
            return
        texts = {int(index): text for index, text in rows}

        anchors: list = []

        def run_outputs(chapter, lane, indices):
            if lane is None and history.mode == ANCHOR_PREVIOUS and indices:
                # A chapter rendered in order (one at a time): its first chunk is the
                # anchor, re-rendered while it hits the frame cap, as in lanes.
                plan = {'chapter': chapter, 'anchor': int(indices[0]), 'lanes': []}
                anchors.append(plan)
                yield from self._anchor_outputs(plan, texts, history, parent, in_flight,
                                                sampling_by_index, take_by_index, tracker)
                if plan.get('anchor_failed'):
                    for index in indices[1:]:
                        yield index, None, None, None
                    return
                indices = indices[1:]
            if overlap == 'lanes':
                yield from self._lane_overlapped(chapter, lane, indices, texts, history,
                                                 parent, in_flight, sampling_by_index,
                                                 take_by_index, tracker)
                return
            if self._sends_on_codes(tracker):
                yield from self._lane_on_codes(chapter, lane, indices, texts, history, parent,
                                               in_flight, sampling_by_index, take_by_index,
                                               tracker)
                return
            for index in indices:
                row = (index, texts[index])
                history.lanes[index] = lane
                for out in parent.render_many(
                        [row], in_flight, sampling_by_index, take_by_index,
                        tracker=tracker, width=1):
                    audio = out[1]
                    if out[0] == index and audio is not None and len(audio):
                        path = history.accept(chapter, index, texts[index], audio, lane=lane)
                        note = getattr(self.server, 'note_take', None)
                        if note is not None:
                            note(path, audio)
                    yield out

        workers = int(width or self.BATCH_SIZE or 1)
        runs = chapter_runs(rows, history.chapters)
        book = getattr(history, 'lane_scope', 'chapter') == 'book'
        gaps = book and bool(history.before or history.has_anchor(None)
                             or len(_index_runs(rows)) > 1
                             or (rows and min(int(i) for i, _ in rows) != 0))
        # CRU-88: anchor+recent by book always plans as a seeded resume (its anchors are
        # seeds, so no anchor chunk renders): one lane per run of indices, split to the
        # width. By chapter it renders each chapter in order, as anchor+previous does with
        # width 1, chapters side by side; its first chunk gets the anchors alone.
        if history.mode in (ANCHOR_PREVIOUS, ANCHOR_RECENT) and gaps:
            yield from self._gap_lanes(rows, texts, history, run_outputs, workers, parent,
                                       in_flight, sampling_by_index, take_by_index, tracker)
            return
        if history.mode == ANCHOR_PREVIOUS and workers > 1:
            # CRU-66: every chapter's anchor first, then each chapter's lanes side by side,
            # each lane in order with the anchor plus its own previous take.
            if getattr(history, 'lane_scope', 'chapter') == 'book':
                layout = plan_book_lanes(rows, history.book_chapters, workers,
                                         getattr(history, 'min_lane', MIN_LANE_CHUNKS),
                                         getattr(history, 'paragraph_starts', None))
            else:
                layout = plan_lanes(rows, history.chapters, workers,
                                    getattr(history, 'min_lane', MIN_LANE_CHUNKS),
                                    getattr(history, 'paragraph_starts', None))
                for plan in layout:
                    plan['scope'] = 'chapter'
            self.last_lane_layout = layout
            log('[DRAMA3] lanes: ' + '; '.join(
                (f"book ({plan.get('mode')}, {sum(s.get('chapter_start', False) for s in plan['seams'])}"
                 f" of {len(plan['seams'])} seams on a chapter start)"
                 if plan.get('scope') == 'book' else f"chapter {plan['chapter']!r}")
                + f": anchor {plan['anchor']}, "
                f"{len(plan['lanes'])} lane(s) {[len(lane) for lane in plan['lanes']]}"
                for plan in layout), flush=True)
            by_chapter = {plan['chapter']: plan for plan in layout}

            def run_anchor(chapter, lane, indices):
                yield from self._anchor_outputs(by_chapter[chapter], texts, history, parent,
                                                in_flight, sampling_by_index, take_by_index,
                                                tracker)

            # Keep the slots full (Owen, 2026-12-10): a chapter's lanes start the moment ITS
            # anchor is accepted, not after every chapter's anchor, and any free worker
            # takes the next ready job from any chapter. The lane plan is unchanged, so
            # every chunk is prompted exactly as before; only the order of work moves.
            jobs = {plan['chapter']: [(plan['chapter'], n, lane)
                                      for n, lane in enumerate(plan['lanes'], 1)]
                    for plan in layout}

            def unlocked(chapter):
                plan = by_chapter[chapter]
                if plan.get('anchor_failed'):
                    # Never render a chapter on a broken anchor (Owen, 2026-12-10).
                    return [], [index for lane in plan['lanes'] for index in lane]
                return jobs[chapter], []

            yield from self._as_ready(
                [(plan['chapter'], None, [plan['anchor']]) for plan in layout],
                run_anchor, run_outputs, unlocked, workers)
            return
        jobs = [(chapter, None, [int(index) for index, _ in chapter_rows])
                for chapter, chapter_rows in runs]
        if history.mode == ANCHOR_PREVIOUS:
            self.last_lane_layout = anchors
        if min(workers, len(jobs)) <= 1:
            for chapter, lane, indices in jobs:
                yield from run_outputs(chapter, lane, indices)
            return
        # Several chapters at once (the MLX batch): each worker renders whole chapters, in
        # order, one chunk at a time; their chunks meet as rows of one running batch.
        yield from self._side_by_side(jobs, run_outputs, workers)

    def _sends_on_codes(self, tracker=None) -> bool:
        """Owen, 2026-12-10: a lane's next chunk goes out the moment the previous take's codes
        exist, not after its audio. Only where nothing can replace that take afterwards: one
        take per chunk, history from the generated codes, and a backend that reports them
        early (sglang with the drama3-codes-key patch). One take per chunk is the voice's
        pace_guard log, or a batch sent with `retake: false` (no tracker: nothing judges
        and nothing retakes; BookForge sends it)."""
        server = getattr(self, 'server', None)
        return (getattr(server, 'SUPPORTS_EARLY_CODES', False)
                and getattr(server, 'history_codes', None) == 'generated'
                and (tracker is None
                     or getattr(self.config, 'pace_guard', 'retake') == 'log'))

    def _lane_on_codes(self, chapter, lane, indices, texts, history, parent, in_flight,
                       sampling_by_index, take_by_index, tracker):
        """A lane (never an anchor) with each chunk sent as soon as the previous take's codes
        are in: that take becomes the run's previous from its codes; its audio, when it comes,
        is yielded and written where the history said. Prompts are what they would be after
        the audio, so the output is unchanged."""
        import threading
        hooks = self.__dict__.setdefault('_codes_hooks', {})
        pending = []

        def run_one(row, holder):
            try:
                holder['outs'] = list(parent.render_many(
                    [row], in_flight, sampling_by_index, take_by_index,
                    tracker=tracker, width=1))
            except BaseException as exc:      # noqa: BLE001 - re-raised by the lane
                holder['error'] = exc

        def settle(item):
            index, thread, holder = item
            thread.join()
            hooks.pop(int(index), None)
            if 'error' in holder:
                raise holder['error']
            for out in holder.get('outs', ()):
                audio = out[1]
                if out[0] == index and audio is not None and len(audio):
                    if 'path' in holder:
                        history.write_audio(holder['path'], audio)
                    else:
                        path = history.accept(chapter, index, texts[index], audio, lane=lane)
                        note = getattr(self.server, 'note_take', None)
                        if note is not None:
                            note(path, audio)
                yield out

        for index in indices:
            row = (index, texts[index])
            history.lanes[index] = lane
            holder = {}
            ready = threading.Event()

            def on_codes(codes, holder=holder, ready=ready):
                holder['codes'] = codes
                ready.set()

            hooks[int(index)] = on_codes
            thread = threading.Thread(target=run_one, args=(row, holder),
                                      name='drama3-lane-chunk', daemon=True)
            thread.start()
            while not ready.is_set() and thread.is_alive():
                ready.wait(0.05)
            codes = holder.get('codes') if ready.is_set() else None
            # A list on sglang, a numpy [codebooks, frames] on MLX: never truth-test it.
            if codes is not None and len(codes) and len(codes[0]):
                holder['path'] = history.accept_codes(
                    chapter, index, texts[index], len(codes[0]), served.FRAMES_PER_SECOND,
                    lane=lane)
                self.server.note_codes(holder['path'], codes)
            else:
                # No codes before the audio: settle this take the usual way first.
                yield from settle((index, thread, holder))
                continue
            pending.append((index, thread, holder))
            while pending and not pending[0][1].is_alive():
                yield from settle(pending.pop(0))
        for item in pending:
            yield from settle(item)

    def _lane_overlapped(self, chapter, lane, indices, texts, history, parent, in_flight,
                         sampling_by_index, take_by_index, tracker):
        """Vocoder overlap in a lane (anchor+recent with history_chunks 0): the lane's next
        chunk is sent once the current take's codes exist, while its audio is still being
        decoded, and only when the next request cannot depend on that take: the run holds
        no recent take now, and keeping or failing the current one leaves it holding none
        (history_chunks 0 keeps none). A lane primed with a resume seed therefore renders its
        first chunk in strict order. Takes are accepted, and outputs yielded, in the lane's
        order, as the strict loop does; at most one chunk runs ahead of the oldest open one."""
        import threading
        gate = self._gate
        where = f'lane {lane}' if lane is not None else f'chapter {chapter!r}'

        def independent():
            return history.recent == 0 and history.recent_kept(chapter, lane) == 0

        def run_one(row, holder):
            try:
                holder['outs'] = list(parent.render_many(
                    [row], in_flight, sampling_by_index, take_by_index,
                    tracker=tracker, width=1))
            except BaseException as exc:      # noqa: BLE001 - re-raised by the lane
                holder['error'] = exc

        def settle(item):
            index, thread, holder = item
            thread.join()
            if 'error' in holder:
                raise holder['error']
            for out in holder.get('outs', ()):
                audio = out[1]
                if out[0] == index and audio is not None and len(audio):
                    path = history.accept(chapter, index, texts[index], audio, lane=lane)
                    note = getattr(self.server, 'note_take', None)
                    if note is not None:
                        note(path, audio)
                yield out

        pending = None
        for index in indices:
            if pending is not None and not independent():
                yield from settle(pending)
                pending = None
            row = (index, texts[index])
            history.lanes[index] = lane
            codes = gate.codes_event(index)
            holder = {}
            thread = threading.Thread(target=run_one, args=(row, holder),
                                      name='drama3-lane-chunk', daemon=True)
            if pending is not None and pending[1].is_alive():
                log(f"[DRAMA3] {where}: sent chunk {index} on chunk {pending[0]}'s codes",
                    flush=True)
            thread.start()
            while True:
                if pending is not None and not pending[1].is_alive():
                    yield from settle(pending)
                    pending = None
                if codes.is_set() or not thread.is_alive():
                    break
                codes.wait(0.05)
            if pending is not None:
                yield from settle(pending)         # one chunk ahead at most
                pending = None
            if thread.is_alive() and independent():
                pending = (index, thread, holder)
            else:
                yield from settle((index, thread, holder))
        if pending is not None:
            yield from settle(pending)

    def _gap_lanes(self, rows, texts, history, run_outputs, workers, parent, in_flight,
                   sampling_by_index, take_by_index, tracker):
        """A resume by gaps (Owen, 2026-12-10): plan_gap_lanes, each lane that starts a run
        primed with the seed before it. With an anchor seed the lanes start at once;
        otherwise the job's first chunk renders first as the anchor (re-rendered while it
        caps), as in book lanes."""
        layout = plan_gap_lanes(rows, history.book_chapters, workers,
                                getattr(history, 'min_lane', MIN_LANE_CHUNKS),
                                getattr(history, 'paragraph_starts', None),
                                anchor_seeded=history.has_anchor(None))
        self.last_lane_layout = layout
        plan = layout[0]
        primed = [n for n, lane in enumerate(plan['lanes'], 1) if history.prime(None, n, lane[0])]
        # CRU-88: anchor+recent's resumed takes with no `before` go to the job's first lane.
        if plan['lanes'] and 1 not in primed and history.adopt(None, 1):
            primed.insert(0, 1)
        plan['primed_lanes'] = len(primed)
        log(f"[DRAMA3] lanes: book (gaps, {len(plan['lanes'])} lane(s), {len(primed)} from a "
            f"seed, anchor {'seeded' if plan['anchor'] is None else plan['anchor']})"
            + (f"; {plan['anchor_note']}" if plan.get('anchor_note') else ''), flush=True)
        jobs = [(None, n, lane) for n, lane in enumerate(plan['lanes'], 1)]
        if plan['anchor'] is None:
            yield from self._side_by_side(jobs, run_outputs, workers)
            return
        def run_anchor(chapter, lane, indices):
            yield from self._anchor_outputs(plan, texts, history, parent, in_flight,
                                            sampling_by_index, take_by_index, tracker)

        def unlocked(chapter):
            if plan.get('anchor_failed'):
                return [], [index for lane in plan['lanes'] for index in lane]
            return jobs, []

        yield from self._as_ready([(None, None, [plan['anchor']])], run_anchor, run_outputs,
                                  unlocked, workers)

    #: A chapter's anchor that hits the frame cap is rendered again, up to this many tries
    #: in all; if every try caps, the chapter fails (Owen, 2026-12-10: "Re-render it").
    ANCHOR_TRIES = 3

    def _anchor_outputs(self, plan, texts, history, parent, in_flight, sampling_by_index,
                        take_by_index, tracker):
        """Render a chapter's anchor, again while it hits the frame cap (ANCHOR_TRIES in
        all). The tries go in `plan` (`anchor_tries`, `anchor_capped` per try); a chapter
        whose every try capped gets `anchor_failed` and no accepted anchor."""
        index, chapter = plan['anchor'], plan['chapter']
        row = (index, texts[index])
        history.lanes[index] = None
        plan['anchor_capped'] = []
        for attempt in range(1, self.ANCHOR_TRIES + 1):
            final = None
            for out in parent.render_many([row], in_flight, sampling_by_index, take_by_index,
                                          tracker=tracker, width=1):
                if out[0] == index:
                    final = out
                else:
                    yield out
            plan['anchor_tries'] = attempt
            audio, measure = (final[1], final[3]) if final is not None else (None, None)
            capped = bool(getattr(measure, 'capped', False)) and audio is not None
            plan['anchor_capped'].append(capped)
            if audio is None or not len(audio):
                yield final if final is not None else (index, None, None, None)
                return
            if not capped:
                path = history.accept(chapter, index, texts[index], audio, lane=None)
                note = getattr(self.server, 'note_take', None)
                if note is not None:
                    note(path, audio)
                yield final
                return
            log(f'[DRAMA3] chapter {chapter!r}: the anchor (chunk {index}) hit the frame cap '
                f'on try {attempt} of {self.ANCHOR_TRIES}'
                + ('; rendering it again' if attempt < self.ANCHOR_TRIES else ''), flush=True)
        plan['anchor_failed'] = (
            f'the anchor (chunk {index}) hit the frame cap on all {self.ANCHOR_TRIES} tries, '
            f'so chapter {chapter!r} was not rendered on it')
        log(f'[DRAMA3] chapter {chapter!r}: {plan["anchor_failed"]}', flush=True)
        yield index, None, None, None

    @staticmethod
    def _as_ready(anchors, run_anchor, run_outputs, unlocked, workers):
        """Run each chapter's anchor job, then the jobs it unlocks, on up to `workers`
        threads with no barrier between chapters: when an anchor finishes, `unlocked(chapter)`
        gives (its lane jobs, indices to fail without rendering), and any free worker takes
        the next ready job, anchors first, then lanes in chapter order. Yields every output
        as it lands."""
        import queue
        import threading
        if not anchors:
            return
        outputs: queue.Queue = queue.Queue()
        ready: list = [('anchor', job) for job in anchors]
        state = {'running': 0, 'left': len(anchors)}   # anchors not yet finished
        cond = threading.Condition()
        stop = threading.Event()
        done = object()

        def take():
            with cond:
                while not stop.is_set():
                    if ready:
                        state['running'] += 1
                        return ready.pop(0)
                    if state['left'] == 0 and state['running'] == 0:
                        return None
                    cond.wait(0.5)
                return None

        def worker():
            try:
                while not stop.is_set():
                    item = take()
                    if item is None:
                        return
                    kind, (chapter, lane, indices) = item
                    try:
                        if kind == 'anchor':
                            for out in run_anchor(chapter, lane, indices):
                                outputs.put(out)
                            lanes, failed = unlocked(chapter)
                            for index in failed:
                                outputs.put((index, None, None, None))
                            with cond:
                                # Anchors stay ahead of lanes; lanes keep chapter order.
                                ready.extend(('lane', job) for job in lanes)
                                state['left'] -= 1
                        else:
                            for out in run_outputs(chapter, lane, indices):
                                outputs.put(out)
                                if stop.is_set():
                                    return
                    finally:
                        with cond:
                            state['running'] -= 1
                            cond.notify_all()
            except BaseException as exc:      # noqa: BLE001 - handed to the caller
                outputs.put(exc)
            finally:
                outputs.put(done)

        count = max(1, int(workers))
        threads = [threading.Thread(target=worker, name=f'drama3-lane-{n}', daemon=True)
                   for n in range(count)]
        for thread in threads:
            thread.start()
        finished = 0
        try:
            while finished < count:
                item = outputs.get()
                if item is done:
                    finished += 1
                elif isinstance(item, BaseException):
                    raise item
                else:
                    yield item
        finally:
            stop.set()
            with cond:
                cond.notify_all()

    @staticmethod
    def _side_by_side(jobs, run_outputs, workers):
        """Run `jobs` ((chapter, lane, indices)) on up to `workers` threads, each job in
        order, yielding every output as it lands."""
        import queue
        import threading
        if not jobs:
            return
        lanes = min(int(workers), len(jobs))
        done = object()
        outputs: queue.Queue = queue.Queue()
        pending = list(jobs)
        lock = threading.Lock()
        stop = threading.Event()

        def lane():
            try:
                while not stop.is_set():
                    with lock:
                        if not pending:
                            return
                        chapter, run, indices = pending.pop(0)
                    for out in run_outputs(chapter, run, indices):
                        outputs.put(out)
                        if stop.is_set():
                            return
            except BaseException as exc:      # noqa: BLE001 - handed to the caller
                outputs.put(exc)
            finally:
                outputs.put(done)

        threads = [threading.Thread(target=lane, name=f'drama3-lane-{n}', daemon=True)
                   for n in range(lanes)]
        for thread in threads:
            thread.start()
        finished = 0
        try:
            while finished < lanes:
                item = outputs.get()
                if item is done:
                    finished += 1
                elif isinstance(item, BaseException):
                    raise item
                else:
                    yield item
        finally:
            stop.set()

    def pause_cap_seconds(self):
        """The render door's interior-pause cap for this voice (serve/worker.py
        render_pause_cap): None, off, unless the voice states `pause_cap_s` (CRU-63).
        It is the stall guard's last step (Owen, 2026-12-23: "Let's put that in the crucible
        stall guard. Pauses longer than that get trimmed back."), so a batch or an engine
        with the guard off (0) is not trimmed either: raw takes stay raw."""
        cap = getattr(self.config, 'pause_cap_s', None)
        return None if cap is None or not self._stall_limit() else float(cap)

    def _stall_limit(self):
        """The stall guard in force: the batch's (`set_stall_guard`), else the started one."""
        limit = getattr(self, '_stall_guard_batch', None)
        return (getattr(self.config, 'stall_guard_s', DEFAULT_STALL_GUARD_S)
                if limit is None else limit)

    def _pace_tracker(self):
        tracker = getattr(self, '_pace', None)
        if tracker is None:
            tracker = truncation.tracker_for(
                truncation.engine_band(float(self.config.max_chars_per_sec),
                                       float(self.config.min_chars_per_sec)),
                'Drama3Engine._pace_tracker')
            self._pace = tracker
        return tracker


STALL_GUARD_ENV = 'DRAMA3_STALL_GUARD_S'
DEFAULT_STALL_GUARD_S = 3.0
#: Retake seeds sit in take lanes (truncation.TAKE_SEED_STRIDE) far above the pace ladder's
#: own takes (a handful), so a stall retake never draws a seed the ladder drew.
STALL_TAKE_BASE = 500
TRUNCATION_TAKE_BASE = 700
STALL_RETAKES = 2
STALL_COOL_TEMPERATURE = 0.8


def stall_guard_from_env() -> float:
    """CRU-74: DRAMA3_STALL_GUARD_S, the longest interior pause (seconds) a take may carry
    before it is rendered again. Unset is 3.0; 0 is off."""
    raw = (os.environ.get(STALL_GUARD_ENV) or '').strip()
    if not raw:
        return DEFAULT_STALL_GUARD_S
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f'{STALL_GUARD_ENV}={raw!r} is not a number of seconds '
                         '(0 turns the stall guard off).') from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'{STALL_GUARD_ENV}={raw!r} must be a number of seconds >= 0 '
                         '(0 turns the stall guard off).')
    return value


def drama3_config_from_worker_kwargs(voice=None, model_dir=None, base_dir=None,
                                     adapter_dir=None, caps=None, check_only=False, **extra):
    """A Drama3Config from the worker's load keywords. The voice is an entry in the
    NARRATOR_HIGGS_VOICES document Crucible writes (crucible/narratorvoices.py): its
    `checkpointDir` is the pulled directory and `ggufFile` the one GGUF in it."""
    import json
    from ..higgs.config import load_voice, voices_path
    if model_dir or base_dir or adapter_dir:
        raise ValueError('Drama 3 load carried modelDir/baseDir/adapterDir; it takes none.')
    if caps:
        raise ValueError(f'Drama 3 load carried caps={sorted(caps)}; it takes none.')
    if extra:
        raise ValueError(f'Drama 3 load carried unknown keys: {sorted(extra)}.')
    name = (voice or '').strip()
    path = voices_path()
    with open(path, 'r', encoding='utf-8') as handle:
        entry = json.load(handle).get(name)
    if not isinstance(entry, dict):
        raise ValueError(f"Drama 3 voice '{name}' is not in {path}.")
    gguf = entry.get('ggufFile')
    directory = entry.get('checkpointDir')
    backend = backend_choice()
    if backend == SGL_BACKEND:
        # CRU-56: sglang serves a model DIRECTORY, which Crucible names in the
        # environment (the voice's cuda-linux weights: the int4 base, or a fine-tune's
        # overlay directory); there is no GGUF on this arm.
        from . import sgl_served
        sgl_model_dir = (os.environ.get(sgl_served.MODEL_ENV) or '').strip() or directory
        if not sgl_model_dir or not os.path.isfile(os.path.join(sgl_model_dir, 'config.json')):
            raise ValueError(
                f"Drama 3 voice '{name}': no sglang model directory at {sgl_model_dir!r} "
                f'({sgl_served.MODEL_ENV}); Crucible names the voice\'s cuda-linux weights '
                'there.')
        if check_only:
            return None
        resolved = load_voice(name, allowed_controls=(),
                              max_reference_seconds=Drama3Defaults.MAX_REFERENCE_SECONDS,
                              placeholder_max_chars=Drama3Defaults.MAX_CHARS)
        config = Drama3Config(
            voice=resolved, gguf_path='',
            sampling=getattr(resolved, 'sampling', None),
            max_chars=resolved.max_chars or Drama3Defaults.MAX_CHARS,
            context_tokens=sgl_served.context_length(),
            backend=backend, stack=backend, sgl_model_dir=sgl_model_dir,
            lora_dir=entry.get('loraDir') or None,
            pace_guard=entry.get('paceGuard') or 'retake',
            pause_cap_s=entry.get('pauseCapS'),
            stall_guard_s=stall_guard_from_env())
        log(f"[DRAMA3] voice '{name}': {type(resolved).__name__} on sglang {sgl_model_dir}"
            + (f' + LoRA adapter {config.lora_dir}' if config.lora_dir else '') + ", "
            f'sampling {config.applied_sampling()} (no seed: sglang-omni refuses one)',
            flush=True)
        return config
    if not gguf or not directory:
        raise ValueError(
            f"{path}: Drama 3 voice '{name}' names no checkpointDir/ggufFile; Crucible writes "
            'both from the voice manifest.')
    resolved = load_voice(name, allowed_controls=(),
                          max_reference_seconds=Drama3Defaults.MAX_REFERENCE_SECONDS,
                          placeholder_max_chars=Drama3Defaults.MAX_CHARS)
    gguf_path = os.path.join(directory, gguf)
    mlx_dir = overlay_dir = None
    lora_dir = entry.get('loraDir') or None
    if lora_dir and backend != MLX_BACKEND:
        raise ValueError(
            f"Drama 3 voice '{name}' is a LoRA adapter voice, and the {backend} backend cannot "
            'apply one: only MLX and sglang do.')
    if backend == MLX_BACKEND:
        from . import mlx_served
        # The base MLX weights are the engine's (Crucible names them); a fused fine-tune
        # adds its overlay through the voice entry, an adapter voice its `loraDir`.
        mlx_dir = (os.environ.get(mlx_served.MODEL_ENV) or '').strip() or None
        overlay_dir = (entry.get('overlayDir')
                       or (os.environ.get(mlx_served.OVERLAY_ENV) or '').strip() or None)
        if entry.get('kind') == 'checkpoint' and not overlay_dir and not lora_dir:
            # A fine-tune's weights ARE the voice. Without its overlay the MLX base would
            # render the base model's own voice under the fine-tune's name (seen live,
            # CRU-60: a voice installed before install-fused kept the overlay).
            raise ValueError(
                f"Drama 3 voice '{name}' is a fine-tune, and on the MLX backend it needs its "
                f'overlay beside the fused GGUF in {directory}; there is none. Run '
                '`crucible voices install-fused <export> --id ' + name + '` again, which '
                'places it.')
    if check_only:
        if backend == MLX_BACKEND:
            if not mlx_dir or not os.path.isfile(os.path.join(mlx_dir, 'config.json')):
                raise ValueError(f"Drama 3 voice '{name}': no mlx-audio weights at {mlx_dir!r}.")
        elif not os.path.isfile(gguf_path):
            raise ValueError(f"Drama 3 voice '{name}': no GGUF at {gguf_path}.")
        return None
    config = Drama3Config(
        voice=resolved, gguf_path=gguf_path,
        sampling=getattr(resolved, 'sampling', None),
        max_chars=resolved.max_chars or Drama3Defaults.MAX_CHARS,
        context_tokens=served.context_length(),
        backend=backend, stack=backend, mlx_dir=mlx_dir, overlay_dir=overlay_dir,
        lora_dir=lora_dir,
        pace_guard=entry.get('paceGuard') or 'retake',
        pause_cap_s=entry.get('pauseCapS'),
        stall_guard_s=stall_guard_from_env())
    where = gguf_path if backend != MLX_BACKEND else (
        f'{mlx_dir}' + (f' + overlay {overlay_dir}' if overlay_dir else '')
        + (f' + LoRA adapter {lora_dir}' if lora_dir else ''))
    log(f"[DRAMA3] voice '{name}': {type(resolved).__name__} on {backend} {where}, sampling "
        f'{config.applied_sampling()}', flush=True)
    return config

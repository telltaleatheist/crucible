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
from ..higgs.codec import FrameMeasure
from ..higgs.v3_engine import HiggsV3Budget, HiggsV3Engine
from ..log import log
from ..protocol import BackendSpec, ClipsVoice, DefaultVoice, EdgeFade, SpeechRequest, StopPolicy
from . import served

ENGINE_ID = 'drama3'
BACKEND_NAME = 'audiocpp'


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
        if not os.path.isfile(self.gguf_path):
            raise ValueError(f"Drama 3 voice '{self.voice.name}': no GGUF at {self.gguf_path}.")

    @property
    def model_dir(self):
        return os.path.dirname(self.gguf_path)

    def applied_sampling(self) -> dict:
        resolved = dict(Drama3Defaults.SAMPLING)
        resolved.update(self.sampling or {})
        return resolved

    def served_sampling(self) -> dict:
        """Always the full triple: audio.cpp would otherwise apply its own defaults, and a
        rung laid over a partial dict must not leave a lever to the server's choice."""
        return self.applied_sampling()

    def cap_frames(self, text: str) -> int:
        """`max_tokens` for one chunk: twice the slowest-band duration plus 6 s, inside
        what the context leaves after the reference. Refused by name when the context
        leaves less than 1.2x the expected speech."""
        expected = len(text) / float(self.min_chars_per_sec)
        want = int(math.ceil((2.0 * expected + 6.0) * served.FRAMES_PER_SECOND))
        room = (int(self.context_tokens) - reference_frames(self.voice)
                - len(text) - Drama3Defaults.CONTEXT_MARGIN_FRAMES)
        floor = int(math.ceil(1.2 * expected * served.FRAMES_PER_SECOND))
        if room < floor:
            raise ValueError(
                f'Drama 3: a {len(text)}-character chunk needs about {floor} frames and the '
                f'{self.context_tokens}-frame context leaves {room} after the reference. '
                'Shorten the chunk or the reference.')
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
        self.backend = BACKEND_NAME
        self.voice_ref = config.voice
        self.voice = config.voice.name
        self._budget = HiggsV3Budget(config)
        self.params = {'samplerate': self.SAMPLE_RATE}
        self.BATCH_SIZE = 1
        self.batch_pool_size = 2
        server = (os.environ.get(served.SERVER_ENV) or '').strip()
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
                    f'audiocpp_server at {self.server.base_url} did not answer '
                    f'{served.HEALTH_PATH} within {self.config.ready_timeout:.0f}s; its log '
                    f'is {self.server.server_log}')
        except BaseException:
            self.server.stop()
            raise
        return self.server

    @classmethod
    def detect_backend(cls) -> str:
        return BACKEND_NAME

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

    def set_voice(self, voice: str, adapter_dir: str = None) -> None:
        want = (voice or '').strip()
        if want == self.voice and not adapter_dir:
            return
        raise ValueError(
            f"Drama3Engine cannot switch voice in place: this server was started for "
            f"'{self.voice}' on {self.config.gguf_path}, and '{want}' needs a new one.")

    def _apply_voice_caps(self, voice: str, caps: dict) -> None:
        if caps:
            raise ValueError(f'Drama 3 load for {voice!r} carried caps={sorted(caps)}; it takes none.')

    def render_audio_measured(self, text: str, seed=None, index: int = 0,
                              sampling=None, take: int = 0):
        clean = self._clean_sentence_for_tts(text)
        if not clean:
            raise ValueError(
                'Drama3Engine.render_audio(): the chunk has no text once its markers are '
                f'stripped ({(text or "").strip()!r}).')
        cap = self._budget.cap_frames(clean)
        request = SpeechRequest(
            text=clean, voice=self.voice_ref, max_new_tokens=cap,
            seed=self._request_seed(seed, index, take),
            sampling=self._sampling_for(sampling))
        audio, _rate = self.server.speak(request, text_chunk_size=len(clean) + 1)
        frames = len(audio) // served.SAMPLES_PER_FRAME
        return audio, FrameMeasure(frames=frames, cap=cap, capped=frames + 2 >= cap,
                                   counted=False)

    def _pace_tracker(self):
        tracker = getattr(self, '_pace', None)
        if tracker is None:
            tracker = truncation.tracker_for(
                truncation.engine_band(float(self.config.max_chars_per_sec),
                                       float(self.config.min_chars_per_sec)),
                'Drama3Engine._pace_tracker')
            self._pace = tracker
        return tracker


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
    if not gguf or not directory:
        raise ValueError(
            f"{path}: Drama 3 voice '{name}' names no checkpointDir/ggufFile; Crucible writes "
            'both from the voice manifest.')
    resolved = load_voice(name, allowed_controls=(),
                          max_reference_seconds=Drama3Defaults.MAX_REFERENCE_SECONDS,
                          placeholder_max_chars=Drama3Defaults.MAX_CHARS)
    gguf_path = os.path.join(directory, gguf)
    if check_only:
        if not os.path.isfile(gguf_path):
            raise ValueError(f"Drama 3 voice '{name}': no GGUF at {gguf_path}.")
        return None
    config = Drama3Config(
        voice=resolved, gguf_path=gguf_path,
        sampling=getattr(resolved, 'sampling', None),
        max_chars=resolved.max_chars or Drama3Defaults.MAX_CHARS,
        context_tokens=served.context_length())
    log(f"[DRAMA3] voice '{name}': {type(resolved).__name__} on {gguf_path}, sampling "
        f'{config.applied_sampling()}', flush=True)
    return config

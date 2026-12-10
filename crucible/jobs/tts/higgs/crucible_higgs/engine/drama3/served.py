"""audio.cpp's `audiocpp_server`, serving Fish Audio Drama 3 - owned by one engine.

The worker starts the server on the voice's GGUF, waits for /health and the first
model load, posts one chunk at a time to the OpenAI-style /v1/audio/speech, and
stops it with SIGTERM. Crucible places the binary (hosttools.ensure_audiocpp, a pin
of upstream's v0.9.7 Metal release) and names it in DRAMA3_AUDIOCPP_SERVER.

ONE SESSION AT A TIME. audiocpp_server has no continuous batching, and its
experimental parallel slots need the model to advertise a capacity, which
fish_drama3 does not (no model in audio.cpp main@12fdf0fc implements
`parallel_session_capacity`). So this backend is width 1 and a second request
waits for the first.

THE SERVER STAYS IN THE WORKER'S PROCESS GROUP (no new session): Crucible stops a
narrator by SIGTERM to its group (procgroup.stop_gracefully), so a worker that dies
without running its cleanup still takes the server down with it, and the ~37 GiB
the server holds is never left behind under nobody's name. Nothing here ever sends
SIGKILL.
"""
from __future__ import annotations

import io
import json
import math
import os
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from typing import Optional

import numpy as np

from ..higgs import served_common
from ..log import log
from ..protocol import BackendSpec, ClipsVoice, DefaultVoice, SpeechRequest

SERVER_ENV = 'DRAMA3_AUDIOCPP_SERVER'
PORT_ENV = 'DRAMA3_PORT'
CACHE_DIR_ENV = 'DRAMA3_CACHE_DIR'
#: Where the server's stdout and stderr go: beside narrator's own log (Crucible names it).
SERVER_LOG_ENV = 'DRAMA3_SERVER_LOG'
THREADS_ENV = 'DRAMA3_THREADS'
#: A JSON object of session options laid over SESSION_DEFAULTS, for measuring one lever
#: at a time without a code change (CRU-54's optimization pass). Unset is the defaults.
SESSION_OPTIONS_ENV = 'DRAMA3_SESSION_OPTIONS'
#: `[tts.drama3] context_length` (Crucible writes it for every engine under this name).
CONTEXT_LENGTH_ENV = 'HIGGS_CONTEXT_LENGTH'

MODEL_ID = 'drama-3'
FAMILY = 'fish_drama3'
HOST = '127.0.0.1'
SPEECH_PATH = '/v1/audio/speech'
HEALTH_PATH = '/health'
SERVER_LOG_NAME = 'drama3-audiocpp-server.log'

SAMPLE_RATE = 44100
#: Fish's DAC emits one acoustic frame per 2048 samples at 44.1 kHz (~21.5 fps, which
#: is what audio.cpp's `max_tokens` counts).
SAMPLES_PER_FRAME = 2048
FRAMES_PER_SECOND = SAMPLE_RATE / SAMPLES_PER_FRAME

DEFAULT_THREADS = 8
DEFAULT_CONTEXT_LENGTH = 4096
#: What the server is started with. Every expert layer on the GPU
#: (`moe_cpu_expert_layers` 0; audio.cpp's default keeps 4 on the CPU for a 24 GB card)
#: and a 4096-frame context: the configuration CRU-52 proved on owens-mac-studio
#: (RTF 0.66-0.86, peak RSS 34.6-37.0 GiB).
#:
#: `device_sampling` on (CRU-54 levers, owens-mac-studio 2026-12-08, 6 chunks / 47 s of
#: speech): RTF 0.707 -> 0.635, and the WAVs are byte-identical to host sampling's. Off by
#: default upstream only because the CUDA graph path is opt-in there. Measured and not
#: taken (yet): threads 4/8/16 change nothing (the work is on the GPU);
#: reuse_reference_prefill -5 % and fused_moe -3.5 % (together with device sampling, RTF
#: 0.598), but both change the sampled audio, so they wait on a listen.
SESSION_DEFAULTS = {
    'moe_cpu_expert_layers': 0,
    'fish_drama3.context_length': DEFAULT_CONTEXT_LENGTH,
    'fish_drama3.device_sampling': True,
}

#: Load is ~50-70 s warm on the Mac (CRU-52: 48-68 s to health with lazy_load off);
#: a cold page cache over a 25 GB file is longer.
READY_TIMEOUT_SECONDS = 900.0
STOP_TIMEOUT_SECONDS = 120.0
REQUEST_TIMEOUT_SECONDS = 1800.0


class Drama3ServerError(served_common.HiggsServerError):
    """audiocpp_server refused a request or would not come up; carries its message."""


class Drama3ServerDown(served_common.HiggsServerDown):
    """Nothing answered: the server is gone. A subclass of the Higgs one on purpose, so
    the shared guarded driver (`HiggsV3Engine.render_many`) ends the take on it instead of
    failing every remaining chunk one at a time."""


def session_options(cache_dir: Optional[str] = None, context: Optional[int] = None) -> dict:
    """SESSION_DEFAULTS, the persistent cache roots when Crucible named one, and then
    DRAMA3_SESSION_OPTIONS over the top."""
    options = dict(SESSION_DEFAULTS)
    options['fish_drama3.context_length'] = int(context or context_length())
    if cache_dir:
        # Encoded reference VQ codes survive a restart: a book's reference is encoded once.
        options['fish_drama3.reference_cache_dir'] = cache_dir
    raw = (os.environ.get(SESSION_OPTIONS_ENV) or '').strip()
    if raw:
        try:
            extra = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f'{SESSION_OPTIONS_ENV} is not JSON: {exc}') from None
        if not isinstance(extra, dict):
            raise ValueError(f'{SESSION_OPTIONS_ENV} must be a JSON object of session options.')
        options.update(extra)
    return options


def context_length() -> int:
    """The context the server is started with: `[tts.drama3] context_length` when Crucible
    names one, else DEFAULT_CONTEXT_LENGTH."""
    raw = (os.environ.get(CONTEXT_LENGTH_ENV) or '').strip()
    if not raw:
        return DEFAULT_CONTEXT_LENGTH
    value = int(raw)
    if value < 1:
        raise ValueError(f'{CONTEXT_LENGTH_ENV}={raw}: a context is at least 1 frame.')
    return value


def threads() -> int:
    raw = (os.environ.get(THREADS_ENV) or '').strip()
    if not raw:
        return DEFAULT_THREADS
    value = int(raw)
    if value < 1:
        raise ValueError(f'{THREADS_ENV}={raw}: a thread count is at least 1.')
    return value


def server_config(model_path: str, port: int, *, cache_dir: Optional[str] = None,
                  context: Optional[int] = None) -> dict:
    """The JSON audiocpp_server is started with: one model, loaded at start, no web UI."""
    return {
        'host': HOST,
        'port': int(port),
        'backend': 'metal',
        'threads': threads(),
        'lazy_load': False,
        'ui': False,
        'models': [{
            'id': MODEL_ID,
            'family': FAMILY,
            'path': model_path,
            'task': 'tts',
            'mode': 'offline',
            'session_options': session_options(cache_dir, context),
        }],
    }


def build_request_body(request: SpeechRequest, text_chunk_size: int,
                       previous_takes=None) -> dict:
    """One chunk -> /v1/audio/speech's body.

    `text_chunk_size` is at least the chunk's length, so the server renders the chunk
    as ONE generation: Crucible packs the book and judges each take (the truncation
    ladder), which a second chunker inside the server would hide.

    `previous_takes` (CRU-62): earlier accepted takes of the same chapter, oldest first,
    as (text, wav path) pairs. audio.cpp reads them ONLY as `options.previous_takes`, a
    JSON STRING of [{text, audio_path}]; a top-level `previous_takes` is silently ignored
    (finetuning's probe on the Mac, 2026-12-08).
    """
    body = {
        'model': MODEL_ID,
        'input': request.text,
        'max_tokens': int(request.max_new_tokens),
        'options': {'text_chunk_size': int(text_chunk_size)},
    }
    if previous_takes:
        body['options']['previous_takes'] = json.dumps(
            [{'text': text, 'audio_path': os.path.abspath(path)}
             for text, path in previous_takes])
    if request.seed is not None:
        body['seed'] = int(request.seed)
    for key in ('temperature', 'top_p', 'top_k'):
        if key in (request.sampling or {}):
            value = request.sampling[key]
            body[key] = int(value) if key == 'top_k' else float(value)
    _say_heads_uncapped(body.get('top_k'))
    unknown = sorted(set(request.sampling or {}) - {'temperature', 'top_p', 'top_k'})
    if unknown:
        raise ValueError(
            f'Drama 3 takes temperature, top_p and top_k; the request carried {unknown}.')
    voice = request.voice
    if isinstance(voice, ClipsVoice):
        if len(voice.clips) != 1:
            raise ValueError(
                f"Drama 3 voice '{voice.name}' carries {len(voice.clips)} reference clips; "
                'this engine conditions on one.')
        clip = voice.clips[0]
        # A server-local path: the server is on this machine, and a path has no 5 MiB
        # inline limit and no base64 copy per chunk.
        body['voice_ref'] = {'type': 'path', 'path': os.path.abspath(clip.path)}
        body['reference_text'] = clip.transcript
    elif not isinstance(voice, DefaultVoice):
        raise ValueError(f'Drama 3 takes a reference clip or no reference; got {type(voice).__name__}.')
    return body


_HEADS_SAID = []


def _say_heads_uncapped(top_k) -> None:
    """audio.cpp has one top_k for the main token and the codebook heads, so Fish's
    "main uncapped, heads 30" (mlx, sglang) can't be had here: said once per worker."""
    if top_k is not None and int(top_k) > 30 and not _HEADS_SAID:
        _HEADS_SAID.append(True)
        log(f'[DRAMA3] audio.cpp applies top_k {int(top_k)} to the main token AND the '
            'codebook heads: the heads are uncapped here (mlx and sglang cap them at 30)',
            flush=True)


def decode_wav(payload: bytes):
    """PCM16 WAV bytes -> (float32 mono, sample rate)."""
    import soundfile as sf
    if not payload:
        raise Drama3ServerError('Drama 3 returned an empty body.')
    audio, rate = sf.read(io.BytesIO(payload), dtype='float32', always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1).astype(np.float32)
    return audio, int(rate)


class AudiocppServedBackend:
    """One audiocpp_server, started on one GGUF, owned by this process."""

    #: audio.cpp takes earlier takes as `options.previous_takes` (CRU-62).
    SUPPORTS_HISTORY = True

    def __init__(self, *, server: str, model_path: str, port: int,
                 server_log: Optional[str] = None, cache_dir: Optional[str] = None):
        if not server or not os.path.isfile(server):
            raise Drama3ServerError(
                f"audio.cpp's server is not at {server!r}. Crucible names it in "
                f'{SERVER_ENV}; `crucible install tts` places it under tools/bin.')
        if not os.path.isfile(model_path):
            raise Drama3ServerError(f'the Drama 3 GGUF is not at {model_path}.')
        self.server = server
        self.model_path = model_path
        self.port = int(port)
        self.base_url = f'http://{HOST}:{self.port}'
        self.cache_dir = cache_dir
        if server_log is None:
            handle, server_log = tempfile.mkstemp(prefix='drama3-audiocpp-', suffix='.log')
            os.close(handle)
            log(f'[DRAMA3] no session directory, so the server logs to {server_log}',
                flush=True)
        self.server_log = server_log
        self._proc: Optional[subprocess.Popen] = None
        self._log_handle = None
        self._config_path: Optional[str] = None
        #: The context the server runs with (CRU-63): `[tts.drama3] context_length` is the
        #: floor; `ensure_context` restarts the server larger when a chunk needs more.
        self.context = context_length()

    @property
    def spec(self) -> BackendSpec:
        return BackendSpec(kind='served', name='audiocpp', version=_version_of(self.server),
                           base_url=self.base_url, server_log=self.server_log,
                           notes=f'fish_drama3 on {os.path.basename(self.model_path)}')

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
        config = server_config(self.model_path, self.port, cache_dir=self.cache_dir,
                               context=self.context)
        log_dir = os.path.dirname(os.path.abspath(self.server_log))
        self._config_path = os.path.join(log_dir, 'drama3-audiocpp-server.json')
        with open(self._config_path, 'w', encoding='utf-8') as handle:
            json.dump(config, handle, indent=1)
        log(f'[DRAMA3] starting {self.server} on {self.model_path} at {self.base_url} '
            f'(threads {config["threads"]}, session '
            f'{json.dumps(config["models"][0]["session_options"], sort_keys=True)}); '
            f'log {self.server_log}', flush=True)
        self._log_handle = open(self.server_log, 'ab')
        self._proc = subprocess.Popen(
            [self.server, '--config', self._config_path],
            stdin=subprocess.DEVNULL, stdout=self._log_handle, stderr=subprocess.STDOUT,
            cwd=log_dir)

    def ping(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + HEALTH_PATH, timeout=5) as answer:
                return answer.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def wait_ready(self, timeout: float) -> bool:
        """True once /health answers; raises at once when the process has exited.
        With lazy_load off the server loads the model before it listens, so health
        means loaded."""
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise Drama3ServerError(
                    f'audiocpp_server exited {self._proc.returncode} while starting; '
                    f'its log is {self.server_log}:\n{_tail(self.server_log)}')
            if self.ping():
                return True
            time.sleep(1.0)
        return False

    def stop(self, timeout: float = STOP_TIMEOUT_SECONDS) -> None:
        """SIGTERM, then wait. Never SIGKILL: a process that will not stop is reported
        by pid and left for a person, exactly as Crucible's own stop does."""
        proc, self._proc = self._proc, None
        try:
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    raise Drama3ServerError(
                        f'audiocpp_server (pid {proc.pid}) did not exit within '
                        f'{timeout:.0f}s of SIGTERM. Crucible does not SIGKILL it: stop it '
                        f'with `kill {proc.pid}` (never -9). Its log is {self.server_log}')
                log(f'[DRAMA3] server stopped (exit {proc.returncode})', flush=True)
        finally:
            if self._log_handle is not None:
                self._log_handle.close()
                self._log_handle = None

    def ensure_context(self, needed: int) -> int:
        """The context the server runs with, restarted larger first when `needed` is more
        (CRU-63). The new size is the need rounded up to 1024 frames with a quarter more
        headroom, so a chapter's next chunks do not each restart it. Memory is the limit:
        a long context costs KV only in the full-attention layers."""
        if int(needed) <= int(self.context):
            return int(self.context)
        grown = int(math.ceil(int(needed) * 1.25 / 1024.0)) * 1024
        log(f'[DRAMA3] a chunk needs a {needed}-frame context and the server runs '
            f'{self.context}; restarting it at {grown}', flush=True)
        self.stop()
        self.context = grown
        self.start()
        if not self.wait_ready(READY_TIMEOUT_SECONDS):
            raise Drama3ServerError(
                f'audiocpp_server did not come back at context {grown} within '
                f'{READY_TIMEOUT_SECONDS:.0f}s; its log is {self.server_log}')
        return grown

    def speak(self, request: SpeechRequest, *, text_chunk_size: int, previous_takes=None,
              history_anchor: bool = False):
        body = build_request_body(request, text_chunk_size, previous_takes)
        data = json.dumps(body).encode('utf-8')
        http = urllib.request.Request(self.base_url + SPEECH_PATH, data=data, method='POST',
                                      headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(http, timeout=REQUEST_TIMEOUT_SECONDS) as answer:
                payload = answer.read()
                wall = answer.headers.get('X-AudioCPP-Wall-Ms')
                rtf = answer.headers.get('X-AudioCPP-RTF')
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:2000].decode('utf-8', 'replace')
            raise Drama3ServerError(f'Drama 3 answered {exc.code}: {detail}') from None
        except (urllib.error.URLError, ConnectionError) as exc:
            if self._proc is not None and self._proc.poll() is not None:
                raise Drama3ServerDown(
                    f'audiocpp_server exited {self._proc.returncode}; its log is '
                    f'{self.server_log}:\n{_tail(self.server_log)}') from None
            if not self.ping():
                raise Drama3ServerDown(
                    f'audiocpp_server at {self.base_url} does not answer: {exc}') from None
            raise Drama3ServerError(f'Drama 3 request failed: {exc}') from None
        audio, rate = decode_wav(payload)
        if rate != SAMPLE_RATE:
            raise Drama3ServerError(
                f'Drama 3 returned {rate} Hz audio; this engine renders at {SAMPLE_RATE}.')
        log(f'[DRAMA3] {len(request.text)} chars -> {len(audio) / rate:.2f} s '
            f'(server wall {wall} ms, rtf {rtf})', flush=True)
        return audio, rate


def _version_of(server: str) -> Optional[str]:
    stamp = os.path.join(os.path.dirname(os.path.dirname(server)), 'audiocpp.json')
    try:
        with open(stamp, 'r', encoding='utf-8') as handle:
            return json.load(handle).get('version')
    except (OSError, ValueError):
        return None


def _tail(path: str, lines: int = 25) -> str:
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as handle:
            return ''.join(handle.readlines()[-lines:])
    except OSError:
        return '(unreadable)'

"""sglang-omni 0.2.0 serving Fish Audio Drama 3 on a CUDA card - owned by one engine (CRU-56).

The PC's Drama 3 backend. The worker starts `sgl-omni serve` through narrator's packaged
launch/serve_drama3_sgl.sh (CRU-57's flags: the vocoder on the card in windows, the
input embedding in host memory, int4 experts and an int4 or int8 dense backbone), waits
for /health, and posts every chunk to /v1/audio/speech. Width is sglang's
max_running_requests: the render pool keeps that many requests in flight and the server
batches them.

THE SERVER STAYS IN THE WORKER'S PROCESS GROUP, as audio.cpp's does (served.py): Crucible
stops a narrator by SIGTERM to its group, so a worker that dies without its cleanup still
takes the server with it. Nothing here sends SIGKILL; a KILL on a GPU holder inside WSL
wedges the VM.

What differs from the Mac's backends, by the server's own rules (sglang_omni/models/
fishaudio_drama3, 0.2.0):
  sampling  temperature / top_p / top_k per request. top_k caps the main token; the
            codebook heads take min(top_k, 30) (audio_decoder.CODEBOOK_TOP_K). Leaving a
            lever out is Fish's default: 1.0 / 0.9 / uncapped.
  seed      refused by the server (UNSUPPORTED_PARAMS), so never sent: a PC take can't
            be reproduced the way an MLX take can.
  history   the chapter's earlier takes as user/assistant turns, through the env patch
            sglang-omni-drama3-history: each rides the request's `references` with its
            text marked (HISTORY_MARK). The take's audio goes as a WAV and the server's
            preprocessing encodes it (on the CPU), as audio.cpp re-encodes it.
  codes     the server writes each request's generated codes (the drama3-codes-out
            patch) and the history sends those back as `vq_codes`, so no take is
            re-encoded (~35 s a chunk on the CPU, owens-pc); `reencode` sends the audio.
  prefix    no reuse: Drama 3 runs with the radix cache off (engine_builder.py).
  overlap   a chunk may be sent on an earlier take's codes while that take's audio is
            still in the vocoder stage, where no request depends on the take (history
            none, anchor, anchor+recent with history_chunks 0): engine.py _overlap_mode,
            overlap.py.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from typing import Optional

from ..log import log
from ..protocol import BackendSpec, ClipsVoice, DefaultVoice, SpeechRequest
from .lora import SwapFatal, SwapRefused
from .served import (
    FRAMES_PER_SECOND,
    SAMPLE_RATE,
    Drama3ServerDown,
    Drama3ServerError,
    _tail,
    decode_wav,
)

ENV_PREFIX_ENV = 'DRAMA3_SGL_ENV'
MODEL_ENV = 'DRAMA3_SGL_MODEL'
CODEC_ENV = 'DRAMA3_SGL_CODEC'
PORT_ENV = 'DRAMA3_SGL_PORT'
WIDTH_ENV = 'DRAMA3_SGL_WIDTH'
CONTEXT_ENV = 'DRAMA3_SGL_CONTEXT'
FRACTION_ENV = 'DRAMA3_SGL_FRACTION'
#: A LoRA adapter directory for the server to apply over the base (env patch
#: sglang-omni-drama3-lora reads this name; the launcher checks the patch is in).
LORA_ENV = 'DRAMA3_SGL_LORA'
#: The directory the server watches for hot-swap requests (the same patch's runtime).
SWAP_DIR_ENV = 'DRAMA3_SGL_SWAP_DIR'
SWAP_TIMEOUT_SECONDS = 300.0
SERVER_LOG_ENV = 'DRAMA3_SERVER_LOG'
#: 'generated' (unset) sends a take's history as the codes it was generated from, which the
#: drama3-codes-out patch writes; 'reencode' sends its audio for the server to encode.
HISTORY_CODES_ENV = 'DRAMA3_HISTORY_CODES'
#: The server variable the drama3-codes-out patch writes a request's codes under.
CODES_DIR_ENV = 'CRUCIBLE_DRAMA3_CODES_DIR'
#: `[tts.drama3] context_length` (Crucible writes it for every engine under this name).
CONTEXT_LENGTH_ENV = 'HIGGS_CONTEXT_LENGTH'

HOST = '127.0.0.1'
SPEECH_PATH = '/v1/audio/speech'
HEALTH_PATH = '/health'
SERVER_LOG_NAME = 'drama3-sglang-server.log'
LAUNCH_SCRIPT = 'serve_drama3_sgl.sh'

#: The patch's marker: a reference whose text starts with it is a history turn
#: (crucible/envs/tts/patches/patch_sglang_omni_drama3_history.py HISTORY_MARK).
HISTORY_MARK = '[crucible-history] '
#: The drama3-codes-key patch's marker: a reference with this text names the codes file.
CODES_KEY_MARK = '[crucible-codes-key] '

DEFAULT_WIDTH = 4
#: Rows, the prompt and the generated frames together. 8192 holds an anchor+previous
#: prompt of two ~30 s takes beside a 500-character chunk's frame cap.
DEFAULT_CONTEXT_LENGTH = 8192
DEFAULT_FRACTION = 0.885
#: sglang's "KV Cache is allocated. dtype: ..., #tokens: 26673, ..." line.
KV_TOKENS_PATTERN = re.compile(r'KV Cache is allocated\..*?#tokens: (\d+)')
#: A cold start loads ~20 GB from disk and captures decode and vocoder graphs (~150 s on
#: owens-pc, CRU-57); the margin covers a cold page cache.
READY_TIMEOUT_SECONDS = 900.0
STOP_TIMEOUT_SECONDS = 120.0
REQUEST_TIMEOUT_SECONDS = 1800.0
SAMPLING_KEYS = ('temperature', 'top_p', 'top_k')


def width() -> int:
    raw = (os.environ.get(WIDTH_ENV) or '').strip()
    value = int(raw) if raw else DEFAULT_WIDTH
    if value < 1:
        raise ValueError(f'{WIDTH_ENV}={raw}: a width is at least 1.')
    return value


def context_length() -> int:
    for name in (CONTEXT_ENV, CONTEXT_LENGTH_ENV):
        raw = (os.environ.get(name) or '').strip()
        if raw:
            return max(int(raw), DEFAULT_CONTEXT_LENGTH)
    return DEFAULT_CONTEXT_LENGTH


def launch_script() -> str:
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'higgs', 'launch', LAUNCH_SCRIPT)
    if not os.path.isfile(path):
        raise Drama3ServerError(
            f'narrator\'s Drama 3 launcher is not at {path}; it ships in the crucible '
            'package (crucible_higgs/engine/higgs/launch).')
    return path


def _wav_b64(path: str) -> str:
    with open(path, 'rb') as handle:
        return base64.b64encode(handle.read()).decode('ascii')


def history_codes() -> str:
    raw = (os.environ.get(HISTORY_CODES_ENV) or 'generated').strip()
    if raw not in ('generated', 'reencode'):
        raise ValueError(f'{HISTORY_CODES_ENV}={raw}: generated or reencode.')
    return raw


def build_request_body(request: SpeechRequest, previous_takes=None,
                       codes_by_path=None, reference_count: int = 0) -> dict:
    """One chunk -> /v1/audio/speech's body: the text, the frame cap, the sampling, the
    voice's reference clip (a zero-shot voice) and the history turns, oldest first.

    `reference_count` (anchor_layout `references`): the first that many previous takes (the
    real anchors) go unmarked, so upstream's builder lays them in the system block as
    `[Reference n]` blocks, in order, after the voice's own clip; the rest stay turns."""
    body = {'input': request.text, 'response_format': 'wav',
            'max_new_tokens': int(request.max_new_tokens)}
    sampling = dict(request.sampling or {})
    unknown = sorted(set(sampling) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(
            f'Drama 3 takes temperature, top_p and top_k; the request carried {unknown}.')
    for key in SAMPLING_KEYS:
        if sampling.get(key) is not None:
            body[key] = int(sampling[key]) if key == 'top_k' else float(sampling[key])
    references = []
    voice = request.voice
    if isinstance(voice, ClipsVoice):
        if len(voice.clips) != 1:
            raise ValueError(
                f"Drama 3 voice '{voice.name}' carries {len(voice.clips)} reference clips; "
                'this engine conditions on one.')
        clip = voice.clips[0]
        references.append({'data': _wav_b64(clip.path), 'media_type': 'audio/wav',
                           'text': clip.transcript})
    elif not isinstance(voice, DefaultVoice):
        raise ValueError(
            f'Drama 3 takes a reference clip or no reference; got {type(voice).__name__}.')
    for at, (text, path) in enumerate(previous_takes or ()):
        mark = '' if at < reference_count else HISTORY_MARK
        codes = (codes_by_path or {}).get(os.path.abspath(path))
        if codes is not None:
            # The codes the take was generated from: nothing for the server to encode.
            references.append({'vq_codes': codes, 'text': mark + text})
        else:
            references.append({'data': _wav_b64(path), 'media_type': 'audio/wav',
                               'text': mark + text})
    if references:
        body['references'] = references
    return body


class SglServedBackend:
    """One sgl-omni server, started on one model directory, owned by this process."""

    #: Earlier takes go in as history turns (the drama3-history env patch).
    SUPPORTS_HISTORY = True
    #: CRU-88 (Owen 2026-12-16: the PC's context stays locked at [tts.drama3]
    #: context_length; a request over it is an HTTP 400): anchor+recent fits its recent
    #: takes to `context` instead of growing it (engine.py _fit_recent).
    FIXED_CONTEXT = True
    #: sglang-omni 0.2.0's Drama 3 request refuses max_new_tokens above this (HTTP 400,
    #: "max_new_tokens must be at most 2048"); engine.py caps each chunk's request at it.
    MAX_NEW_TOKENS = 2048

    def __init__(self, *, env_prefix: str, model_dir: str, port: int,
                 codec_dir: Optional[str] = None, width: int = DEFAULT_WIDTH,
                 fraction: Optional[float] = None, server_log: Optional[str] = None,
                 lora_dir: Optional[str] = None):
        if lora_dir and not os.path.isfile(os.path.join(lora_dir, 'adapter.json')):
            raise Drama3ServerError(f'no LoRA adapter (adapter.json) in {lora_dir}.')
        if not env_prefix or not os.path.isdir(env_prefix):
            raise Drama3ServerError(
                f'the sglang-omni env is not at {env_prefix!r}; Crucible names it in '
                f'{ENV_PREFIX_ENV} (`crucible install tts` builds tts-higgs-v3-sgl020).')
        if not os.path.isfile(os.path.join(model_dir, 'config.json')):
            raise Drama3ServerError(f'no Drama 3 model directory at {model_dir}.')
        self.env_prefix = env_prefix
        self.model_dir = model_dir
        self.lora_dir = lora_dir
        self.codec_dir = codec_dir or model_dir
        self.port = int(port)
        self.width = int(width)
        self.fraction = float(fraction) if fraction else DEFAULT_FRACTION
        self.base_url = f'http://{HOST}:{self.port}'
        if server_log is None:
            handle, server_log = tempfile.mkstemp(prefix='drama3-sglang-', suffix='.log')
            os.close(handle)
        self.server_log = server_log
        self._proc: Optional[subprocess.Popen] = None
        self._log_handle = None
        #: The context the server runs with: the configured floor, grown by restart when
        #: a chunk needs more (`ensure_context`, as audio.cpp's).
        self.context = context_length()
        self.history_codes = history_codes()
        self.last_codes_lead_s = 0.0
        self.codes_dir = os.path.join(tempfile.gettempdir(),
                                      f'drama3-codes-{os.getpid()}-{self.port}')
        #: (audio, codes) of the latest takes, matched to a written take by identity, and
        #: the codes of each take written as history (by its absolute path).
        self._recent_codes: list = []
        self._codes_by_path: dict = {}
        self._codes_lock = __import__('threading').Lock()
        self.swap_dir = os.path.join(tempfile.gettempdir(),
                                     f'drama3-swap-{os.getpid()}-{self.port}')
        #: Requests being answered by the server right now (speak() calls in flight): a
        #: hot swap is refused, never queued into the server, while any is open.
        self._open_requests = 0
        self._swapping = False
        self._open_lock = __import__('threading').Lock()
        self._swap_serial = 0

    @property
    def spec(self) -> BackendSpec:
        return BackendSpec(kind='served', name='sglang-omni', version='0.2.0',
                           base_url=self.base_url, server_log=self.server_log,
                           notes=f'fishaudio_drama3 on {self.model_dir}, width {self.width}'
                                 + (f' + LoRA adapter {self.lora_dir}' if self.lora_dir else ''))

    def launch_environment(self) -> dict:
        env = dict(os.environ)
        if self.history_codes == 'generated':
            env[CODES_DIR_ENV] = self.codes_dir
        env.update({ENV_PREFIX_ENV: self.env_prefix, MODEL_ENV: self.model_dir,
                    CODEC_ENV: self.codec_dir, PORT_ENV: str(self.port),
                    WIDTH_ENV: str(self.width), CONTEXT_ENV: str(self.context),
                    FRACTION_ENV: f'{self.fraction:g}'})
        # The env patch sglang-omni-drama3-lora reads this at model load; unset (every fused
        # and base voice) it does nothing, and a stray value from the caller's own
        # environment must not turn an adapter on.
        env.pop(LORA_ENV, None)
        env.pop(SWAP_DIR_ENV, None)
        if self.lora_dir:
            env[LORA_ENV] = self.lora_dir
            # The runtime watches this directory for hot-swap requests (`swap_adapter`).
            env[SWAP_DIR_ENV] = self.swap_dir
        return env

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self.ping():
            raise Drama3ServerError(
                f'something already answers {self.base_url}; narrator picks a free port, '
                'so this is a stranger, and nothing is sent to it.')
        command = ['bash', launch_script()]
        log(f'[DRAMA3] launching sgl-omni on {self.model_dir} (width {self.width}, '
            f'context {self.context}, fraction {self.fraction:g}); log {self.server_log}',
            flush=True)
        self._log_handle = open(self.server_log, 'ab')
        self._log_start = self._log_handle.tell()
        # Same process group as the worker (no new session): a group SIGTERM from
        # Crucible reaches the server too.
        self._proc = subprocess.Popen(command, stdout=self._log_handle,
                                      stderr=subprocess.STDOUT,
                                      env=self.launch_environment())

    def kv_tokens(self) -> Optional[int]:
        """The KV cache this launch got, in tokens, from sglang's own "KV Cache is
        allocated ... #tokens: N" line (the last one since this launch); None when absent."""
        try:
            with open(self.server_log, 'rb') as handle:
                handle.seek(getattr(self, '_log_start', 0))
                text = handle.read().decode('utf-8', 'replace')
        except OSError:
            return None
        found = KV_TOKENS_PATTERN.findall(text)
        return int(found[-1]) if found else None

    def _refuse_short_kv(self) -> None:
        """sglang sizes its KV cache to the card that was free at load (Crucible lets the
        load try on a floor, ttsplan.DRAMA3_SGL_FLOOR_BYTES). A cache that cannot hold one
        full context would fail mid-book, so the load fails now, with the figure."""
        tokens = self.kv_tokens()
        if tokens is None or tokens >= self.context:
            return
        self.stop()
        raise Drama3ServerError(
            f'insufficient_memory: Drama 3 loaded with room for {tokens} KV tokens and one '
            f'chunk needs up to {self.context}; the card had too little free beside other '
            f'programs. Free some card memory and try again. Log: {self.server_log}')

    def ping(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + HEALTH_PATH, timeout=3) as answer:
                return answer.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def wait_ready(self, timeout: float) -> bool:
        deadline = time.time() + float(timeout)
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise Drama3ServerDown(
                    f'sgl-omni exited {self._proc.returncode} before it was ready; its log '
                    f'is {self.server_log}:\n{_tail(self.server_log)}')
            if self.ping():
                self._refuse_short_kv()
                return True
            time.sleep(2.0)
        return False

    def stop(self, timeout: float = STOP_TIMEOUT_SECONDS) -> None:
        proc, self._proc = self._proc, None
        try:
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    log(f'[DRAMA3] sgl-omni (pid {proc.pid}) is still up {timeout:.0f}s '
                        'after SIGTERM; NOT killing it (a KILL on a GPU holder wedges '
                        'WSL). Crucible\'s group SIGTERM on the narrator reaches it.',
                        flush=True)
        finally:
            if self._log_handle is not None:
                self._log_handle.close()
                self._log_handle = None

    # ---- hot swap -----------------------------------------------------------------

    @property
    def swappable(self) -> bool:
        return bool(self.lora_dir) and self._proc is not None and self._proc.poll() is None

    def swap_adapter(self, adapter_dir: str, timeout: float = SWAP_TIMEOUT_SECONDS) -> dict:
        """Replace the adapter the server runs with `adapter_dir`, in place, between requests:
        the env patch's runtime (crucible_lora.swap) copies the new LoRA into the same device
        buffers the CUDA graphs read and re-merges the tower into the same parameters.

        Raises `SwapRefused` (nothing changed: the server keeps the old adapter; rank above
        what it reserved, another base, other modules) or `SwapFatal` (weights may be half
        replaced: the caller must stop this server), and Drama3ServerError while a request
        is open. The server is not asked while any `speak` is in flight."""
        if not adapter_dir or not os.path.isfile(os.path.join(adapter_dir, 'adapter.json')):
            raise SwapRefused(f'no LoRA adapter (adapter.json) in {adapter_dir!r}.')
        if not self.swappable:
            raise SwapRefused('the server is not running an adapter voice')
        with self._open_lock:
            if self._open_requests:
                raise Drama3ServerError(
                    'a Drama 3 adapter is only swapped between requests, and '
                    f'{self._open_requests} are open')
            self._swap_serial += 1
            serial = f'{os.getpid()}-{self._swap_serial}'
            self._swapping = True             # nothing is sent to the server while it swaps
        try:
            os.makedirs(self.swap_dir, exist_ok=True)
            request = os.path.join(self.swap_dir, f'request-{serial}.json')
            result = os.path.join(self.swap_dir, f'result-{serial}.json')
            with open(request + '.partial', 'w', encoding='utf-8') as handle:
                json.dump({'adapter': adapter_dir}, handle)
            os.replace(request + '.partial', request)
            deadline = time.time() + float(timeout)
            while time.time() < deadline:
                if os.path.isfile(result):
                    break
                if self._proc is not None and self._proc.poll() is not None:
                    raise SwapFatal(f'sgl-omni exited {self._proc.returncode} during the swap')
                time.sleep(0.05)
            else:
                raise SwapFatal(f'the server did not answer a swap within {timeout:.0f}s '
                                '(is the lora env patch v3 applied?)')
            with open(result, 'r', encoding='utf-8') as handle:
                answer = json.load(handle)
            os.remove(result)
        finally:
            with self._open_lock:
                self._swapping = False
        if not answer.get('ok'):
            if answer.get('fatal'):
                raise SwapFatal(str(answer.get('error')))
            raise SwapRefused(str(answer.get('error')))
        self.lora_dir = adapter_dir
        return {**answer, 'backend': 'sglang'}

    def ensure_context(self, needed: int) -> int:
        """The context the server runs with, restarted larger first when `needed` is more:
        the need rounded up to 1024 rows with a quarter more headroom."""
        if int(needed) <= int(self.context):
            return int(self.context)
        grown = int(math.ceil(int(needed) * 1.25 / 1024.0)) * 1024
        log(f'[DRAMA3] a chunk needs a {needed}-row context and sgl-omni runs '
            f'{self.context}; restarting it at {grown}', flush=True)
        self.stop()
        self.context = grown
        self.start()
        if not self.wait_ready(READY_TIMEOUT_SECONDS):
            raise Drama3ServerError(
                f'sgl-omni did not come back at context {grown} within '
                f'{READY_TIMEOUT_SECONDS:.0f}s; its log is {self.server_log}')
        return grown

    def _take_codes(self, request_id):
        """The codes the server wrote for `request_id` (drama3-codes-out), read and removed;
        None when it wrote none (history_codes reencode, or an unpatched server)."""
        if self.history_codes != 'generated' or not request_id:
            return None
        import glob
        import numpy as np
        name = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in str(request_id))
        for path in glob.glob(os.path.join(self.codes_dir, f'*{name}*.npy')):
            try:
                # How long the response came after the codes existed: what sending the
                # next chunk on the codes, not the audio, would save (vocoder + transfer).
                self.last_codes_lead_s = max(0.0, time.time() - os.path.getmtime(path))
                codes = np.load(path).astype(int).tolist()
                os.remove(path)
                return codes
            except (OSError, ValueError):
                continue
        return None

    def _watch_codes(self, key: str, on_codes):
        """Poll for `key-<key>.npy` (written by the engine stage when the take's frames are
        done) and hand its codes to `on_codes` once; returns the event that stops the watch."""
        import threading
        import numpy as np
        stop = threading.Event()
        path = os.path.join(self.codes_dir, f'key-{key}.npy')

        def watch():
            while not stop.is_set():
                if os.path.exists(path):
                    try:
                        codes = np.load(path).astype(int).tolist()
                    except (OSError, ValueError):
                        stop.wait(0.05)
                        continue
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                    on_codes(codes)
                    return
                stop.wait(0.05)
            try:
                os.remove(path)
            except OSError:
                pass

        threading.Thread(target=watch, name='drama3-codes-watch', daemon=True).start()
        return stop

    def note_codes(self, path: str, codes) -> None:
        """A take's codes, known before its audio (send-on-codes): later chunks send them for
        the take that will be written to `path`."""
        with self._codes_lock:
            self._codes_by_path[os.path.abspath(path)] = codes

    def note_take(self, path: str, audio) -> bool:
        """A take written to `path` as history: when `audio` is what a request returned
        with its codes, later chunks send those codes instead of the file."""
        with self._codes_lock:
            for kept, codes in self._recent_codes:
                if kept is audio:
                    self._codes_by_path[os.path.abspath(path)] = codes
                    return True
        return False

    #: The engine may pass `on_codes` (Owen, 2026-12-10: send a lane's next chunk on the
    #: codes, not the audio): called once with the take's codes the moment the server
    #: writes them (the drama3-codes-key patch), before the vocoder's audio comes back.
    SUPPORTS_EARLY_CODES = True

    #: Vocoder overlap (engine.py `_overlap_mode`, overlap.py): the codes exist when the
    #: engine stage finishes a request, which frees its max_running_requests slot, and the
    #: vocoder decodes them in a stage of its own; a request sent then generates while the
    #: earlier one's audio is decoded. The key file is renamed into place whole
    #: (drama3-codes-out's writer: `.part`, then os.replace), so `_watch_codes`, which looks
    #: for the exact `key-<key>.npy` name, never sees half of one.
    SUPPORTS_VOCODER_OVERLAP = True

    #: anchor_layout `references`: the anchors ride unmarked references (system block).
    SUPPORTS_ANCHOR_REFERENCES = True

    def speak(self, request: SpeechRequest, *, text_chunk_size: int = 0, previous_takes=None,
              history_anchor: bool = False, on_codes=None, reference_count: int = 0):
        """One chunk -> (float32 mono, 44100). `text_chunk_size` is the audio.cpp surface's
        and has no meaning here (one request is one generation); `history_anchor` is the
        MLX backend's prefix reuse, which this server can't do. `reference_count`: the
        leading previous takes that go in the system block (build_request_body)."""
        with self._open_lock:
            if self._swapping:
                raise Drama3ServerError('the server is swapping its adapter; try again')
            self._open_requests += 1
        try:
            return self._speak(request, previous_takes=previous_takes, on_codes=on_codes,
                               reference_count=reference_count)
        finally:
            with self._open_lock:
                self._open_requests -= 1

    def _speak(self, request: SpeechRequest, *, previous_takes=None, on_codes=None,
               reference_count: int = 0):
        with self._codes_lock:
            known = dict(self._codes_by_path)
        body = build_request_body(request, previous_takes, known, reference_count)
        watcher = None
        if on_codes is not None and self.history_codes == 'generated':
            import uuid
            key = uuid.uuid4().hex
            # The key rides the references (drama3-codes-key v2): the speech service refuses
            # stage_params for Drama 3, and the preprocessor drops this reference.
            body.setdefault('references', []).append(
                {'vq_codes': [[0]], 'text': CODES_KEY_MARK + key})
            watcher = self._watch_codes(key, on_codes)
        data = json.dumps(body).encode('utf-8')
        http = urllib.request.Request(self.base_url + SPEECH_PATH, data=data, method='POST',
                                      headers={'Content-Type': 'application/json'})
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(http, timeout=REQUEST_TIMEOUT_SECONDS) as answer:
                payload = answer.read()
                request_id = answer.headers.get('X-Request-Id')
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:2000].decode('utf-8', 'replace')
            raise Drama3ServerError(f'Drama 3 (sglang) answered {exc.code}: {detail}') from None
        except (urllib.error.URLError, ConnectionError) as exc:
            if self._proc is not None and self._proc.poll() is not None:
                raise Drama3ServerDown(
                    f'sgl-omni exited {self._proc.returncode}; its log is '
                    f'{self.server_log}:\n{_tail(self.server_log)}') from None
            if not self.ping():
                raise Drama3ServerDown(
                    f'sgl-omni at {self.base_url} does not answer: {exc}') from None
            raise Drama3ServerError(f'Drama 3 request failed: {exc}') from None
        finally:
            if watcher is not None:
                # The answer (or the failure) is here; stop looking. A failed request no
                # longer leaves its watch polling for a file that may never come.
                watcher.set()
        audio, rate = decode_wav(payload)
        if rate != SAMPLE_RATE:
            raise Drama3ServerError(
                f'Drama 3 returned {rate} Hz audio; this engine renders at {SAMPLE_RATE}.')
        codes = self._take_codes(request_id)
        if codes is not None:
            with self._codes_lock:
                self._recent_codes.append((audio, codes))
                del self._recent_codes[:-64]
        wall = time.perf_counter() - started
        seconds = len(audio) / float(rate)
        log(f'[DRAMA3] {len(request.text)} chars -> {seconds:.2f} s in {wall:.2f} s '
            + (f'({reference_count} anchor reference(s), '
               f'{len(previous_takes or ()) - reference_count} history turn(s), '
               if reference_count else f'({len(previous_takes or ())} history turn(s), ')
            + f'{int(seconds * FRAMES_PER_SECOND)} frames'
            + (f', codes {self.last_codes_lead_s:.2f} s before the audio'
               if codes is not None else '') + ')', flush=True)
        return audio, rate

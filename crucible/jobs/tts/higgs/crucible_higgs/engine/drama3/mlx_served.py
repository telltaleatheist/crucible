"""Drama 3 in this process through MLX, several lines per forward pass (CRU-60).

The same surface as `served.AudiocppServedBackend` (start / wait_ready / speak / stop /
spec), so `Drama3Engine` and everything above it (the retake ladder, the batch stream,
take lanes) are unchanged: the engine's render pool calls `speak` from up to
`BATCH_SIZE` threads, and every call becomes one row of ONE running batch
(`mlx_batch.Drama3Batcher`). A row joins as soon as a slot is free and is handed back
the moment it retires, so this is continuous batching, not lockstep.

ONE THREAD OWNS MLX. The model is loaded, prefilled, stepped and decoded on the
backend's own thread; `speak` only queues a request and waits for its answer.

Weights: an mlx-audio `fish_drama3` directory (mlx-community/fish-audio-drama-3-4bit or
-8bit: config.json, model-*.safetensors, tokenizer.json, codec.safetensors). A fused
fine-tune's overlay is laid over them at load (`overlay_dir`, see `mlx_fused`).
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from concurrent.futures import Future
from typing import Optional

import numpy as np

from ..log import log
from ..protocol import BackendSpec, ClipsVoice, DefaultVoice, SpeechRequest
from . import served
from .served import Drama3ServerDown, Drama3ServerError

#: The widest batch, in rows (`[tts.drama3] max_num_seqs` on the mlx backend).
BATCH_ENV = 'DRAMA3_MLX_BATCH'
#: The mlx-audio fish_drama3 directory the backend loads.
MODEL_ENV = 'DRAMA3_MLX_MODEL'
#: A fused fine-tune's overlay directory (HF names, bf16), laid over the base at load.
OVERLAY_ENV = 'DRAMA3_MLX_OVERLAY'
#: A LoRA adapter's directory (adapter.safetensors + adapter.json, see `lora`), applied over
#: the base at runtime instead of an overlay: the opt-in per-voice alternative to a fused voice.
ADAPTER_ENV = 'DRAMA3_MLX_ADAPTER'
#: The rank every adapter wrapper is built at, when above the first adapter's own: a later
#: adapter up to this rank swaps in place (zero-padded). Unset: the larger of the first
#: adapter's rank and `lora.SWAP_RANK_FLOOR`, so the usual rank-16 adapters swap freely and a
#: rank-8 one pads to 16.
SWAP_RANK_ENV = 'DRAMA3_MLX_LORA_MAX_RANK'
#: MLX's buffer cache cap, in GB. mlx-audio clears its cache after every chunk; a batch
#: keeps a bounded one instead.
CACHE_LIMIT_ENV = 'DRAMA3_MLX_CACHE_LIMIT_GB'
CACHE_LIMIT_DEFAULT_GB = 4.0
MLX_AUDIO_VERSION = '0.6.8'
BACKEND_NAME = 'mlx'


#: The fine-tune overlay's precision on MLX: unset keeps its linears bf16 (what the
#: fine-tune was trained to); 8 or 4 re-quantizes them (MLX group quantization, group 64)
#: after the fuse, to run as the base's 8-bit dense layers do (CRU-67 speed sweep).
OVERLAY_BITS_ENV = 'DRAMA3_MLX_OVERLAY_BITS'
#: CRU-67: 'backbone' re-quantizes only the backbone's overlay linears; the tower stays bf16.
OVERLAY_SCOPE_ENV = 'DRAMA3_MLX_OVERLAY_SCOPE'
#: CRU-67 sweep only: run the DAC codec in float16 or bfloat16 (unset is fp32).
CODEC_DTYPE_ENV = 'DRAMA3_MLX_CODEC_DTYPE'
#: mlx_weights int4: lay the trained base (the PC's int4 dense + tower) under every voice.
TRAINED_BASE_ENV = 'DRAMA3_MLX_TRAINED_BASE'


#: CRU-67: 'generated' (unset; Owen 2026-12-09 "F sounds fine to me") prompts history with
#: the codes a take was generated from; 'reencode' re-encodes the take's audio, as audio.cpp's
#: previous_takes does.
HISTORY_CODES_ENV = 'DRAMA3_MLX_HISTORY_CODES'


def history_codes() -> str:
    raw = (os.environ.get(HISTORY_CODES_ENV) or 'generated').strip()
    if raw not in ('reencode', 'generated'):
        raise ValueError(f'{HISTORY_CODES_ENV}={raw}: reencode or generated.')
    return raw


def overlay_bits():
    raw = (os.environ.get(OVERLAY_BITS_ENV) or '').strip()
    if not raw or raw in ('0', '16', 'bf16'):
        return None
    value = int(raw)
    if value not in (4, 8):
        raise ValueError(f'{OVERLAY_BITS_ENV}={raw}: 4, 8, or 16 (or unset) for bf16.')
    return value


def swap_capacity() -> int:
    """The rank the adapter wrappers are built at (see SWAP_RANK_ENV)."""
    from . import lora
    raw = (os.environ.get(SWAP_RANK_ENV) or '').strip()
    if not raw:
        return lora.SWAP_RANK_FLOOR
    value = int(raw)
    if value < 1:
        raise ValueError(f'{SWAP_RANK_ENV}={raw}: a rank is at least 1.')
    return value


def forget_voice_caches(model) -> list:
    """Clear whatever caches of per-voice prefill the mlx-audio model keeps (any attribute
    whose name has both 'voice' and 'cache' in it and that can be cleared): a system block
    prefilled through the swapped-out adapter is not the new adapter's. Returns the names."""
    cleared = []
    for name in dir(model):
        low = name.lower()
        if 'voice' in low and 'cache' in low:
            holder = getattr(model, name, None)
            if hasattr(holder, 'clear') and not callable(holder):
                holder.clear()
                cleared.append(name)
    return cleared


def batch_width() -> int:
    raw = (os.environ.get(BATCH_ENV) or '').strip()
    if not raw:
        return 1
    value = int(raw)
    if value < 1:
        raise ValueError(f'{BATCH_ENV}={raw}: a batch is at least 1 row.')
    return value


def cache_limit_gb() -> float:
    raw = (os.environ.get(CACHE_LIMIT_ENV) or '').strip()
    if not raw:
        return CACHE_LIMIT_DEFAULT_GB
    value = float(raw)
    if value < 0:
        raise ValueError(f'{CACHE_LIMIT_ENV}={raw}: a cache limit is not negative.')
    return value


def row_request(request: SpeechRequest, previous_takes=None, history_anchor: bool = False,
                reference_count: int = 0):
    """A SpeechRequest as the batcher's RowRequest (same voice and sampling rules as the
    audio.cpp body). `reference_count` (anchor_layout `references`): the first that many
    previous takes (the real anchors) go in the system block, the rest stay turns."""
    from .mlx_batch import RowRequest
    sampling = dict(request.sampling or {})
    unknown = sorted(set(sampling) - {'temperature', 'top_p', 'top_k'})
    if unknown:
        raise ValueError(
            f'Drama 3 takes temperature, top_p and top_k; the request carried {unknown}.')
    ref_audio = ref_text = None
    voice = request.voice
    if isinstance(voice, ClipsVoice):
        if len(voice.clips) != 1:
            raise ValueError(
                f"Drama 3 voice '{voice.name}' carries {len(voice.clips)} reference clips; "
                'this engine conditions on one.')
        ref_audio = os.path.abspath(voice.clips[0].path)
        ref_text = voice.clips[0].transcript
    elif not isinstance(voice, DefaultVoice):
        raise ValueError(f'Drama 3 takes a reference clip or no reference; got {type(voice).__name__}.')
    seed = request.seed
    if seed is None:
        seed = int(time.time_ns() % (2 ** 31))
    top_k = sampling.get('top_k')
    takes = tuple((str(text), os.path.abspath(path)) for text, path in previous_takes or ())
    count = max(0, int(reference_count or 0))
    return RowRequest(
        text=request.text, seed=int(seed), max_frames=int(request.max_new_tokens),
        temperature=float(sampling.get('temperature', 1.0)),
        top_k=None if top_k is None else int(top_k),
        top_p=float(sampling.get('top_p', 0.9)),
        ref_audio=ref_audio, ref_text=ref_text,
        history=takes[count:], references=takes[:count],
        history_anchor=bool(history_anchor and takes[count:]))


class MlxBatchedBackend:
    """mlx-audio's fish_drama3 model, owned by one thread, batching every caller."""

    #: Earlier takes are laid into a row's prompt as audio.cpp lays them (CRU-62).
    SUPPORTS_HISTORY = True
    #: anchor_layout `references`: the anchors join the system block's references.
    SUPPORTS_ANCHOR_REFERENCES = True

    def __init__(self, *, model_dir: str, width: int, overlay_dir: Optional[str] = None,
                 adapter_dir: Optional[str] = None):
        if not model_dir or not os.path.isfile(os.path.join(model_dir, 'config.json')):
            raise Drama3ServerError(
                f'the Drama 3 MLX weights are not at {model_dir!r} (no config.json). '
                f'Crucible names the directory in {MODEL_ENV}.')
        if overlay_dir and not os.path.isdir(overlay_dir):
            raise Drama3ServerError(f'the Drama 3 fine-tune overlay is not at {overlay_dir}.')
        if adapter_dir and not os.path.isdir(adapter_dir):
            raise Drama3ServerError(f'the Drama 3 LoRA adapter is not at {adapter_dir}.')
        if adapter_dir and overlay_dir:
            raise Drama3ServerError(
                'a Drama 3 voice runs fused (an overlay) or as an adapter, not both: the '
                f'overlay {overlay_dir} already contains the fine-tune {adapter_dir} would add again.')
        self.model_dir = model_dir
        self.overlay_dir = overlay_dir
        self.adapter_dir = adapter_dir
        self.width = int(width)
        self.server_log = None
        self.base_url = None
        self._queue: deque = deque()
        self._lock = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._stopping = False
        self._ready = threading.Event()
        self._failed: Optional[BaseException] = None
        self._model = None
        #: mlx_lora.apply_adapter's result (the wrappers a swap replaces the arrays of).
        self._adapter_state = None
        #: Hot-swap requests, run on the MLX thread while no row is in flight.
        self._control: deque = deque()
        self._in_flight: list = []
        self.stats = {'rows': 0, 'steps': 0, 'row_steps': 0}
        self._batcher = None
        # CRU-67: the codes behind the latest takes, matched to a written take by identity.
        self._recent_codes: "deque" = deque(maxlen=64)

    @property
    def spec(self) -> BackendSpec:
        notes = f'fish_drama3 batched x{self.width} on {os.path.basename(self.model_dir)}'
        if self.overlay_dir:
            notes += f' + overlay {os.path.basename(self.overlay_dir)}'
        if self.adapter_dir:
            notes += f' + LoRA adapter {os.path.basename(self.adapter_dir.rstrip("/"))}'
        return BackendSpec(kind='inprocess', name='mlx-audio', version=MLX_AUDIO_VERSION,
                           notes=notes)

    # ---- lifecycle ----------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stopping = False
        self._failed = None
        self._ready.clear()
        self._thread = threading.Thread(target=self._main, name='drama3-mlx', daemon=True)
        self._thread.start()

    def wait_ready(self, timeout: float) -> bool:
        """True once the model is loaded; raises when the load failed."""
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if self._failed is not None:
                raise Drama3ServerError(
                    f'Drama 3 MLX load failed: {type(self._failed).__name__}: {self._failed}')
            if self._ready.wait(0.5):
                return True
        return False

    def ping(self) -> bool:
        return self._ready.is_set() and self._thread is not None and self._thread.is_alive()

    def stop(self, timeout: float = served.STOP_TIMEOUT_SECONDS) -> None:
        with self._lock:
            self._stopping = True
            self._lock.notify_all()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                raise Drama3ServerError(
                    f'the Drama 3 MLX thread did not stop within {timeout:.0f}s.')
        self._fail_queue(Drama3ServerDown('the Drama 3 MLX backend was stopped.'))
        log('[DRAMA3] MLX backend stopped', flush=True)

    # ---- requests -----------------------------------------------------------------

    def ensure_context(self, needed: int) -> int:
        """MLX has no fixed context (CRU-63): the caches grow with the prompt, so any
        chunk's need is met; memory is the limit."""
        return int(needed)

    #: Send-on-codes (Owen, 2026-12-10): `on_codes` gets the row's codes when it retires,
    #: before the codec decodes them.
    SUPPORTS_EARLY_CODES = True

    @property
    def history_codes(self) -> str:
        return history_codes()

    def note_codes(self, path: str, codes) -> None:
        """A take's codes, known before its audio: later chunks are prompted with them."""
        if self._batcher is not None:
            self._batcher.remember_early_codes(path, codes)

    def speak(self, request: SpeechRequest, *, text_chunk_size: int = 0, previous_takes=None,
              history_anchor: bool = False, on_codes=None, reference_count: int = 0):
        """One chunk, rendered as one row of the running batch. `text_chunk_size` is
        accepted for the audio.cpp surface; a row is always one generation.
        `previous_takes` (CRU-62): (text, wav path) of the chapter's earlier takes; the first
        `reference_count` of them go in the system block (anchor_layout `references`)."""
        row = row_request(request, previous_takes, history_anchor, reference_count)
        if on_codes is not None and history_codes() == 'generated':
            row.on_codes = on_codes
        future: Future = Future()
        row.tag = future
        with self._lock:
            if self._stopping or self._thread is None:
                raise Drama3ServerDown('the Drama 3 MLX backend is not running.')
            if self._failed is not None:
                raise Drama3ServerDown(f'the Drama 3 MLX backend failed: {self._failed}')
            self._queue.append(row)
            self._lock.notify_all()
        result = future.result()
        audio = result.audio
        log(f'[DRAMA3] {len(request.text)} chars -> {len(audio) / served.SAMPLE_RATE:.2f} s '
            f'({result.frames} frames, {result.ended}, row wall {result.wall_s:.2f} s, '
            f'prefill {result.prefill_s:.2f} s, decode {result.decode_s:.2f} s)', flush=True)
        if history_codes() == 'generated':
            self._recent_codes.append((audio, result.codes))
        return audio, served.SAMPLE_RATE

    def note_take(self, path: str, audio) -> bool:
        """A take written to `path` (CRU-67). With DRAMA3_MLX_HISTORY_CODES=generated and
        `audio` being exactly what a row returned, later chunks are prompted with that row's
        codes rather than the codec's re-encoding of the file. True when they will be."""
        if history_codes() != 'generated' or self._batcher is None:
            return False
        for kept, codes in list(self._recent_codes):
            if kept is audio:
                self._batcher.remember_codes(path, codes)
                return True
        return False

    def _pull(self):
        with self._lock:
            if self._stopping or not self._queue:
                return None
            return self._queue.popleft()

    def _idle(self) -> bool:
        """Called by the batcher with no row in flight and nothing to pull: the one place a
        hot swap runs, so an adapter is never replaced under a row."""
        while True:
            self._run_control()
            with self._lock:
                if self._stopping:
                    return False
                if self._queue:
                    return True
                if not self._control:
                    self._lock.wait(1.0)

    # ---- hot swap -----------------------------------------------------------------

    @property
    def swappable(self) -> bool:
        """True when the loaded voice is an adapter over a trained or plain base (not an
        overlay) and the model is up."""
        return bool(self.adapter_dir) and self._adapter_state is not None and self.ping()

    @property
    def adapter_rank_capacity(self) -> int:
        return int(self._adapter_state['rank']) if self._adapter_state else 0

    def swap_adapter(self, adapter_dir: str, timeout: float = 300.0) -> dict:
        """Replace the loaded LoRA adapter with the one in `adapter_dir`, in place: no reload
        of the base, the trained base, the tower or the codec. Runs on the MLX thread between
        requests; refused (`mlx_lora.SwapRefused`, or Drama3ServerError while a row is
        queued or running) with nothing changed, and the caller then reloads. Returns
        {'seconds', 'rank', 'capacity', 'prefixes_dropped', ...}."""
        from .mlx_lora import SwapRefused
        if not adapter_dir or not os.path.isdir(adapter_dir):
            raise SwapRefused(f'the Drama 3 LoRA adapter is not at {adapter_dir!r}.')
        if not self.swappable:
            raise SwapRefused('the loaded voice is not an adapter voice on a running backend')
        future: Future = Future()
        with self._lock:
            if self._stopping or self._thread is None:
                raise Drama3ServerDown('the Drama 3 MLX backend is not running.')
            if self._queue or self._in_flight:
                raise Drama3ServerError(
                    'a Drama 3 adapter is only swapped between requests, and rows are queued '
                    'or running')
            self._control.append((adapter_dir, future))
            self._lock.notify_all()
        return future.result(timeout)

    def _run_control(self) -> None:
        while True:
            with self._lock:
                if not self._control:
                    return
                adapter_dir, future = self._control.popleft()
            try:
                future.set_result(self._swap_now(adapter_dir))
            except BaseException as exc:      # noqa: BLE001 - handed to the waiting caller
                future.set_exception(exc)

    def _swap_now(self, adapter_dir: str) -> dict:
        import mlx.core as mx
        from . import mlx_lora
        started = time.perf_counter()
        say = lambda m: log(f'[DRAMA3] {m}', flush=True)  # noqa: E731
        done = mlx_lora.swap_adapter(self._adapter_state, adapter_dir, log=say)
        mx.eval(self._model.parameters())          # the new arrays exist before the next row
        dropped = self._batcher.forget_prefixes() if self._batcher is not None else 0
        cleared = forget_voice_caches(self._model)
        self.adapter_dir = adapter_dir
        seconds = time.perf_counter() - started
        say(f'adapter swap took {seconds:.2f} s ({dropped} prefix snapshot(s) dropped'
            + (f', caches {cleared} cleared' if cleared else '') + ')')
        return {**done, 'seconds': round(seconds, 3), 'prefixes_dropped': dropped,
                'backend': BACKEND_NAME}

    def _fail_queue(self, exc: BaseException) -> None:
        with self._lock:
            pending, self._queue = list(self._queue), deque()
        for row in pending:
            if not row.tag.done():
                row.tag.set_exception(exc)

    # ---- the MLX thread -------------------------------------------------------------

    def _load(self):
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model
        started = time.monotonic()
        model = load_model(self.model_dir)
        if self.overlay_dir:
            from .mlx_fused import apply_overlay
            apply_overlay(model, self.overlay_dir, bits=overlay_bits(),
                          scope=(os.environ.get(OVERLAY_SCOPE_ENV) or 'all').strip(),
                          log=lambda m: log(f'[DRAMA3] {m}', flush=True))
        if self.adapter_dir:
            from .mlx_lora import apply_adapter
            from . import trained_base
            say = lambda m: log(f'[DRAMA3] {m}', flush=True)  # noqa: E731
            base = trained_base.for_adapter(self.adapter_dir)
            from .lora import load_adapter, trained_on_mlx_build
            if base:
                # The base the LoRA was trained against, under it (Owen, 2026-12-10).
                trained_base.apply(model, base, log=say)
            elif trained_on_mlx_build(load_adapter(self.adapter_dir).meta):
                say('adapter trained on the MLX 4-bit build itself: it runs over that build '
                    'as loaded, no trained base')
            else:
                say("no trained base built for this adapter's pin: it runs over the MLX "
                    'base, which differs from the one it was trained on (base drift)')
            self._adapter_state = apply_adapter(model, self.adapter_dir, log=say,
                                                capacity=swap_capacity())
        elif (os.environ.get(TRAINED_BASE_ENV) or '').strip() == '1':
            # mlx_weights int4 (Owen, 2026-12-11): every voice on the PC's exact int4 dense
            # and tower values, not only adapter voices. Zero-shot on the community 4-bit
            # build sounded angry, as the adapter did over it before the trained base.
            from . import trained_base
            base = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(self.model_dir.rstrip('/')))), trained_base.ROOT_NAME,
                trained_base.key(trained_base.DEFAULT_PIN))
            if not os.path.isfile(os.path.join(base, trained_base.META_FILE)):
                raise RuntimeError(
                    f'mlx_weights int4 needs the trained base at {base}; build it with '
                    '`python -m crucible_higgs.engine.drama3.trained_base build ' + base + '`')
            trained_base.apply(model, base, log=lambda m: log(f'[DRAMA3] {m}', flush=True))
        codec_dtype = (os.environ.get(CODEC_DTYPE_ENV) or '').strip()
        if codec_dtype:
            # CRU-67 sweep: the DAC in half precision (fp32 is mlx-audio's and the default).
            from mlx.utils import tree_map
            dtype = {'float16': mx.float16, 'bfloat16': mx.bfloat16}[codec_dtype]
            model.codec.update(tree_map(
                lambda a: a.astype(dtype) if a.dtype == mx.float32 else a,
                model.codec.parameters()))
            log(f'[DRAMA3] codec weights in {codec_dtype}', flush=True)
        mx.eval(model.parameters())
        mx.set_cache_limit(int(cache_limit_gb() * 2 ** 30))
        log(f'[DRAMA3] MLX model loaded from {self.model_dir} in '
            f'{time.monotonic() - started:.1f}s (active '
            f'{mx.get_active_memory() / 2 ** 30:.1f} GiB, width {self.width})', flush=True)
        return model

    def _main(self) -> None:
        from .mlx_batch import Drama3Batcher
        try:
            self._model = self._load()
        except BaseException as exc:          # noqa: BLE001 - reported to wait_ready
            self._failed = exc
            return
        self._ready.set()
        batcher = Drama3Batcher(self._model, self.width)
        self._batcher = batcher
        in_flight = self._in_flight
        flight_lock = threading.Lock()   # retire may run on the decode thread (CRU-67)

        def pull():
            row = self._pull()
            if row is not None:
                with flight_lock:
                    in_flight.append(row)
            return row

        def retire(result):
            future = result.request.tag
            with flight_lock:
                in_flight[:] = [row for row in in_flight if row is not result.request]
            self.stats['rows'] += 1
            self.stats['steps'] = batcher.steps
            self.stats['row_steps'] = batcher.row_steps
            self.stats['prefill_s'] = round(batcher.time_prefill, 1)
            self.stats['decode_s'] = round(batcher.time_decode, 1)
            self.stats['encode_s'] = round(batcher.time_encode, 1)
            self.stats['prefix_hits'] = batcher.prefix_hits
            self.stats['history_codes_reused'] = batcher.history_codes_reused
            if future.done():
                return
            if result.error is not None:
                future.set_exception(Drama3ServerError(
                    f'Drama 3 MLX decode failed: {result.error}'))
            else:
                future.set_result(result)

        while not self._stopping:
            try:
                batcher.run(pull, retire, should_stop=lambda: self._stopping, idle=self._idle)
            except BaseException as exc:      # noqa: BLE001 - every waiting caller gets it
                log(f'[DRAMA3] MLX batch failed: {type(exc).__name__}: {exc}', flush=True)
                failure = Drama3ServerError(f'Drama 3 MLX batch failed: {exc}')
                for row in in_flight:
                    if not row.tag.done():
                        row.tag.set_exception(failure)
                in_flight.clear()
            self.stats['steps'] = batcher.steps
            self.stats['row_steps'] = batcher.row_steps
        for row in in_flight:
            if not row.tag.done():
                row.tag.set_exception(Drama3ServerDown('the Drama 3 MLX backend was stopped.'))
        self._model = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:                     # noqa: BLE001 - nothing left to free
            pass

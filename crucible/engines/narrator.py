from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from .. import envpatches, procgroup, stallguard
from ..accelerator import proc_entries
from ..errors import EngineError, JobCancelled
from ..narratorengines import (
    DOCUMENT_READERS,
    DRAMA3,
    HIGGS_V3,
    VOICES_PULL_COMMAND,
    VoicesDocumentView,
)
from .base import SubprocessEngine, find_free_port

WORKER_ROOT = Path(__file__).resolve().parent.parent / "jobs" / "tts" / "higgs"
WORKER_PACKAGE = "crucible_higgs"
MODULE = f"{WORKER_PACKAGE}.serve"

ENGINE_VARIABLE = "NARRATOR_ENGINE"

STACK_VARIABLE = "HIGGS_STACK"
MAX_NUM_SEQS_VARIABLE = "HIGGS_MAX_NUM_SEQS"

MEM_FRACTION_VARIABLE = "HIGGS_SGL_MEM_FRACTION"

CONTEXT_LENGTH_VARIABLE = "HIGGS_CONTEXT_LENGTH"

STALL_GUARD_VARIABLE = stallguard.ENV_VARIABLE

# Drama 3 (CRU-54): the audiocpp_server the worker starts, the port it binds, and the root
# its reference and prefill caches persist under (crucible_higgs.engine.drama3).
AUDIOCPP_SERVER_VARIABLE = "DRAMA3_AUDIOCPP_SERVER"
DRAMA3_PORT_VARIABLE = "DRAMA3_PORT"
DRAMA3_CACHE_DIR_VARIABLE = "DRAMA3_CACHE_DIR"
DRAMA3_SERVER_LOG_VARIABLE = "DRAMA3_SERVER_LOG"

# Drama 3 batched in-process on MLX (CRU-60, `[tts.drama3] serving_env = "mlx"`): the
# worker's backend choice, the mlx-audio weights directory and the batch width
# (crucible_higgs.engine.drama3.mlx_served).
DRAMA3_BACKEND_VARIABLE = "DRAMA3_BACKEND"
DRAMA3_MLX_MODEL_VARIABLE = "DRAMA3_MLX_MODEL"
DRAMA3_MLX_BATCH_VARIABLE = "DRAMA3_MLX_BATCH"


@dataclass(frozen=True)
class Drama3Mlx:
    """What a Drama 3 worker on the MLX backend is started with."""

    model_dir: Path
    width: int
    #: CRU-67: a fused fine-tune's overlay precision on MLX: 16 or None keeps bf16; 8 or 4
    #: re-quantizes it after the fuse (DRAMA3_MLX_OVERLAY_BITS), the backbone only or all
    #: of it (`overlay_scope`, DRAMA3_MLX_OVERLAY_SCOPE).
    overlay_bits: int | None = None
    overlay_scope: str | None = None
    #: CRU-67: history as generated codes or re-encoded audio (DRAMA3_MLX_HISTORY_CODES).
    history_codes: str | None = None
    #: mlx_weights int4: the trained base (the PC's int4 dense + tower) under every voice
    #: (DRAMA3_MLX_TRAINED_BASE).
    trained_base: bool = False

@dataclass(frozen=True)
class Drama3Sgl:
    """What a Drama 3 worker on sglang-omni 0.2.0 is started with (CRU-56, cuda-linux)."""

    #: The env the worker runs in, which is also the server's (tts-higgs-v3-sgl020).
    env_prefix: Path
    #: The voice's cuda-linux weights: the int4 base, or a fine-tune's overlay directory.
    model_dir: Path
    #: The directory with Fish's codec.pth (the int4 base's).
    codec_dir: Path
    #: sglang's max_running_requests, the render width.
    width: int
    #: History as the generated codes (the drama3-codes-out patch) or re-encoded audio.
    history_codes: str | None = None
    #: A LoRA adapter directory the server applies over `model_dir` (the plain int4 base):
    #: the env patch sglang-omni-drama3-lora is then required before the server starts.
    lora_dir: Path | None = None


DRAMA3_SGL_ENV_VARIABLE = "DRAMA3_SGL_ENV"
DRAMA3_SGL_MODEL_VARIABLE = "DRAMA3_SGL_MODEL"
DRAMA3_SGL_CODEC_VARIABLE = "DRAMA3_SGL_CODEC"
DRAMA3_SGL_PORT_VARIABLE = "DRAMA3_SGL_PORT"
DRAMA3_SGL_WIDTH_VARIABLE = "DRAMA3_SGL_WIDTH"

STACK_ENV_PREFIX_VARIABLE: dict[str, str] = {
    "sglang-omni": "HIGGS_SGL_ENV",
}
STACK_LAUNCH_BINARY: dict[str, str] = {
    "sglang-omni": "sgl-omni",
}
STACK_PORT_VARIABLE: dict[str, str] = {
    "sglang-omni": "HIGGS_SGL_PORT",
}


OWNER_MARKER_VARIABLE = "NARRATOR_HIGGS3_OWNER"
LAUNCHED_SERVER_GRACE_SECONDS = 180.0
LAUNCHED_SERVER_POLL_SECONDS = 1.0


def processes_launched_by(owner_pid: int) -> frozenset[int]:
    marker = f"{OWNER_MARKER_VARIABLE}={owner_pid}".encode()
    found = set()
    for pid, entry in proc_entries():
        try:
            environ = (entry / "environ").read_bytes()
        except OSError:
            continue
        if marker in environ.split(b"\0"):
            found.add(pid)
    return frozenset(found)


def _wait_until_gone(owner_pid: int, seconds: float) -> frozenset[int]:
    deadline = time.monotonic() + seconds
    while True:
        left = processes_launched_by(owner_pid)
        if not left or time.monotonic() >= deadline:
            return left
        time.sleep(LAUNCHED_SERVER_POLL_SECONDS)


def env_prefix_variable_for(serving_stack: str) -> str:
    variable = STACK_ENV_PREFIX_VARIABLE.get(serving_stack)
    if variable is None:
        raise EngineError(
            f"no env-prefix variable for serving stack {serving_stack!r}; this "
            f"build knows {sorted(STACK_ENV_PREFIX_VARIABLE)}. Each launcher "
            "reads only its own name for the prefix it runs out of, and the "
            "SGLang one DEFAULTS to a conda env rather than refusing — so a "
            "guess here is a server started out of a directory nobody named"
        )
    return variable


MLX_BATCH_VARIABLE = "NARRATOR_HIGGS3_MLX_BATCH"
MLX_MEM_BUDGET_VARIABLE = "NARRATOR_HIGGS3_MLX_MEM_BUDGET_GB"
MLX_CACHE_LIMIT_VARIABLE = "HIGGS_MLX_CACHE_LIMIT_GB"

HIGGS_V3_MLX_WEIGHTS_GB = 8.5


@dataclass(frozen=True)
class MlxTier:
    name: str
    min_total_mib: int
    width: int
    mem_budget_gb: float
    cache_limit_gb: float


MLX_TIERS: dict[str, tuple[MlxTier, ...]] = {
    HIGGS_V3: (
        MlxTier("extreme", 60_000, 64, 42.0, 8.0),
        MlxTier("fast", 44_000, 72, 34.0, 8.0),
        MlxTier("moderate", 28_000, 48, 22.0, 6.0),
        MlxTier("light", 0, 24, 13.0, 3.0),
    ),
}


def mlx_render_profile(narrator_engine: str, total_bytes: int) -> MlxTier:
    rows = MLX_TIERS.get(narrator_engine)
    if rows is None:
        raise EngineError(
            f"no measured MLX render tiers for narrator engine "
            f"{narrator_engine!r}; this build knows {sorted(MLX_TIERS)}. "
            f"{MLX_BATCH_VARIABLE} is the width narrator's in-process backend "
            "batches at and it defaults to 1 — one chunk at a time — so "
            "leaving it unset is a measured 7x, not a safe fallback"
        )
    if not isinstance(total_bytes, int) or total_bytes <= 0:
        raise EngineError(
            f"cannot choose an MLX render tier for {narrator_engine!r} from "
            f"total_bytes={total_bytes!r}: the tier is a BAND of this "
            f"machine's own memory ({MLX_BATCH_VARIABLE} and "
            f"{MLX_MEM_BUDGET_VARIABLE} come out of the same row), and "
            "`accelerator.probe_unified_memory` is what reads it. A machine "
            "whose memory could not be read gets no row — the 64 GB Mac's is "
            "not a safe stand-in for a 16 GB one"
        )
    total_mib = round(total_bytes / (1024 * 1024))
    for row in rows:
        if total_mib >= row.min_total_mib:
            break
    else:
        raise EngineError(
            f"the {narrator_engine!r} MLX tier table has no row for "
            f"{total_mib} MiB; its last row must have a floor of 0"
        )
    headroom = row.mem_budget_gb - HIGGS_V3_MLX_WEIGHTS_GB - row.cache_limit_gb
    if headroom <= 0:
        raise EngineError(
            f"the {narrator_engine!r} MLX tier {row.name!r} budgets "
            f"{row.mem_budget_gb:g} GB, which cannot hold "
            f"{HIGGS_V3_MLX_WEIGHTS_GB:g} GB of weights plus a "
            f"{row.cache_limit_gb:g} GB pinned buffer cache "
            f"({MLX_CACHE_LIMIT_VARIABLE}) — narrator refuses that sum at load "
            "and there is no KV left to batch with"
        )
    return row

QUIT_GRACE_SECONDS = 210.0

POLL_SECONDS = 0.5

READER_JOIN_SECONDS = POLL_SECONDS * 4

CANCEL_GRACE_SECONDS = 120.0

LOAD_SILENCE_TIMEOUT_SECONDS = 900.0


def higgs_env_prefix(python: Path, serving_stack: str) -> Path:
    variable = env_prefix_variable_for(serving_stack)
    binary = STACK_LAUNCH_BINARY[serving_stack]
    root = Path(python).parent.parent
    if (root / "bin" / binary).exists():
        return root
    if (root / "pyvenv.cfg").is_file():
        return root
    if (root / "conda-meta").is_dir():
        return root
    raise EngineError(
        f"{variable} is the prefix narrator's server runs out of, "
        f"and {root} — the prefix of the tts env python {python} — is not "
        f"one: it carries no bin/{binary}, no pyvenv.cfg (a venv) "
        "and no conda-meta/ (a conda env). narrator's launch script builds "
        f"CUDA_HOME, PATH, LD_LIBRARY_PATH and the {binary} binary from that "
        "prefix and refuses when it is unset"
    )


class EngineWouldNotStop(EngineError):
    ...


@dataclass(frozen=True)
class _Garbled:
    line: str


class _Ended:
    ...


_ENDED = _Ended()


class NarratorEngine(SubprocessEngine):
    env_job_type = "tts"

    pull_command = VOICES_PULL_COMMAND

    binds_a_port = False

    def __init__(
        self,
        narrator_engine: str,
        python: Path,
        log_path: Path,
        *,
        serving_stack: str | None,
        max_num_seqs: int | None,
        mem_fraction: float | None,
        context_length: int | None,
        stall_guard: str | None,
        voices: VoicesDocumentView | None,
        mlx_total_bytes: int | None,
        audiocpp_server: Path | None = None,
        drama3_cache_dir: Path | None = None,
        drama3_mlx: Drama3Mlx | None = None,
        drama3_sgl: Drama3Sgl | None = None,
        drama3_stall_guard_s: float | None = None,
    ) -> None:
        super().__init__(python=python, log_path=log_path)
        if drama3_mlx is not None and narrator_engine != DRAMA3:
            raise EngineError(
                f"{narrator_engine!r} was given the Drama 3 MLX backend; only "
                f"{DRAMA3!r} runs on it"
            )
        if drama3_mlx is not None and audiocpp_server is not None:
            raise EngineError(
                "a Drama 3 worker runs on audio.cpp or on MLX, not both: it was given "
                "audio.cpp's server and the MLX backend"
            )
        if drama3_sgl is not None and (narrator_engine != DRAMA3 or drama3_mlx is not None
                                       or audiocpp_server is not None):
            raise EngineError(
                "a Drama 3 worker on sglang runs neither MLX nor audio.cpp, and only "
                f"{DRAMA3!r} runs on it"
            )
        self._drama3_mlx = drama3_mlx
        self._drama3_sgl = drama3_sgl
        self._drama3_stall_guard_s = drama3_stall_guard_s
        self._narrator_engine = narrator_engine
        self._serving_stack = serving_stack
        self._max_num_seqs = max_num_seqs
        self._mem_fraction = mem_fraction
        self._context_length = context_length
        if narrator_engine == HIGGS_V3:
            if stall_guard is None:
                raise EngineError(
                    f"cannot start {self.name} "
                    f"without {STALL_GUARD_VARIABLE}: Crucible states the Higgs "
                    "stall guard on every load, on both arms, and an unset "
                    "variable is the guard OFF on the server and in narrator's "
                    "MLX loop alike. It comes from the voice manifest's "
                    "[voice.serving].stall_guard (absent = the default guard, "
                    "false = \"off\")"
                )
            try:
                stallguard.parse_env(stall_guard)
            except stallguard.StallGuardError as exc:
                raise EngineError(f"cannot start {self.name}: {exc}") from exc
        elif stall_guard is not None:
            raise EngineError(
                f"{self.name} was given {STALL_GUARD_VARIABLE}="
                f"{stall_guard!r}, but only {HIGGS_V3!r} reads it"
            )
        self._stall_guard = stall_guard
        if narrator_engine in DOCUMENT_READERS:
            if voices is None:
                raise EngineError(
                    f"cannot start {self.name} without a voices document: "
                    f"narrator resolves a {narrator_engine} voice by name in the "
                    "NARRATOR_HIGGS_VOICES document and refuses a modelDir on the "
                    "load message, on the served arm and the MLX arm alike. "
                    "crucible/narratorvoices.py writes it from the voice "
                    "manifest and the pulled weights at every load"
                )
        elif voices is not None:
            raise EngineError(
                f"{self.name} was given a voices document ({voices.path}), but "
                f"only {sorted(DOCUMENT_READERS)} resolve a voice by name in one; "
                "any other engine takes its weights on the load message"
            )
        self._voices = voices
        if narrator_engine == DRAMA3 and drama3_mlx is not None:
            if not (drama3_mlx.model_dir / "config.json").is_file():
                raise EngineError(
                    f"cannot start {self.name} on MLX: the Drama 3 MLX weights are not "
                    f"at {drama3_mlx.model_dir}. Run `crucible install tts "
                    f"--narrator-engine {DRAMA3}-mlx`, which pulls them"
                )
            if drama3_mlx.width < 1:
                raise EngineError(f"a Drama 3 MLX batch is at least 1 row, not {drama3_mlx.width}")
        elif narrator_engine == DRAMA3 and drama3_sgl is not None:
            if not (drama3_sgl.model_dir / "config.json").is_file():
                raise EngineError(
                    f"cannot start {self.name} on sglang: no Drama 3 model directory at "
                    f"{drama3_sgl.model_dir}"
                )
            if not (drama3_sgl.codec_dir / "codec.pth").is_file():
                raise EngineError(
                    f"cannot start {self.name} on sglang: no codec.pth in "
                    f"{drama3_sgl.codec_dir}"
                )
            if drama3_sgl.width < 1:
                raise EngineError(f"a Drama 3 sglang width is at least 1, not {drama3_sgl.width}")
        elif narrator_engine == DRAMA3:
            if audiocpp_server is None:
                raise EngineError(
                    f"cannot start {self.name} without audio.cpp's server: Drama 3 "
                    "runs in audiocpp_server, which `crucible install tts` places "
                    "under tools/bin (hosttools.ensure_audiocpp)"
                )
            if not audiocpp_server.is_file():
                raise EngineError(
                    f"cannot start {self.name}: audio.cpp's server is not at "
                    f"{audiocpp_server}. Run `crucible install tts --narrator-engine "
                    f"{DRAMA3}` (or `crucible env tools`), which places it"
                )
        elif audiocpp_server is not None:
            raise EngineError(
                f"{self.name} was given audio.cpp's server ({audiocpp_server}), but "
                f"only {DRAMA3!r} runs in it"
            )
        self._audiocpp_server = audiocpp_server
        self._drama3_cache_dir = drama3_cache_dir
        if narrator_engine == HIGGS_V3 and serving_stack is not None:
            if max_num_seqs is None:
                raise EngineError(
                    f"cannot start {self.name} on the {serving_stack} stack "
                    f"without {MAX_NUM_SEQS_VARIABLE}: it is stage 0's "
                    "admission width and the width of narrator's own batch, "
                    "and narrator refuses it by name "
                    "(v3_served.serve_concurrency). It comes from the voice "
                    "manifest's [voice.serving].max_num_seqs"
                )
            if max_num_seqs < 1:
                raise EngineError(
                    f"{MAX_NUM_SEQS_VARIABLE}={max_num_seqs} for {self.name} "
                    "must be at least 1"
                )
            try:
                self._env_prefix: Path | None = higgs_env_prefix(
                    python, serving_stack)
            except EngineError as refusal:
                raise EngineError(
                    f"cannot start {self.name}: {refusal}"
                ) from refusal
        elif serving_stack is not None:
            raise EngineError(
                f"{self.name} was given serving_stack={serving_stack!r}, but "
                f"only {HIGGS_V3!r} starts a server underneath narrator and "
                "reads the HIGGS_* variables. Either the env recipe installed "
                "a stack this engine cannot use, or jobenv.tts_env named one "
                "it should not have"
            )
        else:
            self._env_prefix = None
        if narrator_engine == HIGGS_V3 and serving_stack is None:
            if mlx_total_bytes is None:
                raise EngineError(
                    f"cannot start {self.name} on the in-process arm without "
                    "the machine's total memory: the batch width "
                    f"({MLX_BATCH_VARIABLE}) and the budget it is narrowed "
                    f"against ({MLX_MEM_BUDGET_VARIABLE}) come out of ONE "
                    "measured row chosen by that figure, and narrator's own "
                    "defaults for them are 1 — one chunk at a time, a measured "
                    "7x — and 42 GB, which is a 64 GB machine's number. "
                    "`accelerator.probe_unified_memory` reads it and "
                    "`jobs.tts.common.occupy_voice` passes it"
                )
            self._mlx_tier: MlxTier | None = mlx_render_profile(
                narrator_engine, mlx_total_bytes
            )
        else:
            if mlx_total_bytes is not None:
                raise EngineError(
                    f"{self.name} was given mlx_total_bytes={mlx_total_bytes}, "
                    "but only the in-process arm (a higgs-v3 engine whose env "
                    "starts no serving stack) sizes a batch from this "
                    "machine's memory. A served narrator's memory is its "
                    "launcher's GPU fractions"
                )
            self._mlx_tier = None
        self._writer = threading.Lock()
        self._inbox: queue.Queue[dict[str, Any] | _Garbled | _Ended] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._ready_message: dict[str, Any] | None = None

    def start(
        self, model_dir: Path, served_name: str, port: int, args: list[str]
    ) -> None:
        if self._env_prefix is not None and self._python.is_file():
            self._require_patched(self._env_prefix)
        if self._drama3_sgl is not None and self._python.is_file():
            self._require_drama3_patched(self._drama3_sgl.env_prefix)
        super().start(model_dir, served_name, port, args)

    def _require_drama3_patched(self, env_dir: Path) -> None:
        """CRU-56: the Drama 3 env patches, applied here when one is missing (a release
        that adds a patch reaches an env built before it)."""
        try:
            lora = self._drama3_sgl is not None and self._drama3_sgl.lora_dir is not None
            envpatches.ensure_applied(
                (envpatches.DRAMA3_SGL_PATCHES + envpatches.DRAMA3_LORA_PATCHES
                 if lora else envpatches.DRAMA3_SGL_PATCHES),
                env_dir,
                self._python,
                scripts_dir=envpatches.TTS_SCRIPTS_DIR,
            )
        except envpatches.PatchError as exc:
            raise EngineError(
                f"tts_env_unpatched: {self.name} will not start Drama 3's sglang-omni "
                f"server out of {env_dir}: {exc}. Run `crucible env patch tts` and load "
                "again"
            ) from exc

    def _require_patched(self, env_dir: Path) -> None:
        try:
            envpatches.ensure_applied(
                envpatches.STALL_GUARD_PATCHES,
                env_dir,
                self._python,
                scripts_dir=envpatches.TTS_SCRIPTS_DIR,
            )
        except envpatches.PatchError as exc:
            raise EngineError(
                f"tts_env_unpatched: {self.name} will not start the "
                f"{self._serving_stack} server out of {env_dir}: {exc}. The "
                f"server reads {STALL_GUARD_VARIABLE} only through Crucible's "
                "env patch, so an unpatched server would take the variable "
                "and render with no guard at all; run `crucible env patch tts` "
                "(or `crucible install tts --narrator-engine "
                f"{self._narrator_engine}`) and load again"
            ) from exc

    @property
    def name(self) -> str:
        return f"narrator ({self._narrator_engine})"

    @property
    def narrator_engine(self) -> str:
        return self._narrator_engine

    @property
    def base_url(self) -> str:
        raise EngineError(
            f"{self.name} has no base url: its wire is newline-delimited JSON "
            "over stdin and stdout, not HTTP. Talk to it through this engine "
            "object (docs/internals/voices.md, \"The narrator engine\")"
        )

    def command(
        self, model_dir: Path, served_name: str, port: int, args: list[str]
    ) -> list[str]:
        entry = WORKER_ROOT / WORKER_PACKAGE / "serve" / "__main__.py"
        if not entry.is_file():
            raise EngineError(
                f"cannot start {self.name}: Crucible's Higgs worker is not at "
                f"{entry}. It ships inside the crucible package "
                "(crucible/jobs/tts/higgs/), so an install without it is a broken "
                "install, not a missing env"
            )
        return [str(self._python), "-m", MODULE]

    def environment(self) -> dict[str, str]:
        environment = {
            ENGINE_VARIABLE: self._narrator_engine,
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(WORKER_ROOT),
        }
        if self._env_prefix is not None:
            assert self._serving_stack is not None
            assert self._max_num_seqs is not None
            environment[STACK_VARIABLE] = self._serving_stack
            environment[env_prefix_variable_for(self._serving_stack)] = str(
                self._env_prefix
            )
            environment[MAX_NUM_SEQS_VARIABLE] = str(self._max_num_seqs)
            port_variable = STACK_PORT_VARIABLE.get(self._serving_stack)
            if port_variable is not None:
                environment[port_variable] = str(find_free_port())
        if self._mem_fraction is not None:
            environment[MEM_FRACTION_VARIABLE] = f"{self._mem_fraction:g}"
        if self._context_length is not None:
            environment[CONTEXT_LENGTH_VARIABLE] = str(self._context_length)
        if self._stall_guard is not None:
            environment[STALL_GUARD_VARIABLE] = self._stall_guard
        if self._mlx_tier is not None:
            environment[MLX_BATCH_VARIABLE] = str(self._mlx_tier.width)
            environment[MLX_MEM_BUDGET_VARIABLE] = f"{self._mlx_tier.mem_budget_gb:g}"
            environment[MLX_CACHE_LIMIT_VARIABLE] = (
                f"{self._mlx_tier.cache_limit_gb:g}"
            )
        if self._voices is not None:
            environment.update(self._voices.environment())
        if self._audiocpp_server is not None:
            environment[AUDIOCPP_SERVER_VARIABLE] = str(self._audiocpp_server)
            environment[DRAMA3_PORT_VARIABLE] = str(find_free_port())
            log_path = Path(self.log_path)
            environment[DRAMA3_SERVER_LOG_VARIABLE] = str(
                log_path.with_name(f"{log_path.stem}-audiocpp{log_path.suffix or '.log'}")
            )
            if self._drama3_cache_dir is not None:
                environment[DRAMA3_CACHE_DIR_VARIABLE] = str(self._drama3_cache_dir)
        if self._narrator_engine == DRAMA3 and self._drama3_stall_guard_s is not None:
            environment["DRAMA3_STALL_GUARD_S"] = f"{self._drama3_stall_guard_s:g}"
        if self._drama3_mlx is not None:
            environment[DRAMA3_BACKEND_VARIABLE] = "mlx"
            environment[DRAMA3_MLX_MODEL_VARIABLE] = str(self._drama3_mlx.model_dir)
            environment[DRAMA3_MLX_BATCH_VARIABLE] = str(self._drama3_mlx.width)
            if self._drama3_mlx.overlay_bits:
                environment["DRAMA3_MLX_OVERLAY_BITS"] = str(self._drama3_mlx.overlay_bits)
            if self._drama3_mlx.overlay_scope:
                environment["DRAMA3_MLX_OVERLAY_SCOPE"] = self._drama3_mlx.overlay_scope
            if self._drama3_mlx.history_codes:
                environment["DRAMA3_MLX_HISTORY_CODES"] = self._drama3_mlx.history_codes
            if self._drama3_mlx.trained_base:
                environment["DRAMA3_MLX_TRAINED_BASE"] = "1"
        if self._drama3_sgl is not None:
            environment[DRAMA3_BACKEND_VARIABLE] = "sglang"
            environment[DRAMA3_SGL_ENV_VARIABLE] = str(self._drama3_sgl.env_prefix)
            environment[DRAMA3_SGL_MODEL_VARIABLE] = str(self._drama3_sgl.model_dir)
            environment[DRAMA3_SGL_CODEC_VARIABLE] = str(self._drama3_sgl.codec_dir)
            environment[DRAMA3_SGL_WIDTH_VARIABLE] = str(self._drama3_sgl.width)
            if self._drama3_sgl.history_codes:
                environment["DRAMA3_HISTORY_CODES"] = self._drama3_sgl.history_codes
            environment[DRAMA3_SGL_PORT_VARIABLE] = str(find_free_port())
            log_path = Path(self.log_path)
            environment[DRAMA3_SERVER_LOG_VARIABLE] = str(
                log_path.with_name(f"{log_path.stem}-sglang{log_path.suffix or '.log'}")
            )
        return environment

    def stdio(self, log_handle: Any) -> dict[str, Any]:
        return {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": log_handle,
            "text": True,
            "encoding": "utf-8",
            "errors": "strict",
            "bufsize": 1,
        }


    def attach(self, process: subprocess.Popen[Any]) -> None:
        self._ready_message = None
        self._reader = threading.Thread(
            target=self._pump,
            args=(process.stdout,),
            name=f"narrator-stdout-{self._narrator_engine}",
            daemon=True,
        )
        self._reader.start()

    def _pump(self, stream: Any) -> None:
        try:
            for line in stream:
                text = line.strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except json.JSONDecodeError:
                    self._inbox.put(_Garbled(text))
                    continue
                if not isinstance(message, dict) or not isinstance(
                    message.get("type"), str
                ):
                    self._inbox.put(_Garbled(text))
                    continue
                if message["type"] == "ready" and self._ready_message is None:
                    self._ready_message = message
                    continue
                self._inbox.put(message)
        except (ValueError, OSError):
            pass
        finally:
            self._inbox.put(_ENDED)

    def detach(self) -> None:
        process = self._process
        if process is not None and process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        reader = self._reader
        if reader is not None:
            reader.join(timeout=READER_JOIN_SECONDS)
        if (
            process is not None
            and process.stdout is not None
            and (reader is None or not reader.is_alive())
        ):
            try:
                process.stdout.close()
            except OSError:
                pass
        self._reader = None
        self._ready_message = None
        while True:
            try:
                self._inbox.get_nowait()
            except queue.Empty:
                break


    def announced_ready(self) -> str | None:
        message = self._ready_message
        if message is None:
            return None
        return (
            f"{self.name} is ready on {message.get('device')} "
            f"(backend {message.get('backend')})"
        )

    def announces_item_take(self) -> bool:
        message = self._ready_message
        if message is None:
            return False
        return message.get("itemTake") is True

    def readiness_description(self) -> str:
        return "print a ready line on stdout"


    def send(self, message: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise EngineError(
                f"{self.name} is not running, so there is nothing to send to it"
            )
        line = json.dumps(message, ensure_ascii=False) + "\n"
        with self._writer:
            try:
                process.stdin.write(line)
                process.stdin.flush()
            except (BrokenPipeError, ValueError, OSError) as exc:
                code = process.poll()
                if code is not None:
                    raise EngineError(
                        f"{self.name} exited {code} and could not be sent a "
                        f"{message.get('action')!r}. " + self.log_report()
                    ) from None
                raise EngineError(
                    f"could not write to {self.name}: {exc}. " + self.log_report()
                ) from None

    def converse(
        self,
        message: dict[str, Any],
        *,
        terminal: frozenset[str],
        silence_timeout: float,
        cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[dict[str, Any]]:
        self.send(message)
        return self._until(terminal, silence_timeout, cancelled)

    def _until(
        self,
        terminal: frozenset[str],
        silence_timeout: float,
        cancelled: Callable[[], bool] | None,
    ) -> Iterator[dict[str, Any]]:
        process = self._process
        if process is None:
            raise EngineError(f"{self.name} is not running")
        deadline = time.monotonic() + silence_timeout
        cancel_sent = False
        cancel_deadline = 0.0
        while True:
            if cancelled is not None and cancelled() and not cancel_sent:
                self.send({"action": "cancel"})
                cancel_sent = True
                cancel_deadline = time.monotonic() + CANCEL_GRACE_SECONDS
            if cancel_sent and time.monotonic() >= cancel_deadline:
                raise EngineWouldNotStop(
                    f"{self.name} was sent a cancel {CANCEL_GRACE_SECONDS:.0f}s "
                    "ago and has not finished what it was doing. Its stdin "
                    "reader sets a flag the moment a cancel lands, so an engine "
                    "still working after this long is one whose rendering arm "
                    "does not read that flag — this is the wire's contract "
                    "being broken, not a slow render. " + self.log_report()
                )
            try:
                item = self._inbox.get(timeout=POLL_SECONDS)
            except queue.Empty:
                code = process.poll()
                if code is not None:
                    raise EngineError(
                        f"{self.name} exited {code} in the middle of a request. "
                        + self.log_report()
                    )
                if time.monotonic() >= deadline:
                    raise EngineError(
                        f"{self.name} said nothing at all for "
                        f"{silence_timeout:.0f}s. " + self.log_report()
                    )
                continue

            deadline = time.monotonic() + silence_timeout

            if isinstance(item, _Ended):
                raise EngineError(
                    f"{self.name} closed its stdout in the middle of a request "
                    f"(exit {process.poll()}). " + self.log_report()
                )
            if isinstance(item, _Garbled):
                raise EngineError(
                    f"{self.name} wrote a line to stdout that is not a protocol "
                    f"message: {item.line[:300]!r}. stdout carries the wire and "
                    "nothing else; narrator's own diagnostics belong on stderr, "
                    f"which is {self.log_path}"
                )
            if item["type"] == "error":
                raise EngineError(
                    f"{self.name} refused the request: "
                    f"{item.get('message', '(no message)')}"
                )
            yield item
            if item["type"] in terminal:
                if cancel_sent:
                    raise JobCancelled(f"{self.name} was cancelled mid-request")
                return


    def adopt_voices(self, voices: VoicesDocumentView) -> None:
        """Take a rewritten voices document (the file narrator re-reads at each load) as this
        engine's: a hot swap to another adapter voice names that voice in it, and `load`
        checks the weights directory against what this object holds."""
        if self._voices is None:
            raise EngineError(f"{self.name} resolves no voice by name; it has no document")
        self._voices = voices

    def load(
        self,
        *,
        voice: str,
        weights_dir: Path,
        warm: bool,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "action": "load",
            "voice": voice,
            "warm": warm,
        }
        if self._voices is None:
            request["modelDir"] = str(weights_dir)
        else:
            named = self._voices.weights_for(voice)
            if named != weights_dir:
                raise EngineError(
                    f"{self.name} was asked to load {voice!r} from {weights_dir}, "
                    f"but {self._voices.path} names {named} for it. The document "
                    "is what narrator reads; two directories for one voice is a "
                    "load nobody can vouch for"
                )
        loaded: dict[str, Any] | None = None
        for message in self.converse(
            request,
            terminal=frozenset({"loaded"}),
            silence_timeout=LOAD_SILENCE_TIMEOUT_SECONDS,
        ):
            if message["type"] == "loaded":
                loaded = message
            elif on_progress is not None:
                on_progress(f"{self.name}: {message['type']} {message}")
        if loaded is None:
            raise EngineError(f"{self.name} ended its load without a loaded line")
        return loaded


    @property
    def pids(self) -> frozenset[int]:
        process = self._process
        if process is None:
            return frozenset()
        found = super().pids | processes_launched_by(process.pid)
        if self._audiocpp_server is not None and process.poll() is None:
            # Drama 3's audiocpp_server is a child in narrator's own group (it starts its own
            # session, so the group id is its pid): what the measuring watch must count.
            found |= frozenset(procgroup.group_members(process.pid))
        return found

    @property
    def stop_budget_seconds(self) -> float:
        return (
            QUIT_GRACE_SECONDS
            + READER_JOIN_SECONDS
            + super().stop_budget_seconds
            + 2 * (LAUNCHED_SERVER_GRACE_SECONDS + LAUNCHED_SERVER_POLL_SECONDS)
        )

    def stop(self) -> None:
        process = self._process
        owner = None if process is None else process.pid
        self._quit_narrator()
        if owner is not None:
            self._outlive_launched_servers(owner)

    def _outlive_launched_servers(self, owner: int) -> None:
        left = _wait_until_gone(owner, LAUNCHED_SERVER_GRACE_SECONDS)
        if not left:
            return
        unsignalled = procgroup.ask_groups_to_stop(left)
        left = _wait_until_gone(owner, LAUNCHED_SERVER_GRACE_SECONDS)
        if left:
            pids = " ".join(str(pid) for pid in sorted(left))
            refused = (
                f" Crucible could not signal pids {sorted(unsignalled)}."
                if unsignalled
                else ""
            )
            raise EngineError(
                f"{self.name}: the server narrator launched is still running "
                f"(pids {sorted(left)}) {2 * LAUNCHED_SERVER_GRACE_SECONDS:.0f}s "
                f"after narrator stopped, and did not exit on SIGTERM.{refused} "
                "Crucible does not SIGKILL a process holding CUDA: stop it with "
                f"`kill {pids}` (never -9) and load again. Its log is "
                f"{self.log_path}"
            )

    def _quit_narrator(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            try:
                self.send({"action": "quit"})
            except EngineError:
                pass
            else:
                try:
                    process.wait(timeout=QUIT_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
        super().stop()

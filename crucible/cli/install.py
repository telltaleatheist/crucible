from __future__ import annotations

import argparse
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .. import (
    capabilitywords,
    drama3mlx,
    hosttools,
    interpreter,
    jobenv,
    llamacpp,
    packages,
    verdict,
    weights,
)
from ..backend import CUDA_LINUX, LLAMA_WINDOWS, MLX_DARWIN, Backend
from ..classnames import PACKAGE_NAMES
from ..config import Config
from ..errors import CrucibleError
from ..jobenv import INSTALLABLE_JOB_TYPES, SMOKE_IMPORT
from ..narratorengines import DRAMA3, DRAMA3_MLX_SERVING_ENV
from . import common
from .capability import _capability_step, _measure_step
from .common import _env_spec, _fail

PROGRESS_SECONDS = 20.0

_COLLECTING = re.compile(r"^Collecting (?P<name>[A-Za-z0-9._-]+)")
_BUILDING = re.compile(r"^\s*Building wheel for (?P<name>[A-Za-z0-9._-]+)")
_INSTALLING = "Installing collected packages: "


class EnvProgress:
    """What an env build is doing, said while pip says nothing to this terminal.

    pip runs for minutes (132 s and 166 s for the two audio envs on 2026-10-08), and
    without --verbose its lines are kept back, so the build was silent between
    "target:" and "installed in". This reads the lines it is fed and says, every
    PROGRESS_SECONDS, how long it has been and where pip is: how many packages it has
    collected, which wheel it is building, how many it is installing. It speaks on its
    own clock, so a wheel that takes minutes to build is still accounted for.
    """

    def __init__(
        self,
        say: Callable[[str], None],
        *,
        every: float = PROGRESS_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._say = say
        self._every = every
        self._clock = clock
        self._started = clock()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.collected = 0
        self.building: str | None = None
        self.installing: int | None = None
        self.finished = False

    def feed(self, line: str) -> None:
        announce: str | None = None
        with self._lock:
            if _COLLECTING.match(line):
                self.collected += 1
                self.building = None
                self.installing = None
                self.finished = False
            elif line.startswith("Successfully installed"):
                self.installing = None
                self.finished = True
            elif (found := _BUILDING.match(line)) is not None:
                self.building = None if "finished with status" in line else found.group("name")
            elif line.startswith(_INSTALLING):
                self.building = None
                self.installing = len(
                    [name for name in line[len(_INSTALLING):].split(",") if name.strip()]
                )
                announce = f"  installing {self.installing} packages"
        if announce is not None:
            self._say(announce)

    def sentence(self) -> str:
        with self._lock:
            if self.installing is not None:
                return f"installing {self.installing} packages"
            if self.building is not None:
                return f"building the wheel for {self.building}"
            if self.finished:
                return "pip has finished; finishing the env"
            if self.collected:
                return f"{self.collected} packages collected so far"
            return "setting up the venv and pip"

    def tick(self) -> None:
        elapsed = self._clock() - self._started
        self._say(f"  still installing, {elapsed:.0f} s: {self.sentence()}")

    def _run(self) -> None:
        while not self._stop.wait(self._every):
            self.tick()

    def __enter__(self) -> "EnvProgress":
        self._thread = threading.Thread(target=self._run, name="crucible-env-progress", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


def _smoke_import(python: Path, key: str, backend_kind: str) -> str | None:
    module = SMOKE_IMPORT.get(key, {}).get(backend_kind)
    if module is None:
        return (
            f"there is no smoke import recorded for the {key!r} env on "
            f"{backend_kind}; crucible/jobenv.py's SMOKE_IMPORT is the owner of "
            "that fact and an env nothing proved can be imported is not one "
            "this command will call installed"
        )
    completed = subprocess.run(
        [str(python), "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if completed.returncode == 0:
        return None
    said = (completed.stderr.strip() or completed.stdout.strip()).splitlines()
    return (
        f"env_smoke_failed: the env installed but `import {module}` in it "
        f"exited {completed.returncode}: " + " / ".join(said[-3:] or ["no output"])
    )


def _package_refusal(config: Config, backend: Backend, models: list, host: Any) -> str | None:
    """Why this server cannot take the package's models: an engine it has not installed,
    or a card that does not hold one of them. Nothing is pulled when it cannot."""
    from ..jobs.llm import llm_engine_status

    for manifest in models:
        spec = manifest.spec(backend.kind, host=host)
        engine = llm_engine_status(config, backend, spec.engine)
        if not engine.installed:
            return (
                f"{manifest.id} runs on {spec.engine}, which is not installed here: "
                f"{engine.detail}. Run `crucible install llm` first. Nothing was pulled"
            )
        if spec.memory_bytes_estimate > host.available_bytes:
            return (
                f"{manifest.id} needs {spec.memory_bytes_estimate / 1024 ** 3:.1f} GiB and "
                f"{host.words()}: this card does not hold the package. Nothing was pulled"
            )
    return None


def _install_package(
    config: Config, backend: Backend, package: str, args: argparse.Namespace
) -> int:
    """`crucible install <package>`: every model of the optional package this backend
    runs, pulled (the form this card takes), then `[packages] <package> = true` written
    and this card's capability decided again, so its verbs pick from them."""
    from ..config import load_config, rewrite_config
    from ..manifests import host_fit_of, load_all_manifests

    if args.narrator_engine is not None:
        return _fail(f"--narrator-engine means nothing for the {package} package")
    models = packages.models_of(package, load_all_manifests(), backend.kind)
    if not models:
        return _fail(f"the {package} package has no model with a {backend.kind} block")
    print(f"package: {package}, {packages.PURPOSE[package]}")
    host = host_fit_of(config, backend)
    refusal = _package_refusal(config, backend, models, host)
    if refusal is not None:
        return _fail(refusal)
    for manifest in models:
        spec = manifest.spec(backend.kind, host=host)
        print(f"{manifest.id}: {spec.hf_repo}@{spec.revision[:12]} for {backend.kind}")
        try:
            result = weights.pull(
                config, manifest, spec, force=args.force,
                on_line=lambda line: print(f"  {line}"),
            )
        except weights.WeightsError as exc:
            return _fail(
                f"{exc}. The package is not turned on; `crucible install {package}` again "
                "pulls only what is missing"
            )
        print(f"{manifest.id}: {result.bytes / 1e9:.2f} GB at {result.path}")
    rewrite_config(config, unowned={"packages": {package: True}})
    print(f"[packages] {package} = true")
    return _capability_step(load_config(config.home), backend, "llm")


def cmd_install(args: argparse.Namespace) -> int:
    code = _cmd_install(args)
    common.give_back_cache()
    return code


def _cmd_install(args: argparse.Namespace) -> int:
    if args.job_type in PACKAGE_NAMES:
        config, backend = common.here()
        return _install_package(config, backend, args.job_type, args)
    missing = jobenv.no_installer(args.job_type)
    if missing is not None:
        if missing.shared_with is not None:
            return _fail(f"{missing.words}. Run `crucible install {missing.shared_with}`")
        return _fail(missing.words)
    config, backend = common.here()
    if backend.kind == LLAMA_WINDOWS:
        return _install_llama_windows(config, backend, args)
    if args.job_type == jobenv.AUDIO_JOB_TYPE:
        return _install_audio(config, backend, args)
    if args.job_type == jobenv.VIDEO_JOB_TYPE:
        return _install_video(config, backend, args)
    try:
        spec = _env_spec(args.job_type, args.narrator_engine, backend.kind)
    except jobenv.EnvError as exc:
        return _fail(str(exc))
    refusal = _build_env(config, backend, spec, args)
    if refusal is not None:
        return _fail(refusal)
    refusal = _ensure_tools(config, args)
    if refusal is not None:
        return _fail(refusal)
    if args.job_type == "llm" and backend.kind == CUDA_LINUX:
        refusal = _ensure_llama_server(config, args)
        if refusal is not None:
            return _fail(refusal)
    if args.job_type == "llm" and backend.kind == MLX_DARWIN:
        # The Mac's GGUF blocks (Qwen4) run on llama-server beside mlx-lm (CRU-8).
        refusal = _place_llama_server(config, args)
        if refusal is not None:
            return _fail(refusal)
    if args.job_type == "tts" and backend.kind == MLX_DARWIN:
        # Drama 3 runs in audio.cpp's server beside the tts env (CRU-54).
        refusal = _place_audiocpp(config, args)
        if refusal is not None:
            return _fail(refusal)
    if spec.key == f"tts-{DRAMA3}-{DRAMA3_MLX_SERVING_ENV}":
        # Drama 3 batched on MLX (CRU-60) runs one pinned MLX directory for every voice.
        try:
            weights_choice = getattr(args, "mlx_weights", None) or "4bit"
            print(f"Drama 3 MLX weights ({weights_choice}): "
                  f"{drama3mlx.ensure(config, on_line=print, weights=weights_choice)}")
        except CrucibleError as exc:
            return _fail(
                f"the {spec.key} env is installed, but its weights are not: {exc}. "
                "Installing again keeps the env and retries the pull"
            )
    _measure_step(config, backend, gpu=not args.no_gpu_measure)
    return _capability_step(
        config,
        backend,
        *jobenv.JOB_TYPES_SERVED_BY_ENV.get(args.job_type, (args.job_type,)),
    )


def _ensure_llama_server(config: Config, args: argparse.Namespace) -> str | None:
    """The llm install on cuda-linux is the vLLM env AND the llama-server a GGUF block
    runs on (crucible/llamacpp.py, cuda_linux_engine). The env is built first because
    the binary loads its CUDA libraries out of it. A platform Crucible builds no
    llama-server for has nothing to place; a GGUF model there is refused at its load."""
    refusal = _place_llama_server(config, args)
    if refusal is not None:
        return refusal
    found = llamacpp.cuda_linux_engine(config.home)
    if not found.installed:
        return f"llama-server was placed and still cannot start: {found.detail}"
    return None


def _place_audiocpp(config: Config, args: argparse.Namespace) -> str | None:
    """audio.cpp's pinned server under tools/bin, which Drama 3 runs in (CRU-54), or why
    not. `ensure_audiocpp` keeps a build whose stamp names the pin, so an update re-runs
    this for nothing."""
    if hosttools.audiocpp_build() is None:
        print(
            f"audio.cpp: no pinned build for {hosttools.host_platform()} (Crucible "
            f"places it for {sorted(hosttools.AUDIOCPP_BUILDS)}); Drama 3 does not "
            "load on this machine"
        )
        return None
    try:
        print(
            hosttools.ensure_audiocpp(
                config.home,
                on_line=(lambda line: print(f"  {line}")) if args.verbose else None,
                on_wait=print,
            )
        )
    except hosttools.HostToolError as exc:
        return (
            f"the tts env is installed, but audio.cpp's server (Drama 3) is not: {exc}. "
            "Installing again keeps the env and retries only audio.cpp"
        )
    return None


def _place_llama_server(config: Config, args: argparse.Namespace) -> str | None:
    """The pinned llama-server under tools/bin, or why not. `ensure_llama_server` keeps a
    binary whose stamp names the pin, so this is what an update re-runs."""
    if hosttools.llama_server_build() is None:
        print(
            f"llama-server: no pinned build for {hosttools.host_platform()} "
            f"(Crucible builds it for {sorted(hosttools.LLAMA_SERVER_BUILDS)}); "
            "GGUF models do not load on this server"
        )
        return None
    try:
        print(
            hosttools.ensure_llama_server(
                config.home,
                on_line=(lambda line: print(f"  {line}")) if args.verbose else None,
                on_wait=print,
            )
        )
    except hosttools.HostToolError as exc:
        return (
            f"the llm env is installed, but llama-server is not: {exc}. Installing "
            "again keeps the env and retries only the llama-server"
        )
    return None


def _build_env(
    config: Config, backend: Backend, spec: jobenv.EnvSpec, args: argparse.Namespace
) -> str | None:
    try:
        recipe = jobenv.recipe_for(spec)
    except jobenv.EnvError as exc:
        return str(exc)
    print(f"backend: {backend.kind}")
    print(f"recipe:  {recipe}")
    print(f"target:  {jobenv.env_dir(config.home, spec)}")
    started = time.monotonic()
    def say(line: str) -> None:
        print(line, flush=True)

    def on_line(line: str) -> None:
        progress.feed(line)
        if args.verbose:
            say(f"  {line}")

    try:
        with EnvProgress(say) as progress:
            status = jobenv.install_env(
                config.home, spec, backend.kind, force=args.force, on_line=on_line
            )
    except (jobenv.EnvError, interpreter.InterpreterError) as exc:
        return str(exc)
    elapsed = time.monotonic() - started
    if not status.installed:
        return f"the env did not come out installed: {status.detail}"
    refusal = _smoke_import(
        jobenv.env_python(config.home, spec), spec.key, backend.kind
    )
    if refusal is not None:
        return refusal
    print(f"installed in {elapsed:.0f}s: {status.detail}")
    for name in sorted(status.packages):
        if name in (
            spec.headline, "torch", "numpy", "transformers", "mlx",
            "ctranslate2", "onnxruntime",
        ):
            print(f"  {name}=={status.packages[name]}")
    return None


def _install_audio(config: Config, backend: Backend, args: argparse.Namespace) -> int:
    if args.narrator_engine is not None:
        return _fail(
            "--narrator-engine names which tts env to build and means nothing for "
            "'audio'; run `crucible install audio` without it"
        )
    try:
        specs = jobenv.audio_envs(backend.kind)
    except jobenv.EnvError as exc:
        return _fail(str(exc))
    for spec in specs:
        print(f"audio engine: {spec.key.removeprefix('audio-')}")
        refusal = _build_env(config, backend, spec, args)
        if refusal is not None:
            return _fail(
                f"{refusal}. The audio envs already built are kept; running "
                "`crucible install audio` again builds only what is missing"
            )
    refusal = _ensure_tools(config, args)
    if refusal is not None:
        return _fail(refusal)
    _measure_step(config, backend, gpu=not args.no_gpu_measure)
    return _capability_step(config, backend, jobenv.AUDIO_JOB_TYPE)


def _install_video(config: Config, backend: Backend, args: argparse.Namespace) -> int:
    if args.narrator_engine is not None:
        return _fail(
            "--narrator-engine names which tts env to build and means nothing for "
            "'video'; run `crucible install video` without it"
        )
    try:
        specs = jobenv.video_envs(backend.kind)
    except jobenv.EnvError as exc:
        return _fail(str(exc))
    for spec in specs:
        print(f"video engine: {spec.key.removeprefix('video-')}")
        refusal = _build_env(config, backend, spec, args)
        if refusal is not None:
            return _fail(refusal)
    refusal = _ensure_tools(config, args)
    if refusal is not None:
        return _fail(refusal)
    _measure_step(config, backend, gpu=not args.no_gpu_measure)
    return _capability_step(config, backend, jobenv.VIDEO_JOB_TYPE)


def _ensure_tools(config: Config, args: argparse.Namespace) -> str | None:
    try:
        print(
            hosttools.ensure_ffmpeg(
                config.home,
                on_line=(lambda line: print(f"  {line}")) if args.verbose else None,
                on_wait=print,
            )
        )
    except hosttools.HostToolError as exc:
        return (
            f"the env is installed, but Crucible's ffmpeg is not: {exc}. "
            "Installing again retries only the ffmpeg"
        )
    if hosttools.needs_c_compiler(config.home):
        try:
            print(
                hosttools.ensure_zig(
                    config.home,
                    on_line=(lambda line: print(f"  {line}")) if args.verbose else None,
                    on_wait=print,
                )
            )
        except hosttools.HostToolError as exc:
            return (
                f"the env is installed, but Crucible's C compiler is not: {exc}. "
                "Triton in it compiles C the first time a kernel runs, and its "
                "engine is refused until the compiler is placed. Installing again "
                "retries only the compiler"
            )
    try:
        print(hosttools.ensure_silero_vad(config.home, on_wait=print))
    except hosttools.HostToolError as exc:
        print(
            f"speech detector: not placed ({exc}); an asr job that asks for "
            "speech_only will fetch it"
        )
    return None


def cmd_env_sync(args: argparse.Namespace) -> int:
    """`crucible env sync`: every job-type env installed here that no longer matches its
    recipe is brought to it, through the same `_build_env` as `crucible install` (which
    installs only what moved). The installer's `env-sync` step, so a deploy and an update
    carry a moved pin into the envs.

    2026-10-25: narrator's pin moved to dc05e7e7 (the PC hiss fix) and the deploy put the
    new recipe on both machines, but no deploy step re-syncs an env, so the Mac's tts env
    stayed on 94c1f49d and every Higgs voice there read `loadable: false` ("does not match
    mlx-darwin.txt: narrator was installed from 94c1f49d…, recipe pins dc05e7e7…") until
    `crucible install tts` was run on it manually. An env that is not installed here is not
    this step's: installing a type is an install. One that cannot be brought to its recipe
    fails the step by name."""
    config, backend = common.here()
    if backend.kind == LLAMA_WINDOWS:
        print(f"envs: {LLAMA_WINDOWS} builds no job-type env to sync")
        return common.EXIT_OK
    stale = []
    for spec in jobenv.every_env(backend.kind):
        if not jobenv.env_python(config.home, spec).is_file():
            continue
        status = jobenv.env_status(config.home, spec, backend.kind)
        if not status.installed:
            stale.append((spec, status.detail))
    if not stale:
        print("envs: every env installed here matches its recipe")
        return common.EXIT_OK
    rebuild = argparse.Namespace(force=False, verbose=args.verbose)
    for spec, why in stale:
        print(f"env {spec.key}: {why}; bringing it to its recipe")
        refusal = _build_env(config, backend, spec, rebuild)
        if refusal is not None:
            return _fail(f"env_sync_failed: env {spec.key}: {refusal}")
    return common.EXIT_OK


def cmd_env_tools(args: argparse.Namespace) -> int:
    """`crucible env tools`: every pinned host tool an installed job type uses, placed at
    THIS release's pin. The installer's `env-tools` step.

    An upgrade installs a new wheel and runs no `crucible install`, and only an install
    placed host tools, so a pin that moved (llama-server in 1.0.132) left the old binary
    under tools/bin through every later update: Victoria's laptop went 1.0.124 → 2.0.0
    and its doctor said llama-server was not placed while the installer said ready. This
    places exactly what `crucible install` of the job types already here would, through
    the same `_ensure_tools` and `_place_llama_server`; each `ensure_*` keeps a tool whose
    stamp names the pin and says so, and a tool that cannot be placed is a refusal. Whether
    the llm env itself is current is the env's question (`doctor`, install-on-submit), not
    this step's: it answers for the binaries."""
    config, backend = common.here()
    if backend.kind == LLAMA_WINDOWS:
        print(
            f"host tools: {LLAMA_WINDOWS} places none; its llama.cpp is "
            "`crucible install llm`'s"
        )
        return common.EXIT_OK
    installed = [
        spec
        for spec in jobenv.every_env(backend.kind)
        if jobenv.env_python(config.home, spec).is_file()
    ]
    if not installed:
        print(
            f"host tools: no job type's env is installed under {config.home / 'envs'}, "
            "so there is none to place (`crucible install <type>` places them)"
        )
        return common.EXIT_OK
    print(f"host tools: for the envs installed here, {[spec.key for spec in installed]}")
    refusal = _ensure_tools(config, args)
    if refusal is not None:
        return _fail(refusal)
    if backend.kind == CUDA_LINUX and any(spec.job_type == "llm" for spec in installed):
        refusal = _place_llama_server(config, args)
        if refusal is not None:
            return _fail(refusal)
    if backend.kind == MLX_DARWIN and any(spec.job_type == "tts" for spec in installed):
        refusal = _place_audiocpp(config, args)
        if refusal is not None:
            return _fail(refusal)
    return common.EXIT_OK


def _install_llama_windows(
    config: Config, backend: Backend, args: argparse.Namespace
) -> int:
    if args.job_type in verdict.WSL_ONLY_JOB_TYPES:
        return _fail(
            f"needs_wsl: {args.job_type} — {capabilitywords.NEEDS_WSL_REASON}. "
            f"The {LLAMA_WINDOWS} backend serves the llm classes and pages "
            "from llama.cpp; tts, asr, align, rvc and denoise are Python "
            "engines and run in the WSL2 guest"
        )
    if args.narrator_engine is not None:
        return _fail(
            "--narrator-engine names which tts env to build, and tts is not "
            f"served on {LLAMA_WINDOWS}"
        )
    build = llamacpp.build_for(backend.gpu.vendor)
    print(f"backend: {backend.kind} ({backend.gpu.name})")
    print(f"engine:  llama.cpp {llamacpp.LLAMA_CPP_RELEASE} ({build})")
    print(f"target:  {llamacpp.engine_dir(config)}")
    for asset in llamacpp.assets_for(build):
        print(f"  {asset.name}  {asset.bytes / 1e6:.0f} MB  sha256 {asset.sha256}")
    started = time.monotonic()
    try:
        found = llamacpp.pull(
            config,
            build,
            force=args.force,
            on_line=(lambda line: print(f"  {line}")) if args.verbose else None,
        )
    except llamacpp.EngineSubjectError as exc:
        return _fail(str(exc))
    print(
        f"installed in {time.monotonic() - started:.0f}s: {found.path} "
        f"({found.bytes / 1e9:.2f} GB)"
    )
    _measure_step(config, backend, gpu=not args.no_gpu_measure)
    return _capability_step(config, backend, args.job_type)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    install = subparsers.add_parser(
        "install",
        help="build this job type's env from its recipe, with pip",
    )
    install.add_argument(
        "job_type",
        choices=sorted({*INSTALLABLE_JOB_TYPES, *PACKAGE_NAMES}),
        help=(
            "the job type or optional package to install. 'retrieval' is the embed and "
            "rerank verbs' models (Qwen3-Embedding-8B and Qwen3-Reranker-8B at bf16, "
            "about 16 GB each), pulled and turned on; it needs 'llm' installed first and "
            "a card that holds them. 'rvc' also installs 'denoise', which "
            "shares its env (audio-separator is torch, and the rvc env already "
            "holds the torch it wants). 'audio' builds one env per audio engine "
            "this backend runs (Stable Audio 3; YuE2 on cuda-linux). 'segment' "
            "builds one env that runs both segment models (BiRefNet and SAM 2.1). "
            "'video' builds the LTX-2.5 env (diffusers on cuda-linux, ltx-2-mlx on "
            "mlx-darwin) and places the ffmpeg that muxes its clips. 'score' builds "
            "SheetSage2's own env (its pinned torch 2.8 and transformers 4.45) and places "
            "the ffmpeg that decodes every recording"
        ),
    )
    install.add_argument(
        "--narrator-engine",
        default=None,
        choices=sorted(jobenv.tts_env_names()),
        help=(
            "which tts env to build; required for 'tts' because cuda-linux "
            "names one venv per narrator engine, and refused for 'llm'. An engine "
            "builds the env its [tts.<engine>] serving_env picks; <engine>-<env> "
            "(higgs-v3-sgl020) builds that env whatever the setting says"
        ),
    )
    install.add_argument(
        "--mlx-weights",
        default="4bit",
        choices=sorted(drama3mlx.WEIGHTS),
        help=(
            "with --narrator-engine drama3-mlx: which Drama 3 MLX weights to pull, 4bit "
            "(the default, 22 GB) or 8bit (about 42 GB; for a job's or the machine's "
            "mlx_weights = 8bit)"
        ),
    )
    install.add_argument(
        "--force",
        action="store_true",
        help=(
            "delete the env and build it again. The answer to a genuinely "
            "broken one, and the only thing that deletes an env: an ordinary "
            "run pips this recipe into the venv that is already there"
        ),
    )
    install.add_argument(
        "--verbose", action="store_true", help="echo pip's output line by line"
    )
    install.add_argument(
        "--no-gpu-measure",
        action="store_true",
        help=(
            "measure the card with nvidia-smi only, and leave the GPU rungs "
            "(torch, CUDA graphs, vLLM) for `crucible ladder` later"
        ),
    )
    install.set_defaults(func=cmd_install)

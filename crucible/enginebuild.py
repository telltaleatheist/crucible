"""Which engine build a figure was measured under, and whether it is still the one Crucible
places (CRU-24).

Owen, 2026-12-06: "theres a lot of software now that's making models significantly more
efficient". A figure taken under one llama.cpp or vLLM is not a figure for the next one, so
every measured figure says what it ran on, and a figure whose engine is no longer the one
Crucible places on that backend is stale.

What "placed" means here. Crucible places exactly what it pins: the llm env is not counted as
installed when a package drifts from its recipe (jobenv.env_status), and llama-server is placed
from hosttools.LLAMA_SERVER_BUILDS or the llama.cpp release Crucible names
(llamacpp.LLAMA_CPP_RELEASE). So the pinned build is the placed build wherever the engine is
installed, and reading the pins costs a small text file instead of a walk of the env, which
matters for a /v1/models that asks once per model and form.

What is compared is the engine's own version (vLLM's, mlx-lm's, llama.cpp's build), the thing
a new release changes. The rest of a build text (python, package count, paths) is provenance
for a person, not part of the identity.
"""
from __future__ import annotations

import re

from .backend import CUDA_LINUX, LLAMA_WINDOWS, MLX_DARWIN

LLAMA_SERVER = "llama-server"

# The package whose version names each env-run engine's build.
_PACKAGE = {"vllm": "vllm", "mlx-lm": "mlx-lm"}

# Where hosttools.LLAMA_SERVER_BUILDS keeps each backend's llama-server.
_LLAMA_PLATFORM = {CUDA_LINUX: "linux-x86_64", MLX_DARWIN: "darwin-arm64"}

_LLAMA_VERSION = re.compile(r"(?<![\w])(b\d+(?:-[A-Za-z0-9.]+)*)")


def _package_version(package: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-]){re.escape(package)}(?: @ |[ -])(\d[0-9A-Za-z.]*)")


def version_of(engine: str, text: str | None) -> str | None:
    """The engine's own version in a build text, or None where the text does not say it.
    "vllm 0.29.0, python 3.11.16, 197 packages" gives 0.29.0; "llama.cpp b13002-metal; ..."
    gives b13002-metal; "llama-server-b13002" gives b13002."""
    if not text:
        return None
    if engine == LLAMA_SERVER:
        found = _LLAMA_VERSION.search(text)
    elif engine in _PACKAGE:
        found = _package_version(_PACKAGE[engine]).search(text)
    else:
        return None
    return None if found is None else found.group(1)


def pinned(engine: str, backend_kind: str) -> str | None:
    """The build Crucible places for `engine` on `backend_kind`, as a short text ("vllm
    0.29.0", "llama.cpp b13002-metal"), or None where it pins none."""
    if engine == LLAMA_SERVER:
        from . import hosttools
        from .llamacpp import LLAMA_CPP_RELEASE

        if backend_kind == LLAMA_WINDOWS:
            return f"llama.cpp {LLAMA_CPP_RELEASE}"
        platform_key = _LLAMA_PLATFORM.get(backend_kind)
        build = None if platform_key is None else hosttools.llama_server_build(platform_key)
        return None if build is None else f"llama.cpp {build.version}"
    package = _PACKAGE.get(engine)
    if package is None:
        return None
    from . import jobenv

    try:
        pins = jobenv.recipe_pins(jobenv.recipe_for(jobenv.llm_env(backend_kind)))
    except (jobenv.EnvError, OSError):
        return None
    version = pins.get(package)
    return None if version is None else f"{package} {version}"


def stale_reason(engine: str, backend_kind: str, recorded: str | None) -> str | None:
    """Why a figure measured under `recorded` is stale on `backend_kind`, or None when it is
    not, or when either side does not say its version (a guess is no reason to distrust a
    measurement)."""
    now = pinned(engine, backend_kind)
    was = version_of(engine, recorded)
    placed = None if now is None else version_of(engine, now)
    if was is None or placed is None or was == placed:
        return None
    return f"measured under {engine} {was}; Crucible now places {now} on {backend_kind}"

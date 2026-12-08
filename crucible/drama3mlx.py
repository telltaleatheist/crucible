"""Drama 3 batched on MLX (CRU-60): the weights the backend runs, pinned and pulled.

`[tts.drama3] serving_env = "mlx"` runs Drama 3 in the narrator worker through mlx-audio's
fish_drama3 model, several lines per forward pass (crucible_higgs.engine.drama3.mlx_batch),
in its own env (tts-drama3-mlx). Those weights are not the audio.cpp GGUF a Drama 3 voice
pins: they are one MLX directory for the ENGINE, shared by every Drama 3 voice on the Mac.
A zero-shot voice adds its reference clip at request time; a fused fine-tune adds its
overlay (bf16 dense and tower linears) at load.

mlx-community/fish-audio-drama-3-4bit: experts 4-bit, dense and tower 8-bit, fp32 codec.
22.1 GiB on disk; CRU-58 measured 26.4 GiB peak at width 1 on owens-mac-studio.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import Config
from .narratorengines import DRAMA3, DRAMA3_MLX_SERVING_ENV
from .backend import MLX_DARWIN

HF_REPO = "mlx-community/fish-audio-drama-3-4bit"
REVISION = "2b0c8028998533972e77359cce56b8bf1c5d6d4a"
SUBJECT_ID = "drama3-mlx-4bit"
#: What a complete directory holds besides its weight shards.
REQUIRED = ("config.json", "tokenizer.json", "codec.safetensors")
INSTALL_COMMAND = f"crucible install tts --narrator-engine {DRAMA3}-{DRAMA3_MLX_SERVING_ENV}"


@dataclass(frozen=True)
class _Subject:
    id: str = SUBJECT_ID
    path: Path = Path(f"{SUBJECT_ID}.pin")
    weights_family: str = "voices"

    @property
    def pull_command(self) -> str:
        return INSTALL_COMMAND

    def aliases(self) -> tuple:
        return ()


@dataclass(frozen=True)
class _Source:
    backend: str = MLX_DARWIN
    hf_repo: str = HF_REPO
    revision: str = REVISION
    # The whole repo: an empty list is no allow_patterns (weights._snapshot).
    files: tuple[str, ...] = field(default_factory=tuple)


SUBJECT = _Subject()
SOURCE = _Source()


def weights_dir(config: Config) -> Path:
    from .weights import subject_dir

    return subject_dir(config, SUBJECT, MLX_DARWIN)


def installed_dir(config: Config) -> Path | None:
    """The pulled directory when it is complete at this pin, else None."""
    from .weights import installed

    found = installed(config, SUBJECT, SOURCE)
    if found is None:
        return None
    if any(not (found.path / name).is_file() for name in REQUIRED):
        return None
    return found.path


def ensure(config: Config, on_line: Callable[[str], None] | None = None) -> Path:
    """Pull the pinned MLX weights once; a complete pull is left alone."""
    from .weights import WeightsError, pull

    present = installed_dir(config)
    if present is not None:
        return present
    result = pull(config, SUBJECT, SOURCE, on_line=on_line)
    absent = [name for name in REQUIRED if not (result.path / name).is_file()]
    if absent:
        raise WeightsError(
            f"{HF_REPO}@{REVISION[:12]} was pulled to {result.path} but has no "
            f"{', '.join(absent)}; Drama 3 on MLX cannot load it. Run "
            f"`{INSTALL_COMMAND}` again"
        )
    return result.path

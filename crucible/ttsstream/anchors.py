"""A Drama 3 stream's anchors as history seeds (CRU-90, Owen 2026-12-16).

History `anchor` on a stream feeds every chunk the voice's first `used` stored anchors, as a
tts job's does (jobs/tts/render.py `_stored_anchor_seed`: 44.1 kHz mono 16-bit wav, role
`anchor`). The seeds go with every stream batch, so they're converted once into a file named
by the anchor's sha256 and kept under `<home>/tts-stream/anchors/`:

  - the same bytes go to the engine every chunk and every stream, so sglang's reference
    encoder (keyed by the payload's hash) encodes an anchor once per server start, not per
    chunk (~35 s for 30 s of audio on the PC's CPU), and MLX's codes cache (path, mtime,
    size) hits too;
  - nothing to clean up per session: one small file per anchor ever streamed.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from .. import hosttools, voiceanchor
from ..errors import ApiError
from ..voices import VoiceManifest

ENCODE_TIMEOUT_SECONDS = 120.0
STREAM_DIR = "tts-stream"


def stream_dir(home: Path) -> Path:
    """Where streams keep their anchors (and the engine's history directory)."""
    return Path(home) / STREAM_DIR


def anchor_seeds(home: Path, manifest: VoiceManifest, count: int,
                 ffmpeg: str | None = None) -> list[dict[str, Any]]:
    """The voice's first `count` stored anchors as history seeds, in manifest order, each a
    44.1 kHz mono wav converted once (reused while its sha256 is the anchor's)."""
    if count <= 0:
        return []
    folder = stream_dir(home) / "anchors"
    seeds = []
    for at in range(count):
        anchor = manifest.anchors[at]
        target = folder / f"{anchor.sha256}.wav"
        if not target.is_file():
            source = voiceanchor.verify(manifest, at)
            _convert(ffmpeg or _ffmpeg(), source, target, manifest.id)
        seeds.append({"chapter": None, "text": anchor.transcript, "path": str(target),
                      "role": "anchor"})
    return seeds


def _ffmpeg() -> str:
    return hosttools.require_ffmpeg(
        "a Drama 3 stream with history anchor", "converts the voice's anchor clip with it.")


def _convert(ffmpeg: str, source: Path, target: Path, voice: str) -> None:
    """`source` -> `target` as render.py converts a stored anchor; written beside and
    renamed, so a half-written file is never taken for a converted one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.stem + ".part.wav")
    done = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source),
         "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", "-y", str(partial)],
        capture_output=True, timeout=ENCODE_TIMEOUT_SECONDS,
    )
    if done.returncode != 0 or not partial.is_file():
        partial.unlink(missing_ok=True)
        raise ApiError(
            400, "anchor_missing",
            f"the stored anchor of {voice!r} does not decode: "
            + done.stderr.decode("utf-8", "replace").strip(),
            {"voice": voice})
    os.replace(partial, target)

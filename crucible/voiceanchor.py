"""A voice's stored anchor clip (CRU-75, Owen 2026-12-11).

`history: anchor` generates every chunk with a REAL recording of the narrator as its only
earlier take. A job can send that recording as a `previous` seed with role `anchor`; or the
voice keeps one: a wav in its own folder (`<voices dir>/<id>/anchor.wav`) with its exact
transcript, seconds and sha256 under `[voice.anchor]` in the manifest.

`crucible voices set-anchor` / `clear-anchor` and `PUT/DELETE /v1/voices/{id}/anchor` call
`set_anchor` / `clear_anchor`; the tts job calls `verify` before it renders.
"""
from __future__ import annotations

import hashlib
import shutil
import tomllib
import wave
from pathlib import Path

import tomli_w

from .voicecatalog import load_voice
from .voices import (
    ANCHOR_FILE,
    ANCHOR_KEY,
    ANCHOR_MAX_SECONDS,
    VoiceError,
    VoiceManifest,
    home_voice_path,
    home_voices_dir,
    parse_voice,
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wav_seconds(path: Path) -> float:
    """Length of a readable PCM wav; a VoiceError says what is wrong otherwise."""
    try:
        with wave.open(str(path), "rb") as handle:
            frames, rate = handle.getnframes(), handle.getframerate()
    except (wave.Error, EOFError, OSError) as exc:
        raise VoiceError(
            f"{path.name} is not a readable PCM wav ({exc}); convert it first, e.g. "
            "`ffmpeg -i in.flac -ac 1 out.wav`") from exc
    if rate <= 0 or frames <= 0:
        raise VoiceError(f"{path.name} holds no audio")
    return frames / float(rate)


def _check_clip(path: Path, text: str) -> float:
    if text is None or text.strip() == "":
        raise VoiceError("an anchor needs the exact text spoken in it (--text); it is blank")
    seconds = wav_seconds(path)
    if seconds > ANCHOR_MAX_SECONDS:
        raise VoiceError(
            f"{path.name} is {seconds:.1f} s; an anchor is at most {ANCHOR_MAX_SECONDS:.0f} s "
            "(Drama 3's reference ceiling). Cut it shorter")
    return seconds


def verify(manifest: VoiceManifest) -> Path:
    """The stored anchor's wav, checked: present, a readable wav within 30 s, its sha256 the
    one recorded. Raises VoiceError with the fix when not."""
    if manifest.anchor is None:
        raise VoiceError(f"voice {manifest.id!r} has no stored anchor")
    path = manifest.anchor_path()
    if path is None or not path.is_file():
        raise VoiceError(
            f"voice {manifest.id!r} records an anchor but {path} is missing; run "
            f"`crucible voices set-anchor {manifest.id} <wav> --text \"...\"` again")
    _check_clip(path, manifest.anchor.transcript)
    if sha256_of(path) != manifest.anchor.sha256:
        raise VoiceError(
            f"voice {manifest.id!r}: {path} no longer matches its recorded sha256; run "
            f"`crucible voices set-anchor {manifest.id} <wav> --text \"...\"` to record the "
            "clip that is there")
    return path


def _home_document(voice_id: str) -> tuple[dict, Path]:
    manifest = load_voice(voice_id)
    path = home_voice_path(voice_id)
    if manifest.path != path or not path.is_file():
        raise VoiceError(
            f"voice {voice_id!r} is served from {manifest.path}, not a manifest in "
            f"{home_voices_dir()}; an anchor is kept with a home manifest")
    return tomllib.loads(path.read_text(encoding="utf-8")), path


def _write(voice_id: str, document: dict, path: Path) -> VoiceManifest:
    text = tomli_w.dumps(document)
    manifest = parse_voice(text, path, voice_id)   # refuses anything the loader would
    temporary = path.with_name(f".{path.name}.writing")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return manifest


def set_anchor(voice_id: str, wav: Path, transcript: str) -> VoiceManifest:
    """Copy `wav` into the voice's folder and record it, with its transcript, seconds and
    sha256, in the voice's home manifest."""
    wav = Path(wav)
    if not wav.is_file():
        raise VoiceError(f"no such file: {wav}")
    seconds = _check_clip(wav, transcript)
    document, path = _home_document(voice_id)
    folder = path.parent / voice_id
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ANCHOR_FILE
    if wav.resolve() != target.resolve():
        shutil.copyfile(wav, target)
    document["voice"][ANCHOR_KEY] = {
        "file": ANCHOR_FILE, "transcript": transcript.strip(),
        "seconds": round(seconds, 3), "sha256": sha256_of(target)}
    return _write(voice_id, document, path)


def add_zeroshot(voice_id: str, base_id: str, wav: Path, transcript: str,
                 display: str | None = None) -> VoiceManifest:
    """A zero-shot speaker as its own voice (Owen, 2026-12-13): the base voice's weights (a
    `zeroshot` voice such as drama3-zeroshot) with `wav` stored as its reference clip, so it
    renders with no clip from the request; a request's own reference still overrides it."""
    from .voices import voice_document, write_home_voice

    base = load_voice(base_id)
    if base.kind != "zeroshot":
        raise VoiceError(
            f"{base_id!r} is a {base.kind} voice; a zero-shot speaker is built on a zeroshot "
            "base (e.g. drama3-zeroshot), whose weights take a reference clip")
    if home_voice_path(voice_id).is_file():
        raise VoiceError(
            f"voice {voice_id!r} already exists on this machine; remove it first "
            f"(`crucible voices remove {voice_id}`) or pick another id")
    _check_clip(Path(wav), transcript)
    document, _ = voice_document(base)
    voice = dict(document["voice"])
    voice.pop(ANCHOR_KEY, None)
    voice["id"] = voice_id
    voice["display"] = display or voice_id
    # The base's own weight store: no second copy of the base model is pulled.
    voice["weights_of"] = base.weights_of or base.id
    write_home_voice(voice_id, {"voice": voice})
    return set_anchor(voice_id, Path(wav), transcript)


def clear_anchor(voice_id: str) -> bool:
    """Drop the anchor and its wav; False when the voice had none."""
    document, path = _home_document(voice_id)
    if ANCHOR_KEY not in document["voice"]:
        return False
    document["voice"].pop(ANCHOR_KEY)
    _write(voice_id, document, path)
    (path.parent / voice_id / ANCHOR_FILE).unlink(missing_ok=True)
    return True

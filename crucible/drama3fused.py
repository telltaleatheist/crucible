"""Install a fused Drama 3 fine-tune on the Mac as a voice (CRU-54).

A fused export is a directory finetuning hands over: `overlay.safetensors` (the tensors the
fine-tune changed, bf16, under the base's HF names) and `voice.json` (which base each machine
fuses onto, the overlay's sha256, the prompt, the sampling and the RAS it was trained under).

On mlx-darwin the voice's GGUF is built here from the pinned base GGUF Crucible pulled
(`drama3-zeroshot`'s arm): the base copied, the overlay's tensors swapped in by name under
`model_weights/`, stored F16 (crucible_higgs.engine.drama3.fused, run in the tts env). The
result is cached by (base revision and file, overlay sha256) under `voices/_fused/`, and a
home voice manifest names it as a local source. A `status: test` export installs as a test
voice (voices.TEST_KEY): loadable by name, never offered to an app.

Refused by name, before anything is built:
  - a base that is not the pin this build ships, or not pulled here;
  - an overlay whose sha256 is not the one voice.json states;
  - a RAS block other than the one audio.cpp v0.9.7 compiles in (window 16, second draw at
    temperature 1.0 / top_k 30 / top_p 0.95: generator.cpp's `sample(candidates, 1.0F, 30,
    0.95F, ...)` and `recent.size() > 16`), since the Mac cannot set it per voice;
  - a prompt other than audio.cpp's own no-reference one (prompt.cpp: system
    "convert the provided text to speech", untagged text gets `<|speaker:0|> `), likewise.
A sampling top_k above 30 is flagged, not refused: the RAS redraw is capped at 30 regardless.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import jobenv, weights
from .config import Config
from .errors import CrucibleError
from .narratorengines import DRAMA3
from .voicecatalog import engine_voices
from .voices import TEST_KEY, home_voices_dir, write_home_voice

BASE_VOICE = "drama3-zeroshot"
FUSED_DIR = "_fused"
FUSED_STAMP = "crucible-fused.json"

#: Fish's own sampling, every Drama 3 voice's (Owen, 2026-12-10: "I want to use fish sampling
#: across the board for everything. Old sampling can just be Higgs sampling"): temperature
#: 1.0, top_p 0.9, the main token uncapped (4097 is every candidate); the codebook heads cap
#: at 30 on mlx and sglang.
FISH_SAMPLING = {"temperature": 1.0, "top_p": 0.9, "top_k": 4097}

#: audio.cpp v0.9.7's compiled-in repetition-aware sampling (see the module docstring).
COMPILED_RAS = {"window_frames": 16, "temperature": 1.0, "top_k": 30, "top_p": 0.95}
#: audio.cpp v0.9.7's own no-reference prompt (see the module docstring).
BUILTIN_PROMPT = {
    "mode": "no-reference",
    "instruction": "convert the provided text to speech",
    "speaker_tag": "<|speaker:0|>",
}
#: The measured base (28.5 GiB, `crucible measure`, 2026-12-08) plus the overlay's dense
#: tensors growing from Q8_0 to F16 (+1.2 GB, 130 tensors), plus margin. Declared.
FUSED_ESTIMATE_BYTES = 34_000_000_000
#: Drama 3 chunks (Owen, 2026-12-09): "chunks about 300 - 500 chars each". A fine-tune
#: packs toward 400 under a cap of 500 unless its export or a flag says otherwise.
DEFAULT_TARGET_CHARS = 400
DEFAULT_MAX_CHARS = 500

WORKER_ROOT = Path(__file__).resolve().parent / "jobs" / "tts" / "higgs"


class FusedInstallError(CrucibleError):
    ...


@dataclass(frozen=True)
class Installed:
    voice_id: str
    gguf: Path
    built: bool
    flags: tuple[str, ...]


def _installed_voice(voice_id: str) -> dict[str, Any]:
    """The `[voice]` table an earlier install of this id left, or {} (none, or unreadable:
    the install then states only what it knows)."""
    import tomllib

    from .voices import home_voice_path

    path = home_voice_path(voice_id)
    try:
        return tomllib.loads(path.read_text(encoding="utf-8")).get("voice") or {}
    except (OSError, ValueError):
        return {}


def _place_overlay(overlay: Path, directory: Path, say: Callable[[str], None]) -> None:
    """The export's overlay beside the fused GGUF, under the name the voices document looks
    for (narratorvoices.FUSED_OVERLAY_NAME): the Drama 3 MLX backend lays it over its base
    weights instead of loading the GGUF (CRU-60). A hard link where the filesystem allows,
    else a copy; the cache directory is keyed by the overlay's sha256, so a file already
    there is this overlay."""
    from .narratorvoices import FUSED_OVERLAY_NAME

    target = directory / FUSED_OVERLAY_NAME
    if target.is_file():
        return
    partial = target.with_name(target.name + ".partial")
    partial.unlink(missing_ok=True)
    try:
        os.link(overlay, partial)
    except OSError:
        import shutil

        shutil.copyfile(overlay, partial)
    partial.replace(target)
    say(f"overlay for the MLX backend: {target}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_export(export: Path) -> dict[str, Any]:
    try:
        document = json.loads((export / "voice.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise FusedInstallError(f"{export}: no readable voice.json ({exc})") from None
    for key in ("voice", "bases", "fused", "prompt", "sampling"):
        if key not in document:
            raise FusedInstallError(f"{export}/voice.json has no {key!r}")
    return document


def check_export(document: dict[str, Any]) -> tuple[str, ...]:
    """The refusals that do not need the machine (module docstring); returns the flags."""
    ras = document["sampling"].get("ras")
    if ras is None or {k: ras.get(k) for k in COMPILED_RAS} != COMPILED_RAS:
        raise FusedInstallError(
            f"voice.json's ras is {ras!r}, and audio.cpp on the Mac compiles in "
            f"{COMPILED_RAS}: a voice trained under other RAS cannot render here as trained")
    prompt = document["prompt"]
    if {k: prompt.get(k) for k in BUILTIN_PROMPT} != BUILTIN_PROMPT:
        raise FusedInstallError(
            f"voice.json's prompt is {prompt!r}; audio.cpp builds {BUILTIN_PROMPT} itself and "
            "takes no other on the Mac")
    flags = []
    top_k = document["sampling"].get("top_k")
    if isinstance(top_k, (int, float)) and top_k > 30:
        flags.append(
            f"top_k {top_k} is above 30: audio.cpp's RAS redraw stays at top_k 30, so takes "
            "that repeat are redrawn narrower than the first draw")
    return tuple(flags)


def band_pace(document: dict[str, Any]) -> dict[str, Any]:
    """The voice's `[voice.pace]` from voice.json's `band_chars`: the packer's safe band, as a
    Higgs fine-tune states it. `null` or absent says none (an empty pace; the packer then
    uses its own default). A list `[min, max]` or an object with `min`/`max` (or
    `safe_min_chars`/`safe_max_chars`) is the band."""
    band = document.get("band_chars")
    if band is None:
        return {}
    low = high = None
    if isinstance(band, (list, tuple)) and len(band) == 2:
        low, high = band
    elif isinstance(band, dict):
        low = band.get("safe_min_chars", band.get("min"))
        high = band.get("safe_max_chars", band.get("max"))
    ok = all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (low, high))
    if not ok or low >= high:
        raise FusedInstallError(
            f"voice.json's band_chars is {band!r}; it is null, or [min, max] / "
            "{min, max} in whole characters with min below max")
    return {"safe_min_chars": low, "safe_max_chars": high}


def _base(config: Config, document: dict[str, Any]) -> tuple[Path, str, str]:
    stated = document["bases"].get("mlx-darwin")
    manifest = engine_voices().get(BASE_VOICE)
    if manifest is None or not manifest.supports("mlx-darwin"):
        raise FusedInstallError(f"this build ships no {BASE_VOICE} arm for mlx-darwin")
    spec = manifest.spec("mlx-darwin")
    pinned = f"{spec.hf_repo}@{spec.revision}:{spec.files[0]}"
    if stated != pinned:
        raise FusedInstallError(
            f"voice.json fuses onto {stated!r} on mlx-darwin, and this build pins {pinned!r}. "
            "A fused overlay only belongs on the base it was cut against")
    found = weights.installed(config, manifest, spec)
    if found is None:
        raise FusedInstallError(
            f"the base is not pulled here: run `crucible voices pull {BASE_VOICE}` first")
    return found.path / spec.files[0], spec.revision or "", spec.files[0]


def install(
    config: Config,
    backend_kind: str,
    export: Path,
    voice_id: str,
    *,
    say: Callable[[str], None] = print,
    run: Callable[..., Any] = subprocess.run,
    target_chars: int | None = None,
    max_chars: int | None = None,
    max_chars_basis: str | None = None,
) -> Installed:
    if backend_kind != "mlx-darwin":
        raise FusedInstallError(
            f"a fused Drama 3 voice is built on mlx-darwin; this is {backend_kind}")
    document = read_export(export)
    flags = check_export(document)
    for flag in flags:
        say(f"flag: {flag}")
    base_gguf, revision, base_file = _base(config, document)
    fused = document["fused"]
    overlay = export / fused.get("overlay", "overlay.safetensors")
    say(f"checking {overlay.name} against voice.json's sha256")
    sha = _sha256(overlay)
    if sha != fused.get("sha256"):
        raise FusedInstallError(
            f"{overlay} hashes {sha}, and voice.json states {fused.get('sha256')}")
    directory = home_voices_dir() / FUSED_DIR / f"{revision[:12]}-{sha[:12]}"
    gguf = directory / base_file
    stamp = directory / FUSED_STAMP
    built = False
    if not (gguf.is_file() and stamp.is_file()):
        python = jobenv.require_env(config.home, jobenv.tts_env(DRAMA3, backend_kind, None), backend_kind)
        directory.mkdir(parents=True, exist_ok=True)
        say(f"building {gguf} from {base_gguf} + {overlay} (F16)")
        done = run(
            [str(python), "-m", "crucible_higgs.engine.drama3.fused", "build",
             "--base", str(base_gguf), "--overlay", str(overlay), "--out", str(gguf)],
            env={**os.environ, "PYTHONPATH": str(WORKER_ROOT)},
            capture_output=True, text=True, check=False,
        )
        if done.returncode != 0:
            raise FusedInstallError(f"the fused GGUF build failed:\n{done.stderr[-3000:]}")
        stamp.write_text(json.dumps({
            "base": document["bases"]["mlx-darwin"], "overlay_sha256": sha,
            "voice": document["voice"], "result": json.loads(done.stdout.strip() or "{}"),
        }, indent=2) + "\n", encoding="utf-8")
        built = True
    else:
        say(f"cached: {gguf}")
    _place_overlay(overlay, directory, say)
    # Owen, 2026-12-10: "I want to use fish sampling across the board for everything". A
    # fine-tune renders at Fish's own sampling, not the training run's voice.json triple.
    sampling = dict(FISH_SAMPLING)
    test = document.get("status") == "test"
    voice: dict[str, Any] = {
        "id": voice_id,
        "display": f"{document['voice']} (Drama 3 fine-tune"
                   f"{', TEST' if test else ''})",
        "kind": "checkpoint",
        "narrator_engine": DRAMA3,
        "language": "en",
        "sample_rate": 44100,
        "pace": band_pace(document),
        "backends": {"mlx-darwin": {
            "path": str(directory),
            "identity": f"{revision[:12]}+{sha[:12]}",
            "files": [base_file],
            "memory_bytes_estimate": FUSED_ESTIMATE_BYTES,
            "estimate_basis": "declared",
            "estimate_note": (
                "drama3-zeroshot's measured 28.5 GiB (crucible measure, owens-mac-studio, "
                "2026-12-08) plus 1.2 GB for the overlay's dense tensors at F16, plus margin"),
            # Fish's own, which is Drama 3's default, so no sampling_reason (a reason
            # with nothing to explain is refused).
            "sampling": sampling,
        }},
    }
    if test:
        voice[TEST_KEY] = True
    apply_pacing(
        voice, "mlx-darwin", document, voice_id, say=say, target_chars=target_chars,
        max_chars=max_chars, max_chars_basis=max_chars_basis)
    write_home_voice(voice_id, {"voice": voice})
    say(f"installed {voice_id}{' (test: loadable by name, never offered)' if test else ''}")
    return Installed(voice_id=voice_id, gguf=gguf, built=built, flags=flags)


def apply_pacing(
    voice: dict[str, Any],
    backend_kind: str,
    document: dict[str, Any],
    voice_id: str,
    *,
    say: Callable[[str], None],
    target_chars: int | None = None,
    max_chars: int | None = None,
    max_chars_basis: str | None = None,
    carry_from: str | None = None,
) -> None:
    """Fill `voice`'s pace, caps and guards (CRU-62/63): how the voice packs. A flag beats
    voice.json, which beats what an earlier install of this voice id states (a re-install
    must not drop a cap or a pace somebody set since), which beats `carry_from`'s: another
    installed voice (the fused build an adapter replaces) whose pace, caps and guards this
    one inherits when its own id has no earlier install. Render history is a job option now
    (CRU-63), never the voice's. Shared by install-fused and the adapter install."""
    before = _installed_voice(voice_id) or (
        _installed_voice(carry_from) if carry_from else {})
    before_arm = (before.get("backends") or {}).get(backend_kind) or {}
    if before.get("pace_guard"):
        voice["pace_guard"] = before["pace_guard"]
    if before.get("pause_cap_s"):
        voice["pause_cap_s"] = before["pause_cap_s"]
    carried = False
    if not voice["pace"] and isinstance(before.get("pace"), dict):
        voice["pace"] = dict(before["pace"])
        carried = True
    target = target_chars if target_chars is not None else document.get("target_chars")
    if target is None and not voice["pace"]:
        target = DEFAULT_TARGET_CHARS
    if target is not None:
        pace = dict(voice["pace"])
        if carried:
            # A voice packs to a band or to a target, never both. A target stated now
            # replaces the band an earlier install left; a band voice.json states is the
            # export's own, and stating both there is still refused.
            for key in ("safe_min_chars", "safe_max_chars"):
                if pace.pop(key, None) is not None:
                    say(f"[voice.pace] {key} from the earlier install is dropped: the "
                        f"voice now packs to target_chars {int(target)}")
        voice["pace"] = {**pace, "target_chars": int(target)}
    cap = max_chars if max_chars is not None else document.get("max_chars")
    basis = max_chars_basis or document.get("max_chars_basis")
    if cap is None and before_arm.get("max_chars") is not None:
        cap, basis = before_arm["max_chars"], basis or before_arm.get("max_chars_basis")
    if cap is None:
        cap = DEFAULT_MAX_CHARS
    if cap is not None:
        arm = voice["backends"][backend_kind]
        arm["max_chars"] = int(cap)
        arm["max_chars_basis"] = basis or "placeholder"

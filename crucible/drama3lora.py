"""Install a Drama 3 LoRA adapter as a voice, to run over the base at runtime (opt-in).

`install-fused` bakes a fine-tune into a copy of the weights (an overlay on the Mac, an int8
folder on the PC). This installs the same fine-tune as a small ADAPTER: the voice's arm names
the BASE's directory (the pulled drama3-zeroshot weights) and the adapter directory, and the
engine applies the LoRA at run time (MLX: `mlx_lora`; sglang-omni: the env patch
`sglang-omni-drama3-lora`). Nothing here builds or copies weights beyond the 97 MB adapter, so a
voice switch is a load of that directory, not a 4.4 GB overlay.

Two steps, both on the machine that has torch for the first:

  crucible voices convert-lora LORA.pt OUT_DIR --voice-json voice.json [--alpha 32]
      the training run's `lora-NNNNN.pt` -> OUT_DIR/{adapter.safetensors, adapter.json,
      voice.json} (crucible_higgs.engine.drama3.lora, run in the tts env)
  crucible voices install-lora OUT_DIR --id <voice id>
      checks the adapter and the export's voice.json against the base pinned here, copies the
      adapter under voices/_adapters/<sha12>/ and writes the voice manifest.

The same refusals as install-fused apply (RAS and prompt are the engines' own), and the base is
the one the export names for this machine: `cuda-linux` is the int4 checkpoint the LoRA was
trained against (the PC runs base plus adapter as the fused model computes), `mlx-darwin` is
the Mac's pinned GGUF line, whose MLX counterpart (the 8-bit mlx-audio base) is not the
weights the LoRA was trained against: the Mac runs base plus adapter, not the fused model's
dense weights, and `mlx_lora.base_drift` measures the difference.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import drama3fused, jobenv, weights
from .backend import CUDA_LINUX, MLX_DARWIN
from .config import Config
from .drama3fused import (
    BASE_VOICE, FISH_SAMPLING, WORKER_ROOT, FusedInstallError, apply_pacing, check_export,
    read_export,
)
from .narratorengines import DRAMA3
from .voicecatalog import engine_voices
from .voices import TEST_KEY, home_voices_dir, write_home_voice

ADAPTER_DIR = "_adapters"
#: What the adapter's low-rank factors and the adapter's own working memory add to the base's
#: declared estimate: the 24 M parameters in bf16 are 48.5 MB, plus the rank-r activations of
#: a prefill (a few MB), plus margin.
ADAPTER_MARGIN_BYTES = 256 * 2**20


class AdapterInstallError(FusedInstallError):
    ...


@dataclass(frozen=True)
class Installed:
    voice_id: str
    directory: Path
    copied: bool
    base_path: Path
    identity: str
    flags: tuple[str, ...]


def _format_module():
    """crucible_higgs.engine.drama3.lora, loaded by path: it is stdlib-only to import (the
    worker package is not on this process's path, and importing it whole would pull MLX or
    sglang code in for nothing)."""
    path = WORKER_ROOT / "crucible_higgs" / "engine" / "drama3" / "lora.py"
    spec = importlib.util.spec_from_file_location("crucible_drama3_lora_format", path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module          # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


def convert(
    config: Config,
    backend_kind: str,
    lora: Path,
    out: Path,
    *,
    voice_json: Path | None,
    alpha: float | None,
    dtype: str = "float32",
    say: Callable[[str], None] = print,
    run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run the converter in the tts env (it needs torch + safetensors). alpha comes from
    voice.json's fused.alpha unless given."""
    if alpha is None:
        if voice_json is None:
            raise AdapterInstallError(
                "the adapter's alpha is not in the .pt; give --voice-json (its fused.alpha) or --alpha")
        try:
            alpha = float(json.loads(voice_json.read_text(encoding="utf-8"))["fused"]["alpha"])
        except (OSError, ValueError, KeyError, TypeError):
            raise AdapterInstallError(
                f"{voice_json} states no fused.alpha; give --alpha") from None
    python = jobenv.require_env(config.home, jobenv.tts_env(DRAMA3, backend_kind, None), backend_kind)
    command = [str(python), "-m", "crucible_higgs.engine.drama3.lora", "convert",
               str(lora), str(out), "--alpha", repr(float(alpha)), "--dtype", dtype]
    if voice_json is not None:
        command += ["--voice-json", str(voice_json)]
    done = run(command, env={**os.environ, "PYTHONPATH": str(WORKER_ROOT)},
               capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise AdapterInstallError(f"the LoRA conversion failed:\n{done.stderr[-3000:]}")
    say(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "converted")
    return json.loads(done.stdout.strip() or "{}")


def _base(config: Config, backend_kind: str, document: dict[str, Any]) -> tuple[Path, str, str | None]:
    """(the base's directory, its revision, the GGUF's name on the Mac) for this machine.

    cuda-linux: voice.json's base must be the pinned int4 checkpoint's REVISION (the repo name
    differs between the export and the pin, the commit is the identity). mlx-darwin: the
    pinned GGUF line, as install-fused requires."""
    if backend_kind == MLX_DARWIN:
        gguf, revision, name = drama3fused._base(config, document)
        return gguf.parent, revision, name
    manifest = engine_voices().get(BASE_VOICE)
    if manifest is None or not manifest.supports(backend_kind):
        raise AdapterInstallError(f"this build ships no {BASE_VOICE} arm for {backend_kind}")
    spec = manifest.spec(backend_kind)
    stated = (document.get("bases") or {}).get(backend_kind)
    if not isinstance(stated, str) or stated.rsplit("@", 1)[-1] != spec.revision:
        raise AdapterInstallError(
            f"voice.json says the adapter was trained against {stated!r} on {backend_kind}, "
            f"and this build pins revision {spec.revision}")
    found = weights.installed(config, manifest, spec)
    if found is None:
        raise AdapterInstallError(
            f"the base is not pulled here: run `crucible voices pull {BASE_VOICE}` first")
    return Path(found.path), spec.revision, None


def _display(document: dict[str, Any], voice_id: str, test: bool, production: bool,
             display: str | None, like: str | None) -> str:
    """The voice's display name (see `install`)."""
    if display:
        return display
    for earlier in (voice_id, like):
        if earlier is None:
            continue
        kept = drama3fused._installed_voice(earlier).get("display")
        if kept and not (production and ", TEST)" in kept):
            return kept
    if production:
        return str(document["voice"])
    return f"{document['voice']} (Drama 3 LoRA adapter{', TEST' if test else ''})"


def _place(adapter_dir: Path, sha: str, say: Callable[[str], None]) -> tuple[Path, bool]:
    """The adapter under voices/_adapters/<sha12>/, so the manifest does not depend on where
    the export was left. A file already there is this adapter (the directory is keyed by the
    weights' sha256)."""
    target = home_voices_dir() / ADAPTER_DIR / sha[:12]
    if (target / "adapter.safetensors").is_file() and (target / "adapter.json").is_file():
        return target, False
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for name in ("adapter.safetensors", "adapter.json", "voice.json"):
        if (adapter_dir / name).is_file():
            shutil.copyfile(adapter_dir / name, partial / name)
    shutil.rmtree(target, ignore_errors=True)
    partial.replace(target)
    say(f"adapter placed at {target}")
    return target, True


def _trained_base_module():
    """crucible_higgs.engine.drama3.trained_base, loaded by path (stdlib at import; MLX is
    imported only inside its build)."""
    path = WORKER_ROOT / "crucible_higgs" / "engine" / "drama3" / "trained_base.py"
    spec = importlib.util.spec_from_file_location("crucible_drama3_trained_base", path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def ensure_trained_base(
    config: Config,
    backend_kind: str,
    adapter_dir: Path,
    *,
    say: Callable[[str], None] = print,
    run: Callable[..., Any] = subprocess.run,
) -> Path | None:
    """The trained base an adapter runs over on the Mac (`<voices>/_trained_base/<key>`, the
    int4 checkpoint's own dense linears held exactly in MLX 4-bit plus its bf16 tower), built
    here when it is missing, so installing an adapter needs no hand step. None on the PC: the
    sglang server's base IS the int4 checkpoint. Built from the pin the adapter names, in
    the tts env (MLX), under a `.partial` name and renamed whole."""
    if backend_kind != MLX_DARWIN:
        return None
    fmt = _format_module()
    meta = fmt.load_adapter(str(adapter_dir)).meta
    if fmt.trained_on_mlx_build(meta):
        say("trained on the MLX 4-bit build itself: it runs over that build, no trained base")
        return None
    pin = fmt.base_pin(meta)
    if not pin:
        raise AdapterInstallError(
            f"{adapter_dir}/adapter.json names no base it was trained against (bases), so no "
            "trained base can be built for it; convert it again with --voice-json")
    trained = _trained_base_module()
    target = home_voices_dir() / trained.ROOT_NAME / trained.key(pin)
    if (target / trained.META_FILE).is_file() and (target / trained.WEIGHTS_FILE).is_file():
        return target
    python = jobenv.require_env(config.home, jobenv.tts_env(DRAMA3, backend_kind, None), backend_kind)
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    say(f"building the trained base for {pin} (~2.4 GB fetched by range reads; once per base)")
    done = run([str(python), "-m", "crucible_higgs.engine.drama3.trained_base", "build",
                str(partial), "--pin", pin],
               env={**os.environ, "PYTHONPATH": str(WORKER_ROOT)},
               capture_output=True, text=True, check=False)
    if done.returncode != 0:
        shutil.rmtree(partial, ignore_errors=True)
        raise AdapterInstallError(f"the trained base build failed:\n{done.stderr[-3000:]}")
    shutil.rmtree(target, ignore_errors=True)
    partial.replace(target)
    say(f"trained base placed at {target}")
    return target


def install(
    config: Config,
    backend_kind: str,
    adapter_dir: Path,
    voice_id: str,
    *,
    say: Callable[[str], None] = print,
    target_chars: int | None = None,
    max_chars: int | None = None,
    max_chars_basis: str | None = None,
    production: bool = False,
    display: str | None = None,
    like: str | None = None,
    run: Callable[..., Any] = subprocess.run,
) -> Installed:
    """Place the adapter, make sure its base exists (the Mac builds the trained base when
    it is missing), and write the voice manifest.

    `production` makes an ordinary voice of an export that says `status: test`: listed in
    /v1/voices and the catalog like any other, not a screening voice. `display` names it;
    without one an earlier install of this id keeps its display, else `like`'s (the fused
    voice this adapter replaces), else the export's voice name (production) or that name
    with "(Drama 3 LoRA adapter)" (not). `like` also lends its pace, caps and guards where
    this id's own earlier install states none, as install-fused carries them forward."""
    if backend_kind not in (CUDA_LINUX, MLX_DARWIN):
        raise AdapterInstallError(f"no Drama 3 adapter runs on {backend_kind}")
    fmt = _format_module()
    try:
        adapter = fmt.load_adapter(str(adapter_dir), check_sha=True)
    except fmt.AdapterError as exc:
        raise AdapterInstallError(str(exc)) from None
    if fmt.trained_on_mlx_build(adapter.meta) and backend_kind != MLX_DARWIN:
        raise AdapterInstallError(
            f"{adapter_dir} was trained on the Mac over the MLX 4-bit build; the PC's int4 base "
            "is a different base, so it would drift there. Install it on the Mac, or train "
            "over the trained base (the PC's int4 layers) so one adapter runs on both")
    if adapter.has_experts and backend_kind == CUDA_LINUX:
        raise AdapterInstallError(
            f"{adapter_dir} adapts expert modules, and sglang-omni's Marlin MoE has no LoRA "
            "path yet (the MLX backend does); this voice cannot run adapter-style on the PC")
    document = read_export(adapter_dir)
    flags = check_export(document)
    for flag in flags:
        say(f"flag: {flag}")
    base_path, revision, base_file = _base(config, backend_kind, document)
    sha = adapter.meta["sha256"]
    placed, copied = _place(adapter_dir, sha, say)
    ensure_trained_base(config, backend_kind, placed, say=say, run=run)
    identity = f"{revision[:12]}+lora-{sha[:12]}"
    manifest = engine_voices()[BASE_VOICE]
    base_arm = manifest.spec(backend_kind)
    test = document.get("status") == "test" and not production
    if like is not None and not drama3fused._installed_voice(like):
        raise AdapterInstallError(f"--like {like!r}: no installed voice of that id to carry from")
    arm: dict[str, Any] = {
        "path": str(base_path),
        "identity": identity,
        "adapter": str(placed),
        "memory_bytes_estimate": (
            base_arm.memory_bytes_estimate + adapter.bytes_at(2) + ADAPTER_MARGIN_BYTES),
        "estimate_basis": "declared",
        "estimate_note": (
            f"{BASE_VOICE}'s declared {base_arm.memory_bytes_estimate / 1e9:.1f} GB plus the "
            f"adapter's {adapter.bytes_at(2) / 2**20:.0f} MiB of bf16 factors and "
            f"{ADAPTER_MARGIN_BYTES // 2**20} MiB margin; no fused overlay is held"),
        "sampling": dict(FISH_SAMPLING),
    }
    if base_file is not None:
        arm["files"] = [base_file]
    voice: dict[str, Any] = {
        "id": voice_id,
        "display": _display(document, voice_id, test, production, display, like),
        "kind": "checkpoint",
        "narrator_engine": DRAMA3,
        "language": "en",
        "sample_rate": 44100,
        "pace": drama3fused.band_pace(document),
        "backends": {backend_kind: arm},
    }
    if test:
        voice[TEST_KEY] = True
    apply_pacing(voice, backend_kind, document, voice_id, say=say, target_chars=target_chars,
                 max_chars=max_chars, max_chars_basis=max_chars_basis, carry_from=like)
    written = write_home_voice(voice_id, {"voice": voice})
    say(f"installed {voice_id} as an adapter over {base_path}"
        f"{' (test: loadable by name, never offered)' if test else ''}")
    if len(written.anchors) > 1:
        # CRU-88: a voice with several anchors keeps every one still intact on disk.
        say(f"kept its {len(written.anchors)} anchors ("
            + ", ".join(f"{a.seconds:.1f} s" for a in written.anchors) + ")")
    elif written.anchor is not None:
        say(f"kept its anchor ({written.anchor.seconds:.1f} s, sha256 "
            f"{written.anchor.sha256[:12]})")
    return Installed(voice_id=voice_id, directory=placed, copied=copied, base_path=base_path,
                     identity=identity, flags=flags)

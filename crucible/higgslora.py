"""Install a Higgs v3 LoRA adapter as a voice, to run over the base at runtime (opt-in).

Every fine-tuned Higgs voice ships as a MERGED checkpoint (~8.5 GB, a server or process started
ON it, ~110 s to switch). This installs the same fine-tune as a small ADAPTER (264 MB): the
voice's arm names the BASE's directory (the pulled `higgs-default` weights, `bosonai/higgs-tts-3-4b`)
and the adapter directory, and the engine applies the LoRA at run time (MLX: `higgs/mlx_lora`;
sglang-omni: the env patch `sglang-omni-higgs-lora`), switching between adapter voices in place.
vllm-omni cannot (its talker implements no SupportsLoRA); the PC serves Higgs on sglang-omni.
Merged voices are unaffected and keep working.

Two steps (the same commands as Drama 3's; they route on what they are given):

  crucible voices convert-lora PEFT_DIR OUT_DIR [--voice NAME]
      a PEFT adapter directory (adapter_config.json + adapter_model.safetensors, a training
      run's ckpt-NNNN) -> OUT_DIR/{adapter.safetensors, adapter.json}
      (crucible_higgs.engine.higgs.lora, run in the tts env). The base the adapter must run
      over is this build's `higgs-default` pin.
  crucible voices install-lora OUT_DIR --id <voice id> [--like <merged voice>] [--production]
      checks the adapter against the base pinned here (revision AND the base's geometry),
      copies it under voices/_adapters/<sha12>/ and writes the voice manifest. `--like` carries
      the merged voice's display, pace, chunk caps, sampling, takes and serving numbers.

THE BASE. The merges came from the bosonai snapshot 239f63fb (their merge_manifest.json says
so), which is `higgs-default`'s revision on both machines. A base mismatch audibly changed Drama
3's prosody, so an adapter that names another revision is refused; `--like` also checks the
merged voice's own merge_manifest.json when it is on this machine.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from . import drama3lora, jobenv, weights
from .backend import CUDA_LINUX, MLX_DARWIN
from .config import Config
from .drama3fused import WORKER_ROOT, FusedInstallError
from .narratorengines import HIGGS_V3
from .voicecatalog import engine_voices, load_all_voices
from .voices import TEST_KEY, VoiceError, voice_document, write_home_voice

BASE_VOICE = "higgs-default"
#: What the adapter's low-rank factors and the adapter's own working memory add to the base's
#: declared estimate: the 66 M parameters in bf16 are 126 MiB, plus the rank-r activations of a
#: prefill (a few MB), plus margin.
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


def _format_module():
    """crucible_higgs.engine.higgs.lora, loaded by path: it is stdlib-only to import (the worker
    package is not on this process's path, and importing it whole would pull MLX or sglang code
    in for nothing)."""
    path = WORKER_ROOT / "crucible_higgs" / "engine" / "higgs" / "lora.py"
    spec = importlib.util.spec_from_file_location("crucible_higgs_lora_format", path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module          # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


def is_peft_dir(path: Path) -> bool:
    """A PEFT adapter directory, as a training run's ckpt-NNNN is."""
    return (path / "adapter_config.json").is_file() and (path / "adapter_model.safetensors").is_file()


def is_higgs_adapter(path: Path) -> bool:
    """A converted adapter directory of THIS format (the Drama 3 one has another `format`)."""
    try:
        meta = json.loads((path / "adapter.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(meta, dict) and meta.get("format") == _format_module().FORMAT


def base_pin(backend_kind: str) -> str:
    """`REPO@REVISION` of the base this build runs adapters over on this machine."""
    manifest = engine_voices().get(BASE_VOICE)
    if manifest is None or not manifest.supports(backend_kind):
        raise AdapterInstallError(f"this build ships no {BASE_VOICE} arm for {backend_kind}")
    spec = manifest.spec(backend_kind)
    return f"{spec.hf_repo}@{spec.revision}"


def convert(
    config: Config,
    backend_kind: str,
    peft_dir: Path,
    out: Path,
    *,
    voice: str | None = None,
    dtype: str = "float32",
    say: Callable[[str], None] = print,
    run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run the converter in the tts env (it needs numpy + safetensors)."""
    if not is_peft_dir(peft_dir):
        raise AdapterInstallError(
            f"{peft_dir} is not a PEFT adapter directory: it needs adapter_config.json and "
            "adapter_model.safetensors")
    python = jobenv.require_env(config.home, jobenv.tts_env(HIGGS_V3, backend_kind, None), backend_kind)
    command = [str(python), "-m", "crucible_higgs.engine.higgs.lora", "convert",
               str(peft_dir), str(out), "--base-pin", base_pin(backend_kind), "--dtype", dtype]
    if voice:
        command += ["--voice", voice]
    done = run(command, env={**os.environ, "PYTHONPATH": str(WORKER_ROOT)},
               capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise AdapterInstallError(f"the LoRA conversion failed:\n{done.stderr[-3000:]}")
    say(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "converted")
    return json.loads(done.stdout.strip() or "{}")


def _base(backend_kind: str, config: Config, meta: dict[str, Any], fmt) -> tuple[Path, Any, Any]:
    """(the base's directory, its manifest, its arm): the pulled higgs-default weights, at the
    revision the adapter was trained against."""
    manifest = engine_voices().get(BASE_VOICE)
    if manifest is None or not manifest.supports(backend_kind):
        raise AdapterInstallError(f"this build ships no {BASE_VOICE} arm for {backend_kind}")
    spec = manifest.spec(backend_kind)
    stated = fmt.pin_revision((meta.get("bases") or {}).get(backend_kind) or fmt.base_pin(meta))
    if not stated or stated != spec.revision:
        raise AdapterInstallError(
            f"the adapter was trained against {stated!r} and this build pins {BASE_VOICE} at "
            f"{spec.revision} on {backend_kind}. A base mismatch changes the voice's prosody "
            "audibly (Drama 3's did), so it is refused rather than run")
    found = weights.installed(config, manifest, spec)
    if found is None:
        raise AdapterInstallError(
            f"the base is not pulled here: run `crucible voices pull {BASE_VOICE}` first")
    return Path(found.path), manifest, spec


def _check_geometry(base_path: Path, adapter: Any, fmt) -> None:
    try:
        document = json.loads((base_path / "config.json").read_text(encoding="utf-8"))
        text_config = document["text_config"]
    except (OSError, ValueError, KeyError) as exc:
        raise AdapterInstallError(f"{base_path}/config.json has no readable text_config ({exc})") from None
    try:
        fmt.check_geometry(adapter, text_config)
    except (fmt.AdapterError, KeyError, ValueError) as exc:
        raise AdapterInstallError(f"the adapter does not fit the base at {base_path}: {exc}") from None


def _check_merge_of(like: str, adapter_meta: dict[str, Any], fmt) -> None:
    """When the merged voice `like` is on this machine and carries its merge_manifest.json, the
    snapshot it was merged from must be the revision the adapter says it runs over."""
    manifest = load_all_voices().get(like)
    if manifest is None:
        return
    for spec in manifest.backends.values():
        try:
            found = Path(spec.path) if spec.path else None
        except TypeError:
            found = None
        if found is None:
            continue
        merge = found / "merge_manifest.json"
        if merge.is_file():
            try:
                snapshot = json.loads(merge.read_text(encoding="utf-8")).get("snapshot", "")
            except (OSError, ValueError):
                return
            revision = Path(str(snapshot).rstrip("/")).name
            want = fmt.pin_revision(fmt.base_pin(adapter_meta))
            if revision and want and revision != want:
                raise AdapterInstallError(
                    f"--like {like!r} was merged from base {revision}; the adapter says {want}")
            return


def _display(voice_id: str, like_display: str | None, production: bool, display: str | None,
             voice_name: str | None) -> str:
    if display:
        return display
    if like_display and not (production and ", TEST)" in like_display):
        return like_display
    base = voice_name or voice_id
    return base if production else f"{base} (Higgs LoRA adapter)"


def install(
    config: Config,
    backend_kind: str,
    adapter_dir: Path,
    voice_id: str,
    *,
    say: Callable[[str], None] = print,
    production: bool = False,
    display: str | None = None,
    like: str | None = None,
) -> Installed:
    """Place the adapter and write the voice manifest.

    `like` (a merged voice of this machine) lends its display, pace, chunk caps, sampling,
    takes, pacing guards and serving numbers, which is what makes the adapter voice a drop-in
    for it; without it the base's own (the `higgs-default` row) are used and the voice packs at
    the base's placeholder cap. `production` makes the voice an ordinary one (a `like` that is a
    screening voice does not make it one); `display` names it."""
    if backend_kind not in (CUDA_LINUX, MLX_DARWIN):
        raise AdapterInstallError(f"no Higgs adapter runs on {backend_kind}")
    fmt = _format_module()
    try:
        adapter = fmt.load_adapter(str(adapter_dir), check_sha=True)
    except fmt.AdapterError as exc:
        raise AdapterInstallError(str(exc)) from None
    base_path, base_manifest, base_arm = _base(backend_kind, config, adapter.meta, fmt)
    _check_geometry(base_path, adapter, fmt)
    like_manifest = None
    if like is not None:
        like_manifest = load_all_voices().get(like)
        if like_manifest is None:
            raise AdapterInstallError(f"--like {like!r}: no voice of that id to carry from")
        if like_manifest.narrator_engine != HIGGS_V3:
            raise AdapterInstallError(f"--like {like!r} is a {like_manifest.narrator_engine} voice")
        _check_merge_of(like, adapter.meta, fmt)
    carried, _ = voice_document(like_manifest or base_manifest)
    voice: dict[str, Any] = dict(carried["voice"])
    sha = adapter.meta["sha256"]
    placed, copied = drama3lora._place(adapter_dir, sha, say)
    identity = f"{base_arm.revision[:12]}+lora-{sha[:12]}"
    carried_arm = (like_manifest.spec(backend_kind) if like_manifest is not None
                   and like_manifest.supports(backend_kind) else base_arm)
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
            f"{ADAPTER_MARGIN_BYTES // 2**20} MiB margin; no merged checkpoint is held"),
        "sampling": dict(carried_arm.sampling),
    }
    if carried_arm.sampling_reason:
        arm["sampling_reason"] = carried_arm.sampling_reason
    if carried_arm.max_chars is not None:
        arm["max_chars"] = carried_arm.max_chars
        if carried_arm.max_chars_basis:
            arm["max_chars_basis"] = carried_arm.max_chars_basis
    arm.update(carried_arm.facts.to_document())
    voice["id"] = voice_id
    voice.pop("weights_of", None)
    voice["kind"] = "checkpoint"
    voice["display"] = _display(
        voice_id, voice.get("display") if like_manifest is not None else None, production, display,
        adapter.meta.get("voice"))
    voice["backends"] = {backend_kind: arm}
    if production or like_manifest is None:
        voice.pop(TEST_KEY, None)
    if voice.get("serving") is None:
        raise AdapterInstallError(
            f"no serving width for {HIGGS_V3} on this machine; set the [tts.{HIGGS_V3}] table "
            "(max_num_seqs) in config.toml, as `crucible voices pull` asks")
    try:
        write_home_voice(voice_id, {"voice": voice})
    except VoiceError as exc:
        raise AdapterInstallError(str(exc)) from None
    say(f"installed {voice_id} as an adapter over {base_path}")
    return Installed(voice_id=voice_id, directory=placed, copied=copied, base_path=base_path,
                     identity=identity)

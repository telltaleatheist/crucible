"""Which fused Drama 3 builds an installed adapter makes redundant (Owen, 2026-12-10: "we can
delete the full fuse once we have the adapter on the platform").

READ ONLY. `crucible voices retire-fused` lists, for every adapter voice that passes its
checks, the fused voices and build directories made from the SAME export (the adapter's
`voice.json` states the overlay's sha256; a fused build's stamp, `crucible-fused.json`, states
the overlay it was built from). It never removes anything: Owen approves each deletion, and
what it prints is what he would be approving.

An adapter is VERIFIED here when
  - its files hash to what adapter.json states (the weights have not been touched since the
    install), and its export's voice.json names the overlay it replaces;
  - its voice is a production voice, not a screening one (voices.TEST_KEY): somebody said it
    is the one to use;
  - its base is present: the pulled int4 checkpoint on the PC, the trained base on the Mac
    (`install-lora` builds it).
The report says what it did NOT check: that the adapter SOUNDS like the fused build. That is
the live equivalence and listening check, and no code here stands in for it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .backend import MLX_DARWIN
from .config import Config
from .drama3lora import _format_module, _trained_base_module
from .narratorengines import DRAMA3
from .voicecatalog import load_all_voices
from .voices import VoiceManifest

FUSED_STAMP = "crucible-fused.json"


def _bytes_of(directory: Path) -> int:
    total = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def _export_overlay_sha(adapter_dir: Path) -> str | None:
    """The overlay sha256 the adapter's export (the voice.json placed beside it) says it was
    fused from."""
    try:
        document = json.loads((adapter_dir / "voice.json").read_text(encoding="utf-8"))
        sha = (document.get("fused") or {}).get("sha256")
    except (OSError, ValueError):
        return None
    return sha if isinstance(sha, str) and sha else None


def check_adapter(manifest: VoiceManifest, backend_kind: str) -> dict[str, Any]:
    """The verification of one adapter voice: {'verified': bool, 'problems': [...], ...}."""
    spec = manifest.spec(backend_kind)
    adapter_dir = Path(spec.adapter)
    problems: list[str] = []
    overlay_sha = None
    fmt = _format_module()
    try:
        fmt.load_adapter(str(adapter_dir), check_sha=True)
    except fmt.AdapterError as exc:
        problems.append(f"the adapter does not verify: {exc}")
    else:
        overlay_sha = _export_overlay_sha(adapter_dir)
        if overlay_sha is None:
            problems.append("the adapter's voice.json names no fused overlay it replaces")
    if manifest.test:
        problems.append("it is a test voice (install-lora --production makes it a voice)")
    if backend_kind == MLX_DARWIN:
        trained = _trained_base_module()
        if trained.for_adapter(str(adapter_dir)) is None:
            problems.append("its trained base is not built (install-lora builds it)")
    elif spec.path is None or not (Path(spec.path) / "config.json").is_file():
        problems.append(f"its base is not present at {spec.path}")
    return {"voice": manifest.id, "adapter": str(adapter_dir), "overlay_sha256": overlay_sha,
            "verified": not problems, "problems": problems}


def fused_builds(voices: dict[str, VoiceManifest], backend_kind: str) -> dict[str, dict[str, Any]]:
    """{build directory: {'overlay_sha256', 'voices': [ids], 'bytes'}} for every voice whose
    arm names a directory carrying a fused-build stamp."""
    found: dict[str, dict[str, Any]] = {}
    for manifest in voices.values():
        if manifest.narrator_engine != DRAMA3 or not manifest.supports(backend_kind):
            continue
        spec = manifest.spec(backend_kind)
        if spec.adapter is not None or spec.path is None:
            continue
        stamp = Path(spec.path) / FUSED_STAMP
        if not stamp.is_file():
            continue
        try:
            sha = json.loads(stamp.read_text(encoding="utf-8")).get("overlay_sha256")
        except (OSError, ValueError):
            sha = None
        entry = found.setdefault(
            spec.path, {"directory": spec.path, "overlay_sha256": sha, "voices": [],
                        "bytes": _bytes_of(Path(spec.path))})
        entry["voices"].append(manifest.id)
    return found


def report(config: Config, backend_kind: str,
           voices: dict[str, VoiceManifest] | None = None) -> dict[str, Any]:
    """{'backend', 'adapters': [...], 'removable': [{'fused_voices', 'directory', 'bytes',
    'replaced_by'}], 'unmatched_fused': [...], 'not_checked': str}."""
    voices = load_all_voices() if voices is None else voices
    adapters = [
        check_adapter(manifest, backend_kind)
        for manifest in voices.values()
        if manifest.narrator_engine == DRAMA3 and manifest.supports(backend_kind)
        and manifest.spec(backend_kind).adapter is not None
    ]
    builds = fused_builds(voices, backend_kind)
    removable, matched = [], set()
    for build in builds.values():
        replaced_by = [a["voice"] for a in adapters
                       if a["verified"] and a["overlay_sha256"]
                       and a["overlay_sha256"] == build["overlay_sha256"]]
        if replaced_by:
            matched.add(build["directory"])
            removable.append({
                "fused_voices": sorted(build["voices"]), "directory": build["directory"],
                "bytes": build["bytes"], "replaced_by": sorted(replaced_by),
                "note": ("the overlay file is a hard link to the export's own where the "
                         "filesystem allowed; deleting the build frees the GGUF, not the export"),
            })
    return {
        "backend": backend_kind,
        "adapters": adapters,
        "removable": removable,
        "unmatched_fused": sorted(d for d in builds if d not in matched),
        "not_checked": ("whether each adapter sounds like its fused build: run the live "
                        "equivalence and listen before approving a deletion"),
    }


def render(result: dict[str, Any]) -> str:
    lines = [f"Drama 3 adapters on {result['backend']}:"]
    if not result["adapters"]:
        lines.append("  none installed (crucible voices install-lora)")
    for adapter in result["adapters"]:
        state = "verified" if adapter["verified"] else "NOT verified"
        lines.append(f"  {adapter['voice']}: {state}")
        lines += [f"      - {problem}" for problem in adapter["problems"]]
    lines.append("")
    if result["removable"]:
        lines.append("Fused builds an adapter replaces (nothing has been deleted):")
        for item in result["removable"]:
            lines.append(
                f"  {', '.join(item['fused_voices'])}  <- {', '.join(item['replaced_by'])}\n"
                f"      {item['directory']}  ({item['bytes'] / 2 ** 30:.1f} GiB)")
    else:
        lines.append("No fused build is made redundant by a verified adapter yet.")
    if result["unmatched_fused"]:
        lines.append("")
        lines.append("Fused builds with no verified adapter from the same export (keep):")
        lines += [f"  {directory}" for directory in result["unmatched_fused"]]
    lines += ["", f"Not checked: {result['not_checked']}."]
    return "\n".join(lines)

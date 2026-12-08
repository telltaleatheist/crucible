"""Let sglang-omni 0.2.0's Fish Audio S2-Pro run on SM86 (the RTX 3090 Ti).

Upstream gates S2-Pro's Fast-AR decoder on a list of VALIDATED GPU generations,
not on a hardware feature: SM89/100/120 take the flashinfer path, SM90 takes FA3,
and anything else is refused at startup ("FishAudio S2-Pro Fast-AR does not
support SM86"). SM86 runs the same flashinfer path SM89 does: proven on owens-pc
2026-12-07 (CRU-52), a word-perfect zero-shot render, with nothing else changed.
The list is checked in two places, and both take SM86:

  models/fishaudio_s2_pro/engine_builder.py
      _VALIDATED_AUTO_ATTENTION_BACKENDS gains `86: "flashinfer"`
  models/fishaudio_s2_pro/fish_speech/models/text2semantic/audio_decoder.py
      fast_ar_uses_fa3: `sm_version in (89, 100, 120)` takes 86 too

flashinfer JIT-compiles its SM86 kernels on the first start, which is why the
recipe pins nvidia-cuda-nvcc, -crt and nvidia-nvvm to the runtime's 13.0.

Usage: <env python> patch_sglang_omni_s2pro_sm86.py <env prefix>

Idempotent by marker; all-or-nothing across the two files; pinned to
sglang-omni 0.2.0. A .orig snapshot of each file is kept.
"""

import glob
import os
import re
import shutil
import sys

PACKAGE_REL = "sglang_omni/models/fishaudio_s2_pro"
VERSION_REL = "sglang_omni/__init__.py"
EXPECTED_VERSION = "0.2.0"

TAG = "# PATCH (crucible s2pro-sm86 v1, envs/tts/patches/patch_sglang_omni_s2pro_sm86.py)"

EDITS = {
    "engine_builder.py": (
        (
            "_VALIDATED_AUTO_ATTENTION_BACKENDS = {\n"
            "    89: \"flashinfer\",\n",
            "_VALIDATED_AUTO_ATTENTION_BACKENDS = {\n"
            "    86: \"flashinfer\",  " + TAG + "\n"
            "    89: \"flashinfer\",\n",
        ),
    ),
    "fish_speech/models/text2semantic/audio_decoder.py": (
        (
            "    if sm_version in (89, 100, 120):\n",
            "    if sm_version in (86, 89, 100, 120):  " + TAG + "\n",
        ),
    ),
}


def package_dir(prefix: str) -> str:
    hits = sorted(
        {
            os.path.realpath(p)
            for p in glob.glob(
                f"{prefix}/lib/python*/site-packages/{PACKAGE_REL}/engine_builder.py"
            )
        }
    )
    if not hits:
        raise SystemExit(
            f"NOT_FOUND: no {PACKAGE_REL}/engine_builder.py under "
            f"{prefix}/lib/python*/site-packages"
        )
    if len(hits) > 1:
        raise SystemExit(
            f"AMBIGUOUS: {len(hits)} distinct site-packages trees under {prefix}: {hits}"
        )
    return os.path.dirname(hits[0])


def read(path: str) -> str:
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read()


def fail(code: str, message: str) -> None:
    print(f"{code}: {message}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    prefix = (sys.argv[1] if len(sys.argv) > 1 else "").rstrip("/")
    if not prefix:
        raise SystemExit("usage: patch_sglang_omni_s2pro_sm86.py <env-prefix>")
    package = package_dir(prefix)
    paths = {name: os.path.join(package, *name.split("/")) for name in EDITS}
    live = {name: read(path) for name, path in paths.items()}
    todo = [name for name in EDITS if TAG not in live[name]]
    if not todo:
        for name in EDITS:
            print("ALREADY_PATCHED " + paths[name])
        return
    version_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(package))), VERSION_REL
    )
    found = re.search(r'__version__\s*=\s*"([^"]+)"', read(version_path))
    version = found.group(1) if found else None
    if version != EXPECTED_VERSION:
        fail(
            "VERSION_MISMATCH",
            f"this patch was derived against sglang-omni {EXPECTED_VERSION} and "
            f"{version_path} says {version!r}; re-derive it",
        )
    plan = {}
    for name in todo:
        patched = live[name]
        for old, new in EDITS[name]:
            if patched.count(old) != 1:
                fail(
                    "ANCHOR_NOT_FOUND",
                    f"expected exactly one {old.strip()[:80]!r} in {paths[name]}, "
                    f"found {patched.count(old)}",
                )
            patched = patched.replace(old, new)
        plan[name] = patched
    for name, patched in plan.items():
        shutil.copy2(paths[name], paths[name] + ".orig")
        with open(paths[name], "w", encoding="utf-8", newline="") as handle:
            handle.write(patched)
        print("PATCHED " + paths[name])
    for name in EDITS:
        if name not in plan:
            print("ALREADY_PATCHED " + paths[name])


if __name__ == "__main__":
    main()

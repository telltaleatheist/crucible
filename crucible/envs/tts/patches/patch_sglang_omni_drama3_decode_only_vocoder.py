"""Load only the decode half of the codec in Fish Audio Drama 3's vocoder stage (sglang-omni 0.2.0).

The vocoder stage loads the whole Fish DAC codec (1.87 GB of fp32), straight onto its
device, but it only ever decodes: from_indices runs the quantizer's codebooks,
post_module and upsample, then the decoder. The encoder (551 MiB), the quantizer's
pre_module (433 MiB) and downsample (80 MiB) serve reference encoding, which the
preprocessing stage does with its own copy of the codec. On the PC's 3090 Ti the
difference decides whether the vocoder fits on the card beside Drama 3 int4 (CRU-55).

The patch loads the codec on the CPU, swaps those three modules for nn.Identity, folds
the weight norm and only then moves it to the stage's device. Decode is unchanged:
the same fp32 weights run the same ops.

  models/fishaudio_drama3/stages.py   create_vocoder_executor

Usage: <env python> patch_sglang_omni_drama3_decode_only_vocoder.py <env prefix>

Idempotent by marker; pinned to sglang-omni 0.2.0. A .orig snapshot is kept.
"""

import glob
import os
import re
import shutil
import sys

PACKAGE_REL = "sglang_omni/models/fishaudio_drama3"
VERSION_REL = "sglang_omni/__init__.py"
EXPECTED_VERSION = "0.2.0"
TARGET = "stages.py"

TAG = (
    "# PATCH (crucible drama3-decode-only-vocoder v1, "
    "envs/tts/patches/patch_sglang_omni_drama3_decode_only_vocoder.py)"
)

EDITS = (
    (
        "    codec = load_codec(resolve_codec_directory(codec_path), resolved_device)\n"
        "    codec.fold_weight_norm()\n",
        "    " + TAG + "\n"
        "    # Decode only: the encoder, pre_module and downsample encode references,\n"
        "    # which the preprocessing stage does with its own codec.\n"
        '    codec = load_codec(resolve_codec_directory(codec_path), "cpu")\n'
        "    codec.encoder = torch.nn.Identity()\n"
        "    codec.quantizer.pre_module = torch.nn.Identity()\n"
        "    codec.quantizer.downsample = torch.nn.Identity()\n"
        "    codec.fold_weight_norm()\n"
        "    codec.to(torch_device)\n",
    ),
)


def package_dir(prefix: str) -> str:
    hits = sorted(
        {
            os.path.realpath(p)
            for p in glob.glob(
                f"{prefix}/lib/python*/site-packages/{PACKAGE_REL}/{TARGET}"
            )
        }
    )
    if not hits:
        raise SystemExit(
            f"NOT_FOUND: no {PACKAGE_REL}/{TARGET} under "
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
        raise SystemExit(
            "usage: patch_sglang_omni_drama3_decode_only_vocoder.py <env-prefix>"
        )
    package = package_dir(prefix)
    path = os.path.join(package, TARGET)
    live = read(path)
    if TAG in live:
        print("ALREADY_PATCHED " + path)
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
    patched = live
    for old, new in EDITS:
        if patched.count(old) != 1:
            fail(
                "ANCHOR_NOT_FOUND",
                f"expected exactly one {old.strip()[:80]!r} in {path}, "
                f"found {patched.count(old)}",
            )
        patched = patched.replace(old, new)
    shutil.copy2(path, path + ".orig")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(patched)
    print("PATCHED " + path)


if __name__ == "__main__":
    main()

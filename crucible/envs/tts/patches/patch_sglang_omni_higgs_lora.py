"""Run a Higgs v3 LoRA adapter over the base checkpoint in sglang-omni 0.1.4 (opt-in per voice).

A merged voice is a whole 8.5 GB checkpoint the server is started ON, so switching voice is a
server restart (~110 s). With this patch the server loads the one base checkpoint
(`bosonai/higgs-tts-3-4b`, the `higgs-default` weights) and applies a small adapter (rank 32, 66 M
parameters, 264 MB fp32 on disk) when the environment names one:

    HIGGS_SGL_LORA=<adapter dir>     (crucible_higgs.engine.higgs.lora's format)

Unset, the patched file behaves as stock: both new calls return at once.

  models/higgs_tts/model.py
      imports crucible_lora; HiggsTTSModel.load_weights calls attach_backbone on the backbone
      (`self.backbone.model`, sglang's Qwen3Model) once its weights are loaded; forward calls
      crucible_lora.debug_capture on the backbone's output, which writes the prefill's last
      rows for the live equivalence check when HIGGS_SGL_DEBUG_LOGITS names a directory.
  models/higgs_tts/crucible_lora.py   (new; envs/tts/patches/crucible_higgs_lora.py)
      the runtime, documented there: forward hooks on the fused qkv_proj / o_proj /
      gate_up_proj / down_proj of every layer, persistent device buffers (CUDA-graph
      capturable), a check that every hook ran, hot swap through a mailbox directory.

HOT SWAP. With HIGGS_SGL_SWAP_DIR set the runtime watches that directory and, between requests,
copies another adapter (same base, rank at or below the buffers') into the SAME buffers, so the
server stays up and its CUDA graphs stay valid (crucible_lora.swap).

Usage: <env python> patch_sglang_omni_higgs_lora.py <env prefix>

Idempotent by marker; pinned to sglang-omni 0.1.4. A .orig snapshot is kept only when none
exists (the stall-guard patch owns model.py's .orig, and re-derives from it). Coexists with the
stall-guard patch (different anchors in the same file, either order).
"""

import glob
import os
import re
import shutil
import sys

PACKAGE_REL = "sglang_omni/models/higgs_tts"
VERSION_REL = "sglang_omni/__init__.py"
EXPECTED_VERSION = "0.1.4"
TARGET = "model.py"
RUNTIME_SOURCE = "crucible_higgs_lora.py"
RUNTIME_TARGET = "crucible_lora.py"

TAG = "# PATCH (crucible higgs-lora v1, envs/tts/patches/patch_sglang_omni_higgs_lora.py)"

EDITS = (
    (
        "from sglang_omni.models.higgs_tts.hf_config import HiggsMultimodalQwen3Config\n",
        "from sglang_omni.models.higgs_tts import crucible_lora  " + TAG + "\n"
        "from sglang_omni.models.higgs_tts.hf_config import HiggsMultimodalQwen3Config\n",
    ),
    (
        "        hidden_states = self.backbone.model(\n"
        "            input_ids,\n"
        "            positions,\n"
        "            forward_batch,\n"
        "            input_embeds,\n"
        "        )\n",
        "        hidden_states = self.backbone.model(\n"
        "            input_ids,\n"
        "            positions,\n"
        "            forward_batch,\n"
        "            input_embeds,\n"
        "        )\n"
        "        crucible_lora.debug_capture(self, hidden_states, is_decode, forward_batch)  " + TAG + "\n",
    ),
    (
        "        self.backbone.load_weights(iter(backbone_weights))\n",
        "        self.backbone.load_weights(iter(backbone_weights))\n"
        "        crucible_lora.attach_backbone(self.backbone.model)  " + TAG + "\n",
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


def install_runtime(package: str) -> bool:
    """Write the runtime beside model.py; True when it changed."""
    source = read(os.path.join(os.path.dirname(os.path.abspath(__file__)), RUNTIME_SOURCE))
    target = os.path.join(package, RUNTIME_TARGET)
    if os.path.isfile(target) and read(target) == source:
        return False
    with open(target, "w", encoding="utf-8", newline="") as handle:
        handle.write(source)
    return True


def apply_edits(live: str, path: str = TARGET) -> str:
    """`live` with every edit made, or exit ANCHOR_NOT_FOUND naming the first anchor that is not
    there exactly once. (Importable, so the tests apply it to copies of the installed file.)"""
    patched = live
    for old, new in EDITS:
        if patched.count(old) != 1:
            fail(
                "ANCHOR_NOT_FOUND",
                f"expected exactly one {old.strip()[:80]!r} in {path}, "
                f"found {patched.count(old)}",
            )
        patched = patched.replace(old, new)
    return patched


def main() -> None:
    prefix = (sys.argv[1] if len(sys.argv) > 1 else "").rstrip("/")
    if not prefix:
        raise SystemExit("usage: patch_sglang_omni_higgs_lora.py <env-prefix>")
    package = package_dir(prefix)
    path = os.path.join(package, TARGET)
    live = read(path)
    if TAG in live:
        # The runtime may be newer than the one installed (it is read at import, not patched in).
        print(("RUNTIME_UPDATED " if install_runtime(package) else "ALREADY_PATCHED ") + path)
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
    patched = apply_edits(live, path)
    install_runtime(package)
    if not os.path.isfile(path + ".orig"):
        shutil.copy2(path, path + ".orig")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(patched)
    print("PATCHED " + path)


if __name__ == "__main__":
    main()

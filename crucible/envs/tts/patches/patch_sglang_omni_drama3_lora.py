"""Run a Drama 3 LoRA adapter over the int4 base in sglang-omni 0.2.0 (opt-in per voice).

A fused voice bakes the LoRA into a dense bf16 copy of the backbone and tower (a 4.4 GB
overlay, or an int8 GPTQ re-quantization of it). With this patch the server instead loads the
plain int4 base, which is the model the LoRA was trained against, and applies a small adapter
(rank 16, 24 M parameters, 97 MB fp32 on disk) when the environment names one:

    DRAMA3_SGL_LORA=<adapter dir>     (crucible_higgs.engine.drama3.lora's format)

Unset, the patched file behaves as stock: both new calls return at once.

  models/fishaudio_drama3/sglang_model.py
      imports crucible_lora; Drama3ForCausalLM.load_weights runs merge_tower on the decoder's
      tensors before load_audio_decoder_weights copies them in, then attach_backbone on the
      backbone once its weights are loaded.
      Drama3ForCausalLM.backbone_logits also calls crucible_lora.debug_capture, which writes the
      prefill's logits for the live equivalence check when DRAMA3_SGL_DEBUG_LOGITS names a
      directory (works with or without an adapter; see engine/drama3/equiv.py).
  models/fishaudio_drama3/crucible_lora.py   (new; envs/tts/patches/crucible_drama3_lora.py)
      the runtime, documented there. Tower weights are merged at load (no run-time cost, the
      Triton tower kernels read them as before); backbone linears get a forward hook that adds
      the low-rank path (CUDA-graph capturable: persistent buffers, no host sync).

HOT SWAP. With DRAMA3_SGL_SWAP_DIR set the runtime watches that directory and, between
requests, copies another adapter (same base, rank at or below the buffers') into the SAME
backbone buffers and re-merges the tower into the SAME parameters, so the server stays up and
its CUDA graphs stay valid (crucible_lora.swap). The tower's loader and module are recorded by
one more line after attach_backbone (attach_tower).

EXPERTS. The first adapter has none, and a LoRA that adapts the routed experts is refused by
name at load. To add them, the Marlin MoE call (FusedMoE -> fused_marlin_moe: w13 GEMM,
activation, w2 GEMM, topk-weighted sum, in one call) has to expose its intermediates: a
grouped low-rank GEMM over the (token, expert) pairs of the layer's own topk_ids for gate_up
(x @ A_e^T @ B_e^T added to the w13 output before the activation) and another for down (on the
activated hidden, added before the topk-weighted sum). That is a rewrite of the fused call
into an unfused one or a new Triton kernel (moe_align_block_size-style sorted token ids, two
skinny grouped GEMMs per layer), with the adapter's [E, r, in] / [E, out, r] stacks as the
persistent buffers; it needs the sglang source of the installed version and the GPU to
validate, so it is specified here and not built.

Usage: <env python> patch_sglang_omni_drama3_lora.py <env prefix>

Idempotent by marker; pinned to sglang-omni 0.2.0. A .orig snapshot is kept. Coexists with
the host-embed patch (different anchors in the same file).
"""

import glob
import os
import re
import shutil
import sys

PACKAGE_REL = "sglang_omni/models/fishaudio_drama3"
VERSION_REL = "sglang_omni/__init__.py"
EXPECTED_VERSION = "0.2.0"
TARGET = "sglang_model.py"
RUNTIME_SOURCE = "crucible_drama3_lora.py"
RUNTIME_TARGET = "crucible_lora.py"

TAG = "# PATCH (crucible drama3-lora v3, envs/tts/patches/patch_sglang_omni_drama3_lora.py)"
#: v2 lacked the line that records the tower's loader for hot swap; a v2 file is upgraded in
#: place (its tag renamed, the one line added), never re-derived.
TAG_V2 = "# PATCH (crucible drama3-lora v2, envs/tts/patches/patch_sglang_omni_drama3_lora.py)"
ATTACH_BACKBONE = "        crucible_lora.attach_backbone(self.model)  "
ATTACH_TOWER = (
    "        crucible_lora.attach_tower(self.audio_decoder, load_audio_decoder_weights)  "
)

EDITS = (
    (
        "from sglang_omni.models.fishaudio_drama3.audio_decoder import AudioDecoder\n",
        "from sglang_omni.models.fishaudio_drama3 import crucible_lora  " + TAG + "\n"
        "from sglang_omni.models.fishaudio_drama3.audio_decoder import AudioDecoder\n",
    ),
    (
        "        hidden_states = self.model(\n"
        "            input_ids, positions, forward_batch, input_embeds=input_embeds\n"
        "        )\n"
        "        return hidden_states, self.logits_processor(\n",
        "        hidden_states = self.model(\n"
        "            input_ids, positions, forward_batch, input_embeds=input_embeds\n"
        "        )\n"
        "        crucible_lora.debug_capture(self, hidden_states, frames, forward_batch)  " + TAG + "\n"
        "        return hidden_states, self.logits_processor(\n",
    ),
    (
        "        load_audio_decoder_weights(self.audio_decoder, decoder_weights)\n",
        "        decoder_weights = crucible_lora.merge_tower(decoder_weights)  " + TAG + "\n"
        + "        load_audio_decoder_weights(self.audio_decoder, decoder_weights)\n"
        + ATTACH_BACKBONE + TAG + "\n"
        + ATTACH_TOWER + TAG + "\n",
    ),
)


def upgrade_v2(live: str) -> str:
    """A file patched by v2, as v3 has it: the tag renamed and the attach_tower line added
    after attach_backbone. Refuses (ANCHOR_NOT_FOUND) a file whose v2 lines are not as v2
    wrote them."""
    anchor = ATTACH_BACKBONE + TAG_V2 + "\n"
    if live.count(anchor) != 1:
        fail("ANCHOR_NOT_FOUND",
             f"expected exactly one v2 attach_backbone line, found {live.count(anchor)}")
    return live.replace(anchor, anchor + ATTACH_TOWER + TAG_V2 + "\n").replace(TAG_V2, TAG)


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
    """Write the runtime beside sglang_model.py; True when it changed."""
    source = read(os.path.join(os.path.dirname(os.path.abspath(__file__)), RUNTIME_SOURCE))
    target = os.path.join(package, RUNTIME_TARGET)
    if os.path.isfile(target) and read(target) == source:
        return False
    with open(target, "w", encoding="utf-8", newline="") as handle:
        handle.write(source)
    return True


def main() -> None:
    prefix = (sys.argv[1] if len(sys.argv) > 1 else "").rstrip("/")
    if not prefix:
        raise SystemExit("usage: patch_sglang_omni_drama3_lora.py <env-prefix>")
    package = package_dir(prefix)
    path = os.path.join(package, TARGET)
    live = read(path)
    if TAG_V2 in live and TAG not in live:
        patched = upgrade_v2(live)
        install_runtime(package)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(patched)
        print("PATCHED " + path)
        return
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
    patched = live
    for old, new in EDITS:
        if patched.count(old) != 1:
            fail(
                "ANCHOR_NOT_FOUND",
                f"expected exactly one {old.strip()[:80]!r} in {path}, "
                f"found {patched.count(old)}",
            )
        patched = patched.replace(old, new)
    install_runtime(package)
    shutil.copy2(path, path + ".orig")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(patched)
    print("PATCHED " + path)


if __name__ == "__main__":
    main()

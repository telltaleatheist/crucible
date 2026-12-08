"""Keep Fish Audio Drama 3's input embedding table in host memory (sglang-omni 0.2.0).

Drama 3's backbone embeds its inputs through a 252288 x 2048 bf16 table: 0.96 GiB
on the card, the largest single tensor after the experts. Decode only ever embeds
the previous frame's main token, which is one of the 4097 lm_head candidates (the
semantic codes and EOS); only the prompt rows of a prefill use the rest of the
vocabulary. On a 24 GB card (the PC's RTX 3090 Ti) that 0.96 GiB is the margin
between serving and spilling into WDDM shared memory (CRU-55).

The patch builds the backbone's embed_tokens as a host table plus a card table of
the candidate rows (16 MiB) and a token-to-row map (1 MiB):

  * decode (CUDA-graph captured) reads the card table only;
  * a prefill (eager) reads the card table for candidate tokens and gathers the
    other rows on the host, then copies them over.

Outputs are bit-identical to the stock embedding: the same rows, the same dtype.

  models/fishaudio_drama3/sglang_model.py
      HostEmbedding is added; Drama3Backbone._build_embed_tokens returns one;
      Drama3ForCausalLM gives it the candidate ids and fills its card table
      once the weights are loaded.

Usage: <env python> patch_sglang_omni_drama3_host_embed.py <env prefix>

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
TARGET = "sglang_model.py"

TAG = "# PATCH (crucible drama3-host-embed v1, envs/tts/patches/patch_sglang_omni_drama3_host_embed.py)"

HOST_EMBEDDING = '''BACKBONE_CHECKPOINT_PREFIX = "model.language_model."


''' + TAG + '''
class HostEmbedding(nn.Module):
    """The input embedding table in host memory, with the candidate rows on the card.

    Decode embeds only the previous main token, always a candidate, so a captured
    decode reads the card table alone; an eager prefill gathers its other rows on
    the host.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(
                num_embeddings,
                embedding_dim,
                dtype=torch.get_default_dtype(),
                device="cpu",
            ),
            requires_grad=False,
        )
        self.candidate_table: torch.Tensor | None = None
        self.candidate_rows: torch.Tensor | None = None

    def set_candidates(self, candidate_ids: torch.Tensor) -> None:
        device = candidate_ids.device
        rows = torch.full(
            (self.num_embeddings,), -1, dtype=torch.int64, device=device
        )
        rows[candidate_ids.long()] = torch.arange(
            candidate_ids.numel(), dtype=torch.int64, device=device
        )
        self.candidate_rows = rows
        self.candidate_ids = candidate_ids.long()
        self.candidate_table = torch.zeros(
            candidate_ids.numel(),
            self.embedding_dim,
            dtype=self.weight.dtype,
            device=device,
        )

    def refresh(self) -> None:
        """Copy the candidate rows of the loaded host table onto the card."""
        if self.candidate_table is None:
            raise RuntimeError("HostEmbedding.set_candidates was never called")
        else:
            pass
        rows = self.weight.data.index_select(0, self.candidate_ids.cpu())
        self.candidate_table.copy_(rows)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.candidate_table is None or self.candidate_rows is None:
            raise RuntimeError("HostEmbedding.set_candidates was never called")
        else:
            pass
        rows = self.candidate_rows[input_ids]
        out = self.candidate_table[rows.clamp(min=0)]
        if torch.cuda.is_current_stream_capturing():
            # A captured forward is a decode: every input is a candidate.
            return out
        else:
            pass
        missing = rows < 0
        if bool(missing.any()):
            host_ids = input_ids[missing].cpu()
            out[missing] = self.weight.data.index_select(0, host_ids).to(out.device)
        else:
            pass
        return out
'''

EDITS = (
    (
        'BACKBONE_CHECKPOINT_PREFIX = "model.language_model."\n',
        HOST_EMBEDDING,
    ),
    (
        "class Drama3Backbone(Qwen3_5MoeForCausalLM):\n"
        "    tower_prefill: Drama3TowerPrefill | None = None\n",
        "class Drama3Backbone(Qwen3_5MoeForCausalLM):\n"
        "    tower_prefill: Drama3TowerPrefill | None = None\n"
        "\n"
        "    def _build_embed_tokens(self, config) -> nn.Module:  " + TAG + "\n"
        "        return HostEmbedding(config.vocab_size, config.hidden_size)\n",
    ),
    (
        "        self.audio_decoder = AudioDecoder(config)\n",
        "        self.audio_decoder = AudioDecoder(config)\n"
        "        self.model.embed_tokens.set_candidates(  " + TAG + "\n"
        "            self.audio_decoder.main_token_candidate_ids\n"
        "        )\n",
    ),
    (
        "        self.model.load_weights(backbone_weights())\n",
        "        self.model.load_weights(backbone_weights())\n"
        "        self.model.embed_tokens.refresh()  " + TAG + "\n",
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
        raise SystemExit("usage: patch_sglang_omni_drama3_host_embed.py <env-prefix>")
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

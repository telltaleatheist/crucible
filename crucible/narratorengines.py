from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .backend import CUDA_LINUX, MLX_DARWIN

HIGGS_V3 = "higgs-v3"

# Fish Audio Drama 3 (CRU-54), served by audio.cpp's audiocpp_server (hosttools.ensure_audiocpp)
# under the same worker as Higgs: crucible_higgs.engine.drama3.
DRAMA3 = "drama3"

# Drama 3's `[tts.drama3]` levers that are not free: audiocpp_server runs one session
# (CRU-54), and the default context is what the Mac was proven at.
DRAMA3_MAX_NUM_SEQS = 1
DRAMA3_CONTEXT_LENGTH = 4096
# CRU-60: `[tts.drama3] serving_env = "mlx"` runs Drama 3 in the worker through mlx-audio,
# several lines per forward pass, in its own env (tts-drama3-mlx). Unset stays audio.cpp.
DRAMA3_MLX_SERVING_ENV = "mlx"
DRAMA3_MLX_MAX_NUM_SEQS = 16

VOICES_PULL_COMMAND = "crucible voices pull"

# DRAMA3: audio.cpp's own defaults for fish_drama3 (model_specs/fish_drama3.json at v0.9.7),
# which match Fish's official Drama 3 Space: top_k 4097 keeps every candidate, so only
# top_p filters; top_k 30 left takes stuck in long silences upstream.
NARRATOR_ENGINE_SAMPLING: dict[str, dict[str, float]] = {
    HIGGS_V3: {"temperature": 0.8, "top_p": 0.95, "top_k": 50},
    DRAMA3: {"temperature": 1.0, "top_p": 0.9, "top_k": 4097},
}

NARRATOR_ENGINES: frozenset[str] = frozenset(NARRATOR_ENGINE_SAMPLING)

# Where an engine cannot run, and why, in words a user reads (the /v1/voices reason, the
# load refusal and `crucible install tts`). An engine absent here runs on every backend.
# Drama 3 on the PC was refused here until CRU-56: sglang-omni 0.2.0 with the env patches
# (host embedding, decode-only and windowed vocoder; CRU-55/57) serves the int4 base and an
# int8-dense fine-tune on the 3090 Ti with >= 0.7 GB free.
NARRATOR_ENGINE_UNAVAILABLE: dict[str, dict[str, str]] = {}


def engine_unavailable(narrator_engine: str, backend_kind: str) -> str | None:
    """Why `narrator_engine` cannot run on `backend_kind`, or None when it can."""
    return NARRATOR_ENGINE_UNAVAILABLE.get(narrator_engine, {}).get(backend_kind)


def engines_on(backend_kind: str) -> tuple[str, ...]:
    """The narrator engines that run on `backend_kind`, sorted."""
    return tuple(
        engine for engine in sorted(NARRATOR_ENGINE_SAMPLING)
        if engine_unavailable(engine, backend_kind) is None
    )

# How each engine's chunks join, which is the model's own behaviour and what an assembler reads
# (GET /v1/voices `edges`). `pads` False: it emits bare speech, and the assembler fades each
# chunk's edges and inserts the gaps. A Higgs edge sits near -30 dB after the codec's trim and
# clicks on a join; 10 in / 25 out takes it to -45..-48 dB, and the tail needs the wider window.
# tests/test_voice_edges.py holds these equal to the worker's own constants, which it cannot
# import from here: it runs in the tts env.
NARRATOR_ENGINE_EDGES: dict[str, dict[str, bool | float]] = {
    HIGGS_V3: {"pads": False, "fade_in_ms": 10.0, "fade_out_ms": 25.0},
    # Drama 3: Higgs's windows, declared and not yet measured on Fish's 44.1 kHz codec.
    DRAMA3: {"pads": False, "fade_in_ms": 10.0, "fade_out_ms": 25.0},
}

DOCUMENT_READERS: frozenset[str] = frozenset({HIGGS_V3, DRAMA3})

# The OTHER cuda-linux envs an engine may be served from, chosen per machine by
# `[tts.<engine>] serving_env` (with a serving_env_note). Unset is the engine's own env,
# `tts-<engine>`, so nothing moves until somebody states the choice. Each name is the
# env's suffix (`tts-<engine>-<name>`) and its recipe's stem (`<name>-cuda-linux`).
# sgl020 (CRU-53): sglang-omni 0.2.0, the engine the Fish models run on, under the v3 stall
# guard; Higgs stays on its 0.1.4 env (the rollback) until an A/B proves it.
SERVING_ENVS: dict[str, tuple[str, ...]] = {
    HIGGS_V3: ("sgl020",),
    DRAMA3: (DRAMA3_MLX_SERVING_ENV,),
}

ESTIMATE_BASES: frozenset[str] = frozenset({"measured", "declared"})


class VoicesDocumentView(Protocol):

    path: Path

    def environment(self) -> dict[str, str]:
        ...

    def weights_for(self, voice: str) -> Path:
        ...


@dataclass(frozen=True)
class EngineFootprint:

    engine: str
    memory_bytes_estimate: int
    estimate_basis: str
    estimate_note: str | None
    max_num_seqs: int
    max_num_seqs_note: str
    mem_fraction: float | None = None
    mem_fraction_note: str | None = None
    context_length: int | None = None
    context_length_note: str | None = None
    serving_env: str | None = None
    serving_env_note: str | None = None
    # CRU-63, Drama 3's render defaults (each a machine setting a job may override):
    # the render history, and sampling laid over the voice's own.
    history: str | None = None
    history_note: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    sampling_note: str | None = None
    # CRU-66: the shortest lane an anchor+previous chapter is split into.
    min_lane_chunks: int | None = None
    min_lane_chunks_note: str | None = None
    # Owen 2026-12-10: the anchor+previous lane plan, book (default) or chapter.
    lane_scope: str | None = None
    lane_scope_note: str | None = None
    # CRU-67: a fused fine-tune's overlay precision on MLX (8, 4 or 16 for bf16; unset is
    # 8) and which linears it covers (backbone or all; unset is backbone).
    overlay_bits: int | None = None
    overlay_bits_note: str | None = None
    overlay_scope: str | None = None
    overlay_scope_note: str | None = None
    # CRU-67: earlier takes as their generated codes (unset) or re-encoded audio, on MLX.
    history_codes: str | None = None
    history_codes_note: str | None = None
    # CRU-74: seconds of interior pause that make Drama 3 re-render a chunk (0 is off).
    stall_guard_s: float | None = None
    stall_guard_s_note: str | None = None
    # Drama 3 on MLX: the weights it runs, 4bit (unset) or 8bit.
    mlx_weights: str | None = None
    mlx_weights_note: str | None = None
    # CRU-88: anchor+recent's recent takes per chunk (an int >= 0 or "max"; unset is max),
    # and how many of the voice's anchors anchor / anchor+recent feed (int >= 1 or "all"; 3).
    history_chunks: int | str | None = None
    history_chunks_note: str | None = None
    anchors: int | str | None = None
    anchors_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "estimate_basis": self.estimate_basis,
        }
        if self.estimate_note is not None:
            document["estimate_note"] = self.estimate_note
        document["max_num_seqs"] = self.max_num_seqs
        document["max_num_seqs_note"] = self.max_num_seqs_note
        for key in (
            "mem_fraction", "mem_fraction_note",
            "context_length", "context_length_note",
            "serving_env", "serving_env_note",
            "history", "history_note",
            "temperature", "top_p", "top_k", "sampling_note",
            "min_lane_chunks", "min_lane_chunks_note",
            "lane_scope", "lane_scope_note",
            "overlay_bits", "overlay_bits_note",
            "overlay_scope", "overlay_scope_note",
            "history_codes", "history_codes_note",
            "stall_guard_s", "stall_guard_s_note",
            "mlx_weights", "mlx_weights_note",
            "history_chunks", "history_chunks_note",
            "anchors", "anchors_note",
        ):
            value = getattr(self, key)
            if value is not None:
                document[key] = value
        return document


def lever_table_start(engine: str, backend_kind: str) -> "EngineFootprint | None":
    """The table a `[tts.<engine>]` lever change starts from on a box with none (an engine
    added after its `crucible init`): the declared one for this backend, else, for Drama 3
    on cuda-linux (CRU-56: it runs there since 3.11.48, and init never wrote one), this."""
    for footprint in declared_tts_footprints(backend_kind):
        if footprint.engine == engine:
            return footprint
    if engine == DRAMA3 and backend_kind == CUDA_LINUX:
        return EngineFootprint(
            engine=DRAMA3,
            memory_bytes_estimate=23_500_000_000,
            estimate_basis="declared",
            estimate_note=(
                "CRU-55/57 on owens-pc (RTX 3090 Ti, 24 GiB), sglang-omni 0.2.0 with the "
                "Drama 3 env patches: the engine at gpu_memory_fraction 0.885 plus the "
                "windowed vocoder, >= 0.78 GB of the card left free at width 4. A "
                "voice's own estimate governs its load."
            ),
            max_num_seqs=6,
            max_num_seqs_note=(
                "sglang's max_running_requests: 6, Owen 2026-12-10. Measured on owens-pc "
                "(2700 int8, 3 chapters x 12 chunks, anchor+previous, async decode): 9.71x "
                "at 6 against 6.80x at 4, within the card."
            ),
            context_length=8192,
            context_length_note=(
                "8192 rows, a floor: an anchor+previous prompt of two ~30 s takes beside "
                "a 500-character chunk's frame cap; a chunk that needs more restarts the "
                "server larger (CRU-56)."
            ),
        )
    return None


def declared_tts_footprints(backend_kind: str) -> tuple[EngineFootprint, ...]:
    if backend_kind == CUDA_LINUX:
        return (
            EngineFootprint(
                engine=HIGGS_V3,
                memory_bytes_estimate=19_000_000_000,
                estimate_basis="declared",
                estimate_note=(
                    "SGLang-Omni's configured reservation on this arm as first "
                    "stated: `--mem-fraction-static 0.60 holds ~19 GB at 16 in "
                    "flight` (BookForge higgs-models.json "
                    "serving.sglang._memFractionStaticNote, owens-pc RTX 3090 Ti, "
                    "2026-09-05). KNOWN LOW since narrator's fp32 vocoder (2.0.24): "
                    "on owens-pc 2026-11-02, 16 in flight held 22,290 MiB "
                    "(23.4e9 bytes) in the WSL VM. Not raised to that reading "
                    "because it is a 16-wide figure, the width is now 12, and a "
                    "23.4e9 estimate would refuse every load while the desktop "
                    "holds more than ~2.4 GB. It is the SERVER's footprint rather "
                    "than any one checkpoint's, so it is stated once here. Owed: "
                    "a reading at 12 on this card."
                ),
                max_num_seqs=12,
                max_num_seqs_note=(
                    "12 since 2026-11-02, down from 16, chosen to FIT and not yet "
                    "speed-measured. On owens-pc (RTX 3090 Ti 24 GB) 2026-11-02 a "
                    "fine-tune at 16 in flight with mem-fraction-static 0.60 and "
                    "the fp32 vocoder held 22,290 MiB in the WSL VM, the card "
                    "reached 24,024 of 24,564 MiB with the desktop at ~1.7 GiB, "
                    "and ~0.45 GiB spilled to shared memory - the WDDM paging "
                    "2026-09-19 measured as 4-10x slower with no error. The 16 "
                    "before it was vllm-omni's own stage-0 value and a measured "
                    "ceiling at the OLD fractions (11,387-11,584 chars/min, "
                    "2026-09-05), taken before the fp32 vocoder. THE deathstalker "
                    "CAP CERTIFICATE RAN AT 64; nothing measured says whether "
                    "width moves the safe chunk length. It is also the width of "
                    "narrator's own batch (v3_served.serve_concurrency), so it "
                    "moves concurrent POSTs and VRAM pressure together. Owed: a "
                    "chars/min and VRAM reading at 12."
                ),
            ),
        )
    if backend_kind == MLX_DARWIN:
        return (
            EngineFootprint(
                engine=DRAMA3,
                memory_bytes_estimate=32_000_000_000,
                estimate_basis="declared",
                estimate_note=(
                    "Crucible's own measuring on owens-mac-studio (M1 Ultra, 64 GiB), "
                    "Crucible 3.11.8, audio.cpp v0.9.7 Metal, every expert layer on the "
                    "GPU, context 4096: 28.44 GiB at 4.3 s of speech and 28.47 GiB at "
                    "21.3 s (`crucible measure --kind tts drama3-zeroshot`, 2026-12-08), "
                    "plus margin. A measured run above this still governs."
                ),
                max_num_seqs=DRAMA3_MAX_NUM_SEQS,
                max_num_seqs_note=(
                    "The MLX batch width (CRU-60/63): how many chunks render in one "
                    "forward pass when a job runs on MLX. audio.cpp serves one chunk at a "
                    "time whatever this says (no continuous batching in v0.9.7). 1 is the "
                    "default; 4-8 measured 3.2-4.3x aggregate on owens-mac-studio."
                ),
                context_length=DRAMA3_CONTEXT_LENGTH,
                context_length_note=(
                    "4096 acoustic frames, the context CRU-52 proved on owens-mac-studio "
                    "(RTF 0.66-0.86, peak 34.6-37.0 GiB RSS). A reference clip costs "
                    "about 21.5 frames a second of it, and a chunk's own frames come "
                    "out of the rest."
                ),
            ),
            EngineFootprint(
                engine=HIGGS_V3,
                memory_bytes_estimate=12_133_000_000,
                estimate_basis="declared",
                estimate_note=(
                    "The one recorded MLX figure for Higgs v3 weights of this "
                    "shape — 11.3 GiB peak at a 900-character chunk, from "
                    "deathstalker's MLX cap certificate (mlx-audio 0.4.8 / mlx "
                    "0.32.0 on owens-mac-studio, 2026-09-05). Somebody else's "
                    "reading carried across, which is exactly what 'declared' "
                    "means. Owed: watch this machine's own allocator."
                ),
                max_num_seqs=16,
                max_num_seqs_note=(
                    "16 is vllm-omni's own stage-0 value and the width narrator "
                    "batches at (v3_served.serve_concurrency), which is the number "
                    "every packaged voice declared until 2026-09-19. The mlx arm "
                    "starts no server under narrator, so what this sizes here is "
                    "narrator's own batch. Owed: a width sweep on this machine."
                ),
            ),
        )
    return ()

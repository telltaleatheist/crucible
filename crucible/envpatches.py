from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

APPLIED = "applied"
MISSING = "missing"
STALE = "stale"
NO_FILE = "no_such_file"
NO_ENV = "no_env"
NOT_APPLICABLE = "not_applicable"

SOUND_STATUSES: frozenset[str] = frozenset({APPLIED, NOT_APPLICABLE})


@dataclass(frozen=True)
class EnvPatch:

    id: str
    distribution: str
    rel_path: str
    marker: str
    absent_marker: str | None
    stale_marker: str | None
    script: str
    why: str
    creates: bool = False
    # The distribution's versions the patch is written for (CRU-52); empty = any. A recipe
    # that pins another version does not get it: each Higgs stall-guard edition has its
    # own sglang-omni's anchors (v2 0.1.4, v3 0.2.0).
    versions: tuple[str, ...] = ()


class PatchError(RuntimeError):
    ...


def _applies(patch: EnvPatch, recipe_pins: dict[str, str]) -> bool:
    if patch.distribution not in recipe_pins:
        return False
    pinned = recipe_pins[patch.distribution]
    return not patch.versions or not pinned or pinned in patch.versions


def script_path(patch: EnvPatch, scripts_dir: Path) -> Path:
    path = scripts_dir / patch.script
    if not path.is_file():
        raise PatchError(
            f"the applier for {patch.id} is not installed: {path} is not there. "
            "A wheel built without `envs/**/*` has the recipes and not the "
            "patches, which is an env that installs and does not render"
        )
    return path


def apply_patches(
    env_dir: Path,
    python: Path,
    recipe_pins: dict[str, str],
    *,
    on_line: Any = None,
    runner: Any = None,
    patches: tuple[EnvPatch, ...],
    scripts_dir: Path,
) -> list[dict[str, Any]]:
    run = runner if runner is not None else _run_script
    ran: set[str] = set()
    for patch in patches:
        if not _applies(patch, recipe_pins):
            continue
        if patch.script in ran:
            continue
        ran.add(patch.script)
        argv = [str(python), str(script_path(patch, scripts_dir)), str(env_dir)]
        result = run(argv)
        for line in (result.stdout or "").splitlines():
            if on_line is not None:
                on_line(line)
        if result.returncode != 0:
            raise PatchError(
                f"could not apply {patch.id} to {env_dir}: "
                f"`{' '.join(argv)}` exited {result.returncode}\n"
                + (result.stdout or "").strip()
            )

    rows = check_patches(env_dir, recipe_pins, patches=patches)
    unsound = [row for row in rows if row["status"] not in SOUND_STATUSES]
    if unsound:
        raise PatchError(
            "the patches were applied and the env still does not carry them: "
            + "; ".join(
                f"{row['id']} is {row['status']} — {row['detail']}"
                for row in unsound
            )
        )
    return rows


def _run_script(argv: list[str]) -> Any:
    return subprocess.run(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
        check=False,
    )


def site_packages(env_dir: Path) -> Path | None:
    for candidate in sorted((env_dir / "lib").glob("python*/site-packages")):
        if candidate.is_dir():
            return candidate
    return None


def installed_version(env_dir: Path, distribution: str) -> str | None:
    """The version of `distribution` installed in this env, read from its dist-info
    directory's name (`sglang_omni-0.2.0.dist-info`); None when there is none."""
    packages = site_packages(env_dir)
    if packages is None:
        return None
    wanted = distribution.lower().replace("-", "_").replace(".", "_")
    for info in sorted(packages.glob("*.dist-info")):
        name, _, version = info.name.removesuffix(".dist-info").rpartition("-")
        if name.lower().replace("-", "_").replace(".", "_") == wanted and version:
            return version
    return None


def check_patches(
    env_dir: Path,
    recipe_pins: dict[str, str],
    *,
    patches: tuple[EnvPatch, ...],
) -> list[dict[str, Any]]:
    packages = site_packages(env_dir)
    rows: list[dict[str, Any]] = []
    for patch in patches:
        if patch.distribution not in recipe_pins:
            rows.append(
                _row(
                    patch,
                    NOT_APPLICABLE,
                    f"this env's recipe does not install {patch.distribution}, so "
                    f"{patch.rel_path} is not here to patch",
                )
            )
            continue
        if not _applies(patch, recipe_pins):
            rows.append(
                _row(
                    patch,
                    NOT_APPLICABLE,
                    f"this env pins {patch.distribution} "
                    f"{recipe_pins[patch.distribution]}; {patch.id} is written for "
                    f"{', '.join(patch.versions)}",
                )
            )
            continue
        if packages is None:
            rows.append(_row(patch, NO_ENV, f"there is no venv at {env_dir}"))
            continue
        target = packages / patch.rel_path
        if not target.is_file() and patch.creates:
            rows.append(_row(patch, MISSING, f"{patch.rel_path} has not been placed"))
            continue
        if not target.is_file():
            rows.append(
                _row(
                    patch,
                    NO_FILE,
                    f"{target} is not there; the env does not hold the package "
                    "this patch edits",
                )
            )
            continue
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            rows.append(_row(patch, NO_FILE, f"could not read {target}: {exc}"))
            continue
        if patch.marker not in text:
            rows.append(
                _row(patch, MISSING, f"{patch.marker!r} is not in {patch.rel_path}")
            )
            continue
        if patch.absent_marker is not None and patch.absent_marker in text:
            rows.append(
                _row(
                    patch,
                    STALE,
                    f"{patch.rel_path} carries {patch.marker!r} but still has "
                    f"{patch.absent_marker!r} in it, so what the patch replaces "
                    "is still running",
                )
            )
            continue
        if patch.stale_marker is not None and patch.stale_marker not in text:
            rows.append(
                _row(
                    patch,
                    STALE,
                    f"{patch.rel_path} carries an OLDER version of this patch: "
                    f"{patch.marker!r} is there but {patch.stale_marker!r} is not",
                )
            )
            continue
        rows.append(_row(patch, APPLIED, f"{patch.rel_path} carries {patch.marker!r}"))
    return rows


def _row(patch: EnvPatch, status: str, detail: str) -> dict[str, Any]:
    return {
        "id": patch.id,
        "status": status,
        "applied": status == APPLIED,
        "path": patch.rel_path,
        "detail": detail,
        "why": patch.why,
    }


LLM_SCRIPTS_DIR = Path(__file__).resolve().parent / "envs" / "llm" / "patches"

MLX_LM_TOP_LOGPROBS = EnvPatch(
    id="mlx-lm-top-logprobs-40",
    distribution="mlx-lm",
    rel_path="mlx_lm/server.py",
    marker='self._validate("top_logprobs", int, min_val=0, max_val=40, whitelist=[-1])',
    absent_marker=(
        'self._validate("top_logprobs", int, min_val=0, max_val=11, whitelist=[-1])'
    ),
    stale_marker=None,
    script="patch_mlx_lm_top_logprobs.py",
    why=(
        "stock mlx-lm 0.31.3 answers 400 to top_logprobs above 11, so the decide "
        "door cannot read a question with more than 7 options on the Mac, and "
        "MlxLmEngine (which states 40 because of this patch) refuses to start "
        "without it"
    ),
)

MLX_LM_FP32_LOGPROBS = EnvPatch(
    id="mlx-lm-fp32-logprobs",
    distribution="mlx-lm",
    rel_path="mlx_lm/generate.py",
    marker="wide = x.astype(mx.float32)",
    absent_marker="logits - mx.logsumexp(logits",
    stale_marker=None,
    script="patch_mlx_lm_fp32_logprobs.py",
    why=(
        "stock mlx-lm 0.31.3 normalizes the logprobs it returns in bf16, so a "
        "distribution read back sums to 0.94-1.06 and the decide door reports "
        "label_mass above 1; MlxLmEngine refuses to start without it"
    ),
)

MLX_LM_TOOLS_ONLY_WHEN_SENT = EnvPatch(
    id="mlx-lm-tools-only-when-sent",
    distribution="mlx-lm",
    rel_path="mlx_lm/server.py",
    marker="cache_key = (model_key, tuple(stop_words), initial_state, bool(tools))",
    absent_marker="cache_key = (model_key, tuple(stop_words), initial_state)\n",
    stale_marker=None,
    script="patch_mlx_lm_tools_only_when_sent.py",
    why=(
        "stock mlx-lm 0.31.3 reads the model's tool-call token as a tool call even "
        "when the request sent no tools; its parser then had no tools, failed, and "
        "the call was dropped, so the answer came back finish_reason tool_calls with "
        "neither content nor tool_calls (Briefcase, qwen3.5-9b, 2026-10-25). Patched, "
        "a request with no tools gets the token as text, as vLLM and llama-server "
        "do. MlxLmEngine applies it itself at start"
    ),
)

MLX_LM_TOOL_CALL_ENDS_REASONING = EnvPatch(
    id="mlx-lm-tool-call-ends-reasoning",
    distribution="mlx-lm",
    rel_path="mlx_lm/server.py",
    marker='transitions["reasoning"].append((ts, "tool"))',
    absent_marker=None,
    stale_marker=None,
    script="patch_mlx_lm_tool_call_ends_reasoning.py",
    why=(
        "stock mlx-lm 0.31.3 leaves its reasoning state only on </think>, so a Qwen "
        "that writes its tool call before closing its thinking had the call read as "
        "thinking: finish stop, no tool_calls, empty content (qwen3.5-9b, round two of "
        "a tool loop with thinking on, bookforge pc 1, 2026-10-29). Patched, <tool_call> "
        "ends the reasoning and is parsed as a call, as vLLM's qwen3 reasoning parser "
        "does. MlxLmEngine applies it itself at start"
    ),
)


MLX_LM_FATAL_GENERATION_THREAD = EnvPatch(
    id="mlx-lm-fatal-generation-thread",
    distribution="mlx-lm",
    rel_path="mlx_lm/server.py",
    marker="target=_crucible_fatal_thread(self._generate)",
    absent_marker="Thread(target=self._generate)",
    stale_marker=None,
    script="patch_mlx_lm_fatal_generation_thread.py",
    why=(
        "stock mlx-lm 0.31.3 lets an exception end its one generation thread "
        "and keeps the process up, so every accepted chat waits forever while "
        "the engine still looks alive (ContentStudio, 2026-09-25: 17-20 minutes "
        "in flight on a dead 27B); patched, the engine exits and the chat door "
        "fails the call by name. MlxLmEngine refuses to start without it"
    ),
)

MLX_LM_CACHE_COUNTERS = EnvPatch(
    id="mlx-lm-cache-counters",
    distribution="mlx-lm",
    rel_path="mlx_lm/generate.py",
    marker="_crucible_cache_counters(self.prompt_cache),",
    absent_marker="mx.async_eval(self._next_tokens, self._next_logprobs, token_context)",
    stale_marker=None,
    script="patch_mlx_lm_cache_counters.py",
    why=(
        "stock mlx-lm 0.31.3 updates its caches' counters lazily and never "
        "forces them, so a Qwen3.5/3.8 engine's graph grows until Metal's buffer "
        "count limit (499000) kills the generation thread; reproduced on the Mac "
        "27B with ContentStudio's real bodies on 2026-09-26 and gone with this "
        "patch. MlxLmEngine refuses to start without it"
    ),
)

MLX_LM_DECIDE_ITEMS = EnvPatch(
    id="mlx-lm-decide-items",
    distribution="mlx-lm",
    rel_path="mlx_lm/server.py",
    marker="_crucible_items.mlx_lm_run_job(self.model_provider, request, rqueue)",
    absent_marker=None,
    stale_marker=None,
    script="patch_mlx_lm_decide_items.py",
    why=(
        "stock mlx-lm 0.31.3 answers one prompt per request, so the decide door's "
        "items form (many questions about one state) costs a request each on the "
        "Mac; the patch adds POST /v1/crucible/items, which runs the shared state "
        "once and every item from a copy of its cache on the generation thread. "
        "MlxLmEngine applies it itself at start"
    ),
)

MLX_LM_DECIDE_ITEMS_HELPER = EnvPatch(
    id="mlx-lm-decide-items-helper",
    distribution="mlx-lm",
    rel_path="mlx_lm/_crucible_items.py",
    marker="ITEMS_VERSION = 7",
    absent_marker=None,
    stale_marker=None,
    script="patch_mlx_lm_decide_items_helper.py",
    why=(
        "the items route runs Crucible's engines/items_forward.py, copied into "
        "the env as mlx_lm/_crucible_items.py; an older copy reads the wrong "
        "request (version 1 re-read the state on every request and ran its "
        "items one forward each; version 2 cannot score a likelihood question's "
        "candidates; version 3 re-read each question's context and each "
        "candidate's last token in every candidate's row and applied the head "
        "once per candidate; version 4 read up to 2048 tokens per forward whatever "
        "the model, 13 s of GPU on the 27B, long enough to freeze the desktop; "
        "version 5 reads no embed request and no prompt-form likelihood, which the "
        "embed and rerank doors send; version 6 says no question's read tokens, so a "
        "rerank reported its query once per document and nothing cached). "
        "MlxLmEngine applies it itself at start"
    ),
    creates=True,
)

MLX_LM_DETOKENIZER_TOKENMAP = EnvPatch(
    id="mlx-lm-detokenizer-tokenmap",
    distribution="mlx-lm",
    rel_path="mlx_lm/tokenizer_utils.py",
    marker='tokenizer, "_crucible_bpe_tokenmap", _crucible_bpe_tokenmap',
    absent_marker="for value, tokenid in tokenizer.vocab.items():",
    stale_marker=None,
    script="patch_mlx_lm_detokenizer_tokenmap.py",
    why=(
        "stock mlx-lm 0.31.3 builds a streaming detokenizer's id-to-token table "
        "from tokenizer.vocab for every request, on its one generation thread: "
        "~150 ms on Qwen3.5's 248k vocabulary (Mac Studio, 2026-10-01), which "
        "was most of a one-question decision's 230 ms and serialised every "
        "concurrent chat's start. Patched, the table is built once per "
        "tokenizer. MlxLmEngine applies it itself at start"
    ),
)

STRUCTURED_OUTPUT_SCRIPT = "patch_mlx_lm_structured_output.py"

STRUCTURED_OUTPUT_WHY = (
    "stock mlx-lm 0.31.3 reads no response_format at all, so a chat that asked for "
    "a JSON schema (B-Sides on every call, BookForge's pronunciation guide) was "
    "answered unconstrained on the Mac while vLLM and llama-server enforced it on "
    "the PC. Patched, the server compiles response_format / structured_outputs with "
    "llguidance as vLLM does, gives each constrained sequence its own matcher, and "
    "refuses by name what it cannot enforce. MlxLmEngine applies it itself at start"
)

MLX_LM_STRUCTURED_OUTPUT = EnvPatch(
    id="mlx-lm-structured-output",
    distribution="mlx-lm",
    rel_path="mlx_lm/server.py",
    marker="_crucible_grammar.constraint_of_body(self.body)",
    absent_marker="def _make_logits_processors(args):",
    stale_marker=None,
    script=STRUCTURED_OUTPUT_SCRIPT,
    why=STRUCTURED_OUTPUT_WHY,
)

MLX_LM_STRUCTURED_OUTPUT_BATCH = EnvPatch(
    id="mlx-lm-structured-output-batch",
    distribution="mlx-lm",
    rel_path="mlx_lm/generate.py",
    marker="if self.logits_processors:  # crucible: in step with uids",
    absent_marker="for processor in self.logits_processors[e]:",
    stale_marker=None,
    script=STRUCTURED_OUTPUT_SCRIPT,
    why=(
        "stock mlx-lm 0.31.3 loses a sequence's logits processors in a mixed batch: "
        "PromptProcessingBatch.extend turns empty lists into None, which kills the "
        "generation thread in GenerationBatch._step, and GenerationBatch.filter leaves "
        "a list of empty entries longer than the batch, so a constrained chat that "
        "joins after a plain one finished runs with no grammar at all (reproduced on "
        "CPU, 2026-10-10). MlxLmEngine applies it itself at start, with "
        "mlx-lm-structured-output"
    ),
)

MLX_LM_STRUCTURED_OUTPUT_HELPER = EnvPatch(
    id="mlx-lm-structured-output-helper",
    distribution="mlx-lm",
    rel_path="mlx_lm/_crucible_grammar.py",
    marker="GRAMMAR_VERSION = 1",
    absent_marker=None,
    stale_marker=None,
    script="patch_mlx_lm_structured_output_helper.py",
    why=(
        "the structured-output patch runs Crucible's engines/structured_mlx.py, "
        "copied into the env as mlx_lm/_crucible_grammar.py. MlxLmEngine applies it "
        "itself at start"
    ),
    creates=True,
)

MLX_LM_QWEN3_BARE_CHECKPOINT = EnvPatch(
    id="mlx-lm-qwen3-bare-checkpoint",
    distribution="mlx-lm",
    rel_path="mlx_lm/models/qwen3.py",
    marker='weights = {"model." + key: value for key, value in weights.items()}',
    absent_marker=None,
    stale_marker=None,
    script="patch_mlx_lm_qwen3_bare_checkpoint.py",
    why=(
        "Qwen3-Embedding-8B is saved from transformers' AutoModel, the bare Qwen3Model: "
        "keys without the `model.` prefix and no lm_head, and stock mlx-lm 0.31.3's "
        "qwen3 Model.sanitize passes them on as they are, so load_weights refuses the "
        "checkpoint (read in mlx_lm/models/qwen3.py and utils.load_model, 2026-10-10). "
        "Patched, such a checkpoint's keys are prefixed and an untied head is given the "
        "input embeddings: the embed route reads the hidden state and never the head. "
        "A checkpoint with the prefix (every chat model) loads as before. MlxLmEngine "
        "applies it itself at start"
    ),
)

SELF_APPLIED_LLM_PATCHES: tuple[EnvPatch, ...] = (
    MLX_LM_DECIDE_ITEMS,
    MLX_LM_DECIDE_ITEMS_HELPER,
    MLX_LM_DETOKENIZER_TOKENMAP,
    MLX_LM_STRUCTURED_OUTPUT_HELPER,
    MLX_LM_STRUCTURED_OUTPUT,
    MLX_LM_STRUCTURED_OUTPUT_BATCH,
    MLX_LM_QWEN3_BARE_CHECKPOINT,
    MLX_LM_TOOLS_ONLY_WHEN_SENT,
    MLX_LM_TOOL_CALL_ENDS_REASONING,
)

LLM_PATCHES: tuple[EnvPatch, ...] = (
    MLX_LM_TOP_LOGPROBS,
    MLX_LM_FP32_LOGPROBS,
    MLX_LM_FATAL_GENERATION_THREAD,
    MLX_LM_CACHE_COUNTERS,
    *SELF_APPLIED_LLM_PATCHES,
)


TTS_SCRIPTS_DIR = Path(__file__).resolve().parent / "envs" / "tts" / "patches"

STALL_GUARD_SCRIPT = "patch_sglang_omni_stall_guard.py"
STALL_GUARD_TAG_FAMILY = "# PATCH (crucible stall-guard "
STALL_GUARD_TAG = (
    STALL_GUARD_TAG_FAMILY + "v2, envs/tts/patches/patch_sglang_omni_stall_guard.py)"
)
# The same guard on sglang-omni 0.2.0's code (CRU-53): one applier, which picks the
# edition by the installed version; the module docstring says which anchors moved.
STALL_GUARD_TAG_V3 = (
    STALL_GUARD_TAG_FAMILY + "v3, envs/tts/patches/patch_sglang_omni_stall_guard.py)"
)
STALL_GUARD_WHY = (
    "stock sglang-omni (0.1.4 and 0.2.0) has no way out of a Higgs runaway silence: "
    "codebook 0 repeats a silence code frame after frame and top-k 50 / top-p "
    "0.95 cut every exit token, so the state is absorbing. The patch reads "
    "HIGGS_STALL_GUARD (which Crucible sets from the voice's "
    "[voice.serving].stall_guard on every load) and lowers the repeating cb0 "
    "codes' logits past the stated run. NarratorEngine applies it itself before "
    "it starts the server, and refuses to start one without it"
)


def _stall_guard_patch(rel: str, *, edition: str = "", tag: str = STALL_GUARD_TAG,
                       version: str = "0.1.4") -> EnvPatch:
    stem = rel.removesuffix('.py').replace('_', '-')
    return EnvPatch(
        id=f"sglang-omni-stall-guard-{edition}{stem}",
        distribution="sglang-omni",
        rel_path=f"sglang_omni/models/higgs_tts/{rel}",
        marker=STALL_GUARD_TAG_FAMILY,
        absent_marker=None,
        stale_marker=tag,
        script=STALL_GUARD_SCRIPT,
        why=STALL_GUARD_WHY,
        versions=(version,),
    )


def _stall_guard_v3_patch(rel: str) -> EnvPatch:
    return _stall_guard_patch(rel, edition="v3-", tag=STALL_GUARD_TAG_V3, version="0.2.0")


SGLANG_OMNI_STALL_GUARD_SAMPLER = _stall_guard_patch("sampler.py")
SGLANG_OMNI_STALL_GUARD_MODEL = _stall_guard_patch("model.py")
SGLANG_OMNI_STALL_GUARD_MODEL_RUNNER = _stall_guard_patch("model_runner.py")
SGLANG_OMNI_STALL_GUARD_V3_SAMPLER = _stall_guard_v3_patch("sampler.py")
SGLANG_OMNI_STALL_GUARD_V3_MODEL = _stall_guard_v3_patch("model.py")
SGLANG_OMNI_STALL_GUARD_V3_MODEL_RUNNER = _stall_guard_v3_patch("model_runner.py")

S2PRO_SM86_SCRIPT = "patch_sglang_omni_s2pro_sm86.py"
S2PRO_SM86_TAG = (
    "# PATCH (crucible s2pro-sm86 v1, envs/tts/patches/patch_sglang_omni_s2pro_sm86.py)"
)
S2PRO_SM86_WHY = (
    "sglang-omni 0.2.0 refuses to start Fish Audio S2-Pro on an SM86 card (the RTX "
    "3090 Ti): its Fast-AR decoder is gated on a list of validated GPU generations, "
    "not on a hardware feature, and SM86 runs the flashinfer path SM89 does (a "
    "word-perfect render on owens-pc, CRU-52). The patch adds SM86 to both copies "
    "of that list"
)


def _s2pro_sm86_patch(rel: str, stem: str) -> EnvPatch:
    return EnvPatch(
        id=f"sglang-omni-s2pro-sm86-{stem}",
        distribution="sglang-omni",
        rel_path=f"sglang_omni/models/fishaudio_s2_pro/{rel}",
        marker=S2PRO_SM86_TAG,
        absent_marker=None,
        stale_marker=None,
        script=S2PRO_SM86_SCRIPT,
        why=S2PRO_SM86_WHY,
        versions=("0.2.0",),
    )


SGLANG_OMNI_S2PRO_SM86_ENGINE_BUILDER = _s2pro_sm86_patch(
    "engine_builder.py", "engine-builder"
)
SGLANG_OMNI_S2PRO_SM86_AUDIO_DECODER = _s2pro_sm86_patch(
    "fish_speech/models/text2semantic/audio_decoder.py", "audio-decoder"
)

DRAMA3_HOST_EMBED_SCRIPT = "patch_sglang_omni_drama3_host_embed.py"
DRAMA3_HOST_EMBED_TAG = (
    "# PATCH (crucible drama3-host-embed v1, "
    "envs/tts/patches/patch_sglang_omni_drama3_host_embed.py)"
)
SGLANG_OMNI_DRAMA3_HOST_EMBED = EnvPatch(
    id="sglang-omni-drama3-host-embed",
    distribution="sglang-omni",
    rel_path="sglang_omni/models/fishaudio_drama3/sglang_model.py",
    marker=DRAMA3_HOST_EMBED_TAG,
    absent_marker=None,
    stale_marker=None,
    script=DRAMA3_HOST_EMBED_SCRIPT,
    why=(
        "sglang-omni 0.2.0 keeps Fish Audio Drama 3's whole 252288-row input embedding "
        "(0.96 GiB) on the card, although decode only ever embeds one of the 4097 "
        "lm_head candidates. On the 3090 Ti that is the margin between serving and "
        "spilling into WDDM shared memory (CRU-55). The patch keeps the table in host "
        "memory with the candidate rows on the card; outputs are the same rows"
    ),
    versions=("0.2.0",),
)

DRAMA3_DECODE_ONLY_VOCODER_SCRIPT = "patch_sglang_omni_drama3_decode_only_vocoder.py"
DRAMA3_DECODE_ONLY_VOCODER_TAG = (
    "# PATCH (crucible drama3-decode-only-vocoder v1, "
    "envs/tts/patches/patch_sglang_omni_drama3_decode_only_vocoder.py)"
)
SGLANG_OMNI_DRAMA3_DECODE_ONLY_VOCODER = EnvPatch(
    id="sglang-omni-drama3-decode-only-vocoder",
    distribution="sglang-omni",
    rel_path="sglang_omni/models/fishaudio_drama3/stages.py",
    marker=DRAMA3_DECODE_ONLY_VOCODER_TAG,
    absent_marker=None,
    stale_marker=None,
    script=DRAMA3_DECODE_ONLY_VOCODER_SCRIPT,
    why=(
        "sglang-omni 0.2.0's Drama 3 vocoder stage loads the whole 1.87 GB fp32 Fish "
        "codec onto its device although it only decodes; the encoder, pre_module and "
        "downsample (1.06 GiB) serve reference encoding, which preprocessing does "
        "with its own codec. The patch drops them before moving the codec, so the "
        "fp32 vocoder fits on the 3090 Ti beside Drama 3 int4 (CRU-55); decode is "
        "bit-identical"
    ),
    versions=("0.2.0",),
)

DRAMA3_WINDOWED_VOCODER_SCRIPT = "patch_sglang_omni_drama3_windowed_vocoder.py"
DRAMA3_WINDOWED_VOCODER_TAG = (
    "# PATCH (crucible drama3-windowed-vocoder v1, "
    "envs/tts/patches/patch_sglang_omni_drama3_windowed_vocoder.py)"
)
SGLANG_OMNI_DRAMA3_WINDOWED_VOCODER = EnvPatch(
    id="sglang-omni-drama3-windowed-vocoder",
    distribution="sglang-omni",
    rel_path="sglang_omni/models/fishaudio_drama3/stages.py",
    marker=DRAMA3_WINDOWED_VOCODER_TAG,
    absent_marker=None,
    stale_marker=None,
    script=DRAMA3_WINDOWED_VOCODER_SCRIPT,
    why=(
        "sglang-omni 0.2.0's Drama 3 vocoder decodes a whole non-streaming clip at "
        "once, ~5 MB of fp32 activations per frame (~10 GiB at the 2048-frame cap), "
        "so on the 3090 Ti it can't run on the card beside the engine and the CPU "
        "caps throughput at ~1.2x realtime (CRU-55). The patch runs the codebooks "
        "and post_module transformer over the whole clip and the causal conv part "
        "in small windows with 16 frames of left context, matching a whole-clip "
        "decode to float rounding (CRU-57). Off unless "
        "--vocoder.factory.decode_window_frames is set"
    ),
    versions=("0.2.0",),
)

DRAMA3_HISTORY_SCRIPT = "patch_sglang_omni_drama3_history.py"
DRAMA3_HISTORY_TAG = (
    "# PATCH (crucible drama3-history v1, envs/tts/patches/patch_sglang_omni_drama3_history.py)"
)
#: What starts a history turn's reference `text` on the wire (the patch's HISTORY_MARK).
DRAMA3_HISTORY_MARK = "[crucible-history] "
DRAMA3_HISTORY_WHY = (
    "sglang-omni 0.2.0's Drama 3 prompt builder only lays voice references into the "
    "system block, so a render can't feed back a chapter's earlier takes (its anchor and "
    "previous take) as the user/assistant turns audio.cpp and MLX use (CRU-62). The patch "
    "adds those turns, carried in on the request's references with a marked text; without "
    "a marked reference the prompt is upstream's (CRU-56)"
)


def _drama3_history_patch(rel: str, stem: str) -> EnvPatch:
    return EnvPatch(
        id=f"sglang-omni-drama3-history-{stem}",
        distribution="sglang-omni",
        rel_path=f"sglang_omni/models/fishaudio_drama3/{rel}",
        marker=DRAMA3_HISTORY_TAG,
        absent_marker=None,
        stale_marker=None,
        script=DRAMA3_HISTORY_SCRIPT,
        why=DRAMA3_HISTORY_WHY,
        versions=("0.2.0",),
    )


DRAMA3_CODES_OUT_SCRIPT = "patch_sglang_omni_drama3_codes_out.py"
DRAMA3_CODES_OUT_TAG = (
    "# PATCH (crucible drama3-codes-out v1, envs/tts/patches/patch_sglang_omni_drama3_codes_out.py)"
)
#: The server variable naming where the engine stage writes a request's codes.
DRAMA3_CODES_DIR_ENV = "CRUCIBLE_DRAMA3_CODES_DIR"
SGLANG_OMNI_DRAMA3_CODES_OUT = EnvPatch(
    id="sglang-omni-drama3-codes-out",
    distribution="sglang-omni",
    rel_path="sglang_omni/models/fishaudio_drama3/request_builders.py",
    marker=DRAMA3_CODES_OUT_TAG,
    absent_marker=None,
    stale_marker=None,
    script=DRAMA3_CODES_OUT_SCRIPT,
    why=(
        "sglang-omni 0.2.0 returns Drama 3's audio only, so Crucible's history re-encoded "
        "every earlier take on the CPU (~35 s a chunk on owens-pc). The patch writes each "
        "request's generated codes to CRUCIBLE_DRAMA3_CODES_DIR (unset: nothing), and "
        "narrator sends them back as the history's codes (CRU-56)"
    ),
    versions=("0.2.0",),
)

DRAMA3_CODES_KEY_SCRIPT = "patch_sglang_omni_drama3_codes_key.py"
DRAMA3_CODES_KEY_TAG = (
    "# PATCH (crucible drama3-codes-key v2, envs/tts/patches/patch_sglang_omni_drama3_codes_key.py)"
)
DRAMA3_CODES_KEY_WHY = (
    "sglang-omni 0.2.0's Drama 3 response names its codes only after the vocoder has "
    "decoded the audio (~2.6 s a chunk on owens-pc). The patch lets the request name them "
    "(a reference whose text is `[crucible-codes-key] <key>`, dropped before the prompt), "
    "so a lane's next chunk can start the moment the codes exist (Owen, 2026-12-10). v2: "
    "v1's `stage_params` was refused by the speech service. Needs drama3-codes-out"
)


def _drama3_codes_key_patch(rel: str, stem: str) -> EnvPatch:
    return EnvPatch(
        id=f"sglang-omni-drama3-codes-key-{stem}",
        distribution="sglang-omni",
        rel_path=f"sglang_omni/models/fishaudio_drama3/{rel}",
        marker=DRAMA3_CODES_KEY_TAG,
        absent_marker=None,
        stale_marker=None,
        script=DRAMA3_CODES_KEY_SCRIPT,
        why=DRAMA3_CODES_KEY_WHY,
        versions=("0.2.0",),
    )


SGLANG_OMNI_DRAMA3_CODES_KEY_REQUEST = _drama3_codes_key_patch("speech_request.py", "request")
SGLANG_OMNI_DRAMA3_CODES_KEY_RESULT = _drama3_codes_key_patch("request_builders.py", "result")

SGLANG_OMNI_DRAMA3_HISTORY_PROMPT = _drama3_history_patch("prompt.py", "prompt")
SGLANG_OMNI_DRAMA3_HISTORY_REQUEST = _drama3_history_patch("speech_request.py", "request")

#: What a Drama 3 sglang server needs before it starts (CRU-56): narrator applies any that
#: are missing at load, as it does the stall guard, so a release that adds one reaches an
#: env built before it.
DRAMA3_SGL_PATCHES: tuple[EnvPatch, ...] = (
    SGLANG_OMNI_DRAMA3_HOST_EMBED,
    SGLANG_OMNI_DRAMA3_DECODE_ONLY_VOCODER,
    SGLANG_OMNI_DRAMA3_WINDOWED_VOCODER,
    SGLANG_OMNI_DRAMA3_HISTORY_PROMPT,
    SGLANG_OMNI_DRAMA3_HISTORY_REQUEST,
    SGLANG_OMNI_DRAMA3_CODES_OUT,
    SGLANG_OMNI_DRAMA3_CODES_KEY_REQUEST,
    SGLANG_OMNI_DRAMA3_CODES_KEY_RESULT,
)

DRAMA3_LORA_SCRIPT = "patch_sglang_omni_drama3_lora.py"
DRAMA3_LORA_TAG = (
    "# PATCH (crucible drama3-lora v3, envs/tts/patches/patch_sglang_omni_drama3_lora.py)"
)
#: The server variable naming the adapter directory the patched model applies at load.
DRAMA3_LORA_ENV = "DRAMA3_SGL_LORA"
SGLANG_OMNI_DRAMA3_LORA = EnvPatch(
    id="sglang-omni-drama3-lora",
    distribution="sglang-omni",
    rel_path="sglang_omni/models/fishaudio_drama3/sglang_model.py",
    marker=DRAMA3_LORA_TAG,
    absent_marker=None,
    stale_marker=None,
    script=DRAMA3_LORA_SCRIPT,
    why=(
        "a Drama 3 fine-tune runs only fused on sglang-omni 0.2.0: its LoRA baked into a "
        "dense bf16 or int8 copy of the backbone (4.4 GB of overlay). The patch lets the "
        "server load the plain int4 base and apply the adapter named by DRAMA3_SGL_LORA "
        "instead: tower weights merged as they load, backbone linears given a CUDA-graph-"
        "capturable low-rank path (a forward hook). Inert while the variable is unset"
    ),
    versions=("0.2.0",),
)

#: The runtime the patch installs beside sglang_model.py, by its version line: an env patched
#: with an older runtime reads MISSING here, and the patch script (idempotent) refreshes it.
DRAMA3_LORA_RUNTIME_MARKER = 'RUNTIME_VERSION = "crucible drama3-lora runtime v4"'
SGLANG_OMNI_DRAMA3_LORA_RUNTIME = EnvPatch(
    id="sglang-omni-drama3-lora-runtime",
    distribution="sglang-omni",
    rel_path="sglang_omni/models/fishaudio_drama3/crucible_lora.py",
    marker=DRAMA3_LORA_RUNTIME_MARKER,
    absent_marker=None,
    stale_marker=None,
    script=DRAMA3_LORA_SCRIPT,
    why=(
        "the drama3-lora patch's runtime (crucible_lora.py) at its current version: v4 (hot swap: rank-padded buffers, tower re-merge); v3 put "
        "the backbone's LoRA factors on the adapted linears' device, not the CPU embedding "
        "the host-embed patch keeps (v2 broke CUDA graph capture, owens-pc 2026-12-10)"
    ),
    versions=("0.2.0",),
)

#: Applied by narrator only for a voice that runs as an adapter, so a fused or base voice's
#: env is untouched until somebody opts in.
DRAMA3_LORA_PATCHES: tuple[EnvPatch, ...] = (
    SGLANG_OMNI_DRAMA3_LORA, SGLANG_OMNI_DRAMA3_LORA_RUNTIME)

HIGGS_LORA_SCRIPT = "patch_sglang_omni_higgs_lora.py"
HIGGS_LORA_TAG = (
    "# PATCH (crucible higgs-lora v1, envs/tts/patches/patch_sglang_omni_higgs_lora.py)"
)
#: The server variable naming the adapter directory the patched model applies at load.
HIGGS_LORA_ENV = "HIGGS_SGL_LORA"
HIGGS_LORA_RUNTIME_MARKER = 'RUNTIME_VERSION = "crucible higgs-lora runtime v1"'
SGLANG_OMNI_HIGGS_LORA = EnvPatch(
    id="sglang-omni-higgs-lora",
    distribution="sglang-omni",
    rel_path="sglang_omni/models/higgs_tts/model.py",
    marker=HIGGS_LORA_TAG,
    absent_marker=None,
    stale_marker=None,
    script=HIGGS_LORA_SCRIPT,
    why=(
        "a Higgs v3 fine-tune runs only merged on sglang-omni 0.1.4 (an 8.5 GB checkpoint "
        "the server is started on, so switching voice is a ~110 s restart; vllm-omni's talker "
        "has no LoRA support either). The patch lets the server load the one base checkpoint "
        "and apply the adapter named by HIGGS_SGL_LORA instead: forward hooks on the fused "
        "qkv / o / gate_up / down linears of the Qwen3 backbone with persistent device buffers "
        "(CUDA-graph capturable), and an in-place hot swap between adapters. Inert while the "
        "variable is unset"
    ),
    versions=("0.1.4",),
)
SGLANG_OMNI_HIGGS_LORA_RUNTIME = EnvPatch(
    id="sglang-omni-higgs-lora-runtime",
    distribution="sglang-omni",
    rel_path="sglang_omni/models/higgs_tts/crucible_lora.py",
    marker=HIGGS_LORA_RUNTIME_MARKER,
    absent_marker=None,
    stale_marker=None,
    script=HIGGS_LORA_SCRIPT,
    why="the higgs-lora patch's runtime (crucible_lora.py) at its current version: v1",
    versions=("0.1.4",),
    creates=True,
)
#: Applied only for a Higgs voice that runs as an adapter, so a merged voice's env is untouched
#: until somebody opts in (engines/narrator.py `_require_patched`).
HIGGS_LORA_PATCHES: tuple[EnvPatch, ...] = (
    SGLANG_OMNI_HIGGS_LORA, SGLANG_OMNI_HIGGS_LORA_RUNTIME)

STALL_GUARD_PATCHES: tuple[EnvPatch, ...] = (
    SGLANG_OMNI_STALL_GUARD_SAMPLER,
    SGLANG_OMNI_STALL_GUARD_MODEL,
    SGLANG_OMNI_STALL_GUARD_MODEL_RUNNER,
    SGLANG_OMNI_STALL_GUARD_V3_SAMPLER,
    SGLANG_OMNI_STALL_GUARD_V3_MODEL,
    SGLANG_OMNI_STALL_GUARD_V3_MODEL_RUNNER,
)

TTS_PATCHES: tuple[EnvPatch, ...] = (
    *STALL_GUARD_PATCHES,
    SGLANG_OMNI_S2PRO_SM86_ENGINE_BUILDER,
    SGLANG_OMNI_S2PRO_SM86_AUDIO_DECODER,
    SGLANG_OMNI_DRAMA3_HOST_EMBED,
    SGLANG_OMNI_DRAMA3_DECODE_ONLY_VOCODER,
    SGLANG_OMNI_DRAMA3_WINDOWED_VOCODER,
    SGLANG_OMNI_DRAMA3_HISTORY_PROMPT,
    SGLANG_OMNI_DRAMA3_HISTORY_REQUEST,
    SGLANG_OMNI_DRAMA3_CODES_OUT,
    SGLANG_OMNI_DRAMA3_CODES_KEY_REQUEST,
    SGLANG_OMNI_DRAMA3_CODES_KEY_RESULT,
)


CUDA_TOOLKIT_REL = "nvidia/cu13"

CUDA_TOOLKIT_LINKS: tuple[tuple[str, str], ...] = (
    ("lib64", "lib"),
    ("lib/libcudart.so", "libcudart.so.13"),
)

CUDA_TOOLKIT_WHY = (
    "flashinfer JIT-builds SGLang's attention kernels with the nvcc inside the "
    "pip wheel and only does so when that directory looks like a toolkit; "
    "without these the install still succeeds and the first render on a card is "
    "where it goes wrong"
)


def _toolkit_dir(env_dir: Path) -> Path | None:
    packages = site_packages(env_dir)
    return None if packages is None else packages / CUDA_TOOLKIT_REL


def ensure_cuda_toolkit_links(env_dir: Path, on_line: Any = None) -> None:
    toolkit = _toolkit_dir(env_dir)
    if toolkit is None:
        raise PatchError(
            f"{env_dir} has no venv site-packages, so the CUDA toolkit directory "
            f"{CUDA_TOOLKIT_REL} cannot be found. The env was not built."
        )
    if not toolkit.is_dir():
        raise PatchError(
            f"{toolkit} is not there. The cuda-linux tts recipe pins "
            "nvidia-cuda-runtime-cu13, which is what provides it, so an env "
            "without it did not install what the recipe asked for."
        )
    for link_rel, target in CUDA_TOOLKIT_LINKS:
        link = toolkit / link_rel
        if link.is_symlink():
            current = os.readlink(link)
            if current == target:
                if on_line is not None:
                    on_line(f"cuda toolkit: {link_rel} -> {target} already there")
                continue
            raise PatchError(
                f"{link} is a symlink to {current!r}, not {target!r}. Crucible did "
                "not put it there and will not replace it, so that whatever "
                f"created it is not hidden. If it is wrong, run `rm {link}` and "
                "then `crucible install tts --narrator-engine "
                f"{env_dir.name.removeprefix('tts-')}`."
            )
        if link.exists():
            raise PatchError(
                f"{link} exists and is not a symlink. It should be a link to "
                f"{target!r}; a real file or directory here is somebody else's "
                "doing and is not overwritten."
            )
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
        if on_line is not None:
            on_line(f"cuda toolkit: {link_rel} -> {target} created")


def check_cuda_toolkit_links(env_dir: Path) -> list[dict[str, Any]]:
    toolkit = _toolkit_dir(env_dir)
    rows: list[dict[str, Any]] = []
    for link_rel, target in CUDA_TOOLKIT_LINKS:
        row_id = f"cuda-toolkit-{link_rel.replace('/', '-')}"
        if toolkit is None:
            rows.append(_link_row(row_id, link_rel, NO_ENV, "no venv site-packages"))
            continue
        if not toolkit.is_dir():
            rows.append(_link_row(
                row_id, link_rel, NO_FILE, f"{CUDA_TOOLKIT_REL} is not in this env"))
            continue
        link = toolkit / link_rel
        if not link.is_symlink():
            rows.append(_link_row(
                row_id, link_rel, MISSING,
                f"{link_rel} is not a symlink to {target!r}"))
            continue
        current = os.readlink(link)
        rows.append(_link_row(
            row_id, link_rel,
            APPLIED if current == target else STALE,
            f"{link_rel} -> {current!r}"
            + ("" if current == target else f", expected {target!r}")))
    return rows


def _link_row(row_id: str, rel: str, status: str, detail: str) -> dict[str, Any]:
    return {
        "id": row_id,
        "status": status,
        "applied": status == APPLIED,
        "path": f"{CUDA_TOOLKIT_REL}/{rel}",
        "detail": detail,
        "why": CUDA_TOOLKIT_WHY,
    }


@dataclass(frozen=True)
class PatchSet:

    patches: tuple[EnvPatch, ...]
    scripts_dir: Path


REGISTRY: dict[str, PatchSet] = {
    "llm": PatchSet(LLM_PATCHES, LLM_SCRIPTS_DIR),
    "tts": PatchSet(TTS_PATCHES, TTS_SCRIPTS_DIR),
}


def patched_job_types() -> tuple[str, ...]:
    return tuple(sorted(REGISTRY))


def patches_for(job_type: str) -> PatchSet | None:
    return REGISTRY.get(job_type)


def apply(
    job_type: str,
    env_dir: Path,
    python: Path,
    recipe_pins: dict[str, str],
    *,
    on_line: Any = None,
    runner: Any = None,
) -> list[dict[str, Any]]:
    found = REGISTRY.get(job_type)
    if found is None:
        return []
    return apply_patches(
        env_dir,
        python,
        recipe_pins,
        on_line=on_line,
        runner=runner,
        patches=found.patches,
        scripts_dir=found.scripts_dir,
    )


def check(
    job_type: str, env_dir: Path, recipe_pins: dict[str, str]
) -> list[dict[str, Any]]:
    found = REGISTRY.get(job_type)
    if found is None:
        return []
    return check_patches(env_dir, recipe_pins, patches=found.patches)


def ensure_applied(
    patches: tuple[EnvPatch, ...],
    env_dir: Path,
    python: Path,
    *,
    scripts_dir: Path,
    runner: Any = None,
) -> None:
    # The version actually installed picks the edition (the stall guard has one per
    # sglang-omni); an env with no dist-info to read leaves every patch in.
    pins = {
        patch.distribution: installed_version(env_dir, patch.distribution) or ""
        for patch in patches
    }
    for distribution, version in pins.items():
        mine = [patch for patch in patches if patch.distribution == distribution]
        if not any(_applies(patch, pins) for patch in mine):
            raise PatchError(
                f"VERSION_MISMATCH: {env_dir} holds {distribution} {version}, and none "
                f"of {[patch.id for patch in mine]} is written for it (they are for "
                f"{sorted({v for patch in mine for v in patch.versions})}); a server "
                "out of it would run without them"
            )
    rows = check_patches(env_dir, pins, patches=patches)
    if all(row["status"] == APPLIED for row in rows):
        return
    apply_patches(
        env_dir, python, pins, runner=runner, patches=patches, scripts_dir=scripts_dir
    )


REPAIRABLE: frozenset[str] = frozenset({MISSING, STALE})


def repair(
    job_type: str,
    env_dir: Path,
    python: Path,
    recipe_pins: dict[str, str],
    *,
    on_line: Any = None,
    runner: Any = None,
) -> list[dict[str, Any]]:
    rows = check(job_type, env_dir, recipe_pins)
    if not any(row["status"] in REPAIRABLE for row in rows):
        return rows
    return apply(
        job_type, env_dir, python, recipe_pins, on_line=on_line, runner=runner
    )


def require_applied(patch: EnvPatch, env_dir: Path) -> None:
    [row] = check_patches(env_dir, {patch.distribution: ""}, patches=(patch,))
    if row["status"] != APPLIED:
        raise PatchError(
            f"{patch.id} is {row['status']} in {env_dir}: {row['detail']}. "
            f"{row['why']}"
        )


__all__ = [
    "APPLIED",
    "CUDA_TOOLKIT_LINKS",
    "CUDA_TOOLKIT_REL",
    "EnvPatch",
    "LLM_PATCHES",
    "LLM_SCRIPTS_DIR",
    "MLX_LM_CACHE_COUNTERS",
    "MLX_LM_DECIDE_ITEMS",
    "MLX_LM_DECIDE_ITEMS_HELPER",
    "MLX_LM_DETOKENIZER_TOKENMAP",
    "MLX_LM_FATAL_GENERATION_THREAD",
    "MLX_LM_TOOLS_ONLY_WHEN_SENT",
    "MLX_LM_TOOL_CALL_ENDS_REASONING",
    "MLX_LM_FP32_LOGPROBS",
    "MLX_LM_STRUCTURED_OUTPUT",
    "MLX_LM_STRUCTURED_OUTPUT_BATCH",
    "MLX_LM_STRUCTURED_OUTPUT_HELPER",
    "MLX_LM_TOP_LOGPROBS",
    "MISSING",
    "NOT_APPLICABLE",
    "NO_ENV",
    "NO_FILE",
    "PatchError",
    "PatchSet",
    "REGISTRY",
    "REPAIRABLE",
    "DRAMA3_HOST_EMBED_SCRIPT",
    "HIGGS_LORA_ENV",
    "HIGGS_LORA_PATCHES",
    "HIGGS_LORA_RUNTIME_MARKER",
    "HIGGS_LORA_SCRIPT",
    "HIGGS_LORA_TAG",
    "SGLANG_OMNI_HIGGS_LORA",
    "SGLANG_OMNI_HIGGS_LORA_RUNTIME",
    "DRAMA3_LORA_ENV",
    "DRAMA3_LORA_PATCHES",
    "DRAMA3_LORA_SCRIPT",
    "DRAMA3_LORA_TAG",
    "SGLANG_OMNI_DRAMA3_LORA",
    "DRAMA3_DECODE_ONLY_VOCODER_SCRIPT",
    "DRAMA3_DECODE_ONLY_VOCODER_TAG",
    "DRAMA3_HOST_EMBED_TAG",
    "SGLANG_OMNI_DRAMA3_DECODE_ONLY_VOCODER",
    "SGLANG_OMNI_DRAMA3_HOST_EMBED",
    "SGLANG_OMNI_STALL_GUARD_MODEL",
    "SGLANG_OMNI_STALL_GUARD_MODEL_RUNNER",
    "SGLANG_OMNI_STALL_GUARD_SAMPLER",
    "SGLANG_OMNI_STALL_GUARD_V3_MODEL",
    "SGLANG_OMNI_STALL_GUARD_V3_MODEL_RUNNER",
    "SGLANG_OMNI_STALL_GUARD_V3_SAMPLER",
    "SGLANG_OMNI_S2PRO_SM86_AUDIO_DECODER",
    "SGLANG_OMNI_S2PRO_SM86_ENGINE_BUILDER",
    "S2PRO_SM86_SCRIPT",
    "S2PRO_SM86_TAG",
    "STALL_GUARD_PATCHES",
    "STALL_GUARD_SCRIPT",
    "STALL_GUARD_TAG",
    "STALL_GUARD_TAG_FAMILY",
    "STALL_GUARD_TAG_V3",
    "TTS_PATCHES",
    "TTS_SCRIPTS_DIR",
    "SELF_APPLIED_LLM_PATCHES",
    "SOUND_STATUSES",
    "STALE",
    "apply",
    "apply_patches",
    "check",
    "check_cuda_toolkit_links",
    "check_patches",
    "ensure_applied",
    "ensure_cuda_toolkit_links",
    "installed_version",
    "patched_job_types",
    "patches_for",
    "repair",
    "require_applied",
    "site_packages",
]

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import EngineError
from .base import (
    BIND_FAILURE_LINES,
    PORT_IN_USE,
    SubprocessEngine,
    int_flag,
    plan_flags,
    port_in_use_error,
)

ENGINE_NAME = "llama-server"

GRACEFUL_STOP_SECONDS = 30.0

PAGES_ENGINE_FAILED = "pages_engine_failed"

FATAL_SCAN_LINES = 200

EMBED_FLAGS: tuple[str, ...] = ("--embedding", "--embeddings", "--pooling")

# Derived from a model's [tools] (model_args): llama.cpp runs the GGUF's own chat template.
JINJA_FLAG = "--jinja"

# A chat template file in place of the GGUF's own (a manifest's [template]).
TEMPLATE_FILE_FLAG = "--chat-template-file"

FATAL_LINES: tuple[tuple[str, str, str], ...] = (
    (
        "cuda error: out of memory",
        PAGES_ENGINE_FAILED,
        "the card has no room for this model",
    ),
    (
        "out of memory",
        PAGES_ENGINE_FAILED,
        "the card, or this machine's RAM, has no room",
    ),
    (
        "cudart64_",
        PAGES_ENGINE_FAILED,
        "a CUDA runtime DLL is missing: the cudart asset did not unpack",
    ),
    (
        "error while loading shared libraries",
        PAGES_ENGINE_FAILED,
        "a CUDA library llama-server loads from the llm env is missing: "
        "`crucible install llm --force` rebuilds that env",
    ),
    (
        "the code execution cannot proceed",
        PAGES_ENGINE_FAILED,
        "a DLL beside llama-server is missing",
    ),
    (
        "failed to load model",
        PAGES_ENGINE_FAILED,
        "llama.cpp will not read this GGUF",
    ),
    (
        "error loading model",
        PAGES_ENGINE_FAILED,
        "llama.cpp will not read this GGUF",
    ),
    (
        "unknown model architecture",
        PAGES_ENGINE_FAILED,
        "this llama.cpp build does not know this model",
    ),
    *(
        (needle, PORT_IN_USE, "something else on this machine took the port")
        for needle in BIND_FAILURE_LINES
    ),
)


def fatal_reason(line: str) -> tuple[str, str] | None:
    lowered = line.lower()
    for needle, code, reason in FATAL_LINES:
        if needle in lowered:
            return (code, reason)
    return None


def slots_context(spec: Any, context: int) -> int:
    """llama-server's -c for a load whose every request may need `context` tokens. -c is the
    whole KV for all --parallel slots (split between them, or one pool with --kv-unified), so
    N slots each holding `context` need N x `context`; capped at the block's max_context, the
    most it was sized for, and never below `context`. Owens-pc 2026-12-06: a BookForge session
    asked qwen4-35b-a3b (--parallel 4 --kv-unified) for 2,048 tokens a request, was started
    with -c 2048, and its 4 requests in flight shared those 2,048 tokens."""
    slots = int_flag(spec.engine_args, "--parallel") or 1
    if slots <= 1:
        return context
    ceiling = spec.max_context if spec.max_context is not None else context
    return max(context, min(context * slots, ceiling))


class LlamaServerEngine(SubprocessEngine):
    name = ENGINE_NAME

    # The width is the block's --parallel, as vLLM's is its --max-num-seqs. Until 2.0.47 it
    # was the constant 1 (every block then ran --parallel 1), so a block started with more
    # slots was still sent two requests at a time and never batched (owens-pc, 2026-12-05:
    # Qwen4 with --parallel 16 wrote 290 tok/s across 16 requests sent straight to its port).
    chat_concurrency_flag = "--parallel"
    chat_concurrency_basis = (
        "llama-server runs --parallel N slots (b13002 tools/server): N requests are "
        "decoded together in one batch and the rest queue inside the server. The "
        "context it is started with (-c) is split across the slots unless --kv-unified, "
        "so a block that raises --parallel states its context for all of them"
    )

    reasoning_field = "reasoning_content"
    # b10970 writes the thinking it lifts (--jinja, --reasoning-format deepseek by
    # default: common/common.h) as `reasoning_content` on the message and on a stream's
    # delta (common/chat.cpp L234), and reads an assistant turn's thinking back from
    # `reasoning_content` alone (common/chat.cpp L453-455): a `reasoning` it is sent is
    # dropped and the template never sees it. Read at the b10970 tag 2026-10-29.

    chat_prefill = True
    chat_prefill_basis = (
        "llama-server b10970 takes continue_final_message with add_generation_prompt "
        "false (tools/server/server-common.cpp L1296-1310) and renders the messages "
        "before the final one with the template, then the generation prompt up to "
        "the reasoning start, an empty reasoning block and the final message's "
        "content (common/chat-auto-parser-generator.cpp L45-61)"
    )

    structured_output_formats = frozenset({"json_object", "json_schema"})
    structured_output_fields = frozenset({"json_schema", "grammar"})
    structured_output_basis = (
        "llama-server b10970 reads json_schema and grammar from the body and "
        "response_format json_object and json_schema into the same schema, and answers "
        "any other response_format type with an error "
        "(tools/server/server-common.cpp L1179-1204). It reads no structured_outputs "
        "and no guided_* field; read at the b10970 tag 2026-10-10. On cuda-linux the "
        "door sends every JSON schema to it as an llguidance grammar "
        "(structured.with_llguidance_grammar); on llama-windows the schema goes as sent "
        "and becomes its GBNF grammar (common/json-schema-to-grammar.cpp)"
    )
    json_whitespace_compact = True
    json_whitespace_basis = (
        "Crucible's cuda-linux build of llama-server b10970 has llguidance 1.7.6, the "
        "one the PC's vLLM runs (scripts/build-llama-server-linux.sh, "
        "LLAMA_LLGUIDANCE=ON). The door sends the schema as the grammar "
        "'%llguidance {}\\nstart: %json <schema>', the form llama.cpp writes itself "
        "(common/json-schema-to-grammar.cpp L993-996), which llama-server hands to "
        "llguidance (common/sampling.cpp L213-215): its JSON compiler takes the schema's "
        "x-guidance whitespace_flexible false over its default of true, as vLLM's does. "
        "A grammar the request names is the user's (server-common.cpp L1414-1420, "
        "server-schema.cpp L280), so the generation prompt is not fed through it "
        "(common/common.h L218, sampling.cpp L297) and it holds from the first "
        "generated token, as on vLLM and mlx-lm; read at the b10970 tag 2026-10-10"
    )
    llguidance_grammar_backends = frozenset({"cuda-linux"})
    llguidance_unbuilt_basis = (
        "llama-windows runs ggml-org's own b10970 build, which has no llguidance "
        "(LLAMA_LLGUIDANCE defaults off, CMakeLists.txt L146, and only the 3rd-party "
        "Ubuntu CI job turns it on), so it compiles a JSON schema with its GBNF "
        "converter, whose whitespace rule is fixed: space ::= | \" \" | \"\\n\"{1,2} "
        "[ \\t]{0,20} (common/json-schema-to-grammar.cpp L229, set by every converter at "
        "L816), and no request field changes it (tools/server/server-common.cpp "
        "L1179-1204). A grammar in llguidance's syntax ABORTS that build "
        "(common/sampling.cpp L213-217); read at the b10970 tag 2026-10-10"
    )

    decide_logprobs = True
    max_logprobs = None
    decide_items_basis = (
        "llama-server b10970 answers one prompt per request and checkpoints the "
        "shared state at the last user message, so the items go as one request each"
    )
    decide_basis = (
        "llama-server b10970's /v1/chat/completions maps logprobs/top_logprobs to "
        "n_probs (tools/server/server-common.cpp L1403-1412) and returns "
        "pre-sampling choices[0].logprobs.content[].top_logprobs "
        "(server-task.cpp L282-300, L434-437); n_probs has no cap below the "
        "vocabulary"
    )

    decide_likelihood_route = "forced-tokens"
    decide_likelihood_basis = (
        "llama-server b10970 returns no log-probability for a prompt token "
        "(/v1/completions refuses echo, tools/server/server-common.cpp L1050-1053), "
        "so each candidate is GENERATED as a forced continuation of the context: "
        "/completion with the context's token ids, a GBNF grammar of the "
        "candidate's token ids (<[id]>, src/llama-grammar.cpp parse_token "
        "L186-230) and n_probs with post_sampling_probs false. That logprob is "
        "the raw distribution's: populate_token_probs (tools/server/"
        "server-context.cpp L1964-2020) reads get_token_probabilities "
        "(server-common.cpp L1524-1573), a softmax over llama_get_logits_ith, the "
        "model's logits over the whole vocabulary, with no temperature, while the "
        "grammar and the sampler chain work on the sampler's own copy "
        "(common/sampling.cpp set_logits L130-162, common_sampler_sample "
        "L594-660); asking for pre-sampling probabilities turns backend sampling "
        "off, so the whole vocabulary is there (server-context.cpp L1790-1796). "
        "It is the quantity vLLM's prompt logprobs and the Mac's rows read, at "
        "the same tokens: the door tokenizes through /apply-template and "
        "/tokenize and forces exactly the ids the boundary scored. One request "
        "per candidate in turn (one slot); the context is the same prompt each "
        "time, so cache_prompt reuses it and a recurrent layer restarts from the "
        "checkpoint taken 4 tokens before the prompt's end (server-context.cpp "
        "L3559-3576). Text only. Read at the b10970 tag 2026-10-10"
    )

    decide_likelihood_prompt = True
    decide_likelihood_prompt_basis = (
        "the forced-token route already sends token ids: the prompt form skips "
        "/apply-template and sends the rendered text to /tokenize with add_special false "
        "and parse_special true (tools/server/server-context.cpp post_tokenize "
        "L5084-5122), so "
        "<|im_start|> and the like are read as those tokens and nothing is added. Each "
        "document's request shares the query with the one before it, so cache_prompt "
        "reads the query once per request and the slot reuses it (pure-attention models "
        "here: no recurrent checkpoint to restore). Read at the b10970 tag 2026-10-10"
    )

    embed_route = "openai-embeddings"
    embed_basis = (
        "llama-server b10970 started with --embedding --pooling last (the flags derived "
        "from the manifest's [embed], model_args) answers POST /v1/embeddings: an input "
        "may be token ids (tokenize_input_prompts, tools/server/server-common.cpp "
        "L800-850), which Crucible sends after /tokenize with add_special false and "
        "parse_special true; `embd_normalize: -1` returns the pooled state unnormalised "
        "(server-context.cpp L5436-5458, send_embedding L2150-2190); with last pooling "
        "and a KV cache an input longer than the micro-batch is split across it "
        "(server_slot::can_split L440-447), so -ub needs no raising. A missing state is "
        "sent as zeros (send_embedding L2170-2176), which Crucible refuses as no vector. "
        "One slot (--parallel 1): a request's inputs run in turn"
    )

    sigterm_wait_seconds = GRACEFUL_STOP_SECONDS

    def missing_executable_hint(self) -> str:
        return (
            "llama-server is not installed: run `crucible install llm`, which "
            "pulls the pinned llama.cpp build, and load again"
        )

    @classmethod
    def load_args(
        cls,
        spec: Any,
        weights_dir: Path,
        context: int,
        plan: Any,
        *,
        card_flags: tuple[str, ...] = (),
        source: str = "",
    ) -> list[str]:
        if spec.file is None:
            raise EngineError(
                f"{source}'s {spec.backend} block names no "
                "`file`, and llama-server serves one GGUF. A block for "
                "this backend without a file is a block for nothing"
            )
        mmproj = [] if spec.mmproj is None else ["--mmproj", str(weights_dir / spec.mmproj)]
        return [
            "-m",
            str(weights_dir / spec.file),
            *spec.engine_args,
            *mmproj,
            "-c",
            str(slots_context(spec, context)),
            *plan_flags(plan),
        ]

    @classmethod
    def model_args(
        cls, manifest: Any, args: list[str], weights_dir: Path, context: int
    ) -> list[str]:
        """An embedding model's flags, derived from its manifest's [embed] (one owner): the
        server answers /v1/embeddings with the pooling the manifest states. A manifest
        that states them in engine_args as well is refused."""
        stated = [flag for flag in EMBED_FLAGS if flag in args]
        if stated:
            raise EngineError(
                f"embed_flags_stated: {manifest.path.name} states {stated} in engine_args "
                f"({args}); Crucible derives them from the manifest's [embed] table. "
                "Remove them from engine_args"
            )
        if JINJA_FLAG in args:
            raise EngineError(
                f"tool_flags_stated: {manifest.path.name} states {JINJA_FLAG} in "
                f"engine_args ({args}); Crucible derives it from the manifest's [tools] "
                "table. Remove it from engine_args"
            )
        if getattr(manifest, "tools", None) is not None:
            # The GGUF's own chat template renders `tools` and llama.cpp reads the
            # model's calls back by the format it detects in that template.
            args = [*args, JINJA_FLAG]
        template = getattr(manifest, "template", None)
        if template is not None:
            # A template Crucible ships in place of the GGUF's own ([template]); llama.cpp
            # reads a template file only through its Jinja engine.
            if JINJA_FLAG not in args:
                args = [*args, JINJA_FLAG]
            args = [*args, TEMPLATE_FILE_FLAG, str(template.path)]
        embed = getattr(manifest, "embed", None)
        if embed is None:
            return args
        return [*args, "--embedding", "--pooling", embed.pooling]

    def command(
        self, model_dir: Path, served_name: str, port: int, args: list[str]
    ) -> list[str]:
        return [
            str(self._python),
            *args,
            "--alias",
            served_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]


    def readiness_description(self) -> str:
        return f"answer {self.base_url}/v1/models with {self._served_name!r}"

    def announced_ready(self) -> str | None:
        fatal = self._fatal_in_log()
        if fatal is not None:
            code, reason, line = fatal
            if code == PORT_IN_USE:
                raise port_in_use_error(
                    self.name, self._port, self._served_name, line
                )
            raise EngineError(
                f"{code}: {self.name} will not come up: {reason}. It said: {line}"
            )
        return super().announced_ready()

    def _fatal_in_log(self) -> tuple[str, str, str] | None:
        for line in self.log_tail(FATAL_SCAN_LINES).splitlines():
            found = fatal_reason(line)
            if found is not None:
                return (found[0], found[1], line.strip())
        return None


__all__ = [
    "ENGINE_NAME",
    "FATAL_LINES",
    "GRACEFUL_STOP_SECONDS",
    "LlamaServerEngine",
    "PAGES_ENGINE_FAILED",
    "PORT_IN_USE",
    "fatal_reason",
]

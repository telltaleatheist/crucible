from __future__ import annotations

import os
import sys


def _stop_engine_module_shadowing_mlx_vlm_library() -> None:
    engines_dir = os.path.dirname(os.path.realpath(__file__))
    sys.path[:] = [
        entry for entry in sys.path if os.path.realpath(entry or os.getcwd()) != engines_dir
    ]


if __name__ == "__main__":
    _stop_engine_module_shadowing_mlx_vlm_library()

import argparse
import base64
import binascii
import copy
import hashlib
import importlib.util
import io
import json
import queue
import select
import signal
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

DATA_URI_PREFIX = "data:image/"

KNOWN_FIELDS = frozenset(
    {"model", "messages", "temperature", "top_p", "n", "max_tokens", "stream", "user"}
)

# A page alone may be streamed, so a caller that sees it loop can hang up and free its row.
PAGE_FIELDS = KNOWN_FIELDS | {"stream_options"}

# How often a waiting request looks whether its caller is still there.
CALLER_CHECK_S = 1.0

QUESTION_ONLY_FIELDS = frozenset({"logprobs", "top_logprobs", "chat_template_kwargs"})

QUESTION_FIELDS = KNOWN_FIELDS | QUESTION_ONLY_FIELDS

TEMPLATE_KWARGS = frozenset({"enable_thinking"})

# The think tags of a model whose tokenizer has them (Qwen 3.5). A question's answer is
# split on them as mlx-lm 0.31.3's server splits its own (mlx_lm/server.py L611-617 and
# L708-715): it starts in the thinking when the prompt's last <think> comes after its
# last </think> (the template opened one: thinking on), and otherwise in the answer;
# <think> in the answer enters the thinking and </think> in the thinking leaves it. The
# tags themselves are neither. The thinking is the reply's `reasoning`, the rest its
# `content`, so a run that ends inside the thinking answers empty content.
THINK_START = "<think>"
THINK_END = "</think>"

ROLES = frozenset({"system", "user", "assistant"})

MAX_TOP_LOGPROBS = 40

MAX_IMAGES = 8

VISION_CACHED_MODEL_TYPES = frozenset({"qwen3_5"})

VISION_CACHE_ENTRIES = 16


def _load_items_forward() -> Any:
    try:
        from . import items_forward

        return items_forward
    except ImportError:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "items_forward.py")
        spec = importlib.util.spec_from_file_location("crucible_items_forward", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


ITEMS = _load_items_forward()


class Refusal(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass
class Row:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    logprobs: list[dict[str, Any]] | None = None
    reasoning: str | None = None


def opens_thinking(prompt: str) -> bool:
    """Whether the rendered prompt leaves the model inside a thinking block."""
    return prompt.rfind(THINK_START) > prompt.rfind(THINK_END)


def split_thinking(
    tokens: list[int], start: int, end: int, thinking: bool
) -> tuple[list[int], list[int]]:
    """The generated tokens as (thinking, answer), `thinking` the state they start in."""
    thought: list[int] = []
    said: list[int] = []
    for token in tokens:
        if not thinking and token == start:
            thinking = True
        elif thinking and token == end:
            thinking = False
        else:
            (thought if thinking else said).append(token)
    return thought, said


@dataclass
class Job:
    image: Any
    prompt: str
    max_tokens: int
    grid: tuple[int, ...]
    done: threading.Event = field(default_factory=threading.Event)
    row: Row | None = None
    error: Exception | None = None
    # The answer's text as it is written, then None; no queue for a page answered whole.
    pieces: queue.SimpleQueue[str | None] | None = None
    # Set when the caller hung up: the page leaves its batch at the next step.
    gone: bool = False

    def finish(self, row: Row | None, error: Exception | None = None) -> None:
        self.row, self.error = row, error
        self.done.set()
        if self.pieces is not None:
            self.pieces.put(None)


@dataclass
class Asked:
    messages: list[dict[str, Any]]
    images: list[Any]
    image_key: str | None
    max_tokens: int
    top_logprobs: int | None
    template_kwargs: dict[str, Any]
    done: threading.Event = field(default_factory=threading.Event)
    row: Row | None = None
    error: Exception | None = None


@dataclass
class ItemsJob:
    ask: Any
    images: list[Any]
    image_key: str | None
    done: threading.Event = field(default_factory=threading.Event)
    row: dict[str, Any] | None = None
    error: Exception | None = None


def logits_in_float32(_tokens: Any, logits: Any) -> Any:
    import mlx.core as mx

    return logits.astype(mx.float32)


def token_entry(text: str, logprob: float) -> dict[str, Any]:
    return {"token": text, "logprob": float(logprob), "bytes": list(text.encode("utf-8"))}


DOTS_MODEL_TYPE = "dots_ocr"


def model_type_of(model_dir: str) -> str | None:
    try:
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as handle:
            return json.load(handle).get("model_type")
    except (OSError, ValueError):
        return None


def let_dots_load_without_torch(model_dir: str) -> bool:
    # This env has no torch, and there `transformers.AutoImageProcessor` is a placeholder
    # that raises. mlx-vlm 0.7.1's own dots processor imports that name, swallows the
    # error and falls back to the processor in the weights folder; dots.mocr's asks for
    # a video processor, which needs torch, so the load failed. The working class is in
    # the module below. Checked on the Mac Studio 2026-12-22 (transformers 5.17.0): the
    # same prompt, ids and pixels as the folder's processor gives without its video part.
    if model_type_of(model_dir) != DOTS_MODEL_TYPE:
        return False
    import transformers
    from transformers.models.auto.image_processing_auto import AutoImageProcessor
    from transformers.utils import is_torch_available

    if is_torch_available():
        return False
    transformers.AutoImageProcessor = AutoImageProcessor
    return True


# The Mac draws its screen with the GPU this server computes on, and drawing waits for
# every piece of compute already queued. dots queued a page's whole picture step at once,
# so the screen froze for 11.7 s a page (M1 Ultra, 2026-12-22, a 1400x2128 page). Evaluating
# the same arithmetic in pieces leaves a gap after each. A piece is this many patch pairs
# (about 40 ms in float16), this many rows of the feed-forward, or one text layer over the
# prompt.
SCREEN_ATTENTION_PAIRS = 64_000_000

# What MLX may keep of freed memory for reuse. Unlimited, it kept about 2.4 GB for every new
# page size. At 1 GB the picture step takes as long as before.
SPARE_MEMORY_BYTES = 1_000_000_000
SCREEN_FEED_ROWS = 8192
# Between a prompt's layers a bare gap was not always enough: drawing still missed them.
SCREEN_PAUSE_S = 0.002


def use_float16(model: Any) -> None:
    """dots in float16, which has more digits than bfloat16 and less range. The M1 and M2
    have no bfloat16 arithmetic of their own: on the M1 Ultra a full page's picture step
    took 32 s in bfloat16 and 23 s in float16. In bfloat16 the text half also lost lines
    beside damaged print when pages were read together; in float16 it wrote float32's
    words (2026-12-25). `_embed` checks the picture's range held."""
    import mlx.core as mx

    model.set_dtype(mx.float16, lambda kind: kind == mx.bfloat16)
    mx.eval(model.parameters())


def leave_the_screen_room(model: Any) -> None:
    import mlx.core as mx
    from mlx_vlm.models.dots_ocr import vision

    # An image's rotary angles are the same in all 42 blocks: their cos and sin are worked
    # out for the first and kept for the rest.
    turn: dict[str, Any] = {"angles": None}

    def rotated(tensor: Any, angles: Any) -> Any:
        if turn["angles"] is not angles:
            turn["cos"], turn["sin"] = (
                mx.expand_dims(mx.tile(mx.expand_dims(wave(angles), axis=1), (1, 1, 2)), axis=0)
                for wave in (mx.cos, mx.sin)
            )
            turn["angles"] = angles
        out = (tensor * turn["cos"]) + (vision.rotate_half(tensor) * turn["sin"])
        return out.astype(tensor.dtype)

    def attention(self: Any, hidden_states: Any, cu_seqlens: Any, rotary_pos_emb: Any) -> Any:
        count = hidden_states.shape[0]
        qkv = self.qkv(hidden_states).reshape(count, 3, self.num_heads, -1)
        q, k, v = mx.split(qkv.transpose(1, 0, 2, 3), 3)
        q = rotated(mx.expand_dims(q, 0), rotary_pos_emb)[0]
        k = rotated(mx.expand_dims(k, 0), rotary_pos_emb)[0]
        q, k, v = (x.transpose(0, 2, 1, 3) for x in (q, k, v))
        mx.eval(q, k, v)
        cuts = cu_seqlens[1:-1].tolist()
        outputs = []
        for one_q, one_k, one_v in zip(*(mx.split(x, cuts, axis=2) for x in (q, k, v))):
            step = max(1, SCREEN_ATTENTION_PAIRS // one_k.shape[2])
            for start in range(0, one_q.shape[2], step):
                piece = mx.fast.scaled_dot_product_attention(
                    one_q[:, :, start : start + step], one_k, one_v, scale=self.scale
                )
                mx.eval(piece)
                outputs.append(piece)
        joined = mx.concatenate(outputs, axis=2)
        return self.proj(joined.transpose(0, 2, 1, 3).reshape(count, -1))

    whole_feed = vision.DotsSwiGLUFFN.__call__

    def feed(self: Any, x: Any) -> Any:
        pieces = []
        for start in range(0, x.shape[0], SCREEN_FEED_ROWS):
            pieces.append(whole_feed(self, x[start : start + SCREEN_FEED_ROWS]))
            mx.eval(pieces[-1])
        return mx.concatenate(pieces, axis=0)

    vision.VisionAttention.__call__ = attention
    vision.DotsSwiGLUFFN.__call__ = feed

    layer_type = type(model.language_model.model.layers[0])
    whole_layer = layer_type.__call__

    def layer(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
        out = whole_layer(self, x, *args, **kwargs)
        if x.shape[1] > 1:
            mx.eval(out)
            time.sleep(SCREEN_PAUSE_S)
        return out

    layer_type.__call__ = layer


def hide_the_padding(model: Any) -> None:
    """Rows of different lengths share a batch by padding the short ones on the left, and
    a mask must hide the padding. mlx-vlm 0.7.1's text model for dots hands its whole list
    of caches to `create_attention_mask`, which looks for `make_mask` on the list, finds
    none and masks nothing: a short row read its padding, and ran to the ceiling (2eeb1444).
    A row alone has no padding, so it needs no mask."""
    text_type = type(model.language_model.model)
    whole = text_type.__call__

    def masked(
        self: Any, inputs: Any, inputs_embeds: Any = None, mask: Any = None, cache: Any = None
    ) -> Any:
        given = inputs if inputs_embeds is None else inputs_embeds
        if mask is None and cache and given.shape[0] > 1 and hasattr(cache[0], "make_mask"):
            mask = cache[0].make_mask(given.shape[1])
        return whole(self, inputs, inputs_embeds, mask, cache)

    text_type.__call__ = masked


def leave_no_copies() -> None:
    """mlx-vlm 0.7.1 settles a batch before a page joins or leaves it with a function that
    refers to itself, so a full copy of every open page's keys and values outlived each
    call until Python next looked for cycles: 12 pages passed 20 GB, and need 12
    (2026-12-25). This one does the same and keeps nothing."""
    import mlx.core as mx
    from mlx_vlm.generate import ar

    def settle(self: Any) -> None:
        pending = (
            self._current_tokens, self._current_lps, self._next_tokens, self._next_lps,
            self._next_top_idx, self._next_top_lp, self._rope_deltas,
        )
        mx.eval(
            [value for value in pending if value is not None],
            [cache.state for cache in self.prompt_cache if hasattr(cache, "state")],
        )

    ar.GenerationBatch._eval_pending_state = settle
    mx.set_cache_limit(SPARE_MEMORY_BYTES)


@dataclass(eq=False)
class _Reading:
    job: Job
    prompt_tokens: int
    detokenizer: Any
    started: float
    image_s: float
    tokens: int = 0
    sent: int = 0

    def add(self, token: int) -> None:
        self.tokens += 1
        self.detokenizer.add_token(token)
        self._send()

    def _send(self) -> None:
        if self.job.pieces is None:
            return
        text = self.detokenizer.text
        if len(text) > self.sent and not text.endswith("\ufffd"):
            self.job.pieces.put(text[self.sent :])
            self.sent = len(text)

    def row(self, finish_reason: str) -> Row:
        self.detokenizer.finalize()
        text = self.detokenizer.text
        if self.job.pieces is not None and len(text) > self.sent:
            self.job.pieces.put(text[self.sent :])
            self.sent = len(text)
        return Row(
            text=text,
            finish_reason=finish_reason,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.tokens,
        )


class PageRun:
    """One batch of pages being read. Each page is answered the moment it is done. With
    dots a page of any size may join while others are being written (`joins`); another
    model takes pages of one grid, all before the first step."""

    def __init__(self, reader: Reader, width: int) -> None:
        self.joins = reader.shares_the_screen
        self._reader = reader
        self._width = width
        self._generator: Any = None
        self._waiting: list[tuple[_Reading, Any, Any, dict[str, Any]]] = []
        self._live: dict[int, _Reading] = {}

    def __len__(self) -> int:
        return len(self._live) + len(self._waiting)

    def takes(self, job: Job) -> bool:
        if len(self) >= self._width:
            return False
        if self.joins:
            return True
        return self._generator is None and all(
            entry[0].job.grid == job.grid for entry in self._waiting
        )

    def add(self, job: Job) -> None:
        import mlx.core as mx

        started = time.monotonic()
        try:
            input_ids, embedding, kwargs = self._reader._embed(job)
        finally:
            # MLX keeps what a picture step used, and pages of other sizes cannot reuse it:
            # twelve pictures in a row would each leave their own.
            mx.clear_cache()
        detokenizer = copy.copy(self._reader.processor.detokenizer)
        detokenizer.reset()
        reading = _Reading(
            job=job,
            prompt_tokens=int(input_ids.shape[1]),
            detokenizer=detokenizer,
            started=started,
            image_s=time.monotonic() - started,
        )
        self._waiting.append((reading, input_ids, embedding, kwargs))
        if self.joins:
            self._insert()

    def _insert(self) -> None:
        from mlx_vlm.generate import ar

        if self._generator is None:
            _reading, input_ids, embedding, kwargs = self._waiting[0]
            n = len(self._waiting)
            self._generator = ar.BatchGenerator(
                self._reader.model.language_model,
                self._reader.processor,
                prefill_batch_size=1 if self.joins else n,
                completion_batch_size=self._width if self.joins else n,
                compute_logprobs=False,
                max_tokens=max(entry[0].job.max_tokens for entry in self._waiting),
                greedy_sampling=True,
                prefill_step_size=self._reader._prefill_step(input_ids, embedding, kwargs),
            )
        while self._waiting:
            reading, input_ids, _embedding, kwargs = self._waiting[0]
            (uid,) = self._generator.insert(
                input_ids.tolist(),
                [reading.job.max_tokens],
                prompt_kwargs=ar._split_prompt_kwargs_per_row(kwargs, 1),
            )
            self._live[uid] = reading
            del self._waiting[0]

    def step(self) -> list[tuple[_Reading, Row]]:
        self._insert()
        for uid in [uid for uid, reading in self._live.items() if reading.job.gone]:
            # A page still in its prompt step cannot be taken out yet: the next step tries.
            if self._generator.remove(uid):
                del self._live[uid]
        if not self._live:
            return []
        _prompt_stats, responses = self._generator.next()
        if self._reader.shares_the_screen:
            import mlx.core as mx

            mx.synchronize()
        finished: list[tuple[_Reading, Row]] = []
        for response in responses:
            reading = self._live[response.uid]
            if response.finish_reason != "stop":
                reading.add(response.token)
            if response.finish_reason is not None:
                finished.append((reading, reading.row(response.finish_reason)))
        done = [reading for reading, _row in finished]
        self._live = {uid: r for uid, r in self._live.items() if r not in done}
        return finished

    def jobs(self) -> list[Job]:
        return [entry[0].job for entry in self._waiting] + [r.job for r in self._live.values()]

    def close(self) -> None:
        import mlx.core as mx

        if self._generator is not None:
            self._generator.close()
            self._generator = None
        mx.clear_cache()


class Reader:
    def __init__(self, model_dir: str) -> None:
        import mlx_vlm

        self._mlx_vlm = mlx_vlm
        self._check_upstream()
        let_dots_load_without_torch(model_dir)
        self.model, self.processor = mlx_vlm.load(model_dir)
        self.shares_the_screen = model_type_of(model_dir) == DOTS_MODEL_TYPE
        if self.shares_the_screen:
            use_float16(self.model)
            leave_the_screen_room(self.model)
            hide_the_padding(self.model)
            leave_no_copies()
        self._vision_features: Any = None

    def grid_of(self, image: Any) -> tuple[int, ...]:
        out = self.processor.image_processor(images=[image], return_tensors="np")
        grid = out["image_grid_thw"]
        first = grid[0] if hasattr(grid, "__getitem__") else grid
        return tuple(int(v) for v in (first.tolist() if hasattr(first, "tolist") else first))

    def _check_upstream(self) -> None:
        from mlx_vlm.generate import ar

        missing = [
            name
            for name in (
                "BatchGenerator",
                "_split_prompt_kwargs_per_row",
                "_chunked_prefill_enabled",
                "DEFAULT_PREFILL_STEP_SIZE",
            )
            if not hasattr(ar, name)
        ]
        if missing:
            raise RuntimeError(
                f"mlx-vlm {getattr(self._mlx_vlm, '__version__', '?')} does not "
                f"have {missing} in mlx_vlm.generate.ar; this reader was written "
                "against the version envs/llm/mlx-darwin.txt pins and will not "
                "guess at another one"
            )

    def _embed(self, job: Job) -> tuple[Any, Any, dict[str, Any]]:
        from mlx_vlm.prompt_utils import apply_chat_template

        formatted = apply_chat_template(
            self.processor, self.model.config, job.prompt, num_images=1
        )
        embedded = self._embedded([job.image], formatted, {})
        if self.shares_the_screen:
            import mlx.core as mx

            if not mx.isfinite(embedded[1].inputs_embeds).all().item():
                raise RuntimeError("the page's picture step overflowed float16")
        return embedded

    def _embedded(
        self, images: list[Any], formatted: Any, vision: dict[str, Any]
    ) -> tuple[Any, Any, dict[str, Any]]:
        import mlx.core as mx
        from mlx_vlm.utils import prepare_inputs, should_add_special_tokens

        model, processor = self.model, self.processor
        inputs = prepare_inputs(
            processor,
            images=images or None,
            audio=None,
            prompts=[formatted],
            image_token_index=getattr(model.config, "image_token_index", None),
            resize_shape=None,
            add_special_tokens=should_add_special_tokens(
                model.config.model_type, processor
            ),
            pad_to_uniform_size=False,
        )
        input_ids = inputs["input_ids"]
        data_kwargs = {
            k: v
            for k, v in inputs.items()
            if k not in ("input_ids", "pixel_values", "attention_mask")
        }
        embedding = model.get_input_embeddings(
            input_ids,
            inputs.get("pixel_values"),
            mask=inputs.get("attention_mask"),
            **data_kwargs,
            **vision,
        )
        mx.eval(embedding.inputs_embeds)
        gen_kwargs = {
            **data_kwargs,
            **{k: v for k, v in embedding.to_dict().items() if v is not None},
        }
        return input_ids, embedding, gen_kwargs

    def _prefill_step(
        self, first_ids: Any, first_embedding: Any, first_kwargs: dict[str, Any]
    ) -> int | None:
        from mlx_vlm.generate import ar

        model = self.model
        step = ar.DEFAULT_PREFILL_STEP_SIZE
        if hasattr(ar, "_default_prefill_step_size_for_offload"):
            step = ar._default_prefill_step_size_for_offload(
                model, step, None, ar.DEFAULT_PREFILL_STEP_SIZE
            )
        if step is not None and not ar._chunked_prefill_enabled(
            model,
            input_ids=first_ids,
            inputs_embeds=first_embedding.inputs_embeds,
            draft_model=None,
            draft_kind=None,
            prefill_kwargs=dict(first_kwargs),
        ):
            step = None
        return step

    def pages(self, width: int) -> PageRun:
        return PageRun(self, width)

    def items(self, job: ItemsJob) -> dict[str, Any]:
        import mlx.core as mx

        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        prepared: list[dict[str, Any]] = []

        def tokenize(messages: list[dict[str, Any]], reply: bool = False) -> list[int]:
            inputs = self._prepared(messages, job, reply)
            prepared.append(inputs)
            return inputs["input_ids"][0].tolist()

        if isinstance(job.ask, ITEMS.LikelihoodAsk):
            split = ITEMS.likelihood_prompts(
                job.ask, tokenize, lambda messages: tokenize(messages, True)
            )
            shared_pass, item_pass, head = self._row_passes(split.shared, split.suffixes, prepared[0], job)
            document = ITEMS.likelihood_document(
                split,
                ITEMS.read_likelihood(
                    split, shared_pass, item_pass,
                    lambda hidden, targets: ITEMS.token_logprobs(head, hidden, targets),
                ),
                ITEMS.row_read_tokens(split),
            )
            mx.clear_cache()
            return document
        document = ITEMS.answer_items(
            job.ask,
            tokenize,
            lambda split: self._item_rows(split, prepared[0], job),
            lambda token: tokenizer.decode([token]),
        )
        mx.clear_cache()
        return document

    def _prepared(
        self, messages: list[dict[str, Any]], job: ItemsJob, reply: bool = False
    ) -> dict[str, Any]:
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import prepare_inputs, should_add_special_tokens

        model, processor = self.model, self.processor
        # A reply is the candidate rendered as the open assistant message
        # (`continue_final_message`, which mlx-vlm passes through to the
        # tokenizer's template), so its prompt ends on the candidate.
        opened = {"continue_final_message": True} if reply else {}
        formatted = apply_chat_template(
            processor, model.config, messages, add_generation_prompt=not reply,
            num_images=len(job.images), **opened, **job.ask.template_kwargs,
        )
        return prepare_inputs(
            processor,
            images=job.images or None,
            audio=None,
            prompts=[formatted],
            image_token_index=getattr(model.config, "image_token_index", None),
            resize_shape=None,
            add_special_tokens=should_add_special_tokens(model.config.model_type, processor),
            pad_to_uniform_size=False,
        )

    def _item_rows(self, split: Any, inputs: dict[str, Any], job: ItemsJob) -> list[list[tuple[int, float]]]:
        shared_pass, item_pass, head = self._row_passes(split.shared, split.suffixes, inputs, job)
        return ITEMS.read_items(split, shared_pass, item_pass, head, job.ask.top_logprobs)

    def _row_passes(
        self, shared_tokens: list[int], suffixes: list[list[int]], inputs: dict[str, Any], job: ItemsJob
    ) -> tuple[Callable[[], list[Any]], Callable[[list[Any], list[int]], Any], Callable[[Any], Any]]:
        import mlx.core as mx
        from mlx_vlm.models.cache import make_prompt_cache

        model = self.model
        language = model.language_model
        inner, head = ITEMS.text_parts(model)
        extra = {
            k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")
        }
        whole = mx.array([shared_tokens + max(suffixes, key=len)])
        embedding = model.get_input_embeddings(
            whole, inputs.get("pixel_values"), **extra, **self._vision(job)
        )
        embeds = embedding.inputs_embeds
        positions = getattr(embedding, "position_ids", None)
        shared = len(shared_tokens)

        def forward(ids: Any, embedded: Any, placed: Any, cache: list[Any]) -> Any:
            kwargs: dict[str, Any] = {"inputs_embeds": embedded, "cache": cache}
            if placed is not None:
                kwargs["position_ids"] = placed
            return inner(ids, **kwargs)

        def shared_pass() -> list[Any]:
            cache = make_prompt_cache(language)
            for start in range(0, shared, ITEMS.CHUNK_TOKENS):
                end = min(shared, start + ITEMS.CHUNK_TOKENS)
                placed = None if positions is None else positions[..., start:end]
                forward(whole[:, start:end], embeds[:, start:end], placed, cache)
                mx.eval([entry.state for entry in cache])
            return cache

        def item_pass(cache: list[Any], suffix: list[int]) -> Any:
            ids = mx.array([suffix])
            own = ITEMS.copied(make_prompt_cache(language), cache)
            placed = None if positions is None else positions[..., shared:shared + len(suffix)]
            return forward(ids, inner.embed_tokens(ids), placed, own)

        return shared_pass, item_pass, head

    def _vision(self, job: Asked | ItemsJob) -> dict[str, Any]:
        if job.image_key is None or self.model.config.model_type not in VISION_CACHED_MODEL_TYPES:
            return {}
        if self._vision_features is None:
            from mlx_vlm.vision_cache import VisionFeatureCache

            self._vision_features = VisionFeatureCache(max_size=VISION_CACHE_ENTRIES)
        return {"vision_cache": self._vision_features, "_image_key": job.image_key}

    def answer(self, job: Asked) -> Row:
        import mlx.core as mx
        from mlx_vlm.generate import ar
        from mlx_vlm.prompt_utils import apply_chat_template

        model, processor = self.model, self.processor
        formatted = apply_chat_template(
            processor,
            model.config,
            job.messages,
            num_images=len(job.images),
            **job.template_kwargs,
        )
        input_ids, embedding, gen_kwargs = self._embedded(
            job.images, formatted, self._vision(job)
        )
        thinking = opens_thinking(formatted)
        reading = job.top_logprobs is not None
        generator = ar.BatchGenerator(
            model.language_model,
            processor,
            prefill_batch_size=1,
            completion_batch_size=1,
            compute_logprobs=reading,
            top_logprobs_k=job.top_logprobs or 0,
            max_tokens=job.max_tokens,
            greedy_sampling=True,
            prefill_step_size=self._prefill_step(input_ids, embedding, gen_kwargs),
        )
        try:
            (uid,) = generator.insert(
                input_ids.tolist(),
                [job.max_tokens],
                prompt_kwargs=ar._split_prompt_kwargs_per_row(gen_kwargs, 1),
                logits_processors=[[logits_in_float32]] if reading else None,
            )
            steps: list[Any] = []
            while generator.has_work:
                _prompt_stats, responses = generator.next()
                steps.extend(response for response in responses if response.uid == uid)
        finally:
            generator.close()
        row = self._row_of(steps, int(input_ids.shape[1]), reading, thinking)
        mx.clear_cache()
        return row

    def _think_tags(self) -> tuple[int, int] | None:
        """The ids of <think> and </think>, when the tokenizer has both (read once)."""
        if not hasattr(self, "_tags"):
            tokenizer = getattr(self.processor, "tokenizer", self.processor)
            vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
            start, end = vocab.get(THINK_START), vocab.get(THINK_END)
            self._tags = (start, end) if isinstance(start, int) and isinstance(end, int) else None
        return self._tags

    def _decoded(self, tokens: list[int]) -> str:
        detokenizer = self.processor.detokenizer
        detokenizer.reset()
        for token in tokens:
            detokenizer.add_token(token)
        detokenizer.finalize()
        return detokenizer.text

    def _row_of(self, steps: list[Any], prompt_tokens: int, reading: bool, thinking: bool) -> Row:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        spoken = [step.token for step in steps if step.finish_reason != "stop"]
        tags = self._think_tags()
        if tags is None:
            thought, said = [], spoken
        else:
            thought, said = split_thinking(spoken, tags[0], tags[1], thinking)
        reasoning = self._decoded(thought) if thought else ""
        return Row(
            text=self._decoded(said),
            finish_reason=steps[-1].finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(spoken),
            logprobs=[self._step_entry(tokenizer, step) for step in steps] if reading else None,
            reasoning=reasoning or None,
        )

    @staticmethod
    def _step_entry(tokenizer: Any, step: Any) -> dict[str, Any]:
        entry = token_entry(tokenizer.decode([step.token]), step.token_logprob)
        entry["top_logprobs"] = [
            token_entry(tokenizer.decode([token]), logprob)
            for token, logprob in (step.top_logprobs or [])
        ]
        return entry


class Batcher:
    def __init__(self, reader: Reader, width: int, log: Callable[[str], None]) -> None:
        if width < 1:
            raise ValueError(f"--width must be at least 1, not {width}")
        self._reader = reader
        self._width = width
        self._log = log
        self._waiting: list[Job] = []
        self._lock = threading.Condition()
        self._thread = threading.Thread(target=self._run, name="reader", daemon=True)
        self._thread.start()

    def submit(self, job: Job) -> None:
        with self._lock:
            self._waiting.append(job)
            self._lock.notify()

    def key_of(self, image: Any) -> tuple[int, ...]:
        return self._reader.grid_of(image)

    def _take(self) -> Any:
        with self._lock:
            while not self._waiting:
                self._lock.wait()
            return self._waiting.pop(0)

    def _next_page(self, run: PageRun) -> Job | None:
        """The page at the head of the line, if this batch can take it. Anything else at
        the head waits for the batch to end, and what is behind it waits too."""
        with self._lock:
            while self._waiting:
                first = self._waiting[0]
                if not isinstance(first, Job) or not (first.gone or run.takes(first)):
                    return None
                self._waiting.pop(0)
                if not first.gone:
                    return first
            return None

    def _run(self) -> None:
        while True:
            job = self._take()
            if isinstance(job, Job):
                self._read_pages(job)
                continue
            started = time.monotonic()
            try:
                row = self._read(job)
            except Exception as exc:
                self._log(f"failed: {exc!r}")
                job.error = exc
                job.done.set()
                continue
            elapsed = time.monotonic() - started
            job.row = row
            job.done.set()
            try:
                self._log(self._describe(job, row, elapsed))
            except Exception as exc:
                self._log(f"done in {elapsed:.1f}s (describing it failed: {exc!r})")

    def _read_pages(self, first: Job) -> None:
        run = self._reader.pages(self._width)
        try:
            job: Job | None = None if first.gone else first
            while True:
                while job is not None:
                    try:
                        run.add(job)
                    except Exception as exc:
                        self._log(f"page at grid {self._grid(job)} failed: {exc!r}")
                        job.finish(None, exc)
                    job = self._next_page(run)
                if not len(run):
                    return
                beside = len(run)
                for reading, row in run.step():
                    reading.job.finish(row)
                    self._log(
                        f"page at grid {self._grid(reading.job)} "
                        f"({reading.job.image.width}x{reading.job.image.height}): "
                        f"{time.monotonic() - reading.started:.1f}s, image {reading.image_s:.1f}s, "
                        f"prompt {row.prompt_tokens} tokens, wrote {row.completion_tokens}, "
                        f"finish={row.finish_reason}, {beside} in the batch"
                    )
                job = self._next_page(run)
        except Exception as exc:
            left = [job for job in run.jobs() if not job.done.is_set()]
            self._log(f"batch of {len(left)} failed: {exc!r}")
            for job in left:
                job.finish(None, exc)
        finally:
            try:
                run.close()
            except Exception as exc:
                self._log(f"closing a batch failed: {exc!r}")

    @staticmethod
    def _grid(job: Job) -> str:
        return "x".join(str(v) for v in job.grid)

    def _read(self, job: Any) -> Any:
        if isinstance(job, ItemsJob):
            return self._reader.items(job)
        return self._reader.answer(job)

    @staticmethod
    def _describe(job: Any, row: Any, elapsed: float) -> str:
        if isinstance(job, ItemsJob):
            if "groups" in row:
                candidates = sum(len(group["candidates"]) for group in row["groups"])
                return (
                    f"likelihood pass with {len(job.images)} image(s): {elapsed:.2f}s, "
                    f"{row['shared_tokens']} shared tokens, {candidates} candidates"
                )
            return (
                f"items pass with {len(job.images)} image(s): {elapsed:.2f}s, "
                f"{row['shared_tokens']} shared tokens, {len(row['slots'])} items"
            )
        return (
            f"question with {len(job.images)} image(s): {elapsed:.2f}s, "
            f"prompt {row.prompt_tokens} tokens, top_logprobs "
            f"{job.top_logprobs}, finish={row.finish_reason}"
        )


def decode_image(uri: str) -> Any:
    from PIL import Image

    if not uri.startswith(DATA_URI_PREFIX):
        raise Refusal(
            400,
            "not_a_data_uri",
            "image_url.url must be a data:image/...;base64, URI; this reader "
            "fetches nothing",
        )
    comma = uri.find(",")
    if comma < 0 or not uri[:comma].endswith(";base64"):
        raise Refusal(400, "not_a_data_uri", "image_url.url is not base64 data")
    try:
        raw = base64.b64decode(uri[comma + 1 :], validate=True)
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (binascii.Error, ValueError, OSError) as exc:
        raise Refusal(400, "bad_image", f"the image would not decode: {exc}") from exc
    return image.convert("RGB")


def parse_request(body: dict[str, Any], served: str) -> tuple[Any, str, int]:
    unknown = sorted(set(body) - PAGE_FIELDS)
    if unknown:
        raise Refusal(
            400,
            "unknown_field",
            f"this page reader does not understand {unknown}; it reads "
            f"{sorted(PAGE_FIELDS)}",
        )
    if body.get("model") != served:
        raise Refusal(
            404, "model_not_found", f"{body.get('model')!r} is not loaded; {served!r} is"
        )
    temperature = body.get("temperature")
    if temperature != 0:
        raise Refusal(
            400,
            "not_greedy",
            f"temperature must be 0 and was {temperature!r}: this reader decodes "
            "greedily, which is what crucible/pages.py publishes",
        )
    if body.get("top_p", 1) != 1:
        raise Refusal(400, "not_greedy", f"top_p must be 1 and was {body['top_p']!r}")
    if body.get("n", 1) != 1:
        raise Refusal(400, "one_choice", f"n must be 1 and was {body['n']!r}")
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise Refusal(
            400, "max_tokens_required", f"max_tokens must be a positive int, not {max_tokens!r}"
        )
    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) != 1:
        raise Refusal(
            400, "one_user_turn", "a page request is exactly one user message"
        )
    turn = messages[0]
    if not isinstance(turn, dict) or turn.get("role") != "user":
        raise Refusal(400, "one_user_turn", "the one message must have role 'user'")
    parts = turn.get("content")
    if not isinstance(parts, list):
        raise Refusal(
            400, "content_parts", "content must be a list of parts: one image_url and one text"
        )
    images = [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
    texts = [p for p in parts if isinstance(p, dict) and p.get("type") == "text"]
    if len(images) != 1 or len(texts) != 1 or len(parts) != 2:
        raise Refusal(
            400,
            "content_parts",
            f"a page request carries exactly one image_url part and one text "
            f"part; this one has {len(images)} and {len(texts)} of {len(parts)}",
        )
    url = (images[0].get("image_url") or {}).get("url")
    if not isinstance(url, str):
        raise Refusal(400, "not_a_data_uri", "image_url.url is missing")
    prompt = texts[0].get("text")
    if not isinstance(prompt, str) or not prompt:
        raise Refusal(400, "empty_prompt", "the text part is empty")
    return decode_image(url), prompt, max_tokens


def is_page_request(body: dict[str, Any]) -> bool:
    if QUESTION_ONLY_FIELDS & set(body):
        return False
    messages = body.get("messages")
    if not isinstance(messages, list):
        return True
    if len(messages) != 1 or not isinstance(messages[0], dict):
        return False
    parts = messages[0].get("content")
    return messages[0].get("role") == "user" and isinstance(parts, list) and any(
        isinstance(part, dict) and part.get("type") == "image_url" for part in parts
    )


def _check_sampling(body: dict[str, Any], served: str) -> int:
    if body.get("model") != served:
        raise Refusal(
            404, "model_not_found", f"{body.get('model')!r} is not loaded; {served!r} is"
        )
    if body.get("stream") is True:
        raise Refusal(400, "no_streaming", "a question is answered whole, never streamed")
    if body.get("temperature") != 0:
        raise Refusal(
            400,
            "not_greedy",
            f"temperature must be 0 and was {body.get('temperature')!r}: this server "
            "decodes greedily, which is what crucible/decide.py sends",
        )
    if body.get("top_p", 1) != 1:
        raise Refusal(400, "not_greedy", f"top_p must be 1 and was {body['top_p']!r}")
    if body.get("n", 1) != 1:
        raise Refusal(400, "one_choice", f"n must be 1 and was {body['n']!r}")
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise Refusal(
            400, "max_tokens_required", f"max_tokens must be a positive int, not {max_tokens!r}"
        )
    return max_tokens


def _top_logprobs(body: dict[str, Any]) -> int | None:
    wanted = body.get("logprobs", False)
    if not isinstance(wanted, bool):
        raise Refusal(400, "bad_logprobs", f"logprobs must be true or false, not {wanted!r}")
    top = body.get("top_logprobs")
    if not wanted:
        if top is not None:
            raise Refusal(
                400,
                "top_logprobs_without_logprobs",
                "top_logprobs was sent without logprobs: true; send both",
            )
        return None
    if top is None:
        return 0
    if not isinstance(top, int) or isinstance(top, bool) or top < 0:
        raise Refusal(400, "bad_top_logprobs", f"top_logprobs must be an int >= 0, not {top!r}")
    if top > MAX_TOP_LOGPROBS:
        raise Refusal(
            400,
            "too_many_top_logprobs",
            f"top_logprobs is {top} and this server returns at most "
            f"{MAX_TOP_LOGPROBS} (MAX_TOP_LOGPROBS in crucible/engines/mlx_vlm_serve.py, "
            f"the max_logprobs MlxVlmEngine states); ask for {MAX_TOP_LOGPROBS} or fewer",
        )
    return top


def _template_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise Refusal(400, "bad_template_kwargs", "chat_template_kwargs must be an object")
    unknown = sorted(set(kwargs) - TEMPLATE_KWARGS)
    if unknown:
        raise Refusal(
            400,
            "unknown_template_kwarg",
            f"chat_template_kwargs carries {unknown}; this server passes only "
            f"{sorted(TEMPLATE_KWARGS)} to the chat template",
        )
    return dict(kwargs)


def _turn_images(turn: dict[str, Any], index: int) -> list[str]:
    parts = turn.get("content")
    if isinstance(parts, str):
        return []
    if not isinstance(parts, list):
        raise Refusal(
            400, "content_parts", f"messages[{index}].content must be a string or a list of parts"
        )
    urls: list[str] = []
    for part in parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "image_url":
            urls.append(_part_url(part, index))
        elif kind != "text" or not isinstance(part.get("text"), str):
            raise Refusal(
                400,
                "content_parts",
                f"messages[{index}] carries a part that is neither text nor image_url: {kind!r}",
            )
    if urls and turn["role"] != "user":
        raise Refusal(400, "content_parts", f"messages[{index}] is {turn['role']!r}; only a user turn carries images")
    return urls


def _part_url(part: dict[str, Any], index: int) -> str:
    url = (part.get("image_url") or {}).get("url")
    if not isinstance(url, str):
        raise Refusal(400, "not_a_data_uri", f"messages[{index}]: image_url.url is missing")
    return url


def _image_urls(messages: Any) -> list[str]:
    if not isinstance(messages, list) or not messages:
        raise Refusal(400, "no_messages", "messages must be a non-empty list of turns")
    urls: list[str] = []
    for index, turn in enumerate(messages):
        if not isinstance(turn, dict) or turn.get("role") not in ROLES:
            raise Refusal(
                400, "bad_turn", f"messages[{index}] must be an object whose role is one of {sorted(ROLES)}"
            )
        urls += _turn_images(turn, index)
    if len(urls) > MAX_IMAGES:
        raise Refusal(
            400,
            "too_many_images",
            f"the question carries {len(urls)} images; this server reads at most {MAX_IMAGES}",
        )
    return urls


def parse_question(body: dict[str, Any], served: str) -> Asked:
    unknown = sorted(set(body) - QUESTION_FIELDS)
    if unknown:
        raise Refusal(
            400,
            "unknown_field",
            f"this server does not understand {unknown}; a question reads "
            f"{sorted(QUESTION_FIELDS)}",
        )
    max_tokens = _check_sampling(body, served)
    top_logprobs = _top_logprobs(body)
    template_kwargs = _template_kwargs(body)
    urls = _image_urls(body.get("messages"))
    images = [decode_image(url) for url in urls]
    return Asked(
        messages=body["messages"],
        images=images,
        image_key=hashlib.sha256("\n".join(urls).encode("utf-8")).hexdigest() if urls else None,
        max_tokens=max_tokens,
        top_logprobs=top_logprobs,
        template_kwargs=template_kwargs,
    )


def parse_items_job(body: dict[str, Any], served: str) -> ItemsJob:
    try:
        ask = ITEMS.parse_request(body, (served,))
    except ITEMS.ItemsRefusal as refusal:
        raise Refusal(refusal.status, refusal.code, str(refusal)) from None
    if isinstance(ask, ITEMS.EmbedAsk) or getattr(ask, "messages", None) is None:
        raise Refusal(
            400,
            "not_served_by_mlx_vlm",
            "this reader scores chat-form questions and candidates only; vectors and "
            "the prompt form are mlx-lm's (engines/mlx_vlm.py states what it serves)",
        )
    urls = _image_urls(ask.messages)
    return ItemsJob(
        ask=ask,
        images=[decode_image(url) for url in urls],
        image_key=hashlib.sha256("\n".join(urls).encode("utf-8")).hexdigest() if urls else None,
    )


def completion_document(served: str, row: Row) -> dict[str, Any]:
    choice: dict[str, Any] = {
        "index": 0,
        "message": {"role": "assistant", "content": row.text},
    }
    if row.reasoning:
        choice["message"]["reasoning"] = row.reasoning
    if row.logprobs is not None:
        choice["logprobs"] = {"content": row.logprobs}
    choice["finish_reason"] = row.finish_reason
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": served,
        "choices": [choice],
        "usage": {
            "prompt_tokens": row.prompt_tokens,
            "completion_tokens": row.completion_tokens,
            "total_tokens": row.prompt_tokens + row.completion_tokens,
        },
    }


def wants_usage(body: dict[str, Any]) -> bool:
    options = body.get("stream_options")
    return isinstance(options, dict) and options.get("include_usage") is True


class _Handler(BaseHTTPRequestHandler):
    served: str = ""
    batcher: Batcher | None = None
    log: Callable[[str], None] = lambda line: None

    def log_message(self, *_args: object) -> None:
        return

    def _send(self, status: int, document: dict[str, Any]) -> None:
        payload = json.dumps(document).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _refuse(self, refusal: Refusal) -> None:
        self._send(
            refusal.status,
            {"error": {"code": refusal.code, "message": str(refusal), "type": "invalid_request_error"}},
        )

    def do_GET(self) -> None:
        if self.path in ("/v1/models", "/models"):
            self._send(
                200, {"object": "list", "data": [{"id": self.served, "object": "model"}]}
            )
            return
        self._refuse(Refusal(404, "not_found", f"no route {self.path}"))

    def do_POST(self) -> None:
        if self.path not in ("/v1/chat/completions", "/chat/completions", ITEMS.ITEMS_PATH):
            self._refuse(Refusal(404, "not_found", f"no route {self.path}"))
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise Refusal(400, "bad_json", "the body is not a JSON object")
        except (ValueError, UnicodeDecodeError) as exc:
            self._refuse(Refusal(400, "bad_json", f"the body is not JSON: {exc}"))
            return
        except Refusal as refusal:
            self._refuse(refusal)
            return
        if self.path == ITEMS.ITEMS_PATH:
            self._read_items(body)
        elif is_page_request(body):
            self._read_page(body)
        else:
            self._answer_question(body)

    def _answer_question(self, body: dict[str, Any]) -> None:
        try:
            asked = parse_question(body, self.served)
        except Refusal as refusal:
            self._refuse(refusal)
            return
        assert self.batcher is not None
        self.batcher.submit(asked)
        self._reply(asked)

    def _read_items(self, body: dict[str, Any]) -> None:
        try:
            job = parse_items_job(body, self.served)
        except Refusal as refusal:
            self._refuse(refusal)
            return
        assert self.batcher is not None
        self.batcher.submit(job)
        self._reply(job)

    def _read_page(self, body: dict[str, Any]) -> None:
        try:
            image, prompt, max_tokens = parse_request(body, self.served)
        except Refusal as refusal:
            self._refuse(refusal)
            return
        assert self.batcher is not None
        try:
            grid = self.batcher.key_of(image)
        except Exception as exc:
            self._send(
                500,
                {"error": {"code": "engine_error", "message": f"the processor could not grid this image: {exc!r}", "type": "server_error"}},
            )
            return
        streamed = body.get("stream") is True
        job = Job(
            image=image, prompt=prompt, max_tokens=max_tokens, grid=grid,
            pieces=queue.SimpleQueue() if streamed else None,
        )
        self.batcher.submit(job)
        if streamed:
            self._stream(job, wants_usage(body))
        else:
            self._reply(job)

    def _caller_left(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _stream(self, job: Job, usage: bool) -> None:
        """The page as OpenAI's chat chunks. A caller that hangs up frees the page's row."""
        ident, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())

        def send(document: dict[str, Any]) -> None:
            self.wfile.write(b"data: " + json.dumps(document).encode("utf-8") + b"\n\n")
            self.wfile.flush()

        def chunk(choices: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
            return {"id": ident, "object": "chat.completion.chunk", "created": created,
                    "model": self.served, "choices": choices, **extra}

        def delta(content: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return chunk([{"index": 0, "delta": content, "finish_reason": finish}])

        assert job.pieces is not None
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            send(delta({"role": "assistant", "content": ""}))
            while True:
                try:
                    piece = job.pieces.get(timeout=CALLER_CHECK_S)
                except queue.Empty:
                    if self._caller_left():
                        job.gone = True
                        return
                    continue
                if piece is None:
                    break
                send(delta({"content": piece}))
            if job.error is not None:
                send({"error": {"code": "engine_error", "message": repr(job.error), "type": "server_error"}})
                return
            assert job.row is not None
            send(delta({}, job.row.finish_reason))
            if usage:
                send(chunk([], usage=completion_document(self.served, job.row)["usage"]))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            job.gone = True

    def _reply(self, job: Job | Asked | ItemsJob) -> None:
        while not job.done.wait(CALLER_CHECK_S):
            if isinstance(job, Job) and self._caller_left():
                job.gone = True
                return
        if isinstance(job.error, ITEMS.ItemsRefusal):
            self._send(job.error.status, ITEMS.refusal_document(job.error))
            return
        if job.error is not None:
            self._send(
                500,
                {"error": {"code": "engine_error", "message": repr(job.error), "type": "server_error"}},
            )
            return
        assert job.row is not None
        if isinstance(job, ItemsJob):
            self._send(200, job.row)
            return
        self._send(200, completion_document(self.served, job.row))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Crucible's own mlx-vlm server for mlx-darwin, in process: dots.mocr "
            "pages, and the decision door's questions with their top logprobs."
        )
    )
    parser.add_argument("--model", required=True, help="the weights directory, reported verbatim")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument(
        "--width",
        required=True,
        type=int,
        help="rows per batch; the manifest states it, this file never defaults it",
    )
    args = parser.parse_args(argv)

    def log(line: str) -> None:
        sys.stderr.write(f"[mlx_vlm_serve] {line}\n")
        sys.stderr.flush()

    started = time.monotonic()
    reader = Reader(args.model)
    log(f"loaded {args.model} in {time.monotonic() - started:.1f}s; width {args.width}")
    batcher = Batcher(reader, args.width, log)

    _Handler.served = args.model
    _Handler.batcher = batcher
    _Handler.log = staticmethod(log)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    server.daemon_threads = True

    def on_term(_signum: int, _frame: Any) -> None:
        log("SIGTERM, stopping")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, on_term)
    log(f"serving on {args.host}:{args.port}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())

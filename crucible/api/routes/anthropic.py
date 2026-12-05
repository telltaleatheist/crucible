"""The Anthropic Messages door: a local model, asked the way Claude Code and the Anthropic SDKs
ask Claude (docs/internals/api.md, "The Anthropic Messages door").

llama-server answers the Messages API itself (b13002 tools/server: /v1/messages and
/v1/messages/count_tokens), so the door translates nothing: it waits in the server's line like
a chat, loads the named model for it, and relays the request and the answer, streamed or not.
Every other engine is refused by name before anything waits or loads.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from fastapi import Request, Response
from starlette.background import BackgroundTask

from ... import upstreamrecord
from ...callqueue import take_a_turn
from ...engines import chat_admission
from ...errors import ApiError
from ...inflight import read_act
from ...manifests import GGUF_ENGINE, ManifestError, load_manifest
from ...queuerequest import queue_of
from ...residency import serves_model
from ..caller import client_agent, queue_session
from ..context import AppContext, Routers
from ..proxy import (
    JSON_HEADERS,
    LOCAL_ANSWER_TIMEOUT,
    after_the_stream,
    caller_gone,
    chat_body,
    chat_queue_full,
    engine_unreachable,
    model_not_resident,
    post_unless_the_caller_leaves,
    proxy_stream,
    refuse_an_exited_engine,
    sent_across_the_wire,
    settle_after_chat,
)
from .openai import refuse_unservable

MESSAGES_PATH = "/v1/messages"
COUNT_TOKENS_PATH = "/v1/messages/count_tokens"

# The engines that answer the Messages API themselves; the door relays to nothing else.
MESSAGES_ENGINES: frozenset[str] = frozenset({GGUF_ENGINE})

# How long a model stays on the card after a Messages request, while nothing else waits for it
# (settle.Settlement.keep_warm). Claude Code's next request follows within seconds, or after a
# tool it ran (a build, a test run); unloaded between them, every turn would wait for a reload
# (27 s for Qwen4 on owens-pc). Anything else that waits for the card ends the hold at once.
MESSAGES_WARM_SECONDS = 900.0


def _documented(summary: str) -> dict[str, Any]:
    return {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "description": summary,
                        "required": ["model", "messages"],
                        "properties": {
                            "model": {
                                "type": "string",
                                "description": "A Crucible model id whose engine is "
                                "llama-server on this backend.",
                            },
                            "messages": {
                                "type": "array",
                                "items": {"type": "object"},
                                "description": "Anthropic's messages, forwarded as sent.",
                            },
                            "stream": {
                                "type": "boolean",
                                "description": "Anthropic's: answer as server-sent events.",
                            },
                        },
                        "additionalProperties": True,
                    }
                }
            },
        }
    }


def _requested_model(body: dict[str, Any]) -> str:
    named = body.get("model")
    if not isinstance(named, str) or named == "":
        raise ApiError(
            400,
            "model_required",
            f"a Messages request names its `model`, a Crucible model id; got {named!r}",
            {"model": named},
        )
    if upstreamrecord.split_model(named) is not None:
        raise ApiError(
            400,
            "messages_upstream_not_served",
            f"{named!r} is an upstream's model. The Messages door serves this server's own "
            "models; a routed upstream is reached through POST /openai/v1/chat/completions",
            {"model": named},
        )
    return named


def refuse_an_engine_without_messages(model: str, backend_kind: str) -> None:
    """Refuse, before anything waits or loads, a model whose engine here does not answer the
    Messages API."""
    try:
        manifest = load_manifest(model)
    except ManifestError:
        return  # refuse_unservable names an unknown model the way the chat door does
    block = manifest.backends.get(backend_kind)
    if block is None or block.engine in MESSAGES_ENGINES:
        return
    raise ApiError(
        400,
        "messages_not_served",
        f"{model!r} runs on {block.engine} on this {backend_kind} server, which does not "
        f"answer the Anthropic Messages API; only {sorted(MESSAGES_ENGINES)} models do. "
        "Ask it through POST /openai/v1/chat/completions instead",
        {"model": model, "engine": block.engine, "backend": backend_kind},
    )


def _as_crucible_message(raw: bytes, resident: Any) -> bytes:
    """A whole Messages answer with Crucible's model id in place of the engine's name."""
    if resident.engine_model_name == resident.model_id:
        return raw
    try:
        document = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return raw
    if isinstance(document, dict) and "model" in document:
        document["model"] = resident.model_id
        return json.dumps(document).encode("utf-8")
    return raw


def register(routers: Routers, ctx: AppContext) -> None:
    anthropic = routers.anthropic
    residency = ctx.residency

    @anthropic.post(
        "/messages",
        openapi_extra=_documented("Anthropic's Messages request, forwarded as sent."),
    )
    async def anthropic_messages(request: Request) -> Response:
        """An Anthropic Messages request (POST /v1/messages in Anthropic's API) answered by
        this server's own model, so Claude Code and the Anthropic SDKs can use it: set the
        base URL to `http://<host>:7100/anthropic`, the token as the bearer
        (`ANTHROPIC_AUTH_TOKEN`), and send `X-Crucible-Api: 1` (Claude Code:
        `ANTHROPIC_CUSTOM_HEADERS`). The model must run on llama-server here, which answers
        the Messages API itself: the door translates nothing and relays the request and the
        answer, streamed or not; any other engine is refused `messages_not_served` and an
        upstream's model `messages_upstream_not_served`, before anything waits. Like a chat,
        a request whose model is not resident, or whose engine is busy, waits in the
        server's line (up to an hour, or `queue.max_wait_s`) and its model is loaded for it;
        `"queue": false` refuses at once instead. The reply's `model` is Crucible's id."""
        return await _relay(request, ctx, residency, MESSAGES_PATH)

    @anthropic.post(
        "/messages/count_tokens",
        openapi_extra=_documented("Anthropic's count_tokens request, forwarded as sent."),
    )
    async def anthropic_count_tokens(request: Request) -> Response:
        """Anthropic's token count (POST /v1/messages/count_tokens) from the model's own
        tokenizer, for a model that is resident now. It never waits or loads: a count is
        cheap to estimate and not worth a swap, so a model that is not resident is refused
        `model_not_resident` (409), and the client estimates instead."""
        raw = await request.body()
        body = chat_body(raw)
        requested = _requested_model(body)
        refuse_an_engine_without_messages(requested, ctx.backend.kind)
        resident = residency.resident_model
        if not serves_model(resident, requested, None):
            raise model_not_resident(requested, resident, "a token count")
        refuse_an_exited_engine(residency, resident)
        body["model"] = resident.engine_model_name
        forwarded = json.dumps(body).encode("utf-8")
        url = f"{resident.base_url}{COUNT_TOKENS_PATH}"
        try:
            upstream = await sent_across_the_wire(
                lambda: post_unless_the_caller_leaves(
                    ctx.http, url, forwarded, request, JSON_HEADERS,
                    timeout=LOCAL_ANSWER_TIMEOUT,
                ),
                where=f"the engine serving {resident.model_id!r}",
            )
        except httpx.HTTPError as exc:
            raise engine_unreachable(resident, exc) from None
        if upstream is None:
            return caller_gone(resident)
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
        )


async def _relay(
    request: Request, ctx: AppContext, residency: Any, path: str
) -> Response:
    raw = await request.body()
    body = chat_body(raw)
    requested = _requested_model(body)
    queued = queue_of(body)
    refuse_unservable(requested, None, ctx.backend.kind)
    refuse_an_engine_without_messages(requested, ctx.backend.kind)
    inflight = ctx.inflight
    act = read_act(request.headers)
    chat_over = settle_after_chat(ctx.settlement)
    session = queue_session(request, ctx.sessions)
    session_id = None if session is None else session.id
    turn: Any = None
    if queued is not None:
        turn = await take_a_turn(
            request, line=ctx.line, residency=residency, inflight=inflight,
            settle=chat_over, kind="chat", model=requested, act=act,
            client=client_agent(request), max_wait_s=queued, session=session,
        )
        if isinstance(turn, Response):
            return turn
    else:
        ctx.sessions.refuse_call_if_held(session_id, "a Messages request")
    if session is not None:
        ctx.sessions.item_arrived(session)
    try:
        async with residency.settled_for("a Messages request"):
            resident = residency.resident_model
            if not serves_model(resident, requested, None):
                raise model_not_resident(requested, resident, "a Messages request")
            refuse_an_exited_engine(residency, resident)
            if resident.engine not in MESSAGES_ENGINES:
                raise ApiError(
                    400,
                    "messages_not_served",
                    f"{resident.model_id!r} runs on {resident.engine}, which does not "
                    "answer the Anthropic Messages API",
                    {"model": resident.model_id, "engine": resident.engine},
                )
            body["model"] = resident.engine_model_name
            forwarded = json.dumps(body).encode("utf-8")
            url = f"{resident.base_url}{path}"
            if turn is not None:
                entry = turn
            else:
                limit, limit_basis = chat_admission(resident.engine, resident.engine_args)
                if limit is not None and len(inflight) >= limit:
                    return chat_queue_full(
                        resident=resident, limit=limit, basis=limit_basis,
                        wait=inflight.retry_after(),
                    )
                entry = inflight.open(
                    act=act, model=resident.model_id, client=client_agent(request),
                    session=session_id,
                )
            ctx.settlement.keep_warm(
                resident.model_id,
                MESSAGES_WARM_SECONDS,
                client_agent(request) or "a Messages client",
            )
    except BaseException:
        if turn is not None:
            inflight.close(turn)
            await chat_over()
        raise
    try:
        if body.get("stream") is True:
            return await proxy_stream(
                ctx.http,
                url,
                forwarded,
                resident,
                {},
                when_relayed=after_the_stream(inflight, entry, chat_over),
            )
        try:
            upstream = await sent_across_the_wire(
                lambda: post_unless_the_caller_leaves(
                    ctx.http, url, forwarded, request, JSON_HEADERS,
                    timeout=LOCAL_ANSWER_TIMEOUT,
                ),
                where=f"the engine serving {resident.model_id!r}",
            )
        except httpx.HTTPError as exc:
            raise engine_unreachable(resident, exc) from None
        if upstream is None:
            response = caller_gone(resident)
        else:
            content = upstream.content
            if upstream.status_code == 200:
                content = _as_crucible_message(content, resident)
            response = Response(
                content=content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
            )
        inflight.close(entry)
        response.background = BackgroundTask(chat_over)
        return response
    except BaseException:
        inflight.close(entry)
        await chat_over()
        raise

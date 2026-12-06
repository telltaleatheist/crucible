from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from ..engines import chat_admission, engine_class
from ..errors import ApiError
from ..inflight import Entry, InFlight
from ..relays import RELAYS, EngineStopped, abortable, engine_stopped_message
from ..residency import Residency
from ..sampling import Applied
from ..settle import Settlement
from .deps import error_response

PROXY_CONNECT_TIMEOUT = 10.0
PROXY_READ_TIMEOUT = 900.0

# A whole (unstreamed) answer from this server's own engine has no read limit, as a streamed one
# never had (proxy_stream): before its first byte the engine may be reading a long prompt for
# far longer than PROXY_READ_TIMEOUT. On owens-mac-studio, 2026-12-05, Qwen4 was 546,816 tokens
# (60 %) into a 900K-token prompt when the 900 s read limit cut the request off (502) and the
# engine dropped it. The caller leaving still ends the wait (unless_the_caller_leaves). A hosted
# upstream keeps the limit.
LOCAL_ANSWER_TIMEOUT = httpx.Timeout(connect=PROXY_CONNECT_TIMEOUT, read=None, write=60.0, pool=10.0)

PROXY_KEEPALIVE_EXPIRY = 2.0

LOST_ON_THE_WIRE: tuple[type[Exception], ...] = (
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)
# A request the wire lost (a reset, a socket closed under it) is sent again, waiting a
# little longer each time: five attempts over ~7.5 s. Two attempts 4 s apart were not
# enough weather budget - a Hellworld clean on the PC (2026-10-02 23:08) lost both to
# ReadError from an engine whose own log shows it healthy and idle, and the book ended.
WIRE_ATTEMPTS = 5
WIRE_BACKOFF_SECONDS = (0.5, 1.0, 2.0, 4.0)

JSON_HEADERS = {"Content-Type": "application/json"}


def chat_body(raw: bytes) -> dict[str, Any]:
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ApiError(
            400, "invalid_request", f"the chat request body is not JSON: {exc}"
        ) from None
    if not isinstance(body, dict):
        raise ApiError(
            400,
            "invalid_request",
            f"the chat request body must be a JSON object, got "
            f"{type(body).__name__}",
        )
    return body


def forward_body(raw: bytes, applied: Applied, resident: Any) -> bytes:
    if not applied.changed and resident.engine_model_name == resident.model_id:
        return raw
    document = dict(applied.body)
    if resident.engine_model_name != resident.model_id:
        document["model"] = resident.engine_model_name
    return json.dumps(document).encode("utf-8")


async def _watch_for_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        kind = message.get("type")
        if kind == "http.disconnect":
            return
        if kind != "http.request":
            raise RuntimeError(
                f"the caller's channel said {kind!r} while its request was being "
                "answered; only `http.request` or `http.disconnect` can come there"
            )


async def post_unless_the_caller_leaves(
    client: httpx.AsyncClient,
    url: str,
    body: bytes,
    request: Request,
    headers: dict[str, str],
    *,
    timeout: httpx.Timeout | None = None,
) -> httpx.Response | None:
    """POST to the engine (or an upstream) and wait for the whole answer, unless the caller
    leaves first. ``timeout`` replaces the client's: LOCAL_ANSWER_TIMEOUT for this server's own
    engine, which may read a long prompt before its first byte."""
    if timeout is None:
        sent = client.post(url, content=body, headers=headers)
    else:
        sent = client.post(url, content=body, headers=headers, timeout=timeout)
    try:
        return await unless_the_caller_leaves(abortable(url, sent), request)
    except EngineStopped as exc:
        raise ApiError(
            503, "engine_stopped", engine_stopped_message(url.split("/v1/")[0], exc.reason)
        ) from None



async def sent_across_the_wire(
    attempt: Callable[[], Awaitable[Any]], *, where: str
) -> Any:
    attempt_number = 0
    while True:
        attempt_number += 1
        try:
            return await attempt()
        except LOST_ON_THE_WIRE as exc:
            detail = type(exc).__name__ + (f": {exc}" if str(exc) else "")
            if attempt_number >= WIRE_ATTEMPTS:
                print(
                    f"crucible: lost on the wire to {where} ({detail}), attempt "
                    f"{attempt_number} of {WIRE_ATTEMPTS}; giving up",
                    file=sys.stderr,
                )
                raise
            pause = WIRE_BACKOFF_SECONDS[attempt_number - 1]
            print(
                f"crucible: lost on the wire to {where} ({detail}), attempt "
                f"{attempt_number} of {WIRE_ATTEMPTS}; sending it again in {pause:g} s",
                file=sys.stderr,
            )
            await asyncio.sleep(pause)


# A billed request (a hosted upstream's chat) is sent again only when the connection it
# would have gone down was never made, so no byte of it can have reached the provider. A
# connection lost after that (a reset, a stale socket, a cut stream) may have been
# answered and billed, so it is not resent: the caller decides.
NEVER_CONNECTED: tuple[type[Exception], ...] = (httpx.ConnectError, httpx.ConnectTimeout)


async def sent_before_any_byte(
    attempt: Callable[[], Awaitable[Any]], *, where: str
) -> Any:
    attempt_number = 0
    while True:
        attempt_number += 1
        try:
            return await attempt()
        except NEVER_CONNECTED as exc:
            detail = type(exc).__name__ + (f": {exc}" if str(exc) else "")
            if attempt_number >= WIRE_ATTEMPTS:
                print(
                    f"crucible: could not connect to {where} ({detail}), attempt "
                    f"{attempt_number} of {WIRE_ATTEMPTS}; giving up",
                    file=sys.stderr,
                )
                raise
            pause = WIRE_BACKOFF_SECONDS[attempt_number - 1]
            print(
                f"crucible: could not connect to {where} ({detail}), attempt "
                f"{attempt_number} of {WIRE_ATTEMPTS}; nothing was sent, connecting "
                f"again in {pause:g} s",
                file=sys.stderr,
            )
            await asyncio.sleep(pause)


def attempts_note(exc: Exception) -> str:
    if isinstance(exc, LOST_ON_THE_WIRE):
        return f" on {WIRE_ATTEMPTS} attempts"
    return ""


def billed_attempts_note(exc: Exception) -> str:
    if isinstance(exc, NEVER_CONNECTED):
        return (
            f" on {WIRE_ATTEMPTS} attempts to connect; no byte of the request reached "
            "it, so nothing was billed"
        )
    return (
        "; the connection was lost after the request may have reached it, so this "
        "server did not send it again (it may already have been answered and billed). "
        "Send it again yourself if you want it"
    )


def caller_gone(resident: Any) -> JSONResponse:
    return error_response(
        ApiError(
            499,
            "client_disconnected",
            f"the caller closed the connection before the engine serving "
            f"{resident.model_id!r} answered; the engine's request was cancelled "
            "with it",
        )
    )


def refuse_an_exited_engine(residency: Residency, resident: Any) -> None:
    code = residency.engine_exit_code
    if code is None:
        return
    raise ApiError(
        502,
        "engine_exited",
        f"the engine serving {resident.model_id!r} exited with code {code} and is "
        f"not serving. Its log is {resident.log_path}. Unload the model and load "
        "it again",
    )


def model_not_resident(
    requested: str, resident: Any, answering: str, form: str | None = None
) -> ApiError:
    wanted = repr(requested) if form is None else f"{requested!r} in its {form} form"
    if resident is None:
        here = "no model is. "
    elif form is not None and resident.model_id == requested:
        here = f"its {resident.form} form is. "
    else:
        here = f"{resident.model_id!r} is. "
    details: dict[str, Any] = {
        "requested": requested,
        "resident": None if resident is None else resident.model_id,
    }
    if form is not None:
        details["form"] = form
        details["resident_form"] = None if resident is None else resident.form
    return ApiError(
        409,
        "model_not_resident",
        f"{wanted} is not resident on this server; "
        + here
        + f"Sent with \"queue\": false, {answering} is never waited for or loaded "
        'for: submit a {"type": "load-model"} job first, '
        'or send it again without "queue": false to wait while the server loads it '
        "(docs/QUEUE.md).",
        details,
    )


async def unless_the_caller_leaves(
    work: Awaitable[Any], request: Request
) -> Any:
    task = asyncio.ensure_future(work)
    watch = asyncio.create_task(_watch_for_disconnect(request))
    try:
        done, _ = await asyncio.wait({task, watch}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        task.cancel()
        raise
    finally:
        watch.cancel()
    if task in done:
        return task.result()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        print(
            f"crucible: work for a caller who left failed as it went: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
    watch.result()
    return None


def engine_unreachable(resident: Any, exc: Exception) -> ApiError:
    return ApiError(
        502,
        "engine_unreachable",
        f"the engine serving {resident.model_id!r} at {resident.base_url} did not "
        f"answer{attempts_note(exc)}: {type(exc).__name__}: {exc}. Its log is "
        f"{resident.log_path}",
    )


REASONING_FIELD = "reasoning"


def _engine_reasoning_field(resident: Any) -> str:
    return engine_class(resident.engine).reasoning_field


def _speaks_as_crucible(resident: Any) -> bool:
    """Whether the engine's answers go out as it wrote them: its model name is
    Crucible's id and its thinking is `reasoning`."""
    return (
        resident.engine_model_name == resident.model_id
        and _engine_reasoning_field(resident) == REASONING_FIELD
    )


def _as_crucible(document: dict[str, Any], resident: Any) -> None:
    """A completion or chunk as the door answers it: Crucible's model id, and the
    thinking of each choice's message or delta as `reasoning`."""
    if "model" in document:
        document["model"] = resident.model_id
    field = _engine_reasoning_field(resident)
    if field == REASONING_FIELD:
        return
    choices = document.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        for part in ("message", "delta"):
            said = choice.get(part)
            if isinstance(said, dict) and field in said:
                thinking = said.pop(field)
                if REASONING_FIELD not in said:
                    said[REASONING_FIELD] = thinking


def history_for_engine(body: dict[str, Any], resident: Any) -> dict[str, Any] | None:
    """The chat as the engine reads its history: each assistant message's `reasoning`
    under the engine's own name (llama-server reads `reasoning_content` alone). None
    when nothing is renamed."""
    field = _engine_reasoning_field(resident)
    messages = body.get("messages")
    if field == REASONING_FIELD or not isinstance(messages, list):
        return None
    renamed = False
    sent: list[Any] = []
    for message in messages:
        if isinstance(message, dict) and REASONING_FIELD in message:
            message = dict(message)
            thinking = message.pop(REASONING_FIELD)
            message.setdefault(field, thinking)
            renamed = True
        sent.append(message)
    return {**body, "messages": sent} if renamed else None


def restore_model_id(raw: bytes, resident: Any) -> bytes:
    """The engine's whole answer as the door gives it (`_as_crucible`)."""
    if _speaks_as_crucible(resident):
        return raw
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ApiError(
            502,
            "engine_response_unreadable",
            f"the engine serving {resident.model_id!r} answered 200 with a body "
            f"that is not JSON: {exc}. Its log is {resident.log_path}",
        ) from None
    if not isinstance(body, dict):
        raise ApiError(
            502,
            "engine_response_unreadable",
            f"the engine serving {resident.model_id!r} answered 200 with a JSON "
            f"{type(body).__name__}, not a completion object. Its log is "
            f"{resident.log_path}",
        )
    _as_crucible(body, resident)
    return json.dumps(body).encode("utf-8")


def _restore_model_id_in_frame(frame: bytes, resident: Any) -> bytes:
    """One streamed frame as the door gives it (`_as_crucible`)."""
    lines = frame.split(b"\n")
    changed = False
    for index, line in enumerate(lines):
        if not line.startswith(b"data: "):
            continue
        payload = line[len(b"data: "):]
        if payload.strip() == b"[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(chunk, dict):
            continue
        _as_crucible(chunk, resident)
        lines[index] = b"data: " + json.dumps(chunk).encode("utf-8")
        changed = True
    return b"\n".join(lines) if changed else frame


def set_model_in_frame(frame: bytes, model_id: str) -> bytes:
    lines = frame.split(b"\n")
    changed = False
    for index, line in enumerate(lines):
        if not line.startswith(b"data: "):
            continue
        payload = line[len(b"data: "):]
        if payload.strip() == b"[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(chunk, dict) or "model" not in chunk:
            continue
        chunk["model"] = model_id
        lines[index] = b"data: " + json.dumps(chunk).encode("utf-8")
        changed = True
    return b"\n".join(lines) if changed else frame


def settle_after_chat(settlement: Settlement) -> Callable[[], Awaitable[None]]:
    async def over() -> None:
        await asyncio.to_thread(
            settlement.settle_quietly, "the last chat completion finished"
        )

    return over


def after_the_stream(
    inflight: InFlight, entry: Entry, chat_over: Callable[[], Awaitable[None]]
) -> Callable[[], Awaitable[None]]:
    async def done() -> None:
        inflight.close(entry)
        await chat_over()

    return done


class RelayResponse(StreamingResponse):
    def __init__(
        self,
        *args: Any,
        upstream: httpx.Response,
        when_relayed: Callable[[], Awaitable[None]],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._upstream = upstream
        self._when_relayed = when_relayed

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._upstream.aclose()
            await self._when_relayed()


async def proxy_stream(
    client: httpx.AsyncClient,
    url: str,
    body: bytes,
    resident: Any,
    extra_headers: dict[str, str],
    when_relayed: Callable[[], Awaitable[None]],
    observe: Callable[[int, bytes], None] | None = None,
) -> Response:
    """Relay the engine's streamed answer. `observe`, when given, is shown every piece
    as it is relayed, with the engine's status (the chat door's log line reads it)."""
    log_path = resident.log_path
    request = client.build_request(
        "POST",
        url,
        content=body,
        headers=JSON_HEADERS,
        timeout=httpx.Timeout(
            connect=PROXY_CONNECT_TIMEOUT, read=None, write=60.0, pool=10.0
        ),
    )
    try:
        upstream = await sent_across_the_wire(
            lambda: abortable(url, client.send(request, stream=True)),
            where=f"the engine serving {resident.model_id!r}",
        )
    except EngineStopped as exc:
        raise ApiError(
            503, "engine_stopped", engine_stopped_message(resident.model_id, exc.reason)
        ) from None
    except httpx.HTTPError as exc:
        raise ApiError(
            502,
            "engine_unreachable",
            f"the resident engine at {url} did not answer{attempts_note(exc)}: "
            f"{type(exc).__name__}: {exc}. Its log is {log_path}",
        ) from None

    if upstream.status_code != 200:
        payload = await upstream.aread()
        await upstream.aclose()
        if observe is not None:
            observe(upstream.status_code, payload)
        return Response(
            content=payload,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
            headers=dict(extra_headers),
            background=BackgroundTask(when_relayed),
        )

    loop = asyncio.get_running_loop()
    handle = RELAYS.open(
        url,
        lambda: loop.call_soon_threadsafe(lambda: asyncio.ensure_future(upstream.aclose())),
    )

    async def relay() -> AsyncIterator[bytes]:
        try:
            if _speaks_as_crucible(resident):
                async for chunk in upstream.aiter_bytes():
                    if observe is not None:
                        observe(200, chunk)
                    yield chunk
                return
            buffer = b""
            async for chunk in upstream.aiter_bytes():
                if observe is not None:
                    observe(200, chunk)
                buffer += chunk
                while b"\n\n" in buffer:
                    frame, buffer = buffer.split(b"\n\n", 1)
                    yield _restore_model_id_in_frame(frame, resident) + b"\n\n"
            if buffer:
                yield _restore_model_id_in_frame(buffer, resident)
        finally:
            handle.close()

    return RelayResponse(
        relay(),
        upstream=upstream,
        when_relayed=when_relayed,
        status_code=200,
        media_type=upstream.headers.get("content-type", "text/event-stream"),
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            **extra_headers,
        },
    )


def chat_limit_of(residency: Residency) -> tuple[int | None, str | None]:
    resident = residency.resident_model
    if resident is None:
        return (None, None)
    return chat_admission(resident.engine, resident.engine_args)


def chat_queue_full(
    *,
    resident: Any,
    limit: int,
    basis: str | None,
    wait: int | None,
) -> Response:
    error = ApiError(
        503,
        "chat_queue_full",
        f"this server already has {limit} chat completion(s) open on "
        f"{resident.model_id!r} and its {resident.engine} engine will not queue "
        "another: "
        + (basis or "no basis stated")
        + ". Nothing was sent to the engine, so this request cost nothing and "
        'can be made again, or sent without "queue": false to wait for a slot'
        + ("" if wait is None else f"; about {wait}s is what completions on this "
           "engine have recently been taking"),
        {
            "model": resident.model_id,
            "engine": resident.engine,
            "max_in_flight": limit,
            "max_in_flight_basis": basis,
            "retry_after": wait,
        },
    )
    headers = {} if wait is None else {"Retry-After": str(wait)}
    return error_response(error, headers)

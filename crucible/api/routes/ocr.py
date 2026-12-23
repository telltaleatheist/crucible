from __future__ import annotations

from typing import Any

from fastapi import Request, Response

from ... import ocr as ocr_core
from ... import verbmodel
from ...ocr import OcrRequest, OcrResponse
from ..context import AppContext, Routers
from ..verbcall import serve_verb
from .decide import engine_call


def register(routers: Routers, ctx: AppContext) -> None:
    @routers.private.post(
        "/ocr", response_model=None, responses={200: {"model": OcrResponse}},
    )
    async def ocr(request: Request, body: OcrRequest) -> Response:
        """Read one page image: its regions in reading order, each with a category
        (heading, text, footer, table...), a box in pixels of the image sent, and its text.
        Name no model: the server serves the page reader it registered, and the answer's
        `model` says which. The prompt, sampling and token limit are the server's too. A
        page whose answer was cut off, or was not a layout, answers 200 with `regions` null
        and `problem` saying why; `raw` is what the model wrote. Send a book's pages
        together, up to `pages_engine.request.concurrency` at once, inside a queue session
        opened with `"verb": "ocr"`, so the model stays loaded between them. A request whose
        model is not resident waits in the server's line; with `"queue": false` it is
        refused at once instead."""
        resident_now = ctx.residency.resident_model
        chosen = verbmodel.resolve(
            ocr_core.VERB, ctx.config, ctx.backend,
            model=body.model, form=body.form, max_params_b=None,
            resident=None if resident_now is None else resident_now.model_id,
        )

        def prepare(resident: Any, concurrency: int) -> Any:
            return ocr_core.read_page(engine_call(ctx.http, resident), resident, body)

        return await serve_verb(
            request, ctx, kind="ocr", what="a page", model=chosen.model, form=chosen.form,
            queue=body.queue, prepare=prepare,
            render=lambda answer: answer.model_dump(mode="json"),
        )


__all__ = ["register"]

"""The ocr verb (`POST /v1/ocr`): a page image to its regions, in reading order, each with
its category, its box and its text. Owen, 2026-12-22: "we should probably have an ocr verb
that calls the model, whatever model happens to be the definitive ocr model".

The model is the one this server registered for reading pages (capability class `pages`);
the prompt, the sampling and the token ceiling are crucible/pages.py's, the same a client
reading `pages_engine` builds a chat from. The model answers in the frame its processor
resized the page to; the boxes here are scaled back to the pixels of the image sent."""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
import time
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from . import pages
from .decide import image_format, image_part
from .errors import ApiError
from .queuerequest import QueueChoice, queue_field

VERB = "ocr"

CATEGORIES: tuple[str, ...] = (
    "Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header",
    "Picture", "Section-header", "Table", "Text", "Title",
)

# The processor's grid (14-pixel patches merged 2x2) and its smallest area.
GRID = 28
MIN_PIXELS = GRID * GRID * 4

_NonEmpty = Annotated[str, StringConstraints(min_length=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)


def _decoded(encoded: str) -> bytes:
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            f"image is not base64 (standard alphabet, padded, no whitespace, no data: "
            f"prefix): {exc}"
        ) from None


class OcrRequest(_Strict):
    """`POST /v1/ocr`: one page image to its regions."""

    image: _NonEmpty
    """The page: a PNG or JPEG file, base64. Render a PDF page at 200 dpi (`dpi` in
    `GET /v1/info` `pages_engine.request`)."""
    max_tokens: Annotated[int, Field(ge=1, le=pages.MAX_TOKENS)] | None = None
    """A lower limit on the answer than the server's own. Absent: the server's."""
    model: _NonEmpty | None = None
    """A Crucible model id. Leave it out: the server serves its page reader."""
    form: _NonEmpty | None = None
    """Which form of the named `model`."""
    queue: QueueChoice = queue_field()

    @field_validator("image")
    @classmethod
    def _a_measurable_image(cls, value: str) -> str:
        image_size(_decoded(value))
        return value


class OcrRegion(_Strict):
    category: str
    """`Title`, `Section-header`, `Text`, `List-item`, `Table`, `Formula`, `Picture`,
    `Caption`, `Footnote`, `Page-header` or `Page-footer`."""
    box: list[float]
    """`[x1, y1, x2, y2]` in pixels of the image sent."""
    text: str | None
    """Markdown; a Table is HTML and a Formula LaTeX. Null for a Picture."""


class OcrTokens(_Strict):
    prompt: int | None
    completion: int | None


class OcrTiming(_Strict):
    total: float
    """The run, ms, from leaving the server's line to the answer."""
    queued: float | None = None
    """Ms the request waited in the server's line (a model loading, the engine busy)."""


class OcrResponse(_Strict):
    """One page's regions, in reading order, and the model that read them."""

    object: Literal["crucible.ocr"] = "crucible.ocr"
    model: str
    width: int
    height: int
    """The sent image's size, the frame of every `box`."""
    regions: list[OcrRegion] | None
    """Null when the answer could not be read as regions; `problem` says why."""
    problem: str | None
    """Why `regions` is null: the answer was cut off, or was not the layout asked for."""
    truncated: bool
    """Whether the answer reached its token limit, so the page is incomplete."""
    raw: str
    """The model's answer as written, boxes in the model's own frame."""
    tokens: OcrTokens
    timing_ms: OcrTiming


def image_size(raw: bytes) -> tuple[int, int]:
    """(width, height) from a PNG's or JPEG's own header; ValueError for anything else."""
    kind = image_format(raw)
    size: tuple[int, int] | None = None
    if kind == "png" and raw[12:16] == b"IHDR" and len(raw) >= 24:
        size = int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    elif kind == "jpeg":
        size = _jpeg_size(raw)
    else:
        raise ValueError("image is not a PNG or JPEG file by its own first bytes")
    if size is None or min(size) < 1:
        raise ValueError(f"image is a {kind} file whose header gives no size")
    return size


def _jpeg_size(raw: bytes) -> tuple[int, int] | None:
    at = 2
    while at + 9 <= len(raw):
        if raw[at] != 0xFF:
            return None
        marker = raw[at + 1]
        if marker == 0xFF:
            at += 1
            continue
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height = int.from_bytes(raw[at + 5:at + 7], "big")
            return int.from_bytes(raw[at + 7:at + 9], "big"), height
        if marker == 0xDA:
            return None
        at += 2 + int.from_bytes(raw[at + 2:at + 4], "big")
    return None


def model_frame(width: int, height: int) -> tuple[int, int]:
    """The (width, height) the page reader's processor resizes an image to: each side a
    multiple of GRID, the area inside [MIN_PIXELS, pages.MAX_PIXELS]. Its boxes are in
    this frame."""
    w, h = round(width / GRID) * GRID, round(height / GRID) * GRID
    if w * h > pages.MAX_PIXELS:
        shrink = math.sqrt(width * height / pages.MAX_PIXELS)
        w = max(GRID, math.floor(width / shrink / GRID) * GRID)
        h = max(GRID, math.floor(height / shrink / GRID) * GRID)
    elif w * h < MIN_PIXELS:
        grow = math.sqrt(MIN_PIXELS / (width * height))
        w = math.ceil(width * grow / GRID) * GRID
        h = math.ceil(height * grow / GRID) * GRID
    return w, h


def parse_regions(answer: str, width: int, height: int) -> list[OcrRegion]:
    """The model's answer as regions in the sent image's pixels; ValueError naming what is
    wrong with it when it is not the layout the prompt asks for."""
    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", answer).strip()
    if not body:
        raise ValueError("the model answered with nothing")
    try:
        found = json.loads(body)
    except ValueError as exc:
        raise ValueError(f"the answer is not JSON: {exc}") from None
    if not isinstance(found, list):
        raise ValueError(f"the answer is a JSON {type(found).__name__}, not a list of regions")
    frame_w, frame_h = model_frame(width, height)
    across, down = width / frame_w, height / frame_h
    regions = []
    for index, one in enumerate(found):
        if not isinstance(one, dict):
            raise ValueError(f"region {index} is not an object")
        category, box, text = one.get("category"), one.get("bbox"), one.get("text")
        if category not in CATEGORIES:
            raise ValueError(f"region {index} has an unknown category, {category!r}")
        if (
            not isinstance(box, list) or len(box) != 4
            or any(isinstance(n, bool) or not isinstance(n, (int, float)) for n in box)
        ):
            raise ValueError(f"region {index}'s bbox is not four numbers: {box!r}")
        if text is not None and not isinstance(text, str):
            raise ValueError(f"region {index}'s text is not a string")
        regions.append(OcrRegion(
            category=category,
            box=[round(n * scale, 1) for n, scale in zip(box, (across, down, across, down))],
            text=None if category == "Picture" else (text or ""),
        ))
    return regions


async def read_page(call: Any, resident: Any, body: OcrRequest) -> OcrResponse:
    """One page read by the resident page reader. `call(path, body)` posts to its engine."""
    started = time.monotonic()
    width, height = image_size(_decoded(body.image))
    asked = pages.request_body(
        image_part(body.image)["image_url"]["url"],
        model=resident.engine_model_name,
        max_tokens=pages.MAX_TOKENS if body.max_tokens is None else body.max_tokens,
    )
    answer = await call("/v1/chat/completions", asked)
    try:
        choice = answer["choices"][0]
        written = choice["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise ApiError(
            502, "engine_error",
            f"the {resident.engine} engine serving {resident.model_id!r} answered a page "
            f"with no message. Its log is {resident.log_path}",
            {"engine": resident.engine},
        ) from None
    truncated = pages.was_truncated(choice)
    regions, problem = None, None
    if truncated:
        problem = "the answer reached its token limit before the page ended"
    else:
        try:
            regions = parse_regions(written, width, height)
        except ValueError as exc:
            problem = str(exc)
    usage = answer.get("usage") or {}
    return OcrResponse(
        model=resident.model_id, width=width, height=height, regions=regions,
        problem=problem, truncated=truncated, raw=written,
        tokens=OcrTokens(
            prompt=usage.get("prompt_tokens"), completion=usage.get("completion_tokens")
        ),
        timing_ms=OcrTiming(total=round((time.monotonic() - started) * 1000.0, 1)),
    )


__all__ = [
    "CATEGORIES", "OcrRegion", "OcrRequest", "OcrResponse", "VERB",
    "image_size", "model_frame", "parse_regions", "read_page",
]

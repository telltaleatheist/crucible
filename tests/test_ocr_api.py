"""The ocr verb: a page read by the registered page reader with no model named, against an
engine faked on the wire."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from crucible import ocr, pages
from crucible.api import create_app
from crucible.config import load_config
from crucible.manifests import NO_DEFAULTS
from crucible.residency import Residency

from .conftest import FAKE_BACKEND, configure_box
from .test_embed_rerank_api import _record

READER = pages.MODEL_ID


def _png(width: int, height: int) -> str:
    raw = (b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR"
           + width.to_bytes(4, "big") + height.to_bytes(4, "big"))
    return base64.b64encode(raw).decode()


PAGE = _png(1400, 2128)
REGIONS = [
    {"bbox": [0, 0, 1400, 1064], "category": "Section-header", "text": "Erstes Kapitel"},
    {"bbox": [10, 20, 30, 40], "category": "Picture"},
]


@pytest.fixture
def served(
    home: Path, fake_env: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Any]:
    clients: list[TestClient] = []

    def start(resident: str = READER, answer: str = json.dumps(REGIONS), finish: str = "stop") -> Any:
        configure_box(home, enable_llm=True, capability=_record(frozenset()))
        here = SimpleNamespace(
            model_id=resident, engine="vllm", engine_args=["--max-num-seqs", "12"],
            engine_model_name="served", base_url="http://engine.invalid", log_path="/tmp/e.log",
            revision="r", fingerprint="f", form=None, max_model_len=32768, defaults=NO_DEFAULTS,
        )
        monkeypatch.setattr(Residency, "resident_model", property(lambda self: here))
        monkeypatch.setattr(Residency, "engine_exit_code", property(lambda self: None))
        client = TestClient(create_app(load_config(home), FAKE_BACKEND))
        client.__enter__()
        clients.append(client)
        seen: list[dict[str, Any]] = []

        def engine(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={
                "choices": [{"message": {"content": answer}, "finish_reason": finish}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7},
            })

        client.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(engine))
        return client, seen

    yield start
    for client in clients:
        client.__exit__(None, None, None)


def test_a_page_is_read_with_no_model_named(served: Any, auth: dict[str, str]) -> None:
    client, seen = served()
    response = client.post("/v1/ocr", headers=auth, json={"image": PAGE})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == READER and (body["width"], body["height"]) == (1400, 2128)
    assert [(r["category"], r["text"]) for r in body["regions"]] == [
        ("Section-header", "Erstes Kapitel"), ("Picture", None)]
    assert body["regions"][0]["box"] == [0, 0, 1400, 1064]
    assert body["problem"] is None and body["truncated"] is False
    (sent,) = seen
    assert sent["model"] == "served" and sent["max_tokens"] == pages.MAX_TOKENS
    assert sent["messages"][0]["content"][1]["text"] == pages.DOTS_PROMPT


@pytest.mark.parametrize("resident,named", [(READER, "dots-ocr"), ("dots-ocr", None)])
def test_the_old_name_is_the_same_reader_and_reloads_nothing(
    served: Any, auth: dict[str, str], resident: str, named: str | None
) -> None:
    client, seen = served(resident)
    response = client.post("/v1/ocr", headers=auth,
                           json={"image": PAGE, "model": named, "queue": False})
    assert response.status_code == 200, response.text
    assert response.json()["model"] == resident and len(seen) == 1


@pytest.mark.parametrize("answer,finish,truncated", [
    ('[{"bbox": [1', "length", True), ("I cannot", "stop", False),
    ('[{"bbox": [1, 2, 3], "category": "Text"}]', "stop", False),
])
def test_a_page_that_is_not_a_layout_says_so(
    served: Any, auth: dict[str, str], answer: str, finish: str, truncated: bool
) -> None:
    client, _ = served(answer=answer, finish=finish)
    body = client.post("/v1/ocr", headers=auth, json={"image": PAGE}).json()
    assert body["regions"] is None and body["problem"] and body["raw"] == answer
    assert body["truncated"] is truncated


@pytest.mark.parametrize("sent,code", [
    ({"image": "%%"}, "invalid_request"),
    ({"image": base64.b64encode(b"%PDF-1.7 not an image").decode()}, "invalid_request"),
    ({"image": PAGE, "model": "qwen3.5-9b"}, "model_not_for_verb"),
])
def test_refusals_reach_no_engine(
    served: Any, auth: dict[str, str], sent: dict[str, str], code: str
) -> None:
    client, seen = served()
    response = client.post("/v1/ocr", headers=auth, json=sent)
    assert response.status_code == 400 and response.json()["error"]["code"] == code
    assert seen == []


def test_ocr_is_a_verb_on_resolve_info_and_sessions(served: Any, auth: dict[str, str]) -> None:
    client, _ = served()
    found = client.get("/v1/resolve", headers=auth, params={"verb": "ocr"}).json()
    assert found["refused"] is None and found["model"] == READER and found["door"] == "POST /v1/ocr"
    capped = client.get("/v1/resolve", headers=auth, params={"verb": "ocr", "max_params_b": "4"}).json()
    assert capped["refused"]["code"] == "verb_not_sized"
    row = client.get("/v1/info", headers=auth).json()["verbs"]["ocr"]
    assert row["registered"] == READER and row["route"] == "POST /v1/ocr"
    ticket = client.post("/v1/queue/sessions", headers=auth, json={"act": "read-book", "verb": "ocr"})
    assert ticket.status_code == 202, ticket.text
    assert ticket.json()["model"] == READER


def test_boxes_come_back_in_the_sent_images_pixels() -> None:
    assert ocr.model_frame(1400, 2128) == (1400, 2128)
    width, height = 4000, 6000
    frame = ocr.model_frame(width, height)
    assert frame[0] * frame[1] <= pages.MAX_PIXELS and frame[0] % 28 == frame[1] % 28 == 0
    answer = json.dumps([{"bbox": [0, 0, *frame], "category": "Text", "text": "x"}])
    (region,) = ocr.parse_regions(f"```json\n{answer}\n```", width, height)
    assert region.box == [0, 0, width, height]


def test_a_jpegs_size_is_read_from_its_header() -> None:
    raw = (b"\xff\xd8\xff\xe0\x00\x04ab" + b"\xff\xc0\x00\x11\x08"
           + (900).to_bytes(2, "big") + (600).to_bytes(2, "big") + b"\x03" * 8)
    assert ocr.image_size(raw) == (600, 900)

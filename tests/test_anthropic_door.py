"""The Anthropic Messages door (crucible/api/routes/anthropic.py): a llama-server model asked
the way Claude Code asks Claude, relayed as sent; every other engine and every upstream refused
by name before anything waits or loads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crucible.api.routes.anthropic import refuse_an_engine_without_messages
from crucible.errors import ApiError

from .fake_engine import FakeEngine
from .test_llama_llguidance import MODEL, bside_resident  # noqa: F401 - a fixture used here
from .test_llm_api import (
    engines,  # noqa: F401 - a fixture this module uses
    fake_env,  # noqa: F401 - a fixture this module uses
    idle_card,  # noqa: F401 - a fixture this module uses
    llm_client,  # noqa: F401 - a fixture this module uses
)

MESSAGES = "/anthropic/v1/messages"
COUNT = "/anthropic/v1/messages/count_tokens"
HELLO = [{"role": "user", "content": "hello"}]


def test_a_llama_server_model_passes_and_a_vllm_one_is_refused_by_name() -> None:
    refuse_an_engine_without_messages(MODEL, "cuda-linux")
    with pytest.raises(ApiError) as caught:
        refuse_an_engine_without_messages("qwen3.5-9b", "cuda-linux")
    assert caught.value.code == "messages_not_served"
    assert caught.value.details["engine"] == "vllm"


def test_the_door_is_behind_the_token(llm_client: TestClient) -> None:  # noqa: F811
    response = llm_client.post(MESSAGES, json={"model": MODEL, "messages": HELLO})
    assert response.status_code == 401


def test_a_request_without_a_model_is_refused(
    llm_client: TestClient, auth: dict[str, str]  # noqa: F811
) -> None:
    response = llm_client.post(MESSAGES, headers=auth, json={"messages": HELLO})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "model_required"


def test_an_upstream_model_is_refused_before_anything_loads(
    llm_client: TestClient, auth: dict[str, str], engines: list[FakeEngine]  # noqa: F811
) -> None:
    response = llm_client.post(
        MESSAGES, headers=auth, json={"model": "anthropic/claude-x", "messages": HELLO}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "messages_upstream_not_served"
    assert engines == []


def test_a_vllm_model_is_refused_before_anything_loads(
    llm_client: TestClient, auth: dict[str, str], engines: list[FakeEngine]  # noqa: F811
) -> None:
    response = llm_client.post(
        MESSAGES, headers=auth, json={"model": "qwen3.5-9b", "messages": HELLO}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "messages_not_served"
    assert engines == []


def test_a_message_is_relayed_with_the_engine_s_name_and_answered_with_crucible_s(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
) -> None:
    response = llm_client.post(
        MESSAGES, headers=auth, json={"model": MODEL, "max_tokens": 50, "messages": HELLO}
    )
    assert response.status_code == 200, response.text
    sent = bside_resident.last_request
    assert sent is not None and sent["messages"] == HELLO
    assert bside_resident.messages_paths == ["/v1/messages"]
    answer = response.json()
    assert answer["model"] == MODEL
    assert answer["content"] == [{"type": "text", "text": "forged in the fake"}]


def test_a_streamed_message_is_relayed_as_anthropic_s_events(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
) -> None:
    with llm_client.stream(
        "POST", MESSAGES, headers=auth,
        json={"model": MODEL, "max_tokens": 50, "messages": HELLO, "stream": True},
    ) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())
    events = [line[len("event: "):] for line in text.splitlines() if line.startswith("event: ")]
    assert events == [
        "message_start", "content_block_start", "content_block_delta",
        "content_block_stop", "message_delta", "message_stop",
    ]
    deltas = [
        json.loads(line[len("data: "):])
        for line in text.splitlines()
        if line.startswith("data: ") and "text_delta" in line
    ]
    assert deltas[0]["delta"]["text"] == "forged in the fake"


def test_the_queue_member_is_crucible_s_and_never_reaches_the_engine(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
) -> None:
    response = llm_client.post(
        MESSAGES, headers=auth,
        json={"model": MODEL, "messages": HELLO, "queue": {"max_wait_s": 60}},
    )
    assert response.status_code == 200, response.text
    assert "queue" not in (bside_resident.last_request or {})


def test_a_count_is_answered_by_the_resident_engine(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
) -> None:
    response = llm_client.post(COUNT, headers=auth, json={"model": MODEL, "messages": HELLO})
    assert response.status_code == 200, response.text
    assert response.json() == {"input_tokens": 7}
    assert bside_resident.messages_paths == ["/v1/messages/count_tokens"]


def test_a_count_never_loads_a_model(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    home: Path,
    engines: list[FakeEngine],  # noqa: F811
) -> None:
    response = llm_client.post(COUNT, headers=auth, json={"model": MODEL, "messages": HELLO})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "model_not_resident"
    assert engines == []


def test_a_message_keeps_its_model_warm_for_the_next_turn(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
) -> None:
    response = llm_client.post(MESSAGES, headers=auth, json={"model": MODEL, "messages": HELLO})
    assert response.status_code == 200, response.text
    held = llm_client.app.state.settlement.holder()
    assert held is not None and held.fact == "a warm hold"
    assert held.details["model"] == MODEL
    resident = llm_client.app.state.residency.resident
    assert resident is not None and resident.id == MODEL

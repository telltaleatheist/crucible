"""Residency leases (POST /v1/holds; settle.Settlement leases). Owen, 2026-12-05: "the goal is to
never have a stray model sitting in memory unless its intended by the user" and "if the calling
program closes then it should bring the model down"."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from fastapi.testclient import TestClient

from .fake_engine import FakeEngine
from .test_llama_llguidance import MODEL, bside_resident  # noqa: F401 - a fixture used here
from .test_llm_api import (
    engines,  # noqa: F401 - a fixture this module uses
    fake_env,  # noqa: F401 - a fixture this module uses
    fake_weights,  # noqa: F401 - a fixture this module uses
    idle_card,  # noqa: F401 - a fixture this module uses
    llm_client,  # noqa: F401 - a fixture this module uses
    run_job,
)

OTHER = "qwen3.5-9b"
HELLO = [{"role": "user", "content": "hi"}]


def _resident(client: TestClient) -> str | None:
    resident = client.app.state.residency.resident
    return None if resident is None else resident.id


def _hold(http: TestClient, auth: dict[str, str], **body: object) -> str:
    response = http.post("/v1/holds", headers=auth, json={"model": MODEL, **body})
    assert response.status_code == 201, response.text
    return response.json()["hold_id"]


def _chat(client: TestClient, auth: dict[str, str], model: str = MODEL) -> None:
    response = client.post(
        "/anthropic/v1/messages", headers=auth, json={"model": model, "messages": HELLO}
    ) if model == MODEL else client.post(
        "/openai/v1/chat/completions", headers=auth, json={"model": model, "messages": HELLO}
    )
    assert response.status_code == 200, response.text


def _wait_until(check: Callable[[], bool], seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.1)
    return check()


def test_without_a_lease_a_messages_request_settles_like_a_chat(
    llm_client: TestClient, auth: dict[str, str], bside_resident: FakeEngine,  # noqa: F811
) -> None:
    _chat(llm_client, auth)
    assert _wait_until(lambda: _resident(llm_client) is None)


def test_a_lease_keeps_the_model_after_its_calls(
    llm_client: TestClient, auth: dict[str, str], bside_resident: FakeEngine,  # noqa: F811
) -> None:
    _hold(llm_client, auth, client="claude-qwen")
    _chat(llm_client, auth)
    time.sleep(0.5)
    assert _resident(llm_client) == MODEL
    held = llm_client.app.state.settlement.holder()
    assert held is not None and held.fact == "a lease" and "claude-qwen" in held.who


def test_releasing_the_last_lease_unloads(
    llm_client: TestClient, auth: dict[str, str], bside_resident: FakeEngine,  # noqa: F811
) -> None:
    hold = _hold(llm_client, auth)
    _chat(llm_client, auth)
    response = llm_client.delete(f"/v1/holds/{hold}", headers=auth)
    assert response.status_code == 200, response.text
    assert _wait_until(lambda: _resident(llm_client) is None)


def test_two_leases_keep_it_until_both_end(
    llm_client: TestClient, auth: dict[str, str], bside_resident: FakeEngine,  # noqa: F811
) -> None:
    first, second = _hold(llm_client, auth), _hold(llm_client, auth)
    _chat(llm_client, auth)
    llm_client.delete(f"/v1/holds/{first}", headers=auth)
    time.sleep(0.5)
    assert _resident(llm_client) == MODEL
    llm_client.delete(f"/v1/holds/{second}", headers=auth)
    assert _wait_until(lambda: _resident(llm_client) is None)


def test_a_lease_not_renewed_lapses_and_the_model_comes_down(
    llm_client: TestClient, auth: dict[str, str], bside_resident: FakeEngine,  # noqa: F811
) -> None:
    settlement = llm_client.app.state.settlement
    lease = settlement.open_lease(MODEL, "a client that died", 0.5)
    _chat(llm_client, auth)
    assert _wait_until(lambda: _resident(llm_client) is None)
    assert settlement.renew_lease(lease.id) is None
    response = llm_client.post(f"/v1/holds/{lease.id}", headers=auth)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "hold_not_found"


def test_renewing_keeps_a_short_lease_alive(
    llm_client: TestClient, auth: dict[str, str], bside_resident: FakeEngine,  # noqa: F811
) -> None:
    settlement = llm_client.app.state.settlement
    lease = settlement.open_lease(MODEL, "a live client", 1.0)
    _chat(llm_client, auth)
    for _ in range(4):
        time.sleep(0.5)
        assert settlement.renew_lease(lease.id) is not None
    assert _resident(llm_client) == MODEL


def test_an_unload_job_ends_every_lease_and_unloads(
    llm_client: TestClient, auth: dict[str, str], bside_resident: FakeEngine,  # noqa: F811
) -> None:
    _hold(llm_client, auth)
    _hold(llm_client, auth)
    _chat(llm_client, auth)
    run_job(llm_client, auth, type="unload-model", model=MODEL)
    assert _resident(llm_client) is None
    assert llm_client.get("/v1/holds", headers=auth).json() == {"holds": []}


def test_a_job_for_another_model_takes_the_card_from_a_leased_one(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights(OTHER)
    _hold(llm_client, auth)
    _chat(llm_client, auth)
    run_job(llm_client, auth, type="load-model", model=OTHER)
    assert _resident(llm_client) == OTHER


def test_a_chat_for_another_model_takes_the_card_from_a_leased_one(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights(OTHER)
    _hold(llm_client, auth)
    _chat(llm_client, auth)
    response = llm_client.post(
        "/openai/v1/chat/completions", headers=auth, json={"model": OTHER, "messages": HELLO}
    )
    assert response.status_code == 200, response.text
    assert _resident(llm_client) != MODEL


def test_a_lease_on_an_unknown_model_is_refused(
    llm_client: TestClient, auth: dict[str, str],  # noqa: F811
) -> None:
    response = llm_client.post("/v1/holds", headers=auth, json={"model": "no-such-model"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_model"


def test_the_door_is_behind_the_token(llm_client: TestClient) -> None:  # noqa: F811
    assert llm_client.post("/v1/holds", json={"model": MODEL}).status_code == 401

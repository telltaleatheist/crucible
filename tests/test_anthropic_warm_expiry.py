"""The Messages door's warm hold ends: with nothing else on the card, the model is unloaded
when the hold runs out (owens-pc, 2026-12-05: Qwen4 sat on the card for 9 hours after its last
request)."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from crucible.api.routes import anthropic

from .fake_engine import FakeEngine
from .test_llama_llguidance import MODEL, bside_resident  # noqa: F401 - a fixture used here
from .test_llm_api import (
    engines,  # noqa: F401 - a fixture this module uses
    fake_env,  # noqa: F401 - a fixture this module uses
    idle_card,  # noqa: F401 - a fixture this module uses
    llm_client,  # noqa: F401 - a fixture this module uses
)


def test_the_model_is_unloaded_when_the_warm_hold_runs_out(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
    monkeypatch,
) -> None:
    monkeypatch.setattr(anthropic, "MESSAGES_WARM_SECONDS", 0.5)
    response = llm_client.post(
        "/anthropic/v1/messages", headers=auth,
        json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 200, response.text
    residency = llm_client.app.state.residency
    deadline = time.monotonic() + 10
    while residency.resident is not None and time.monotonic() < deadline:
        time.sleep(0.2)
    settlement = llm_client.app.state.settlement
    held = settlement.holder()
    assert residency.resident is None, (
        f"still resident; holder says {held}; claim {residency.claimed_by!r}; "
        f"ran out {settlement.warm_ran_out()}; warm {settlement._warm}"
    )

"""A whole (unstreamed) answer from this server's own engine has no read limit
(proxy.LOCAL_ANSWER_TIMEOUT): the engine may read a long prompt for longer than the client's
read timeout before its first byte. On owens-mac-studio, 2026-12-05, a 900K-token Qwen4 prompt
was cut off at 900 s, 60 % read, with a 502."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from .fake_engine import FakeEngine
from .test_llama_llguidance import MODEL, bside_resident  # noqa: F401 - a fixture used here
from .test_llm_api import (
    engines,  # noqa: F401 - a fixture this module uses
    fake_env,  # noqa: F401 - a fixture this module uses
    idle_card,  # noqa: F401 - a fixture this module uses
    llm_client,  # noqa: F401 - a fixture this module uses
)

HELLO = [{"role": "user", "content": "hello"}]


def _short_read_client(client: TestClient) -> None:
    client.app.state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=0.3, write=5.0, pool=5.0)
    )


def test_a_slow_whole_message_is_waited_for(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
) -> None:
    _short_read_client(llm_client)
    bside_resident._handler.answer_delay = 1.0
    response = llm_client.post(
        "/anthropic/v1/messages", headers=auth, json={"model": MODEL, "messages": HELLO}
    )
    assert response.status_code == 200, response.text


def test_a_slow_whole_chat_is_waited_for(
    llm_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    bside_resident: FakeEngine,  # noqa: F811
) -> None:
    _short_read_client(llm_client)
    bside_resident._handler.answer_delay = 1.0
    response = llm_client.post(
        "/openai/v1/chat/completions", headers=auth,
        json={"model": MODEL, "messages": HELLO, "chat_template_kwargs": {"enable_thinking": False}},
    )
    assert response.status_code == 200, response.text

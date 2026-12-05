"""A model removed on a machine stays removed (crucible/removedmodels.py, decision #377).

Owen, 2026-12-05: "some people who use crucible might still want the 27b. it should just
say the package isnt available. like if they called cogito 14b. thats not available on the
system, so it should tell them that".
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

from crucible import weights
from crucible.cli import weights as weights_cli
from crucible.config import load_config
from crucible.errors import ConfigError
from crucible.verdict import decide_all

from .conftest import FAKE_BACKEND
from .test_llm_api import fake_env  # noqa: F401  (a fixture)
from .test_settings_api import decided
from .test_tasks_api import pulled, run  # noqa: F401  (pulled is a fixture)

MODEL = "qwen3.5-9b"
LARGEST = "qwen4-35b-a3b"
THREE_NINETY_TI = 25_757_220_864


def catalog_row(client: TestClient, auth: dict[str, str], model: str) -> dict[str, Any]:
    rows = client.get("/v1/catalog", headers=auth).json()["rows"]
    return next(r for r in rows if r["kind"] == "model" and r["id"] == model)


def remove(client: TestClient, auth: dict[str, str], model: str) -> None:
    response = client.delete(f"/v1/catalog/model/{model}", headers=auth)
    assert response.status_code == 204, response.text


def generate_pick(client: TestClient, auth: dict[str, str]) -> str:
    rows = client.get("/v1/capability", headers=auth).json()["classes"]
    return next(r for r in rows if r["capability"] == "generate")["selected"]


def test_removing_a_model_records_it_and_the_catalog_still_lists_it(
    client: TestClient,
    auth: dict[str, str],
    home: Path,
    fake_weights: Callable[[str], Path],
) -> None:
    fake_weights(MODEL)
    assert catalog_row(client, auth, MODEL)["removed_here"] is False

    remove(client, auth, MODEL)

    assert load_config(home).removed_models == frozenset({MODEL})
    row = catalog_row(client, auth, MODEL)
    assert row["installed"] is False
    assert row["removed_here"] is True
    others = client.get("/v1/catalog", headers=auth).json()["rows"]
    assert [r["id"] for r in others if r["removed_here"]] == [MODEL]
    assert '"qwen3.5-9b"' in (home / "config.toml").read_text(encoding="utf-8")


def test_a_request_naming_a_removed_model_is_not_installed_and_pulls_nothing(
    make_client: Callable[..., TestClient],
    auth: dict[str, str],
    fake_env: Path,  # noqa: F811
    fake_weights: Callable[[str], Path],
) -> None:
    fake_weights(MODEL)
    with make_client(enable_llm=True) as client:
        remove(client, auth, MODEL)
        response = client.post(
            "/v1/jobs", headers=auth, json={"type": "load-model", "model": MODEL}
        )
        assert response.status_code == 409, response.text
        error = response.json()["error"]
        assert error["code"] == "model_not_installed"
        assert "not installed on this machine" in error["message"]
        assert f"crucible models pull {MODEL}" in error["message"]
        assert error["details"]["removed_here"] is True
        assert client.app.state.tasks.running is None, "nothing may start downloading"


def test_a_model_never_removed_is_still_pulled_on_submit(
    make_client: Callable[..., TestClient],
    auth: dict[str, str],
    fake_env: Path,  # noqa: F811
) -> None:
    with make_client(enable_llm=True) as client:
        response = client.post(
            "/v1/jobs", headers=auth, json={"type": "load-model", "model": MODEL}
        )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "installing"


def test_the_automatic_picks_skip_a_removed_model_and_a_choice_of_one_stands() -> None:
    def picks(**options: Any) -> dict[str, Any]:
        return {
            d.capability: d
            for d in decide_all(
                "cuda-linux",
                total_bytes=THREE_NINETY_TI,
                desktop_allowance_bytes=int(2.5 * 1024**3),
                gpu_vendor="nvidia",
                audio_low_vram=False,
                **options,
            )
        }

    before = picks(chosen={})
    assert before["generate"].selected == LARGEST
    after = picks(chosen={}, removed=frozenset({LARGEST, MODEL}))
    assert after["generate"].selected not in {LARGEST, MODEL, None}
    assert after["decide"].selected not in {LARGEST, MODEL, None}
    for decision in after.values():
        assert decision.selected not in {LARGEST, MODEL}
    chosen = picks(chosen={"generate": LARGEST}, removed=frozenset({LARGEST}))
    assert chosen["generate"].selected == LARGEST


def test_removing_the_largest_re_records_generate_and_a_pull_restores_it(
    make_client: Callable[..., TestClient],
    auth: dict[str, str],
    home: Path,
    fake_weights: Callable[[str], Path],
    pulled: list[tuple[str, str]],  # noqa: F811
) -> None:
    (fake_weights(LARGEST) / "Qwen4-35B-A3B-IQ4_XS.gguf").write_bytes(b"gguf")
    with make_client(enable_llm=True, capability=decided()) as client:
        assert generate_pick(client, auth) == LARGEST
        remove(client, auth, LARGEST)
        assert generate_pick(client, auth) != LARGEST
        assert load_config(home).capability.row("generate").selected != LARGEST

        events = run(client, auth, {"type": "pull", "kind": "model", "id": LARGEST})
        assert events[-1]["event"] == "done"
        assert pulled == [("model", LARGEST)]
        assert load_config(home).removed_models == frozenset()
        assert catalog_row(client, auth, LARGEST)["removed_here"] is False
        assert generate_pick(client, auth) == LARGEST


def test_crucible_models_pull_clears_the_mark_without_downloading_anything(
    client: TestClient,
    auth: dict[str, str],
    home: Path,
    fake_weights: Callable[[str], Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_weights(MODEL)
    remove(client, auth, MODEL)
    assert load_config(home).removed_models == frozenset({MODEL})

    class Pulled:
        bytes = 1
        path = home / "models" / MODEL / FAKE_BACKEND.kind

    seen: list[str] = []

    def fake_pull(_config: Any, manifest: Any, _spec: Any, **_: Any) -> Pulled:
        seen.append(manifest.id)
        return Pulled()

    monkeypatch.setattr(weights, "pull", fake_pull)
    monkeypatch.setattr(weights_cli.common, "here", lambda: (load_config(home), FAKE_BACKEND))
    code = weights_cli._cmd_models_pull(
        argparse.Namespace(model=MODEL, force=False, form=None)
    )
    assert code == 0
    assert seen == [MODEL]
    assert load_config(home).removed_models == frozenset()
    assert "was removed here before" in capsys.readouterr().out


def test_a_malformed_removed_list_is_refused_by_name(home: Path, client: TestClient) -> None:
    path = home / "config.toml"
    path.write_text(
        path.read_text(encoding="utf-8") + '\n[catalog]\nremoved_models = "qwen3.5-9b"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="removed_models must be a list"):
        load_config(home)

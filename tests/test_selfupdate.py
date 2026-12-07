from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import updatekit
from crucible import selfupdate

# CRU-37: the server says when a newer Crucible is out, from the apps catalog (updatekit).

REPO = Path(__file__).resolve().parents[1]


def _catalog() -> updatekit.Catalog:
    import json

    return updatekit.read(json.loads((REPO / "catalog" / "apps.json").read_text()))


def _release(tag: str) -> dict[str, Any]:
    return {"tag_name": tag, "body": f"what changed in {tag}", "html_url": f"https://p/{tag}",
            "assets": [{"name": n, "browser_download_url": f"https://d/{tag}/{n}"}
                       for n in ("install.ps1", "install.sh", "SHA256SUMS")]}


def _checker(listed: list[dict[str, Any]]):
    import json

    def check(catalog: Any, key: str, current: str, platform_key: Any = None) -> Any:
        return updatekit.check(catalog, key, current, platform_key=platform_key,
                               get=lambda url, headers: json.dumps(listed).encode())
    return check


def _updater(tmp_path: Path, version: str, listed: list[dict[str, Any]], **options: Any):
    return selfupdate.SelfUpdate(
        tmp_path, version=version, checkout=False, sources=("https://catalog",),
        fetch=lambda sources, cache: (_catalog(), sources[0]), check=_checker(listed),
        platform=("windows", "x64"), **options,
    )


def test_an_older_machine_sees_the_newer_release_and_every_note_between(tmp_path: Path) -> None:
    state = _updater(tmp_path, "2.0.75", [_release("v2.0.77"), _release("v2.0.76"),
                                          _release("v2.0.75")]).check_now()
    assert state["available"] is True and state["latest"] == "2.0.77"
    assert [n["version"] for n in state["notes"]] == ["2.0.77", "2.0.76"]
    assert state["error"] is None and state["source"] == "https://catalog"


def test_a_current_machine_shows_nothing_to_do(tmp_path: Path) -> None:
    state = _updater(tmp_path, "2.0.77", [_release("v2.0.77")]).check_now()
    assert state["available"] is False and state["latest"] == "2.0.77" and state["notes"] == []


def test_a_failed_check_keeps_the_last_answer_and_says_why(tmp_path: Path) -> None:
    updater = _updater(tmp_path, "2.0.75", [_release("v2.0.77")])
    updater.check_now()

    def down(sources: Any, cache: Any) -> Any:
        raise updatekit.CatalogError("no catalog could be read: offline")

    updater._fetch = down
    state = updater.check_now()
    assert state["available"] is True and "offline" in state["error"]


def test_a_checkout_says_so_and_offers_nothing(tmp_path: Path) -> None:
    updater = selfupdate.SelfUpdate(tmp_path, checkout=True,
                                    fetch=lambda *a: pytest.fail("no network for a checkout"))
    state = updater.check_now()
    assert state["checkout"] is True and state["available"] is False
    assert "git checkout" in state["error"]
    assert selfupdate.from_checkout(REPO / "crucible" / "selfupdate.py") is True


def test_the_catalogs_come_from_config_or_the_built_in_list(tmp_path: Path) -> None:
    assert selfupdate.catalogs(tmp_path) == selfupdate.DEFAULT_CATALOGS
    (tmp_path / "config.toml").write_text('[update]\ncatalogs = ["https://elsewhere/c.json"]\n')
    assert selfupdate.catalogs(tmp_path) == ("https://elsewhere/c.json",)
    assert selfupdate.DEFAULT_CATALOGS[0] == "https://owenmorgan.com/apps/catalog.json"


def test_the_server_answers_get_update(make_client: Any, auth: dict[str, str]) -> None:
    with make_client() as client:
        answer = client.get("/v1/update", headers=auth)
        assert answer.status_code == 200, answer.text
        assert answer.json()["checkout"] is True  # the tests run from the checkout

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import updatekit
from updatekit import __main__ as cli
from updatekit import releases

# CRU-43: home.kind, app.homes and static homes, as app-updater v0.3.0 reads them.

CATALOG: dict[str, Any] = {
    "catalog": 1, "revision": 7,
    "homes": [
        {"key": "gh", "kind": "github", "order": 1,
         "releases": "https://api.github.com/repos/o/{repo}/releases?per_page={count}"},
        {"key": "site", "kind": "static", "order": 2,
         "releases": "https://owenmorgan.com/apps/{repo}/releases.json"},
        {"key": "forge", "kind": "something-new", "order": 3,
         "releases": "https://git.example/api/v1/repos/o/{repo}/releases"},
    ],
    "catalog_sources": ["https://owenmorgan.com/apps/catalog.json"],
    "apps": [
        {"key": "crucible", "name": "Crucible", "repo": "crucible",
         "files": {"mac": "install.sh"}},
        {"key": "notes", "name": "Notes", "repo": "notes", "homes": ["site", "gh", "gone"],
         "files": {"mac": "Notes-{version}.dmg"}},
    ],
}


def _list(tag: str, *names: str, prerelease: bool = False, base: str = "") -> bytes:
    return json.dumps([{"tag_name": tag, "prerelease": prerelease, "assets": [
        {"name": name, "browser_download_url": base + name} for name in names]}]).encode()


def test_kind_and_app_homes_pass_the_checker_with_notes_never_problems(tmp_path: Path, capsys: Any) -> None:
    assert updatekit.problems(CATALOG) == []
    said = updatekit.notes(CATALOG)
    assert any("something-new" in note for note in said)
    assert any("'gone'" in note for note in said)
    path = tmp_path / "apps.json"
    path.write_text(json.dumps(CATALOG), encoding="utf-8")
    assert cli.main(["catalog", "check", str(path)]) == 0
    assert "revision 7, 2 app(s)" in capsys.readouterr().out


def test_an_app_s_homes_are_asked_in_its_own_order_skipping_unknown_keys() -> None:
    catalog = updatekit.read(CATALOG)
    assert catalog.homes[0].kind == "github"
    assert [home.key for home in catalog.homes_of(catalog.app("notes"))] == ["site", "gh"]
    assert [home.key for home in catalog.homes_of(catalog.app("crucible"))] == ["gh", "site", "forge"]


def test_a_static_home_s_relative_addresses_are_read_against_its_list() -> None:
    catalog = updatekit.read(CATALOG)
    asked: list[str] = []

    def get(url: str, headers: dict[str, str]) -> bytes:
        asked.append(url)
        if "owenmorgan.com" in url:
            return _list("v1.4.0", "Notes-1.4.0.dmg", "SHA256SUMS", base="files/")
        return _list("v1.5.0", "Notes-1.5.0.dmg", "SHA256SUMS", prerelease=True)

    found = releases.check(catalog, "notes", "1.3.0", get=get, platform_key=("mac", "arm64"))
    assert asked[0] == "https://owenmorgan.com/apps/notes/releases.json"
    assert found.available and found.newest.version == "1.4.0"
    assert found.sources[0].file_url == "https://owenmorgan.com/apps/notes/files/Notes-1.4.0.dmg"
    assert found.skipped == "v1.5.0: a prerelease"


def test_a_release_without_this_machine_s_file_is_named_as_skipped() -> None:
    catalog = updatekit.read(CATALOG)

    def get(url: str, headers: dict[str, str]) -> bytes:
        return json.dumps([
            {"tag_name": "v2.1.0", "assets": [{"name": "SHA256SUMS", "browser_download_url": "x"}]},
            {"tag_name": "v2.0.0", "assets": [
                {"name": "install.sh", "browser_download_url": "https://x/install.sh"},
                {"name": "SHA256SUMS", "browser_download_url": "https://x/SHA256SUMS"}]},
        ]).encode()

    found = releases.check(catalog, "crucible", "1.0.0", get=get, platform_key=("mac", "arm64"))
    assert found.newest.version == "2.0.0"
    assert found.skipped == "v2.1.0: it carries no install.sh"


def test_ten_releases_are_asked_for() -> None:
    assert updatekit.read(CATALOG).homes[0].address("crucible").endswith("per_page=10")

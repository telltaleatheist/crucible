from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import updatekit  # noqa: E402
from updatekit import catalog as cat  # noqa: E402
from updatekit import install, releases, runner  # noqa: E402

REPO_CATALOG = Path(__file__).resolve().parents[2] / "catalog" / "apps.json"
GH = "https://api.github.com/repos/telltaleatheist/{repo}/releases?per_page={count}"


def document() -> dict[str, Any]:
    return json.loads(REPO_CATALOG.read_text(encoding="utf-8"))


# ---- the catalog --------------------------------------------------------------------------


def test_the_repo_catalog_passes_its_checker_with_crucible_and_bookforge() -> None:
    assert cat.problems(document()) == []
    read = cat.read(document())
    assert {"crucible", "bookforge"} <= set(read.apps)
    assert read.homes[0].address("crucible") == (
        "https://api.github.com/repos/telltaleatheist/crucible/releases?per_page=30"
    )


def test_an_app_is_one_entry_with_no_code_change() -> None:
    changed = copy.deepcopy(document())
    changed["apps"].append({"key": "dummy", "name": "Dummy", "repo": "dummy-releases",
                            "files": {"linux": "Dummy-{version}.AppImage"}})
    assert cat.problems(changed) == []
    app = cat.read(changed).app("dummy")
    assert app.tag_prefix == "v"  # the default
    assert cat.fill(app.file_pattern("linux", "x64"), "v1.2.3", "1.2.3") == "Dummy-1.2.3.AppImage"


def test_a_platform_s_file_is_os_arch_first_then_os() -> None:
    app = cat.read(document()).app("bookforge")
    assert app.file_pattern("mac", "arm64") == "BookForge-v{version}-mac-arm64.dmg"
    assert app.file_pattern("mac", "x64") is None
    assert cat.read(document()).app("crucible").file_pattern("windows", "x64") == "install.ps1"


@pytest.mark.parametrize(("change", "said"), [
    (lambda d: d.update(catalog=2), '"catalog" must be 1'),
    (lambda d: d["apps"].append(dict(d["apps"][0])), "used twice"),
    (lambda d: d["apps"][0]["files"].update({"amiga": "x"}), "'amiga'"),
    (lambda d: d["apps"][0]["files"].update({"linux": "x-{date}.sh"}), "only {tag} and {version}"),
    (lambda d: d["apps"][0]["files"].update({"linux": "dir/x.sh"}), "plain file name"),
    (lambda d: d.update(homes=[{"key": "gh", "releases": "http://x/{repo}"}]), "https"),
    (lambda d: d["apps"][0].pop("repo"), "repo is missing"),
])
def test_the_checker_names_what_is_wrong(change: Any, said: str) -> None:
    broken = copy.deepcopy(document())
    change(broken)
    assert any(said in problem for problem in cat.problems(broken)), cat.problems(broken)


def test_the_catalog_comes_from_the_first_source_that_reads_and_else_the_last_good_copy(
    tmp_path: Path,
) -> None:
    good = json.dumps(document()).encode()
    cache = tmp_path / "catalog.json"

    def get(url: str) -> bytes:
        if "first" in url:
            raise OSError("down")
        return good

    found, source = cat.fetch(["https://first/x", "https://second/x"], cache, get=get)
    assert source == "https://second/x" and cache.read_bytes() == good

    def down(url: str) -> bytes:
        raise OSError("down")

    found, source = cat.fetch(["https://first/x"], cache, get=down)
    assert "last good copy" in source and "crucible" in found.apps
    with pytest.raises(cat.CatalogError):
        cat.fetch(["https://first/x"], tmp_path / "none.json", get=down)


def test_the_platform_is_named_as_the_catalog_names_it() -> None:
    assert cat.this_platform("win32", "AMD64") == ("windows", "x64")
    assert cat.this_platform("darwin", "arm64") == ("mac", "arm64")
    assert cat.this_platform("linux", "aarch64") == ("linux", "arm64")


# ---- the check ------------------------------------------------------------------------------


def _release(tag: str, *, files: tuple[str, ...] = ("install.ps1", "SHA256SUMS"),
             prerelease: bool = False, draft: bool = False) -> dict[str, Any]:
    return {"tag_name": tag, "body": f"notes {tag}", "html_url": f"https://page/{tag}",
            "draft": draft, "prerelease": prerelease,
            "assets": [{"name": name, "browser_download_url": f"https://dl/{tag}/{name}"}
                       for name in files]}


def _catalog() -> cat.Catalog:
    return cat.read(document())


def _answer(listed: list[dict[str, Any]]):
    def get(url: str, headers: dict[str, str]) -> bytes:
        return json.dumps(listed).encode()
    return get


def test_the_newest_full_release_with_the_file_and_sums_is_offered() -> None:
    listed = [
        _release("v2.0.80", prerelease=True),                     # a candidate: never
        _release("v2.0.79", files=("install.ps1",)),             # no SHA256SUMS: not installable
        _release("v2.0.78"),
        _release("v2.0.77-rc1"),                                 # not prefix + X.Y.Z
        _release("v2.0.76"),
        _release("v2.0.75"),
    ]
    found = releases.check(_catalog(), "crucible", "2.0.75", get=_answer(listed),
                           platform_key=("windows", "x64"))
    assert found.kind == "newer" and found.available
    assert found.newest.tag == "v2.0.78" and found.newest.version == "2.0.78"
    assert [r.tag for r in found.newer] == ["v2.0.78", "v2.0.76"]
    assert found.sources[0].file_url == "https://dl/v2.0.78/install.ps1"
    assert found.sources[0].sums_url == "https://dl/v2.0.78/SHA256SUMS"


def test_the_same_or_an_older_release_is_up_to_date_and_a_build_counts_as_its_release() -> None:
    listed = [_release("v2.0.75")]
    assert releases.check(_catalog(), "crucible", "2.0.75+g1234", get=_answer(listed),
                          platform_key=("windows", "x64")).kind == "up-to-date"
    assert releases.check(_catalog(), "crucible", "2.0.76", get=_answer(listed),
                          platform_key=("windows", "x64")).kind == "up-to-date"
    assert releases.version_of("v", "v10.0.0") > releases.version_of("v", "v9.9.9")  # type: ignore[operator]


def test_no_home_answering_is_a_failed_check() -> None:
    def down(url: str, headers: dict[str, str]) -> bytes:
        raise OSError("no network")

    found = releases.check(_catalog(), "crucible", "2.0.75", get=down, platform_key=("mac", "arm64"))
    assert found.kind == "failed" and "no network" in found.words


def test_a_token_reaches_private_repos_on_github_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UPDATEKIT_GITHUB_TOKEN", "t0k")
    assert releases._headers("https://api.github.com/x")["Authorization"] == "Bearer t0k"
    assert "Authorization" not in releases._headers("https://git.example/x")


# ---- the install ----------------------------------------------------------------------------


BODY = b"#!/bin/sh\necho installing\n"


def _found() -> updatekit.UpdateCheck:
    release = updatekit.Release("v2.0.78", "2.0.78", "notes", "page",
                                {"install.sh": "https://dl/install.sh", "SHA256SUMS": "https://dl/SUMS"})
    source = updatekit.Source("gh", "install.sh", "https://dl/install.sh", "https://dl/SUMS")
    return updatekit.UpdateCheck("newer", "out", release, (source,), (release,))


def _downloads(body: bytes, sums: str):
    def download(url: str) -> bytes:
        return sums.encode() if url.endswith("SUMS") else body
    return download


def test_sums_lines_read_both_forms() -> None:
    sums = f"{'a' * 64}  install.sh\n{'B' * 64} *install.ps1\n"
    assert updatekit.sums_line(sums, "install.sh") == "a" * 64
    assert updatekit.sums_line(sums, "install.ps1") == "b" * 64
    assert updatekit.sums_line(sums, "other") is None


def test_a_checked_download_runs_detached_after_the_app_s_hook(tmp_path: Path) -> None:
    spawned: list[Any] = []
    events: list[str] = []
    sums = f"{hashlib.sha256(BODY).hexdigest()}  install.sh\n"
    updater = updatekit.Updater(
        tmp_path, updatekit.Hooks(before_install=lambda r: events.append(f"hold {r.tag}"),
                                  restart=lambda r: ["restart-me"]),
        download=_downloads(BODY, sums), spawn=lambda argv, cwd, env: spawned.append(argv),
    )
    started = updater.install(_found())
    assert started["release"] == "v2.0.78" and events == ["hold v2.0.78"]
    plan = json.loads((tmp_path / install.PLAN_NAME).read_text())
    assert plan["commands"][0] == ["sh", str(tmp_path / "downloads" / "v2.0.78" / "install.sh")]
    assert plan["commands"][1] == ["restart-me"]
    assert spawned and "updatekit.runner" in spawned[0][2]
    assert updater.status()["event"] == "starting"


def test_a_download_that_does_not_match_its_sums_is_refused_and_logged(tmp_path: Path) -> None:
    sums = f"{'0' * 64}  install.sh\n"
    updater = updatekit.Updater(tmp_path, download=_downloads(BODY, sums),
                                spawn=lambda *a: pytest.fail("nothing may run"))
    with pytest.raises(updatekit.UpdateRefused) as refused:
        updater.install(_found())
    assert "partial download" in str(refused.value)
    assert updater.status()["event"] == "failed"


def test_a_busy_app_refuses_before_anything_downloads(tmp_path: Path) -> None:
    updater = updatekit.Updater(
        tmp_path, updatekit.Hooks(can_update=lambda: (False, "a job is running")),
        download=lambda url: pytest.fail("nothing may download"),
    )
    with pytest.raises(updatekit.UpdateRefused, match="a job is running"):
        updater.install(_found())
    assert updater.status() == {**updater.status(), "event": "refused", "why": "a job is running"}


def test_the_runner_logs_finished_or_failed_with_the_end_of_the_output(tmp_path: Path) -> None:
    plan = tmp_path / install.PLAN_NAME
    ok = [sys.executable, "-c", "print('installed')"]
    plan.write_text(json.dumps({"release": "v2.0.78", "commands": [ok, ok]}))
    assert runner.main([str(plan)]) == 0
    assert [e["event"] for e in install.read_log(tmp_path)] == ["started", "finished"]
    bad = [sys.executable, "-c", "print('broke'); raise SystemExit(3)"]
    plan.write_text(json.dumps({"release": "v2.0.78", "commands": [bad, ok]}))
    assert runner.main([str(plan)]) == 1
    last = install.read_log(tmp_path)[-1]
    assert last["event"] == "failed" and last["why"] == "exited 3" and "broke" in last["output"]


def test_the_detached_runner_outlives_its_caller_and_logs(tmp_path: Path) -> None:
    plan = tmp_path / install.PLAN_NAME
    plan.write_text(json.dumps({"release": "v1.0.0",
                                "commands": [[sys.executable, "-c", "print('ok')"]]}))
    child = install.spawn_detached(install.runner_argv(sys.executable, plan), tmp_path, {})
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        entries = install.read_log(tmp_path)
        if entries and entries[-1]["event"] in ("finished", "failed"):
            break
        time.sleep(0.1)
    assert install.read_log(tmp_path)[-1]["event"] == "finished"
    child.wait(10)


def test_the_checker_runs_from_the_command_line() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "updatekit", "catalog", "check", str(REPO_CATALOG)],
        cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True,
    )
    assert done.returncode == 0, done.stderr
    assert "crucible, bookforge" in done.stdout

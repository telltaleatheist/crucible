"""Is there a newer release of this app, and where is its file (re-setup-kit's judge_update)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .catalog import COUNT, App, Catalog, fill, this_platform

SUMS = "SHA256SUMS"
TOKEN_ENVS = ("UPDATEKIT_GITHUB_TOKEN", "GITHUB_TOKEN")
_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_LEADING = re.compile(r"^(\d+)\.(\d+)\.(\d+)")

Get = Callable[[str, dict[str, str]], bytes]


def version_of(prefix: str, tag: str) -> tuple[int, int, int] | None:
    """`prefix` then X.Y.Z and nothing after ("v2.0.75"; not "v2.0.75-rc1")."""
    if not tag.startswith(prefix):
        return None
    found = _VERSION.match(tag[len(prefix):])
    return None if found is None else tuple(int(part) for part in found.groups())  # type: ignore[return-value]


def own_version(version: str) -> tuple[int, int, int] | None:
    """This program's version as X.Y.Z: "2.0.75" and "2.0.75+local" and "2.0.75.dev3" read
    as 2.0.75 (a build between releases counts as the release it came after)."""
    found = _LEADING.match(version.lstrip("v"))
    return None if found is None else tuple(int(part) for part in found.groups())  # type: ignore[return-value]


@dataclass(frozen=True)
class Release:
    tag: str
    version: str
    notes: str
    page: str
    assets: dict[str, str]  # name -> download address
    draft: bool = False
    prerelease: bool = False


@dataclass(frozen=True)
class Source:
    """Where the newest release can be downloaded from: one home's copy of it."""

    home: str
    file_name: str
    file_url: str
    sums_url: str


@dataclass(frozen=True)
class UpdateCheck:
    kind: str  # "newer", "up-to-date" or "failed"
    words: str
    newest: Release | None = None
    sources: tuple[Source, ...] = ()
    newer: tuple[Release, ...] = field(default=())  # every release newer than this one, newest first
    # The newest release passed over, and why (a prerelease, no file for this machine, ...).
    skipped: str | None = None

    @property
    def available(self) -> bool:
        return self.kind == "newer" and bool(self.sources)


def parse(answer: Any, base: str | None = None) -> list[Release]:
    """A releases list in GitHub's JSON (Gitea, Forgejo and a static releases.json answer the
    same). A download address relative to the list is read against `base`, the list's own
    address (a static home's `files/x.dmg`)."""
    if not isinstance(answer, list):
        raise ValueError("a releases list must be a JSON array")
    found = []
    for item in answer:
        if not isinstance(item, dict) or not isinstance(item.get("tag_name"), str):
            continue
        assets = {
            asset["name"]: (
                urllib.parse.urljoin(base, asset.get("browser_download_url") or "")
                if base else asset.get("browser_download_url", "")
            )
            for asset in item.get("assets") or []
            if isinstance(asset, dict) and isinstance(asset.get("name"), str)
        }
        found.append(Release(
            tag=item["tag_name"], version="", notes=item.get("body") or "",
            page=item.get("html_url") or "", assets=assets,
            draft=bool(item.get("draft")), prerelease=bool(item.get("prerelease")),
        ))
    return found


def _headers(url: str) -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    if "github.com" in url:
        for name in TOKEN_ENVS:
            token = os.environ.get(name)
            if token:
                headers["Authorization"] = f"Bearer {token}"
                break
    return headers


LIST_TIMEOUT_S = 20.0


def get_list(url: str, headers: dict[str, str], *, cache_dir: Path | None = None,
             timeout: float = LIST_TIMEOUT_S) -> bytes:
    """A release list, sent with the ETag of the copy kept in `cache_dir`, so an unchanged list
    is a 304 answered from that copy (and does not count against GitHub's rate limit)."""
    sent = {"User-Agent": "updatekit", **headers}
    kept = etag = None
    if cache_dir is not None:
        name = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        kept = Path(cache_dir) / f"list-{name}.json"
        try:
            meta = json.loads(kept.with_suffix(".meta").read_text(encoding="utf-8"))
            etag = meta.get("etag") if kept.is_file() else None
        except (OSError, ValueError):
            etag = None
        if etag:
            sent["If-None-Match"] = etag
    request = urllib.request.Request(url, headers=sent)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            body = answer.read()
            fresh = answer.headers.get("ETag")
    except urllib.error.HTTPError as exc:
        if exc.code == 304 and kept is not None and etag:
            return kept.read_bytes()
        raise
    if kept is not None:
        try:
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(body)
            kept.with_suffix(".meta").write_text(json.dumps({"etag": fresh, "url": url}),
                                                 encoding="utf-8")
        except OSError:
            pass
    return body


def _default_get(url: str, headers: dict[str, str]) -> bytes:
    return get_list(url, headers)


def check(
    catalog: Catalog, app_key: str, current: str, *, get: Get | None = None,
    platform_key: tuple[str, str] | None = None, count: int = COUNT,
    cache_dir: Path | None = None,
) -> UpdateCheck:
    """Ask the catalog's homes, in order, for the app's releases. The newest release that is
    not a draft or a prerelease, whose tag is the app's prefix and X.Y.Z, and that carries
    both this platform's file and SHA256SUMS, is the one an update takes; it is "newer" when
    it is above `current`. Failed only when no home answers or `current` is not a version."""
    app: App = catalog.app(app_key)
    mine = own_version(current)
    if mine is None:
        return UpdateCheck("failed", f"this program's version {current!r} is not X.Y.Z")
    os_name, arch = platform_key or this_platform()
    pattern = app.file_pattern(os_name, arch)
    if pattern is None:
        return UpdateCheck("failed", f"{app.name} ships no file for {os_name}-{arch}")
    if get is None:
        def get(url: str, headers: dict[str, str]) -> bytes:
            return get_list(url, headers, cache_dir=cache_dir)
    by_tag: dict[str, list[tuple[str, Release]]] = {}
    reasons = []
    passed_over: list[tuple[str, str]] = []  # (tag, why), as the lists gave them
    homes = catalog.homes_of(app)
    if not homes:
        return UpdateCheck("failed", f"{app.name} names no home the catalog has")
    for home in homes:
        url = home.address(app.repo, count)
        try:
            listed = parse(json.loads(get(url, _headers(url)).decode("utf-8")), base=url)
        except (OSError, ValueError) as exc:
            reasons.append(f"{home.key}: {exc}")
            continue
        for release in listed:
            version = version_of(app.tag_prefix, release.tag)
            if release.draft or release.prerelease or version is None:
                why = ("a draft" if release.draft else "a prerelease" if release.prerelease
                       else f"not {app.tag_prefix}X.Y.Z")
                passed_over.append((release.tag, why))
                continue
            by_tag.setdefault(release.tag, []).append((home.key, release))
    if not by_tag:
        if reasons:
            return UpdateCheck("failed", "no home answered: " + "; ".join(reasons))
        return UpdateCheck("up-to-date", f"{app.name} has no release yet")

    def key(tag: str) -> tuple[int, int, int]:
        return version_of(app.tag_prefix, tag)  # type: ignore[return-value]

    usable = []
    for tag in sorted(by_tag, key=key, reverse=True):
        version = ".".join(map(str, key(tag)))
        name = fill(pattern, tag, version)
        sources = tuple(
            Source(home, name, release.assets[name], release.assets[SUMS])
            for home, release in by_tag[tag]
            if name in release.assets and SUMS in release.assets
        )
        if sources:
            first = by_tag[tag][0][1]
            usable.append((Release(first.tag, version, first.notes, first.page, first.assets), sources))
        else:
            assets = by_tag[tag][0][1].assets
            missing = [item for item in (name, SUMS) if item not in assets]
            passed_over.append((tag, f"it carries no {' or '.join(missing)}"))
    skipped = _newest_skipped(passed_over, app.tag_prefix,
                              None if not usable else key(usable[0][0].tag))
    if not usable:
        return UpdateCheck("up-to-date", f"no release of {app.name} carries {pattern} and {SUMS}",
                           skipped=skipped)
    newest, sources = usable[0]
    newer = tuple(release for release, _ in usable if key(release.tag) > mine)
    if key(newest.tag) <= mine:
        return UpdateCheck("up-to-date", f"{app.name} {current} is the newest", newest,
                           skipped=skipped)
    return UpdateCheck(
        "newer", f"{app.name} {newest.version} is out; this is {current}", newest, sources, newer,
        skipped=skipped,
    )


def _newest_skipped(passed_over: list[tuple[str, str]], prefix: str,
                    taken: tuple[int, int, int] | None) -> str | None:
    """The newest release passed over above the one taken, and why: "v3.6.0: a prerelease".
    Tags that are not versions are ranked last; only the first of them is named."""
    def rank(item: tuple[str, str]) -> tuple[int, int, int]:
        found = version_of(prefix, item[0]) or own_version(item[0].removeprefix(prefix))
        return found or (-1, -1, -1)

    above = [item for item in passed_over if taken is None or rank(item) > taken]
    if not above:
        return None
    tag, why = max(above, key=rank)
    return f"{tag}: {why}"

"""The apps catalog: where every app's releases are, read from a file that can move.

Owen, 2026-12-07: "the releases should be in a config file so i can move to a different place
latr if i want. mw3-re's setupkit is the pattern to follow here", and "i have lots of other apps
that ill eventually add to this as well, so make sure its easy to add to". The shape is the one
agreed with BookForge's TypeScript updater (Crucible CRU-40):

    {"catalog": 1, "revision": N,
     "homes": [{"key": "gh", "releases": "https://api.github.com/repos/<owner>/{repo}/releases?per_page={count}", "order": 1}],
     "catalog_sources": ["https://...", ...],
     "apps": [{"key": "crucible", "name": "Crucible", "repo": "crucible", "tag_prefix": "v",
               "files": {"windows": "install.ps1", "mac": "install.sh", "linux": "install.sh"}}]}

Nothing here names an app: an app is one entry. `tag_prefix` defaults to "v"; a file is looked
up as "<os>-<arch>" first, then "<os>"; a file name may hold {tag} (the whole tag) and {version}
(its X.Y.Z).

CRU-43 (the shape app-updater v0.3.0 reads too):
- a home may say its `kind` (github, gitea or static). It is read and kept, never required, and
  never a reason to reject a catalog: every kind answers a GitHub-shaped release list. A
  static home is a `releases.json` on any web server, and its download addresses may be
  relative to the list.
- an app may list `homes`, the keys of the homes it is released to, in the order to ask them.
  Without it the app is asked of every home, in the homes' own order. A key that names no
  home is skipped (the checker says so).
"""
from __future__ import annotations

import json
import platform
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

CATALOG_VERSION = 1
OSES = ("windows", "mac", "linux")
ARCHES = ("x64", "arm64")
DEFAULT_TAG_PREFIX = "v"
# Ten is enough: the newest usable release is almost always the first (app-updater's per_page).
COUNT = 10
HOME_KINDS = ("github", "gitea", "static")
_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
_FILE_PLACEHOLDERS = {"tag", "version"}
_HOME_PLACEHOLDERS = {"repo", "count"}
_KEY = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

Fetch = Callable[[str], bytes]


class CatalogError(Exception):
    """The catalog cannot be read or used, with the reason."""


@dataclass(frozen=True)
class Home:
    key: str
    releases: str
    order: int = 0
    kind: str | None = None

    def address(self, repo: str, count: int = COUNT) -> str:
        return self.releases.replace("{repo}", repo).replace("{count}", str(count))


@dataclass(frozen=True)
class App:
    key: str
    name: str
    repo: str
    files: dict[str, str]
    tag_prefix: str = DEFAULT_TAG_PREFIX
    extra: dict[str, Any] = field(default_factory=dict)
    homes: tuple[str, ...] = ()

    def file_pattern(self, os_name: str, arch: str) -> str | None:
        """This platform's file: "<os>-<arch>" first, then "<os>"; None when the app ships
        none for it."""
        return self.files.get(f"{os_name}-{arch}") or self.files.get(os_name)


@dataclass(frozen=True)
class Catalog:
    revision: int
    homes: tuple[Home, ...]
    apps: dict[str, App]
    sources: tuple[str, ...] = ()

    def app(self, key: str) -> App:
        found = self.apps.get(key)
        if found is None:
            raise CatalogError(f"the catalog has no app {key!r}; it lists {sorted(self.apps)}")
        return found

    def homes_of(self, app: App) -> tuple[Home, ...]:
        """The homes to ask for `app`'s releases, in order: its own `homes` list, else all."""
        if not app.homes:
            return self.homes
        by_key = {home.key: home for home in self.homes}
        return tuple(by_key[key] for key in app.homes if key in by_key)


def this_platform(system: str | None = None, machine: str | None = None) -> tuple[str, str]:
    """(os, arch) as the catalog names them: windows|mac|linux, x64|arm64."""
    system = (system or sys.platform).lower()
    os_name = "windows" if system.startswith("win") else "mac" if system == "darwin" else "linux"
    machine = (machine or platform.machine()).lower()
    arch = "arm64" if machine in ("arm64", "aarch64") else "x64"
    return os_name, arch


def fill(pattern: str, tag: str, version: str) -> str:
    return pattern.replace("{tag}", tag).replace("{version}", version)


def notes(document: Any) -> list[str]:
    """What the checker says about a catalog without refusing it (CRU-43): a home kind it does
    not know, an app home that names no home. Readers never reject a catalog over these."""
    found: list[str] = []
    if not isinstance(document, dict):
        return found
    keys = set()
    for home in document.get("homes") or []:
        if not isinstance(home, dict):
            continue
        keys.add(home.get("key"))
        kind = home.get("kind")
        if kind is not None and kind not in HOME_KINDS:
            found.append(f"home {home.get('key')!r}: kind {kind!r} is not one of "
                         f"{list(HOME_KINDS)}; it is read as a GitHub-shaped list")
    for entry in document.get("apps") or []:
        if not isinstance(entry, dict):
            continue
        listed = entry.get("homes")
        if listed is None:
            continue
        if not isinstance(listed, list) or not all(isinstance(key, str) for key in listed):
            found.append(f"app {entry.get('key')!r}: homes must be a list of home keys; "
                         "it is asked of every home")
            continue
        for key in listed:
            if key not in keys:
                found.append(f"app {entry.get('key')!r}: homes names {key!r}, which is no "
                             "home; it is skipped")
        if listed and not any(key in keys for key in listed):
            found.append(f"app {entry.get('key')!r}: none of its homes exist, so it has no "
                         "releases to ask for")
    return found


def problems(document: Any) -> list[str]:
    """Everything wrong with a catalog document, in words; [] for a good one. The checker
    that runs before any publish (`python -m updatekit catalog check`)."""
    found: list[str] = []
    if not isinstance(document, dict):
        return ["the catalog is not a JSON object"]
    if document.get("catalog") != CATALOG_VERSION:
        found.append(f'"catalog" must be {CATALOG_VERSION}, got {document.get("catalog")!r}')
    revision = document.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        found.append(f'"revision" must be a whole number from 1, got {revision!r}')
    homes = document.get("homes")
    if not isinstance(homes, list) or not homes:
        found.append('"homes" must list at least one release home')
        homes = []
    seen_homes: set[str] = set()
    https_homes = 0
    for index, home in enumerate(homes):
        where = f"homes[{index}]"
        if not isinstance(home, dict):
            found.append(f"{where} is not an object")
            continue
        key, releases = home.get("key"), home.get("releases")
        if not isinstance(key, str) or not key:
            found.append(f"{where} has no key")
        elif key in seen_homes:
            found.append(f"{where}: the key {key!r} is used twice")
        else:
            seen_homes.add(key)
        if not isinstance(releases, str) or "{repo}" not in releases:
            found.append(f'{where}: "releases" must be an address holding {{repo}}')
        else:
            if releases.startswith("https://"):
                https_homes += 1
            unknown = set(_PLACEHOLDER.findall(releases)) - _HOME_PLACEHOLDERS
            if unknown:
                found.append(f"{where}: unknown placeholder(s) {sorted(unknown)} in releases")
        if "order" in home and not isinstance(home["order"], int):
            found.append(f'{where}: "order" must be a whole number')
    if homes and not https_homes:
        found.append("at least one home must be an https address")
    sources = document.get("catalog_sources", [])
    if not isinstance(sources, list) or not all(
        isinstance(source, str) and source.startswith("https://") for source in sources
    ):
        found.append('"catalog_sources" must be a list of https addresses')
    apps = document.get("apps")
    if not isinstance(apps, list):
        found.append('"apps" must be a list')
        apps = []
    seen_apps: set[str] = set()
    for index, entry in enumerate(apps):
        where = f"apps[{index}]"
        if not isinstance(entry, dict):
            found.append(f"{where} is not an object")
            continue
        key = entry.get("key")
        if not isinstance(key, str) or not _KEY.match(key):
            found.append(f"{where}: key must be lower case letters, digits, - or _, got {key!r}")
        elif key in seen_apps:
            found.append(f"{where}: the key {key!r} is used twice")
        else:
            seen_apps.add(key)
            where = f"apps[{key}]"
        for name in ("name", "repo"):
            if not isinstance(entry.get(name), str) or not entry[name]:
                found.append(f"{where}: {name} is missing")
        prefix = entry.get("tag_prefix", DEFAULT_TAG_PREFIX)
        if not isinstance(prefix, str):
            found.append(f"{where}: tag_prefix must be text")
        files = entry.get("files")
        if not isinstance(files, dict) or not files:
            found.append(f"{where}: files must name at least one platform's file")
            continue
        for platform_key, pattern in files.items():
            os_name, _, arch = platform_key.partition("-")
            if os_name not in OSES or (arch and arch not in ARCHES):
                found.append(
                    f"{where}: files has {platform_key!r}; a platform is one of {list(OSES)}, "
                    f"optionally followed by -{'|-'.join(ARCHES)}"
                )
            if not isinstance(pattern, str) or not pattern or "/" in pattern or "\\" in pattern:
                found.append(f"{where}: files[{platform_key!r}] must be a plain file name")
                continue
            unknown = set(_PLACEHOLDER.findall(pattern)) - _FILE_PLACEHOLDERS
            if unknown:
                found.append(
                    f"{where}: files[{platform_key!r}] uses {sorted(unknown)}; only "
                    "{tag} and {version} are filled in"
                )
    return found


def read(document: Any) -> Catalog:
    """A checked catalog document as a Catalog; CatalogError with every problem otherwise."""
    wrong = problems(document)
    if wrong:
        raise CatalogError("the catalog is not usable: " + "; ".join(wrong))
    homes = sorted(
        (Home(h["key"], h["releases"], int(h.get("order", 0)),
              h["kind"] if isinstance(h.get("kind"), str) else None)
         for h in document["homes"]),
        key=lambda home: home.order,
    )
    apps = {}
    for entry in document["apps"]:
        known = {"key", "name", "repo", "files", "tag_prefix", "homes"}
        listed = entry.get("homes")
        apps[entry["key"]] = App(
            key=entry["key"], name=entry["name"], repo=entry["repo"], files=dict(entry["files"]),
            tag_prefix=entry.get("tag_prefix", DEFAULT_TAG_PREFIX),
            extra={k: v for k, v in entry.items() if k not in known},
            homes=tuple(key for key in listed if isinstance(key, str))
            if isinstance(listed, list) else (),
        )
    return Catalog(
        revision=document["revision"], homes=tuple(homes), apps=apps,
        sources=tuple(document.get("catalog_sources", [])),
    )


def http_get(url: str, *, headers: dict[str, str] | None = None, timeout: float = 20.0) -> bytes:
    sent = {"User-Agent": "updatekit", "Cache-Control": "no-cache", **(headers or {})}
    with urllib.request.urlopen(urllib.request.Request(url, headers=sent), timeout=timeout) as answer:
        return answer.read()


def fetch(
    sources: Iterable[str], cache: Path | None = None, *, get: Fetch = http_get,
) -> tuple[Catalog, str]:
    """The catalog from the first source that answers with a usable one, and where it came
    from. The last good copy is kept at `cache` and used when every source fails."""
    reasons: list[str] = []
    for source in sources:
        try:
            raw = get(source)
            catalog = read(json.loads(raw.decode("utf-8")))
        except (OSError, ValueError, CatalogError) as exc:
            reasons.append(f"{source}: {exc}")
            continue
        if cache is not None:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(raw)
            except OSError:
                pass
        return catalog, source
    if cache is not None and cache.is_file():
        try:
            return read(json.loads(cache.read_text(encoding="utf-8"))), f"{cache} (last good copy)"
        except (OSError, ValueError, CatalogError) as exc:
            reasons.append(f"{cache}: {exc}")
    raise CatalogError("no catalog could be read: " + "; ".join(reasons or ["no sources"]))

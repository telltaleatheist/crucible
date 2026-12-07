"""`python -m updatekit catalog check <file> [--online]`: the catalog checker.

It runs before any publish. Offline it checks the shape (unique keys, known platforms, only
{tag} and {version} in file names, https homes). With --online it also asks the homes for each
app's newest release and says whether it carries the app's files and SHA256SUMS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import OSES, CatalogError, fill, notes, problems, read
from .releases import SUMS, get_list, parse, version_of


def check_online(document: dict) -> list[str]:
    catalog = read(document)
    said: list[str] = []
    for app in catalog.apps.values():
        homes = catalog.homes_of(app)
        if not homes:
            said.append(f"{app.key}: names no home the catalog has")
            continue
        home = homes[0]
        url = home.address(app.repo)
        try:
            listed = parse(json.loads(get_list(url, {}).decode("utf-8")), base=url)
        except (OSError, ValueError) as exc:
            said.append(f"{app.key}: {home.key} did not answer ({exc})")
            continue
        released = [r for r in listed if not r.draft and not r.prerelease
                    and version_of(app.tag_prefix, r.tag) is not None]
        if not released:
            said.append(f"{app.key}: no release yet on {home.key}")
            continue
        newest = max(released, key=lambda r: version_of(app.tag_prefix, r.tag))  # type: ignore[arg-type, return-value]
        version = ".".join(map(str, version_of(app.tag_prefix, newest.tag)))  # type: ignore[arg-type]
        missing = [fill(pattern, newest.tag, version) for pattern in app.files.values()]
        missing = sorted({name for name in missing if name not in newest.assets})
        if SUMS not in newest.assets:
            missing.append(SUMS)
        said.append(f"{app.key}: {newest.tag} " + (
            f"lacks {missing}" if missing else "carries every file and SHA256SUMS"))
    return said


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="updatekit")
    sub = parser.add_subparsers(dest="area", required=True)
    catalog = sub.add_parser("catalog").add_subparsers(dest="verb", required=True)
    checking = catalog.add_parser("check", help="check a catalog file before publishing it")
    checking.add_argument("file", type=Path)
    checking.add_argument("--online", action="store_true",
                          help="also ask each app's newest release for its files")
    args = parser.parse_args(argv)
    try:
        document = json.loads(args.file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"updatekit: {args.file} does not read: {exc}", file=sys.stderr)
        return 1
    wrong = problems(document)
    for problem in wrong:
        print(f"  {problem}", file=sys.stderr)
    if wrong:
        print(f"updatekit: {args.file} has {len(wrong)} problem(s)", file=sys.stderr)
        return 1
    for note in notes(document):
        print(f"  note: {note}")
    apps = document["apps"]
    print(f"{args.file}: catalog revision {document['revision']}, {len(apps)} app(s): "
          + ", ".join(app["key"] for app in apps) + f"; platforms {list(OSES)}")
    if args.online:
        try:
            for note in check_online(document):
                print(f"  {note}")
        except CatalogError as exc:
            print(f"updatekit: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

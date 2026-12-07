#!/usr/bin/env python3
"""Publish the apps catalog: check it, bump its revision, commit it, copy it to owenmorgan.com.

One command, no other step (Owen, 2026-12-07: adding an app is one entry). The raw GitHub copy
of this file on main is the fallback every updater also reads, so the commit is pushed too.

    python catalog/publish.py            check, bump, commit, push, copy, read it back
    python catalog/publish.py --dry-run  check and show what would be published
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from updatekit.catalog import problems  # noqa: E402

CATALOG = REPO / "catalog" / "apps.json"
HOST = "triton"
WEB_ROOT = "web/owenmorgan.com/public_html"
PUBLISHED = "apps/catalog.json"
URL = "https://owenmorgan.com/" + PUBLISHED
# How long the read-back waits for the server to serve the new revision (CRU-43: nginx's
# open-file cache served revision 6 broken for about a minute after an in-place copy).
READ_BACK_S = 90.0


def run(*argv: str) -> str:
    done = subprocess.run(argv, cwd=REPO, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"publish: `{' '.join(argv)}` failed: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    document = json.loads(CATALOG.read_text(encoding="utf-8"))
    wrong = problems(document)
    if wrong:
        for problem in wrong:
            print(f"  {problem}", file=sys.stderr)
        print(f"publish: {CATALOG.name} has {len(wrong)} problem(s); nothing was published", file=sys.stderr)
        return 1
    document["revision"] += 1
    text = json.dumps(document, indent=2) + "\n"
    print(f"publish: revision {document['revision']}, apps {[a['key'] for a in document['apps']]}")
    if args.dry_run:
        print(f"publish: --dry-run; would write {CATALOG}, commit, push and copy to {URL}")
        return 0
    CATALOG.write_text(text, encoding="utf-8", newline="\n")
    run("git", "add", str(CATALOG))
    run("git", "commit", "-m", f"Apps catalog revision {document['revision']}")
    run("git", "pull", "--rebase", "origin", "main")
    run("git", "push", "origin", "main")
    run("ssh", HOST, f"mkdir -p {WEB_ROOT}/apps")
    # Copied to a temporary name beside it, then moved into place: the move is one rename, so
    # the server always has a whole file to serve, never one being overwritten (CRU-43).
    temporary = f"{WEB_ROOT}/{PUBLISHED}.publishing"
    run("scp", "-q", str(CATALOG), f"{HOST}:{temporary}")
    run("ssh", HOST, f"mv -f {temporary} {WEB_ROOT}/{PUBLISHED}")
    served, why = read_back(document["revision"])
    if served is None:
        print(f"publish: the commit is pushed and the file is copied, but {URL} did not serve "
              f"revision {document['revision']} within {READ_BACK_S:.0f} s ({why}). Look again "
              "in a minute; nothing needs undoing.", file=sys.stderr)
        return 1
    print(f"publish: {URL} serves revision {document['revision']}")
    return 0


def read_back(revision: int, *, wait_s: float = READ_BACK_S) -> tuple[int | None, str]:
    """The revision the site serves once it serves `revision`, asking every few seconds for
    up to `wait_s`; (None, the last reason) when it never does. Never raises."""
    deadline = time.monotonic() + wait_s
    why = "no answer yet"
    while True:
        try:
            request = urllib.request.Request(
                URL, headers={"Cache-Control": "no-cache", "User-Agent": "updatekit"})
            with urllib.request.urlopen(request, timeout=20) as answer:
                served = json.loads(answer.read().decode("utf-8")).get("revision")
            if served == revision:
                return served, ""
            why = f"it serves revision {served}"
        except Exception as exc:  # a half-served file, a reset: said in the end, not raised
            why = f"{type(exc).__name__}: {exc}"
        if time.monotonic() >= deadline:
            return None, why
        time.sleep(3.0)


if __name__ == "__main__":
    raise SystemExit(main())

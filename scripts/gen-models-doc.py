#!/usr/bin/env python3

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(REPO_ROOT))

import crucible
from crucible import modelcard
from crucible.errors import CrucibleError

_IMPORTED_FROM = Path(crucible.__file__).resolve().parent.parent
if _IMPORTED_FROM != REPO_ROOT:
    raise SystemExit(
        f"refused: `crucible` was imported from {_IMPORTED_FROM}, not from this "
        f"checkout ({REPO_ROOT}). docs/MODELS.md must be generated from the manifests "
        "beside it; run this with an interpreter whose `crucible` is this checkout "
        "(pip install -e .)."
    )

OUTPUT = REPO_ROOT / modelcard.FILE_NAME


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Write docs/MODELS.md from the model manifests, or check that it is current.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="refuse if docs/MODELS.md is not what this run would write",
    )
    args = parser.parse_args()
    try:
        text = modelcard.render()
    except CrucibleError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    relative = OUTPUT.relative_to(REPO_ROOT)
    if not args.check:
        with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print(f"wrote {relative} ({len(text.splitlines())} lines)")
        return 0
    if not OUTPUT.is_file():
        print(f"{relative} does not exist; run scripts/gen-models-doc.py", file=sys.stderr)
        return 1
    current = OUTPUT.read_text(encoding="utf-8")
    if current == text:
        print(f"{relative} is current")
        return 0
    print(f"{relative} is STALE. Run scripts/gen-models-doc.py. Diff:", file=sys.stderr)
    diff = difflib.unified_diff(
        current.splitlines(), text.splitlines(), "on disk", "generated", lineterm=""
    )
    for line in list(diff)[:60]:
        print(line, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

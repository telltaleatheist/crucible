"""The detached half of an update: runs the plan's commands in order and logs how it went.

Started by `Updater.install` in a process of its own, so it survives the app it updates. Each
command's output goes to update-output.log beside the plan; the update log gets "started",
then "finished", or "failed" with the command and the end of its output.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .install import OUTPUT_NAME, append_log

TAIL_LINES = 20


def _tail(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-TAIL_LINES:])


def _restore(plan: dict, folder: Path, output: Path) -> None:
    """Start the old copy again after a failed install, so it can say why (CRU-43)."""
    command = plan.get("on_failure")
    if not command:
        return
    with open(output, "ab") as handle:
        handle.write(f"=== (restoring) {' '.join(command)}\n".encode("utf-8"))
        try:
            subprocess.call(command, stdout=handle, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, cwd=str(folder))
        except OSError as exc:
            append_log(folder, "note", release=plan.get("release"),
                       why=f"the old copy did not restart: {exc}")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    plan_path = Path(args[0])
    folder = plan_path.parent
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    release = plan.get("release")
    append_log(folder, "started", release=release)
    output = folder / OUTPUT_NAME
    if plan.get("announce"):
        # "Updating X to V, it will reopen": a courtesy, never waited on, never a failure.
        try:
            subprocess.Popen(plan["announce"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             cwd=str(folder))
        except OSError as exc:
            append_log(folder, "note", release=release, why=f"the message did not show: {exc}")
    for command in plan["commands"]:
        with open(output, "ab") as handle:
            handle.write(f"=== {' '.join(command)}\n".encode("utf-8"))
            try:
                code = subprocess.call(command, stdout=handle, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, cwd=str(folder))
            except OSError as exc:
                append_log(folder, "failed", release=release, command=command, why=str(exc))
                _restore(plan, folder, output)
                return 1
        if code != 0:
            append_log(folder, "failed", release=release, command=command,
                       why=f"exited {code}", output=_tail(output))
            _restore(plan, folder, output)
            return 1
    append_log(folder, "finished", release=release)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

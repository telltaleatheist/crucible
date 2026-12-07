"""Processes Crucible started that no longer belong to it (CRU-42).

owens-pc, 2026-12-07: a cgroup OOM kill took vLLM's API server and left VLLM::EngineCore
running, re-parented to init, holding 10.5 GB of the card while /v1/activity said nothing was
resident. Everything the service starts stays in the service's cgroup, so a process in that
cgroup whose parents no longer lead back to the server is an orphan: it holds what it holds,
and nothing in Crucible will stop it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from . import memorycap

PROC = Path("/proc")


def _parent(pid: int, proc: Path) -> int | None:
    try:
        stat = (proc / str(pid) / "stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    fields = stat[stat.rfind(")") + 2:].split()
    if len(fields) < 2 or fields[0] == "Z":
        return None
    return int(fields[1])


def _name(pid: int, proc: Path) -> str:
    try:
        return (proc / str(pid) / "comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "?"


def _cgroup_pids(directory: Path) -> list[int]:
    found: list[int] = []
    for procs in [directory / "cgroup.procs", *directory.rglob("*/cgroup.procs")]:
        try:
            found += [int(line) for line in procs.read_text(encoding="ascii").split()]
        except (OSError, ValueError):
            continue
    return found


def find(
    server_pid: int | None = None, *, service: Path | None = None, proc: Path = PROC,
) -> list[dict[str, Any]]:
    """The processes in the service's cgroup that are not the server or one of its
    descendants, as {pid, name}; [] where there is no service cgroup to read."""
    server_pid = os.getpid() if server_pid is None else server_pid
    if service is None:
        own = memorycap.own_cgroup(proc / str(server_pid) / "cgroup")
        if own is None:
            return []
        service = memorycap.CGROUP_ROOT / own.lstrip("/")
        if service.name == memorycap.SERVER_LEAF:
            service = service.parent
        if "crucible.service" not in service.name:
            return []
    found = []
    for pid in sorted(set(_cgroup_pids(service))):
        cursor: int | None = pid
        seen = 0
        while cursor not in (None, 0, 1, server_pid) and seen < 64:
            cursor = _parent(cursor, proc)
            seen += 1
        if cursor == server_pid or _parent(pid, proc) is None:
            continue
        found.append({"pid": pid, "name": _name(pid, proc)})
    return found


def words(orphans: list[dict[str, Any]]) -> str:
    listed = ", ".join(f"{entry['name']} (pid {entry['pid']})" for entry in orphans)
    pids = " ".join(str(entry["pid"]) for entry in orphans)
    return (
        f"{listed} {'was' if len(orphans) == 1 else 'were'} started by this Crucible and "
        "no longer belong to it (their engine's leader died). They may hold the card. Stop "
        f"them with `kill {pids}` (never -9)"
    )

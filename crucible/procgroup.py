from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .errors import CrucibleError

POSIX_PLATFORMS = frozenset({"linux", "darwin"})
WIN32 = "win32"

KILL_WAIT_SECONDS = 10.0

STOP_TIMEOUT_SECONDS = 180.0

# SIGTERM is sent again this often while a stop waits. Measured on the PC (2026-10-03,
# vLLM 0.29.0 on Python 3.11, a load cancelled at "Loading safetensors checkpoint shards"):
# the first SIGTERM is handled - vLLM's startup handler raises KeyboardInterrupt and the
# engine core exits - but the API server then sits in asyncio.Runner.close(), whose
# shutdown_default_executor() waits with no timeout (3.11) for a thread-pool task that
# never finishes; its main thread is in poll(). vLLM's handler is still installed, so the
# next SIGTERM raises KeyboardInterrupt inside that wait and the process exits. One
# SIGTERM held the slot 180 s; with the resend the reproduction exited in ~11 s.
RESEND_SECONDS = 10.0

LOG_TAIL_LINES = 40


class ProcessGroupError(CrucibleError):
    ...


def platform_kind(platform: str | None = None) -> str:
    name = sys.platform if platform is None else platform
    if name in POSIX_PLATFORMS:
        return "posix"
    if name == WIN32:
        return WIN32
    raise ProcessGroupError(
        f"platform {name!r} has no process-group mechanism in Crucible: "
        f"{sorted(POSIX_PLATFORMS)} use setsid + SIGTERM and win32 uses "
        "CREATE_NEW_PROCESS_GROUP + CTRL_BREAK_EVENT. A stop that guessed would "
        "leave a child running that nothing can see"
    )


def own_group(platform: str | None = None) -> dict[str, Any]:
    if platform_kind(platform) == "posix":
        return {"start_new_session": True}
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}


def ask_to_stop(process: "subprocess.Popen[Any]") -> bool:
    if process.poll() is not None:
        return False
    if platform_kind() == "posix":
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except ProcessLookupError:
            return False
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return False
            raise ProcessGroupError(
                f"could not signal pid {process.pid}'s group: {exc}"
            ) from exc
        return True
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT)
    except OSError:
        return False
    return True


def terminate_tree(process: "subprocess.Popen[Any]", what: str) -> None:
    if platform_kind() != WIN32:
        raise ProcessGroupError(
            f"{what} (pid {process.pid}) would be force-killed, and off win32 "
            "Crucible never does that: a killed CUDA process in a WSL2 GPU wait "
            "wedges the distro until Windows reboots"
        )
    if process.poll() is not None:
        return
    result = subprocess.run(
        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=KILL_WAIT_SECONDS,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        process.wait(timeout=KILL_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        raise ProcessGroupError(
            f"{what} (pid {process.pid}) survived `taskkill /T /F` "
            f"(exit {result.returncode}: "
            f"{(result.stdout + result.stderr).strip() or 'no output'})"
        ) from None


def ask_groups_to_stop(pids: "frozenset[int] | set[int]") -> frozenset[int]:
    if platform_kind() != "posix":
        raise ProcessGroupError(
            f"pids {sorted(pids)} were to be asked to stop by process group, and "
            "only POSIX has process groups to signal"
        )
    failed: set[int] = set()
    groups: dict[int, set[int]] = {}
    for pid in pids:
        try:
            groups.setdefault(os.getpgid(pid), set()).add(pid)
        except ProcessLookupError:
            continue
        except OSError:
            failed.add(pid)
    for group, members in groups.items():
        try:
            os.killpg(group, signal.SIGTERM)
        except ProcessLookupError:
            continue
        except OSError:
            failed.update(members)
    return frozenset(failed)


def stop_budget_seconds(sigterm_wait_seconds: float) -> float:
    if platform_kind() == WIN32:
        return sigterm_wait_seconds + 2 * KILL_WAIT_SECONDS
    return sigterm_wait_seconds


def _waited_out(process: "subprocess.Popen[Any]", timeout_seconds: float) -> bool:
    """Wait up to `timeout_seconds` for `process` to exit, asking it again every
    RESEND_SECONDS. True when it exited."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            process.wait(timeout=min(RESEND_SECONDS, remaining))
            return True
        except subprocess.TimeoutExpired:
            pass
        if not ask_to_stop(process):
            return process.poll() is not None


def _reap_when_it_exits(process: "subprocess.Popen[Any]") -> None:
    """A process that outlived its stop is still this server's child: when it does exit
    (on a later SIGTERM, from a person or the reconciler), something must wait() on it or
    it stays a zombie. A daemon thread holds the Popen and does."""
    threading.Thread(target=process.wait, name=f"reap-{process.pid}", daemon=True).start()


def group_members(pgid: int, proc: Path = Path("/proc")) -> list[int]:
    """The live processes in process group `pgid` (Linux /proc; `ps` on macOS, which has no
    /proc; [] elsewhere or unreadable). A zombie is not counted: it holds nothing."""
    found: list[int] = []
    if sys.platform == "darwin" and not proc.is_dir():
        return _ps_group_members(pgid)
    try:
        entries = list(proc.iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="ascii", errors="replace")
        except OSError:
            continue
        # pid (comm) state ppid pgrp ...: comm may hold spaces and parentheses.
        fields = stat[stat.rfind(")") + 2:].split()
        if len(fields) >= 3 and fields[0] != "Z" and int(fields[2]) == pgid:
            found.append(int(entry.name))
    return found


def _ps_group_members(pgid: int) -> list[int]:
    """`group_members` on macOS. A narrator's Drama 3 server is a child in its group (CRU-54),
    and the measuring watch and the stop both need to see it."""
    try:
        listing = subprocess.run(
            ["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True,
            timeout=10, check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found: list[int] = []
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) < 3 or not fields[0].isdigit() or not fields[1].isdigit():
            continue
        if int(fields[1]) == pgid and not fields[2].startswith("Z"):
            found.append(int(fields[0]))
    return found


def finish_group(
    pgid: int, what: str, timeout_seconds: float, log_path: "os.PathLike[str] | str",
    *, members: "Callable[[int], list[int]]" = group_members,
    signal_group: "Callable[[int, int], None] | None" = None,
    clock: "Callable[[], float]" = time.monotonic,
    sleep: "Callable[[float], None]" = time.sleep,
) -> bool:
    """SIGTERM what is left of an engine's process group after its leader has gone, resent
    every RESEND_SECONDS, and wait until none is left (CRU-42). Never SIGKILL.

    owens-pc, 2026-12-07: a cgroup OOM kill took vLLM's API server (the leader) and left
    VLLM::EngineCore orphaned, holding 10.5 GB of the card, unseen; the stop had found the
    leader dead and signalled nothing."""
    if platform_kind() != "posix" or not members(pgid):
        return False
    if signal_group is None:
        signal_group = os.killpg  # POSIX only: resolved here, never at import on Windows
    deadline = clock() + timeout_seconds
    sent_at: float | None = None
    while members(pgid):
        now = clock()
        if sent_at is None or now - sent_at >= RESEND_SECONDS:
            try:
                signal_group(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return True
            except OSError as exc:
                raise ProcessGroupError(
                    f"could not signal what is left of {what}'s group {pgid}: {exc}. "
                    f"Its log is {log_path}"
                ) from exc
            sent_at = now
        if now >= deadline:
            left = members(pgid)
            raise ProcessGroupError(
                f"{what}'s leader has gone but {left} of its group {pgid} did not exit "
                f"within {timeout_seconds:.0f}s of SIGTERM. Crucible does not SIGKILL a "
                f"process that may hold CUDA. Stop them with `kill {' '.join(map(str, left))}` "
                f"(never -9). Its log is {log_path}"
            )
        sleep(0.25)
    return True


def stop_gracefully(
    process: "subprocess.Popen[Any]",
    what: str,
    timeout_seconds: float,
    log_path: "os.PathLike[str] | str",
) -> bool:
    """Stop `process` and its group with SIGTERM. True when the leader had already gone and
    members of its group were left to end (CRU-42): the caller may then wait for what they
    held to come back."""
    win32 = platform_kind() == WIN32
    if process.poll() is not None:
        # The leader is gone; the rest of its group may not be (CRU-42). The group id is
        # the leader's pid: it was started in a session of its own (own_group).
        return False if win32 else finish_group(process.pid, what, timeout_seconds, log_path)
    try:
        if not ask_to_stop(process):
            if win32:
                terminate_tree(process, what)
                return False
            return finish_group(process.pid, what, timeout_seconds, log_path)
        if _waited_out(process, timeout_seconds):
            if not win32:
                finish_group(process.pid, what, timeout_seconds, log_path)
            return False
        if win32:
            terminate_tree(process, what)
            return False
    except ProcessGroupError as exc:
        raise ProcessGroupError(
            f"could not stop {what} (pid {process.pid}): {exc}. Its log is {log_path}"
        ) from exc
    _reap_when_it_exits(process)
    raise ProcessGroupError(
        f"{what} (pid {process.pid}) did not exit within {timeout_seconds:.0f}s "
        f"of SIGTERM, sent every {RESEND_SECONDS:.0f}s. Crucible does not SIGKILL a process holding CUDA: that "
        "wedges WSL2 until Windows reboots. Stop it with "
        f"`kill {process.pid}` (never -9), then run the request again. Its log "
        f"is {log_path}"
    )


__all__ = [
    "KILL_WAIT_SECONDS",
    "RESEND_SECONDS",
    "LOG_TAIL_LINES",
    "STOP_TIMEOUT_SECONDS",
    "POSIX_PLATFORMS",
    "ProcessGroupError",
    "WIN32",
    "ask_groups_to_stop",
    "ask_to_stop",
    "finish_group",
    "group_members",
    "own_group",
    "platform_kind",
    "stop_budget_seconds",
    "stop_gracefully",
    "terminate_tree",
]

"""A memory cap for a measuring run's engine: a cgroup v2 `memory.high` on Linux (WSL
included, CRU-41), a Job Object memory limit on Windows (CRU-26).

Owen, 2026-12-07: "the ultimate goal, of course, is to figure out how to measure without
wedging. i know the risk is having to reboot, thats fine, but i want to find a way to measure
without that risk ultimately". A wedge comes from a SIGKILL of a process holding a CUDA
context, and a cgroup's `memory.max` ends in the kernel's out-of-memory kill, which is one
(owens-pc, 2026-12-07: a 3 GiB `memory.max` OOM-killed vLLM's API server). So the cap is
`memory.high` at the watchdog's cap: past it the kernel reclaims cache, then throttles the
engine, and never kills. The throttle gives the watchdog time to see the engine over its cap
and SIGTERM it; when a guard trips, the cap is lifted (`relax`) so the engine's own shutdown
is not throttled. `memory.max` stays unset, and swap is 0, so pressure shows as throttling the
watchdog reads and not as paging.

Owen, 2026-12-06: "installing wsl requires admin access anyway, right? if the user cant
install wsl because they dont have admin access then theyll have to use it on windows and well
have to find a more careful way about doing it".

Linux. The server is a systemd service, and its unit says `Delegate=yes` (crucible/service.py),
so systemd hands the service's own cgroup to the user it runs as: no root, no user bus and no
linger are needed at run time. That is set up by `crucible service install`, which the WSL
setup and every upgrade already run with root. The first capped run reorganizes the service's
cgroup once, as cgroup v2 requires before a child cgroup can have a memory limit: everything
in it moves to a `server` leaf, and the memory controller is turned on for its children. The
capped engine is started inside its own child (`engine-<name>`), joining it before it execs,
so every page it allocates is charged there. Where the cgroup is not delegated (an install from
before this, a system without systemd), nothing is capped and the watchdog is the only guard,
as before.

Windows. The engine is put in a Job Object with JOB_OBJECT_LIMIT_JOB_MEMORY as soon as it is
spawned; the processes it starts are in the job with it. It needs no admin. The system refuses
an allocation past the limit, so the engine fails its load instead of being killed.

History: CRU-26 put `memory.max` 1 GiB above the watchdog's cap; CRU-41 replaced it.
"""
from __future__ import annotations

import ctypes
import errno
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CGROUP_ROOT = Path("/sys/fs/cgroup")
SERVER_LEAF = "server"
ENGINE_PREFIX = "engine-"


_ARMED: "int | None" = None
_LOCK = threading.Lock()


class CapError(Exception):
    ...


def arm(limit_bytes: int | None) -> None:
    """The next engine this process starts runs under `limit_bytes` (None: no cap). A
    measuring run arms it before its load and disarms it after (`armed`)."""
    global _ARMED
    with _LOCK:
        _ARMED = limit_bytes


def armed() -> int | None:
    with _LOCK:
        return _ARMED


class Armed:
    """`with Armed(limit):` around a measuring run's load."""

    def __init__(self, limit_bytes: int | None) -> None:
        self._limit = limit_bytes

    def __enter__(self) -> "Armed":
        arm(self._limit)
        return self

    def __exit__(self, *exc: Any) -> None:
        arm(None)


def hard_cap_for(watchdog_cap_bytes: int | None, host_total_bytes: int) -> int | None:
    """The engine's cap that goes with a watchdog cap: the same figure, at most the
    machine's total. On Linux it is `memory.high`, a throttle and never a kill (CRU-41), so it
    sits at the watchdog's cap, not above it; on Windows the Job Object refuses allocations
    past it, which ends the load and never kills either."""
    if watchdog_cap_bytes is None:
        return None
    return min(watchdog_cap_bytes, host_total_bytes)


# ---- Linux: cgroup v2, delegated to the service -----------------------------------------------


def own_cgroup(proc_self: Path = Path("/proc/self/cgroup")) -> str | None:
    """This process's cgroup v2 path ("/system.slice/crucible.service"), or None."""
    try:
        text = proc_self.read_text(encoding="ascii")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("0::"):
            return line[3:].strip() or None
    return None


def service_cgroup(root: Path = CGROUP_ROOT, own: str | None = None) -> Path | None:
    """The service's own cgroup directory when it is delegated to this user with the memory
    controller available, else None. A process already moved into the `server` leaf names the
    service's cgroup through its parent."""
    path = own if own is not None else own_cgroup()
    if path is None:
        return None
    directory = root / path.lstrip("/")
    if directory.name == SERVER_LEAF:
        directory = directory.parent
    try:
        controllers = (directory / "cgroup.controllers").read_text(encoding="ascii").split()
    except OSError:
        return None
    if "memory" not in controllers:
        return None
    if not os.access(directory / "cgroup.procs", os.W_OK) or not os.access(
        directory / "cgroup.subtree_control", os.W_OK
    ):
        return None
    return directory


def _write(path: Path, text: str) -> None:
    with open(path, "w", encoding="ascii") as handle:
        handle.write(text)


def prepare(service: Path) -> None:
    """Make `service` able to hold a capped child: everything in it moves to the `server`
    leaf (cgroup v2's no-internal-processes rule), then the memory controller is turned on for
    its children. Done once; a second call finds it done."""
    enabled = (service / "cgroup.subtree_control").read_text(encoding="ascii").split()
    if "memory" in enabled:
        return
    leaf = service / SERVER_LEAF
    leaf.mkdir(exist_ok=True)
    # A process the server forked before it moved (an nvidia-smi read) is still in the
    # service's own cgroup, and the kernel refuses the controller (EBUSY) until it is moved
    # or gone: move everything and try again (owens-pc, 2026-12-07, 2.0.71's first capped
    # run after a restart started its engine uncapped, `[Errno 16]`).
    for attempt in range(ENABLE_ATTEMPTS):
        _move_all(service, leaf)
        try:
            _write(service / "cgroup.subtree_control", "+memory")
            return
        except OSError as exc:
            if exc.errno != errno.EBUSY or attempt == ENABLE_ATTEMPTS - 1:
                raise
            time.sleep(ENABLE_RETRY_S)


ENABLE_ATTEMPTS = 20
ENABLE_RETRY_S = 0.1


def _move_all(service: Path, leaf: Path) -> None:
    for _ in range(5):
        pids = (service / "cgroup.procs").read_text(encoding="ascii").split()
        if not pids:
            return
        for pid in pids:
            try:
                _write(leaf / "cgroup.procs", pid)
            except ProcessLookupError:
                continue
            except OSError as exc:
                if exc.errno == errno.ESRCH:  # it ended between the read and the move
                    continue
                raise CapError(f"could not move pid {pid} into {leaf}: {exc}") from None


@dataclass
class LinuxCap:
    directory: Path
    limit_bytes: int

    def command(self, command: list[str]) -> list[str]:
        """`command` started inside this cgroup: a shell joins it, then execs the engine in
        its place (same pid), so nothing is allocated before it is in."""
        return [
            "/bin/sh", "-c", 'echo $$ > "$0/cgroup.procs" && exec "$@"',
            str(self.directory), *command,
        ]

    def peak_bytes(self) -> int | None:
        try:
            return int((self.directory / "memory.peak").read_text(encoding="ascii"))
        except (OSError, ValueError):
            return None

    def oom_kills(self) -> int | None:
        try:
            for line in (self.directory / "memory.events").read_text(encoding="ascii").splitlines():
                key, _, value = line.partition(" ")
                if key == "oom_kill":
                    return int(value)
        except (OSError, ValueError):
            return None
        return None

    def release(self) -> None:
        """Remove the cgroup once its engine has ended; one still holding a process is left
        (an engine still ending; the next capped start reuses or replaces it)."""
        try:
            self.directory.rmdir()
        except OSError:
            pass


def linux_cap(name: str, limit_bytes: int, root: Path = CGROUP_ROOT,
              own: str | None = None) -> LinuxCap | None:
    """A cgroup under the service for one engine, throttled past `limit_bytes`
    (`memory.high`) with no swap and no `memory.max`, or None where the service's cgroup is
    not delegated."""
    service = service_cgroup(root, own)
    if service is None:
        return None
    prepare(service)
    directory = service / f"{ENGINE_PREFIX}{name}"
    directory.mkdir(exist_ok=True)
    _write(directory / "memory.high", str(int(limit_bytes)))
    # No hard limit: a hard limit ends in an out-of-memory kill, a SIGKILL (CRU-41).
    _write(directory / "memory.max", "max")
    if (directory / "memory.swap.max").exists():
        # Over the cap the engine is stopped, not paged: paging is what the guards exist to
        # prevent (CRU-21).
        _write(directory / "memory.swap.max", "0")
    return LinuxCap(directory, int(limit_bytes))


# Within this of `memory.high`, an engine's own memory (what reclaiming cache cannot give
# back) is at its cap and the kernel is throttling it.
AT_CAP_NOISE_BYTES = 64 * 1024 * 1024


def _stat(directory: Path) -> dict[str, int]:
    found: dict[str, int] = {}
    for line in (directory / "memory.stat").read_text(encoding="ascii").splitlines():
        key, _, value = line.partition(" ")
        if value.strip().isdigit():
            found[key] = int(value)
    return found


def over_cap(root: Path = CGROUP_ROOT, own: str | None = None) -> int | None:
    """How far the most-held capped engine's own memory reaches into the last
    AT_CAP_NOISE_BYTES under its `memory.high` (0 when none does), or None where there is no
    capped engine to read. Its own memory is what reclaiming cannot give back: everything but
    its page cache (`file`, less `shmem`, which has nowhere to go with swap at 0). An engine
    whose own memory is at its cap is throttled by the kernel and cannot get under it, where
    one at its cap only for cache gives the cache back (CRU-41: Qwen4 sat at a 15.8 GB cap
    reading its 32 GB file and was never at risk)."""
    service = service_cgroup(root, own)
    if service is None:
        return None
    worst = None
    for directory in service.glob(f"{ENGINE_PREFIX}*"):
        try:
            high = (directory / "memory.high").read_text(encoding="ascii").strip()
            if high == "max":
                continue
            current = int((directory / "memory.current").read_text(encoding="ascii"))
            stat = _stat(directory)
        except (OSError, ValueError):
            continue
        own_bytes = current - max(0, stat.get("file", 0) - stat.get("shmem", 0))
        over = max(0, own_bytes - (int(high) - AT_CAP_NOISE_BYTES))
        worst = over if worst is None else max(worst, over)
    return worst


def relax(root: Path = CGROUP_ROOT, own: str | None = None) -> list[Path]:
    """Lift the throttle on every engine cgroup under the service (`memory.high` to max), so
    an engine the watchdog is stopping is not slowed in its own shutdown (CRU-41). Returns
    the cgroups it lifted."""
    service = service_cgroup(root, own)
    if service is None:
        return []
    lifted = []
    for directory in sorted(service.glob(f"{ENGINE_PREFIX}*")):
        try:
            _write(directory / "memory.high", "max")
            lifted.append(directory)
        except OSError:
            continue
    return lifted


# ---- Windows: a Job Object ---------------------------------------------------------------------


JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class _BasicLimit(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimit),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


@dataclass
class WindowsCap:
    handle: int
    limit_bytes: int

    def peak_bytes(self) -> int | None:
        info = _ExtendedLimit()
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.QueryInformationJobObject.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
        ]
        if not kernel32.QueryInformationJobObject(
            ctypes.c_void_p(self.handle), JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info), ctypes.sizeof(info), None,
        ):
            return None
        return int(info.PeakJobMemoryUsed)

    def oom_kills(self) -> int | None:
        return None

    def command(self, command: list[str]) -> list[str]:
        return command

    def release(self) -> None:
        """Close the job's handle. The job has no kill-on-close: closing it never ends a
        process, it only lets the job go once its processes have."""
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle(ctypes.c_void_p(self.handle))


def windows_cap(pid: int, limit_bytes: int) -> WindowsCap:
    """Put process `pid` (and what it starts from now on) in a new Job Object whose committed
    memory may not pass `limit_bytes`."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
    ]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise CapError(f"CreateJobObject failed with error {ctypes.get_last_error()}")  # type: ignore[attr-defined]
    info = _ExtendedLimit()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_JOB_MEMORY
    info.JobMemoryLimit = int(limit_bytes)
    if not kernel32.SetInformationJobObject(
        job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(info), ctypes.sizeof(info)
    ):
        error = ctypes.get_last_error()  # type: ignore[attr-defined]
        kernel32.CloseHandle(job)
        raise CapError(f"SetInformationJobObject failed with error {error}")
    process = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
    if not process:
        error = ctypes.get_last_error()  # type: ignore[attr-defined]
        kernel32.CloseHandle(job)
        raise CapError(f"OpenProcess({pid}) failed with error {error}")
    try:
        if not kernel32.AssignProcessToJobObject(job, process):
            error = ctypes.get_last_error()  # type: ignore[attr-defined]
            kernel32.CloseHandle(job)
            raise CapError(f"AssignProcessToJobObject({pid}) failed with error {error}")
    finally:
        kernel32.CloseHandle(process)
    return WindowsCap(int(job), int(limit_bytes))


# ---- one door for an engine's start ------------------------------------------------------------


def before_spawn(name: str, command: list[str]) -> "tuple[list[str], LinuxCap | None]":
    """The command to spawn under the armed cap, and the cap (Linux); the command unchanged
    where nothing is armed, on Windows (capped after the spawn) or where it cannot be capped."""
    limit = armed()
    if limit is None or sys.platform in ("win32", "darwin"):
        return command, None
    cap = linux_cap(name, limit)
    if cap is None:
        return command, None
    return cap.command(command), cap


def after_spawn(pid: int, linux: "LinuxCap | None") -> "LinuxCap | WindowsCap | None":
    """The cap that holds the spawned engine: the Linux one already does; on Windows the
    engine is put in its Job Object now."""
    if linux is not None:
        return linux
    limit = armed()
    if limit is None or sys.platform != "win32":
        return None
    return windows_cap(pid, limit)

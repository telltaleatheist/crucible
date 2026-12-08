"""Crucible's own updates, on updatekit (CRU-37, CRU-38).

Owen, 2026-12-07: "make it so we can push a release to github, pull up the crucible ui on mac
and windows, see an update now button, hit it, and itll update crucible on pc and wsl if im on
pc or on mac if im on mac". This module says whether a newer release is out (the check) and,
when a person clicks, starts it (CRU-38). Nothing installs by itself.

The check reads the apps catalog (updatekit; `[update] catalogs` in config.toml, else the
built-in list) and asks its homes for Crucible's newest full release carrying this machine's
installer and SHA256SUMS. It sends nothing that names the machine. It runs at start, every few
hours, and on demand; a failed check is retried quietly and says why. A server running from a
git checkout says so and offers no update. On a PC the server runs in WSL, but the machine is
updated by the Windows host's install (install.ps1), which also updates WSL: so the file asked
for there is the Windows one.
"""
from __future__ import annotations

import os
import threading
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import updatekit

from . import VERSION

APP_KEY = "crucible"
DEFAULT_CATALOGS = (
    "https://owenmorgan.com/apps/catalog.json",
    "https://raw.githubusercontent.com/telltaleatheist/crucible/main/catalog/apps.json",
)
STATE_DIR = "update"
# How long "Update now" holds the server against new work while the install starts; the
# restart ends it, a failure ends it at once (GET /v1/update).
HOLD_S = 900
OFF_ENV = "CRUCIBLE_UPDATE_CHECK"  # "off": no check at all (a machine with no network)


def from_checkout(package: Path | None = None) -> bool:
    """Whether this Crucible runs from a git checkout (a developer's), which updates by git."""
    here = (package or Path(__file__)).resolve().parent
    return (here.parent / ".git").exists()


def in_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower()
    except OSError:
        return False


def platform_key() -> tuple[str, str]:
    """The installer this machine updates with: on a PC's WSL guest, the Windows host's."""
    if in_wsl():
        return "windows", "x64"
    return updatekit.this_platform()


def catalogs(home: Path) -> tuple[str, ...]:
    """config.toml `[update] catalogs`, else the built-in list."""
    try:
        document = tomllib.loads((Path(home) / "config.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return DEFAULT_CATALOGS
    listed = (document.get("update") or {}).get("catalogs")
    if isinstance(listed, list) and listed and all(isinstance(url, str) for url in listed):
        return tuple(listed)
    return DEFAULT_CATALOGS


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SelfUpdate:
    """What the newest Crucible release is, kept fresh in the background."""

    def __init__(
        self, home: Path, *, version: str = VERSION,
        checkout: bool | None = None, sources: tuple[str, ...] | None = None,
        fetch: Callable[..., Any] = updatekit.fetch, check: Callable[..., Any] = updatekit.check,
        platform: tuple[str, str] | None = None, port: int = 7100,
    ) -> None:
        self.home = Path(home)
        self.port = port
        self.version = version
        self.checkout = from_checkout() if checkout is None else checkout
        self._sources = sources
        self._fetch = fetch
        self._check = check
        self._platform = platform
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.found: Any = None
        self.state: dict[str, Any] = {
            "current": version, "latest": None, "available": False, "notes": [],
            "checked_at": None, "error": None, "checkout": self.checkout, "source": None,
            "said": None, "skipped": None,
        }

    @property
    def state_dir(self) -> Path:
        return self.home / STATE_DIR

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            found = dict(self.state)
        found["install"] = install_status(self.state_dir, self.version)
        return found

    def check_now(self) -> dict[str, Any]:
        """Ask now. A failure leaves the last answer and says why in `error`."""
        if self.checkout:
            with self._lock:
                self.state.update(
                    checked_at=_now(), available=False,
                    error="this server runs from a git checkout; it updates by git, not here",
                )
            return self.snapshot()
        try:
            catalog, source = self._fetch(
                self._sources or catalogs(self.home), self.state_dir / "catalog.json"
            )
            # The release lists are kept with their ETags, so an unchanged list is a 304
            # (CRU-43); a test's own check takes no cache.
            extra = ({"cache_dir": self.state_dir / "lists"}
                     if self._check is updatekit.check else {})
            found = self._check(catalog, APP_KEY, self.version,
                                platform_key=self._platform or platform_key(), **extra)
        except Exception as exc:  # a failed check is said and retried, never raised
            with self._lock:
                self.state.update(checked_at=_now(), error=f"{type(exc).__name__}: {exc}")
            return self.snapshot()
        with self._lock:
            self.found = found
            newest = found.newest
            self.state.update(
                checked_at=_now(), source=source,
                latest=None if newest is None else newest.version,
                available=bool(found.available),
                notes=[{"version": release.version, "notes": release.notes, "page": release.page}
                       for release in found.newer],
                error=None if found.kind != "failed" else found.words,
                said=found.words,
                skipped=getattr(found, "skipped", None),
            )
        return self.snapshot()

    def start(self) -> None:
        """Check once at start, off the server's loop, and then only when asked (POST
        /v1/update/check: the window asks when it opens, the operator page when the person
        presses Check). Owen's ruling (CRU-43): "check at every start and when asked, never
        on a timer". `CRUCIBLE_UPDATE_CHECK=off` turns the start's check off."""
        # Downloads of an earlier update are never needed again (CRU-43).
        updatekit.Updater(self.state_dir).clear_downloads()
        record_finished(self.state_dir, self.version)
        if os.environ.get(OFF_ENV, "").lower() == "off":
            return

        def once() -> None:
            if not self._stop.is_set():
                self.check_now()

        threading.Thread(target=once, name="crucible-update-check", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()


__all__ = ["SelfUpdate", "catalogs", "from_checkout", "platform_key"]


# ---- "Update now" (CRU-38) -------------------------------------------------------------------

INSTALL_OUTPUT = "install-output.log"
TAIL_LINES = 15


class NothingToInstall(Exception):
    """There is no newer release to install, or no file of it for this machine."""


def _wslpath(path: Path) -> str:
    import subprocess

    done = subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, timeout=10)
    if done.returncode != 0:
        raise updatekit.UpdateRefused(f"cannot name {path} for Windows: {done.stderr.strip()}")
    return done.stdout.strip()


HELPERS = Path(__file__).resolve().parent / "updatehelper"
WINDOW_HELPER = "update-window.ps1"
NOTIFY_HELPER = "update-notify.sh"
LOCK_NAME = "update-lock.json"


def _helper(state_dir: Path, name: str) -> Path:
    """The helper copied beside the update log: the installed package is replaced while it
    runs, the state folder is not."""
    state_dir.mkdir(parents=True, exist_ok=True)
    copy = state_dir / name
    copy.write_bytes((HELPERS / name).read_bytes())
    return copy


# CRU-51: where the Windows host tells its guest which windowless Python it runs. The host
# writes it at every start (crucible/host/app.py, Host._publish_host_pointer).
HOST_RECORD = "host-installation.json"

# Run by the host's pythonw.exe (a windowless program, so starting it from WSL opens no
# console): it starts update-window.ps1 with CREATE_NO_WINDOW, in %TEMP% and with the output
# files the PowerShell launch used, then exits; the helper outlives it.
WINDOWLESS_LAUNCH = (
    "import os, subprocess, sys\n"
    "out, err = sys.argv[1], sys.argv[2]\n"
    "subprocess.Popen(['powershell.exe', *sys.argv[3:]], creationflags=0x08000000,\n"
    "                 cwd=os.environ.get('TEMP') or None, stdin=subprocess.DEVNULL,\n"
    "                 stdout=open(out, 'ab'), stderr=open(err, 'ab'), close_fds=True)\n"
)


def host_record(home: Path) -> dict[str, Any] | None:
    """What the Windows host wrote about itself into this guest (HOST_RECORD); None when it
    wrote nothing (an older host) or the file does not read."""
    import json

    try:
        found = json.loads((Path(home) / HOST_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and isinstance(found.get("pythonw"), str) else None


def _linux_path(windows_path: str) -> str:
    import subprocess

    done = subprocess.run(["wslpath", "-u", windows_path], capture_output=True, text=True,
                          timeout=10)
    if done.returncode != 0:
        raise updatekit.UpdateRefused(
            f"cannot name {windows_path} for WSL: {done.stderr.strip()}")
    return done.stdout.strip()


def _say(line: str) -> None:
    import sys

    print(f"crucible: {line}", file=sys.stderr)


def installer_command(state_dir: Path, version: str, file: Path, *,
                      wsl: bool | None = None, winpath: Callable[[Path], str] = _wslpath,
                      port: int = 7100,
                      record: Callable[[Path], "dict[str, Any] | None"] = host_record,
                      linuxpath: Callable[[str], str] = _linux_path,
                      say: Callable[[str], None] = _say) -> list[str]:
    """How this machine installs `file` (the release's own installer), through a helper that
    shows the person it is updating (CRU-46):
    - a PC (this server in WSL): update-window.ps1, started as a hidden Windows process so it
      is outside the service it restarts (a process in crucible.service's cgroup would be
      stopped with it). It runs the Windows host's install.ps1 hidden (which updates the host
      and then WSL; its output goes to install-output.log beside the update log) and shows
      "Updating Crucible to X" until the new version answers on `port`;
    - a Mac (and Linux): update-notify.sh, run by updatekit's detached runner in a session of
      its own, which runs install.sh between two notifications."""
    if wsl if wsl is not None else in_wsl():
        helper = winpath(_helper(state_dir, WINDOW_HELPER))
        script, log = winpath(file), winpath(state_dir / INSTALL_OUTPUT)
        arguments = ("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", helper,
                     "-Installer", script, "-Release", version, "-Log", log, "-Port", str(port))
        host = record(state_dir.parent)
        if host is not None:
            # CRU-51: a console program started from WSL gets a console window of its own,
            # which took Owen out of his game; the host's pythonw.exe has none, and it starts
            # the helper with CREATE_NO_WINDOW. The helper shows its own progress window.
            return [linuxpath(host["pythonw"]), "-c", WINDOWLESS_LAUNCH,
                    f"{log}.window", f"{log}.window.err", *arguments]
        why = (f"no {HOST_RECORD} from the Windows host in {state_dir.parent} (a host older "
               "than CRU-51), so the update starts through powershell.exe, which may flash a "
               "console window")
        say(why)
        try:
            updatekit.install.append_log(state_dir, "note", release=f"v{version}", why=why)
        except OSError:
            pass
        quoted = [f"'{part}'" for part in arguments]
        return [
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "Start-Process -WindowStyle Hidden -WorkingDirectory $env:TEMP "
            "-FilePath powershell.exe -ArgumentList "
            f"@({','.join(quoted)}) -RedirectStandardOutput '{log}.window' "
            f"-RedirectStandardError '{log}.window.err'",
        ]
    helper = _helper(state_dir, NOTIFY_HELPER)
    return ["sh", str(helper), str(file), version, str(state_dir / LOCK_NAME)]


def _tail(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-TAIL_LINES:])


def record_finished(state_dir: Path, current: str = VERSION) -> bool:
    """Write "finished" to the update log once the release it started is the version that
    runs (CRU-47). On a PC the install runs outside updatekit's runner, so nothing else
    ends the log: it stopped at "started" (owens-pc, 2026-12-07, 3.8.0 to 3.8.2). Written by
    the server that starts on the new version, once; True when it wrote it."""
    entries = updatekit.install.read_log(state_dir)
    if not entries:
        return False
    last = entries[-1]
    release = str(last.get("release") or "")
    if last.get("event") not in ("starting", "started") or release.lstrip("v") != current:
        return False
    try:
        updatekit.install.append_log(state_dir, "finished", release=release,
                                     by=f"crucible {current} at its start")
    except OSError:
        return False
    return True


def install_status(state_dir: Path, current: str = VERSION) -> dict[str, Any] | None:
    """The last update's progress: updatekit's log entry, and on a PC the end of the Windows
    installer's own output (where a failure's reason is). An update left at "started" whose
    release is the version now running finished: the install restarted the server, and on a
    PC the runner went with the old one (owens-pc, 2026-12-07, 2.0.77 to 2.0.78)."""
    entries = updatekit.install.read_log(state_dir)
    if not entries:
        return None
    last = dict(entries[-1])
    # The version running is the only proof (CRU-43): an update whose release is the version
    # now running finished, whatever its last entry says; a "failed" entry explains a
    # failure, and only while the old version still runs.
    if last.get("event") in ("starting", "started", "failed") and str(
        last.get("release", "")
    ).lstrip("v") == current:
        last["event"] = "finished"
    installer = _tail(state_dir / INSTALL_OUTPUT) + _tail(state_dir / f"{INSTALL_OUTPUT}.err")
    if installer:
        last["installer_output"] = installer
    return last


def start_install(updater_state: "SelfUpdate") -> dict[str, Any]:
    """Start the newest release's install, detached (the caller holds the updating hold)."""
    found = updater_state.found
    if found is None or not found.available:
        raise NothingToInstall("no newer release is known; check for updates first")
    state_dir = updater_state.state_dir

    def command(release: updatekit.Release, file: Path) -> list[str]:
        return installer_command(state_dir, release.version, file,
                                 port=getattr(updater_state, "port", 7100))

    hooks = updatekit.Hooks(installer_command=command)
    return updatekit.Updater(state_dir, hooks).install(found)

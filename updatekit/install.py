"""Download a release's file, check it against SHA256SUMS, and run its install detached.

Owen, 2026-12-07: "make it so we can push a release to github, pull up the crucible ui on mac
and windows, see an update now button, hit it, and itll update". Unsigned (Owen's call): the
SHA256SUMS check catches a corrupt or partial download, it is not a signature. Nothing here
decides to update: an app calls `Updater.install` when a person asked.

The app's own specifics come in through `Hooks`:
- `can_update()`: (True, "") or (False, why): an app that is busy refuses.
- `before_install(release)`: in the app's process, before anything runs (Crucible takes its
  updating hold).
- `installer_command(release, file)`: the command that installs `file`; by default a .ps1 runs
  with PowerShell, a .sh with sh, an .exe as itself.
- `after_install(release)`, `restart(release)`: commands the detached runner runs once the
  install has succeeded (the app itself may be restarting by then).

The install runs in a process of its own (`python -m updatekit.runner`), detached from the app,
so it survives the app's restart; it writes the update log the app reads back (`status`).

CRU-43, app-updater's install lessons:
- The file is downloaded by updatekit.download (stall timer, resume, a running hash, retries),
  and a SHA256SUMS mismatch gets one fresh download before the refusal names both hashes.
- `clear_downloads()` empties the downloads folder; an app calls it at every start, so a
  finished or abandoned update leaves nothing behind.
- `announce(release)`: a command showing the person "Updating X to V, it will reopen" (a small
  window on Windows, osascript on a Mac). It is a courtesy: the runner starts it and goes on
  whether or not it shows.
- `restore(release)`: a command that starts the old copy again when the install fails, so it
  can say why. The runner runs it after a failed command.
- The next start trusts only the version it is running: the log's last entry explains a
  failure, and is not proof of success.
- Because the runner belongs to the installed copy, a change to it takes effect one release
  later.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .catalog import http_get
from .download import DownloadFailed, download_checked
from .releases import Release, Source, UpdateCheck

LOG_NAME = "update-log.jsonl"
OUTPUT_NAME = "update-output.log"
PLAN_NAME = "update-plan.json"


class UpdateRefused(Exception):
    """An install that did not start, with the reason a person reads."""


@dataclass
class Hooks:
    can_update: Callable[[], tuple[bool, str]] = lambda: (True, "")
    before_install: Callable[[Release], None] = lambda release: None
    installer_command: "Callable[[Release, Path], list[str]] | None" = None
    after_install: Callable[[Release], "list[str] | None"] = lambda release: None
    restart: Callable[[Release], "list[str] | None"] = lambda release: None
    announce: Callable[[Release], "list[str] | None"] = lambda release: None
    restore: Callable[[Release], "list[str] | None"] = lambda release: None
    # Download progress, said about four times a second: (bytes done, bytes in all or None).
    progress: "Callable[[int, int | None], None] | None" = None
    # Extra environment for the runner's commands (the app's home, say).
    environment: dict[str, str] = field(default_factory=dict)


def sums_line(sums: str, name: str) -> str | None:
    """The digest SHA256SUMS gives `name` ("<64 hex>  <name>" or "<hex> *<name>"), lower case;
    None when it gives none."""
    for line in sums.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].lstrip("*") == name and len(parts[0]) == 64:
            return parts[0].lower()
    return None


def default_command(file: Path) -> list[str]:
    suffix = file.suffix.lower()
    if suffix == ".ps1":
        return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(file)]
    if suffix == ".sh":
        return ["sh", str(file)]
    if suffix == ".exe":
        return [str(file)]
    raise UpdateRefused(
        f"no default way to run {file.name}; the app's installer_command hook must say how"
    )


def append_log(directory: Path, event: str, **facts: Any) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **facts}
    with open(directory / LOG_NAME, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def read_log(directory: Path) -> list[dict[str, Any]]:
    try:
        lines = (directory / LOG_NAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        try:
            found.append(json.loads(line))
        except ValueError:
            continue
    return found


Download = Callable[[str], bytes]
FetchFile = Callable[..., Any]


class Updater:
    """One app's updates: its state folder (downloads, the plan, the log) and its hooks."""

    def __init__(self, state_dir: Path, hooks: Hooks | None = None, *,
                 download: Download = http_get, python: str | None = None,
                 spawn: "Callable[[list[str], Path, dict[str, str]], Any] | None" = None,
                 fetch_file: FetchFile = download_checked) -> None:
        self.state_dir = Path(state_dir)
        self.hooks = hooks or Hooks()
        self._download = download
        self._fetch_file = fetch_file
        self._python = python or sys.executable
        self._spawn = spawn or spawn_detached

    def clear_downloads(self) -> None:
        """Empty the downloads folder (CRU-43): called at every start of the app."""
        shutil.rmtree(self.state_dir / "downloads", ignore_errors=True)

    def status(self) -> dict[str, Any] | None:
        """The update log's last entry: started, finished or failed (with why); None before any."""
        entries = read_log(self.state_dir)
        return entries[-1] if entries else None

    def fetch(self, check: UpdateCheck) -> tuple[Release, Path]:
        """The newest release's file, downloaded and checked against its SHA256SUMS, from the
        first source whose copy checks out."""
        if not check.available or check.newest is None:
            raise UpdateRefused(check.words if check.kind != "newer" else "no source carries it")
        reasons = []
        for source in check.sources:
            try:
                return check.newest, self._fetch_one(check.newest, source)
            except (OSError, UpdateRefused, DownloadFailed) as exc:
                reasons.append(f"{source.home}: {exc}")
        raise UpdateRefused("the download did not check out: " + "; ".join(reasons))

    def _fetch_one(self, release: Release, source: Source) -> Path:
        sums = self._download(source.sums_url).decode("utf-8", "replace")
        wanted = sums_line(sums, source.file_name)
        if wanted is None:
            raise UpdateRefused(f"SHA256SUMS of {release.tag} does not list {source.file_name}")
        folder = self.state_dir / "downloads" / release.tag
        try:
            done = self._fetch_file(source.file_url, folder / source.file_name, wanted,
                                    on_progress=self.hooks.progress)
        except DownloadFailed as exc:
            raise UpdateRefused(f"{exc}; it was not run") from None
        return Path(done.path)

    def install(self, check: UpdateCheck) -> dict[str, Any]:
        """Start the update a person asked for: refused when the app says it is busy, or when
        the download does not check out (both logged); otherwise the app's before_install, then
        the install runs detached. Returns what was started."""
        ready, why = self.hooks.can_update()
        if not ready:
            append_log(self.state_dir, "refused", why=why)
            raise UpdateRefused(why)
        try:
            release, file = self.fetch(check)
        except UpdateRefused as exc:
            append_log(self.state_dir, "failed", why=str(exc),
                       release=None if check.newest is None else check.newest.tag)
            raise
        hook = self.hooks.installer_command
        install = hook(release, file) if hook is not None else default_command(file)
        commands = [install]
        for later in (self.hooks.after_install(release), self.hooks.restart(release)):
            if later:
                commands.append(later)
        self.hooks.before_install(release)
        plan: dict[str, Any] = {"release": release.tag, "version": release.version,
                                "commands": commands}
        announce, restore = self.hooks.announce(release), self.hooks.restore(release)
        if announce:
            plan["announce"] = announce
        if restore:
            plan["on_failure"] = restore
        self.state_dir.mkdir(parents=True, exist_ok=True)
        plan_path = self.state_dir / PLAN_NAME
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        append_log(self.state_dir, "starting", release=release.tag, file=str(file))
        env = {**os.environ, **self.hooks.environment}
        self._spawn(runner_argv(self._python, plan_path), self.state_dir, env)
        return {"started": True, "release": release.tag, "log": str(self.state_dir / LOG_NAME)}


def runner_argv(python: str, plan: Path) -> list[str]:
    """The runner, found where this updatekit is, whether or not it is installed in `python`."""
    home = str(Path(__file__).resolve().parent.parent)
    return [python, "-c",
            f"import sys; sys.path.insert(0, {home!r}); from updatekit.runner import main; "
            "sys.exit(main(sys.argv[1:]))", str(plan)]


def spawn_detached(argv: list[str], cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
    """Start `argv` so that it outlives the caller: its own session on POSIX; on Windows a
    detached process with no console window (nothing takes focus)."""
    output = open(cwd / OUTPUT_NAME, "ab")  # noqa: SIM115 - the child owns it from here
    options: dict[str, Any] = {"cwd": str(cwd), "env": env, "stdin": subprocess.DEVNULL,
                               "stdout": output, "stderr": subprocess.STDOUT}
    if sys.platform == "win32":
        options["creationflags"] = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )
    else:
        options["start_new_session"] = True
    try:
        return subprocess.Popen(argv, **options)
    finally:
        output.close()

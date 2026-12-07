"""Downloading a release's file so a slow or broken connection cannot ruin it (CRU-43).

These are the lessons of app-updater (github.com/telltaleatheist/app-updater v0.3.0,
src/download.ts and http.ts), BookForge's TypeScript updater, which has been proven on real
networks:

- **No limit on the whole body.** A big installer on a slow line takes as long as it takes.
  What is limited is silence: the headers must come within `header_timeout_s`, and after that
  `stall_s` (30 s) without a single byte ends the attempt. The timer starts again with every
  chunk.
- **Resume.** The body goes to `<name>.part`. A retry asks for `Range: bytes=<part size>-`.
  A 206 counts only when its Content-Range starts exactly at that size; anything else (a
  200, or a range starting elsewhere) starts over from nothing. A `.part` left behind by an
  earlier download is deleted when a new download begins.
- **Written at its offset, hashed as it arrives.** Each chunk is written at its own offset,
  and a running SHA-256 is kept of the bytes as they arrived. The finished file is hashed
  again from disk. A mismatch then says which went wrong: the bytes that arrived, or the
  bytes that were stored.
- **Retries within a budget.** A 5xx, a 429, a reset connection or a stall is retried, at most
  `attempts` times in all, waiting 1, 2, 4 ... s in between (or what Retry-After says). A
  4xx other than 429 is not retried.
- **Progress about four times a second**, never more often: `on_progress(done, total)`.
"""
from __future__ import annotations

import hashlib
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

HEADER_TIMEOUT_S = 20.0
STALL_S = 30.0
ATTEMPTS = 5
CHUNK = 256 * 1024
PROGRESS_S = 0.25
USER_AGENT = "updatekit"
_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")

Open = Callable[[urllib.request.Request, float], Any]
Progress = Callable[[int, "int | None"], None]


class DownloadFailed(Exception):
    """A download that did not finish, with the reason a person reads."""


class Retryable(DownloadFailed):
    """A failure the next attempt may get past (a 5xx, a 429, a reset, a stall)."""

    def __init__(self, message: str, wait_s: float | None = None, *,
                 restart: bool = False) -> None:
        super().__init__(message)
        self.wait_s = wait_s
        self.restart = restart


@dataclass(frozen=True)
class Downloaded:
    path: Path
    sha256: str
    size: int
    attempts: int
    resumed: bool


def _open(request: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.urlopen(request, timeout=timeout)


def _set_stall_timer(answer: Any, stall_s: float) -> None:
    """After the headers, every read waits at most `stall_s` for its next bytes."""
    for path in (("fp", "raw", "_sock"), ("fp", "_sock")):
        found: Any = answer
        for name in path:
            found = getattr(found, name, None)
            if found is None:
                break
        if isinstance(found, socket.socket):
            found.settimeout(stall_s)
            return


def _retry_after(headers: Any) -> float | None:
    value = None if headers is None else headers.get("Retry-After")
    try:
        return None if value is None else min(float(value), 60.0)
    except ValueError:
        return None


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


class _Attempt:
    """One request: from the .part's size if resuming, else from nothing."""

    def __init__(self, url: str, part: Path, *, opener: Open, header_timeout_s: float,
                 stall_s: float, progress: Callable[[int, "int | None"], None]) -> None:
        self.url = url
        self.part = part
        self.opener = opener
        self.header_timeout_s = header_timeout_s
        self.stall_s = stall_s
        self.progress = progress
        self.resumed = False

    def run(self, digest: Any, offset: int) -> tuple[Any, int]:
        """Fetch from `offset`; returns the running hash and the bytes now held. A server that
        will not resume at `offset` starts the hash over."""
        headers = {"User-Agent": USER_AGENT, "Accept": "application/octet-stream"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(self.url, headers=headers)
        try:
            answer = self.opener(request, self.header_timeout_s)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset:
                raise Retryable("the server would not resume at "
                                f"{offset} bytes (416); starting over", restart=True) from None
            if exc.code == 429 or exc.code >= 500:
                raise Retryable(f"the server answered {exc.code}",
                                _retry_after(exc.headers)) from None
            raise DownloadFailed(f"the server answered {exc.code} for {self.url}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout) as exc:
            raise Retryable(f"no answer: {getattr(exc, 'reason', exc)}") from None
        with answer:
            status = getattr(answer, "status", None) or answer.getcode()
            total: int | None = None
            if offset and status == 206:
                found = _RANGE.match(answer.headers.get("Content-Range", "") or "")
                if found is None or int(found.group(1)) != offset:
                    # Not the bytes after the ones held: start over (app-updater's rule).
                    raise _StartOver(
                        f"the server sent {answer.headers.get('Content-Range')!r} for a resume "
                        f"at {offset}")
                self.resumed = True
                total = None if found.group(3) == "*" else int(found.group(3))
            else:
                if offset:
                    digest, offset = hashlib.sha256(), 0  # a 200: the whole body again
                length = answer.headers.get("Content-Length")
                total = int(length) if length and length.isdigit() else None
            _set_stall_timer(answer, self.stall_s)
            mode = "r+b" if offset else "wb"
            with open(self.part, mode) as handle:
                position = offset
                while True:
                    try:
                        block = answer.read(CHUNK)
                    except (socket.timeout, TimeoutError):
                        raise _Stalled(position, digest,
                                       f"no bytes for {self.stall_s:g} s at {position}") from None
                    except (ConnectionError, OSError) as exc:
                        raise _Stalled(position, digest, f"the connection broke: {exc}") from None
                    if not block:
                        break
                    handle.seek(position)
                    handle.write(block)
                    digest.update(block)
                    position += len(block)
                    self.progress(position, total)
            if total is not None and position != total:
                raise _Stalled(position, digest,
                               f"the body ended at {position} of {total} bytes")
            return digest, position


class _StartOver(Retryable):
    pass


class _Stalled(Retryable):
    def __init__(self, position: int, digest: Any, message: str) -> None:
        super().__init__(message)
        self.position = position
        self.digest = digest


def download(
    url: str, destination: Path, *, expected_sha256: str | None = None,
    attempts: int = ATTEMPTS, header_timeout_s: float = HEADER_TIMEOUT_S,
    stall_s: float = STALL_S, on_progress: Progress | None = None, opener: Open = _open,
    sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
) -> Downloaded:
    """Download `url` to `destination` (through `<destination>.part`), resuming and retrying
    as the module says. With `expected_sha256`, a body that hashes otherwise is refused,
    naming both hashes and whether it arrived or was stored wrong."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    part.unlink(missing_ok=True)  # a .part from an earlier download is not this one's
    last = [0.0]

    def progress(done: int, total: int | None) -> None:
        now = clock()
        if on_progress is not None and (now - last[0] >= PROGRESS_S or done == total):
            last[0] = now
            on_progress(done, total)

    attempt = _Attempt(url, part, opener=opener, header_timeout_s=header_timeout_s,
                       stall_s=stall_s, progress=progress)
    digest: Any = hashlib.sha256()
    held = 0
    reasons: list[str] = []
    done = False
    number = 0
    for number in range(1, attempts + 1):
        wait: float | None = None
        try:
            digest, held = attempt.run(digest, held)
            done = True
            break
        except _StartOver as exc:
            reasons.append(str(exc))
            digest, held = hashlib.sha256(), 0
            part.unlink(missing_ok=True)
        except _Stalled as exc:
            reasons.append(str(exc))
            digest, held = exc.digest, exc.position
        except Retryable as exc:
            reasons.append(str(exc))
            wait = exc.wait_s
            if exc.restart:
                digest, held = hashlib.sha256(), 0
                part.unlink(missing_ok=True)
        if number < attempts:
            sleep(wait if wait is not None else min(2.0 ** (number - 1), 30.0))
    if not done:
        raise DownloadFailed(f"{url} did not download in {attempts} attempt(s): "
                             + "; ".join(reasons[-3:]))
    arrived = digest.hexdigest()
    stored = _hash_file(part)
    if expected_sha256 is not None:
        wanted = expected_sha256.lower()
        if arrived != wanted:
            part.unlink(missing_ok=True)
            raise ChecksumMismatch(
                f"{destination.name}: the bytes that ARRIVED hash to {arrived}; SHA256SUMS "
                f"says {wanted}", arrived=arrived, wanted=wanted)
        if stored != wanted:
            part.unlink(missing_ok=True)
            raise ChecksumMismatch(
                f"{destination.name}: the bytes arrived right ({arrived}) but were STORED "
                f"wrong: the file on disk hashes to {stored}", arrived=stored, wanted=wanted)
    elif stored != arrived:
        part.unlink(missing_ok=True)
        raise DownloadFailed(f"{destination.name} was stored wrong: it arrived as {arrived} "
                             f"and the file on disk hashes to {stored}")
    os.replace(part, destination)
    return Downloaded(destination, stored, destination.stat().st_size, number, attempt.resumed)


class ChecksumMismatch(DownloadFailed):
    def __init__(self, message: str, *, arrived: str, wanted: str) -> None:
        super().__init__(message)
        self.arrived = arrived
        self.wanted = wanted


def download_checked(url: str, destination: Path, expected_sha256: str, **options: Any) -> Downloaded:
    """`download` against SHA256SUMS: a mismatch gets one fresh download, then the refusal
    names both hashes."""
    try:
        return download(url, destination, expected_sha256=expected_sha256, **options)
    except ChecksumMismatch as first:
        try:
            return download(url, destination, expected_sha256=expected_sha256, **options)
        except ChecksumMismatch as second:
            raise ChecksumMismatch(
                f"{second}; a fresh download did the same (first try: {first.arrived})",
                arrived=second.arrived, wanted=second.wanted) from None


__all__ = ["ChecksumMismatch", "DownloadFailed", "Downloaded", "download", "download_checked"]

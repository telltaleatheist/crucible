from __future__ import annotations

import hashlib
import importlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

# The package exports the function `download`; the module is reached by its full name.
dl = importlib.import_module("updatekit.download")

# CRU-43: app-updater's download lessons, against a real local server.

BODY = bytes(range(256)) * 4096  # 1 MiB
SHA = hashlib.sha256(BODY).hexdigest()


class Server:
    """Each request takes the next behaviour from `script`; the last one repeats."""

    def __init__(self) -> None:
        self.script: list[str] = ["whole"]
        self.seen: list[dict[str, str]] = []
        self.etag = '"r1"'
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                server.seen.append(dict(self.headers))
                if self.path.startswith("/releases"):
                    return server.releases(self)
                how = server.script.pop(0) if len(server.script) > 1 else server.script[0]
                getattr(server, how)(self)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def whole(self, h: BaseHTTPRequestHandler) -> None:
        start = _range_start(h)
        if start:
            h.send_response(206)
            h.send_header("Content-Range", f"bytes {start}-{len(BODY) - 1}/{len(BODY)}")
            h.send_header("Content-Length", str(len(BODY) - start))
            h.end_headers()
            h.wfile.write(BODY[start:])
            return
        h.send_response(200)
        h.send_header("Content-Length", str(len(BODY)))
        h.end_headers()
        h.wfile.write(BODY)

    def stall(self, h: BaseHTTPRequestHandler) -> None:
        """Half the body, then silence longer than the stall timer."""
        h.send_response(200)
        h.send_header("Content-Length", str(len(BODY)))
        h.end_headers()
        h.wfile.write(BODY[: len(BODY) // 2])
        h.wfile.flush()
        time.sleep(1.0)

    def wrong_range(self, h: BaseHTTPRequestHandler) -> None:
        """A 206 that starts at 0, not where the .part ends."""
        h.send_response(206)
        h.send_header("Content-Range", f"bytes 0-{len(BODY) - 1}/{len(BODY)}")
        h.send_header("Content-Length", str(len(BODY)))
        h.end_headers()
        h.wfile.write(BODY)

    def wrong_bytes(self, h: BaseHTTPRequestHandler) -> None:
        bad = bytearray(BODY)
        bad[1000] ^= 0xFF
        h.send_response(200)
        h.send_header("Content-Length", str(len(bad)))
        h.end_headers()
        h.wfile.write(bytes(bad))

    def busy(self, h: BaseHTTPRequestHandler) -> None:
        h.send_response(503)
        h.send_header("Retry-After", "0")
        h.end_headers()

    def releases(self, h: BaseHTTPRequestHandler) -> None:
        if h.headers.get("If-None-Match") == self.etag:
            h.send_response(304)
            h.end_headers()
            return
        body = json.dumps([{"tag_name": "v1.2.3", "assets": [
            {"name": "install.sh", "browser_download_url": "files/install.sh"},
            {"name": "SHA256SUMS", "browser_download_url": "/abs/SHA256SUMS"}]}]).encode()
        h.send_response(200)
        h.send_header("ETag", self.etag)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)


def _range_start(h: BaseHTTPRequestHandler) -> int:
    value = h.headers.get("Range") or ""
    return int(value[6:].rstrip("-")) if value.startswith("bytes=") else 0


@pytest.fixture
def server() -> Iterator[Server]:
    found = Server()
    yield found
    found.httpd.shutdown()


def fetch(server: Server, tmp_path: Path, **options: Any) -> dl.Downloaded:
    return dl.download(server.url + "/file", tmp_path / "file.bin", stall_s=0.3,
                       sleep=lambda s: None, **options)


def test_a_whole_download_checks_out(server: Server, tmp_path: Path) -> None:
    done = fetch(server, tmp_path, expected_sha256=SHA)
    assert done.sha256 == SHA and done.path.read_bytes() == BODY and done.attempts == 1
    assert not (tmp_path / "file.bin.part").exists()


def test_a_stall_is_resumed_with_a_range_from_where_it_stopped(server: Server, tmp_path: Path) -> None:
    server.script = ["stall", "whole"]
    done = fetch(server, tmp_path, expected_sha256=SHA)
    assert done.path.read_bytes() == BODY and done.resumed and done.attempts == 2
    assert server.seen[1]["Range"] == f"bytes={len(BODY) // 2}-"


def test_a_resume_the_server_answers_at_another_offset_starts_over(server: Server, tmp_path: Path) -> None:
    server.script = ["stall", "wrong_range", "whole"]
    done = fetch(server, tmp_path, expected_sha256=SHA)
    assert done.path.read_bytes() == BODY and done.attempts == 3
    assert "Range" not in server.seen[2]  # started over from nothing


def test_wrong_bytes_get_one_fresh_try_then_a_refusal_naming_both_hashes(
    server: Server, tmp_path: Path,
) -> None:
    server.script = ["wrong_bytes"]
    with pytest.raises(dl.ChecksumMismatch) as refused:
        dl.download_checked(server.url + "/file", tmp_path / "file.bin", SHA, stall_s=0.3,
                            sleep=lambda s: None)
    assert SHA in str(refused.value) and "ARRIVED" in str(refused.value)
    assert refused.value.arrived != SHA and len(server.seen) == 2
    assert not (tmp_path / "file.bin").exists() and not (tmp_path / "file.bin.part").exists()
    server.script = ["wrong_bytes", "whole"]
    assert dl.download_checked(server.url + "/file", tmp_path / "file.bin", SHA,
                               stall_s=0.3, sleep=lambda s: None).sha256 == SHA


def test_a_5xx_is_retried_within_the_budget(server: Server, tmp_path: Path) -> None:
    server.script = ["busy", "busy", "whole"]
    assert fetch(server, tmp_path, expected_sha256=SHA).attempts == 3
    server.script = ["busy"]
    with pytest.raises(dl.DownloadFailed, match="in 2 attempt"):
        fetch(server, tmp_path, attempts=2)


def test_a_stale_part_is_deleted_when_a_download_begins(server: Server, tmp_path: Path) -> None:
    (tmp_path / "file.bin.part").write_bytes(b"x" * 5000)
    done = fetch(server, tmp_path, expected_sha256=SHA)
    assert done.path.read_bytes() == BODY and "Range" not in server.seen[0]


def test_progress_is_said_about_four_times_a_second_at_most(server: Server, tmp_path: Path) -> None:
    said: list[tuple[int, Any]] = []
    fetch(server, tmp_path, on_progress=lambda done, total: said.append((done, total)))
    assert said[-1] == (len(BODY), len(BODY)) and len(said) <= 3


def test_a_release_list_sends_its_etag_and_a_304_is_read_from_the_cache(
    server: Server, tmp_path: Path,
) -> None:
    from updatekit import releases

    url = server.url + "/releases/app/list.json"
    first = releases.get_list(url, {}, cache_dir=tmp_path)
    again = releases.get_list(url, {}, cache_dir=tmp_path)
    assert first == again and server.seen[-1]["If-None-Match"] == '"r1"'
    listed = releases.parse(json.loads(first), base=url)
    assert listed[0].assets["install.sh"] == server.url + "/releases/app/files/install.sh"
    assert listed[0].assets["SHA256SUMS"] == server.url + "/abs/SHA256SUMS"

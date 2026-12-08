from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import pytest

from crucible import hosttools


def test_the_mac_build_is_pinned_with_a_full_digest() -> None:
    build = hosttools.AUDIOCPP_BUILDS["darwin-arm64"]
    assert build.url.endswith("/audio-v0.9.7-bin-macos-arm64-metal.tar.gz")
    assert re.fullmatch(r"[0-9a-f]{64}", build.sha256)
    assert build.bytes == 42_090_031
    assert build.root == "."
    assert "fish_drama3" in build.provenance
    assert hosttools.audiocpp_build("linux-x86_64") is None


UPSTREAM_CONVERTER = Path(__file__).parent / "fixtures" / "audiocpp_v0.9.7_fish_drama3_convert.py"


def _archive_with(programs: tuple[str, ...], extra: tuple[str, ...] = (),
                  converter: bytes | None = None) -> bytes:
    """What upstream ships: the programs at the archive root (`./name`), beside tools/ and
    model_specs/, of which only the fish_drama3 converter and its spec are placed."""
    raw = io.BytesIO()
    if converter is None:
        converter = UPSTREAM_CONVERTER.read_bytes()
    files = {name: f"#!/bin/sh\necho fake {name}\n".encode() for name in (*programs, *extra)}
    files["tools/gguf/fish_drama3_convert.py"] = converter
    files["model_specs/fish_drama3.json"] = b'{"family": "fish_drama3"}'
    with tarfile.open(fileobj=raw, mode="w:gz") as bundle:
        for name, body in files.items():
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(body)
            info.mode = 0o755
            bundle.addfile(info, io.BytesIO(body))
    return raw.getvalue()


def test_the_converter_patch_is_recorded_against_upstreams_file() -> None:
    patch = hosttools.AUDIOCPP_CONVERTER_PATCH
    original = UPSTREAM_CONVERTER.read_bytes()
    assert hashlib.sha256(original).hexdigest() == patch.original_sha256
    patched = patch.apply(original.decode("utf-8"))
    assert hashlib.sha256(patched.encode("utf-8")).hexdigest() == patch.patched_sha256
    assert 'parser.add_argument("--dense-type", choices=("f16", "q8_0")' in patched
    assert "arguments.backbone_type = arguments.dense_type" in patched


def test_the_converter_is_placed_patched_beside_its_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive_with(hosttools.AUDIOCPP_PROGRAMS)
    _pinned(monkeypatch, archive)
    hosttools.ensure_audiocpp(tmp_path, fetch=_fetch_from(archive))
    placed = hosttools.audiocpp_converter_path(tmp_path)
    assert hashlib.sha256(placed.read_bytes()).hexdigest() == (
        hosttools.AUDIOCPP_CONVERTER_PATCH.patched_sha256)
    # The converter finds model_specs/ two levels above itself.
    assert (placed.parents[2] / "model_specs" / "fish_drama3.json").is_file()
    stamp = json.loads(hosttools.audiocpp_stamp(tmp_path).read_text())
    assert stamp["converter_patch"] == hosttools.AUDIOCPP_CONVERTER_PATCH.patched_sha256


def test_a_converter_the_patch_was_not_recorded_against_places_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive_with(hosttools.AUDIOCPP_PROGRAMS, converter=b"print('other')\n")
    _pinned(monkeypatch, archive)
    with pytest.raises(hosttools.HostToolError) as refused:
        hosttools.ensure_audiocpp(tmp_path, fetch=_fetch_from(archive))
    assert refused.value.code == "tool_unpack_failed"
    assert "not the file the patch was recorded against" in refused.value.message
    assert not hosttools.audiocpp_stamp(tmp_path).exists()


def test_a_stamp_from_before_the_converter_places_it_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive_with(hosttools.AUDIOCPP_PROGRAMS)
    build = _pinned(monkeypatch, archive)
    hosttools.ensure_audiocpp(tmp_path, fetch=_fetch_from(archive))
    stamp = hosttools.audiocpp_stamp(tmp_path)
    record = json.loads(stamp.read_text())
    del record["converter_patch"]
    stamp.write_text(json.dumps(record))
    assert not hosttools.audiocpp_placed(tmp_path, build)
    assert "placed" in hosttools.ensure_audiocpp(tmp_path, fetch=_fetch_from(archive))
    assert hosttools.audiocpp_placed(tmp_path, build)


def _pinned(monkeypatch: pytest.MonkeyPatch, archive: bytes, *, sha256: str | None = None):
    build = hosttools.ToolBuild(
        version="v0.9.7-metal",
        url="https://example.invalid/audio-v0.9.7-bin-macos-arm64-metal.tar.gz",
        sha256=sha256 or hashlib.sha256(archive).hexdigest(),
        bytes=len(archive),
        root=".",
        provenance="a test archive",
    )
    monkeypatch.setattr(hosttools, "audiocpp_build", lambda platform_key=None: build)
    return build


def _fetch_from(archive: bytes):
    def fetch(url: str, destination: Path) -> str:
        destination.write_bytes(archive)
        return hashlib.sha256(archive).hexdigest()

    return fetch


def test_the_pinned_archive_is_placed_and_stamped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive_with(hosttools.AUDIOCPP_PROGRAMS, extra=("audiocpp_cli",))
    build = _pinned(monkeypatch, archive)
    said = hosttools.ensure_audiocpp(tmp_path, fetch=_fetch_from(archive))
    assert "v0.9.7-metal placed" in said
    for name in hosttools.AUDIOCPP_PROGRAMS:
        assert hosttools.audiocpp_path(tmp_path, name).read_text().startswith("#!/bin/sh")
    assert not hosttools.audiocpp_path(tmp_path, "audiocpp_cli").exists()
    stamp = json.loads(hosttools.audiocpp_stamp(tmp_path).read_text())
    assert stamp["sha256"] == build.sha256 and stamp["programs"] == list(
        hosttools.AUDIOCPP_PROGRAMS
    )
    assert hosttools.audiocpp_placed(tmp_path, build)
    assert "already at" in hosttools.ensure_audiocpp(tmp_path, fetch=_fetch_from(archive))


def test_bytes_that_do_not_match_the_pin_place_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive_with(hosttools.AUDIOCPP_PROGRAMS)
    _pinned(monkeypatch, archive, sha256="0" * 64)
    with pytest.raises(hosttools.HostToolError) as refused:
        hosttools.ensure_audiocpp(tmp_path, fetch=_fetch_from(archive))
    assert refused.value.code == "tool_sha_mismatch"
    assert not hosttools.audiocpp_path(tmp_path).exists()
    assert not hosttools.audiocpp_stamp(tmp_path).exists()


def test_an_archive_missing_a_program_places_none_of_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive_with(("audiocpp_server",))
    _pinned(monkeypatch, archive)
    with pytest.raises(hosttools.HostToolError) as refused:
        hosttools.ensure_audiocpp(tmp_path, fetch=_fetch_from(archive))
    assert refused.value.code == "tool_unpack_failed"
    assert "audiocpp_gguf" in refused.value.message
    assert not hosttools.audiocpp_path(tmp_path).exists()


def test_a_host_with_no_pin_is_refused_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(hosttools, "audiocpp_build", lambda platform_key=None: None)
    with pytest.raises(hosttools.HostToolError) as refused:
        hosttools.ensure_audiocpp(tmp_path)
    assert refused.value.code == "tool_unpinned"
    assert "Drama 3" in refused.value.message

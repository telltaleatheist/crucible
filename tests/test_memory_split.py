from __future__ import annotations

from pathlib import Path

import pytest

from crucible import procmemory
from crucible.accelerator import ProbeError

# CRU-25: what a model must hold, apart from file pages the system can take back.

GIB = 1024**3


def _rollup(proc: Path, pid: int, **kb: int) -> None:
    (proc / str(pid)).mkdir(parents=True, exist_ok=True)
    lines = ["55a0-7fff ---p 00000000 00:00 0  [rollup]"]
    lines += [f"{key}:  {value} kB" for key, value in kb.items()]
    (proc / str(pid) / "smaps_rollup").write_text("\n".join(lines) + "\n", encoding="ascii")


def test_held_is_anonymous_and_shared_not_file_pages(tmp_path: Path) -> None:
    # Qwen4 on owens-pc while loading: 14.5 GB of the GGUF's pages, 0.3 GB it must hold
    _rollup(tmp_path, 10, Rss=14_846_308, Pss=14_843_762, Pss_Anon=239_604,
            Pss_File=14_528_578, Pss_Shmem=75_776)
    _rollup(tmp_path, 11, Pss=100, Pss_Anon=60, Pss_File=40, Pss_Shmem=0)
    assert procmemory.linux_held_bytes([10, 11, 12], tmp_path) == (239_604 + 75_776 + 60) * 1024
    assert procmemory.linux_file_bytes([10, 11, 12], tmp_path) == (14_528_578 + 40) * 1024


def test_a_kernel_that_does_not_split_its_pss_gives_the_whole_pss(tmp_path: Path) -> None:
    _rollup(tmp_path, 10, Rss=200, Pss=150)
    assert procmemory.linux_held_bytes([10], tmp_path) == 150 * 1024
    assert procmemory.linux_file_bytes([10], tmp_path) is None
    _rollup(tmp_path, 11, Rss=200)
    with pytest.raises(ProbeError):
        procmemory.linux_held_bytes([11], tmp_path)


def test_the_mapped_weights_are_the_weight_files_mappings_counted_once(tmp_path: Path) -> None:
    (tmp_path / "10").mkdir()
    gguf = "/home/u/.crucible/models/qwen4/Qwen4-35B-A3B-IQ4_XS.gguf"
    (tmp_path / "10" / "maps").write_text("\n".join([
        f"7f0000000000-7f02ceb7a000 r--p 4fd486000 08:20 123  {gguf}",
        f"7f1000000000-7f12ceb7a000 r--p 4fd486000 08:20 123  {gguf}",  # same range again
        "7f2000000000-7f2020000000 r-xp 00000000 08:20 9  /usr/lib/libcublasLt.so.13",
        "7f3000000000-7f3000100000 rw-p 00000000 00:00 0",
        "7f4000000000-7f4001000000 r--p 00000000 08:20 7  /m/model-00001-of-00002.safetensors",
    ]) + "\n", encoding="utf-8")
    engram = 0x7F02CEB7A000 - 0x7F0000000000
    assert procmemory.linux_mapped_weights_bytes([10, 11], tmp_path) == engram + 0x1000000

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from crucible import memorycap

# CRU-26: a hard memory cap for a measuring run's engine, above the watchdog's.

GIB = 1024**3


def _service(tmp_path: Path, controllers: str = "memory pids") -> Path:
    service = tmp_path / "system.slice" / "crucible.service"
    service.mkdir(parents=True)
    (service / "cgroup.controllers").write_text(controllers + "\n")
    (service / "cgroup.subtree_control").write_text("\n")
    (service / "cgroup.procs").write_text("")
    return service


def test_a_delegated_service_cgroup_is_found_from_its_own_or_its_leaf(tmp_path: Path) -> None:
    service = _service(tmp_path)
    assert memorycap.service_cgroup(tmp_path, "/system.slice/crucible.service") == service
    (service / "server").mkdir()
    assert memorycap.service_cgroup(tmp_path, "/system.slice/crucible.service/server") == service


def test_no_memory_controller_or_no_cgroup_means_no_cap(tmp_path: Path) -> None:
    _service(tmp_path, controllers="pids")
    assert memorycap.service_cgroup(tmp_path, "/system.slice/crucible.service") is None
    assert memorycap.service_cgroup(tmp_path, "/nowhere") is None


def test_the_engine_gets_its_own_capped_child_with_no_swap(tmp_path: Path) -> None:
    service = _service(tmp_path)
    cap = memorycap.linux_cap("llama-server", 14 * GIB, tmp_path,
                              "/system.slice/crucible.service")
    assert cap is not None
    assert (service / "server").is_dir()
    assert (service / "cgroup.subtree_control").read_text() == "+memory"
    assert (cap.directory / "memory.high").read_text() == str(14 * GIB)
    assert (cap.directory / "memory.max").read_text() == "max"  # never a kill (CRU-41)
    assert cap.directory.name == "engine-llama-server"
    command = cap.command(["llama-server", "-m", "x.gguf"])
    assert command[:3] == ["/bin/sh", "-c", 'echo $$ > "$0/cgroup.procs" && exec "$@"']
    assert command[3] == str(cap.directory) and command[4:] == ["llama-server", "-m", "x.gguf"]
    cap.release()  # a real cgroup directory goes; this fake one keeps its files, and stays


def test_the_cap_sits_at_the_watchdog_s_and_under_the_total() -> None:
    assert memorycap.hard_cap_for(12 * GIB, 17 * GIB) == 12 * GIB
    assert memorycap.hard_cap_for(18 * GIB, 17 * GIB) == 17 * GIB
    assert memorycap.hard_cap_for(None, 17 * GIB) is None


def test_nothing_is_capped_unless_a_measuring_run_armed_it() -> None:
    assert memorycap.armed() is None
    assert memorycap.before_spawn("x", ["a"]) == (["a"], None)
    with memorycap.Armed(5 * GIB):
        assert memorycap.armed() == 5 * GIB
    assert memorycap.armed() is None


@pytest.mark.skipif(sys.platform != "win32", reason="a Job Object is Windows'")
def test_a_job_object_refuses_an_allocation_past_its_limit() -> None:
    script = "b = bytearray({size}); print('held')"
    small = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1); "
                              + script.format(size=100 * 1024 * 1024)])
    cap = memorycap.windows_cap(small.pid, 300 * 1024 * 1024)
    assert small.wait(30) == 0
    cap.release()
    big = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1); "
                            + script.format(size=600 * 1024 * 1024)])
    cap = memorycap.windows_cap(big.pid, 300 * 1024 * 1024)
    assert big.wait(30) != 0
    cap.release()


def test_a_busy_controller_write_is_retried_after_moving_what_was_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    service = _service(tmp_path)
    writes: list[tuple[str, str]] = []
    busy = [True]

    def write(path: Path, text: str) -> None:
        writes.append((path.name, text))
        if path.name == "cgroup.subtree_control" and busy[0]:
            busy[0] = False
            raise OSError(errno.EBUSY, "Device or resource busy")
        path.write_text(text)

    monkeypatch.setattr(memorycap, "_write", write)
    monkeypatch.setattr(memorycap, "ENABLE_RETRY_S", 0)
    memorycap.prepare(service)
    assert [name for name, _ in writes].count("cgroup.subtree_control") == 2
    assert (service / "cgroup.subtree_control").read_text() == "+memory"


def test_a_tripped_guard_lifts_every_engine_s_throttle(tmp_path: Path) -> None:
    service = _service(tmp_path)
    cap = memorycap.linux_cap("vllm", 3 * GIB, tmp_path, "/system.slice/crucible.service")
    assert cap is not None
    lifted = memorycap.relax(tmp_path, "/system.slice/crucible.service")
    assert lifted == [service / "engine-vllm"]
    assert (service / "engine-vllm" / "memory.high").read_text() == "max"


def test_an_engine_whose_own_memory_is_at_its_cap_reads_as_over_and_cache_does_not(
    tmp_path: Path,
) -> None:
    _service(tmp_path)
    cap = memorycap.linux_cap("vllm", 3 * GIB, tmp_path, "/system.slice/crucible.service")
    assert cap is not None
    own = "/system.slice/crucible.service"
    MIB = 1024 * 1024
    # Qwen4 reading its file: at the cap, nearly all of it page cache
    (cap.directory / "memory.current").write_text(str(3 * GIB))
    (cap.directory / "memory.stat").write_text(f"anon {300 * MIB}\nfile {2700 * MIB}\nshmem 0\n")
    assert memorycap.over_cap(tmp_path, own) == 0
    # vLLM held at its cap: its own memory is the cap, its cache already given back
    (cap.directory / "memory.stat").write_text(f"anon {3000 * MIB}\nfile {72 * MIB}\nshmem {40 * MIB}\n")
    assert memorycap.over_cap(tmp_path, own) == 3 * GIB - 32 * MIB - (3 * GIB - 64 * MIB)
    memorycap.relax(tmp_path, own)
    assert memorycap.over_cap(tmp_path, own) is None

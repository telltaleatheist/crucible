from __future__ import annotations

import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from crucible import orphans, procgroup
from crucible.engines import base

# CRU-42: an engine whose leader died leaves the rest of its group holding the card.

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX's")


def _stat(proc: Path, pid: int, ppid: int, pgrp: int, state: str = "S",
          comm: str = "VLLM::EngineCore") -> None:
    (proc / str(pid)).mkdir(parents=True, exist_ok=True)
    (proc / str(pid) / "stat").write_text(f"{pid} ({comm}) {state} {ppid} {pgrp} {pgrp} 0\n")
    (proc / str(pid) / "comm").write_text(comm + "\n")


def test_the_group_s_live_members_are_read_from_proc(tmp_path: Path) -> None:
    _stat(tmp_path, 100, 1, 99)
    _stat(tmp_path, 101, 100, 99, comm="weird (name) x")
    _stat(tmp_path, 102, 1, 99, state="Z")
    _stat(tmp_path, 200, 1, 200)
    assert sorted(procgroup.group_members(99, tmp_path)) == [100, 101]


@posix_only
def test_what_is_left_of_a_group_is_sent_sigterm_until_it_is_gone() -> None:
    left = [[254082, 254081], [254082, 254081], []]
    sent: list[tuple[int, int]] = []
    assert procgroup.finish_group(
        254080, "vllm", 5, "log", members=lambda pgid: left[0] if len(left) == 1 else left.pop(0),
        signal_group=lambda pgid, sig: sent.append((pgid, sig)), sleep=lambda s: None,
    ) is True
    assert sent == [(254080, signal.SIGTERM)]
    assert procgroup.finish_group(1, "x", 5, "log", members=lambda pgid: []) is False


@posix_only
def test_a_group_that_will_not_end_is_never_killed_harder() -> None:
    sent: list[int] = []
    clock = iter(range(0, 1000, 3))
    with pytest.raises(procgroup.ProcessGroupError) as refused:
        procgroup.finish_group(
            7, "vllm", 20, "log", members=lambda pgid: [8],
            signal_group=lambda pgid, sig: sent.append(sig),
            clock=lambda: float(next(clock)), sleep=lambda s: None,
        )
    assert "never -9" in str(refused.value)
    assert set(sent) == {signal.SIGTERM}


@posix_only
def test_a_real_leader_s_death_leaves_no_member_running() -> None:
    # The leader starts a child in its own group, then dies; the child is the orphan.
    leader = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys; subprocess.Popen([sys.executable, '-c', "
         "'import time; time.sleep(120)']); print('ok', flush=True)"],
        stdout=subprocess.PIPE, start_new_session=True,
    )
    assert leader.stdout is not None and leader.stdout.readline().strip() == b"ok"
    leader.wait(10)
    deadline = time.monotonic() + 5
    while not procgroup.group_members(leader.pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert procgroup.group_members(leader.pid), "the child should still be running"
    assert procgroup.stop_gracefully(leader, "test", 10, "log") is True
    assert procgroup.group_members(leader.pid) == []


def test_the_card_is_waited_for_until_it_stops_falling() -> None:
    reads = iter([10_000_000_000, 6_000_000_000, 2_000_000_000, 1_990_000_000])
    assert base.wait_for_card_release(lambda: next(reads), wait_s=5, poll_s=0) == 1_990_000_000


def test_an_orphan_is_a_service_process_whose_parents_do_not_reach_the_server(
    tmp_path: Path,
) -> None:
    proc, service = tmp_path / "proc", tmp_path / "crucible.service"
    (service / "server").mkdir(parents=True)
    (service / "engine-vllm").mkdir()
    (service / "cgroup.procs").write_text("")
    (service / "server" / "cgroup.procs").write_text("500\n501\n")
    (service / "engine-vllm" / "cgroup.procs").write_text("600\n601\n")
    _stat(proc, 500, 1, 500, comm="crucible")      # the server
    _stat(proc, 501, 500, 501, comm="worker")      # its child
    _stat(proc, 600, 1, 599)                       # the EngineCore, its leader gone
    _stat(proc, 601, 600, 599, comm="resource_tracker")
    found = orphans.find(500, service=service, proc=proc)
    assert found == [{"pid": 600, "name": "VLLM::EngineCore"},
                     {"pid": 601, "name": "resource_tracker"}]
    assert "kill 600 601" in orphans.words(found)


def test_doctor_names_an_orphaned_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crucible import local
    from crucible.cli import doctor

    monkeypatch.setattr(local, "connection", lambda home: ("http://x", "n", "t"))
    monkeypatch.setattr(local, "request", lambda url, **o: {
        "crucible": True, "name": "n", "pid": 500, "supervised": True})
    monkeypatch.setattr(orphans, "find", lambda pid: [{"pid": 600, "name": "VLLM::EngineCore"}])
    host = doctor.Host(home=tmp_path, backend=None, backend_refusal=None,
                       config=object(), config_refusal=None, ladder=None)  # type: ignore[arg-type]
    section = doctor.check_server(host)
    assert section.findings[0].code == "orphan_engine"
    assert section.findings[0].fix == "kill 600"

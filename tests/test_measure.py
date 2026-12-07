from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from crucible import measure
from crucible.api.schemas import TaskCreate
from crucible.errors import ApiError

# CRU-20: crucible measure loads through Crucible's doors and records what it took.

GIB = 1024**3


class FakeDoor:
    def __init__(self, machine: "FakeMachine", *, fail_load: bool = False,
                 fail_chat: bool = False) -> None:
        self.machine = machine
        self.calls: list[tuple[str, Any]] = []
        self.fail_load = fail_load
        self.fail_chat = fail_chat

    def load(self, model: str, form: str | None, context: int) -> dict[str, Any]:
        self.calls.append(("load", (model, form, context)))
        if self.fail_load:
            raise ApiError(409, "insufficient_kv_cache", "no room")
        self.machine.resident = [model]
        self.machine.used = 20 * GIB  # 2 GiB desktop + 18 GiB model
        return {}

    def chat(self, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
        self.calls.append(("chat", (model, max_tokens)))
        if self.fail_chat:
            raise ApiError(500, "engine_died", "gone")
        self.machine.used = 21 * GIB  # the KV filling while it answers
        return {"usage": {"prompt_tokens": 1010, "completion_tokens": 200}}

    def unload(self, model: str) -> None:
        self.calls.append(("unload", model))
        self.machine.resident = []
        self.machine.used = 2 * GIB


class FakeMachine:
    def __init__(self, idle: str | None = None, free: int = 22 * GIB) -> None:
        self.used = 2 * GIB
        self.resident: list[str] = []
        self.idle = idle
        self.free = free
        self.engine = 0
        self.available = 12 * GIB
        self.pressure: int | None = None
        self.swap_steps: list[int] = [0]
        self.reads = 0

    @property
    def swap(self) -> int:
        value = self.swap_steps[min(self.reads, len(self.swap_steps) - 1)]
        self.reads += 1
        return value

    def machine(self) -> measure.Machine:
        return measure.Machine(
            name="test-pc", backend="cuda-linux", card_used=lambda: self.used,
            free_bytes=lambda: self.free, pids=lambda: [os.getpid()], host_available=lambda: 9 * GIB,
            idle_reason=lambda: self.idle, resident_models=lambda: list(self.resident),
        )


PLAN = measure.Plan("demo", "cuda-linux", None, 16384, need_bytes=19 * GIB)


def run(tmp_path: Path, fake: FakeMachine, door: FakeDoor, plan: measure.Plan = PLAN):
    return measure.run(
        plan, fake.machine(), door, home=tmp_path, engine="vllm", engine_build="vllm 0.29",
        launch_flags=("--dtype", "bfloat16"), crucible_version="9.9.9", sample_s=0.01,
    )


def test_a_run_records_the_peak_over_the_baseline_with_its_provenance(tmp_path: Path) -> None:
    fake = FakeMachine()
    found = run(tmp_path, fake, FakeDoor(fake))
    assert found.card_bytes == 19 * GIB  # 21 GiB at the peak, 2 GiB before the load
    assert found.card_before_bytes == 2 * GIB
    assert found.basis == "measured" and found.machine == "test-pc"
    assert found.engine_build == "vllm 0.29" and found.launch_flags == ("--dtype", "bfloat16")
    assert (found.prompt_tokens, found.reply_tokens) == (1010, 200)
    assert found.date == found.measured_at[:10]
    assert fake.resident == []


def test_the_run_is_kept_beside_footprints_and_merged_into_the_card(tmp_path: Path) -> None:
    fake = FakeMachine()
    run(tmp_path, fake, FakeDoor(fake))
    assert json.loads((tmp_path / "measurements.json").read_text())["demo|cuda-linux|"]
    assert not (tmp_path / "footprints.json").exists()
    card = measure.merge_card(tmp_path, "demo", "cuda-linux", None, None)
    assert card["measured_memory"]["card_bytes"] == 19 * GIB
    assert card["measured_memory"]["machine"] == "test-pc"
    assert card["write_alone"] is None
    manifest_card = {"write_alone": {"tok_s": 1}}
    merged = measure.merge_card(tmp_path, "demo", "cuda-linux", None, manifest_card)
    assert merged["write_alone"] == {"tok_s": 1} and "measured_memory" in merged
    assert measure.merge_card(tmp_path, "demo", "cuda-linux", "q8", None) is None
    assert measure.merge_card(tmp_path, "other", "cuda-linux", None, manifest_card) is manifest_card


def test_a_new_run_replaces_the_old_one_for_the_same_model_and_form(tmp_path: Path) -> None:
    fake = FakeMachine()
    run(tmp_path, fake, FakeDoor(fake))
    again = measure.Plan("demo", "cuda-linux", None, 8192, need_bytes=19 * GIB)
    run(tmp_path, fake, FakeDoor(fake), again)
    assert len(json.loads((tmp_path / "measurements.json").read_text())) == 1
    assert measure.read(tmp_path, "demo", "cuda-linux", None)["context"] == 8192


def test_nothing_is_loaded_while_the_machine_is_not_at_rest(tmp_path: Path) -> None:
    fake = FakeMachine(idle="qwen3.5-9b is resident")
    door = FakeDoor(fake)
    with pytest.raises(ApiError) as refused:
        run(tmp_path, fake, door)
    assert refused.value.code == "machine_not_idle"
    assert door.calls == []


def test_a_load_the_card_says_will_not_fit_is_refused_before_it_starts(tmp_path: Path) -> None:
    fake = FakeMachine(free=10 * GIB)
    door = FakeDoor(fake)
    with pytest.raises(ApiError) as refused:
        run(tmp_path, fake, door)
    assert refused.value.code == "measure_will_not_fit"
    assert "10.0 GiB is free" in refused.value.message
    assert door.calls == []


def test_a_failed_load_leaves_nothing_resident_and_records_nothing(tmp_path: Path) -> None:
    fake = FakeMachine()
    with pytest.raises(ApiError) as refused:
        run(tmp_path, fake, FakeDoor(fake, fail_load=True))
    assert refused.value.code == "insufficient_kv_cache"
    assert fake.resident == [] and not (tmp_path / "measurements.json").exists()


def test_a_chat_that_fails_still_unloads_the_model(tmp_path: Path) -> None:
    fake = FakeMachine()
    door = FakeDoor(fake, fail_chat=True)
    with pytest.raises(ApiError):
        run(tmp_path, fake, door)
    assert door.calls[-1] == ("unload", "demo") and fake.resident == []
    assert not (tmp_path / "measurements.json").exists()


def test_a_cancelled_run_unloads_the_model(tmp_path: Path) -> None:
    fake = FakeMachine()
    door = FakeDoor(fake)
    with pytest.raises(measure.Cancelled):
        measure.run(
            PLAN, fake.machine(), door, home=tmp_path, engine="vllm", engine_build="b",
            launch_flags=(), crucible_version="9", cancelled=lambda: True, sample_s=0.01,
        )
    assert door.calls[-1] == ("unload", "demo")


def test_a_mac_run_has_no_card_and_records_host_memory(tmp_path: Path) -> None:
    fake = FakeMachine()
    machine = fake.machine()
    mac = measure.Machine(**{**machine.__dict__, "card_used": None, "backend": "mlx-darwin"})
    found = measure.run(
        measure.Plan("demo", "mlx-darwin", None, 4096, need_bytes=1 * GIB), mac,
        FakeDoor(fake), home=tmp_path, engine="mlx-lm", engine_build="b", launch_flags=(),
        crucible_version="9", sample_s=0.01,
    )
    assert found.card_bytes is None and found.total_bytes == found.host_bytes


def test_the_snippet_names_the_figure_and_its_provenance(tmp_path: Path) -> None:
    fake = FakeMachine()
    text = measure.snippet(run(tmp_path, fake, FakeDoor(fake)))
    assert "test-pc" in text and "vllm 0.29" in text and "--dtype bfloat16" in text
    assert f"memory_bytes_estimate = {19 * GIB}" in text


def test_a_measure_task_names_a_model_and_takes_no_other_task_s_fields() -> None:
    assert TaskCreate(type="measure", model="qwen3.5-9b").request() == {
        "type": "measure", "model": "qwen3.5-9b", "form": None, "context": None,
        "cap_bytes": None, "free_floor": None, "hard_cap_bytes": None, "single": None, "confirm": None, "speed": None,
        "kind": None,
    }
    with pytest.raises(ValueError):
        TaskCreate(type="measure")
    with pytest.raises(ValueError):
        TaskCreate(type="measure", model="x", id="model")


def test_the_task_s_own_checks_refuse_what_cannot_be_measured_here() -> None:
    from crucible.backend import Backend, Gpu
    from crucible.tasks.validate import validate_measure

    backend = Backend(kind="cuda-linux", platform="linux", arch="x86_64",
                      gpu=Gpu(vendor="nvidia", name="t", vram_bytes=24 * GIB), detail="")
    for request, code in (
        ({"model": "no-such-model"}, "unknown_model"),
        ({"model": "qwen3.8-27b-8bit"}, "model_not_for_this_host"),
        ({"model": "qwen3.5-9b", "context": 1024}, "context_over_limit"),
        ({"model": "qwen3.5-9b", "context": 10_000_000}, "context_over_limit"),
        ({"model": "qwen3.5-4b-bside", "form": "q2"}, "unknown_form"),
    ):
        with pytest.raises(ApiError) as refused:
            validate_measure(None, backend, request)  # type: ignore[arg-type]
        assert refused.value.code == code, request
    validate_measure(None, backend, {"model": "qwen3.5-9b", "context": 16384})  # type: ignore[arg-type]


# ---- the guards (CRU-21) -----------------------------------------------------------------


class GuardedDoor(FakeDoor):
    """A door whose load runs as long as the engine lives: it waits for the guard's kill."""

    def __init__(self, machine: "FakeMachine", killed: "list[list[int]]") -> None:
        super().__init__(machine)
        self.killed = killed

    def load(self, model: str, form: str | None, context: int) -> dict[str, Any]:
        self.calls.append(("load", (model, form, context)))
        self.machine.resident = [model]
        self.machine.engine = 9 * GIB
        for _ in range(200):
            if self.killed:
                self.machine.resident = []
                raise ApiError(409, "engine_exited", "the engine ended while loading")
            time.sleep(0.01)
        raise AssertionError("the guard never ended the engine")


def guarded(fake: FakeMachine, killed: list[list[int]], **overrides: Any) -> measure.Machine:
    base = fake.machine()
    return measure.Machine(**{
        **base.__dict__,
        "engine_bytes": lambda pids: fake.engine,
        "host_memory": lambda: (fake.available, 16 * GIB),
        "swap_used": lambda: fake.swap,
        "pressure": lambda: fake.pressure,
        "kill": lambda pids: killed.append(list(pids)),
        **overrides,
    })


def stopped_run(tmp_path: Path, fake: FakeMachine, **limits: Any):
    killed: list[list[int]] = []
    door = GuardedDoor(fake, killed)
    found = measure.run(
        PLAN, guarded(fake, killed), door, home=tmp_path, engine="vllm", engine_build="b",
        launch_flags=(), crucible_version="9", sample_s=0.01, guard_interval_s=0.01,
        environ={}, **limits,
    )
    return found, door, killed


def test_an_engine_over_its_cap_is_ended_and_the_run_is_a_limit(tmp_path: Path) -> None:
    fake = FakeMachine()
    found, door, killed = stopped_run(tmp_path, fake, cap_bytes=4 * GIB)
    assert isinstance(found, measure.Limit)
    assert found.guard == "memory cap" and found.observed_bytes == 9 * GIB
    assert "did not fit at context 16,384: stopped by memory cap at 9.00 GiB" in found.message
    assert killed and killed[0] == [os.getpid()]
    assert door.calls[-1] == ("unload", "demo") and fake.resident == []
    assert not (tmp_path / "footprints.json").exists()


def test_the_limit_is_kept_and_merged_into_the_card(tmp_path: Path) -> None:
    fake = FakeMachine()
    stopped_run(tmp_path, fake, cap_bytes=4 * GIB)
    card = measure.merge_card(tmp_path, "demo", "cuda-linux", None, None)
    assert "did not fit at context 16,384" in card["measured_limit"]["message"]
    assert "measured_memory" not in card
    # a smaller context that fits makes the limit at that context or below stale
    ok = FakeMachine()
    measure.run(
        measure.Plan("demo", "cuda-linux", None, 32768, need_bytes=GIB), ok.machine(),
        FakeDoor(ok), home=tmp_path, engine="vllm", engine_build="b", launch_flags=(),
        crucible_version="9", sample_s=0.01, environ={},
    )
    after = measure.merge_card(tmp_path, "demo", "cuda-linux", None, None)
    assert "measured_limit" not in after and "measured_memory" in after


def test_a_tighter_limit_is_not_replaced_by_a_looser_one(tmp_path: Path) -> None:
    fake = FakeMachine()
    stopped_run(tmp_path, fake, cap_bytes=4 * GIB)
    killed: list[list[int]] = []
    bigger = measure.Plan("demo", "cuda-linux", None, 65536, need_bytes=GIB)
    measure.run(
        bigger, guarded(fake, killed), GuardedDoor(fake, killed), home=tmp_path,
        engine="vllm", engine_build="b", launch_flags=(), crucible_version="9",
        sample_s=0.01, guard_interval_s=0.01, environ={}, cap_bytes=4 * GIB,
    )
    assert measure.read(tmp_path, "demo", "cuda-linux", None, limit=True)["context"] == 16384


def test_free_memory_under_the_floor_ends_the_engine(tmp_path: Path) -> None:
    fake = FakeMachine()
    fake.available = 1 * GIB  # of 16
    found, _, killed = stopped_run(tmp_path, fake, cap_bytes=64 * GIB, free_floor=0.15)
    assert found.guard == "free-memory floor" and killed


def test_swap_that_grows_ends_the_engine(tmp_path: Path) -> None:
    fake = FakeMachine()
    fake.swap_steps = [0, 2 * GIB]
    found, _, killed = stopped_run(tmp_path, fake, cap_bytes=64 * GIB, free_floor=0.01)
    assert found.guard == "swap growth" and killed


def test_critical_pressure_ends_the_engine_and_warn_does_not(tmp_path: Path) -> None:
    fake = FakeMachine()
    fake.pressure = 4
    found, _, _ = stopped_run(tmp_path, fake, cap_bytes=64 * GIB, free_floor=0.01)
    assert found.guard == "memory pressure"
    machine = guarded(FakeMachine(), [])
    quiet = measure.Guard(
        measure.Machine(**{**machine.__dict__, "pressure": lambda: 2}),
        measure.Guards(cap_bytes=64 * GIB, free_floor=0.01), lambda text: None,
    )
    assert quiet.check() is None


def test_the_default_cap_is_what_was_free_less_a_margin() -> None:
    machine = FakeMachine().machine()
    assert measure.default_guards(machine, 16 * GIB, cap_bytes=None, free_floor=None) == (
        measure.Guards(cap_bytes=14 * GIB,
                       free_floor=measure.FREE_FLOOR_OTHER)
    )
    mac = measure.Machine(**{**machine.__dict__, "backend": "mlx-darwin"})
    assert measure.default_guards(mac, 40 * GIB, cap_bytes=None, free_floor=None).free_floor == 0.15
    assert measure.default_guards(mac, 40 * GIB, cap_bytes=None, free_floor=None).cap_bytes == 36 * GIB
    assert measure.default_guards(mac, 1 * GIB, cap_bytes=None, free_floor=0.5).cap_bytes == GIB


def test_a_run_does_not_start_with_the_cuda_spill_switch_on(tmp_path: Path) -> None:
    fake = FakeMachine()
    door = FakeDoor(fake)
    with pytest.raises(ApiError) as refused:
        measure.run(
            PLAN, fake.machine(), door, home=tmp_path, engine="vllm", engine_build="b",
            launch_flags=(), crucible_version="9",
            environ={"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"},
        )
    assert refused.value.code == "measure_spill_risk" and door.calls == []


def test_the_swap_and_pressure_readers_parse_a_mac() -> None:
    from crucible import procmemory

    text = "total = 2048.00M  used = 1023.25M  free = 1024.75M  (encrypted)"
    assert procmemory.parse_swap_usage(text) == int(1023.25 * 1024**2)
    assert procmemory.parse_swap_usage("total = 0.00M  used = 0.00M  free = 0.00M") == 0
    with pytest.raises(Exception):
        procmemory.parse_swap_usage("nonsense")


# ---- ending an engine (CRU-21 review): SIGTERM only where CUDA may be held ---------------


def _watch_signals(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    import signal

    sent: list[int] = []
    monkeypatch.setattr(measure.os, "kill", lambda pid, sig: sent.append(sig))
    monkeypatch.setattr(measure.accelerator, "process_alive", lambda pid: True)
    monkeypatch.setattr(measure.procgroup, "RESEND_SECONDS", 0.05)
    assert signal.SIGTERM not in (0,)
    return sent


def test_an_engine_that_may_hold_cuda_is_never_sigkilled(monkeypatch: pytest.MonkeyPatch) -> None:
    import signal

    sent = _watch_signals(monkeypatch)
    assert measure.kill_processes([4242], deadline_s=0.3) is False
    assert sent and set(sent) == {signal.SIGTERM}
    assert len(sent) > 1  # resent, not sent once


def test_a_cuda_machine_s_kill_never_escalates(monkeypatch: pytest.MonkeyPatch) -> None:
    import signal

    sent = _watch_signals(monkeypatch)
    monkeypatch.setattr(measure, "KILL_DEADLINE_S", 0.3)
    monkeypatch.setattr(measure.procmemory, "host_memory", lambda: (1, 2))
    cuda = measure.machine_here(
        name="pc", backend="cuda-linux", pids=lambda: [4242],
        idle_reason=lambda: None, resident_models=lambda: [],
    )
    assert cuda.kill([4242]) is False
    assert signal.SIGKILL not in sent


def test_a_mac_engine_is_sigkilled_after_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    import signal

    sent = _watch_signals(monkeypatch)
    assert measure.kill_processes([4242], escalate=True, deadline_s=0.2) is True
    assert sent[-1] == signal.SIGKILL


def test_a_guard_that_cannot_end_the_engine_says_so_and_stops_resending(tmp_path: Path) -> None:
    fake = FakeMachine()
    calls: list[list[int]] = []
    said: list[str] = []

    def stubborn(pids: Any) -> bool:
        calls.append(list(pids))
        return False

    machine = guarded(fake, [], kill=stubborn)
    fake.engine = 9 * GIB
    guard = measure.Guard(machine, measure.Guards(cap_bytes=GIB, free_floor=0.01),
                          said.append, 0.01)
    guard.start()
    time.sleep(0.2)
    guard.stop()
    assert guard.tripped is not None and len(calls) == 1
    assert guard.still_ending and "never SIGKILLed" in said[-1]


# ---- a guard trip with a request in flight must not hang the run (CRU-21, 2026-12-06) -------


class HangingChatDoor(GuardedDoor):
    """Loads at once, then a chat that never comes back by itself: the engine's side is
    waiting on the relay, and the relay on the engine."""

    def __init__(self, machine: "FakeMachine", killed: "list[list[int]]",
                 release: threading.Event, hang_unload: bool = False) -> None:
        super().__init__(machine, killed)
        self.release = release
        self.hang_unload = hang_unload
        self.unload_started = threading.Event()

    def load(self, model: str, form: str | None, context: int) -> dict[str, Any]:
        self.machine.resident = [model]
        self.machine.engine = 9 * GIB
        return {}

    def chat(self, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
        self.release.wait(30)
        raise ApiError(503, "engine_stopped", "the engine was stopped")

    def unload(self, model: str) -> None:
        self.unload_started.set()
        if self.hang_unload:
            time.sleep(5)
        else:
            self.machine.resident = []


def _hung_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door_args: dict[str, Any],
              on_trip_releases: bool):
    monkeypatch.setattr(measure, "ABANDON_AFTER_TRIP_S", 0.3)
    monkeypatch.setattr(measure, "UNLOAD_WAIT_S", 0.3)
    fake = FakeMachine()
    killed: list[list[int]] = []
    release = threading.Event()
    door = HangingChatDoor(fake, killed, release, **door_args)
    machine = guarded(fake, killed, on_trip=release.set if on_trip_releases else (lambda: None))
    began = time.monotonic()
    found = measure.run(
        PLAN, machine, door, home=tmp_path, engine="vllm", engine_build="b", launch_flags=(),
        crucible_version="9", sample_s=0.01, guard_interval_s=0.01, environ={},
        cap_bytes=4 * GIB,
    )
    return found, time.monotonic() - began, door, release


def test_a_guard_trip_aborts_the_requests_open_to_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found, took, _, _ = _hung_run(tmp_path, monkeypatch, {}, on_trip_releases=True)
    assert isinstance(found, measure.Limit) and found.guard == "memory cap"
    assert took < 5 and found.left_resident == ()


def test_a_chat_that_never_comes_back_is_abandoned_and_the_limit_still_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found, took, _, release = _hung_run(tmp_path, monkeypatch, {}, on_trip_releases=False)
    release.set()
    assert isinstance(found, measure.Limit) and took < 5
    assert measure.read(tmp_path, "demo", "cuda-linux", None, limit=True) is not None


def test_an_engine_still_ending_after_the_limit_is_reported_not_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found, took, door, _ = _hung_run(
        tmp_path, monkeypatch, {"hang_unload": True}, on_trip_releases=True
    )
    assert isinstance(found, measure.Limit) and took < 4
    assert found.left_resident == ("demo",)
    assert "still ending and is left to Crucible's normal stop" in found.message


def test_stopping_an_engine_aborts_the_requests_open_to_it() -> None:
    import asyncio

    from crucible.relays import RELAYS, EngineStopped, abortable

    async def scenario() -> list[str]:
        seen: list[str] = []
        url = "http://127.0.0.1:39999/v1/chat/completions"
        pending = asyncio.ensure_future(abortable(url, asyncio.sleep(30)))
        await asyncio.sleep(0.05)
        assert RELAYS.count("http://127.0.0.1:39999") == 1
        await asyncio.get_running_loop().run_in_executor(
            None, RELAYS.abort, "http://127.0.0.1:39999", "demo was unloaded"
        )
        try:
            await pending
        except EngineStopped as exc:
            seen.append(exc.reason)
        # a request to another engine is not touched, and a caller's own cancel stays a cancel
        other = asyncio.ensure_future(abortable("http://127.0.0.1:1/v1/x", asyncio.sleep(30)))
        await asyncio.sleep(0.05)
        RELAYS.abort("http://127.0.0.1:39999", "x")
        assert not other.done()
        other.cancel()
        try:
            await other
        except asyncio.CancelledError:
            seen.append("cancelled")
        assert RELAYS.count() == 0
        return seen

    assert asyncio.run(scenario()) == ["demo was unloaded", "cancelled"]


def test_a_streamed_relay_is_closed_when_its_engine_stops() -> None:
    from crucible.relays import RELAYS

    closed: list[bool] = []
    handle = RELAYS.open("http://127.0.0.1:40000/v1/chat/completions", lambda: closed.append(True))
    try:
        assert RELAYS.abort("http://127.0.0.1:40000", "demo was unloaded") == 1
        assert closed == [True] and handle.reason == "demo was unloaded"
    finally:
        handle.close()


def test_relay_abort_matches_the_engine_by_port_not_by_prefix():
    from crucible.relays import Relays

    relays = Relays()
    hit: list[str] = []
    relays.open("http://127.0.0.1:39673/v1/chat/completions", lambda: hit.append("39673"))
    relays.open("http://127.0.0.1:3967/v1/chat/completions", lambda: hit.append("3967"))
    assert relays.abort("http://127.0.0.1:3967", "unloaded") == 1
    assert hit == ["3967"]
    assert relays.count("http://127.0.0.1:39673") == 1


# ---- the climb (CRU-22) --------------------------------------------------------------------

PER_TOKEN = 60_000


class ContextDoor(FakeDoor):
    """A door whose card use is a fixed 12 GiB plus PER_TOKEN a token of the context loaded."""

    def load(self, model: str, form: str | None, context: int) -> dict[str, Any]:
        self.calls.append(("load", (model, form, context)))
        self.machine.resident = [model]
        self.machine.used = 2 * GIB + 12 * GIB + PER_TOKEN * context
        return {}

    def chat(self, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
        self.calls.append(("chat", (model, max_tokens)))
        return {"usage": {"prompt_tokens": 1000, "completion_tokens": 200}}


def climbed(tmp_path: Path, fake: FakeMachine, door: Any = None, **options: Any):
    return measure.climb(
        measure.Plan("demo", "cuda-linux", None, 4096, need_bytes=None),
        fake.machine(), door or ContextDoor(fake), home=tmp_path, engine="llama-server",
        engine_build="b", launch_flags=(), crucible_version="9", sample_s=0.01,
        guard_interval_s=0.01, environ={}, need_for=lambda context: None,
        ceiling_context=204_800, **options,
    )


def test_two_loads_give_the_fixed_cost_and_the_cost_of_a_token(tmp_path: Path) -> None:
    fake = FakeMachine(free=22 * GIB)
    found = climbed(tmp_path, fake, big_context=65_536)
    assert [p.context for p in found.points] == [4096, 65_536] and found.limit is None
    terms = found.terms
    assert terms.kv_bytes_per_token == PER_TOKEN and terms.kv_source == "difference"
    assert terms.fixed_bytes == 12 * GIB and terms.confidence == "ok"
    # (22 GiB free less 5 %) leaves room for (20.9 - 12) GiB / 60,000 B a token
    expected = ((int(22 * GIB * 0.95) - 12 * GIB) // PER_TOKEN // 1024) * 1024
    assert terms.max_context == expected and terms.limited_by == "card"
    assert fake.resident == []


def test_a_small_gap_is_low_confidence_and_not_taken_as_the_fit(tmp_path: Path) -> None:
    fake = FakeMachine(free=22 * GIB)
    found = climbed(tmp_path, fake, big_context=5000)  # 904 tokens x 60,000 B = 52 MiB
    assert found.terms.confidence == "low"
    assert measure.terms_for(tmp_path, "demo", "cuda-linux", None, _manifest_terms()) is None


def _manifest_terms() -> Any:
    from crucible.manifests import MemoryTerms

    return MemoryTerms(weights_bytes=10 * GIB, overhead_bytes=GIB, kv_bytes_per_token=50_000,
                       basis="computed", measured_at_context=4096)


def test_a_cheap_context_is_capped_at_what_the_model_serves(tmp_path: Path) -> None:
    fake = FakeMachine(free=22 * GIB)
    assert measure.largest_context(12 * GIB, 0, 20 * GIB, 204_800) == (204_800, "max_context")
    assert measure.largest_context(12 * GIB, 100, 20 * GIB, 204_800) == (204_800, "max_context")
    del fake


def test_the_terms_are_kept_in_the_card_and_stand_in_the_fit(tmp_path: Path) -> None:
    from crucible import manifests

    fake = FakeMachine(free=22 * GIB)
    climbed(tmp_path, fake, big_context=65_536)
    memory = measure.merge_card(tmp_path, "demo", "cuda-linux", None, None)["measured_memory"]
    assert memory["terms"]["kv_bytes_per_token"] == PER_TOKEN
    own = measure.terms_for(tmp_path, "demo", "cuda-linux", None, _manifest_terms())
    assert own.kv_bytes_per_token == PER_TOKEN and own.basis == "measured"
    assert own.fixed_bytes == 12 * GIB and own.weights_bytes == 10 * GIB
    # a manifest block reads them through spec() once a reader is registered, and not before
    qwen = manifests.load_manifest("qwen4-35b-a3b")
    before = qwen.spec("cuda-linux").memory
    manifests.use_measured_terms(lambda model, kind, form, terms: own)
    try:
        after = qwen.spec("cuda-linux")
        assert after.memory is own and after.memory_bytes_estimate > 0
        vllm = manifests.load_manifest("qwen3.5-9b").spec("cuda-linux")
        assert vllm.memory.kv_blocks is not None  # a vLLM block keeps its own terms
    finally:
        manifests.use_measured_terms(None)
    assert qwen.spec("cuda-linux").memory == before


def test_a_climb_a_guard_stops_keeps_what_was_measured(tmp_path: Path) -> None:
    fake = FakeMachine(free=22 * GIB)
    killed: list[list[int]] = []

    class SecondLoadHangs(ContextDoor):
        def load(self, model: str, form: str | None, context: int) -> dict[str, Any]:
            if context == 4096:
                return super().load(model, form, context)
            return GuardedDoor(self.machine, killed).load(model, form, context)

    machine = guarded(fake, killed)
    fake.engine = 0
    found = measure.climb(
        measure.Plan("demo", "cuda-linux", None, 4096, need_bytes=None), machine,
        SecondLoadHangs(fake), home=tmp_path, engine="llama-server", engine_build="b",
        launch_flags=(), crucible_version="9", sample_s=0.01, guard_interval_s=0.01,
        environ={}, need_for=lambda context: None, ceiling_context=204_800,
        big_context=65_536, cap_bytes=4 * GIB,
    )
    assert isinstance(found.limit, measure.Limit) and found.limit.context == 65_536
    assert [p.context for p in found.points] == [4096] and found.terms is None
    assert measure.read(tmp_path, "demo", "cuda-linux", None)["context"] == 4096


def test_confirm_loads_once_more_at_the_computed_maximum(tmp_path: Path) -> None:
    fake = FakeMachine(free=22 * GIB)
    door = ContextDoor(fake)
    found = climbed(tmp_path, fake, door, big_context=65_536, confirm=True)
    loads = [call[1][2] for call in door.calls if call[0] == "load"]
    assert loads == [4096, 65_536, found.terms.max_context] and found.terms.confirmed is True


def test_vllm_s_cost_comes_from_its_own_log_and_one_load_is_enough(tmp_path: Path) -> None:
    log = tmp_path / "engine.log"
    log.write_text(
        "noise\n(EngineCore) reserved 2.25 GiB memory for KV Cache as specified\n"
        "(EngineCore) GPU KV cache size: 59,930 tokens, Maximum concurrency\n"
        "reserved 2.41 GiB memory for KV Cache as specified\n"
        "GPU KV cache size: 64,242 tokens, Maximum concurrency\n"
    )
    assert measure.kv_from_log(log) == (int(2.41 * GIB), 64_242)
    assert measure.kv_from_log(tmp_path / "missing.log") is None

    class VllmDoor(ContextDoor):
        def load(self, model: str, form: str | None, context: int) -> dict[str, Any]:
            self.calls.append(("load", (model, form, context)))
            self.machine.resident = [model]
            self.machine.used = 2 * GIB + 20 * GIB  # the same at every context
            return {}

    fake = FakeMachine(free=22 * GIB)
    door = VllmDoor(fake)
    found = measure.climb(
        measure.Plan("demo", "cuda-linux", None, 4096, need_bytes=None), fake.machine(), door,
        home=tmp_path, engine="vllm", engine_build="b", launch_flags=(),
        crucible_version="9", sample_s=0.01, guard_interval_s=0.01, environ={},
        need_for=lambda context: None, ceiling_context=65_536,
    )
    assert len([call for call in door.calls if call[0] == "load"]) == 2  # no log: two loads
    assert found.terms.kv_source == "difference" and found.terms.confidence == "low"
    # with the engine's own report, the pool is the cost of a token and one load is enough
    point = measure.Measurement(
        model="demo", backend="cuda-linux", form=None, context=16_384,
        card_bytes=20 * GIB, host_bytes=None, card_before_bytes=0,
        host_available_before_bytes=0, reads=3, sample_s=0.5, prompt_tokens=1,
        reply_tokens=1, basis="measured", machine="m", date="2026-12-06", measured_at="x",
        engine="vllm", engine_build="b", launch_flags=(), crucible_version="9",
        engine_kv_bytes=int(2.41 * GIB), engine_kv_tokens=64_242,
    )
    terms = measure.derive_terms_from_pool(point, budget_bytes=22 * GIB, ceiling_context=65_536)
    assert terms.kv_source == "engine log" and terms.fixed_bytes == 20 * GIB - int(2.41 * GIB)
    assert terms.kv_bytes_per_token == int(int(2.41 * GIB) / 64_242)
    # one rate cannot say a vLLM block's KV, so its measured terms never stand in the fit
    measure.keep(tmp_path, point)
    measure.keep_terms(tmp_path, "demo", "cuda-linux", None, terms)
    assert measure.terms_for(tmp_path, "demo", "cuda-linux", None, _manifest_terms()) is None


def test_a_cost_per_token_is_per_token_of_pool_when_slots_share_it(tmp_path: Path) -> None:
    def pool(context: int) -> int:  # four slots, capped at the model's maximum
        return max(context, min(context * 4, 204_800))

    def point(context: int) -> measure.Measurement:
        total = 12 * GIB + PER_TOKEN * pool(context)
        return measure.Measurement(
            model="demo", backend="cuda-linux", form=None, context=context,
            card_bytes=total, host_bytes=None, card_before_bytes=0,
            host_available_before_bytes=0, reads=3, sample_s=0.5, prompt_tokens=1,
            reply_tokens=1, basis="measured", machine="m", date="2026-12-06",
            measured_at="x", engine="llama-server", engine_build="b", launch_flags=(),
            crucible_version="9",
        )

    terms = measure.derive_terms(
        point(4096), point(65_536), budget_bytes=22 * GIB, ceiling_context=204_800,
        pool_for=pool,
    )
    assert terms.kv_bytes_per_token == PER_TOKEN and terms.fixed_bytes == 12 * GIB
    # the context that fits is found through the pool, not as if one slot held it all
    most, limited = measure.largest_context(12 * GIB, PER_TOKEN, 14 * GIB, 204_800)
    assert limited == "card" and 12 * GIB + PER_TOKEN * most <= 14 * GIB
    assert 12 * GIB + PER_TOKEN * (most + 1024) > 14 * GIB
    # a unified pool of four slots: one request may use all of it
    assert terms.max_context == measure.largest_context(
        terms.fixed_bytes, PER_TOKEN, 22 * GIB, 204_800)[0]
    with pytest.raises(ApiError):  # both ends at the cap: one pool, nothing to climb
        measure.derive_terms(
            point(60_000), point(204_800), budget_bytes=22 * GIB, ceiling_context=204_800,
            pool_for=pool,
        )


def test_a_cost_far_from_the_manifest_s_does_not_stand_in_the_fit(tmp_path: Path) -> None:
    fake = FakeMachine(free=22 * GIB)
    climbed(tmp_path, fake, big_context=65_536)  # 60,000 B a token
    from dataclasses import replace

    near = _manifest_terms()
    assert measure.terms_for(tmp_path, "demo", "cuda-linux", None, near) is not None
    far = replace(near, kv_bytes_per_token=5_000)  # 12x off
    assert measure.terms_for(tmp_path, "demo", "cuda-linux", None, far) is None


# ---- a run measured under an older engine build is stale (CRU-24) -------------------------


def test_a_run_under_the_placed_build_is_not_stale_and_records_its_weights(
    tmp_path: Path,
) -> None:
    fake = FakeMachine()
    measure.run(
        PLAN, fake.machine(), FakeDoor(fake), home=tmp_path, engine="vllm",
        engine_build="vllm 0.29.0, python 3.11.16, 197 packages", launch_flags=(),
        crucible_version="9", sample_s=0.01,
        weights={"repo": "someone/demo", "revision": "a" * 40, "files": []},
    )
    memory = measure.merge_card(tmp_path, "demo", "cuda-linux", None, None)["measured_memory"]
    assert memory["stale"] is False and memory["stale_reason"] is None
    assert memory["weights"]["revision"] == "a" * 40


def test_changing_the_recorded_build_marks_the_run_stale_and_its_terms_still_stand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crucible import enginebuild

    fake = FakeMachine(free=22 * GIB)
    climbed(tmp_path, fake, big_context=65_536)  # recorded as llama-server build "b"
    path = tmp_path / "measurements.json"
    document = json.loads(path.read_text())
    document["demo|cuda-linux|"]["engine_build"] = "llama.cpp b12000; llama.cpp b12000 at /x"
    path.write_text(json.dumps(document))
    monkeypatch.setattr(enginebuild, "pinned", lambda engine, kind: "llama.cpp b13002")
    memory = measure.merge_card(tmp_path, "demo", "cuda-linux", None, None)["measured_memory"]
    assert memory["stale"] is True
    assert "b12000" in memory["stale_reason"] and "b13002" in memory["stale_reason"]
    # the stale run's terms still stand in the fit, flagged on the card
    assert measure.terms_for(tmp_path, "demo", "cuda-linux", None, _manifest_terms()) is not None
    # and once the placed build is the measured one again, it is not stale
    monkeypatch.setattr(enginebuild, "pinned", lambda engine, kind: "llama.cpp b12000")
    again = measure.merge_card(tmp_path, "demo", "cuda-linux", None, None)["measured_memory"]
    assert again["stale"] is False


def test_crucible_measure_stale_lists_each_stale_model_and_form() -> None:
    from crucible.cli.measure_cmd import stale_runs

    stale = {"measured_memory": {"stale": True, "stale_reason": "older vllm"}}
    fresh = {"measured_memory": {"stale": False, "stale_reason": None}}
    rows = [
        {"id": "a", "form": None, "forms": None, "card": stale},
        {"id": "b", "form": None, "forms": None, "card": fresh},
        {"id": "c", "form": None, "forms": None, "card": None},
        {"id": "d", "form": "q8", "card": stale, "forms": [
            {"name": "bf16", "card": stale}, {"name": "q8", "card": fresh},
        ]},
    ]
    assert stale_runs(rows) == [("a", None, "older vllm"), ("d", "bf16", "older vllm")]


# ---- speed and recall on the last load (CRU-23) --------------------------------------------


class SpeedDoor(FakeDoor):
    """A door whose streamed chats write 401 tokens in 8 s after a 0.5 s wait, read a long
    prompt at 3,000 tokens a second and find every fact; it counts how many run at once."""

    def __init__(self, machine: "FakeMachine", *, trip_on: int | None = None,
                 killed: "list[list[int]] | None" = None) -> None:
        super().__init__(machine)
        self.timed: list[str] = []
        self.running = 0
        self.most_at_once = 0
        self.lock = threading.Lock()
        self.trip_on = trip_on
        self.killed = killed

    def timed_chat(self, model: str, prompt: str, max_tokens: int) -> measure.Timed:
        with self.lock:
            self.timed.append(prompt)
            self.running += 1
            self.most_at_once = max(self.most_at_once, self.running)
            number = len(self.timed)
        try:
            self.machine.used = 23 * GIB  # four at once fill more KV than the one chat did
            if self.trip_on is not None and number >= self.trip_on:
                self.machine.engine = 9 * GIB
                for _ in range(300):
                    if self.killed:
                        raise ApiError(503, "engine_stopped", "the engine ended")
                    time.sleep(0.01)
                raise AssertionError("the guard never ended the engine")
            time.sleep(0.05)  # long enough for the others sent together to overlap
            if "Harbour log" in prompt:
                tokens = len(prompt) // 4
                return measure.Timed(
                    tokens, 30, tokens / 3000, tokens / 3000 + 1,
                    "1. Under the blue heron statue.\n2. Pistachio.\n3. Saffron yellow.",
                )
            return measure.Timed(40, 401, 0.5, 8.5, "Once upon a time")
        finally:
            with self.lock:
                self.running -= 1


WEIGHTS = {"repo": "someone/demo", "revision": "b" * 40, "files": []}


def speed_run(tmp_path: Path, fake: FakeMachine, door: SpeedDoor, machine=None, **options):
    return measure.run(
        PLAN, machine or fake.machine(), door, home=tmp_path, engine="vllm",
        engine_build="vllm 0.29.0", launch_flags=(), crucible_version="9", sample_s=0.01,
        guard_interval_s=0.01, environ={}, weights=WEIGHTS, speed=True, **options,
    )


def test_the_rates_are_tokens_after_the_first_over_their_window() -> None:
    assert measure.write_rate(measure.Timed(10, 401, 0.5, 8.5)) == 50.0
    assert measure.write_rate(measure.Timed(10, 1, 0.5, 0.5)) is None
    sent = [(0.0, measure.Timed(10, 101, 1.0, 3.0)), (0.5, measure.Timed(10, 101, 1.0, 4.5))]
    assert measure.batch_rate(sent) == 200 / 4.0  # first token at 1.0, last at 5.0


def test_the_recall_document_holds_its_facts_in_order_and_no_digits() -> None:
    text = measure.recall_prompt(30_000, "x")
    places = [text.index(fact) for fact, _, _ in measure.RECALL_FACTS]
    assert places == sorted(places)
    body = text.split("\n\n")[1]
    for (fact, _, _), depth in zip(measure.RECALL_FACTS, measure.RECALL_DEPTHS):
        assert abs(body.index(fact) / len(body) - depth) < 0.02
    assert not any(ch.isdigit() for ch in body)
    assert 30_000 * 3.5 <= len(body) < 30_000 * 3.6
    assert measure.recall_found("the heron. PISTACHIO. no idea") == 2


def test_the_last_load_measures_speed_and_recall_into_the_card(tmp_path: Path) -> None:
    fake = FakeMachine()
    door = SpeedDoor(fake)
    found = speed_run(tmp_path, fake, door)
    assert found.card_bytes == 19 * GIB  # the memory is read before the speed steps
    speed = found.speed
    assert speed["write_alone"]["tok_s"] == 50.0
    assert speed["write_at_4"]["note"].startswith("4 requests at once")
    assert door.most_at_once == 4
    recall = speed["recall"]
    assert (recall["found"], recall["of"]) == (3, 3)
    assert recall["tokens"] <= PLAN.context - measure.RECALL_HEADROOM
    assert speed["read"]["tok_s"] == 3000.0
    assert speed["notes"] == []
    # each prompt is new, so no engine answers from a cached prefix
    assert len(set(door.timed)) == len(door.timed) == 6
    manifest_card = {"write_alone": {"tok_s": 1.0, "basis": "declared"}, "write_at_4": None,
                     "read": None, "recall": None}
    card = measure.merge_card(tmp_path, "demo", "cuda-linux", None, manifest_card)
    alone = card["write_alone"]
    assert alone["tok_s"] == 50.0 and alone["basis"] == "measured"
    assert alone["machine"] == "test-pc" and alone["engine_build"] == "vllm 0.29.0"
    assert alone["weights"] == WEIGHTS and alone["stale"] is False
    assert card["recall"]["found"] == 3 and card["read"]["tok_s"] == 3000.0


def test_four_at_once_sends_only_as_many_as_the_engine_admits(tmp_path: Path) -> None:
    fake = FakeMachine()
    door = SpeedDoor(fake)
    machine = measure.Machine(**{**fake.machine().__dict__, "chat_width": lambda: 2})
    found = speed_run(tmp_path, fake, door, machine)
    assert door.most_at_once == 2
    assert "the engine admits 2 at a time, so 2, not 4" in found.speed["write_at_4"]["note"]


def test_a_run_without_speed_keeps_the_last_speeds(tmp_path: Path) -> None:
    fake = FakeMachine()
    speed_run(tmp_path, fake, SpeedDoor(fake))
    run(tmp_path, fake, FakeDoor(fake))  # --no-speed, or a climb's first load
    kept = measure.read(tmp_path, "demo", "cuda-linux", None)
    assert kept["speed"]["write_alone"]["tok_s"] == 50.0


def test_a_guard_stop_in_the_speed_steps_keeps_the_memory_and_the_speeds_taken(
    tmp_path: Path,
) -> None:
    fake = FakeMachine()
    killed: list[list[int]] = []
    door = SpeedDoor(fake, trip_on=2, killed=killed)  # the first of the four at once
    found = speed_run(tmp_path, fake, door, guarded(fake, killed), cap_bytes=4 * GIB)
    assert isinstance(found, measure.Measurement) and found.card_bytes == 19 * GIB
    assert found.speed["write_alone"]["tok_s"] == 50.0
    assert "write_at_4" not in found.speed and "recall" not in found.speed
    assert "stopped by memory cap during the speed steps" in found.speed["notes"][-1]
    assert measure.read(tmp_path, "demo", "cuda-linux", None, limit=True) is None
    assert door.calls[-1] == ("unload", "demo")


def test_a_step_past_the_budget_is_skipped_and_said(tmp_path: Path) -> None:
    fake = FakeMachine()
    found = speed_run(tmp_path, fake, SpeedDoor(fake), speed_budget_s=0.0)
    assert set(found.speed) == {"notes"}
    assert found.speed["notes"][0].startswith("write_alone: skipped")


def test_a_climb_takes_its_speeds_on_the_larger_load_only(tmp_path: Path) -> None:
    class ClimbSpeedDoor(ContextDoor, SpeedDoor):
        pass

    fake = FakeMachine(free=22 * GIB)
    door = ClimbSpeedDoor(fake)
    found = climbed(tmp_path, fake, door, big_context=65_536, speed=True)
    first, second = found.points
    assert first.speed is None and second.speed is not None
    assert len(door.timed) == 6


def test_the_http_door_times_a_streamed_chat_and_reads_its_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crucible.client import transport

    sent: list[Any] = []

    def frames(connection: Any, path: str, body: Any, headers: Any):
        sent.append(body)
        yield {"choices": [{"delta": {"role": "assistant"}}]}
        yield {"choices": [{"delta": {"content": "Pistachio"}}]}
        yield {"choices": [{"delta": {"content": " and heron"}}]}
        yield {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 2}}

    monkeypatch.setattr(transport, "chat_frames", frames)
    timed = measure.HttpDoor(object()).timed_chat("demo", "hi", 5)
    assert (timed.prompt_tokens, timed.reply_tokens) == (12, 2)
    assert timed.text == "Pistachio and heron" and timed.first_s <= timed.last_s
    assert sent[0]["stream"] is True and sent[0]["stream_options"] == {"include_usage": True}
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_the_cli_prints_the_speeds_and_their_notes() -> None:
    from crucible.cli.measure_cmd import speed_lines

    lines = speed_lines({
        "write_alone": {"tok_s": 48.1, "note": "one request"},
        "recall": {"found": 3, "of": 3, "tokens": 26_000},
        "notes": ["read: skipped"],
    })
    assert lines[0].strip().startswith("writing alone:") and "48.1 tok/s" in lines[0]
    assert "3 of 3 at 26,000 tokens" in lines[1] and lines[2] == "  note: read: skipped"
    assert speed_lines(None) == []


def test_the_http_door_holds_the_model_so_its_chats_do_not_unload_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crucible.client import transport

    calls: list[tuple[str, str]] = []

    def fake_call(connection: Any, method: str, path: str, **kwargs: Any) -> Any:
        calls.append((method, path))
        return {"hold_id": "h1"} if path == "/v1/holds" else None

    monkeypatch.setattr(transport, "call", fake_call)
    door = measure.HttpDoor(object())
    monkeypatch.setattr(door, "_job", lambda body: {"status": "done"})
    door.load("demo", None, 4096)
    assert calls == [("POST", "/v1/holds")]

    def refused(body: Any) -> Any:
        raise ApiError(409, "insufficient_kv_cache", "no room")

    monkeypatch.setattr(door, "_job", refused)
    with pytest.raises(ApiError):
        door.load("demo", None, 4096)
    assert calls[-1] == ("DELETE", "/v1/holds/h1")


def test_the_speed_load_has_room_for_the_recall() -> None:
    contexts = measure.climb_contexts
    assert contexts("vllm", 65_536, None, speed=True) == (32_768, None)
    assert contexts("vllm", 65_536, None, speed=False) == (4096, None)
    assert contexts("llama-server", 204_800, None, speed=True) == (4096, 32_768)
    assert contexts("llama-server", 204_800, 16_384, speed=True) == (4096, 16_384)
    assert contexts("llama-server", 4096, None, speed=True) == (4096, None)


# ---- cache apart from what a model must hold (CRU-25) --------------------------------------


def test_the_run_keeps_the_cache_apart_from_what_the_model_holds(tmp_path: Path) -> None:
    from crucible.cli.measure_cmd import cache_lines

    fake = FakeMachine()
    machine = measure.Machine(**{
        **fake.machine().__dict__,
        "cache_bytes": lambda pids: GIB // 4,
        "mapped_bytes": lambda pids: 12_060_610_560,
    })
    found = measure.run(
        PLAN, machine, FakeDoor(fake), home=tmp_path, engine="llama-server",
        engine_build="b", launch_flags=(), crucible_version="9", sample_s=0.01, environ={},
    )
    assert (found.cache_bytes, found.mapped_bytes) == (GIB // 4, 12_060_610_560)
    memory = measure.merge_card(tmp_path, "demo", "cuda-linux", None, None)["measured_memory"]
    assert memory["mapped_bytes"] == 12_060_610_560 and memory["cache_bytes"] == GIB // 4
    assert "12_060_610_560 B" in measure.snippet(found)
    lines = cache_lines(found.to_dict())
    assert "11.23 GiB of its weights read from disk" in lines[0]


def test_a_cache_that_cannot_be_read_is_left_out_not_zero(tmp_path: Path) -> None:
    from crucible.accelerator import ProbeError

    def unreadable(pids: Any) -> int:
        raise ProbeError("no smaps")

    fake = FakeMachine()
    said: list[str] = []
    machine = measure.Machine(**{
        **fake.machine().__dict__, "cache_bytes": unreadable, "mapped_bytes": lambda p: None,
    })
    found = measure.run(
        PLAN, machine, FakeDoor(fake), home=tmp_path, engine="vllm", engine_build="b",
        launch_flags=(), crucible_version="9", sample_s=0.01, environ={}, step=said.append,
    )
    assert found.cache_bytes is None and found.mapped_bytes is None
    assert any("could not read the model's cache" in line for line in said)


def test_a_load_refused_at_the_door_is_an_api_error_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import urllib.error

    from crucible.client import transport

    def refused(connection: Any, method: str, path: str, **kwargs: Any) -> Any:
        if path == "/v1/holds" or method == "DELETE":
            return {"hold_id": "h1"}
        body = json.dumps({"error": {"code": "context_over_limit", "message": "ask for less"}})
        raise urllib.error.HTTPError(path, 400, "Bad Request", {}, io.BytesIO(body.encode()))

    monkeypatch.setattr(transport, "call", refused)
    with pytest.raises(ApiError) as caught:
        measure.HttpDoor(object()).load("demo", None, 16384)
    assert caught.value.code == "context_over_limit" and caught.value.status_code == 400
    assert "ask for less" in caught.value.message
    assert "context_over_limit" in measure.DOES_NOT_FIT_CODES


# ---- a cap that throttles and never kills (CRU-41) -------------------------------------------


def test_an_engine_held_above_its_cap_is_stopped_after_a_few_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeMachine()
    over = [0]
    machine = measure.Machine(**{**fake.machine().__dict__, "over_cap": lambda: over[0],
                                 "engine_bytes": lambda pids: 0,
                                 "host_memory": lambda: (12 * GIB, 16 * GIB),
                                 "swap_used": lambda: 0, "pressure": lambda: None})
    guard = measure.Guard(machine, measure.Guards(cap_bytes=3 * GIB, free_floor=0.08),
                          lambda text: None, 0.01)
    clock = [100.0]
    monkeypatch.setattr(measure.time, "monotonic", lambda: clock[0])
    assert guard.check() is None
    over[0] = 48 * 1024 * 1024
    assert guard.check() is None
    clock[0] += 2.0
    assert guard.check() is None
    clock[0] += 1.5
    stop = guard.check()
    assert stop is not None and stop.guard == "memory cap" and "throttling" in stop.detail
    over[0] = 0
    assert guard.check() is None

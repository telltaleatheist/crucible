from __future__ import annotations

import json
import os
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
    }
    with pytest.raises(ValueError):
        TaskCreate(type="measure")
    with pytest.raises(ValueError):
        TaskCreate(type="measure", model="x", kind="model")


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

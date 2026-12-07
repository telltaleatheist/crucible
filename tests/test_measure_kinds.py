from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

from crucible import measure, measurejobs
from crucible.errors import ApiError
from crucible.measurejobs import JobRun

# CRU-28: voices, music and image models, each by its own load and one job at two sizes.

GIB = 1024**3


class Fake:
    def __init__(self) -> None:
        self.used = 2 * GIB
        self.resident: list[str] = []
        self.engine = 0

    def machine(self, **overrides: Any) -> measure.Machine:
        return measure.Machine(**{
            "name": "test-pc", "backend": "cuda-linux", "card_used": lambda: self.used,
            "free_bytes": lambda: 22 * GIB, "pids": lambda: [os.getpid()],
            "host_available": lambda: 12 * GIB, "idle_reason": lambda: None,
            "resident_models": lambda: list(self.resident),
            "system": lambda: {"os": "Linux-test", "driver": "581.80"},
            **overrides,
        })


class FakeJobs:
    """Loads take 6 GiB; each job adds 0.5 GiB a unit of its size and takes 2 s a unit."""

    def __init__(self, fake: Fake, *, trip_at: float | None = None,
                 killed: list[list[int]] | None = None) -> None:
        self.fake = fake
        self.bodies: list[dict[str, Any]] = []
        self.trip_at = trip_at
        self.killed = killed

    def job(self, body: dict[str, Any]) -> JobRun:
        self.bodies.append(body)
        if body["type"].startswith("load-"):
            self.fake.used = 8 * GIB
            return JobRun({"status": "done"}, {}, [], 4.0)
        size = _size(body)
        if self.trip_at is not None and size >= self.trip_at:
            self.fake.engine = 9 * GIB
            for _ in range(300):
                if self.killed:
                    self.fake.used = 2 * GIB
                    raise ApiError(409, "engine_exited", "ended")
                time.sleep(0.01)
            raise AssertionError("the guard never ended it")
        self.fake.used = 8 * GIB + int(size * GIB / 2)
        time.sleep(0.03)
        done = {"audio": {"audio_seconds": size, "revision": "r" * 40,
                          "versions": {"engine": "1.0"}}}
        events = [(1.0, "chunk", {"seconds": size})] if body["type"] == "tts" else []
        self.fake.used = 2 * GIB  # off the card when the job ends
        return JobRun({"status": "done"}, done, events, 2.0 * size)


def _size(body: dict[str, Any]) -> float:
    params = body["params"]
    if body["type"] == "image":
        return params["width"] * params["height"] / 1e6
    if body["type"] == "tts":
        return 10.0 if len(params["chunks"]) == 1 else 30.0
    return float(params.get("duration_s") or (1 if "Chorus" not in params["lyrics"] else 2))


def measured(tmp_path: Path, kind: str, model: str, **options: Any) -> dict[str, Any]:
    fake = options.pop("fake", None) or Fake()
    door = options.pop("door", None) or FakeJobs(fake)
    machine = options.pop("machine", None) or fake.machine()
    return measurejobs.run(
        kind, model, machine, door, home=tmp_path, backend="cuda-linux",
        crucible_version="9", sample_s=0.01, guard_interval_s=0.01, **options,
    )


def test_music_is_measured_at_two_lengths_with_its_cost_and_speed(tmp_path: Path) -> None:
    record = measured(tmp_path, "audio", "stable-audio-3-medium")
    small, big = record["points"]
    assert (small["size"], big["size"]) == (10.0, 30.0)
    assert small["card_bytes"] == 6 * GIB + 5 * GIB and big["card_bytes"] == 6 * GIB + 15 * GIB
    assert record["axis"]["grows"] is True
    assert record["axis"]["per_unit_bytes"] == GIB // 2
    assert record["speed"]["name"] == "real-time factor" and record["speed"]["value"] == 2.0
    assert record["weights"]["revision"] == "r" * 40 and record["driver"] == "581.80"
    assert measurejobs.read(tmp_path, "audio", "stable-audio-3-medium", "cuda-linux") == record


def test_yue2_s_size_is_its_lyrics_one_section_then_two(tmp_path: Path) -> None:
    door = FakeJobs(Fake())
    measured(tmp_path, "audio", "yue2-3b", door=door, fake=door.fake)
    lyrics = [body["params"]["lyrics"] for body in door.bodies if body["type"] == "audio"]
    assert "[Chorus]" not in lyrics[0] and "[Chorus]" in lyrics[1]


def test_a_voice_renders_one_sentence_then_the_paragraph_one_chunk_at_a_time(
    tmp_path: Path,
) -> None:
    door = FakeJobs(Fake())
    record = measured(tmp_path, "tts", "sigma", door=door, fake=door.fake)
    jobs = [body for body in door.bodies if body["type"] == "tts"]
    assert len(jobs[0]["params"]["chunks"]) == 1 and len(jobs[1]["params"]["chunks"]) == 3
    assert all(job["params"]["width"] == 1 for job in jobs)
    assert [body["type"] for body in door.bodies] == ["load-voice", "tts", "load-voice", "tts"]
    assert record["points"][1]["size"] == 30.0


def test_an_image_is_measured_in_megapixels_and_seconds_per_image(tmp_path: Path) -> None:
    record = measured(tmp_path, "image", "dreamshaper-xl-lightning")
    assert record["axis"]["name"] == "megapixels"
    assert record["speed"] == {
        "name": "seconds per image", "value": round(2.0 * 1.048576, 2),
        "note": "one 1.05 MP image at the model's default steps",
    }


def test_a_rise_inside_the_noise_is_no_cost() -> None:
    points = [{"size": 10.0, "card_bytes": 6 * GIB, "job_s": 1},
              {"size": 30.0, "card_bytes": 6 * GIB + 50_000_000, "job_s": 3}]
    assert measurejobs.axis_cost(points) == {"per_unit_bytes": 0, "grows": False,
                                             "of": "card_bytes"}


def test_a_guard_stop_at_the_larger_size_keeps_the_smaller(tmp_path: Path) -> None:
    fake = Fake()
    killed: list[list[int]] = []
    door = FakeJobs(fake, trip_at=30.0, killed=killed)
    machine = fake.machine(
        engine_bytes=lambda pids: fake.engine, host_memory=lambda: (12 * GIB, 16 * GIB),
        swap_used=lambda: 0, pressure=lambda: None, kill=lambda pids: killed.append(list(pids)),
    )
    record = measured(tmp_path, "audio", "stable-audio-3-medium", fake=fake, door=door,
                      machine=machine, cap_bytes=4 * GIB)
    assert record["points"][0]["size"] == 10.0
    assert "stopped by memory cap" in record["points"][1]["stopped"]
    assert "stopped by memory cap" in record["stopped"]
    assert record["total_bytes"] == 11 * GIB and record["speed"]["value"] == 2.0


def test_a_kind_not_measured_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(ApiError) as refused:
        measured(tmp_path, "video", "ltx")
    assert refused.value.code == "kind_not_measured"


def test_the_task_takes_a_kind_and_refuses_a_chat_model_s_fields() -> None:
    from crucible.tasks.validate import validate_measure

    validate_measure(None, None, {"type": "measure", "model": "sigma", "kind": "tts"})  # type: ignore[arg-type]
    with pytest.raises(ApiError) as refused:
        validate_measure(None, None, {"type": "measure", "model": "x", "kind": "video"})  # type: ignore[arg-type]
    assert refused.value.code == "kind_not_measured"
    with pytest.raises(ApiError):
        validate_measure(None, None, {"type": "measure", "model": "sigma", "kind": "tts",  # type: ignore[arg-type]
                                      "context": 4096})


def test_the_table_and_the_cli_show_memory_axis_and_speed(tmp_path: Path) -> None:
    from crucible.cli.measure_cmd import kind_lines

    record = measured(tmp_path, "audio", "stable-audio-3-medium")
    rows = measurejobs.table(
        tmp_path, [("audio", "stable-audio-3-medium", True), ("tts", "sigma", True)],
        "cuda-linux",
    )
    assert rows[0]["status"] == "fits" and rows[0]["measured"]["speed"]["value"] == 2.0
    assert rows[1]["status"] == "untested" and rows[1]["measured"] is None
    lines = kind_lines(record)
    assert "536,870,912 B more per s" in lines[3]
    assert lines[4].startswith("  real-time factor: 2.0")

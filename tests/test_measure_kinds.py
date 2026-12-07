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


# ---- the climb and inference within a kind (CRU-32) ------------------------------------------


NEEDS = {"small-voice": 6 * GIB, "sigma": 19 * GIB, "big-voice": 21 * GIB}


def test_a_kind_s_candidates_are_its_installed_models_by_stated_need(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(measurejobs, "need_bytes", lambda kind, model, backend: NEEDS.get(model))
    subjects = [("tts", "sigma", True), ("tts", "small-voice", True),
                ("tts", "big-voice", False), ("image", "pic", True), ("tts", "nameless", True)]
    ordered = measurejobs.candidates("tts", subjects, "cuda-linux")
    assert [c.model for c in ordered] == ["small-voice", "sigma"]


def test_smaller_models_of_the_kind_are_inferred_from_the_largest_that_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(measurejobs, "need_bytes", lambda kind, model, backend: NEEDS.get(model))
    monkeypatch.setattr(measurejobs, "engine_of", lambda kind, model, backend: kind + "-engine")
    measurejobs.keep(tmp_path, {"kind": "tts", "model": "sigma", "backend": "cuda-linux",
                                "total_bytes": 19 * GIB, "date": "2026-12-07"})
    rows = {row["model"]: row for row in measurejobs.table(
        tmp_path, [("tts", "small-voice", True), ("tts", "sigma", True),
                   ("tts", "big-voice", True), ("image", "pic", True)], "cuda-linux",
    )}
    assert rows["sigma"]["status"] == "fits"
    assert rows["small-voice"]["status"] == "fits (inferred)"
    assert rows["small-voice"]["inferred_from"] == {"model": "sigma"}
    assert rows["big-voice"]["status"] == "untested"
    assert rows["pic"]["status"] == "untested"  # another kind is not inferred from a voice


def test_a_kind_climbs_from_the_largest_likely_fit_and_steps_down_past_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crucible import measureclimb

    taken: list[str] = []

    def fake_run(kind: str, model: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        taken.append(model)
        if model == "big-voice":
            raise ApiError(409, "insufficient_kv_cache", "no room")
        return {"total_bytes": NEEDS[model], "stopped": None}

    monkeypatch.setattr(measurejobs, "run", fake_run)
    ordered = [measureclimb.Candidate(m, None, 0, NEEDS[m], True, 0.0, None)
               for m in ("small-voice", "sigma", "big-voice")]
    steps = measurejobs.climb_kind(
        "tts", ordered, None, None, home=tmp_path, backend="cuda-linux",  # type: ignore[arg-type]
        crucible_version="9", margin=0.1, free_bytes=22 * GIB,
    )
    assert taken == ["big-voice", "sigma"]
    assert [s.outcome for s in steps] == [measureclimb.REFUSED, measureclimb.FITS]
    assert measureclimb.upper_bound(steps).model == "sigma"
    measureclimb.keep_climb(tmp_path, "cuda-linux", steps, margin=0.1, free_bytes=22 * GIB,
                            stopped=None, kind="tts")
    assert measureclimb.last_climb(tmp_path, "tts")["upper_bound"]["model"] == "sigma"
    assert measureclimb.last_climb(tmp_path) is None  # the chat climb's record is its own


def test_a_kind_climb_takes_consent_and_a_known_kind() -> None:
    from crucible.tasks.validate import validate_measure_climb

    validate_measure_climb(None, None, {"consent": True, "kind": "tts"})  # type: ignore[arg-type]
    with pytest.raises(ApiError) as refused:
        validate_measure_climb(None, None, {"consent": True, "kind": "video"})  # type: ignore[arg-type]
    assert refused.value.code == "kind_not_measured"
    with pytest.raises(ApiError):
        validate_measure_climb(None, None, {"kind": "tts"})  # type: ignore[arg-type]


def test_the_cli_lists_one_kind_s_rows() -> None:
    from crucible.cli.measure_cmd import other_lines

    view = {"other_rows": [
        {"kind": "tts", "model": "sigma", "status": "fits", "installed": True,
         "need_bytes": 19 * GIB, "inferred_from": None, "measured": {"total_bytes": 18 * GIB}},
        {"kind": "tts", "model": "mistborn", "status": "fits (inferred)", "installed": True,
         "need_bytes": 18 * GIB, "inferred_from": {"model": "sigma"}, "measured": None},
        {"kind": "image", "model": "pic", "status": "untested", "installed": True,
         "need_bytes": None, "inferred_from": None, "measured": None},
    ]}
    lines = other_lines(view, "tts")
    assert len(lines) == 2 and "took 18.0 GiB" in lines[0]
    assert "fits (inferred) from sigma" in lines[1]


def test_the_shipped_voices_and_images_state_a_need() -> None:
    assert measurejobs.need_bytes("image", "dreamshaper-xl-lightning", "cuda-linux")
    # a voice is sized against this machine's config, which a test home does not have
    assert measurejobs.need_bytes("audio", "yue2-3b", "cuda-linux")


def test_a_model_stating_the_same_need_as_one_that_fit_is_inferred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(measurejobs, "need_bytes", lambda kind, model, backend: 19 * GIB)
    monkeypatch.setattr(measurejobs, "engine_of", lambda kind, model, backend: "higgs-v3")
    measurejobs.keep(tmp_path, {"kind": "tts", "model": "sigma", "backend": "cuda-linux",
                                "total_bytes": 18 * GIB, "date": "2026-12-07"})
    rows = measurejobs.table(tmp_path, [("tts", "sigma", True), ("tts", "mistborn", True)],
                             "cuda-linux")
    assert rows[1]["status"] == "fits (inferred)"


# ---- inference within an engine, and a voice's measured size (CRU-34) ------------------------


def test_inference_stays_within_one_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    needs = {"stable-audio-3-medium": 6 * GIB, "yue2-3b": 5 * GIB}
    engines = {"stable-audio-3-medium": "stable-audio", "yue2-3b": "yue2"}
    monkeypatch.setattr(measurejobs, "need_bytes", lambda kind, model, backend: needs[model])
    monkeypatch.setattr(measurejobs, "engine_of", lambda kind, model, backend: engines[model])
    measurejobs.keep(tmp_path, {"kind": "audio", "model": "stable-audio-3-medium",
                                "backend": "mlx-darwin", "total_bytes": 13 * GIB,
                                "date": "2026-12-07"})
    rows = {row["model"]: row for row in measurejobs.table(
        tmp_path, [("audio", "stable-audio-3-medium", True), ("audio", "yue2-3b", True)],
        "mlx-darwin",
    )}
    assert rows["yue2-3b"]["status"] == "untested"
    assert rows["stable-audio-3-medium"]["engine"] == "stable-audio"


def test_the_shipped_audio_models_name_their_engines() -> None:
    yue = measurejobs.engine_of("audio", "yue2-3b", "cuda-linux")
    stable = measurejobs.engine_of("audio", "stable-audio-3-medium", "cuda-linux")
    assert yue and stable and yue != stable


# The Mac's figures from 2026-12-07 on 2.0.66: thirdreich took 15.15 GiB short and 16.18 GiB
# long; every Higgs voice there states 12_133_000_000. The PC's: sigma took 17.3 GiB, every
# voice states 19_000_000_000.
MAC_THIRDREICH = int(16.18 * GIB)


def _measured_voice(tmp_path: Path, backend: str, model: str, total: int) -> None:
    from crucible import voices

    measurejobs.keep(tmp_path, {"kind": "tts", "model": model, "backend": backend,
                                "engine": "higgs-v3", "total_bytes": total})
    voices.use_measured_engine(
        lambda engine: (measurejobs.measured_engine_bytes(tmp_path, engine) or (None,))[0]
    )


def test_every_mac_voice_is_sized_by_the_measured_one(tmp_path: Path) -> None:
    from crucible import voices
    from crucible.voicecatalog import load_all_voices

    packaged = load_all_voices()["higgs-default"]
    assert packaged.spec("mlx-darwin").memory_bytes_estimate == 12_133_000_000
    try:
        _measured_voice(tmp_path, "mlx-darwin", "thirdreich", MAC_THIRDREICH)
        spec = packaged.spec("mlx-darwin")
        assert spec.memory_bytes_estimate == MAC_THIRDREICH
        assert spec.estimate_basis == "measured" and spec.estimate_note is None
        # the parse rule a measured basis must keep (it broke the pinned voices on 2.0.66)
        assert spec.to_dict()["estimate_basis"] == "measured"
    finally:
        voices.use_measured_engine(None)
    assert packaged.spec("mlx-darwin").memory_bytes_estimate == 12_133_000_000


def test_the_pc_s_smaller_reading_leaves_its_declared_size(tmp_path: Path) -> None:
    from crucible import voices
    from crucible.voicecatalog import load_all_voices

    packaged = load_all_voices()["higgs-default"]
    try:
        _measured_voice(tmp_path, "cuda-linux", "sigma", int(17.3 * GIB))
        spec = packaged.spec("cuda-linux")
        assert spec.memory_bytes_estimate == 19_000_000_000
        assert spec.estimate_basis == "declared"
    finally:
        voices.use_measured_engine(None)


def test_the_fit_reads_the_measured_size(tmp_path: Path) -> None:
    from crucible import voices
    from crucible.ttsplan import load_plan
    from crucible.voicecatalog import load_all_voices

    packaged = load_all_voices()["higgs-default"]
    try:
        _measured_voice(tmp_path, "mlx-darwin", "thirdreich", MAC_THIRDREICH)
        plan = load_plan(packaged, packaged.spec("mlx-darwin"), "mlx-darwin",
                         total_bytes=64 * GIB, desktop_allowance_bytes=4 * GIB)
        assert plan.need_bytes == MAC_THIRDREICH
    finally:
        voices.use_measured_engine(None)


# ---- a voice is sized by what its engine took serving a batch (CRU-35) ------------------------


def _served(tmp_path: Path, model: str, estimate: int, card: int, ram: int) -> None:
    from crucible import footprints

    footprints.record(tmp_path, model, estimate, footprints.Run(
        run_id=f"{model}@t", card_bytes=card, ram_bytes=ram, measured_at="2026-12-03T22:28:56Z"))


def test_every_voice_of_an_engine_borrows_what_one_took_serving(tmp_path: Path) -> None:
    engines = {"sigma": "higgs-v3", "mistborn": "higgs-v3", "other": "some-engine"}
    # owens-pc, 2026-12-03: sigma at width 12
    _served(tmp_path, "sigma", 19_000_000_000, 22_416_457_728, 9_221_642_240)
    _served(tmp_path, "other", 5_000_000_000, 30_000_000_000, 1)
    found = measurejobs.served_engine_bytes(tmp_path, "higgs-v3", unified=False, engines=engines)
    assert found == (22_416_457_728, "sigma")
    # a Mac's one pool is its footprint
    assert measurejobs.served_engine_bytes(
        tmp_path, "higgs-v3", unified=True, engines=engines) == (9_221_642_240, "sigma")
    assert measurejobs.served_engine_bytes(tmp_path, "nothing", unified=False, engines=engines) is None


def test_a_never_served_pc_voice_is_weighed_at_the_batch_not_the_declared_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crucible import voices
    from crucible.voicecatalog import load_all_voices

    monkeypatch.setattr(measurejobs, "_voice_engines", lambda: {"sigma": "higgs-v3"})
    _served(tmp_path, "sigma", 19_000_000_000, 22_416_457_728, 9_221_642_240)
    # a measuring run's smaller one-chunk figure does not pull it down
    measurejobs.keep(tmp_path, {"kind": "tts", "model": "thirdreich", "backend": "cuda-linux",
                                "engine": "higgs-v3", "total_bytes": int(17.4 * GIB)})
    voices.use_measured_engine(lambda engine: measurejobs.engine_bytes(
        tmp_path, engine, unified=False))
    try:
        spec = load_all_voices()["higgs-default"].spec("cuda-linux")
        assert spec.memory_bytes_estimate == 22_416_457_728
        assert spec.estimate_basis == "measured"
    finally:
        voices.use_measured_engine(None)


# ---- CRU-33: ASR, embeddings and rerank, and engine-build staleness -------------------------


class VerbDoor(FakeJobs):
    """Embed and rerank calls go through `post`; each passage costs 0.1 s and 32 MiB."""

    def __init__(self, fake: Fake) -> None:
        super().__init__(fake)
        self.posts: list[tuple[str, dict[str, Any]]] = []

    def job(self, body: dict[str, Any]) -> JobRun:
        if body["type"] == "unload-model":
            self.bodies.append(body)
            self.fake.used = 2 * GIB
            return JobRun({"status": "done"}, {}, [], 1.0)
        if body["type"] == "asr":
            self.bodies.append(body)
            seconds = 20.0 if len(body["inputs"]["speech.ogg"]["inline_base64"]) < 100_000 else 60.0
            self.fake.used = 4 * GIB
            time.sleep(0.03)
            self.fake.used = 2 * GIB
            return JobRun({"status": "done"}, {"transcript": {"revision": "w" * 40}}, [],
                          seconds / 10)
        return super().job(body)

    def post(self, path: str, body: dict[str, Any]) -> JobRun:
        self.posts.append((path, body))
        items = len(body.get("inputs") or body.get("documents"))
        self.fake.used = 8 * GIB + items * 32 * 1024 * 1024
        time.sleep(0.03)
        return JobRun({}, {"model": {"revision": "e" * 40}}, [], items * 0.1)


def test_a_transcriber_takes_20_s_then_a_fixed_minute_with_no_load_job(tmp_path: Path) -> None:
    door = VerbDoor(Fake())
    record = measured(tmp_path, "asr", "whisper-tiny", door=door, fake=door.fake)
    assert [body["type"] for body in door.bodies] == ["asr", "asr"]
    assert [p["size"] for p in record["points"]] == [20.0, 60.0]
    assert record["points"][0]["load_s"] is None
    assert record["speed"]["name"] == "real-time factor" and record["speed"]["value"] == 0.1
    assert record["weights"]["revision"] == "w" * 40
    assert (measurejobs.ASSETS / "speech-minute.ogg").stat().st_size > 100_000


def test_embeddings_take_a_fixed_batch_through_the_embed_door(tmp_path: Path) -> None:
    door = VerbDoor(Fake())
    record = measured(tmp_path, "embed", "qwen3-embedding-8b", door=door, fake=door.fake)
    assert [path for path, _ in door.posts] == ["/v1/embed", "/v1/embed"]
    assert [len(body["inputs"]) for _, body in door.posts] == [16, 64]
    assert [body["type"] for body in door.bodies] == ["load-model", "unload-model"] * 2
    assert record["speed"] == {"name": "items per second", "value": 10.0,
                               "note": "64 passages in 6.40 s, one call, the model already "
                                       "loaded"}
    assert record["axis"]["grows"] is True and record["engine"] == "llama-server"


def test_rerank_judges_a_fixed_batch_of_passages(tmp_path: Path) -> None:
    door = VerbDoor(Fake())
    measured(tmp_path, "rerank", "qwen3-reranker-8b", door=door, fake=door.fake)
    assert [path for path, _ in door.posts] == ["/v1/rerank", "/v1/rerank"]
    assert len(door.posts[1][1]["documents"]) == 64 and door.posts[1][1]["query"]


def test_a_voice_row_goes_stale_when_its_engine_build_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The test home has no voice catalog; sigma is a Higgs voice, read through its recipe.
    monkeypatch.setattr(measurejobs, "engine_of", lambda kind, model, backend: "higgs-v3")
    record = measured(tmp_path, "tts", "sigma")
    now = measurejobs.engine_build("tts", "sigma", "cuda-linux")
    assert now and record["engine_build"] == now
    record = {**record, "driver": None}  # the fake driver is not this machine's
    measurejobs.keep(tmp_path, record)
    rows = measurejobs.table(tmp_path, [("tts", "sigma", True)], "cuda-linux")
    assert rows[0]["stale"] is False
    measurejobs.keep(tmp_path, {**record, "engine_build": "higgs recipe old 000000000000"})
    rows = measurejobs.table(tmp_path, [("tts", "sigma", True)], "cuda-linux")
    assert rows[0]["stale"] is True
    assert "Crucible now places " + now in rows[0]["stale_reason"]


def test_a_voice_cancelled_after_its_load_is_taken_off_the_card(tmp_path: Path) -> None:
    door = FakeJobs(Fake())
    loads: list[str] = []
    original = door.job

    def job(body: dict[str, Any]) -> JobRun:
        loads.append(body["type"])
        return original(body)

    door.job = job  # type: ignore[method-assign]
    with pytest.raises(measure.Cancelled):
        measured(tmp_path, "tts", "sigma", door=door, fake=door.fake,
                 cancelled=lambda: "load-voice" in loads)
    assert loads == ["load-voice", "unload-voice"]
    assert door.bodies[-1] == {"type": "unload-voice", "model": "sigma", "params": {}}

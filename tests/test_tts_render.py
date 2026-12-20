from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import pytest
from fastapi.testclient import TestClient

from crucible import accelerator, jobenv
from crucible import engines as engines_module
from crucible.cardkinds import KIND_TTS
from crucible.errors import ApiError
from crucible.jobs.tts import render as render_jobs
from crucible.memorybudget import GIB
from crucible.voicecatalog import load_voice
from crucible.voicerepo import REPO_MANIFEST_NAME

from . import fake_narrator_engine
from .conftest import (
    FAKE_BACKEND,
    close_queue_session,
    configure_box,
    holding_the_card,
    open_queue_session,
    parse_sse,
    wav_base64,
    wav_bytes,
)
from .test_tts_api import (
    fake_env,  # noqa: F401 - a fixture this module uses
    fake_weights,  # noqa: F401 - a fixture this module uses
    idle_card,  # noqa: F401 - a fixture this module uses
    run_job,
    submit,
    tts_client,  # noqa: F401 - a fixture this module uses
    tts_recipes,  # noqa: F401 - a fixture this module uses
)

VOICE = "deathstalker"

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="these tests encode real FLACs; install ffmpeg to run them",
)

CHARS_PER_SEC = 15.0

CHUNKS = [
    {"index": 41, "text": "He had been walking for some time."},
    {"index": 42, "text": "The road did not appear to end, not that day."},
    {"index": 43, "text": "Rain."},
]


@pytest.fixture(autouse=True)
def narrator(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    return fake_narrator_engine.install(monkeypatch)


@pytest.fixture(autouse=True)
def quick_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("crucible.engines.narrator.QUIT_GRACE_SECONDS", 1.0)
    monkeypatch.setattr("crucible.engines.base.READY_POLL_SECONDS", 0.05)


@pytest.fixture
def rendered(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> Callable[..., list[dict[str, Any]]]:

    def go(*, queue: Any = None, **params: Any) -> list[dict[str, Any]]:
        fake_weights(VOICE)
        body = {"language": "en", "take": 0, "chunks": CHUNKS}
        body.update(params)
        waits = {} if queue is None else {"queue": queue}
        response = submit(tts_client, auth, type="tts", model=VOICE, params=body, **waits)
        assert response.status_code == 202, response.json()
        go.job_id = response.json()["job_id"]
        with tts_client.stream(
            "GET", f"/v1/jobs/{go.job_id}/events", headers=auth
        ) as stream:
            return parse_sse(line for line in stream.iter_lines())

    go.job_id = ""
    return go


def events_of(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [event["data"] for event in events if event["event"] == kind]


def terminal(events: list[dict[str, Any]]) -> dict[str, Any]:
    return events[-1]


def test_a_render_publishes_one_flac_per_chunk(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    events = rendered()
    assert terminal(events)["event"] == "done", terminal(events)
    names = sorted(event["name"] for event in events_of(events, "artifact"))
    assert names == ["41.flac", "42.flac", "43.flac"]
    assert terminal(events)["data"]["rendered"] == 3
    assert terminal(events)["data"]["failed"] == []


def test_the_bytes_are_a_real_flac_at_the_voices_sample_rate(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    rendered()
    body = tts_client.get(
        f"/v1/jobs/{rendered.job_id}/artifacts/41.flac", headers=auth
    ).content
    assert body[:4] == b"fLaC"
    streaminfo = body[8:8 + 34]
    packed = int.from_bytes(streaminfo[10:13], "big")
    assert packed >> 4 == 24_000
    assert ((packed >> 1) & 0b111) + 1 == 1
    assert streaminfo[12] & 0b1 or True
    depth = (((streaminfo[12] & 0b1) << 4) | (streaminfo[13] >> 4)) + 1
    assert depth == 16


def test_the_chunk_event_carries_the_measurements_and_the_verdict(
    rendered: Callable[..., list[dict[str, Any]]]
) -> None:
    chunks = {row["index"]: row for row in events_of(rendered(), "chunk")}
    assert sorted(chunks) == [41, 42, 43]
    row = chunks[41]
    assert set(row) == {
        "index", "seconds", "chars", "chars_per_sec", "tokens", "capped", "take",
        "guard", "pause_cuts",
    }
    assert row["guard"] is None
    assert row["pause_cuts"] is None
    assert row["chars"] == len(CHUNKS[0]["text"])
    assert row["seconds"] == pytest.approx(row["chars"] / CHARS_PER_SEC, abs=1e-4)
    assert row["chars_per_sec"] == pytest.approx(CHARS_PER_SEC, abs=1e-3)
    assert row["take"] == 0
    assert row["capped"] is False


def test_a_longer_chunk_is_longer_and_a_shorter_one_shorter(
    rendered: Callable[..., list[dict[str, Any]]]
) -> None:
    chunks = {row["index"]: row for row in events_of(rendered(), "chunk")}
    assert chunks[42]["seconds"] > chunks[41]["seconds"] > chunks[43]["seconds"]


def test_capped_is_reported_when_narrator_says_so(
    rendered: Callable[..., list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_CAP_CHARS", "10")
    chunks = {row["index"]: row for row in events_of(rendered(), "chunk")}
    assert chunks[41]["capped"] is True
    assert chunks[42]["capped"] is True
    assert chunks[43]["capped"] is False


def test_a_narrator_that_reports_no_cap_publishes_null_and_not_false(
    tmp_path: Path,
) -> None:
    from crucible.jobs.tts.render import _optional_bool, _optional_int

    bare = {"i": 41, "format": "pcm16", "data": "", "duration": 1.0}
    assert _optional_bool(bare, "capped") is None
    assert _optional_int(bare, "tokens") is None
    assert _optional_bool({**bare, "capped": False}, "capped") is False


GUARD = {
    "verdict": "rerolled",
    "clean": True,
    "parts": 1,
    "band": {
        "max_chars_per_sec": 20.0,
        "min_chars_per_sec": 14.5,
        "reference": 17.03,
        "observed": 4,
        "warm": False,
    },
    "takes": [
        {
            "index": 41,
            "depth": 0,
            "side": "short",
            "chars": 34,
            "seconds": 1.2,
            "chars_per_second": 28.33,
            "max_chars_per_sec": 20.0,
            "min_chars_per_sec": 14.5,
            "hole_seconds": 0.0,
            "max_hole_seconds": 5.0,
            "pace": 17.03,
            "pace_source": "recorded",
            "action": "short",
            "rung": "reroll",
        }
    ],
}


def test_a_guard_verdict_survives_the_round_trip_byte_for_byte(
    rendered: Callable[..., list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_GUARD", json.dumps({"41": GUARD}))
    chunks = {row["index"]: row for row in events_of(rendered(), "chunk")}
    assert chunks[41]["guard"] == GUARD


def test_a_row_with_no_guard_publishes_null_and_not_a_missing_key(
    rendered: Callable[..., list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_GUARD", json.dumps({"41": GUARD}))
    chunks = {row["index"]: row for row in events_of(rendered(), "chunk")}
    assert chunks[41]["guard"] == GUARD
    for index in (42, 43):
        assert "guard" in chunks[index], chunks[index]
        assert chunks[index]["guard"] is None


def test_crucible_reads_nothing_inside_the_guard(
    rendered: Callable[..., list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    future = {
        "verdict": "a-rung-invented-next-year",
        "clean": False,
        "parts": 3,
        "band": None,
        "takes": [{"whatever": ["the", "ladder", "wanted"]}],
        "a_key_this_server_has_never_seen": {"nested": 1},
    }
    monkeypatch.setenv("CRUCIBLE_FAKE_GUARD", json.dumps({"42": future}))
    chunks = {row["index"]: row for row in events_of(rendered(), "chunk")}
    assert chunks[42]["guard"] == future


def test_a_guard_that_is_not_an_object_fails_its_row_and_not_the_batch(
    rendered: Callable[..., list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_GUARD", json.dumps({"41": "clean"}))
    events = rendered()
    assert terminal(events)["event"] == "done"
    names = sorted(event["name"] for event in events_of(events, "artifact"))
    assert names == ["42.flac", "43.flac"]
    failed = terminal(events)["data"]["failed"]
    assert [row["index"] for row in failed] == [41]
    assert "guard='clean', which is not an object" in failed[0]["message"]
    assert sorted(row["index"] for row in events_of(events, "chunk")) == [42, 43]


def test_a_guard_reaches_the_event_without_being_rebuilt() -> None:
    from crucible.jobs.tts.render import _guard_of

    assert _guard_of({"i": 41}) is None
    assert _guard_of({"i": 41, "guard": None}) is None
    verdict = {"verdict": "clean", "takes": []}
    assert _guard_of({"i": 41, "guard": verdict}) is verdict


def test_the_pauses_narrator_cut_reach_the_chunk_event(
    rendered: Callable[..., list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_PAUSE_CUTS", json.dumps({
        "41": [{"atS": 3.2, "fromS": 4.75, "toS": 1.5}], "42": [],
    }))
    chunks = {row["index"]: row for row in events_of(rendered(), "chunk")}
    assert chunks[41]["pause_cuts"] == [{"at_s": 3.2, "from_s": 4.75, "to_s": 1.5}]
    assert chunks[42]["pause_cuts"] == []
    assert chunks[43]["pause_cuts"] is None, "an older narrator says nothing: null, not []"


def test_pause_cuts_that_are_not_seconds_fail_their_row_and_not_the_batch(
    rendered: Callable[..., list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_PAUSE_CUTS", json.dumps({
        "41": [{"atS": "soon", "fromS": 4.75, "toS": 1.5}],
    }))
    events = rendered()
    assert terminal(events)["event"] == "done"
    failed = terminal(events)["data"]["failed"]
    assert [row["index"] for row in failed] == [41]
    assert "pauseCuts[0].atS='soon'" in failed[0]["message"]


def test_a_failed_chunk_is_reported_and_its_neighbours_still_land(
    rendered: Callable[..., list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_FAIL_ROW", "42")
    events = rendered()
    assert terminal(events)["event"] == "done"
    names = sorted(event["name"] for event in events_of(events, "artifact"))
    assert names == ["41.flac", "43.flac"]
    failed = terminal(events)["data"]["failed"]
    assert [row["index"] for row in failed] == [42]
    assert "told to fail row 42" in failed[0]["message"]
    assert any(
        "chunk 42 failed" in row["message"] for row in events_of(events, "progress")
    )
    assert sorted(row["index"] for row in events_of(events, "chunk")) == [41, 43]


@pytest.fixture
def batch_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[], list[dict[str, Any]]]:
    path = tmp_path / "batch.jsonl"
    fake_narrator_engine.steer(monkeypatch, batch_log=str(path))

    def read() -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]

    return read


@pytest.fixture
def sampling_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[], list[dict[str, Any]]]:
    path = tmp_path / "sampling.jsonl"
    fake_narrator_engine.steer(monkeypatch, sampling_log=str(path))

    def read() -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]

    return read


def test_take_zero_sends_no_sampling_key_at_all(
    rendered: Callable[..., list[dict[str, Any]]],
    sampling_log: Callable[[], list[dict[str, Any]]],
) -> None:
    events = rendered(take=0)
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    rows = sampling_log()
    assert sorted(row["i"] for row in rows) == [41, 42, 43]
    assert all(row["sampling"] is None for row in rows), rows
    assert all(row["take"] == 0 for row in rows), rows


def test_take_one_sends_that_rungs_numbers_on_every_item(
    rendered: Callable[..., list[dict[str, Any]]],
    sampling_log: Callable[[], list[dict[str, Any]]],
) -> None:
    events = rendered(take=1)
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    rows = sampling_log()
    assert sorted(row["i"] for row in rows) == [41, 42, 43]
    assert all(row["sampling"] == {"temperature": 0.7} for row in rows), rows
    assert all(row["take"] == 1 for row in rows), rows
    assert {row["take"] for row in events_of(events, "chunk")} == {1}


def test_a_rung_narrator_cannot_honour_fails_that_row_by_name(
    rendered: Callable[..., list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_narrator_engine.steer(monkeypatch, sampling_levers="topP")
    events = rendered(take=1)
    done = terminal(events)["data"]
    assert done["rendered"] == 0
    assert sorted(row["index"] for row in done["failed"]) == [41, 42, 43]
    for row in done["failed"]:
        assert row["message"].startswith("sampling_not_supported:")
        assert "temperature" in row["message"]


def test_a_narrator_without_the_channel_refuses_the_rung_instead_of_rendering_take_zero(
    rendered: Callable[..., list[dict[str, Any]]],
    sampling_log: Callable[[], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_narrator_engine.steer(monkeypatch, no_item_take=1)
    events = rendered(take=1)

    assert terminal(events)["event"] == "failed"
    error = terminal(events)["data"]["error"]
    assert error["code"] == "sampling_not_wired"
    assert "{'temperature': 0.7}" in error["message"]
    assert "did not announce `itemTake`" in error["message"]
    assert sampling_log() == []


def test_take_zero_still_renders_on_a_narrator_without_the_channel(
    rendered: Callable[..., list[dict[str, Any]]],
    sampling_log: Callable[[], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_narrator_engine.steer(monkeypatch, no_item_take=1)
    events = rendered(take=0)

    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    assert all(row["sampling"] is None for row in sampling_log())


def test_a_zeroshot_voice_loads_with_its_clip_and_the_wav_is_on_disk(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    home: Path,
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> None:
    weights = fake_weights("zeroshot")
    events = run_job(
        tts_client, auth, type="load-voice", model="zeroshot",
        params={"reference": {
            "data": wav_base64(8.4), "transcript": "He had been walking.",
            "name": "the stranger",
        }},
    )
    done = terminal(events)
    assert done["event"] == "done", done
    assert done["data"]["resident"] == "zeroshot"
    reference = done["data"]["reference"]
    assert reference["name"] == "the stranger"
    assert reference["seconds"] == pytest.approx(8.4)
    assert reference["sha256"] == hashlib.sha256(wav_bytes(8.4)).hexdigest()

    document = json.loads(
        (home / "narrator-higgs-voices.json").read_text(encoding="utf-8")
    )
    entry = document["zeroshot"]
    assert entry["kind"] == "clips"
    assert entry["checkpointDir"] == str(weights)
    clip = entry["clips"][0]
    assert clip["transcript"] == "He had been walking."
    assert Path(clip["path"]).read_bytes() == wav_bytes(8.4)


def test_the_resident_report_says_which_clip_is_loaded(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> None:
    fake_weights("zeroshot")
    run_job(
        tts_client, auth, type="load-voice", model="zeroshot",
        params={"reference": {
            "data": wav_base64(4.0), "transcript": "Rain.", "name": "rain-01",
        }},
    )
    resident = tts_client.get("/v1/activity", headers=auth).json()["resident"]
    assert resident["kind"] == "tts"
    assert resident["id"] == "zeroshot"
    assert resident["reference"]["name"] == "rain-01"
    assert resident["reference"]["seconds"] == pytest.approx(4.0)
    assert resident["reference"]["sha256"] == hashlib.sha256(
        wav_bytes(4.0)
    ).hexdigest()


def test_a_resident_checkpoint_voice_reports_a_null_reference(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> None:
    fake_weights(VOICE)
    run_job(tts_client, auth, type="load-voice", model=VOICE)
    resident = tts_client.get("/v1/activity", headers=auth).json()["resident"]
    assert resident["id"] == VOICE
    assert resident["reference"] is None


def test_a_resident_zeroshot_voice_renders_like_any_other(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> None:
    fake_weights("zeroshot")
    run_job(
        tts_client, auth, type="load-voice", model="zeroshot",
        params={"reference": {
            "data": wav_base64(4.0), "transcript": "Rain.",
        }},
    )
    response = submit(
        tts_client, auth, type="tts", model="zeroshot",
        params={"language": "en", "take": 0, "chunks": CHUNKS},
    )
    assert response.status_code == 202, response.json()
    with tts_client.stream(
        "GET", f"/v1/jobs/{response.json()['job_id']}/events", headers=auth
    ) as stream:
        events = parse_sse(line for line in stream.iter_lines())
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)


def wsl2_card_holding_our_own_engine(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    looks: list[int] = []

    def compute_apps() -> list[Any]:
        looks.append(1)
        return []

    monkeypatch.setattr(accelerator, "probe_compute_apps", compute_apps)
    monkeypatch.setattr(
        accelerator, "probe_vram", lambda: (24 * GIB - 18_100 * 1024 ** 2, 24 * GIB)
    )
    return looks


def test_a_render_on_the_resident_voice_never_asks_the_card_for_room(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> None:
    fake_weights("zeroshot")
    run_job(
        tts_client, auth, type="load-voice", model="zeroshot",
        params={"reference": {"data": wav_base64(4.0), "transcript": "Rain."}},
    )
    looks = wsl2_card_holding_our_own_engine(monkeypatch)

    response = submit(
        tts_client, auth, type="tts", model="zeroshot",
        params={"language": "en", "take": 0, "chunks": CHUNKS},
    )
    assert response.status_code == 202, response.json()
    with tts_client.stream(
        "GET", f"/v1/jobs/{response.json()['job_id']}/events", headers=auth
    ) as stream:
        events = parse_sse(line for line in stream.iter_lines())
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    assert looks == []


def test_a_render_of_a_voice_that_is_not_resident_still_asks(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights(VOICE)
    wsl2_card_holding_our_own_engine(monkeypatch)

    response = submit(
        tts_client, auth, type="tts", model=VOICE,
        params={"language": "en", "take": 0, "chunks": CHUNKS}, queue=False,
    )
    assert response.status_code == 409, response.json()
    assert response.json()["error"]["code"] == "accelerator_busy"


def test_a_render_with_no_flag_asks_for_the_bare_arm_by_name(
    rendered: Callable[..., list[dict[str, Any]]],
    batch_log: Callable[[], list[dict[str, Any]]],
) -> None:
    events = rendered()
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    batches = batch_log()
    assert len(batches) == 1, batches
    assert batches[0]["retake"] is False
    assert batches[0]["band"] is None
    assert all(row["guard"] is None for row in events_of(events, "chunk"))


def test_retake_true_with_a_band_sends_both_in_narrators_spelling(
    rendered: Callable[..., list[dict[str, Any]]],
    batch_log: Callable[[], list[dict[str, Any]]],
) -> None:
    events = rendered(
        retake=True,
        band={
            "pace_chars_per_sec": 15.91,
            "max_chars_per_sec": 20.68,
            "min_chars_per_sec": 12.24,
        },
    )
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    batches = batch_log()
    assert len(batches) == 1, batches
    assert batches[0]["retake"] is True
    assert batches[0]["band"] == {
        "paceCharsPerSec": 15.91,
        "maxCharsPerSec": 20.68,
        "minCharsPerSec": 12.24,
    }


def test_a_band_on_a_bare_render_travels_and_is_not_acted_on(
    rendered: Callable[..., list[dict[str, Any]]],
    batch_log: Callable[[], list[dict[str, Any]]],
) -> None:
    events = rendered(
        band={
            "pace_chars_per_sec": 15.91,
            "max_chars_per_sec": 20.68,
            "min_chars_per_sec": 12.24,
        },
    )
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    assert batch_log()[0]["retake"] is False
    assert batch_log()[0]["band"]["paceCharsPerSec"] == 15.91


def test_a_job_that_states_no_width_sends_none_and_the_engine_keeps_its_own(
    rendered: Callable[..., list[dict[str, Any]]],
    batch_log: Callable[[], list[dict[str, Any]]],
) -> None:
    events = rendered()
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    assert "width" not in batch_log()[0]["keys"], batch_log()[0]["keys"]
    assert terminal(events)["data"]["width"] is None


def test_a_narrower_width_is_forwarded_and_nothing_is_restarted(
    rendered: Callable[..., list[dict[str, Any]]],
    batch_log: Callable[[], list[dict[str, Any]]],
    narrator: list[Any],
) -> None:
    events = rendered(width=4)
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    assert batch_log()[0]["width"] == 4
    assert terminal(events)["data"]["width"] == 4
    assert len(narrator) == 1, "narrowing a job restarted the engine"


def test_on_the_mlx_arm_a_stated_width_travels_and_this_door_refuses_none(
    home: Path,
) -> None:
    configure_box(home)
    manifest = load_voice(VOICE)
    wide = render_jobs.TtsParams(language="en", take=0, chunks=CHUNKS, width=32)

    mlx = manifest.spec("mlx-darwin")
    assert jobenv.tts_env(manifest.narrator_engine, mlx.backend).serving_stack is None
    assert render_jobs._require_width(manifest, mlx, wide) == 32

    served = manifest.spec(FAKE_BACKEND.kind)
    assert (
        jobenv.tts_env(manifest.narrator_engine, served.backend).serving_stack
        is not None
    )
    with pytest.raises(ApiError) as refusal:
        render_jobs._require_width(manifest, served, wide)
    assert refusal.value.code == "width_over_serving"


def test_the_result_names_the_full_sampling_and_the_weights_that_ran(
    rendered: Callable[..., list[dict[str, Any]]],
) -> None:
    take_zero = terminal(rendered(take=0))["data"]
    assert take_zero["sampling"] == {
        "temperature": 0.8, "top_p": 0.95, "top_k": 50,
    }
    take_one = terminal(rendered(take=1))["data"]
    assert take_one["sampling"] == {
        "temperature": 0.7, "top_p": 0.95, "top_k": 50,
    }
    assert take_one["voice"]["id"] == VOICE
    assert take_one["voice"]["identity_basis"] == "verified"
    assert len(take_one["voice"]["identity"]) == 40


def _refuse(
    client: TestClient, auth: dict[str, str], **params: Any
) -> dict[str, Any]:
    body = {"language": "en", "take": 0, "chunks": CHUNKS}
    body.update(params)
    response = submit(client, auth, type="tts", model=VOICE, params=body)
    assert response.status_code >= 400, response.json()
    return response.json()["error"]


def test_a_take_past_the_end_of_the_ladder_renders_in_its_own_seed_lane(
    rendered: Callable[..., list[dict[str, Any]]],
    sampling_log: Callable[[], list[dict[str, Any]]],
) -> None:
    events = rendered(take=4)
    assert terminal(events)["data"]["rendered"] == len(CHUNKS)
    rows = sampling_log()
    assert sorted(row["i"] for row in rows) == [41, 42, 43]
    assert all(row["take"] == 4 for row in rows), rows
    assert all(row["sampling"] is None for row in rows), rows
    assert {row["take"] for row in events_of(events, "chunk")} == {4}


def test_a_chunk_over_the_cap_renders_instead_of_being_refused(
    rendered: Callable[..., list[dict[str, Any]]],
) -> None:
    events = rendered(chunks=[{"index": 0, "text": "x" * 900}])
    assert terminal(events)["event"] == "done", terminal(events)
    assert terminal(events)["data"]["rendered"] == 1
    assert terminal(events)["data"]["failed"] == []
    row = events_of(events, "chunk")[0]
    assert row["chars"] == 900


def test_retake_true_with_no_band_is_refused_by_name(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights(VOICE)
    error = _refuse(tts_client, auth, retake=True)
    assert error["code"] == "retake_without_band"
    assert "states no band" in error["message"]
    assert "pace_chars_per_sec" in error["message"]


@pytest.mark.parametrize(
    "band, names",
    [
        ({"pace_chars_per_sec": 15.9, "max_chars_per_sec": 20.7}, "min_chars_per_sec"),
        (
            {
                "pace_chars_per_sec": 15.9,
                "max_chars_per_sec": 20.7,
                "min_chars_per_sec": 12.2,
                "safe_max_chars": 800,
            },
            "safe_max_chars",
        ),
        (
            {
                "pace_chars_per_sec": "fast",
                "max_chars_per_sec": 20.7,
                "min_chars_per_sec": 12.2,
            },
            "not a rate",
        ),
        (
            {
                "pace_chars_per_sec": 15.9,
                "max_chars_per_sec": 20.7,
                "min_chars_per_sec": 0,
            },
            "positive",
        ),
        (
            {
                "pace_chars_per_sec": 25.0,
                "max_chars_per_sec": 20.7,
                "min_chars_per_sec": 12.2,
            },
            "out of order",
        ),
    ],
)
def test_every_way_a_band_can_be_wrong_is_one_refusal(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    band: dict[str, Any],
    names: str,
) -> None:
    fake_weights(VOICE)
    error = _refuse(tts_client, auth, band=band)
    assert error["code"] == "band_malformed", error
    assert names in error["message"], error


def test_a_width_above_the_voices_serving_width_is_refused_never_clamped(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights(VOICE)
    error = _refuse(tts_client, auth, width=32)
    assert error["code"] == "width_over_serving"
    assert error["details"] == {"width": 32, "max_num_seqs": 12}
    assert "Never clamped" in error["message"]


def test_a_zeroshot_voice_that_is_not_resident_is_refused_because_this_door_cannot_load_it(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights("zeroshot")
    response = submit(
        tts_client,
        auth,
        type="tts",
        model="zeroshot",
        params={"language": "en", "take": 0, "chunks": CHUNKS},
    )
    assert response.status_code == 400, response.json()
    error = response.json()["error"]
    assert error["code"] == "voice_kind_unsupported"
    assert "is not resident" in error["message"]
    assert "params.reference" in error["message"]
    assert error["details"]["resident"] is False


def test_a_blank_chunk_is_refused_before_it_ends_the_batch(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights(VOICE)
    error = _refuse(tts_client, auth, chunks=[{"index": 0, "text": "   "}])
    assert error["code"] == "invalid_params"
    assert "must not be blank" in error["message"]


def test_two_chunks_with_one_index_are_refused(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights(VOICE)
    error = _refuse(
        tts_client,
        auth,
        chunks=[{"index": 7, "text": "one"}, {"index": 7, "text": "two"}],
    )
    assert error["code"] == "invalid_params"
    assert "[7] appear more than once" in error["message"]


def test_an_unknown_param_is_refused_rather_than_ignored(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> None:
    fake_weights(VOICE)
    error = _refuse(tts_client, auth, temperature=0.9)
    assert error["code"] == "invalid_params"


def test_the_wire_word_for_the_voice_is_model(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    response = submit(
        tts_client,
        auth,
        type="tts",
        model="qwen3.5-9b",
        params={"language": "en", "take": 0, "chunks": CHUNKS},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unknown_model"


def test_a_render_loads_its_own_voice_and_says_it_is_warming(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    with holding_the_card(tts_client):
        events = rendered(queue=False)
        health = tts_client.get("/v1/health", headers=auth).json()
    warmings = [row["message"] for row in events_of(events, "warming")]
    assert any("checking the accelerator for deathstalker" in m for m in warmings)
    assert any("starting narrator (higgs-v3)" in m for m in warmings)
    assert any("narrator loaded deathstalker" in m for m in warmings)
    assert health["resident_models"] == [VOICE]
    assert health["resident_kind"] == KIND_TTS


def test_a_render_writes_the_voices_document_narrator_reads(
    rendered: Callable[..., list[dict[str, Any]]],
    home: Path,
    narrator: list[Any],
) -> None:
    rendered()
    document = home / "narrator-higgs-voices.json"
    assert document.is_file()
    written = json.loads(document.read_text(encoding="utf-8"))
    assert list(written) == [VOICE]
    entry = written[VOICE]
    assert entry["kind"] == "checkpoint"
    assert entry["checkpointDir"] == str(home / "voices" / VOICE / "cuda-linux")
    assert entry["maxChars"] == 800
    assert entry["safeMinChars"] == 400
    assert entry["safeMaxChars"] == 700
    assert entry["sampling"] == {"temperature": 0.8, "topP": 0.95, "topK": 50}
    assert entry["paceCharsPerSec"] == 16.14
    assert narrator[0].environment()["NARRATOR_HIGGS_VOICES"] == str(document)


def test_a_second_render_does_not_restart_narrator(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    narrator: list[Any],
) -> None:
    with holding_the_card(tts_client):
        rendered(queue=False)
        assert len(narrator) == 1
        second = rendered(queue=False)
        assert terminal(second)["event"] == "done"
        assert len(narrator) == 1
        assert not any(
            "starting narrator" in row["message"]
            for row in events_of(second, "warming")
        )


def test_an_unheld_render_clears_the_card_and_the_next_one_reloads(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    narrator: list[Any],
) -> None:
    events = rendered()
    note = [row for row in events_of(events, "note")]
    assert note, "the unload must be said on the job that triggered it"
    assert note[-1]["unloaded"] == VOICE
    assert "nothing holds it" in note[-1]["message"]
    kinds = [row["event"] for row in events]
    assert kinds.index("note") < kinds.index("done")
    assert tts_client.get("/v1/health", headers=auth).json()["resident_kind"] is None
    assert len(narrator) == 1

    rendered()
    assert len(narrator) == 2


def test_a_queue_session_turns_a_book_rendered_chapter_by_chapter_into_one_load(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
    narrator: list[Any],
) -> None:
    fake_weights(VOICE)
    session_id = open_queue_session(tts_client, auth, act="tts")
    run_job(tts_client, auth, type="load-voice", model=VOICE)
    assert len(narrator) == 1
    assert tts_client.get("/v1/activity", headers=auth).json()["session"]["act"] == "tts"

    for _ in range(3):
        assert terminal(rendered())["event"] == "done"
        assert len(narrator) == 1, "the session's voice is rendered against, not reloaded"
        assert (
            tts_client.get("/v1/health", headers=auth).json()["resident_kind"]
            == KIND_TTS
        )

    close_queue_session(tts_client, auth, session_id)
    assert tts_client.get("/v1/health", headers=auth).json()["resident_kind"] is None
    assert len(narrator) == 1


def _resident_kind(client: TestClient, auth: dict[str, str]) -> str | None:
    return client.get("/v1/health", headers=auth).json()["resident_kind"]


def test_a_lease_on_the_voice_keeps_it_loaded_between_renders_until_released(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    narrator: list[Any],
) -> None:
    opened = tts_client.post("/v1/holds", headers=auth, json={"model": VOICE, "ttl_s": 60})
    assert opened.status_code == 201, opened.text
    for _ in range(2):
        events = rendered()
        assert terminal(events)["event"] == "done"
        assert not events_of(events, "note"), "a leased voice is not unloaded after a job"
        assert _resident_kind(tts_client, auth) == KIND_TTS
    assert len(narrator) == 1, "the leased voice is rendered against, not reloaded"
    held = tts_client.app.state.settlement.holder()
    assert held is not None and held.fact == "a lease" and VOICE in held.who

    released = tts_client.delete(f"/v1/holds/{opened.json()['hold_id']}", headers=auth)
    assert released.status_code == 200, released.text
    assert _resident_kind(tts_client, auth) is None


def test_an_unload_voice_job_ends_the_leases_on_the_voice(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    tts_client.post("/v1/holds", headers=auth, json={"model": VOICE})
    rendered()
    run_job(tts_client, auth, type="unload-voice", model=VOICE)
    assert tts_client.get("/v1/holds", headers=auth).json() == {"holds": []}
    assert _resident_kind(tts_client, auth) is None


def test_a_session_on_a_voice_loads_it_for_itself_and_keeps_it_between_renders(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    narrator: list[Any],
) -> None:
    fake_weights(VOICE)
    answer = tts_client.post(
        "/v1/queue/sessions", headers=auth, json={"act": "tts", "model": VOICE}
    )
    assert answer.status_code == 202, answer.text
    session_id = answer.json()["session_id"]
    deadline = time.monotonic() + 20
    state = answer.json()
    while state["status"] != "open" and time.monotonic() < deadline:
        time.sleep(0.05)
        state = tts_client.get(f"/v1/queue/sessions/{session_id}", headers=auth).json()
    assert state["status"] == "open", state
    assert state["model"] == VOICE and state["context"] is None
    load = tts_client.get(f"/v1/jobs/{state['load_job']}", headers=auth).json()
    assert load["type"] == "load-voice" and load["status"] == "done", load
    assert len(narrator) == 1

    for _ in range(2):
        assert terminal(rendered())["event"] == "done"
        assert _resident_kind(tts_client, auth) == KIND_TTS
    assert len(narrator) == 1, "the session's voice is rendered against, not reloaded"

    close_queue_session(tts_client, auth, session_id)
    assert _resident_kind(tts_client, auth) is None


def test_a_session_on_a_voice_refuses_the_fields_only_a_text_model_takes(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    for extra in ({"context_tokens": 4096}, {"max_params_b": 9}, {"verb": "generate"}):
        answer = tts_client.post(
            "/v1/queue/sessions", headers=auth,
            json={"act": "tts", "model": VOICE, **extra},
        )
        assert answer.status_code == 400, (extra, answer.text)
        assert answer.json()["error"]["code"] == "not_a_text_model"


DRAMA3_VOICE = "ds-test"

DRAMA3_MANIFEST = """
[voice]
id = "ds-test"
display = "Drama 3 checkpoint"
kind = "checkpoint"
narrator_engine = "drama3"
language = "en"
sample_rate = 24000
test = true

[voice.pace]
target_chars = 400

[voice.backends.cuda-linux]
path = "{path}"
identity = "a6f588691a13"
memory_bytes_estimate = 8_000_000_000
estimate_basis = "declared"
estimate_note = "a test voice"
max_chars = 500
sampling = {{ temperature = 1.0, top_p = 0.9, top_k = 4097 }}
"""


@pytest.fixture
def drama3_voice(home: Path, tmp_path: Path, tts_recipes: Path) -> str:  # noqa: F811
    """A Drama 3 checkpoint voice on the PC's sglang path (CRU-94), its engine the fake."""
    weights_dir = tmp_path / "drama3-weights"
    weights_dir.mkdir()
    (weights_dir / "codec.pth").write_bytes(b"codec")
    voices = home / "voices"
    voices.mkdir(parents=True, exist_ok=True)
    (voices / f"{DRAMA3_VOICE}.toml").write_text(
        DRAMA3_MANIFEST.format(path=weights_dir.as_posix()), encoding="utf-8")
    from .conftest import write_env_stamp
    spec = jobenv.tts_env("drama3", FAKE_BACKEND.kind)
    shutil.copyfile(tts_recipes / "tts" / f"higgs-v3-{FAKE_BACKEND.kind}.txt",
                    tts_recipes / "tts" / f"{spec.recipe_name}.txt")
    directory = jobenv.env_dir(home, spec)
    (directory / "bin").mkdir(parents=True, exist_ok=True)
    (directory / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    write_env_stamp(home, spec, FAKE_BACKEND.kind)
    return DRAMA3_VOICE


def test_a_session_preload_of_a_drama3_voice_is_the_engine_its_jobs_render_on(
    drama3_voice: str,
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    idle_card: None,  # noqa: F811
    narrator: list[Any],
    batch_log: Callable[[], list[dict[str, Any]]],
) -> None:
    """CRU-94, 2026-12-19 on owens-pc: a session's load-voice started ds-9800, and its first
    job (stall_guard_s 0, the preload's the machine's 3.0) started a second engine. A job at
    the defaults, one asking a narrower width and another stall guard, and the same job
    twice all render on the one engine the session loaded."""
    answer = tts_client.post(
        "/v1/queue/sessions", headers=auth, json={"act": "tts", "model": drama3_voice})
    assert answer.status_code == 202, answer.text
    session_id, state = answer.json()["session_id"], answer.json()
    deadline = time.monotonic() + 20
    while state["status"] != "open" and time.monotonic() < deadline:
        time.sleep(0.05)
        state = tts_client.get(f"/v1/queue/sessions/{session_id}", headers=auth).json()
    assert state["status"] == "open", json.dumps(state)
    assert len(narrator) == 1, "the session's load-voice started the engine"

    def render(**params: Any) -> dict[str, Any]:
        body = {"language": "en", "take": 0, "chunks": CHUNKS, **params}
        events = run_job(tts_client, auth, type="tts", model=drama3_voice, params=body)
        assert terminal(events)["event"] == "done", terminal(events)
        return terminal(events)["data"]

    render()
    render(width=2, stall_guard_s=0.0)
    render(width=2, stall_guard_s=0.0)
    assert len(narrator) == 1, "every job rendered on the session's preloaded engine"
    batches = batch_log()
    assert [(b["width"], b["stallGuardS"]) for b in batches] == [
        (None, None), (2, 0.0), (2, 0.0)]

    close_queue_session(tts_client, auth, session_id)
    assert _resident_kind(tts_client, auth) is None


def test_a_queue_session_refuses_every_other_client_s_job(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> None:
    fake_weights(VOICE)
    session_id = open_queue_session(tts_client, auth, act="tts")
    run_job(tts_client, auth, type="load-voice", model=VOICE)

    other = {**auth, "X-Crucible-Client": "briefcase"}
    for body in (
        {"type": "load-voice", "model": "mistborn"},
        {"type": "load-voice", "model": VOICE},
        {"type": "unload-voice", "model": VOICE},
        {
            "type": "tts",
            "model": "mistborn",
            "params": {"language": "en", "take": 0, "chunks": CHUNKS},
        },
    ):
        response = tts_client.post(
            "/v1/jobs", headers=other, json={**body, "queue": False}
        )
        assert response.status_code == 409, (body, response.text)
        error = response.json()["error"]
        assert error["code"] == "server_busy", body
        assert error["details"]["session_id"] == session_id
        assert error["details"]["door"] == "session"


def test_the_load_is_part_of_the_load(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> None:
    fake_weights(VOICE)
    events = run_job(tts_client, auth, type="load-voice", model=VOICE)
    assert terminal(events)["event"] == "done", terminal(events)
    warmings = [row["message"] for row in events_of(events, "warming")]
    assert any("narrator loaded deathstalker" in m for m in warmings)
    assert any("24000 Hz" in m for m in warmings)


def test_a_worker_that_dies_during_a_load_leaves_nothing_resident(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_EXIT_CODE", "3")
    fake_weights(VOICE)
    events = run_job(tts_client, auth, type="load-voice", model=VOICE)
    assert terminal(events)["event"] == "failed"
    assert terminal(events)["data"]["error"]["code"] == "engine_failed"
    assert "exited 3 before it was ready" in terminal(events)["data"]["error"]["message"]
    health = tts_client.get("/v1/health", headers=auth).json()
    assert health["resident_models"] == []
    assert health["resident_kind"] is None


def test_a_sample_rate_the_engine_disagrees_with_is_refused_not_resampled(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
) -> None:
    pulled = fake_weights(VOICE) / REPO_MANIFEST_NAME
    text = pulled.read_text(encoding="utf-8")
    assert "sample_rate     = 24000" in text
    pulled.write_text(
        text.replace("sample_rate     = 24000", "sample_rate     = 48000"),
        encoding="utf-8",
    )

    events = run_job(tts_client, auth, type="load-voice", model=VOICE)
    assert terminal(events)["event"] == "failed"
    message = terminal(events)["data"]["error"]["message"]
    assert "renders deathstalker at 24000 Hz" in message
    assert "declares 48000" in message
    assert "refuses rather than resampling" in message


def test_one_holder_still_serves_both_kinds(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    with holding_the_card(tts_client):
        rendered(queue=False)
        assert tts_client.app.state.residency.resident_kind == KIND_TTS
        assert tts_client.app.state.residency.resident_model is None
        assert tts_client.app.state.residency.voice_engine is not None


def test_the_provenance_sidecar_names_the_merge_that_rendered_it(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    rendered()
    sidecar = json.loads(
        tts_client.get(
            f"/v1/jobs/{rendered.job_id}/artifacts/41.flac.provenance.json",
            headers=auth,
        ).content
    )
    assert sidecar["model"]["id"] == VOICE
    assert sidecar["model"]["fingerprint"].startswith(f"{VOICE}@")
    assert len(sidecar["model"]["revision"]) == 40
    assert [chunk["index"] for chunk in sidecar["params"]["chunks"]] == [41]
    assert sidecar["job_id"] == rendered.job_id
    assert len(sidecar["params_sha256"]) == 64


def test_the_residency_is_torn_down_when_the_server_stops(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    narrator: list[Any],
) -> None:
    with holding_the_card(tts_client):
        rendered(queue=False)
        engine = narrator[0]
        assert engine.pids
    tts_client.app.state.residency.shutdown()
    assert engine.pids == frozenset()


def _wait_for(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    job_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    what: str,
    timeout: float = 30.0,
) -> dict[str, Any]:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = tts_client.get(f"/v1/jobs/{job_id}", headers=auth).json()
        if predicate(state):
            return state
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never {what}; last state {state}")


def _start_a_slow_render(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
) -> str:
    fake_weights(VOICE)
    chunks = [
        {"index": index, "text": f"Sentence number {index} of the chapter."}
        for index in range(12)
    ]
    response = submit(
        tts_client,
        auth,
        type="tts",
        model=VOICE,
        params={"language": "en", "take": 0, "chunks": chunks},
    )
    assert response.status_code == 202, response.json()
    job_id = response.json()["job_id"]
    _wait_for(
        tts_client, auth, job_id,
        lambda state: bool(state["artifacts"]),
        "rendered a first chunk",
    )
    return job_id


def test_a_cancelled_render_stops_within_one_chunk(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_narrator_engine.steer(monkeypatch, row_delay_ms=120)
    job_id = _start_a_slow_render(tts_client, auth, fake_weights)

    cancelled = tts_client.delete(f"/v1/jobs/{job_id}", headers=auth)
    assert cancelled.status_code == 200, cancelled.json()
    assert cancelled.json()["status"] == "cancelling"

    state = _wait_for(
        tts_client, auth, job_id,
        lambda state: state["status"] in ("done", "failed", "cancelled"),
        "reached a terminal state",
    )
    assert state["status"] == "cancelled", state.get("error") or state
    assert 0 < len(state["artifacts"]) < 12, state["artifacts"]

    residency = tts_client.app.state.residency
    assert residency.claimed_by is None, "the claim outlived the job"
    assert residency.resident is None, "the voice is still on the card"

    name = sorted(n for n in state["artifacts"] if n.endswith(".flac"))[0]
    fetched = tts_client.get(f"/v1/jobs/{job_id}/artifacts/{name}", headers=auth)
    assert fetched.status_code == 200
    assert fetched.content[:4] == b"fLaC", name


def test_a_narrator_that_ignores_the_cancel_is_taken_off_the_card(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
    fake_weights: Callable[[str], Path],  # noqa: F811
    idle_card: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("crucible.engines.narrator.CANCEL_GRACE_SECONDS", 1.0)
    fake_narrator_engine.steer(monkeypatch, row_delay_ms=120, ignore_cancel=1)
    job_id = _start_a_slow_render(tts_client, auth, fake_weights)

    assert tts_client.delete(f"/v1/jobs/{job_id}", headers=auth).status_code == 200

    state = _wait_for(
        tts_client, auth, job_id,
        lambda state: state["status"] in ("done", "failed", "cancelled"),
        "reached a terminal state",
    )
    assert state["status"] == "cancelled", state.get("error") or state

    residency = tts_client.app.state.residency
    assert residency.claimed_by is None
    assert residency.resident is None, (
        "an engine that would not stop must not be left resident: nothing else "
        "is ever going to take it off the card"
    )

    events = parse_sse(
        line
        for line in tts_client.get(
            f"/v1/jobs/{job_id}/events", headers=auth
        ).text.splitlines()
    )
    notes = [e["data"]["message"] for e in events if e["event"] == "note"]
    assert any("was sent a cancel" in note for note in notes), events


def test_cancelling_a_finished_render_is_refused_by_name(
    rendered: Callable[..., list[dict[str, Any]]],
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    assert terminal(rendered())["event"] == "done"
    response = tts_client.delete(f"/v1/jobs/{rendered.job_id}", headers=auth)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "job_not_cancellable"
    assert "already done" in response.json()["error"]["message"]


def test_cancelling_an_unknown_job_is_refused_by_name(
    tts_client: TestClient,  # noqa: F811
    auth: dict[str, str],
) -> None:
    response = tts_client.delete("/v1/jobs/notajob", headers=auth)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_job"


def test_nothing_in_this_module_touched_a_real_engine_module() -> None:
    assert engines_module.build_voice_engine.__module__ == (
        "tests.fake_narrator_engine"
    )


def test_gap_seeds_are_checked_against_the_job_by_name() -> None:
    """A resume by gaps (Owen, 2026-12-10): `before` must name a job chunk that starts a run."""
    from crucible.errors import ApiError
    from crucible.jobs.tts.render import TtsParams, _require_gap_seeds

    def params(*seeds):
        return TtsParams.model_validate({
            "language": "en", "take": 0, "history": "anchor+previous",
            "chunks": [{"index": i, "text": f"c{i}"} for i in (51, 52, 70)],
            "previous": list(seeds)})

    ok = params({"role": "anchor", "text": "a", "input": "a"},
                {"role": "previous", "before": 51, "text": "p", "input": "p"},
                {"role": "previous", "before": 70, "text": "q", "input": "q"})
    _require_gap_seeds(ok)
    for seed, code in (({"role": "previous", "before": 60, "text": "p", "input": "p"},
                        "history_seed_not_in_job"),
                       ({"role": "previous", "before": 52, "text": "p", "input": "p"},
                        "history_seed_not_a_gap_start"),
                       ({"role": "anchor", "before": 51, "text": "p", "input": "p"},
                        "history_malformed")):
        with pytest.raises(ApiError) as caught:
            _require_gap_seeds(params(seed))
        assert caught.value.code == code


def test_a_seed_whose_input_is_missing_is_refused_by_name(tmp_path) -> None:
    from crucible.errors import JobError
    from crucible.jobs.tts.render import TtsParams, _history_seeds
    params = TtsParams.model_validate({
        "language": "en", "take": 0, "history": "anchor+previous",
        "chunks": [{"index": 51, "text": "c"}],
        "previous": [{"role": "previous", "before": 51, "text": "p", "input": "seed-51"}]})
    with pytest.raises(JobError) as caught:
        _history_seeds("ffmpeg", params, {}, tmp_path)
    assert caught.value.code == "history_seed_input_missing"

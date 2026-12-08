"""Measuring the other kinds of model: voices, music and image generators (CRU-28).

Owen, 2026-12-06: "we need to figure out how to do that for the higgs voice models too. and
yue2, and the image generators, etc". A chat model is measured by loading it and serving a chat
(crucible/measure.py); every other kind is measured the same way through its own doors: its
load job (`load-voice`, `load-image`, `load-audio`), then one representative job while the
guards and the sampler run. The model comes off the card when that job ends, as it does for an
app. Each kind states:

- its representative job, at two points on its **size axis**, the thing whose growth costs
  memory the way context does for a chat model: seconds of speech for a voice, megapixels for
  an image, seconds of audio for music (a song's length follows its lyrics, so YuE2's two
  points are one section and two);
- its **speed figure**: the real-time factor for a voice or music (seconds of work for each
  second of audio, timed on the job alone, the model already loaded), seconds per image.

What it records is this machine's own: the card's and the host's peak over the baseline for
each point, what one more unit of the axis costs, the load and job times, and where, when and
under what (machine, date, OS, driver, weights revision, the engine's own versions where the
job reports them). It is kept in measurements.json beside the chat models' rows, keyed by kind.

CRU-33 adds three kinds and staleness:

- **ASR** transcribes a fixed clip of speech shipped with Crucible (20 s, then a minute;
  crucible/measure_assets/), its speed the real-time factor. A transcriber has no load job: its
  worker loads the model for the job, so the figure includes that start.
- **Embeddings and rerank** load through `load-model`, then take a fixed batch of passages (16,
  then 64) through `POST /v1/embed` or `POST /v1/rerank`, their speed items per second, and
  come off the card through `unload-model`.
- **Staleness.** Each run records the build of the engine it ran under (`engine_build`): an
  env-run engine's recipe (its fingerprint and headline package), or the pinned llama.cpp or
  vLLM for a model a chat engine serves. A row whose engine build is no longer the one
  Crucible places is `stale`, with the reason, as a chat model's is (CRU-24).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from . import footprints, measure
from .errors import ApiError
from .memorybudget import GIB

KIND_TTS = "tts"
KIND_IMAGE = "image"
KIND_AUDIO = "audio"
KIND_ASR = "asr"
KIND_EMBED = "embed"
KIND_RERANK = "rerank"
KIND_RVC = "rvc"
KINDS = (KIND_TTS, KIND_IMAGE, KIND_AUDIO, KIND_ASR, KIND_EMBED, KIND_RERANK, KIND_RVC)
# The kinds a chat engine serves (llama-server, vLLM, mlx-lm): their manifests are chat
# models' manifests, with an [embed] or [rerank] table.
VERB_KINDS = (KIND_EMBED, KIND_RERANK)

ASSETS = Path(__file__).resolve().parent / "measure_assets"

# A card rise between the two points under this is inside the reads' noise: the axis costs
# nothing measurable here (the image generators and the voices preallocate).
AXIS_NOISE_BYTES = 128 * 1024 * 1024

# One job, the model already loaded, may take this long before the run gives up on it and
# leaves it to end by itself (a YuE2 song took ~70 s on owens-pc, 2026-11-28).
JOB_DEADLINE_S = 900.0

PARAGRAPH = (
    "The harbour town of Merrow sits where the river Alder meets the sea. Its fishing fleet "
    "leaves before dawn and returns at dusk, and the market on the quay opens as soon as the "
    "first boats are tied up. The lighthouse keeper logs every vessel that passes, along with "
    "the weather, the tide and anything unusual she sees from the lamp room."
)
SONG_TAGS = (
    "English, warm piano pop, expressive female voice, acoustic piano, rounded bass and light "
    "drums, lyrical memorable melody, 88 BPM"
)
VERSE = (
    "[Verse]\nThe kettle sings the morning in\nThe window fogs, the day begins\n"
    "The street below is waking slow\nAnd every light is soft and low\n\n"
)
CHORUS = (
    "[Chorus]\nStay, stay a while\nThe light is soft, the hour is mild\n"
    "Stay, stay a while\nAnd let the morning hold us still\n\n"
)


@dataclass(frozen=True)
class Point:
    """One place on a kind's size axis: the job's params and the size it asks for."""

    asked: float
    params: dict[str, Any]
    # How the size is said in a step ("10 s", "one section"); the axis unit where empty.
    label: str = ""
    # Files the job takes, by input name: a path shipped with Crucible (CRU-33, ASR).
    inputs: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class KindSpec:
    """How one kind of model is measured."""

    kind: str
    load: str
    axis: str
    unit: str
    speed: str
    points: Callable[[str], list[Point]]
    size_of: Callable[[dict[str, Any], list[tuple[float, str, dict[str, Any]]], Point], float]
    load_params: dict[str, Any] = field(default_factory=dict)
    # CRU-33: None where the kind has no load job (ASR's worker loads for the job); the
    # door path its work goes through when it is not a job (`/v1/embed`, `/v1/rerank`);
    # the job that takes it off the card where the work does not.
    door_path: str | None = None
    unload: str | None = None
    # The job that takes it off the card when its work did not run (a cancel, a refusal):
    # a voice, image or music model loaded and then left would stay resident, unclaimed.
    # owens-pc, 2026-12-07: a cancelled sigma run left 17.5 GB on the card.
    off: str | None = None


def _tts_points(model: str) -> list[Point]:
    """About 10 s of speech, then about 30 s, in chunks of one or three sentences rendered one
    at a time, so the time is the voice's own."""
    sentences = [part.strip() + "." for part in PARAGRAPH.split(".") if part.strip()]
    short = [{"index": 0, "text": sentences[0]}]
    whole = [{"index": number, "text": text} for number, text in enumerate(sentences)]
    return [
        Point(10.0, {"language": "en", "take": 0, "chunks": short, "width": 1}),
        Point(30.0, {"language": "en", "take": 0, "chunks": whole, "width": 1}),
    ]


# What a zero-shot voice is measured conditioned on (CRU-54): espeak-ng 1.52 (en-gb, 150 wpm)
# reading the sentence below, 8.5 s at 22.05 kHz. Synthetic on purpose, so the package ships
# nobody's voice; a reference costs context and time, not weights, and this one is the same
# on every machine.
MEASURE_REFERENCE = ASSETS / "reference-espeak.wav"
MEASURE_REFERENCE_TRANSCRIPT = (
    "The lighthouse keeper logs every vessel that passes, along with the weather, the tide "
    "and anything unusual she sees from the lamp room."
)


def load_params_for(spec: "KindSpec", model: str) -> dict[str, Any]:
    """The load job's params: the kind's own, plus the measuring reference when the model is a
    zero-shot voice, whose load is refused without one (jobs/tts/common.require_reference)."""
    params = dict(spec.load_params)
    if spec.kind == KIND_TTS and _is_zeroshot_voice(model):
        params["reference"] = {
            "data": base64.b64encode(MEASURE_REFERENCE.read_bytes()).decode("ascii"),
            "transcript": MEASURE_REFERENCE_TRANSCRIPT,
            "name": "measure-espeak",
        }
    return params


def _is_zeroshot_voice(model: str) -> bool:
    from .voicecatalog import load_all_voices

    try:
        voice = load_all_voices().get(model)
    except Exception:  # an unreadable catalog loads without one, and the load says why
        return False
    return voice is not None and voice.kind == "zeroshot"


def _tts_seconds(done: dict[str, Any], events: list[tuple[float, str, dict[str, Any]]],
                 point: Point) -> float:
    return float(sum(data.get("seconds") or 0 for _, name, data in events if name == "chunk"))


def _image_points(model: str) -> list[Point]:
    return [
        Point(768 * 768 / 1e6, {"prompt": "a red apple on a kitchen table, window light",
                                "width": 768, "height": 768, "seed": 1}),
        Point(1024 * 1024 / 1e6, {"prompt": "a red apple on a kitchen table, window light",
                                  "width": 1024, "height": 1024, "seed": 1}),
    ]


def _image_megapixels(done: dict[str, Any], events: Any, point: Point) -> float:
    return point.asked


def _audio_points(model: str) -> list[Point]:
    if model.startswith("yue"):
        return [
            Point(1.0, {"tags": SONG_TAGS, "lyrics": VERSE, "seed": 3}, "one section"),
            Point(2.0, {"tags": SONG_TAGS, "lyrics": VERSE + CHORUS, "seed": 3},
                  "two sections"),
        ]
    prompt = (
        "TrackType: Music, VocalType: Instrumental. Warm lo-fi hip hop, dusty Rhodes, soft "
        "vinyl crackle, laid-back boom bap drums, 84 BPM"
    )
    return [
        Point(10.0, {"prompt": prompt, "duration_s": 10, "seed": 1}),
        Point(30.0, {"prompt": prompt, "duration_s": 30, "seed": 1}),
    ]


def _audio_seconds(done: dict[str, Any], events: Any, point: Point) -> float:
    audio = done.get("audio") or {}
    found = audio.get("audio_seconds")
    return float(found) if found else point.asked


ASR_PARAMS = {"language": "en", "vad_filter": False, "word_timestamps": False,
              "speech_only": False}


def _asr_points(model: str) -> list[Point]:
    """20 s of speech, then a fixed minute (espeak-ng reading a passage like PARAGRAPH)."""
    return [
        Point(20.0, dict(ASR_PARAMS), inputs={"speech.ogg": ASSETS / "speech-20s.ogg"}),
        Point(60.0, dict(ASR_PARAMS), inputs={"speech.ogg": ASSETS / "speech-minute.ogg"}),
    ]


# CRU-48: an RVC voice re-voices the same clips; no retrieval index (0 is always allowed) and
# no pitch shift, so the figure is the conversion's own. The clips are Opus, which holds no
# 40 kHz: a voice that writes 40 kHz (deathstalker-rvc-v3) is asked for the input's rate.
RVC_PARAMS = {"index_rate": 0.0, "protect_rate": 0.33, "n_semitones": 0,
              "output_rate": "input"}


def _rvc_points(model: str) -> list[Point]:
    return [
        Point(20.0, dict(RVC_PARAMS), inputs={"speech.ogg": ASSETS / "speech-20s.ogg"}),
        Point(60.0, dict(RVC_PARAMS), inputs={"speech.ogg": ASSETS / "speech-minute.ogg"}),
    ]


def passages(count: int) -> list[str]:
    """`count` distinct passages of a few sentences each, the same on every machine."""
    sentences = [part.strip() + "." for part in PARAGRAPH.split(".") if part.strip()]
    return [
        f"Entry {number + 1}. " + " ".join(sentences[(number + k) % len(sentences)]
                                         for k in range(3))
        for number in range(count)
    ]


BATCHES = (16, 64)


def _embed_points(model: str) -> list[Point]:
    return [Point(float(n), {"inputs": passages(n), "input_type": "document",
                             "dimensions": 32}, f"{n} passages") for n in BATCHES]


def _rerank_points(model: str) -> list[Point]:
    return [Point(float(n), {"query": "When does the fishing fleet come back to the harbour?",
                             "documents": passages(n)}, f"{n} passages") for n in BATCHES]


def _items(done: dict[str, Any], events: Any, point: Point) -> float:
    return point.asked


SPECS: dict[str, KindSpec] = {
    KIND_TTS: KindSpec(
        KIND_TTS, "load-voice", "seconds of speech", "s", "real-time factor",
        _tts_points, _tts_seconds, off="unload-voice",
    ),
    KIND_IMAGE: KindSpec(
        KIND_IMAGE, "load-image", "megapixels", "MP", "seconds per image",
        _image_points, _image_megapixels, off="unload-image",
    ),
    KIND_AUDIO: KindSpec(
        KIND_AUDIO, "load-audio", "seconds of audio", "s", "real-time factor",
        _audio_points, _audio_seconds, off="unload-audio",
    ),
    KIND_ASR: KindSpec(
        KIND_ASR, None, "seconds of speech", "s", "real-time factor",
        _asr_points, _items,
    ),
    KIND_RVC: KindSpec(
        KIND_RVC, None, "seconds of speech", "s", "real-time factor",
        _rvc_points, _items,
    ),
    KIND_EMBED: KindSpec(
        KIND_EMBED, "load-model", "passages in a batch", "items", "items per second",
        _embed_points, _items, door_path="/v1/embed", unload="unload-model",
    ),
    KIND_RERANK: KindSpec(
        KIND_RERANK, "load-model", "passages in a batch", "items", "items per second",
        _rerank_points, _items, door_path="/v1/rerank", unload="unload-model",
    ),
}


# ---- the door: Crucible's job queue, timed ----------------------------------------------------


@dataclass(frozen=True)
class JobRun:
    """One job through the queue: its final state, its `done` event's data, every event with
    the seconds since submit it arrived at, and how long it took."""

    state: dict[str, Any]
    done: dict[str, Any]
    events: list[tuple[float, str, dict[str, Any]]]
    seconds: float


class JobDoor:
    """POST /v1/jobs and its event stream, as an app sends them."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def job(self, body: dict[str, Any]) -> JobRun:
        import urllib.error

        from .client.transport import call, follow

        started = time.monotonic()
        try:
            accepted = call(self._connection, "POST", "/v1/jobs", json_body=body)
        except urllib.error.HTTPError as exc:
            raise measure.refusal_of(exc, f"{body['type']} {body.get('model')}") from None
        job_id = accepted["job_id"]
        events: list[tuple[float, str, dict[str, Any]]] = []
        for frame in follow(self._connection, f"/v1/jobs/{job_id}/events"):
            events.append(
                (time.monotonic() - started, frame.get("event") or "", frame.get("data") or {})
            )
        seconds = time.monotonic() - started
        state = call(self._connection, "GET", f"/v1/jobs/{job_id}")
        if state.get("status") != "done":
            error = state.get("error") or {}
            raise ApiError(
                409, str(error.get("code") or "job_failed"),
                f"{body['type']} {body.get('model')}: "
                f"{error.get('message') or state.get('status')}",
            )
        done = next((data for _, name, data in events if name == "done"), {})
        return JobRun(state, done, events, seconds)

    def post(self, path: str, body: dict[str, Any]) -> JobRun:
        """One call that is not a job (`/v1/embed`, `/v1/rerank`), timed; its answer is the
        run's `done`."""
        import urllib.error

        from .client.transport import call

        started = time.monotonic()
        try:
            answer = call(self._connection, "POST", path, json_body=body)
        except urllib.error.HTTPError as exc:
            raise measure.refusal_of(exc, f"{path} {body.get('model')}") from None
        return JobRun({}, answer, [], time.monotonic() - started)


def _inline(inputs: dict[str, Path]) -> dict[str, Any]:
    return {name: {"inline_base64": base64.b64encode(path.read_bytes()).decode("ascii")}
            for name, path in inputs.items()}


def _work(spec: KindSpec, model: str, point: Point, door: Any) -> JobRun:
    if spec.door_path is not None:
        return door.post(spec.door_path, {"model": model, **point.params})
    body: dict[str, Any] = {"type": spec.kind, "model": model, "params": point.params}
    if point.inputs:
        body["inputs"] = _inline(point.inputs)
    return door.job(body)


# ---- the run --------------------------------------------------------------------------------


def _point_run(
    spec: KindSpec, model: str, point: Point, machine: measure.Machine, door: Any, *,
    home: Path, step: Callable[[str], None], cancelled: Callable[[], bool],
    cap_bytes: int | None, free_floor: float | None, sample_s: float,
    guard_interval_s: float,
) -> dict[str, Any]:
    """Load, one job, and the model off the card again: what it took at one point."""
    measure.refuse_unless_idle(machine)
    card_before = None if machine.card_used is None else machine.card_used()
    host_before = machine.host_available()
    guards = measure.default_guards(machine, host_before, cap_bytes=cap_bytes,
                                    free_floor=free_floor)
    watch = footprints.Watch(
        home=home, model=model, estimate_bytes=0, card_before=card_before,
        card_used=machine.card_used or (lambda: 0), pids=machine.pids,
        working=lambda: True, say=step, sample_s=sample_s, keep_run=False,
    )
    guard = measure.Guard(machine, guards, step, guard_interval_s)
    # A worker that is never resident (RVC, transcription) is not among the machine's pids;
    # on a Mac, whose card is its memory, what it took is how far available memory fell.
    drop = _HostDrop(machine, host_before, sample_s) if (
        spec.load is None and machine.card_used is None
    ) else None
    loaded: JobRun | None = None
    ran: JobRun | None = None
    failure: str | None = None
    try:
        watch.start()
        guard.start()
        if drop is not None:
            drop.start()
        if spec.load is not None:
            step(f"load {model}")
            params = load_params_for(spec, model)
            loaded = measure._bounded(
                lambda: door.job({"type": spec.load, "model": model, "params": params}),
                guard,
            )
        measure._raise_if(cancelled)
        step(f"{spec.kind} job at {point.label or f'{point.asked:g} {spec.unit}'}")
        ran = measure._bounded(
            lambda: _work(spec, model, point, door), guard, deadline_s=JOB_DEADLINE_S,
        )
        watch.sample()
    except measure.Cancelled:
        raise
    except Exception as exc:
        if guard.tripped is None:
            raise
        failure = str(exc)
    finally:
        guard.stop()
        watch.finish()
        if drop is not None:
            drop.stop()
        unload = spec.unload or (spec.off if loaded is not None and ran is None else None)
        if unload is not None:
            try:
                door.job({"type": unload, "model": model, "params": {}})
            except Exception as exc:  # the idle wait below says if it stayed on
                step(f"{unload}: {exc}")
        measure._wait_until_idle(machine, 120.0)
    if guard.tripped is not None:
        stopped = guard.tripped
        return {
            "asked": point.asked, "stopped": f"stopped by {stopped.guard} ({stopped.detail})",
            "observed_bytes": stopped.observed_bytes, "detail": failure,
        }
    assert ran is not None and (loaded is not None or spec.load is None)
    size = spec.size_of(ran.done, ran.events, point)
    return {
        "asked": point.asked,
        "size": size,
        "card_bytes": watch.card_peak,
        "host_bytes": watch.ram_peak or (None if drop is None else drop.peak) or None,
        "card_before_bytes": card_before,
        "load_s": None if loaded is None else round(loaded.seconds, 2),
        "job_s": round(ran.seconds, 2),
        "reads": watch.reads,
        "revision": _revision(ran.done),
        "versions": _versions(ran.done),
    }


class _HostDrop:
    """How far available host memory fell below `before` while a job ran, read every
    `sample_s` on a thread of its own (CRU-48: a Mac's per-job workers)."""

    def __init__(self, machine: measure.Machine, before: int, sample_s: float) -> None:
        import threading

        self._machine = machine
        self._before = before
        self._sample_s = max(0.05, sample_s)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="crucible-host-drop",
                                        daemon=True)
        self.peak = 0

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, self._before - int(self._machine.host_available()))
            except Exception:
                pass
            self._stop.wait(self._sample_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def _revision(done: dict[str, Any]) -> str | None:
    for key in ("image", "audio", "voice", "model", "transcript", "asr"):
        block = done.get(key)
        if isinstance(block, dict) and block.get("revision"):
            return str(block["revision"])
        if isinstance(block, dict) and block.get("identity"):
            return str(block["identity"])
    return None


def _versions(done: dict[str, Any]) -> Any:
    for key in ("image", "audio"):
        block = done.get(key)
        if isinstance(block, dict) and block.get("versions"):
            return block["versions"]
    return None


def axis_cost(points: list[dict[str, Any]]) -> dict[str, Any] | None:
    """What one more unit of the axis costs on the card (or in host memory where there is no
    card), from the two points; `grows` false when the rise is inside the reads' noise."""
    taken = [p for p in points if p.get("size") is not None and "stopped" not in p]
    if len(taken) < 2:
        return None
    small, big = taken[0], taken[-1]
    key = "card_bytes" if small.get("card_bytes") is not None else "host_bytes"
    if small.get(key) is None or big.get(key) is None or big["size"] <= small["size"]:
        return None
    rise = big[key] - small[key]
    grows = rise > AXIS_NOISE_BYTES
    return {
        "per_unit_bytes": max(0, int(rise / (big["size"] - small["size"]))) if grows else 0,
        "grows": grows,
        "of": key,
    }


def speed_figure(spec: KindSpec, points: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The kind's speed, from the larger point the run took (the job alone, the model loaded)."""
    taken = [p for p in points if p.get("size") and "stopped" not in p]
    if not taken:
        return None
    point = taken[-1]
    if spec.kind == KIND_IMAGE:
        return {"name": spec.speed, "value": round(point["job_s"], 2),
                "note": f"one {point['size']:.2f} MP image at the model's default steps"}
    if spec.kind in VERB_KINDS:
        return {"name": spec.speed, "value": round(point["size"] / point["job_s"], 2),
                "note": f"{point['size']:.0f} passages in {point['job_s']:.2f} s, one call, "
                        "the model already loaded"}
    if spec.kind in (KIND_ASR, KIND_RVC):
        verb = "transcribe" if spec.kind == KIND_ASR else "re-voice"
        return {"name": spec.speed, "value": round(point["job_s"] / point["size"], 3),
                "note": f"{point['job_s']:.1f} s to {verb} {point['size']:.0f} s of "
                        "speech, the worker starting the model included; under 1 is faster "
                        "than real time"}
    return {"name": spec.speed, "value": round(point["job_s"] / point["size"], 3),
            "note": f"{point['job_s']:.1f} s of work for {point['size']:.1f} s of audio, "
                    "the model already loaded; under 1 is faster than real time"}


def run(
    kind: str, model: str, machine: measure.Machine, door: Any, *, home: Path,
    backend: str, crucible_version: str, step: Callable[[str], None] = lambda text: None,
    cancelled: Callable[[], bool] = lambda: False, cap_bytes: int | None = None,
    free_floor: float | None = None, sample_s: float = measure.SAMPLE_S,
    guard_interval_s: float = measure.GUARD_INTERVAL_S,
) -> dict[str, Any]:
    """Measure one model of `kind` at the two points of its axis and keep what it took. A
    guard's stop at the larger point keeps the smaller one and says where it stopped."""
    spec = SPECS.get(kind)
    if spec is None:
        raise ApiError(400, "kind_not_measured",
                       f"measuring covers {['llm', *KINDS]}; {kind!r} is not one of them")
    points: list[dict[str, Any]] = []
    for point in spec.points(model):
        measure._raise_if(cancelled)
        found = _point_run(
            spec, model, point, machine, door, home=home, step=step, cancelled=cancelled,
            cap_bytes=cap_bytes, free_floor=free_floor, sample_s=sample_s,
            guard_interval_s=guard_interval_s,
        )
        points.append(found)
        if "stopped" in found:
            break
    now = datetime.now(timezone.utc)
    identity = machine.system()
    taken = [p for p in points if "stopped" not in p]
    peak = max((p.get("card_bytes") or p.get("host_bytes") or 0 for p in taken), default=None)
    record = {
        "kind": kind, "model": model, "backend": backend, "form": None,
        "engine": engine_of(kind, model, backend),
        "engine_build": engine_build(kind, model, backend),
        "basis": "measured", "machine": machine.name, "date": now.date().isoformat(),
        "measured_at": now.isoformat(), "crucible_version": crucible_version,
        "os": identity.get("os"), "driver": identity.get("driver"),
        "weights": {"revision": next((p["revision"] for p in taken if p.get("revision")), None)},
        "versions": next((p["versions"] for p in taken if p.get("versions")), None),
        "axis": {"name": spec.axis, "unit": spec.unit, **(axis_cost(points) or {})},
        "points": points,
        "total_bytes": peak or None,
        "speed": speed_figure(spec, points),
        "stopped": next((p["stopped"] for p in points if "stopped" in p), None),
    }
    keep(home, record)
    return record


# ---- kept beside the chat models' rows ---------------------------------------------------------


def key(kind: str, model: str, backend: str) -> str:
    return f"{kind}:{model}|{backend}|"


def measured_engine_bytes(home: Path, engine: str) -> tuple[int, str] | None:
    """The most a voice served by `engine` was measured to take on this machine, and which
    voice, from measurements.json; None when none was. Stale figures count: a newer build
    is usually no bigger (CRU-24)."""
    best: tuple[int, str] | None = None
    for row in measure._kept_rows(home).values():
        if (
            not isinstance(row, dict) or row.get("kind") != KIND_TTS
            or row.get("engine") != engine or not row.get("total_bytes")
        ):
            continue
        if best is None or row["total_bytes"] > best[0]:
            best = (int(row["total_bytes"]), str(row["model"]))
    return best


# The voice ids of each narrator engine, kept for VOICE_ENGINES_S: a voice's size is read on
# every /v1/voices row and fit, and the voice list changes only when a pin or override does.
VOICE_ENGINES_S = 60.0
_VOICE_ENGINES: tuple[float, dict[str, str]] | None = None


def _voice_engines() -> dict[str, str]:
    global _VOICE_ENGINES
    now = time.monotonic()
    if _VOICE_ENGINES is not None and now - _VOICE_ENGINES[0] < VOICE_ENGINES_S:
        return _VOICE_ENGINES[1]
    from .voicecatalog import load_all_voices

    found = {voice.id: str(voice.narrator_engine) for voice in load_all_voices().values()}
    _VOICE_ENGINES = (now, found)
    return found


def served_engine_bytes(home: Path, engine: str, *, unified: bool,
                        engines: dict[str, str] | None = None) -> tuple[int, str] | None:
    """The most a voice of `engine` took on this machine while it SERVED (footprints.json:
    the card's rise, or a Mac's footprint where card and memory are one pool), and which
    voice; None before any voice of it served here (CRU-35).

    owens-pc, 2026-12-07: every Higgs voice declares 19e9 at its serving width of 12, sigma
    took 22.4e9 serving a batch at that width, and a measuring run (one chunk at a time)
    takes 17.4 GiB, so neither the declared figure nor the measured one stood for a batch;
    a voice that had never served was weighed 3.4 GB light. Every voice of the engine now
    borrows what any of them took serving."""
    ids = engines if engines is not None else _voice_engines()
    best: tuple[int, str] | None = None
    for print_ in footprints.read_every(home):
        if ids.get(print_.model) != engine:
            continue
        figure = print_.ram_bytes if unified else print_.card_bytes
        if figure and (best is None or figure > best[0]):
            best = (int(figure), print_.model)
    return best


def engine_bytes(home: Path, engine: str, *, unified: bool) -> int | None:
    """What a voice of `engine` is sized by on this machine, where its own readings say more
    than the config: the larger of a measuring run's figure (CRU-34) and what any voice of
    the engine took serving (CRU-35). Never lower than the config (voices._measured_here)."""
    figures = []
    for reader in (lambda: measured_engine_bytes(home, engine),
                   lambda: served_engine_bytes(home, engine, unified=unified)):
        try:
            found = reader()
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if found is not None:
            figures.append(found[0])
    return max(figures) if figures else None


def keep(home: Path, record: dict[str, Any]) -> None:
    with measure._LOCK:
        document = measure._read_all(home)
        document[key(record["kind"], record["model"], record["backend"])] = record
        path = measure.measurements_path(home)
        path.parent.mkdir(parents=True, exist_ok=True)
        writing = path.with_name(path.name + ".writing")
        writing.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(writing, path)


def read(home: Path, kind: str, model: str, backend: str) -> dict[str, Any] | None:
    try:
        with measure._LOCK:
            return measure._read_all(home).get(key(kind, model, backend))
    except (OSError, ValueError):
        return None


def engine_of(kind: str, model: str, backend: str) -> str | None:
    """The engine that serves the model on this backend (a voice's narrator engine, an image
    or audio block's `engine`); None where no manifest says. Inference stays within it
    (CRU-34): Stable Audio fitting says nothing about YuE2."""
    try:
        if kind == KIND_TTS:
            from .voicecatalog import load_all_voices

            voice = load_all_voices().get(model)
            return None if voice is None else str(voice.narrator_engine)
        if kind in (KIND_ASR, KIND_RVC, *VERB_KINDS):
            manifest = _manifest(kind, model)
            if manifest is None or not manifest.supports(backend):
                return None
            return str(manifest.spec(backend).engine)
        if kind == KIND_IMAGE:
            from .imagemodels import load_image_manifest

            manifest: Any = load_image_manifest(model)
        else:
            from .audiomodels import load_audio_manifest

            manifest = load_audio_manifest(model)
        if not manifest.supports(backend):
            return None
        return str(manifest.spec(backend).engine)
    except Exception:  # a manifest that does not read names no engine, never a guess
        return None


def _manifest(kind: str, model: str) -> Any:
    if kind == KIND_ASR:
        from .asrmodels import load_asr_manifest

        return load_asr_manifest(model)
    if kind == KIND_RVC:
        from .rvcmodels import load_rvc_manifest

        return load_rvc_manifest(model)
    from .manifests import load_manifest

    return load_manifest(model)


def kind_of_chat_manifest(manifest: Any) -> str | None:
    """`embed` or `rerank` for a chat-engine model that writes vectors or judges relevance;
    None for a model that chats (the chat climb's)."""
    if getattr(manifest, "embed", None) is not None:
        return KIND_EMBED
    if getattr(manifest, "rerank", None) is not None:
        return KIND_RERANK
    return None


# Where an ASR engine runs (crucible/jobs/asr ENV_FOR_ENGINE): its own worker env, the
# aligner's, or a chat engine's.
_ASR_ENV = {"faster-whisper": "asr", "mlx-whisper": "asr", "qwen-asr": "align"}
_CHAT_ENGINES = ("llama-server", "vllm", "mlx-lm", "mlx-audio")


def _env_of(kind: str, engine: str, backend: str) -> Any:
    from . import jobenv

    if kind == KIND_TTS:
        return jobenv.tts_env(engine, backend)
    if kind == KIND_AUDIO:
        return jobenv.audio_env(engine, backend)
    if kind == KIND_IMAGE:
        return jobenv.worker_env("image", backend)
    if kind == KIND_ASR and engine in _ASR_ENV:
        return jobenv.worker_env(_ASR_ENV[engine], backend)
    if kind == KIND_RVC:
        return jobenv.worker_env("rvc", backend)
    return None


def engine_build(kind: str, model: str, backend: str) -> str | None:
    """The build Crucible places for the engine that serves this model here (CRU-33): the
    pinned llama.cpp or vLLM for a chat engine, else the engine's env recipe, named by its
    headline package and a fingerprint of the recipe, so any change to a pin is a new build.
    None where it cannot be read, which is never called stale."""
    from . import enginebuild, jobenv

    engine = engine_of(kind, model, backend)
    if engine is None:
        return None
    if engine in _CHAT_ENGINES:
        return enginebuild.pinned(engine, backend)
    if kind == KIND_TTS and engine == "drama3":
        # Drama 3 runs in audio.cpp's pinned server, not in the tts env's packages (CRU-54).
        from . import hosttools

        build = hosttools.audiocpp_build()
        return None if build is None else f"drama3 audio.cpp {build.version} {build.sha256[:12]}"
    try:
        env = _env_of(kind, engine, backend)
        if env is None:
            return None
        path = jobenv.recipe_for(env)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    except Exception:  # an env this build cannot name is no build, never a guess
        return None
    try:
        version = jobenv.recipe_pins(path).get(env.headline)
    except Exception:  # a recipe with a line pins cannot read still has its fingerprint
        version = None
    headline = "" if version is None else f", {env.headline} {version}"
    return f"{engine} recipe {env.recipe_name} {digest}{headline}"


def stale_reason(row: dict[str, Any]) -> str | None:
    """Why a kept run of a voice, image, music, ASR, embed or rerank model no longer speaks
    for this machine: its engine build is not the one Crucible places now (CRU-33), or, as a
    chat model's, its weights or the card's driver changed (measure.stale_reason)."""
    reasons = []
    recorded = row.get("engine_build")
    engine = row.get("engine") or ""
    if recorded and engine in _CHAT_ENGINES:
        reasons.append(measure.stale_reason({**row, "kind": None}))
    else:
        now = engine_build(row.get("kind") or "", row.get("model") or "",
                           row.get("backend") or "")
        if recorded and now and recorded != now:
            reasons.append(f"measured under {recorded}; Crucible now places {now}")
        reasons.append(measure._driver_changed(row))
    found = [reason for reason in reasons if reason]
    return "; ".join(found) if found else None


def need_bytes(kind: str, model: str, backend: str) -> int | None:
    """What the model's manifest says it needs on this backend (its `memory_bytes_estimate`),
    the rank within its kind (CRU-32); None where no manifest says."""
    try:
        if kind == KIND_TTS:
            from .voicecatalog import load_all_voices

            manifest: Any = load_all_voices().get(model)
        elif kind in (KIND_ASR, KIND_RVC, *VERB_KINDS):
            manifest = _manifest(kind, model)
        elif kind == KIND_IMAGE:
            from .imagemodels import load_image_manifest

            manifest = load_image_manifest(model)
        else:
            from .audiomodels import load_audio_manifest

            manifest = load_audio_manifest(model)
        if manifest is None or not manifest.supports(backend):
            return None
        return int(manifest.spec(backend).memory_bytes_estimate)
    except Exception:  # a manifest that does not read is no rank, never a guess
        return None


def candidates(kind: str, subjects: Iterable[tuple[str, str, bool]], backend: str) -> list[Any]:
    """The installed models of one kind as the chat climb's candidates (crucible/measureclimb.py),
    smallest stated need first."""
    from .measureclimb import Candidate

    found = []
    for subject_kind, model, installed in subjects:
        if subject_kind != kind or not installed:
            continue
        need = need_bytes(kind, model, backend)
        if need is None:
            continue
        found.append(Candidate(model, None, 0, need, True, 0.0, None))
    return sorted(found, key=lambda c: (c.need_bytes, c.model))


def table(home: Path, subjects: Iterable[tuple[str, str, bool]], backend: str) -> list[dict[str, Any]]:
    """One row per (kind, model, installed) subject: measured here, inferred, or untested,
    with its memory, axis cost and speed. Within a kind, a model whose stated need is at most
    what the largest measured model of that kind took is marked fits (inferred), naming it
    (CRU-32): one Higgs voice that fits says the voices that need no more fit too."""
    rows = []
    for kind, model, installed in subjects:
        found = read(home, kind, model, backend)
        reason = None if found is None else stale_reason(found)
        rows.append({
            "kind": kind, "model": model, "installed": installed,
            "stale": reason is not None, "stale_reason": reason,
            "engine": engine_of(kind, model, backend),
            "need_bytes": need_bytes(kind, model, backend),
            "inferred_from": None,
            "status": "untested" if found is None else (
                "does not fit" if found.get("total_bytes") is None else "fits"
            ),
            "measured": None if found is None else {
                "total_bytes": found.get("total_bytes"),
                "axis": found.get("axis"),
                "speed": found.get("speed"),
                "points": found.get("points"),
                "date": found.get("date"),
                "driver": found.get("driver"),
                "weights_revision": (found.get("weights") or {}).get("revision"),
                "engine_build": found.get("engine_build"),
                "stopped": found.get("stopped"),
            },
        })
    # Within one kind AND one engine (CRU-34): on the Mac, YuE2 was inferred from Stable
    # Audio, two engines with different memory curves.
    for kind, engine in {(row["kind"], row["engine"]) for row in rows if row["engine"]}:
        fits = [row for row in rows if (row["kind"], row["engine"]) == (kind, engine)
                and row["status"] == "fits"]
        if not fits:
            continue
        best = max(fits, key=lambda row: (row["need_bytes"] or 0, row["measured"]["total_bytes"]))
        # Ranked by stated need, so "larger" is the stated need: a model that states no more
        # than one that fit is inferred, as is one under what that model really took. Seven
        # Higgs voices state the same 17.7 GiB; sigma took 17.3 (owens-pc, 2026-12-07).
        threshold = max(best["need_bytes"] or 0, best["measured"]["total_bytes"])
        for row in rows:
            if (
                (row["kind"], row["engine"]) == (kind, engine) and row["status"] == "untested"
                and row["need_bytes"] is not None
                and row["need_bytes"] <= threshold
            ):
                row["status"] = "fits (inferred)"
                row["inferred_from"] = {"model": best["model"]}
    return rows


def climb_kind(
    kind: str, ordered: list[Any], machine: measure.Machine, door: Any, *, home: Path,
    backend: str, crucible_version: str, margin: float, free_bytes: int,
    step: Callable[[str], None] = lambda text: None,
    cancelled: Callable[[], bool] = lambda: False, cap_bytes: int | None = None,
    free_floor: float | None = None,
) -> list[Any]:
    """The chat climb's walk (measureclimb.climb) over one kind's installed models: from the
    largest whose stated need fits what is free, up while each fits with `margin` to spare,
    down while each does not. Each step is `run` at the kind's two sizes."""
    from . import measureclimb

    def measure_one(candidate: Any) -> Any:
        step(f"measure {candidate.model}")
        try:
            record = run(
                kind, candidate.model, machine, door, home=home, backend=backend,
                crucible_version=crucible_version, step=step, cancelled=cancelled,
                cap_bytes=cap_bytes, free_floor=free_floor,
            )
        except measure.Cancelled:
            raise
        except ApiError as exc:
            outcome = (
                measureclimb.REFUSED if exc.code in measure.DOES_NOT_FIT_CODES
                else measureclimb.FAILED
            )
            return measureclimb.Step(candidate.model, None, 0, outcome, None,
                                     f"{exc.code}: {exc.message}")
        except Exception as exc:  # a run that failed is a step; the climb stops on it
            return measureclimb.Step(candidate.model, None, 0, measureclimb.FAILED, None,
                                     f"{type(exc).__name__}: {exc}")
        if record.get("total_bytes") is None:
            return measureclimb.Step(candidate.model, None, 0, measureclimb.DOES_NOT_FIT,
                                     None, record.get("stopped"))
        return measureclimb.Step(candidate.model, None, 0, measureclimb.FITS,
                                 record["total_bytes"], record.get("stopped"))

    start = measureclimb.start_index(ordered, free_bytes)
    steps: list[Any] = []

    def taking(candidate: Any) -> Any:
        found = measure_one(candidate)
        steps.append(found)
        return found

    try:
        measureclimb.climb(ordered, start, taking, free_bytes=free_bytes, margin=margin,
                           said=step)
    except measure.Cancelled:
        raise ClimbStopped(steps) from None
    return steps


class ClimbStopped(Exception):
    """A climb the person stopped, with the steps it had taken."""

    def __init__(self, steps: list[Any]) -> None:
        super().__init__("the climb was stopped")
        self.steps = steps


def gib(value: int | None) -> str:
    return "-" if value is None else f"{value / GIB:.2f} GiB"


# ---- the per-process allowance (CRU-48) -------------------------------------------------------
#
# Every process that runs on the card holds its own context (CUDA's, or Metal's on a Mac)
# before it holds any model. Two jobs side by side carry two of them, so placement adds one
# allowance per process. It is measured on this machine, never guessed: an empty worker
# starts the GPU runtime and does nothing else, and what the card (or, on a Mac, the
# process's memory) rose by is the allowance.

ALLOWANCE_KIND = "allowance"
ALLOWANCE_MODEL = "gpu-context"
_ALLOWANCE_PROBE = {
    "torch": (
        "import sys, torch\n"
        "torch.zeros(1, device='cuda').add_(1)\n"
        "torch.cuda.synchronize()\n"
        "print('ready', flush=True)\n"
        "sys.stdin.read()\n"
    ),
    "mlx": (
        "import sys, mlx.core as mx\n"
        "x = mx.zeros(1) + 1\n"
        "mx.eval(x)\n"
        "print('ready', flush=True)\n"
        "sys.stdin.read()\n"
    ),
    # A Mac's RVC and transcription workers start PyTorch on Metal (MPS), not MLX.
    "torch-mps": (
        "import sys, torch\n"
        "torch.zeros(1, device='mps').add_(1)\n"
        "torch.mps.synchronize()\n"
        "print('ready', flush=True)\n"
        "sys.stdin.read()\n"
    ),
}
ALLOWANCE_SETTLE_S = 3.0
ALLOWANCE_READY_S = 120.0


def _has(python: Path, module: str) -> bool:
    import subprocess

    try:
        return subprocess.run(
            [str(python), "-c", f"import importlib.util as u, sys; "
                                f"sys.exit(0 if u.find_spec({module!r}) else 1)"],
            capture_output=True, timeout=60,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def allowance_pythons(home: Path, backend: str) -> list[tuple[Path, str]]:
    """The installed worker envs that can start the GPU runtime, with the runtime each
    starts: "torch" (CUDA), or on a Mac "torch-mps" where the env has PyTorch (the RVC
    worker's runtime), else "mlx"."""
    from . import jobenv

    found = []
    for job_type in ("rvc", "align", "image", "segment", "score"):
        try:
            python = jobenv.env_python(home, jobenv.worker_env(job_type, backend))
        except Exception:
            continue
        if not python.is_file():
            continue
        if backend != "mlx-darwin":
            found.append((python, "torch"))
        elif _has(python, "torch"):
            found.append((python, "torch-mps"))
        elif _has(python, "mlx"):
            found.append((python, "mlx"))
    return found


def read_allowance(home: Path, backend: str) -> int | None:
    """This machine's measured per-process allowance in bytes; None before it is measured."""
    found = read(home, ALLOWANCE_KIND, ALLOWANCE_MODEL, backend)
    total = None if found is None else found.get("total_bytes")
    return int(total) if isinstance(total, int) and total > 0 else None


def _rss_bytes(pid: int) -> int | None:
    import subprocess

    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return int(out) * 1024 if out.isdigit() else None


def measure_allowance(
    machine: measure.Machine, *, home: Path, backend: str, crucible_version: str,
    step: Callable[[str], None] = lambda text: None,
    pythons: list[tuple[Path, str]] | None = None,
) -> dict[str, Any]:
    """Start an empty GPU worker, read what it takes, stop it, and keep the figure."""
    import subprocess

    measure.refuse_unless_idle(machine)
    choices = allowance_pythons(home, backend) if pythons is None else pythons
    if not choices:
        raise ApiError(409, "nothing_to_measure",
                       "no installed worker env can start the GPU runtime (rvc, align, "
                       "image, segment or score); install one first")
    python, runtime = choices[0]
    unified = machine.card_used is None
    before = None if unified else machine.card_used()
    step(f"start an empty {runtime} worker ({python})")
    process = subprocess.Popen([str(python), "-c", _ALLOWANCE_PROBE[runtime]],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    peak = 0
    try:
        deadline = time.monotonic() + ALLOWANCE_READY_S
        line = ""
        while time.monotonic() < deadline and process.poll() is None:
            line = process.stdout.readline() if process.stdout else ""
            if line.strip() == "ready":
                break
        if line.strip() != "ready":
            raise ApiError(500, "allowance_probe_failed",
                           f"the empty {runtime} worker did not start: "
                           f"{(process.stderr.read() if process.stderr else '')[-400:]}")
        end = time.monotonic() + ALLOWANCE_SETTLE_S
        while time.monotonic() < end:
            if unified:
                peak = max(peak, _rss_bytes(process.pid) or 0)
            else:
                peak = max(peak, machine.card_used() - before)  # type: ignore[operator, misc]
            time.sleep(0.25)
    finally:
        # Its stdin closing ends it; SIGTERM only if it does not (never SIGKILL a GPU process).
        try:
            if process.stdin:
                process.stdin.close()
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=30)
    now = datetime.now(timezone.utc)
    identity = machine.system()
    record = {
        "kind": ALLOWANCE_KIND, "model": ALLOWANCE_MODEL, "backend": backend, "form": None,
        "engine": runtime, "basis": "measured", "machine": machine.name,
        "date": now.date().isoformat(), "measured_at": now.isoformat(),
        "crucible_version": crucible_version, "os": identity.get("os"),
        "driver": identity.get("driver"),
        "total_bytes": max(0, int(peak)) or None,
        "of": "process memory" if unified else "card",
        "python": str(python),
    }
    keep(home, record)
    step(f"one more process on the GPU takes {gib(record['total_bytes'])}")
    return record

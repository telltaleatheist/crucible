"""resemble-denoise (CRU-79): Resemble Enhance's denoiser as a model of the denoise job.

What is under test is everything around the model, never the model: the params and what
each engine refuses by name, that `device: "cpu"` takes nothing from the card, that the
answer comes back with exactly the input's frames, the manifest, and the env patch. The
workers are the fakes (tests/fake_denoise_worker.py) and a stand-in denoiser; the real
checkpoint is a 713 MB file this suite never loads.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from crucible import accelerator, envpatches
from crucible.denoisemodels import load_denoise_manifest
from crucible.errors import ApiError
from crucible.jobs import denoise as denoise_job
from crucible.jobs import sidelane
from crucible.jobs.denoise import DenoiseParams, refuse_params_the_engine_has_not_got
from crucible.memorybudget import GIB
from crucible.residency import Residency

from .conftest import FAKE_BACKEND
from .test_denoise_api import (  # noqa: F401  (fixtures)
    FAKE_WORKER,
    INPUTS,
    ffmpeg_placed,
    idle_card,
    run_job,
    rvc_env,
    submit,
    terminal,
)

MODEL = "resemble-denoise"
JOBS_DIR = Path(__file__).resolve().parents[1] / "crucible" / "jobs"
KIND = FAKE_BACKEND.kind


# ---- params ----------------------------------------------------------------------------


def test_the_new_params_default_to_the_gpu_and_the_input_s_own_rate() -> None:
    params = DenoiseParams()
    assert params.device == "gpu"
    assert params.rate == "input"
    assert params.model_fields_set == set()


@pytest.mark.parametrize(
    "bad",
    [
        {"device": "auto"},
        {"device": "cuda"},
        {"device": "mps"},
        {"rate": 48000},
        {"rate": "44100"},
        {"rate": 0},
        {"rate": None},
        {"sample_rate": 44100},
    ],
)
def test_a_device_or_rate_outside_the_two_offered_is_invalid(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DenoiseParams.model_validate(bad)


def test_the_two_devices_and_the_two_rates_are_accepted() -> None:
    assert DenoiseParams.model_validate({"device": "cpu"}).device == "cpu"
    assert DenoiseParams.model_validate({"device": "gpu"}).device == "gpu"
    assert DenoiseParams.model_validate({"rate": 44100}).rate == 44100
    assert DenoiseParams.model_validate({"rate": "input"}).rate == "input"


@pytest.mark.parametrize(
    "sent, named",
    [
        ({"stems": "all"}, ["stems"]),
        ({"stems": "primary"}, ["stems"]),
        ({"hop_s": 4}, ["hop_s"]),
        ({"format": "mp3"}, ["format"]),
        ({"format": "wav"}, ["format"]),
        ({"stems": "all", "hop_s": 2, "format": "wav"}, ["stems", "hop_s", "format"]),
    ],
)
def test_resemble_refuses_the_separators_knobs_by_name(
    sent: dict[str, Any], named: list[str]
) -> None:
    manifest = load_denoise_manifest(MODEL)
    with pytest.raises(ApiError) as caught:
        refuse_params_the_engine_has_not_got(DenoiseParams.model_validate(sent), manifest, KIND)
    error = caught.value
    assert error.code == "denoise_param_unsupported"
    assert sorted(error.details["params"]) == sorted(named)
    assert all(name in error.message for name in named)
    assert error.details["takes"] == ["device", "rate"]


def test_resemble_takes_device_rate_and_flac() -> None:
    manifest = load_denoise_manifest(MODEL)
    for sent in ({}, {"device": "cpu"}, {"rate": 44100}, {"format": "flac"},
                 {"device": "cpu", "rate": "input", "format": "flac"}):
        refuse_params_the_engine_has_not_got(DenoiseParams.model_validate(sent), manifest, KIND)


@pytest.mark.parametrize(
    "sent, named",
    [
        ({"rate": "input"}, ["rate"]),
        ({"rate": 44100}, ["rate"]),
        ({"device": "cpu"}, ["device"]),
        ({"device": "cpu", "rate": 44100}, ["rate", "device"]),
    ],
)
def test_a_separator_refuses_rate_and_cpu_by_name(
    sent: dict[str, Any], named: list[str]
) -> None:
    manifest = load_denoise_manifest("denoise-roformer")
    with pytest.raises(ApiError) as caught:
        refuse_params_the_engine_has_not_got(DenoiseParams.model_validate(sent), manifest, KIND)
    assert caught.value.code == "denoise_param_unsupported"
    assert sorted(caught.value.details["params"]) == sorted(named)
    assert caught.value.details["takes"] == ["stems", "format", "hop_s"]


@pytest.mark.parametrize("model", ["denoise-roformer", "vocals-roformer"])
def test_the_roformers_still_take_what_they_always_took(model: str) -> None:
    manifest = load_denoise_manifest(model)
    for sent in ({}, {"stems": "all"}, {"format": "mp3"}, {"hop_s": 2}, {"device": "gpu"}):
        refuse_params_the_engine_has_not_got(DenoiseParams.model_validate(sent), manifest, KIND)


# ---- N_out == N_in ---------------------------------------------------------------------

stemaudio_path = str(JOBS_DIR)


def _core():
    sys.path.insert(0, stemaudio_path)
    sys.path.insert(0, str(JOBS_DIR / "denoise"))
    try:
        import resemble  # noqa: PLC0415
    finally:
        sys.path.pop(0)
        sys.path.pop(0)
    return resemble


def _linear_resample(samples, from_rate: int, to_rate: int):
    """A stand-in resampler: linear interpolation to round(n * to / from) frames, as a
    real one lands within a frame of it."""
    frames = round(len(samples) * to_rate / from_rate)
    where = np.linspace(0, len(samples) - 1, frames)
    return np.interp(where, np.arange(len(samples)), samples).astype("float32")


def _fake_model(rate_out: int = 44100, *, extra_frames: int = 0):
    """A stand-in denoiser with the real one's shape: mono in at any rate, mono out at
    44100 Hz, the input resampled up to it (torchaudio rounds the length up)."""

    def denoise(mono, rate):
        assert mono.ndim == 1 and mono.dtype == np.float32
        frames = -(-len(mono) * rate_out // rate) + extra_frames
        made = _linear_resample(mono, rate, rate_out) * 0.5
        padded = np.zeros(max(frames, len(made)), dtype="float32")
        padded[: len(made)] = made
        return padded[:frames], rate_out

    return denoise


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 96000])
@pytest.mark.parametrize("frames", [513, 44100, 100003])
@pytest.mark.parametrize("channels", [1, 2])
def test_rate_input_returns_exactly_the_input_s_frames_at_its_rate(
    rate: int, frames: int, channels: int
) -> None:
    resemble = _core()
    rng = np.random.default_rng(frames + rate)
    samples = rng.standard_normal((frames, channels)).astype("float32") * 0.1
    answer = resemble.denoise_samples(samples, rate, "input", _fake_model(), _linear_resample)
    assert answer["frames"] == frames  # N_out == N_in
    assert answer["samples"].shape == (frames,)
    assert answer["sample_rate"] == rate
    assert answer["model_rate"] == 44100
    assert answer["downmixed"] is (channels == 2)


def test_rate_44100_returns_the_model_s_own_rate_and_length() -> None:
    resemble = _core()
    samples = np.zeros((48000, 2), dtype="float32") + 0.01
    answer = resemble.denoise_samples(samples, 48000, 44100, _fake_model(), _linear_resample)
    assert answer["sample_rate"] == 44100
    assert answer["frames"] == answer["model_frames"] == 44100


def test_a_stereo_input_is_the_mean_of_its_channels_before_the_model_sees_it() -> None:
    resemble = _core()
    left, right = np.full(1000, 0.2, dtype="float32"), np.full(1000, 0.4, dtype="float32")
    seen: list[Any] = []

    def model(mono, rate):
        seen.append(mono.copy())
        return mono, rate

    resemble.denoise_samples(np.stack([left, right], axis=1), 44100, "input", model, _linear_resample)
    assert seen[0].shape == (1000,)
    assert np.allclose(seen[0], 0.3)


def test_an_answer_that_is_not_the_input_s_length_is_refused_not_padded_far() -> None:
    """The resampler's rounding is trimmed or padded (a frame or two); anything more is
    the model changing the length, and it is refused rather than hidden."""
    resemble = _core()
    samples = np.zeros((44100, 1), dtype="float32")
    with pytest.raises(RuntimeError, match="not rounding"):
        resemble.denoise_samples(
            samples, 44100, "input", _fake_model(extra_frames=500), _linear_resample
        )


def test_the_answer_is_clipped_to_full_scale() -> None:
    resemble = _core()

    def loud(mono, rate):
        return mono * 4.0, rate

    samples = np.full((100, 1), 0.5, dtype="float32")
    answer = resemble.denoise_samples(samples, 44100, "input", loud, _linear_resample)
    assert answer["samples"].max() == 1.0
    assert answer["peak"] == pytest.approx(2.0)


@pytest.mark.parametrize("bad", [0, -1, 44.1, True, "48000"])
def test_a_rate_that_is_not_input_or_hz_is_refused_by_the_worker_too(bad: Any) -> None:
    resemble = _core()
    with pytest.raises(RuntimeError, match="rate must be"):
        resemble.output_rate_of(bad, 44100)


# ---- the GPU worker never falls back to the CPU ----------------------------------------


class _Torch:
    def __init__(self, cuda: bool, mps: bool) -> None:
        self.cuda = type("cuda", (), {"is_available": staticmethod(lambda: cuda)})
        self.backends = type(
            "backends", (), {"mps": type("mps", (), {"is_available": staticmethod(lambda: mps)})}
        )


def test_a_gpu_job_on_a_machine_with_no_gpu_is_refused_and_never_runs_on_the_cpu() -> None:
    # The worker claims stdout when it is imported, so only the one function is run, cut
    # out of its source.
    source = (JOBS_DIR / "denoise" / "worker_resemble.py").read_text(encoding="utf-8")
    start = source.index("def torch_device")
    end = source.index("def load(")
    namespace: dict[str, Any] = {}
    exec(compile(source[start:end], "worker_resemble.torch_device", "exec"), namespace)
    torch_device = namespace["torch_device"]

    assert torch_device(_Torch(False, False), "cpu") == "cpu"
    assert torch_device(_Torch(True, False), "cuda") == "cuda"
    assert torch_device(_Torch(False, True), "mps") == "mps"
    with pytest.raises(RuntimeError, match="does not fall back to the CPU"):
        torch_device(_Torch(False, True), "cuda")
    with pytest.raises(RuntimeError, match="does not fall back to the CPU"):
        torch_device(_Torch(True, False), "mps")
    with pytest.raises(RuntimeError, match="device must be"):
        torch_device(_Torch(True, True), "auto")


def test_the_worker_never_imports_or_calls_enhance() -> None:
    source = (JOBS_DIR / "denoise" / "worker_resemble.py").read_text(encoding="utf-8")
    assert "import denoise" in source
    code = [line for line in source.splitlines() if not line.lstrip().startswith("#")]
    assert not any("enhance(" in line or "import enhance" in line for line in code)


# ---- through the API: the cpu path takes nothing from the card ----------------------------


@pytest.fixture
def resemble_files(home: Path) -> Path:
    manifest = load_denoise_manifest(MODEL)
    root = denoise_job.denoise_models_dir_for(home)
    root.mkdir(parents=True, exist_ok=True)
    (root / manifest.model_filename).write_bytes(b"not a checkpoint")
    (root / manifest.config_filename).write_bytes(b"not a config")
    return root


@pytest.fixture
def worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, resemble_files: Path
) -> Path:
    monkeypatch.setattr(denoise_job, "RESEMBLE_WORKER_SCRIPT", FAKE_WORKER)
    log = tmp_path / "resemble.jsonl"
    monkeypatch.setenv("CRUCIBLE_FAKE_RESEMBLE_LOG", str(log))
    return log


@pytest.fixture
def client(make_client, rvc_env: Path, worker: Path) -> Any:  # noqa: F811
    with make_client(enable_denoise=True) as instance:
        yield instance


def _log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _full_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """A card with 0.5 GiB free of 24: nothing that needs memory on it fits."""
    monkeypatch.setattr(accelerator, "probe_compute_apps", lambda: [])
    monkeypatch.setattr(accelerator, "probe_vram", lambda: (GIB // 2, 24 * GIB))


def _submit(client: TestClient, auth: dict[str, str], **params: Any):
    return submit(client, auth, model=MODEL, params=params)


def test_a_cpu_job_runs_on_a_card_with_no_memory_free_and_touches_nothing_on_it(
    client: TestClient, auth: dict[str, str], worker: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _full_card(monkeypatch)

    def refuses(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a cpu job claimed or weighed the card")

    monkeypatch.setattr(denoise_job.DenoiseJobType, "_guard", refuses)
    monkeypatch.setattr(Residency, "occupy", refuses)
    monkeypatch.setattr(Residency, "refuse_if_claimed", refuses)

    events = run_job(client, auth, type="denoise", model=MODEL, params={"device": "cpu"})
    done = terminal(events)
    assert done["event"] == "done", done
    data = done["data"]
    assert data["resident"] is None
    assert data["denoised"]["device"] == "cpu"
    assert data["denoised"]["device_asked"] == "cpu"
    assert data["stems"] == [f"{Path(next(iter(INPUTS))).stem}_(denoised)_resemble-denoise.flac"]
    assert data["format"] == "flac" and data["channels"] == 1

    [load, denoise] = _log(worker)
    assert load["op"] == "load" and load["device"] == "cpu"
    # No memory cap (nothing to cap on a card it cannot see) and no GPU visible to it.
    assert load["cap"] is None
    assert load["CUDA_VISIBLE_DEVICES"] == ""
    assert denoise["CUDA_VISIBLE_DEVICES"] == ""
    # Nothing is left on the card: the worker ended with the job.
    assert client.app.state.residency.resident_id is None


def test_a_gpu_job_on_a_card_with_no_memory_waits_in_the_line_and_never_runs_on_the_cpu(
    client: TestClient, auth: dict[str, str], worker: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _full_card(monkeypatch)
    for params in ({}, {"device": "gpu"}):
        answer = _submit(client, auth, **params)
        # Like any GPU job it takes its place in the line (it is not refused, and it is
        # not run elsewhere); the card's memory is what it waits for.
        assert answer.status_code == 202, answer.json()
        assert answer.json()["queued"] is True, answer.json()
    # No worker was started on any device: nothing fell back to the CPU.
    assert _log(worker) == []


def test_a_gpu_job_waits_for_a_claimed_card_and_a_cpu_job_does_not(
    client: TestClient, auth: dict[str, str], idle_card: None, worker: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def claimed(self: Residency, what: str) -> None:
        raise ApiError(409, "engine_in_use", f"{what} needs the card, which is held")

    monkeypatch.setattr(Residency, "refuse_if_claimed", claimed)
    events = run_job(client, auth, type="denoise", model=MODEL, params={"device": "cpu"})
    assert terminal(events)["event"] == "done", terminal(events)
    gpu = _submit(client, auth, device="gpu")
    assert gpu.status_code == 202 and gpu.json()["queued"] is True, gpu.json()


def test_a_gpu_job_loads_on_the_card_with_its_cap_and_leaves_the_card_after(
    client: TestClient, auth: dict[str, str], worker: Path, idle_card: None
) -> None:
    events = run_job(client, auth, type="denoise", model=MODEL, params={"device": "gpu"})
    done = terminal(events)
    assert done["event"] == "done", done
    assert done["data"]["denoised"]["device_asked"] == "gpu"
    load = _log(worker)[0]
    assert load["device"] == "cuda"  # cuda-linux: the GPU is CUDA
    assert load["cap"] == load_denoise_manifest(MODEL).spec(KIND).memory_bytes_estimate
    assert load["CUDA_VISIBLE_DEVICES"] is None  # the GPU is visible to it


def test_the_separator_knobs_are_refused_by_name_at_submit(
    client: TestClient, auth: dict[str, str], idle_card: None, worker: Path
) -> None:
    answer = _submit(client, auth, stems="all")
    assert answer.status_code == 400
    error = answer.json()["error"]
    assert error["code"] == "denoise_param_unsupported"
    assert "stems" in error["message"]
    assert _log(worker) == []


def test_device_and_rate_are_refused_by_name_on_a_separator(
    client: TestClient, auth: dict[str, str], idle_card: None
) -> None:
    for params, name in (({"device": "cpu"}, "device"), ({"rate": 44100}, "rate")):
        answer = submit(client, auth, model="denoise-roformer", params=params)
        assert answer.status_code in (400, 409), answer.json()
        if answer.status_code == 400:
            assert answer.json()["error"]["code"] == "denoise_param_unsupported"
            assert name in answer.json()["error"]["message"]


def test_auto_is_not_a_device(
    client: TestClient, auth: dict[str, str], idle_card: None
) -> None:
    answer = _submit(client, auth, device="auto")
    assert answer.status_code == 400
    assert answer.json()["error"]["code"] == "invalid_params"


@pytest.mark.parametrize(
    "source, rate, frames, out_rate",
    [
        ({"sample_rate": 48000, "frames": 480000, "channels": 2}, "input", 480000, 48000),
        ({"sample_rate": 16000, "frames": 100001, "channels": 1}, "input", 100001, 16000),
        ({"sample_rate": 48000, "frames": 480000, "channels": 2}, 44100, 441000, 44100),
    ],
)
def test_the_done_event_says_the_answer_is_the_inputs_length_or_the_models(
    client: TestClient, auth: dict[str, str], idle_card: None,
    monkeypatch: pytest.MonkeyPatch, source: dict[str, Any], rate: Any, frames: int,
    out_rate: int,
) -> None:
    monkeypatch.setenv("CRUCIBLE_FAKE_DENOISE_INPUT", json.dumps(source))
    events = run_job(
        client, auth, type="denoise", model=MODEL, params={"device": "cpu", "rate": rate}
    )
    done = terminal(events)
    assert done["event"] == "done", done
    assert done["data"]["frames"] == frames
    assert done["data"]["sample_rate"] == out_rate
    assert done["data"]["input"]["frames"] == source["frames"]
    assert done["data"]["input"]["sample_rate"] == source["sample_rate"]


@pytest.mark.parametrize(
    "stem, code",
    [
        ({"frames": 479999}, "denoise_length_changed"),
        ({"sample_rate": 44100}, "denoise_resampled"),
        ({"channels": 2}, "denoise_not_mono"),
    ],
)
def test_a_worker_answer_that_is_not_the_input_s_timeline_fails_the_job(
    client: TestClient, auth: dict[str, str], idle_card: None,
    monkeypatch: pytest.MonkeyPatch, stem: dict[str, Any], code: str,
) -> None:
    """N_out == N_in is checked in the job as well as in the worker."""
    monkeypatch.setenv(
        "CRUCIBLE_FAKE_DENOISE_INPUT",
        json.dumps({"sample_rate": 48000, "frames": 480000, "channels": 2}),
    )
    monkeypatch.setenv("CRUCIBLE_FAKE_RESEMBLE_STEM", json.dumps(stem))
    events = run_job(client, auth, type="denoise", model=MODEL, params={"device": "cpu"})
    failed = terminal(events)
    assert failed["event"] == "failed", failed
    assert failed["data"]["error"]["code"] == code


# ---- the queue: a cpu job beside a GPU job -----------------------------------------------


def test_the_job_type_says_which_jobs_take_nothing_from_the_card(
    client: TestClient,
) -> None:
    plugin = client.app.state.store.registry["denoise"]
    assert plugin.card_free(MODEL, {"device": "cpu"}) is True
    assert plugin.card_free(MODEL, {"device": "gpu"}) is False
    assert plugin.card_free(MODEL, {}) is False
    assert plugin.card_free("denoise-roformer", {"device": "cpu"}) is False
    assert plugin.card_free("no-such-model", {"device": "cpu"}) is False
    assert plugin.card_free(None, {"device": "cpu"}) is False
    assert plugin.card_free(MODEL, {"device": "auto"}) is False


def _weigh(**over: Any) -> sidelane.Weighed:
    lane = sidelane.OnTheLane("job-1", "tts", "some-voice", None)
    given: dict[str, Any] = dict(
        enabled=True, side_busy=False, job_type="denoise", model=MODEL, peak_bytes=None,
        allowance_bytes=None, on_lane=lane, free_bytes=lambda: 0,
        utilization=lambda: [100.0], pinned_pct=90.0,
    )
    given.update(over)
    return sidelane.weigh(**given)


def test_a_cpu_job_runs_beside_a_gpu_job_without_a_peak_free_memory_or_an_idle_gpu() -> None:
    # The card has nothing free, the GPU is pinned, nothing is measured, and the lane's
    # job is a voice that is still loading: a GPU job beside it would wait on every count.
    assert _weigh().fits is False
    weighed = _weigh(card_free=True)
    assert weighed.fits is True
    assert "CPU" in weighed.why


def test_a_cpu_job_still_waits_for_a_free_side_lane_and_a_busy_lane_is_the_only_reason_to_try() -> None:
    assert _weigh(card_free=True, side_busy=True).fits is False
    assert _weigh(card_free=True, enabled=False).fits is False
    assert _weigh(card_free=True, on_lane=None).fits is False  # the lane is free: take it


def test_a_cpu_denoise_on_the_lane_grows_nothing_on_the_card_for_a_gpu_job_beside_it() -> None:
    class Plugin:
        def card_free(self, model: str | None, params: dict[str, Any]) -> bool:
            return params.get("device") == "cpu"

    class Job:
        id, type, model = "job-9", "denoise", MODEL

        def __init__(self, params: dict[str, Any]) -> None:
            self.params = params

    class Store:
        registry = {"denoise": Plugin()}

        def __init__(self, job: Job) -> None:
            self.running = job

    on_cpu = sidelane.on_the_lane(Store(Job({"device": "cpu"})), None, None, KIND)
    assert on_cpu is not None and on_cpu.growth_bytes == 0
    on_gpu = sidelane.on_the_lane(Store(Job({"device": "gpu"})), type("R", (), {
        "warming": None, "is_resident": lambda self, *_: False})(), None, KIND)
    assert on_gpu is not None and on_gpu.growth_bytes is None


# ---- the env: the deepspeed stub -----------------------------------------------------------


def test_the_rvc_env_patches_deepspeed_for_resemble_enhance_and_pins_it_without_deps() -> None:
    from crucible import jobenv  # noqa: PLC0415

    patch_set = envpatches.patches_for("rvc")
    assert patch_set is not None
    assert [p.id for p in patch_set.patches] == ["resemble-deepspeed-stub"]
    for kind in ("cuda-linux", "mlx-darwin"):
        recipe = jobenv.recipe_for(jobenv.worker_env("rvc", kind))
        assert jobenv.recipe_pins(recipe)["resemble-enhance"] == "0.0.1"
        assert [line.split("==")[0] for line in jobenv.recipe_no_deps(recipe)] == [
            "resemble-enhance"
        ]
        # What resemble-enhance's own metadata pins and this env deliberately does not.
        assert "deepspeed" not in jobenv.recipe_pins(recipe)
        assert jobenv.recipe_pins(recipe)["numpy"].startswith("2.")


def test_the_stub_script_places_the_five_names_resemble_enhance_imports(tmp_path: Path) -> None:
    site = tmp_path / "env" / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    script = envpatches.RVC_SCRIPTS_DIR / "patch_resemble_deepspeed_stub.py"
    for expected in ("PATCHED", "ALREADY_PATCHED"):
        done = subprocess.run(
            [sys.executable, "-I", str(script), str(tmp_path / "env")],
            capture_output=True, text=True, check=True,
        )
        assert done.stdout.startswith(expected), done.stdout

    rows = envpatches.check_patches(
        tmp_path / "env", {"resemble-enhance": "0.0.1"}, patches=envpatches.RVC_PATCHES
    )
    assert [row["status"] for row in rows] == [envpatches.APPLIED]

    probe = (
        "import deepspeed\n"
        "from deepspeed import DeepSpeedConfig, init_distributed\n"
        "from deepspeed.accelerator import get_accelerator\n"
        "from deepspeed.runtime.engine import DeepSpeedEngine\n"
        "assert get_accelerator().communication_backend_name()\n"
        "init_distributed()\n"
        "try:\n"
        "    from deepspeed.runtime.utils import clip_grad_norm_\n"
        "    assert clip_grad_norm_\n"
        "except ModuleNotFoundError as exc:\n"
        "    assert exc.name == 'torch'\n"
    )
    ran = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(site)!r})\n" + probe],
        capture_output=True, text=True,
    )
    assert ran.returncode == 0, ran.stderr


def test_the_stub_refuses_to_overwrite_a_real_deepspeed(tmp_path: Path) -> None:
    site = tmp_path / "env" / "lib" / "python3.12" / "site-packages" / "deepspeed"
    site.mkdir(parents=True)
    (site / "__init__.py").write_text("__version__ = '0.12.4'\n", encoding="utf-8")
    script = envpatches.RVC_SCRIPTS_DIR / "patch_resemble_deepspeed_stub.py"
    done = subprocess.run(
        [sys.executable, "-I", str(script), str(tmp_path / "env")],
        capture_output=True, text=True,
    )
    assert done.returncode != 0
    assert "real deepspeed" in done.stderr
    assert (site / "__init__.py").read_text(encoding="utf-8") == "__version__ = '0.12.4'\n"


def test_a_cpu_job_runs_on_the_side_lane_while_a_separator_holds_the_lane(
    client: TestClient, auth: dict[str, str], idle_card: None, worker: Path,
    monkeypatch: pytest.MonkeyPatch, home: Path,
) -> None:
    """The case the owner needs: a GPU job holds the lane and the cpu job does not wait
    for it, and weighs no card to run beside it."""
    import time  # noqa: PLC0415

    from .conftest import parse_sse  # noqa: PLC0415

    separator = load_denoise_manifest("denoise-roformer")
    root = denoise_job.denoise_models_dir_for(home)
    (root / separator.model_filename).write_bytes(b"not a checkpoint")
    (root / separator.config_filename).write_bytes(b"not a config")
    monkeypatch.setattr(denoise_job, "WORKER_SCRIPT", FAKE_WORKER)
    monkeypatch.setenv("CRUCIBLE_FAKE_DENOISE_SLOW_S", "4")

    held = submit(client, auth, model="denoise-roformer", params={})
    assert held.status_code == 202, held.json()
    job_id = held.json()["job_id"]
    deadline = time.monotonic() + 20
    while client.get(f"/v1/jobs/{job_id}", headers=auth).json()["status"] != "running":
        assert time.monotonic() < deadline, "the separator never started"
        time.sleep(0.05)

    beside = _submit(client, auth, device="cpu")
    assert beside.status_code == 202, beside.json()
    assert beside.json().get("queued") is not True, beside.json()
    url = f"/v1/jobs/{beside.json()['job_id']}/events"
    with client.stream("GET", url, headers=auth) as stream:
        events = parse_sse(line for line in stream.iter_lines())
    assert terminal(events)["event"] == "done", terminal(events)
    notes = [e["data"].get("message", "") for e in events if e["event"] == "note"]
    assert any("runs beside the job on the lane" in note for note in notes), notes
    # It ran while the separator still held the lane, and left the card as it found it.
    assert client.get(f"/v1/jobs/{job_id}", headers=auth).json()["status"] == "running"
    assert [row["device"] for row in _log(worker) if row["op"] == "load"] == ["cpu"]

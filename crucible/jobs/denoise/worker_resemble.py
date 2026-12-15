from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import workerio

sys.path.pop(0)
workerio.claim_stdout()

import threading
import time

from workerio import cap_memory, memory_line, send

stemaudio = workerio.load_sibling("stemaudio", __file__)
resemble = workerio.load_sibling("resemble", __file__)

# Resemble Enhance's denoiser stage only (CRU-79). `enhance()`, its generative stage, is
# never imported or called here: it distorted the owner's voice.
_STATE: dict = {"device": None, "run_dir": None, "model_filename": None}

HEARTBEAT_SECONDS = 30.0

# The checkpoint's layout the library reads from a run directory:
#   <run_dir>/hparams.yaml and <run_dir>/ds/G/default/mp_rank_00_model_states.pt
CHECKPOINT_REL = os.path.join("ds", "G", "default", "mp_rank_00_model_states.pt")
HPARAMS_REL = "hparams.yaml"
RUN_DIR_NAME = ".crucible-resemble-run"

MAX_CPU_THREADS = 8


class _Heartbeat:
    def __init__(self, began: float) -> None:
        self._began = began
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "_Heartbeat":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.wait(HEARTBEAT_SECONDS):
            send(
                "progress",
                stage="denoising",
                processed=0,
                total=1,
                elapsed_s=round(time.perf_counter() - self._began, 1),
            )


def require(request: dict, key: str, kind):
    return workerio.require(request, key, kind, "denoise", "every key is required")


def _link(source: str, target: str) -> None:
    """`target` as the same bytes as `source` without a second 713 MB copy where the
    file system allows it: a symlink, else a hard link, else a copy."""
    if os.path.lexists(target):
        os.remove(target)
    try:
        os.symlink(source, target)
        return
    except OSError:
        pass
    try:
        os.link(source, target)
        return
    except OSError:
        pass
    import shutil

    shutil.copyfile(source, target)


def lay_run_dir(model_file_dir: str, model_filename: str, config_filename: str) -> str:
    """The directory the library loads from, laid over the files Crucible pulled (flat,
    sha256-pinned in the manifest), so the library never downloads anything."""
    run_dir = os.path.join(model_file_dir, RUN_DIR_NAME, "enhancer_stage2")
    os.makedirs(os.path.join(run_dir, os.path.dirname(CHECKPOINT_REL)), exist_ok=True)
    _link(os.path.join(model_file_dir, config_filename), os.path.join(run_dir, HPARAMS_REL))
    _link(
        os.path.join(model_file_dir, model_filename),
        os.path.join(run_dir, CHECKPOINT_REL),
    )
    return run_dir


def torch_device(torch, device: str) -> str:
    """`device` ("cuda", "mps" or "cpu") if this process can run on it, else a refusal:
    a job that asked for the GPU never quietly runs on the CPU."""
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "the job asked for the GPU (CUDA) and this process sees no CUDA device; "
                "it does not fall back to the CPU. Send device 'cpu' to run there"
            )
        return "cuda"
    if device == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError(
                "the job asked for the GPU (MPS) and this process has no MPS device; "
                "it does not fall back to the CPU. Send device 'cpu' to run there"
            )
        return "mps"
    raise RuntimeError(f"device must be 'cuda', 'mps' or 'cpu', got {device!r}")


def load(request: dict) -> None:
    model_file_dir = require(request, "model_file_dir", str)
    model_filename = require(request, "model_filename", str)
    config_filename = require(request, "config_filename", str)
    device = require(request, "device", str)
    if "memory_cap_bytes" not in request:
        raise KeyError(
            "the denoise request has no 'memory_cap_bytes'; it is required, and "
            "null where there is no CUDA cap"
        )
    memory_cap_bytes = request["memory_cap_bytes"]

    started = time.perf_counter()
    import torch

    if device == "cpu":
        torch.set_num_threads(max(1, min(MAX_CPU_THREADS, os.cpu_count() or 1)))
    device = torch_device(torch, device)
    fraction = cap_memory(torch, memory_cap_bytes) if device == "cuda" else None

    try:
        from resemble_enhance.enhancer.inference import load_enhancer
    except ImportError as exc:
        raise RuntimeError(
            f"the rvc env in {sys.executable} cannot import resemble_enhance "
            f"({exc}). Build it with `crucible install rvc`."
        ) from None

    run_dir = lay_run_dir(model_file_dir, model_filename, config_filename)
    from pathlib import Path

    # Loads the checkpoint now (the library caches it), so the first job pays no load.
    load_enhancer(Path(run_dir), device)

    seconds = time.perf_counter() - started
    memory_line(torch, "after load")
    _STATE.update(device=device, run_dir=run_dir, model_filename=model_filename)
    send(
        "ready",
        seconds=seconds,
        device=device,
        memory_cap_bytes=memory_cap_bytes,
        memory_fraction=fraction,
        alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    )
    send("done")


def _no_offset(chunk1, chunk2, sr=44100):
    """Resemble's merge places every chunk after the first at `start -= compute_offset(...)`,
    a circular mel cross-correlation over the 1 s overlap. The chunks are cut from one
    timeline, so the true offset is always 0; on a quiet or noisy overlap the argmax lands
    anywhere in +/-0.5 s and shifts a whole 29 s chunk out of sync (ContentStudio measured
    45 such stretches in a 2 h 51 m track, 2026-12-13). Zero it."""
    return 0


def zero_merge_offsets() -> None:
    import resemble_enhance.inference as resemble_inference

    resemble_inference.compute_offset = _no_offset


def _denoiser():
    """The model as `resemble.denoise_samples` calls it: numpy in, numpy out."""
    import torch
    from pathlib import Path

    from resemble_enhance.enhancer.inference import denoise

    zero_merge_offsets()

    device = _STATE["device"]
    run_dir = Path(_STATE["run_dir"])

    def run(mono, rate):
        cleaned, cleaned_rate = denoise(torch.from_numpy(mono), rate, device, run_dir=run_dir)
        return cleaned.cpu().numpy(), cleaned_rate

    return run


def _resampler():
    import soxr

    def run(samples, from_rate, to_rate):
        return soxr.resample(samples, from_rate, to_rate, stemaudio.RESAMPLE_QUALITY)

    return run


def denoise_op(request: dict) -> None:
    if _STATE["run_dir"] is None:
        raise RuntimeError(
            "a denoise request arrived before a load request; the session's first "
            "exchange loads the model"
        )
    source = require(request, "input", str)
    output_dir = require(request, "output_dir", str)
    work_dir = require(request, "work_dir", str)
    rate = require(request, "rate", (str, int))
    ffmpeg = require(request, "ffmpeg", str)
    ffprobe = require(request, "ffprobe", str)
    suffix = require(request, "name_suffix", str)

    for directory in (work_dir, output_dir):
        os.makedirs(directory, exist_ok=True)
        if os.listdir(directory):
            raise RuntimeError(f"{directory} is not empty; this worker starts in an empty one")

    plan = stemaudio.read_input(ffmpeg, ffprobe, source, work_dir)
    send(
        "ready",
        sample_rate=plan["sample_rate"],
        frames=plan["frames"],
        seconds=round(plan["frames"] / float(plan["sample_rate"]), 3),
        channels=plan["channels"],
        codec=plan["codec"],
        container=plan["container"],
        decoded=plan["decoded"],
    )

    send("progress", stage="denoising", processed=0, total=1)
    began = time.perf_counter()
    try:
        with _Heartbeat(began):
            answer = resemble.denoise_samples(
                plan["samples"], plan["sample_rate"], rate, _denoiser(), _resampler()
            )
    except Exception as exc:
        raise RuntimeError(
            f"resemble-denoise failed on {os.path.basename(source)}: "
            f"{type(exc).__name__}: {exc}"
        ) from None
    denoise_seconds = time.perf_counter() - began

    base = os.path.splitext(os.path.basename(source))[0]
    name = f"{base}{suffix}.flac"
    final = os.path.join(output_dir, name)
    workerio.write_audio(final, answer["samples"], answer["sample_rate"], "flac")
    import soundfile

    written = soundfile.info(final)
    stem = {
        "name": name,
        "sample_rate": int(written.samplerate),
        "frames": int(written.frames),
        "channels": int(written.channels),
        "bytes": os.path.getsize(final),
        "model_rate": answer["model_rate"],
        "model_frames": answer["model_frames"],
    }
    import torch

    memory_line(torch, os.path.basename(source))
    send(
        "result",
        stems=[stem],
        denoise_seconds=round(denoise_seconds, 2),
        peak=round(answer["peak"], 6),
        downmixed=answer["downmixed"],
        device=_STATE["device"],
    )
    send("done")


OPS = {"load": load, "denoise": denoise_op}


def main() -> int:
    return workerio.serve("denoise", OPS)


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import json
import os
import sys
import time

ENGINE_KEYS = ("KMP_DUPLICATE_LIB_OK", "OMP_NUM_THREADS", "PYTHONUNBUFFERED")

DEFAULT_INPUT = {
    "sample_rate": 44100, "frames": 441000, "channels": 2,
    "codec": "pcm_s16le", "container": "wav",
}
MARKER = b"[a stem written by the fake denoise worker]\n"


def send(results, message_type: str, **fields: object) -> None:
    results.write(json.dumps({"type": message_type, **fields}) + "\n")
    results.flush()


def _env_json(name: str, default):
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else json.loads(raw)


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    return None if raw is None or raw == "" else int(raw)


def _record(line: str) -> None:
    transcript = os.environ.get("CRUCIBLE_FAKE_DENOISE_TRANSCRIPT")
    if not transcript:
        return
    with open(transcript, "a", encoding="utf-8") as handle:
        handle.write(line if line.endswith("\n") else line + "\n")
        handle.write(
            json.dumps({key: os.environ.get(key) for key in ENGINE_KEYS}) + "\n"
        )


def do_load(results, request: dict) -> int:
    if "device" in request:
        # The resemble worker's load: its own keys, a record of what it was told.
        for key in ("config_filename", "device"):
            if not isinstance(request.get(key), str):
                send(results, "failed", message=f"the load request has no {key!r}")
                return 1
        _resemble_log(op="load", device=request["device"], cap=request.get("memory_cap_bytes"))
    if os.environ.get("CRUCIBLE_FAKE_DENOISE_LOAD_FAIL") == "1":
        send(
            results,
            "failed",
            message=(
                f"audio-separator could not load {request['model_filename']} from "
                f"{request['model_file_dir']}: RuntimeError: told to fail"
            ),
        )
        return 1
    send(results, "ready", seconds=1.5)
    send(results, "done")
    return 0


def do_separate(results, request: dict) -> int:
    for key in ("ffmpeg", "ffprobe", "work_dir", "separator_format"):
        if not isinstance(request.get(key), str):
            send(results, "failed", message=f"the separate request has no {key!r}")
            return 1
    if not isinstance(request.get("hop_s"), float):
        send(results, "failed", message="the separate request's 'hop_s' must be float")
        return 1
    source = {**DEFAULT_INPUT, **_env_json("CRUCIBLE_FAKE_DENOISE_INPUT", {})}
    separator_rate = request["sample_rate"]
    # What the real worker's stemaudio.prepare does to the input, said the same way: a
    # WAV or FLAC at the separator's rate goes as sent, anything else is decoded, and
    # another rate is resampled (soxr rounds the length to the nearest frame).
    native = source["container"] in ("wav", "flac")
    resampled = source["sample_rate"] != separator_rate
    separator_frames = (
        round(source["frames"] * separator_rate / source["sample_rate"])
        if resampled
        else source["frames"]
    )
    send(
        results,
        "ready",
        sample_rate=source["sample_rate"],
        frames=source["frames"],
        seconds=round(source["frames"] / source["sample_rate"], 3),
        channels=source["channels"],
        codec=source["codec"],
        container=source["container"],
        decoded=resampled or not native,
        resampled=resampled,
        separator_rate=separator_rate,
        separator_frames=separator_frames,
    )

    send(results, "progress", stage="separating", processed=0, total=1)

    slow = os.environ.get("CRUCIBLE_FAKE_DENOISE_SLOW_S")
    if slow:
        time.sleep(float(slow))

    base = os.path.splitext(os.path.basename(request["input"]))[0]
    extension = request["output_format"]
    default_stems = [
        {"name": f"{base}_(Dry)_denoise_mel_band_roformer.{extension}"},
        {"name": f"{base}_(Other)_denoise_mel_band_roformer.{extension}"},
    ]
    wanted = _env_json("CRUCIBLE_FAKE_DENOISE_STEMS", default_stems)
    for stem in wanted:
        stem["name"] = stem["name"].replace("{base}", base).replace("{ext}", extension)

    output_dir = request["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    stems = []
    for stem in wanted:
        produced = os.path.join(output_dir, stem["name"])
        with open(produced, "wb") as handle:
            handle.write(MARKER + stem["name"].encode("utf-8"))
        stems.append(
            {
                "name": stem["name"],
                "sample_rate": stem.get("sample_rate", source["sample_rate"]),
                "frames": stem.get("frames", source["frames"]),
                "channels": stem.get("channels", source["channels"]),
                "bytes": os.path.getsize(produced),
                "separated_rate": stem.get("separated_rate", separator_rate),
                "separated_frames": stem.get("separated_frames", separator_frames),
            }
        )

    junk = os.environ.get("CRUCIBLE_FAKE_DENOISE_JUNK_LINE")
    if junk:
        results.write(junk + "\n")
        results.flush()

    send(
        results,
        "result",
        stems=stems,
        silent_stems=_env_json("CRUCIBLE_FAKE_DENOISE_SILENT_STEMS", []),
        separate_seconds=8.25,
        window_s=float(os.environ.get("CRUCIBLE_FAKE_DENOISE_WINDOW_S") or 11.0),
    )

    if os.environ.get("CRUCIBLE_FAKE_DENOISE_NO_DONE") == "1":
        raise SystemExit(0)
    send(results, "done")
    return 0


def _resemble_log(**fields: object) -> None:
    path = os.environ.get("CRUCIBLE_FAKE_RESEMBLE_LOG")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({**fields, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")})
            + "\n"
        )


def do_denoise(results, request: dict) -> int:
    """resemble-denoise: one mono FLAC at the rate the job asked for."""
    source = {**DEFAULT_INPUT, **_env_json("CRUCIBLE_FAKE_DENOISE_INPUT", {})}
    rate = request["rate"]
    _resemble_log(op="denoise", rate=rate)
    send(
        results,
        "ready",
        sample_rate=source["sample_rate"],
        frames=source["frames"],
        seconds=round(source["frames"] / source["sample_rate"], 3),
        channels=source["channels"],
        codec=source["codec"],
        container=source["container"],
        decoded=source["container"] not in ("wav", "flac"),
    )
    send(results, "progress", stage="denoising", processed=0, total=1)
    base = os.path.splitext(os.path.basename(request["input"]))[0]
    name = f"{base}{request['name_suffix']}.flac"
    out_rate = source["sample_rate"] if rate == "input" else rate
    model_frames = round(source["frames"] * 44100 / source["sample_rate"])
    frames = source["frames"] if rate == "input" else model_frames
    stem = {
        "name": name,
        "sample_rate": out_rate,
        "frames": frames,
        "channels": 1,
        "model_rate": 44100,
        "model_frames": model_frames,
        **_env_json("CRUCIBLE_FAKE_RESEMBLE_STEM", {}),
    }
    os.makedirs(request["output_dir"], exist_ok=True)
    produced = os.path.join(request["output_dir"], name)
    with open(produced, "wb") as handle:
        handle.write(MARKER + name.encode("utf-8"))
    stem["bytes"] = os.path.getsize(produced)
    send(
        results,
        "result",
        stems=[stem],
        denoise_seconds=1.25,
        peak=0.5,
        downmixed=source["channels"] > 1,
        device="cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else "cuda",
    )
    send(results, "done")
    return 0


OPS = {
    "load": do_load,
    "separate": do_separate,
    "denoise": do_denoise,
}


def main() -> int:
    results_fd = os.dup(1)
    os.dup2(2, 1)
    results = os.fdopen(results_fd, "w", encoding="utf-8", buffering=1)

    exit_code = _env_int("CRUCIBLE_FAKE_DENOISE_EXIT_CODE")
    if exit_code is not None:
        sys.stderr.write("fake denoise worker: told to exit before saying anything\n")
        return exit_code

    for line in sys.stdin:
        if not line.strip():
            continue
        _record(line)
        if os.environ.get("CRUCIBLE_FAKE_DENOISE_SILENT") == "1":
            while True:
                time.sleep(0.05)
        request = json.loads(line)
        handler = OPS.get(request.get("op"))
        if handler is None:
            send(
                results,
                "failed",
                message=f"the denoise request's op is {request.get('op')!r}",
            )
            return 1
        code = handler(results, request)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())

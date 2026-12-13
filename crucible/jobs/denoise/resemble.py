"""What surrounds Resemble Enhance's denoiser: the input made mono, the denoiser's 44.1 kHz
answer put back on the input's own timeline, and the check that it is exactly as long.

The denoiser (`resemble_enhance.enhancer.inference.denoise`) takes one mono stream at any
rate, resamples it to 44100 Hz inside, and answers at 44100 Hz. A caller that slices the
answer at the input's sample offsets needs the same frame count back, so with `rate:
"input"` the answer is resampled to the input's rate and fitted to exactly the input's
frames (the same fit stemaudio.finish gives a separator's stem). `rate: 44100` keeps the
model's own rate and frame count.

Runs inside the denoise worker (the rvc env: numpy, soundfile, soxr); a sibling of
worker_resemble.py, loaded through workerio.load_sibling. The model, and the resampler,
are passed in, so the length rule is exercised with a stand-in denoiser (the real model is
a 713 MB checkpoint).
"""

from __future__ import annotations

import stemaudio

MODEL_RATE = 44100

# The job's `rate` value that keeps the input's own rate and exact frame count.
INPUT_RATE = "input"


def to_mono(samples):
    """`(frames, channels)` float samples as one channel: the mean of the channels, which
    is the identity for a mono input. The model works in mono."""
    import numpy

    if samples.ndim == 1:
        return samples.astype("float32", copy=False)
    if samples.shape[1] == 1:
        return samples[:, 0].astype("float32", copy=False)
    return numpy.mean(samples, axis=1, dtype="float32")


def output_rate_of(rate, input_rate: int) -> int:
    """The rate the answer is written at: the input's own, or the one the job named."""
    if rate == INPUT_RATE:
        return int(input_rate)
    if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
        raise RuntimeError(
            f"rate must be {INPUT_RATE!r} or a sample rate in Hz, got {rate!r}"
        )
    return int(rate)


def denoise_samples(samples, input_rate: int, rate, denoise, resample) -> dict:
    """The denoised answer for `samples` (frames, channels) at `input_rate`.

    `denoise(mono, rate) -> (cleaned, cleaned_rate)` is the model (1-D float arrays);
    `resample(array, from_rate, to_rate) -> array` is the resampler. With `rate` "input"
    the answer has exactly the input's frames at the input's rate (refused otherwise);
    with a Hz value it has the model's frames resampled to that rate, which is the model's
    own length when that is its 44100 Hz."""
    import numpy

    mono = to_mono(samples)
    frames = int(mono.shape[0])
    cleaned, cleaned_rate = denoise(mono, int(input_rate))
    cleaned = numpy.asarray(cleaned, dtype="float32")
    if cleaned.ndim != 1:
        raise RuntimeError(
            f"the denoiser answered {cleaned.ndim}-D audio; it answers one mono stream"
        )
    cleaned_rate = int(cleaned_rate)
    model_frames = int(cleaned.shape[0])
    out_rate = output_rate_of(rate, input_rate)
    if cleaned_rate != out_rate:
        cleaned = numpy.asarray(resample(cleaned, cleaned_rate, out_rate), dtype="float32")
    if rate == INPUT_RATE:
        cleaned = stemaudio.fit(cleaned, frames)
        if int(cleaned.shape[0]) != frames:
            raise RuntimeError(
                f"the denoised audio is {cleaned.shape[0]} frames and the input was "
                f"{frames}; with rate 'input' they must be equal"
            )
    peak = float(numpy.max(numpy.abs(cleaned))) if cleaned.size else 0.0
    # The model can overshoot full scale by a hair; a PCM encode would wrap it.
    cleaned = numpy.clip(cleaned, -1.0, 1.0)
    return {
        "samples": cleaned,
        "sample_rate": out_rate,
        "frames": int(cleaned.shape[0]),
        "model_rate": cleaned_rate,
        "model_frames": model_frames,
        "peak": peak,
        "downmixed": int(samples.shape[1]) > 1 if samples.ndim == 2 else False,
    }

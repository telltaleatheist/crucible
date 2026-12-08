"""Decode Fish Audio Drama 3's codec in small windows on the GPU (sglang-omni 0.2.0, CRU-57).

A non-streaming request decodes its whole clip in one call: about 5 MB of fp32
activations per frame, so ~10 GiB at the 2048-frame cap, and the vocoder stage refuses
to start beside Drama 3 on the PC's 3090 Ti (CRU-55). Upstream's streaming windows
re-decode the codes with 32 frames of overlap, which is not exact: the quantizer's
post_module is an 8-layer window-limited transformer whose reach is far longer than
that (12-16 dB SNR against a whole-clip decode, measured).

The patch splits the decode where it is cheap to be exact:
- the codebooks and the post_module run over the whole clip (a few KB per frame);
- the causal conv part (quantizer.upsample and the decoder, ~10.6 frames of receptive
  field, nearly all the activation memory) runs in windows of decode_window_frames
  new frames after decode_window_context_frames (default 16) of left context, whose
  output is dropped. The output matches a whole-clip decode to float rounding
  (119.6 dB SNR in fp32, measured).
The conv window has one fixed length, so it is captured as one CUDA graph when
window_cuda_graphs is on (right padding is harmless: every layer is causal).

With --vocoder.factory.decode_window_latents_device cpu the codebooks and post_module
(456 MiB of fp32, cheap per frame) stay on the host in fp32 and only the conv half
(286 MiB) goes to the card; that is what fits beside a bf16 fused fine-tune.

The windowed decoder serves both non-streaming requests (one request per decode) and
the streaming windows. It is off unless --vocoder.factory.decode_window_frames is
set, and only on an accelerator.

  models/fishaudio_drama3/stages.py   WindowedCodecDecoder, create_vocoder_executor

Usage: <env python> patch_sglang_omni_drama3_windowed_vocoder.py <env prefix>

Builds on the decode-only-vocoder patch (refuses NEEDS_DECODE_ONLY without it).
Idempotent by marker; pinned to sglang-omni 0.2.0. A .orig snapshot is kept (only
if none exists yet, so the stock file survives a second patch of the same file).
"""

import glob
import os
import re
import shutil
import sys

PACKAGE_REL = "sglang_omni/models/fishaudio_drama3"
VERSION_REL = "sglang_omni/__init__.py"
EXPECTED_VERSION = "0.2.0"
TARGET = "stages.py"

TAG = (
    "# PATCH (crucible drama3-windowed-vocoder v1, "
    "envs/tts/patches/patch_sglang_omni_drama3_windowed_vocoder.py)"
)

DECODE_ONLY_TAG = "# PATCH (crucible drama3-decode-only-vocoder v1, "

DECODER_CLASS = '''\
''' + TAG + '''
class WindowedCodecDecoder:
    """Codes [B, codebooks, T] to audio [B, 1, T * frame_length] in a small, fixed
    activation footprint: the codebooks and the post_module transformer over the whole
    clip, then the causal conv part (quantizer.upsample and the decoder) in windows of
    window_frames new frames after context_frames of left context (CRU-57)."""

    def __init__(
        self,
        codec,
        *,
        channels_last: ChannelsLastDecoder | None,
        num_codebooks: int,
        window_frames: int,
        context_frames: int,
        device: torch.device,
        cuda_graph: bool,
        latent_device: torch.device | None = None,
    ) -> None:
        if window_frames < 1 or context_frames < 0:
            raise ValueError(
                f"decode_window_frames must be >= 1 and decode_window_context_frames "
                f">= 0; got {window_frames} and {context_frames}"
            )
        else:
            pass
        self.codec = codec
        self.channels_last = channels_last
        self.window_frames = window_frames
        self.context_frames = context_frames
        self.frame_length = int(codec.frame_length)
        self.device = device
        self.latent_device = device if latent_device is None else latent_device
        self.conv_dtype = next(codec.quantizer.upsample.parameters()).dtype
        if self.latent_device.type == "cpu":
            # The host half stays fp32 whatever the conv dtype.
            for module in (
                codec.quantizer.semantic_quantizer,
                codec.quantizer.quantizer,
                codec.quantizer.post_module,
            ):
                module.to(device=self.latent_device, dtype=torch.float32)
        else:
            pass
        self.graph = None
        with torch.no_grad():
            probe = self.latents(
                torch.zeros((1, num_codebooks, 1), dtype=torch.long, device=device)
            )
        self.latent_channels = int(probe.shape[1])
        self.latent_dtype = probe.dtype
        if cuda_graph:
            self.capture()
        else:
            pass

    def latents(self, indices: torch.Tensor) -> torch.Tensor:
        quantizer = self.codec.quantizer
        indices = indices.to(self.latent_device, copy=True)
        indices[:, 0] = torch.clamp(
            indices[:, 0], max=quantizer.semantic_quantizer.codebook_size - 1
        )
        indices[:, 1:] = torch.clamp(
            indices[:, 1:], max=quantizer.quantizer.codebook_size - 1
        )
        z_q = (
            quantizer.semantic_quantizer.from_codes(indices[:, :1])[0]
            + quantizer.quantizer.from_codes(indices[:, 1:])[0]
        )
        return quantizer.post_module(z_q).to(device=self.device, dtype=self.conv_dtype)

    def convs(self, latent: torch.Tensor) -> torch.Tensor:
        upsampled = self.codec.quantizer.upsample(latent)
        if self.channels_last is None:
            return self.codec.decoder(upsampled)
        else:
            hidden_states = upsampled.transpose(1, 2).contiguous()
            hidden_states = self.channels_last.apply_sequence(
                self.codec.decoder.model, hidden_states
            )
            return hidden_states.transpose(1, 2)

    def capture(self) -> None:
        length = self.window_frames + self.context_frames
        self.static_latent = torch.zeros(
            (1, self.latent_channels, length),
            dtype=self.latent_dtype,
            device=self.device,
        )
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.no_grad(), torch.cuda.stream(side_stream):
            for _ in range(2):
                self.convs(self.static_latent)
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)
        # The warmup's blocks go back to the card; the graph gets its own pool.
        torch.cuda.empty_cache()
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            self.static_audio = self.convs(self.static_latent)
        self.graph = graph
        torch.cuda.synchronize(self.device)

    def window(self, latent: torch.Tensor) -> torch.Tensor:
        if self.graph is None:
            return self.convs(latent)
        else:
            frame_count = int(latent.shape[-1])
            self.static_latent[..., :frame_count].copy_(latent)
            self.static_latent[..., frame_count:].zero_()
            self.graph.replay()
            return self.static_audio[..., : frame_count * self.frame_length]

    def __call__(self, indices: torch.Tensor) -> torch.Tensor:
        batch_size, _, frame_count = indices.shape
        frame_length = self.frame_length
        audio = torch.empty(
            (batch_size, 1, frame_count * frame_length),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            for row in range(batch_size):
                latent = self.latents(indices[row : row + 1].to(self.device))
                for start in range(0, frame_count, self.window_frames):
                    end = min(frame_count, start + self.window_frames)
                    context_start = max(0, start - self.context_frames)
                    window_audio = self.window(latent[..., context_start:end])
                    audio[row, :, start * frame_length : end * frame_length] = (
                        window_audio[0, :, (start - context_start) * frame_length :]
                    )
        return audio

    def check_fits(
        self,
        *,
        num_codebooks: int,
        total_gpu_memory_fraction: float | None,
        max_new_tokens: int,
    ) -> None:
        """Decode one request of max_new_tokens frames and refuse to start if the
        codec, its graph and that decode do not fit the vocoder's share."""
        device = self.device
        torch.cuda.empty_cache()
        allocated_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        self(
            torch.zeros(
                (1, num_codebooks, max_new_tokens), dtype=torch.long, device=device
            )
        )
        # The stage may share its process with the engine (--vocoder.process
        # pipeline), so count only the codec's tensors and this decode's rise.
        codec_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self.codec.parameters(), *self.codec.buffers())
            if tensor.device.type == device.type
        ) + sum(
            tensor.numel() * tensor.element_size()
            for tensor in (
                () if self.channels_last is None
                else self.channels_last.conv_weights.values()
            )
        )
        peak_bytes = codec_bytes + (
            torch.cuda.max_memory_allocated(device) - allocated_bytes
        )
        allocated_bytes = codec_bytes
        # The probe's blocks stay reserved: the engine sizes its KV cache from what the
        # card holds when it loads, so the vocoder's steady peak must already be there.
        reserved_bytes = torch.cuda.memory_reserved(device)
        device_bytes = torch.cuda.get_device_properties(device).total_memory
        share_bytes = (
            device_bytes
            if total_gpu_memory_fraction is None
            else int(total_gpu_memory_fraction * device_bytes)
        )
        if peak_bytes > share_bytes:
            raise ValueError(
                f"the windowed vocoder peaks at {peak_bytes / 2**30:.2f} GiB decoding "
                f"{max_new_tokens} frames, over its GPU memory share of "
                f"{share_bytes / 2**30:.2f} GiB; raise --vocoder.gpu_memory_fraction "
                f"or lower --vocoder.factory.decode_window_frames"
            )
        else:
            pass
        logger.info(
            f"Drama 3 vocoder: windowed decode, {self.window_frames} frames per window "
            f"after {self.context_frames} of context, CUDA graph "
            f"{self.graph is not None}; {allocated_bytes / 2**30:.2f} GiB held, peak "
            f"{peak_bytes / 2**30:.2f} GiB for {max_new_tokens} frames, "
            f"{reserved_bytes / 2**30:.2f} GiB reserved after"
        )


'''

EDITS = (
    (
        "def create_vocoder_executor(\n",
        DECODER_CLASS + "def create_vocoder_executor(\n",
    ),
    (
        "    total_gpu_memory_fraction: float | None = None,\n"
        ") -> Drama3VocoderScheduler:\n",
        "    total_gpu_memory_fraction: float | None = None,\n"
        "    decode_window_frames: int | None = None,\n"
        "    decode_window_context_frames: int = 16,\n"
        "    decode_window_latents_device: str | None = None,\n"
        ") -> Drama3VocoderScheduler:\n",
    ),
    (
        # The decode-only patch's move to the stage's device (it must be applied first).
        "    codec.fold_weight_norm()\n"
        "    codec.to(torch_device)\n",
        "    codec.fold_weight_norm()\n"
        "    " + TAG + "\n"
        "    # The codebooks and post_module may stay on the host (fp32): only the conv\n"
        "    # half goes to the card, so its weights never pass through it.\n"
        "    latent_device = (\n"
        "        torch.device(decode_window_latents_device)\n"
        "        if decode_window_frames is not None\n"
        "        and decode_window_latents_device is not None\n"
        "        else torch_device\n"
        "    )\n"
        "    if latent_device != torch_device:\n"
        "        codec.quantizer.upsample.to(torch_device)\n"
        "        codec.decoder.to(torch_device)\n"
        "    else:\n"
        "        codec.to(torch_device)\n",
    ),
    (
        "    if window_cuda_graphs:\n"
        "        decode_window: WindowDecoder = WindowGraphDecoder(\n",
        "    " + TAG + "\n"
        "    if decode_window_frames is not None and torch_device.type != \"cpu\":\n"
        "        decode_window = WindowedCodecDecoder(\n"
        "            codec,\n"
        "            channels_last=(\n"
        "                decode if isinstance(decode, ChannelsLastDecoder) else None\n"
        "            ),\n"
        "            num_codebooks=num_codebooks,\n"
        "            window_frames=int(decode_window_frames),\n"
        "            context_frames=int(decode_window_context_frames),\n"
        "            device=torch_device,\n"
        "            cuda_graph=window_cuda_graphs,\n"
        "            latent_device=latent_device,\n"
        "        )\n"
        "    elif window_cuda_graphs:\n"
        "        decode_window: WindowDecoder = WindowGraphDecoder(\n",
    ),
    (
        "    if torch_device.type == \"cpu\":\n"
        "        max_padded_frames_per_decode = None\n"
        "    else:\n",
        "    if torch_device.type == \"cpu\":\n"
        "        max_padded_frames_per_decode = None\n"
        "    elif isinstance(decode_window, WindowedCodecDecoder):\n"
        "        decode_window.check_fits(\n"
        "            num_codebooks=num_codebooks,\n"
        "            total_gpu_memory_fraction=total_gpu_memory_fraction,\n"
        "            max_new_tokens=max_new_tokens,\n"
        "        )\n"
        "        # 0: every non-streaming request decodes on its own, unpadded.\n"
        "        max_padded_frames_per_decode = 0\n"
        "    else:\n",
    ),
)


def package_dir(prefix: str) -> str:
    hits = sorted(
        {
            os.path.realpath(p)
            for p in glob.glob(
                f"{prefix}/lib/python*/site-packages/{PACKAGE_REL}/{TARGET}"
            )
        }
    )
    if not hits:
        raise SystemExit(
            f"NOT_FOUND: no {PACKAGE_REL}/{TARGET} under "
            f"{prefix}/lib/python*/site-packages"
        )
    if len(hits) > 1:
        raise SystemExit(
            f"AMBIGUOUS: {len(hits)} distinct site-packages trees under {prefix}: {hits}"
        )
    return os.path.dirname(hits[0])


def read(path: str) -> str:
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read()


def fail(code: str, message: str) -> None:
    print(f"{code}: {message}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    prefix = (sys.argv[1] if len(sys.argv) > 1 else "").rstrip("/")
    if not prefix:
        raise SystemExit(
            "usage: patch_sglang_omni_drama3_windowed_vocoder.py <env-prefix>"
        )
    package = package_dir(prefix)
    path = os.path.join(package, TARGET)
    live = read(path)
    if TAG in live:
        print("ALREADY_PATCHED " + path)
        return
    version_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(package))), VERSION_REL
    )
    found = re.search(r'__version__\s*=\s*"([^"]+)"', read(version_path))
    version = found.group(1) if found else None
    if version != EXPECTED_VERSION:
        fail(
            "VERSION_MISMATCH",
            f"this patch was derived against sglang-omni {EXPECTED_VERSION} and "
            f"{version_path} says {version!r}; re-derive it",
        )
    if DECODE_ONLY_TAG not in live:
        fail(
            "NEEDS_DECODE_ONLY",
            f"{path} lacks the drama3-decode-only-vocoder patch, which this one builds "
            f"on; apply patch_sglang_omni_drama3_decode_only_vocoder.py first",
        )
    patched = live
    for old, new in EDITS:
        if patched.count(old) != 1:
            fail(
                "ANCHOR_NOT_FOUND",
                f"expected exactly one {old.strip()[:80]!r} in {path}, "
                f"found {patched.count(old)}",
            )
        patched = patched.replace(old, new)
    if not os.path.exists(path + ".orig"):
        shutil.copy2(path, path + ".orig")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(patched)
    print("PATCHED " + path)


if __name__ == "__main__":
    main()

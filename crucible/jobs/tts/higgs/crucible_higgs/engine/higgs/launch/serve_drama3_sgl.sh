#!/bin/bash
# Serve Fish Audio Drama 3 from sglang-omni 0.2.0 on a 24 GB CUDA card (the PC's RTX 3090
# Ti), as Crucible's Drama 3 `sglang` backend (CRU-56). Configured entirely through the
# environment; narrator's drama3/sgl_served.py exports every variable and runs this in
# the worker's own process group, so a SIGTERM to the narrator reaches the server.
#
# PROVENANCE: E:\claude-files\keep\crucible\cru57\serve_drama3_pc_int8fused.sh (CRU-57),
# measured with the deathstalker 2100 fine-tune (int8 GPTQ dense, Marlin W8A16): 2.97x /
# 4.47x / 6.10x realtime aggregate at widths 1/2/4, >= 1.07 GB free, no WDDM spill.
# The int4 base serves with the same flags (CRU-57 measured it at 9.2x at width 4).
#
#   DRAMA3_SGL_ENV       the env prefix (tts-higgs-v3-sgl020)
#   DRAMA3_SGL_MODEL     the model directory (the int4 base, or a fine-tune's overlay dir)
#   DRAMA3_SGL_CODEC     the directory holding codec.pth (the int4 base's)
#   DRAMA3_SGL_PORT      the port (narrator picks a free one)
#   DRAMA3_SGL_WIDTH     max_running_requests, the render width (default 4)
#   DRAMA3_SGL_CONTEXT   context_length in rows (default 8192)
#   DRAMA3_SGL_FRACTION  the engine's gpu_memory_fraction (default 0.885)
#   DRAMA3_SGL_LORA      (optional) a LoRA adapter directory; the model is then the plain int4
#                        base and the env patch sglang-omni-drama3-lora applies the adapter
#                        at load (the server inherits this variable). Unset: nothing changes.
#
# Async decode (sglang's lookahead) launches the next decode step before the host has
# collected the last one, hiding the per-step scheduler work (CRU-56, owens-pc 2026-12-10,
# 2700 int8, 12 chunks, width 4): 13.3 -> 11.8 ms per decode step at 4 rows, 7.15x -> 7.90x
# realtime on the job, the same pace band and no capped chunk. The frame graph itself is
# unchanged (backbone, semantic+RAS sample, tower and head samples are one captured graph).
#
# History takes ride the request's references (the drama3-history patch), so the reference
# limit (upstream 60 s) is raised to 180 s: a chunk's frame cap allows ~86 s of audio for 500
# characters, and a take that long was refused 400 on owens-pc (CRU-56, 2026-12-10).
#
# Needs the env patches sglang-omni-drama3-host-embed, -decode-only-vocoder,
# -windowed-vocoder and -history (`crucible env patch tts`); refuses to start without them.
set -euo pipefail
ENV="${DRAMA3_SGL_ENV:?DRAMA3_SGL_ENV names the sglang-omni 0.2.0 env}"
MODEL="${DRAMA3_SGL_MODEL:?DRAMA3_SGL_MODEL names the model directory}"
CODEC="${DRAMA3_SGL_CODEC:-$MODEL}"
PORT="${DRAMA3_SGL_PORT:?DRAMA3_SGL_PORT names the port}"
WIDTH="${DRAMA3_SGL_WIDTH:-4}"
CONTEXT="${DRAMA3_SGL_CONTEXT:-8192}"
FRACTION="${DRAMA3_SGL_FRACTION:-0.885}"
PKG="$(echo "$ENV"/lib/python3*/site-packages/sglang_omni/models/fishaudio_drama3)"
for marker in "crucible drama3-host-embed:sglang_model.py" \
              "crucible drama3-windowed-vocoder:stages.py" \
              "crucible drama3-history:prompt.py"; do
  grep -q "${marker%%:*}" "$PKG/${marker##*:}" \
    || { echo "ENV_UNPATCHED: ${marker%%:*} missing from $PKG/${marker##*:}; run crucible env patch tts"; exit 3; }
done
if [ -n "${DRAMA3_SGL_LORA:-}" ]; then
  [ -f "$DRAMA3_SGL_LORA/adapter.json" ] \
    || { echo "NO_ADAPTER: no adapter.json in $DRAMA3_SGL_LORA"; exit 3; }
  grep -q "crucible drama3-lora" "$PKG/sglang_model.py" \
    || { echo "ENV_UNPATCHED: crucible drama3-lora missing from $PKG/sglang_model.py; run crucible env patch tts"; exit 3; }
else
  # An adapter variable left over from somewhere else must not turn an adapter on.
  unset DRAMA3_SGL_LORA
fi
[ -f "$CODEC/codec.pth" ] || { echo "NO_CODEC: no codec.pth in $CODEC"; exit 3; }
export CUDA_HOME="$(echo "$ENV"/lib/python3*/site-packages/nvidia/cu13)"
export PATH="$CUDA_HOME/bin:$ENV/bin:$PATH"
GRAPH_BS=$(( WIDTH < 4 ? 4 : WIDTH ))
exec "$ENV/bin/sgl-omni" serve --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --preprocessing.gpu none --preprocessing.factory.device cpu \
  --preprocessing.total_reserve_bytes none \
  --preprocessing.factory.reference_encode_dtype float32   --preprocessing.factory.max_reference_audio_seconds 180 \
  --vocoder.process pipeline --vocoder.gpu_memory_fraction 0.07 \
  --vocoder.factory.decode_dtype float32 --vocoder.factory.window_cuda_graphs true \
  --vocoder.factory.decode_window_frames 8 --vocoder.factory.decode_window_context_frames 8 \
  --vocoder.factory.decode_window_latents_device cpu \
  --vocoder.factory.codec_path "$CODEC" \
  --tts_engine.gpu_memory_fraction "$FRACTION" \
  --tts_engine.factory.max_running_requests "$WIDTH" \
  --tts_engine.factory.context_length "$CONTEXT" \
  --tts_engine.engine.cuda_graph_max_bs "$GRAPH_BS" \
  --tts_engine.factory.enable_async_decode true   --tts_engine.engine.disable_prefill_cuda_graph true

"""Drama 3 on MLX, batched (CRU-60): the parts that run without MLX."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"
GGUF = "drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf"
EOS, SB = 9, 100


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import engine, mlx_batch, mlx_fused, mlx_served
    return engine, mlx_batch, mlx_fused, mlx_served


def test_a_row_keeps_every_frame_until_eos(worker) -> None:
    _, mlx_batch, _, _ = worker
    keeper = mlx_batch.FrameKeeper(10, EOS, SB)
    assert not keeper.take(SB + 5, "a")
    assert not keeper.take(SB + 6, "b")
    assert keeper.take(EOS, "eos")
    assert keeper.kept == ["a", "b"] and keeper.ended == "eos" and keeper.steps == 3


def test_semantic_zero_before_eos_is_dropped_as_mlx_audio_does(worker) -> None:
    _, mlx_batch, _, _ = worker
    keeper = mlx_batch.FrameKeeper(10, EOS, SB)
    keeper.take(SB + 1, "a")
    keeper.take(SB, "zero")          # held back
    assert keeper.kept == ["a"]
    keeper.take(EOS, "eos")
    assert keeper.kept == ["a"]
    # ...but kept when speech follows it.
    keeper = mlx_batch.FrameKeeper(10, EOS, SB)
    keeper.take(SB, "zero")
    keeper.take(SB + 2, "b")
    assert keeper.kept == ["zero", "b"]


def test_a_row_ends_at_its_own_cap_with_the_held_frame(worker) -> None:
    _, mlx_batch, _, _ = worker
    keeper = mlx_batch.FrameKeeper(2, EOS, SB)
    assert not keeper.take(SB + 1, "a")
    assert keeper.take(SB, "zero")
    assert keeper.kept == ["a", "zero"] and keeper.ended == "cap"
    with pytest.raises(RuntimeError):
        keeper.take(SB + 1, "late")


def test_the_overlay_maps_onto_mlx_audio_names(worker) -> None:
    _, _, mlx_fused, _ = worker
    assert mlx_fused.mlx_name("model.language_model.layers.3.self_attn.q_proj.weight") == \
        "backbone.model.layers.3.self_attn.q_proj.weight"
    assert mlx_fused.mlx_name("audio_decoder_mtp_shared.layers.2.eh_proj.weight") == \
        "tower.shared_layers.2.eh_proj.weight"
    assert mlx_fused.mlx_name(
        "audio_decoder_mtp.layers.8.transformer_layer.feed_forward.w2.weight") == \
        "tower.residual_layers.8.transformer_layer.feed_forward.w2.weight"
    with pytest.raises(ValueError, match="not a linear"):
        mlx_fused.mlx_name("model.language_model.layers.0.input_layernorm.weight")
    with pytest.raises(ValueError, match="no mlx-audio name"):
        mlx_fused.mlx_name("lm_head.weight")


def test_a_request_becomes_a_row_with_its_own_seed_and_sampling(worker, tmp_path) -> None:
    _, _, _, mlx_served = worker
    from crucible_higgs.engine.protocol import ClipsVoice, DefaultVoice, ReferenceClip, SpeechRequest
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF")
    voice = ClipsVoice(clips=(ReferenceClip(path=str(ref), transcript="Said.", seconds=3.0),),
                       name="d3")
    row = mlx_served.row_request(SpeechRequest(
        text="Hi.", voice=voice, max_new_tokens=300, seed=77,
        sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 30}))
    assert (row.seed, row.max_frames, row.ref_text) == (77, 300, "Said.")
    assert row.ref_audio == str(ref.resolve())
    assert row.sampling_key() == (0.8, 30, 0.95)
    plain = mlx_served.row_request(SpeechRequest(
        text="Hi.", voice=DefaultVoice(name="ft"), max_new_tokens=5, seed=1,
        sampling={"top_k": 0}))
    assert plain.ref_audio is None and plain.sampling_key() == (1.0, None, 0.9)
    with pytest.raises(ValueError, match="repetition_penalty"):
        mlx_served.row_request(SpeechRequest(text="x", voice=voice, max_new_tokens=1,
                                             sampling={"repetition_penalty": 1.1}))


def test_the_width_comes_from_its_variable(worker, monkeypatch) -> None:
    _, _, _, mlx_served = worker
    monkeypatch.delenv(mlx_served.BATCH_ENV, raising=False)
    assert mlx_served.batch_width() == 1
    monkeypatch.setenv(mlx_served.BATCH_ENV, "4")
    assert mlx_served.batch_width() == 4
    monkeypatch.setenv(mlx_served.BATCH_ENV, "0")
    with pytest.raises(ValueError):
        mlx_served.batch_width()


def test_audio_cpp_stays_the_default_and_mlx_needs_its_weights(worker, monkeypatch, tmp_path) -> None:
    engine, _, _, mlx_served = worker
    monkeypatch.delenv(engine.BACKEND_ENV, raising=False)
    assert engine.backend_choice() == "audiocpp"
    monkeypatch.setenv(engine.BACKEND_ENV, "vllm")
    with pytest.raises(ValueError, match="not one of"):
        engine.backend_choice()

    directory = tmp_path / "w"
    directory.mkdir()
    (directory / GGUF).write_bytes(b"GGUF")
    mlx = tmp_path / "mlx"
    mlx.mkdir()
    (mlx / "config.json").write_text("{}")
    overlay = tmp_path / "ft"
    overlay.mkdir()
    document = tmp_path / "voices.json"
    document.write_text(json.dumps({"ft": {
        "kind": "checkpoint", "checkpointDir": str(directory), "ggufFile": GGUF,
        "overlayDir": str(overlay), "maxChars": 300,
        "sampling": {"temperature": 0.8, "topP": 0.95, "topK": 30},
    }}), encoding="utf-8")
    monkeypatch.setenv("NARRATOR_HIGGS_VOICES", str(document))
    monkeypatch.setenv(engine.BACKEND_ENV, "mlx")
    monkeypatch.delenv(mlx_served.MODEL_ENV, raising=False)
    with pytest.raises(ValueError, match="no mlx-audio weights"):
        engine.drama3_config_from_worker_kwargs(voice="ft")
    monkeypatch.setenv(mlx_served.MODEL_ENV, str(mlx))
    config = engine.drama3_config_from_worker_kwargs(voice="ft")
    assert config.backend == "mlx" and config.mlx_dir == str(mlx)
    assert config.overlay_dir == str(overlay) and config.model_dir == str(mlx)
    assert engine.Drama3Engine.detect_backend() == "mlx"


def test_mlx_hands_a_rows_codes_over_before_decoding_them(worker, monkeypatch) -> None:
    """Send-on-codes on the Mac (Owen, 2026-12-10): the backend says it can, passes the
    hook into the row, and keeps early codes for the take's future path."""
    _, mlx_batch, _, mlx_served = worker
    from types import SimpleNamespace
    assert mlx_served.MlxBatchedBackend.SUPPORTS_EARLY_CODES is True
    assert "on_codes" in mlx_batch.RowRequest.__dataclass_fields__
    monkeypatch.delenv(mlx_served.HISTORY_CODES_ENV, raising=False)
    backend = mlx_served.MlxBatchedBackend.__new__(mlx_served.MlxBatchedBackend)
    assert backend.history_codes == "generated"
    kept = []
    backend._batcher = SimpleNamespace(remember_early_codes=lambda p, c: kept.append((p, c)))
    backend.note_codes("/x/take-3.wav", [[1, 2]])
    assert kept == [("/x/take-3.wav", [[1, 2]])]
    # The batcher calls the hook with the codes at retire, before any decode.
    import numpy as np
    seen = []
    codes = np.zeros((10, 3), dtype=np.int32)
    row = SimpleNamespace(request=SimpleNamespace(on_codes=seen.append),
                          keeper=SimpleNamespace(ended="eos"), mains=[], prefill_s=0.0,
                          admitted=0.0)
    batcher = mlx_batch.Drama3Batcher.__new__(mlx_batch.Drama3Batcher)
    batcher._codes = lambda r: codes
    batcher.decode = False
    batcher._log = lambda *a, **k: None
    batcher._retire(row, lambda result: seen.append(("retired", result.codes)))
    assert seen[0] is codes and seen[1][0] == "retired"

"""The trained base under a Drama 3 adapter on MLX (Owen, 2026-12-10): GPTQ int4 -> MLX affine
4-bit with the checkpoint's own scales, exactly; act-order, other groups and zero points
refused; an installed adapter finds the base built for its pin."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"


@pytest.fixture()
def tb(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import trained_base
    return trained_base


def _gptq(q, scales, zero=8):
    """q [in, out] 0..15 -> (qweight [in/8, out], qzeros [G, out/8]) packed low nibble first."""
    n_in, n_out = q.shape
    qweight = np.zeros((n_in // 8, n_out), dtype=np.uint32)
    for i in range(8):
        qweight |= q[i::8].astype(np.uint32) << (4 * i)
    zeros = np.full((scales.shape[0], n_out), zero, dtype=np.uint32)
    qzeros = np.zeros((scales.shape[0], n_out // 8), dtype=np.uint32)
    for i in range(8):
        qzeros |= zeros[:, i::8] << (4 * i)
    return qweight.view(np.int32), qzeros.view(np.int32)


def _unpack_mlx(packed):
    words = packed.astype(np.uint32)
    return np.stack([(words >> (4 * i)) & 0xF for i in range(8)], axis=2).reshape(
        words.shape[0], -1)


def test_gptq_becomes_mlx_affine_with_the_same_values(tb) -> None:
    rng = np.random.default_rng(0)
    n_in, n_out = 256, 16
    q = rng.integers(0, 16, size=(n_in, n_out)).astype(np.uint8)
    scales = (rng.random((n_in // 128, n_out)) * 0.01 + 1e-3).astype(np.float16)
    qweight, qzeros = _gptq(q, scales)
    packed, s, b = tb.to_mlx(qweight, qzeros, scales, np.arange(n_in) // 128)
    assert packed.shape == (n_out, n_in // 8) and s.dtype == b.dtype == np.float16
    assert np.array_equal(_unpack_mlx(packed), q.T)
    gptq = np.repeat(scales.astype(np.float32), 128, axis=0) * (q.astype(np.float32) - 8)
    mlx = np.repeat(s.astype(np.float32), 128, axis=1) * q.T + np.repeat(
        b.astype(np.float32), 128, axis=1)
    assert np.array_equal(mlx, gptq.T)          # -8 * s is exact in fp16


@pytest.mark.parametrize("bad", ["act_order", "group", "zero"])
def test_what_one_affine_group_cannot_hold_is_refused(tb, bad) -> None:
    n_in, n_out = 256, 8
    q = np.zeros((n_in, n_out), dtype=np.uint8)
    groups = 4 if bad == "group" else 2
    scales = np.ones((groups, n_out), dtype=np.float16)
    qweight, qzeros = _gptq(q, scales, zero=7 if bad == "zero" else 8)
    g_idx = np.arange(n_in) // (n_in // groups)
    if bad == "act_order":
        g_idx = g_idx[::-1].copy()
    with pytest.raises(ValueError):
        tb.to_mlx(qweight, qzeros, scales, g_idx)


def test_an_installed_adapter_finds_the_base_built_for_its_pin(tb, tmp_path) -> None:
    pin = tb.DEFAULT_PIN
    adapter = tmp_path / "voices" / "_adapters" / "abc"
    adapter.mkdir(parents=True)
    (adapter / "adapter.json").write_text(json.dumps(
        {"bases": {"cuda-linux": pin, "mlx-darwin": "x"}, "trained_against": "cuda-linux"}))
    assert tb.for_adapter(str(adapter)) is None
    built = tmp_path / "voices" / tb.ROOT_NAME / tb.key(pin)
    built.mkdir(parents=True)
    (built / tb.META_FILE).write_text("{}")
    assert tb.for_adapter(str(adapter)) == str(built)
    (adapter / "adapter.json").write_text(json.dumps({"bases": {"cuda-linux": "other@1"}}))
    assert tb.for_adapter(str(adapter)) is None
    # trained on the Mac over the MLX build itself: never a trained base under it, even
    # when one is built for the cuda-linux pin it also names
    (adapter / "adapter.json").write_text(json.dumps(
        {"bases": {"cuda-linux": pin, "mlx-4bit": "mlx-community/x@1"},
         "trained_against": "mlx-4bit"}))
    assert tb.for_adapter(str(adapter)) is None

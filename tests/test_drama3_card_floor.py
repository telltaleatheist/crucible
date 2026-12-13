from __future__ import annotations

from types import SimpleNamespace

from crucible import ttsplan
from crucible.backend import CUDA_LINUX, MLX_DARWIN
from crucible.jobs.tts.higgs.crucible_higgs.engine.drama3 import sgl_served

GIB = 1024**3


def _plan(engine: str, kind: str, estimate: int) -> ttsplan.LoadPlan:
    manifest = SimpleNamespace(narrator_engine=engine, serving=None)
    spec = SimpleNamespace(memory_bytes_estimate=estimate)
    return ttsplan.load_plan(manifest, spec, kind, total_bytes=24 * GIB,
                             desktop_allowance_bytes=2 * GIB)


def test_drama3_on_sglang_is_weighed_by_its_floor() -> None:
    plan = _plan("drama3", CUDA_LINUX, 23_500_000_000)
    assert plan.need_bytes == ttsplan.DRAMA3_SGL_FLOOR_BYTES
    assert plan.need_bytes < 22.2 * GIB  # Owen's 2026-12-13 refusal: 22.2 GiB free


def test_drama3_on_the_mac_keeps_its_estimate() -> None:
    assert _plan("drama3", MLX_DARWIN, 32_000_000_000).need_bytes == 32_000_000_000


def test_a_short_kv_cache_is_read_from_the_log(tmp_path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "old: KV Cache is allocated. dtype: torch.bfloat16, #tokens: 26673, K size: 0.59 GB\n"
        "KV Cache is allocated. dtype: torch.bfloat16, #tokens: 3000, K size: 0.07 GB\n")
    backend = sgl_served.SglServedBackend.__new__(sgl_served.SglServedBackend)
    backend.server_log = str(log)
    backend._log_start = 0
    assert backend.kv_tokens() == 3000

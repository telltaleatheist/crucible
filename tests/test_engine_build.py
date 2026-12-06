from __future__ import annotations

from crucible import enginebuild

# CRU-24: a figure measured under an engine build Crucible no longer places is stale.


def test_the_engine_s_own_version_is_read_from_any_build_text() -> None:
    read = enginebuild.version_of
    assert read("vllm", "vllm 0.29.0, python 3.11.16, 197 packages") == "0.29.0"
    assert read("vllm", "vllm-0.29.0+torch-2.9.0") == "0.29.0"
    assert read("mlx-lm", "mlx-lm 0.31.3, python 3.12.1, 80 packages") == "0.31.3"
    assert read("llama-server", "llama.cpp b13002-metal; llama.cpp b13002-metal at /x") == (
        "b13002-metal"
    )
    assert read("llama-server", r"llama.cpp b13002 (cuda) at C:\crucible\bin (40 MB)") == (
        "b13002"
    )
    assert read("llama-server", "llama-server-b13002-llg1.7.6-cuda13.0") == (
        "b13002-llg1.7.6-cuda13.0"
    )
    assert read("vllm", "b") is None and read("vllm", None) is None
    assert read("ollama", "ollama 0.5") is None


def test_the_pinned_build_is_what_crucible_places_on_each_backend() -> None:
    assert enginebuild.pinned("vllm", "cuda-linux").startswith("vllm ")
    assert enginebuild.pinned("mlx-lm", "mlx-darwin").startswith("mlx-lm ")
    assert enginebuild.pinned("llama-server", "mlx-darwin").endswith("-metal")
    assert enginebuild.pinned("llama-server", "llama-windows").startswith("llama.cpp b")
    assert enginebuild.pinned("nonesuch", "cuda-linux") is None


def test_only_a_different_stated_version_is_stale() -> None:
    placed = enginebuild.pinned("vllm", "cuda-linux")
    assert enginebuild.stale_reason("vllm", "cuda-linux", placed + ", python 3.11") is None
    reason = enginebuild.stale_reason("vllm", "cuda-linux", "vllm 0.1.0, python 3.11")
    assert reason is not None and "0.1.0" in reason and placed in reason
    # a build text that names no version is not a reason to distrust the figure
    assert enginebuild.stale_reason("vllm", "cuda-linux", "b") is None
    assert enginebuild.stale_reason("vllm", "cuda-linux", None) is None

"""Drama 3 on MLX: the 4-bit and 8-bit pinned weights (mlx_weights)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from crucible import drama3mlx
from crucible.jobs.tts.common import adapter_8bit_refusal


def _pulled(tmp_path, monkeypatch, subject, source) -> None:
    directory = tmp_path / subject.id
    directory.mkdir()
    for name in drama3mlx.REQUIRED:
        (directory / name).write_text("x")
    monkeypatch.setattr("crucible.weights.subject_dir", lambda c, s, b: directory)
    from crucible.weights import STAMP_NAME

    stamp = {"revision": source.revision, "hf_repo": source.hf_repo, "bytes": 1, "pulled": "t"}
    (directory / STAMP_NAME).write_text(json.dumps(stamp))


def test_the_two_builds_are_distinct_pins() -> None:
    assert drama3mlx.SUBJECT_ID == "drama3-mlx-4bit"
    assert drama3mlx.SUBJECT_ID_8BIT == "drama3-mlx-8bit"
    assert drama3mlx.WEIGHTS["4bit"] == (drama3mlx.SUBJECT, drama3mlx.SOURCE)
    assert drama3mlx.SOURCE_8BIT.hf_repo == "mlx-community/fish-audio-drama-3-8bit"
    assert drama3mlx.SOURCE_8BIT.revision.startswith("fedc7cc9")
    assert "--mlx-weights 8bit" in drama3mlx.install_command("8bit")
    assert drama3mlx.install_command() == drama3mlx.INSTALL_COMMAND


def test_installed_dir_follows_the_weights(tmp_path, monkeypatch) -> None:
    config = SimpleNamespace()
    _pulled(tmp_path, monkeypatch, drama3mlx.SUBJECT, drama3mlx.SOURCE)
    assert drama3mlx.installed_dir(config) == tmp_path / "drama3-mlx-4bit"
    # the 4-bit stamp does not satisfy the 8-bit pin (other repo and revision)
    assert drama3mlx.installed_dir(config, "8bit") is None
    # int4 is the same 4-bit build (the trained base is laid over it at load)
    assert drama3mlx.installed_dir(config, "int4") == tmp_path / "drama3-mlx-4bit"
    with pytest.raises(ValueError, match="4bit, 8bit or int4"):
        drama3mlx.installed_dir(config, "16bit")


def test_int4_asks_the_worker_for_the_trained_base(tmp_path, monkeypatch) -> None:
    from crucible.jobs.tts import common

    _pulled(tmp_path, monkeypatch, drama3mlx.SUBJECT, drama3mlx.SOURCE)
    monkeypatch.setattr("crucible.config.load_config", lambda home: SimpleNamespace())
    launch = {"serving_env": "mlx", "max_num_seqs": 8}
    assert common._drama3_mlx(tmp_path, {**launch, "mlx_weights": "int4"}).trained_base
    assert not common._drama3_mlx(tmp_path, {**launch, "mlx_weights": "4bit"}).trained_base
    assert common._drama3_mlx(tmp_path, {**launch, "mlx_weights": "int4"}, "/a").trained_base


def test_the_8bit_stamp_is_found_for_8bit_only(tmp_path, monkeypatch) -> None:
    config = SimpleNamespace()
    _pulled(tmp_path, monkeypatch, drama3mlx.SUBJECT_8BIT, drama3mlx.SOURCE_8BIT)
    assert drama3mlx.installed_dir(config, "8bit") == tmp_path / "drama3-mlx-8bit"
    assert drama3mlx.installed_dir(config) is None


def test_an_adapter_voice_refuses_8bit() -> None:
    assert "int4" in adapter_8bit_refusal("/some/adapter", "8bit")
    assert adapter_8bit_refusal("/some/adapter", "4bit") is None
    assert adapter_8bit_refusal(None, "8bit") is None

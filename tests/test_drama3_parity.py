"""Drama 3 configured like Higgs (CRU-59): `[tts.drama3]`, the fused voice's band, the guide."""
from __future__ import annotations

from pathlib import Path

import pytest

from crucible import drama3fused, prompting, ttslevers, voicecatalog
from crucible.config import load_config, tts_engine_record
from crucible.errors import ConfigError
from crucible.narratorengines import DRAMA3, declared_tts_footprints
from crucible.voices import parse_voice

from .conftest import FAKE_MAC_BACKEND, configure_box


def _mac_box(home: Path, **options) -> None:
    configure_box(home, backend=FAKE_MAC_BACKEND, enable_tts=True, **options)


def test_the_mac_declares_a_drama3_table_and_the_pc_does_not() -> None:
    mac = {e.engine: e for e in declared_tts_footprints("mlx-darwin")}
    assert mac[DRAMA3].max_num_seqs == 1
    assert mac[DRAMA3].context_length == 4096
    assert mac[DRAMA3].mem_fraction is None and mac[DRAMA3].serving_env is None
    assert DRAMA3 not in {e.engine for e in declared_tts_footprints("cuda-linux")}


def test_the_table_refuses_what_audiocpp_cannot_do() -> None:
    block = next(e for e in declared_tts_footprints("mlx-darwin") if e.engine == DRAMA3).to_dict()
    assert tts_engine_record(DRAMA3, block).engine == DRAMA3
    # CRU-63: max_num_seqs is the MLX batch width, 1 to 16, whichever engine is default.
    assert tts_engine_record(DRAMA3, {**block, "max_num_seqs": 4}).max_num_seqs == 4
    with pytest.raises(ConfigError, match="MLX batch width"):
        tts_engine_record(DRAMA3, {**block, "max_num_seqs": 17})
    with pytest.raises(ConfigError, match="not a Drama 3 lever"):
        tts_engine_record(
            DRAMA3, {**block, "mem_fraction": 0.5, "mem_fraction_note": "n"})


def test_settings_starts_the_table_on_a_box_that_has_none(home: Path) -> None:
    _mac_box(home, tts_engines=())
    config = load_config(home)
    assert config.engine_footprint(DRAMA3) is None
    ttslevers.set_levers(
        config, DRAMA3,
        {"context_length": 3000, "context_length_note": "a shorter context for a test"})
    found = load_config(home).engine_footprint(DRAMA3)
    assert found is not None and found.context_length == 3000
    assert found.max_num_seqs == 1


def test_a_box_footprint_sizes_the_engine_row(home: Path, monkeypatch) -> None:
    _mac_box(home, tts_engines=())
    monkeypatch.setattr(voicecatalog, "machine_footprint_of", lambda engine: None)
    base = voicecatalog.engine_voices()["drama3-zeroshot"]
    assert base.spec("mlx-darwin").memory_bytes_estimate == 32_000_000_000
    footprint = next(e for e in declared_tts_footprints("mlx-darwin") if e.engine == DRAMA3)
    bigger = tts_engine_record(DRAMA3, {**footprint.to_dict(), "memory_bytes_estimate": 36_000_000_000})
    monkeypatch.setattr(voicecatalog, "machine_footprint_of", lambda engine: bigger)
    sized = voicecatalog.engine_voices()["drama3-zeroshot"]
    assert sized.spec("mlx-darwin").memory_bytes_estimate == 36_000_000_000


def test_band_chars_become_the_voices_pace() -> None:
    assert drama3fused.band_pace({"band_chars": None}) == {}
    assert drama3fused.band_pace({}) == {}
    want = {"safe_min_chars": 200, "safe_max_chars": 400}
    assert drama3fused.band_pace({"band_chars": [200, 400]}) == want
    assert drama3fused.band_pace({"band_chars": {"min": 200, "max": 400}}) == want
    for bad in ([400, 200], [200], "200-400", [0, 5], {"min": 3}):
        with pytest.raises(drama3fused.FusedInstallError, match="band_chars"):
            drama3fused.band_pace({"band_chars": bad})


NON_TEST = """
[voice]
id = "d3-ft"
display = "x (Drama 3 fine-tune)"
kind = "checkpoint"
narrator_engine = "drama3"
language = "en"
sample_rate = 44100

[voice.pace]
safe_min_chars = 200
safe_max_chars = 400

[voice.backends.mlx-darwin]
path = "/x/fused"
identity = "a+b"
files = ["m.gguf"]
memory_bytes_estimate = 34_000_000_000
estimate_basis = "declared"
estimate_note = "n"
sampling = { temperature = 0.8, top_p = 0.95, top_k = 30 }
sampling_reason = "the fine-tune's own"
"""


def test_a_non_test_fused_voice_is_offered_like_a_higgs_fine_tune(monkeypatch) -> None:
    from types import SimpleNamespace

    from crucible.jobs.tts import common

    voice = parse_voice(NON_TEST, Path("d3-ft.toml"), "d3-ft")
    assert voice.test is False and voice.pace.safe_max_chars == 400
    monkeypatch.setattr(common, "load_voices", lambda: {"d3-ft": voice})
    monkeypatch.setattr(common, "unserved_pins", lambda: {})
    monkeypatch.setattr(common.weights, "installed", lambda *a, **k: None)
    monkeypatch.setattr(common, "ref_state", lambda *a, **k: {})
    backend = SimpleNamespace(
        kind="mlx-darwin", gpu=SimpleNamespace(vram_bytes=64 * 1024 ** 3, name="m"))
    residency = SimpleNamespace(is_resident=lambda kind, model: False)
    (row,) = common.voice_rows(SimpleNamespace(home=Path("/h")), backend, residency)
    assert row["id"] == "d3-ft"
    assert row["needs_reference"] is False
    assert row["sample_rate"] == 44100
    assert row["pace"]["safe_min_chars"] == 200
    assert row["sampling"] == {"temperature": 0.8, "top_p": 0.95, "top_k": 30}


def test_the_guide_is_served_and_linked_where_higgs_is() -> None:
    assert "drama3" in prompting.GUIDES
    for place in ("load-voice", "tts"):
        assert DRAMA3 in prompting.JOB_TYPE_GUIDES[place]
    assert DRAMA3 in prompting.ROUTE_GUIDES["/v1/tts/stream"]
    assert "Rendering" not in prompting.text(DRAMA3) or "44100" in prompting.text(DRAMA3)

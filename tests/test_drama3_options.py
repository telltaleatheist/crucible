"""Drama 3 render options per job over the machine's defaults (CRU-63)."""
from __future__ import annotations

import pytest

from crucible.config import ConfigError, tts_engine_record
from crucible.drama3options import resolve
from crucible.narratorengines import DRAMA3, HIGGS_V3, declared_tts_footprints

VOICE = {"temperature": 0.8, "top_p": 0.95, "top_k": 30}


def _block(**extra):
    block = next(e for e in declared_tts_footprints("mlx-darwin") if e.engine == DRAMA3).to_dict()
    block.update(extra)
    return block


def test_defaults_render_on_audiocpp_with_anchor_history_at_the_voices_sampling() -> None:
    options = resolve(tts_engine_record(DRAMA3, _block()), VOICE)
    assert (options.engine, options.history, options.context_length) == (
        "audiocpp", "anchor+previous", 4096)
    assert options.sampling == VOICE
    assert options.launch() == {"serving_env": None, "max_num_seqs": 1, "context_length": 4096,
                                "overlay_bits": None}
    shown = options.to_dict()
    assert shown["engine"] == {"value": "audiocpp", "source": "default"}
    assert shown["context_length"]["source"] == "setting"
    assert shown["sampling"]["top_k"] == {"value": 30, "source": "voice"}
    assert shown["min_lane_chunks"] == {"value": 3, "source": "default"}
    lanes = resolve(tts_engine_record(DRAMA3, _block(min_lane_chunks=4,
                                                     min_lane_chunks_note="n")), VOICE)
    assert lanes.min_lane_chunks == 4
    assert resolve(None, VOICE, min_lane_chunks=2).to_dict()["min_lane_chunks"] == {
        "value": 2, "source": "job"}


def test_the_machine_setting_then_the_job_win() -> None:
    footprint = tts_engine_record(DRAMA3, _block(
        serving_env="mlx", serving_env_note="n", max_num_seqs=4, context_length=8192,
        context_length_note="n", history="previous", history_note="n",
        temperature=1.0, top_p=0.9, top_k=4097, sampling_note="Fish defaults"))
    options = resolve(footprint, VOICE)
    assert (options.engine, options.width, options.history) == ("mlx", 4, "previous")
    assert options.sampling == {"temperature": 1.0, "top_p": 0.9, "top_k": 4097}
    assert options.launch() == {"serving_env": "mlx", "max_num_seqs": 4, "context_length": 8192,
                                "overlay_bits": None}
    job = resolve(footprint, VOICE, engine="audiocpp", history="anchor+previous",
                  sampling={"top_k": 30}, context_length=12288, width=2)
    assert job.engine == "audiocpp" and job.launch()["max_num_seqs"] == 1
    assert job.history == "anchor+previous" and job.context_length == 12288
    assert job.sampling == {"temperature": 1.0, "top_p": 0.9, "top_k": 30}
    shown = job.to_dict()
    assert shown["sampling"]["top_k"]["source"] == "job"
    assert shown["sampling"]["top_p"]["source"] == "setting"
    assert shown["width"] == {"value": 1, "source": "engine"}


def test_the_settings_are_checked_and_drama3_only() -> None:
    with pytest.raises(ConfigError, match="history"):
        tts_engine_record(DRAMA3, _block(history="last", history_note="n"))
    with pytest.raises(ConfigError, match="sampling_note"):
        tts_engine_record(DRAMA3, _block(temperature=1.0))
    with pytest.raises(ConfigError, match="top_k"):
        tts_engine_record(DRAMA3, _block(top_k=0, sampling_note="n"))
    higgs = next(e for e in declared_tts_footprints("mlx-darwin") if e.engine == HIGGS_V3)
    with pytest.raises(ConfigError, match="Drama 3 render settings"):
        tts_engine_record(HIGGS_V3, {**higgs.to_dict(), "history": "previous",
                                     "history_note": "n"})
    with pytest.raises(ValueError):
        resolve(None, VOICE, sampling={"seed": 1})


def test_the_overlay_precision_is_a_setting_a_job_overrides() -> None:
    footprint = tts_engine_record(DRAMA3, _block(
        serving_env="mlx", serving_env_note="n", overlay_bits=8, overlay_bits_note="faster"))
    assert resolve(footprint, VOICE).launch()["overlay_bits"] == 8
    job = resolve(footprint, VOICE, overlay_bits=4)
    assert job.launch()["overlay_bits"] == 4
    assert job.to_dict()["overlay_bits"] == {"value": 4, "source": "job"}
    assert resolve(footprint, VOICE, engine="audiocpp").launch()["overlay_bits"] is None
    with pytest.raises(ConfigError, match="overlay_bits"):
        tts_engine_record(DRAMA3, _block(overlay_bits=6, overlay_bits_note="n"))

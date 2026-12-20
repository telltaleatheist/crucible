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


def test_defaults_render_on_audiocpp_without_history_at_the_voices_sampling() -> None:
    options = resolve(tts_engine_record(DRAMA3, _block()), VOICE)
    assert (options.engine, options.history, options.context_length) == (
        "audiocpp", "none", 4096)
    assert options.sampling == VOICE
    assert options.launch() == {"serving_env": None, "max_num_seqs": 1, "context_length": 4096,
                                "overlay_bits": None, "overlay_scope": None,
                                "history_codes": None, "stall_guard_s": 3.0,
                                "mlx_weights": None}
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
                                "overlay_bits": 8, "overlay_scope": "backbone",
                                "history_codes": "generated", "stall_guard_s": 3.0,
                                "mlx_weights": "4bit"}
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


def test_d_is_the_mlx_default_and_bf16_one_switch_away() -> None:
    """CRU-67, Owen 2026-12-09: "D sounded fine to me. we can keep D for speed"."""
    footprint = tts_engine_record(DRAMA3, _block(serving_env="mlx", serving_env_note="n"))
    options = resolve(footprint, VOICE)
    assert (options.launch()["overlay_bits"], options.launch()["overlay_scope"]) == (8, "backbone")
    assert options.to_dict()["overlay_scope"] == {"value": "backbone", "source": "default"}
    bf16 = resolve(footprint, VOICE, overlay_bits=16)
    assert bf16.to_dict()["overlay_bits"] == {"value": 16, "source": "job"}
    setting = tts_engine_record(DRAMA3, _block(serving_env="mlx", serving_env_note="n",
                                               overlay_scope="all", overlay_scope_note="n"))
    assert resolve(setting, VOICE).launch()["overlay_scope"] == "all"
    with pytest.raises(ConfigError, match="overlay_scope"):
        tts_engine_record(DRAMA3, _block(overlay_scope="tower", overlay_scope_note="n"))


class _Ctx:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def warming(self, line: str) -> None:
        self.lines.append(line)

    def progress(self, fraction: float, line: str) -> None:
        self.lines.append(line)


class _Residency:
    def __init__(self, levers: dict) -> None:
        from types import SimpleNamespace
        self.resident_voice = SimpleNamespace(levers=levers)
        self.voice_engine = object()
        self.unloaded: list[str] = []

    def is_resident(self, kind: str, voice_id: str) -> bool:
        return not self.unloaded

    def unload(self, voice_id: str) -> None:
        self.unloaded.append(voice_id)


def _job_type(residency):
    from crucible.jobs.tts.render import TtsJobType
    job_type = TtsJobType.__new__(TtsJobType)
    job_type._residency = residency
    return job_type


def test_a_resident_zeroshot_voice_stays_for_a_job_with_other_options() -> None:
    """CRU-68: a job's width or context floor never unloads a zero-shot voice (no clip to
    reload it with); it runs inside the resident engine."""
    from types import SimpleNamespace
    residency = _Residency({"serving_env": "mlx", "max_num_seqs": 8, "context_length": 8192,
                            "overlay_bits": None})
    manifest = SimpleNamespace(id="drama3-zeroshot", kind="zeroshot")
    ctx = _Ctx()
    engine = _job_type(residency)._make_resident(
        ctx, manifest, None, None, None,
        launch={"serving_env": "mlx", "max_num_seqs": 4, "context_length": 4096,
                "overlay_bits": None})
    assert engine is residency.voice_engine and residency.unloaded == []
    assert any("keeping the resident drama3-zeroshot" in line for line in ctx.lines)


SGL_LEVERS = {"serving_env": "sglang", "max_num_seqs": 4, "context_length": 8192,
              "overlay_bits": None, "overlay_scope": None, "history_codes": "generated",
              "stall_guard_s": 3.0, "mlx_weights": None}


def test_a_resident_voice_serves_a_narrower_width_lower_floor_and_another_guard() -> None:
    """CRU-94: 2026-12-19 a session's load-voice started ds-9800 at stall guard 3.0 and the
    first job, asking 0.0, restarted it. What the engine serves itself keeps it."""
    from types import SimpleNamespace

    from crucible.jobs.tts.render import _inside_the_engine
    residency = _Residency(dict(SGL_LEVERS))
    manifest = SimpleNamespace(id="ds-9800", kind="checkpoint")
    launch = {**SGL_LEVERS, "max_num_seqs": 2, "context_length": 4096, "stall_guard_s": 0.0}
    ctx = _Ctx()
    engine = _job_type(residency)._make_resident(ctx, manifest, None, None, None,
                                                 launch=launch)
    assert engine is residency.voice_engine and residency.unloaded == []
    assert any("keeping the resident ds-9800" in line for line in ctx.lines)
    assert _inside_the_engine(SGL_LEVERS, launch) == {"width": 2, "stallGuardS": 0.0}
    assert _inside_the_engine(SGL_LEVERS, dict(SGL_LEVERS)) == {}


@pytest.mark.parametrize("change", [{"max_num_seqs": 6}, {"context_length": 16384},
                                    {"history_codes": "reencode"}])
def test_what_the_running_engine_cannot_serve_still_reloads_it(change: dict) -> None:
    from types import SimpleNamespace
    residency = _Residency(dict(SGL_LEVERS))
    manifest = SimpleNamespace(id="ds-9800", kind="checkpoint")
    with pytest.raises(Exception):
        # Unloaded, the reload goes on to the card guard, which this stub can't answer.
        _job_type(residency)._make_resident(_Ctx(), manifest, None, None, None,
                                            launch={**SGL_LEVERS, **change})
    assert residency.unloaded == ["ds-9800"]


def test_a_resident_zeroshot_voice_on_another_engine_is_refused_not_unloaded() -> None:
    from types import SimpleNamespace

    from crucible.errors import JobError
    residency = _Residency({"serving_env": "mlx", "max_num_seqs": 8})
    manifest = SimpleNamespace(id="drama3-zeroshot", kind="zeroshot")
    with pytest.raises(JobError) as caught:
        _job_type(residency)._make_resident(
            _Ctx(), manifest, None, None, None,
            launch={"serving_env": None, "max_num_seqs": 8})
    assert caught.value.code == "voice_options_differ" and residency.unloaded == []


def test_history_codes_default_generated_and_reencode_is_a_switch() -> None:
    """CRU-67, Owen 2026-12-09: "F sounds fine to me"."""
    footprint = tts_engine_record(DRAMA3, _block(serving_env="mlx", serving_env_note="n"))
    assert resolve(footprint, VOICE).to_dict()["history_codes"] == {
        "value": "generated", "source": "default"}
    assert resolve(footprint, VOICE, history_codes="reencode").launch()["history_codes"] == "reencode"
    setting = tts_engine_record(DRAMA3, _block(serving_env="mlx", serving_env_note="n",
                                               history_codes="reencode",
                                               history_codes_note="n"))
    assert resolve(setting, VOICE).to_dict()["history_codes"]["source"] == "setting"
    with pytest.raises(ConfigError, match="history_codes"):
        tts_engine_record(DRAMA3, _block(history_codes="audio", history_codes_note="n"))


def test_mlx_weights_job_over_machine_over_default_and_only_on_mlx() -> None:
    mlx = dict(serving_env="mlx", serving_env_note="n")
    footprint = tts_engine_record(DRAMA3, _block(**mlx))
    assert resolve(footprint, VOICE).to_dict()["mlx_weights"] == {
        "value": "4bit", "source": "default"}
    setting = tts_engine_record(DRAMA3, _block(**mlx, mlx_weights="8bit", mlx_weights_note="n"))
    assert resolve(setting, VOICE).to_dict()["mlx_weights"] == {
        "value": "8bit", "source": "setting"}
    assert resolve(setting, VOICE).launch()["mlx_weights"] == "8bit"
    job = resolve(setting, VOICE, mlx_weights="4bit")
    assert job.to_dict()["mlx_weights"] == {"value": "4bit", "source": "job"}
    assert job.launch()["mlx_weights"] == "4bit"
    # off MLX there are no MLX weights to report
    audiocpp = resolve(setting, VOICE, engine="audiocpp", mlx_weights="8bit")
    assert audiocpp.launch()["mlx_weights"] is None
    assert audiocpp.to_dict()["mlx_weights"]["value"] is None
    with pytest.raises(ValueError, match="mlx_weights"):
        resolve(footprint, VOICE, mlx_weights="16bit")
    with pytest.raises(ConfigError, match="mlx_weights"):
        tts_engine_record(DRAMA3, _block(mlx_weights="6bit", mlx_weights_note="n"))

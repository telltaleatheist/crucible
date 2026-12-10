"""Higgs on sglang-omni 0.2.0 (CRU-53): the v3 stall guard and the S2-Pro SM86 patch as env
patches, the sgl020 recipe, and the dormant `[tts.higgs-v3] serving_env` that picks the env.

Nothing here loads a model: the patches are applied to the stock files of the 0.2.0 wheel
(tests/fixtures/sglang_omni_0.2.0_*), and the sampler's behaviour on both editions is
tests/test_stall_guard_sampler.py's.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from crucible import envpatches, jobenv
from crucible.config import load_config, tts_engine_record
from crucible.errors import ConfigError
from crucible.narratorengines import HIGGS_V3, declared_tts_footprints

from .conftest import configure_box
from .test_stall_guard import FILES, make_env, package_of, run_script, stock, texts

FIXTURES = Path(__file__).resolve().parent / "fixtures"
S2PRO_FIXTURES = FIXTURES / "sglang_omni_0.2.0_fishaudio_s2_pro"
S2PRO_SCRIPT = envpatches.TTS_SCRIPTS_DIR / envpatches.S2PRO_SM86_SCRIPT
S2PRO_FILES = {
    "engine_builder.py": "engine_builder.py",
    "fish_speech/models/text2semantic/audio_decoder.py": "audio_decoder.py",
}
SGL020 = jobenv.tts_env(HIGGS_V3, "cuda-linux", "sgl020")
SGL020_PINS = jobenv.recipe_pins(jobenv.recipe_for(SGL020))
V3_IDS = {p.id for p in envpatches.STALL_GUARD_PATCHES if p.versions == ("0.2.0",)}
S2PRO_IDS = {
    envpatches.SGLANG_OMNI_S2PRO_SM86_ENGINE_BUILDER.id,
    envpatches.SGLANG_OMNI_S2PRO_SM86_AUDIO_DECODER.id,
}
DRAMA3_STOCK = FIXTURES / "sglang_omni_0.2.0_fishaudio_drama3" / "sglang_model.py.txt"
DRAMA3_SCRIPT = envpatches.TTS_SCRIPTS_DIR / envpatches.DRAMA3_HOST_EMBED_SCRIPT
DRAMA3_REL = "lib/python3.12/site-packages/sglang_omni/models/fishaudio_drama3/sglang_model.py"
VOCODER_STOCK = FIXTURES / "sglang_omni_0.2.0_fishaudio_drama3" / "stages.py.txt"
VOCODER_SCRIPT = envpatches.TTS_SCRIPTS_DIR / envpatches.DRAMA3_DECODE_ONLY_VOCODER_SCRIPT
VOCODER_REL = "lib/python3.12/site-packages/sglang_omni/models/fishaudio_drama3/stages.py"
DRAMA3_IDS = {
    envpatches.SGLANG_OMNI_DRAMA3_HOST_EMBED.id,
    envpatches.SGLANG_OMNI_DRAMA3_DECODE_ONLY_VOCODER.id,
    envpatches.SGLANG_OMNI_DRAMA3_WINDOWED_VOCODER.id,
    envpatches.SGLANG_OMNI_DRAMA3_HISTORY_PROMPT.id,
    envpatches.SGLANG_OMNI_DRAMA3_HISTORY_REQUEST.id,
    envpatches.SGLANG_OMNI_DRAMA3_CODES_OUT.id,
    envpatches.SGLANG_OMNI_DRAMA3_CODES_KEY_REQUEST.id,
    envpatches.SGLANG_OMNI_DRAMA3_CODES_KEY_RESULT.id,
}
DRAMA3_FIXTURES = FIXTURES / "sglang_omni_0.2.0_fishaudio_drama3"
HISTORY_SCRIPT = envpatches.TTS_SCRIPTS_DIR / envpatches.DRAMA3_HISTORY_SCRIPT
DRAMA3_PACKAGE_REL = "lib/python3.12/site-packages/sglang_omni/models/fishaudio_drama3"
WINDOWED_SCRIPT = envpatches.TTS_SCRIPTS_DIR / envpatches.DRAMA3_WINDOWED_VOCODER_SCRIPT


def s2pro_stock(rel: str) -> str:
    return (S2PRO_FIXTURES / f"{S2PRO_FILES[rel]}.txt").read_text(encoding="utf-8")


def make_020_env(root: Path, *, s2pro: dict[str, str] | None = None) -> Path:
    env = make_env(root, version="0.2.0")
    package = env / "lib" / "python3.12" / "site-packages" / "sglang_omni" / "models"
    for rel in S2PRO_FILES:
        target = package / "fishaudio_s2_pro" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        body = s2pro_stock(rel) if s2pro is None or rel not in s2pro else s2pro[rel]
        with open(target, "w", encoding="utf-8", newline="") as handle:
            handle.write(body)
    drama3 = env / DRAMA3_REL
    drama3.parent.mkdir(parents=True, exist_ok=True)
    with open(drama3, "w", encoding="utf-8", newline="") as handle:
        handle.write(DRAMA3_STOCK.read_text(encoding="utf-8"))
    with open(env / VOCODER_REL, "w", encoding="utf-8", newline="") as handle:
        handle.write(VOCODER_STOCK.read_text(encoding="utf-8"))
    for name in ("prompt.py", "speech_request.py", "request_builders.py"):
        with open(env / DRAMA3_PACKAGE_REL / name, "w", encoding="utf-8", newline="") as handle:
            handle.write((DRAMA3_FIXTURES / f"{name}.txt").read_text(encoding="utf-8"))
    return env


def s2pro_texts(env: Path) -> dict[str, str]:
    package = env / "lib" / "python3.12" / "site-packages" / "sglang_omni" / "models"
    return {
        rel: (package / "fishaudio_s2_pro" / rel).read_text(encoding="utf-8")
        for rel in S2PRO_FILES
    }


def by_id(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {row["id"]: row["status"] for row in rows}


def real_runner(argv: list[str]) -> Any:
    return subprocess.run(
        [sys.executable, *argv[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=60,
    )


# ---------------------------------------------------------------- the v3 stall guard


def test_v3_applies_to_the_020_stock_files_and_keeps_snapshots(tmp_path: Path) -> None:
    env = make_env(tmp_path, version="0.2.0")
    done = run_script(env)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("PATCHED ") == 3
    after = texts(env)
    for name in FILES:
        assert envpatches.STALL_GUARD_TAG_V3 in after[name]
        assert envpatches.STALL_GUARD_TAG not in after[name]
        compile(after[name], name, "exec")
        snapshot = Path(str(package_of(env) / name) + ".orig")
        assert snapshot.read_text(encoding="utf-8") == stock(name, "0.2.0")
    assert "STALL_GUARD_PATCH_VERSION = 3\n" in after["sampler.py"]


def test_v3_is_idempotent(tmp_path: Path) -> None:
    env = make_env(tmp_path, version="0.2.0")
    assert run_script(env).returncode == 0
    once = {name: (package_of(env) / name).read_bytes() for name in FILES}
    again = run_script(env)
    assert again.returncode == 0, again.stderr
    assert again.stdout.count("ALREADY_PATCHED ") == 3
    assert {name: (package_of(env) / name).read_bytes() for name in FILES} == once


def test_v3_creates_the_pool_state_before_the_fused_reset_reads_it(tmp_path: Path) -> None:
    env = make_env(tmp_path, version="0.2.0")
    assert run_script(env).returncode == 0
    sampler = texts(env)["sampler.py"]
    made = sampler.index("self.stall_ring = torch.full(")
    assert made < sampler.index("        self.reset_row(0)\n")
    reset = sampler.index("    def reset_row(self, row: int) -> None:")
    emptied = sampler.index("self.stall_ring[row].fill_(STALL_RING_EMPTY)", reset)
    assert emptied < sampler.index("if reset_sampler_row(", reset), (
        "the guard must be emptied before the fused reset returns early"
    )


def test_v3_refuses_a_drifted_020_anchor_and_writes_nothing(tmp_path: Path) -> None:
    drifted = stock("sampler.py", "0.2.0").replace(
        "    codes_BN = sample_independent_batched(\n",
        "    codes_BN = sample_independent_batched_v2(\n",
    )
    env = make_env(tmp_path, version="0.2.0", texts={"sampler.py": drifted})
    done = run_script(env)
    assert done.returncode == 2
    assert "ANCHOR_NOT_FOUND" in done.stderr
    assert not list(package_of(env).glob("*.orig"))


def test_the_0_1_4_edition_is_not_written_into_a_020_env(tmp_path: Path) -> None:
    env = make_env(tmp_path, version="0.2.0")
    rows = by_id(envpatches.check("tts", env, SGL020_PINS))
    assert {rows[i] for i in V3_IDS} == {"missing"}
    assert run_script(env).returncode == 0
    rows = by_id(envpatches.check("tts", env, SGL020_PINS))
    assert {rows[i] for i in V3_IDS} == {"applied"}
    v2 = {p.id for p in envpatches.STALL_GUARD_PATCHES if p.versions == ("0.1.4",)}
    assert {rows[i] for i in v2} == {"not_applicable"}


def test_narrator_patches_a_020_env_with_v3(tmp_path: Path) -> None:
    env = make_env(tmp_path, version="0.2.0")
    envpatches.ensure_applied(
        envpatches.STALL_GUARD_PATCHES, env, Path(sys.executable),
        scripts_dir=envpatches.TTS_SCRIPTS_DIR, runner=real_runner,
    )
    assert all(envpatches.STALL_GUARD_TAG_V3 in body for body in texts(env).values())
    assert envpatches.installed_version(env, "sglang-omni") == "0.2.0"


def test_narrator_refuses_an_sglang_omni_with_no_edition(tmp_path: Path) -> None:
    env = make_env(tmp_path, version="0.3.0")
    with pytest.raises(envpatches.PatchError) as caught:
        envpatches.ensure_applied(
            envpatches.STALL_GUARD_PATCHES, env, Path(sys.executable),
            scripts_dir=envpatches.TTS_SCRIPTS_DIR, runner=real_runner,
        )
    assert "VERSION_MISMATCH" in str(caught.value)
    assert "sglang-omni 0.3.0" in str(caught.value)


# ---------------------------------------------------------------- the S2-Pro SM86 patch


def test_s2pro_sm86_takes_86_in_both_gates(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    done = subprocess.run(
        [sys.executable, str(S2PRO_SCRIPT), str(env)], capture_output=True, text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    after = s2pro_texts(env)
    builder = after["engine_builder.py"]
    assert '    86: "flashinfer",  ' + envpatches.S2PRO_SM86_TAG + "\n    89:" in builder
    decoder = after["fish_speech/models/text2semantic/audio_decoder.py"]
    assert "    if sm_version in (86, 89, 100, 120):  " + envpatches.S2PRO_SM86_TAG in decoder
    for rel, body in after.items():
        compile(body, rel, "exec")
        snapshot = Path(
            str(env / "lib/python3.12/site-packages/sglang_omni/models/fishaudio_s2_pro" / rel)
            + ".orig"
        )
        assert snapshot.read_text(encoding="utf-8") == s2pro_stock(rel)
    again = subprocess.run(
        [sys.executable, str(S2PRO_SCRIPT), str(env)], capture_output=True, text=True,
        timeout=60,
    )
    assert again.returncode == 0 and again.stdout.count("ALREADY_PATCHED ") == 2
    assert s2pro_texts(env) == after


def test_s2pro_sm86_refuses_another_version(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    init = env / "lib/python3.12/site-packages/sglang_omni/__init__.py"
    init.write_text('__version__ = "0.2.1"\n', encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(S2PRO_SCRIPT), str(env)], capture_output=True, text=True,
        timeout=60,
    )
    assert done.returncode == 2 and "VERSION_MISMATCH" in done.stderr
    assert s2pro_texts(env) == {rel: s2pro_stock(rel) for rel in S2PRO_FILES}


def test_the_registry_applies_every_020_patch_and_none_to_0_1_4(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    ran: list[str] = []

    def runner(argv: list[str]) -> Any:
        ran.append(Path(argv[1]).name)
        return real_runner(argv)

    rows = by_id(envpatches.apply("tts", env, Path(sys.executable), SGL020_PINS, runner=runner))
    assert sorted(ran) == sorted([
        envpatches.STALL_GUARD_SCRIPT,
        envpatches.S2PRO_SM86_SCRIPT,
        envpatches.DRAMA3_HOST_EMBED_SCRIPT,
        envpatches.DRAMA3_DECODE_ONLY_VOCODER_SCRIPT,
        envpatches.DRAMA3_WINDOWED_VOCODER_SCRIPT,
        envpatches.DRAMA3_HISTORY_SCRIPT,
        envpatches.DRAMA3_CODES_OUT_SCRIPT,
        envpatches.DRAMA3_CODES_KEY_SCRIPT,
    ])
    every = V3_IDS | S2PRO_IDS | DRAMA3_IDS
    assert {rows[i] for i in every} == {"applied"}
    old = jobenv.recipe_pins(jobenv.recipe_for(jobenv.tts_env(HIGGS_V3, "cuda-linux", None)))
    assert {by_id(envpatches.check("tts", env, old))[i] for i in every} == {"not_applicable"}


# ---------------------------------------------------------------- the Drama 3 host embedding


def run_drama3(env: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(DRAMA3_SCRIPT), str(env)], capture_output=True, text=True,
        timeout=60,
    )


def test_drama3_host_embed_builds_the_host_table_and_fills_it_after_load(
    tmp_path: Path,
) -> None:
    env = make_020_env(tmp_path)
    done = run_drama3(env)
    assert done.returncode == 0, done.stderr
    body = (env / DRAMA3_REL).read_text(encoding="utf-8")
    compile(body, "sglang_model.py", "exec")
    tag = envpatches.DRAMA3_HOST_EMBED_TAG
    assert body.count(tag) == 4
    assert "class HostEmbedding(nn.Module):" in body
    assert "        return HostEmbedding(config.vocab_size, config.hidden_size)\n" in body
    # The candidates are known once the decoder exists; the card table is filled after
    # the backbone's weights load, before the lm_head and decoder load.
    assert body.index("self.audio_decoder = AudioDecoder(config)") < body.index(
        "self.model.embed_tokens.set_candidates("
    )
    assert body.index("self.model.load_weights(backbone_weights())") < body.index(
        "self.model.embed_tokens.refresh()"
    ) < body.index("loaded_lm_head = lm_head_weights[0]")
    snapshot = Path(str(env / DRAMA3_REL) + ".orig")
    assert snapshot.read_text(encoding="utf-8") == DRAMA3_STOCK.read_text(encoding="utf-8")
    again = run_drama3(env)
    assert again.returncode == 0 and "ALREADY_PATCHED " in again.stdout
    assert (env / DRAMA3_REL).read_text(encoding="utf-8") == body


def test_drama3_host_embed_refuses_another_version(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    init = env / "lib/python3.12/site-packages/sglang_omni/__init__.py"
    init.write_text('__version__ = "0.2.1"\n', encoding="utf-8")
    done = run_drama3(env)
    assert done.returncode == 2 and "VERSION_MISMATCH" in done.stderr
    assert (env / DRAMA3_REL).read_text(encoding="utf-8") == DRAMA3_STOCK.read_text(
        encoding="utf-8"
    )


def test_drama3_host_embed_refuses_a_drifted_anchor_and_writes_nothing(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    target = env / DRAMA3_REL
    drifted = DRAMA3_STOCK.read_text(encoding="utf-8").replace(
        "        self.model.load_weights(backbone_weights())\n",
        "        self.model.load_weights(list(backbone_weights()))\n",
    )
    target.write_text(drifted, encoding="utf-8")
    done = run_drama3(env)
    assert done.returncode == 2 and "ANCHOR_NOT_FOUND" in done.stderr
    assert target.read_text(encoding="utf-8") == drifted
    assert not Path(str(target) + ".orig").exists()


# ---------------------------------------------------------------- the decode-only vocoder


def run_vocoder_patch(env: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(VOCODER_SCRIPT), str(env)], capture_output=True, text=True,
        timeout=60,
    )


def test_decode_only_vocoder_drops_the_encode_half_before_moving_the_codec(
    tmp_path: Path,
) -> None:
    env = make_020_env(tmp_path)
    done = run_vocoder_patch(env)
    assert done.returncode == 0, done.stderr
    body = (env / VOCODER_REL).read_text(encoding="utf-8")
    compile(body, "stages.py", "exec")
    assert body.count(envpatches.DRAMA3_DECODE_ONLY_VOCODER_TAG) == 1
    vocoder = body[body.index("def create_vocoder_executor("):]
    order = [
        'codec = load_codec(resolve_codec_directory(codec_path), "cpu")',
        "codec.encoder = torch.nn.Identity()",
        "codec.quantizer.pre_module = torch.nn.Identity()",
        "codec.quantizer.downsample = torch.nn.Identity()",
        "codec.fold_weight_norm()",
        "codec.to(torch_device)",
    ]
    assert [vocoder.index(line) for line in order] == sorted(
        vocoder.index(line) for line in order
    )
    # The preprocessing stage keeps its whole codec: it encodes references.
    preprocessing = body[: body.index("def create_vocoder_executor(")]
    assert "codec = load_codec(codec_directory, resolved_device)" in preprocessing
    snapshot = Path(str(env / VOCODER_REL) + ".orig")
    assert snapshot.read_text(encoding="utf-8") == VOCODER_STOCK.read_text(encoding="utf-8")
    again = run_vocoder_patch(env)
    assert again.returncode == 0 and "ALREADY_PATCHED " in again.stdout
    assert (env / VOCODER_REL).read_text(encoding="utf-8") == body


def test_decode_only_vocoder_refuses_another_version(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    init = env / "lib/python3.12/site-packages/sglang_omni/__init__.py"
    init.write_text('__version__ = "0.2.1"\n', encoding="utf-8")
    done = run_vocoder_patch(env)
    assert done.returncode == 2 and "VERSION_MISMATCH" in done.stderr
    assert (env / VOCODER_REL).read_text(encoding="utf-8") == VOCODER_STOCK.read_text(
        encoding="utf-8"
    )


# ---------------------------------------------------------------- the windowed vocoder


def run_windowed_patch(env: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(WINDOWED_SCRIPT), str(env)], capture_output=True, text=True,
        timeout=60,
    )


def test_windowed_vocoder_builds_on_the_decode_only_vocoder(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    for run in (run_vocoder_patch, run_windowed_patch):
        done = run(env)
        assert done.returncode == 0, done.stderr
    body = (env / VOCODER_REL).read_text(encoding="utf-8")
    compile(body, "stages.py", "exec")
    assert body.count(envpatches.DRAMA3_DECODE_ONLY_VOCODER_TAG) == 1
    # The class, the device move and the executor's branch each carry the tag.
    assert body.count(envpatches.DRAMA3_WINDOWED_VOCODER_TAG) == 3
    vocoder = body[body.index("def create_vocoder_executor("):]
    assert "    decode_window_frames: int | None = None,\n" in vocoder
    assert "    decode_window_context_frames: int = 16,\n" in vocoder
    assert "    decode_window_latents_device: str | None = None,\n" in vocoder
    # With the latents on the host only the conv half ever reaches the card.
    move = vocoder[vocoder.index("    latent_device = ("):]
    assert move.index("codec.quantizer.upsample.to(torch_device)") < move.index(
        "        codec.to(torch_device)\n"
    )
    assert "latent_device=latent_device," in vocoder
    # Off unless asked for, and only on an accelerator; upstream's graph decoder stays
    # the fallback.
    assert (
        'if decode_window_frames is not None and torch_device.type != "cpu":'
        in vocoder
    )
    assert "    elif window_cuda_graphs:\n" in vocoder
    order_of = [
        "decode_window = WindowedCodecDecoder(",
        "elif isinstance(decode_window, WindowedCodecDecoder):",
        "decode_window.check_fits(",
        "max_padded_frames_per_decode = 0",
    ]
    assert [vocoder.index(line) for line in order_of] == sorted(
        vocoder.index(line) for line in order_of
    )
    assert body.index("class WindowedCodecDecoder:") < body.index(
        "def create_vocoder_executor("
    )
    again = run_windowed_patch(env)
    assert again.returncode == 0 and "ALREADY_PATCHED " in again.stdout
    assert (env / VOCODER_REL).read_text(encoding="utf-8") == body


def test_windowed_vocoder_keeps_the_stock_snapshot(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    assert run_vocoder_patch(env).returncode == 0
    assert run_windowed_patch(env).returncode == 0
    snapshot = Path(str(env / VOCODER_REL) + ".orig")
    assert snapshot.read_text(encoding="utf-8") == VOCODER_STOCK.read_text(encoding="utf-8")


def test_windowed_vocoder_refuses_without_the_decode_only_vocoder(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    done = run_windowed_patch(env)
    assert done.returncode == 2 and "NEEDS_DECODE_ONLY" in done.stderr
    assert (env / VOCODER_REL).read_text(encoding="utf-8") == VOCODER_STOCK.read_text(
        encoding="utf-8"
    )


def test_windowed_vocoder_refuses_another_version(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    init = env / "lib/python3.12/site-packages/sglang_omni/__init__.py"
    init.write_text('__version__ = "0.2.1"\n', encoding="utf-8")
    done = run_windowed_patch(env)
    assert done.returncode == 2 and "VERSION_MISMATCH" in done.stderr
    assert (env / VOCODER_REL).read_text(encoding="utf-8") == VOCODER_STOCK.read_text(
        encoding="utf-8"
    )


# ---------------------------------------------------------------- the recipe


def test_the_sgl020_recipe_pins_020_and_a_compiler_that_matches_its_runtime() -> None:
    assert SGL020.recipe_name == "sgl020-cuda-linux"
    assert SGL020_PINS["sglang-omni"] == "0.2.0"
    runtime = SGL020_PINS["nvidia-cuda-runtime"].split(".")[:2]
    for compiler in ("nvidia-cuda-nvcc", "nvidia-cuda-crt", "nvidia-nvvm"):
        assert SGL020_PINS[compiler] == "13.0.88"
        assert SGL020_PINS[compiler].split(".")[:2] == runtime, compiler
    assert jobenv.recipe_archive_bytes(jobenv.recipe_for(SGL020)) == 5_310_000_000


# ---------------------------------------------------------------- the env and the setting


def test_the_engine_names_its_own_env_unless_told_otherwise() -> None:
    own = jobenv.tts_env(HIGGS_V3, "cuda-linux", None)
    assert (own.key, own.recipe_name) == ("tts-higgs-v3", "higgs-v3-cuda-linux")
    assert (SGL020.key, SGL020.recipe_name) == ("tts-higgs-v3-sgl020", "sgl020-cuda-linux")
    assert SGL020.serving_stack == "sglang-omni" and SGL020.python_version == "3.12"
    assert jobenv.install_command(SGL020) == (
        "crucible install tts --narrator-engine higgs-v3-sgl020"
    )
    with pytest.raises(jobenv.EnvError):
        jobenv.tts_env(HIGGS_V3, "cuda-linux", "sgl999")
    assert jobenv.SMOKE_IMPORT[SGL020.key] == jobenv.SMOKE_IMPORT["tts-higgs-v3"]


def test_every_env_lists_both_higgs_envs() -> None:
    keys = [spec.key for spec in jobenv.every_env("cuda-linux")]
    assert keys.count("tts-higgs-v3") == 1 and keys.count("tts-higgs-v3-sgl020") == 1


def test_install_names_the_other_env_outright() -> None:
    assert jobenv.split_serving_env("higgs-v3-sgl020") == (HIGGS_V3, "sgl020")
    assert jobenv.split_serving_env("higgs-v3") is None
    assert "higgs-v3-sgl020" in jobenv.tts_env_names()
    from crucible.cli.common import _env_spec

    assert _env_spec("tts", "higgs-v3-sgl020", "cuda-linux") == SGL020


def _footprint(**levers: Any) -> Any:
    (declared,) = declared_tts_footprints("cuda-linux")
    return dataclasses.replace(declared, **levers)


def test_the_default_is_the_0_1_4_env(home: Path) -> None:
    configure_box(home)
    assert jobenv.tts_env(HIGGS_V3, "cuda-linux").key == "tts-higgs-v3"


def test_the_setting_moves_higgs_to_the_020_env(home: Path) -> None:
    configure_box(home, tts_engines=(_footprint(
        serving_env="sgl020", serving_env_note="the A/B against 0.1.4, CRU-53"),))
    assert jobenv.tts_env(HIGGS_V3, "cuda-linux") == SGL020
    footprint = load_config(home).engine_footprint(HIGGS_V3)
    assert footprint.serving_env == "sgl020"
    assert footprint.to_dict()["serving_env_note"].startswith("the A/B")
    # the Mac's one tts env has nothing to choose between
    assert jobenv.tts_env(HIGGS_V3, "mlx-darwin").key == "tts"


def test_the_setting_carries_a_note_and_names_a_real_env() -> None:
    block = _footprint().to_dict()
    with pytest.raises(ConfigError) as caught:
        tts_engine_record(HIGGS_V3, {**block, "serving_env": "sgl020"})
    assert "serving_env carries no note" in str(caught.value)
    with pytest.raises(ConfigError) as caught:
        tts_engine_record(
            HIGGS_V3, {**block, "serving_env": "sgl999", "serving_env_note": "x"}
        )
    assert "'sgl999' is not an env higgs-v3 can be served from" in str(caught.value)
    found = tts_engine_record(
        HIGGS_V3, {**block, "serving_env": "sgl020", "serving_env_note": "x"}
    )
    assert found.serving_env == "sgl020"


def test_settings_can_set_and_clear_it(home: Path) -> None:
    from crucible import ttslevers

    configure_box(home)
    config = load_config(home)
    ttslevers.set_levers(
        config, HIGGS_V3, {"serving_env": "sgl020", "serving_env_note": "proving it"}
    )
    assert jobenv.tts_env(HIGGS_V3, "cuda-linux") == SGL020
    ttslevers.set_levers(
        load_config(home), HIGGS_V3, {"serving_env": None, "serving_env_note": None}
    )
    assert jobenv.tts_env(HIGGS_V3, "cuda-linux").key == "tts-higgs-v3"


def test_the_pc_starts_a_drama3_table_when_a_lever_is_set(home: Path) -> None:
    """CRU-56: Drama 3 runs on the PC since 3.11.48 and init never wrote its table, so the
    first lever change starts it (PUT /v1/settings/tts/drama3 was refused, 2026-12-10)."""
    from crucible import ttslevers
    from crucible.narratorengines import DRAMA3

    configure_box(home)
    assert load_config(home).engine_footprint(DRAMA3) is None
    ttslevers.set_levers(load_config(home), DRAMA3, {
        "temperature": 1.0, "top_p": 0.9, "top_k": 4097, "sampling_note": "Fish"})
    found = load_config(home).engine_footprint(DRAMA3)
    assert found is not None and found.top_k == 4097 and found.max_num_seqs == 6
    assert found.context_length == 8192
    assert load_config(home).engine_footprint(HIGGS_V3) is not None


# ---------------------------------------------------------------- Drama 3 history turns (CRU-56)


class _Ids:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _Tokenizer:
    """One id per character, so a test can read the rows back; the specials are ids."""

    SPECIAL = {"<|semantic:0|>": 9000}

    def token_to_id(self, token: str) -> int | None:
        return self.SPECIAL.get(token)

    def encode(self, text: str) -> _Ids:
        return _Ids([ord(c) for c in text])


def _patched_prompt(tmp_path: Path):
    import importlib.util

    env = make_020_env(tmp_path)
    done = subprocess.run([sys.executable, str(HISTORY_SCRIPT), str(env)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    path = env / DRAMA3_PACKAGE_REL / "prompt.py"
    spec = importlib.util.spec_from_file_location("drama3_prompt_patched", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # a dataclass looks its module up
    spec.loader.exec_module(module)
    return env, module


def _decode(rows) -> str:
    """Text rows back to text; an audio row as `#`."""
    return "".join("#" if int(r[1]) or int(r[0]) >= 9000 else chr(int(r[0])) for r in rows)


def test_drama3_history_lays_turns_out_as_mlx_and_audiocpp_do(tmp_path: Path) -> None:
    import torch

    env, prompt = _patched_prompt(tmp_path)
    codes = torch.ones((10, 3), dtype=torch.long)
    history = [prompt.ReferencePart(transcript="Anchor text.", audio_codes=codes),
               prompt.ReferencePart(transcript="Previous text.", audio_codes=codes)]
    rows = prompt.build_prompt_rows("Now this.", [], _Tokenizer(), num_codebooks=10,
                                    codebook_size=4096, history=history)
    assert _decode(rows) == (
        "<|im_start|>system\nconvert the provided text to speech<|im_end|>\n"
        "<|im_start|>user\n<|speaker:0|> Anchor text.<|im_end|>\n"
        "<|im_start|>assistant\n<|voice|>###<|im_end|>\n"
        "<|im_start|>user\n<|speaker:0|> Previous text.<|im_end|>\n"
        "<|im_start|>assistant\n<|voice|>###<|im_end|>\n"
        "<|im_start|>user\n<|speaker:0|> Now this.<|im_end|>\n"
        "<|im_start|>assistant\n<|voice|>")
    # Without history the rows are upstream's, row for row.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "drama3_prompt_stock", DRAMA3_FIXTURES / "prompt.py.txt",
        loader=importlib.machinery.SourceFileLoader(
            "drama3_prompt_stock", str(DRAMA3_FIXTURES / "prompt.py.txt")))
    stock_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stock_module
    spec.loader.exec_module(stock_module)
    for refs in ([], [prompt.ReferencePart(transcript="Ref.", audio_codes=codes)]):
        mine = prompt.build_prompt_rows("Now this.", refs, _Tokenizer(), num_codebooks=10,
                                        codebook_size=4096)
        theirs = stock_module.build_prompt_rows(
            "Now this.", [stock_module.ReferencePart(transcript=r.transcript,
                                                     audio_codes=r.audio_codes) for r in refs],
            _Tokenizer(), num_codebooks=10, codebook_size=4096)
        assert torch.equal(mine, theirs)


def test_drama3_history_splits_marked_references_off_the_request(tmp_path: Path) -> None:
    env, _ = _patched_prompt(tmp_path)
    body = (env / DRAMA3_PACKAGE_REL / "speech_request.py").read_text(encoding="utf-8")
    compile(body, "speech_request.py", "exec")
    assert body.count(envpatches.DRAMA3_HISTORY_TAG) == 2
    assert repr(envpatches.DRAMA3_HISTORY_MARK) in body
    assert "            if transcript.startswith(history_mark)\n" in body
    assert "            if not transcript.startswith(history_mark)\n" in body
    assert "                history=history,  " in body
    again = subprocess.run([sys.executable, str(HISTORY_SCRIPT), str(env)],
                           capture_output=True, text=True, timeout=60)
    assert again.returncode == 0 and again.stdout.count("ALREADY_PATCHED ") == 2


def test_drama3_history_refuses_a_drifted_anchor_and_writes_nothing(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    target = env / DRAMA3_PACKAGE_REL / "speech_request.py"
    drifted = target.read_text(encoding="utf-8").replace("strict=True", "strict=False")
    target.write_text(drifted, encoding="utf-8")
    done = subprocess.run([sys.executable, str(HISTORY_SCRIPT), str(env)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "ANCHOR_NOT_FOUND" in done.stderr
    assert target.read_text(encoding="utf-8") == drifted
    assert not (env / DRAMA3_PACKAGE_REL / "prompt.py.orig").exists()


CODES_SCRIPT = envpatches.TTS_SCRIPTS_DIR / envpatches.DRAMA3_CODES_OUT_SCRIPT


def test_drama3_codes_out_writes_each_requests_codes_where_narrator_reads_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    env = make_020_env(tmp_path)
    done = subprocess.run([sys.executable, str(CODES_SCRIPT), str(env)],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    body = (env / DRAMA3_PACKAGE_REL / "request_builders.py").read_text(encoding="utf-8")
    compile(body, "request_builders.py", "exec")
    assert body.count(envpatches.DRAMA3_CODES_OUT_TAG) == 3
    assert envpatches.DRAMA3_CODES_DIR_ENV in body
    # The writer on its own: frames [T, 1 + 10] -> int16 [10, T] under the request id.
    start = body.index("def _crucible_write_codes")
    end = body.index("class Drama3ResultAdapter")
    scope = {"os": __import__("os"), "torch": torch}
    exec(body[start:end], scope)
    out = tmp_path / "codes"
    monkeypatch.setenv(envpatches.DRAMA3_CODES_DIR_ENV, str(out))
    frames = torch.arange(3 * 11, dtype=torch.int64).reshape(3, 11)
    scope["_crucible_write_codes"]("speech-1/x", frames)
    import numpy as np
    saved = np.load(out / "speech-1_x.npy")
    assert saved.dtype == np.int16 and saved.shape == (10, 3)
    assert (saved == frames[:, 1:].T.numpy()).all()
    monkeypatch.delenv(envpatches.DRAMA3_CODES_DIR_ENV)
    scope["_crucible_write_codes"]("speech-2", frames)
    assert not (out / "speech-2.npy").exists()
    again = subprocess.run([sys.executable, str(CODES_SCRIPT), str(env)],
                           capture_output=True, text=True, timeout=60)
    assert again.returncode == 0 and "ALREADY_PATCHED " in again.stdout


KEY_SCRIPT = envpatches.TTS_SCRIPTS_DIR / envpatches.DRAMA3_CODES_KEY_SCRIPT


def test_drama3_codes_key_lets_a_request_name_its_codes(tmp_path: Path) -> None:
    env = make_020_env(tmp_path)
    run = lambda script: subprocess.run([sys.executable, str(script), str(env)],  # noqa: E731
                                        capture_output=True, text=True, timeout=60)
    refused = run(KEY_SCRIPT)
    assert refused.returncode == 2 and "REQUIRES_CODES_OUT" in refused.stderr
    for script in (HISTORY_SCRIPT, CODES_SCRIPT, KEY_SCRIPT):
        done = run(script)
        assert done.returncode == 0, done.stderr
    request = (env / DRAMA3_PACKAGE_REL / "speech_request.py").read_text(encoding="utf-8")
    result = (env / DRAMA3_PACKAGE_REL / "request_builders.py").read_text(encoding="utf-8")
    compile(request, "speech_request.py", "exec")
    compile(result, "request_builders.py", "exec")
    assert request.count(envpatches.DRAMA3_CODES_KEY_TAG) == 1
    assert "'[crucible-codes-key] '" in request
    assert '"key-" + _crucible_text[len(' in result
    again = run(KEY_SCRIPT)
    assert again.returncode == 0 and again.stdout.count("ALREADY_PATCHED ") == 2


def test_the_codes_key_reference_passes_the_real_speech_service(tmp_path: Path) -> None:
    """The v1 key (stage_params) was refused HTTP 400 by sglang-omni's speech service for
    Drama 3 on owens-pc; the v2 key reference passes its field check and its reference
    model, run against the 0.2.0 sources."""
    import os
    root = Path(os.environ.get("SGLANG_OMNI_SRC", "") or "/nonexistent")
    if not (root / "sglang_omni" / "serve" / "speech_service.py").is_file():
        pytest.skip("set SGLANG_OMNI_SRC to an unpacked sglang-omni 0.2.0 to run this")
    sys.path.insert(0, str(root))
    try:
        from sglang_omni.models.fishaudio_drama3.config import Drama3PipelineConfig
        from sglang_omni.serve.protocol import CreateSpeechRequest
        from sglang_omni.serve.speech_service import SpeechRequestValidator as SpeechService
    except ImportError as exc:
        pytest.skip(f"the speech layer needs packages this box lacks: {exc}")
    finally:
        sys.path.remove(str(root))
    fake = type("S", (), {"supported_speech_fields": Drama3PipelineConfig.supported_speech_fields})()
    body = {"input": "Now.", "max_new_tokens": 10,
            "references": [{"vq_codes": [[0]], "text": "[crucible-codes-key] abc"}]}
    SpeechService.validate_supported_fields(fake, body, CreateSpeechRequest)
    CreateSpeechRequest.model_validate(body)
    with pytest.raises(Exception, match="stage_params is not supported"):
        SpeechService.validate_supported_fields(
            fake, {**body, "stage_params": {"crucible": {"codes_key": "abc"}}},
            CreateSpeechRequest)

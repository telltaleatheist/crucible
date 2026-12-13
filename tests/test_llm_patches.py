from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest

from crucible import cli, envpatches, jobenv
from crucible.engines import EngineError, decide_reading
from crucible.engines.mlx_lm import REQUIRED_FLAGS, MlxLmEngine

from .conftest import FAKE_BACKEND, FAKE_MAC_BACKEND

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mlx_lm_0.31.3_server.py.txt"
SERVER_SHA256 = "cdfcb4ac848636f9927851a0ec7a951584526530cb7832ba58049e4a9144db8b"
SCRIPT = envpatches.LLM_SCRIPTS_DIR / envpatches.MLX_LM_TOP_LOGPROBS.script
PATCH = envpatches.MLX_LM_TOP_LOGPROBS
GEN_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mlx_lm_0.31.3_generate.py.txt"
GEN_SHA256 = "270778ad53eaca55a8533d82e6752660fe5d2605c4aa0879b48a50a91f69345f"
FP32 = envpatches.MLX_LM_FP32_LOGPROBS
TOK_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mlx_lm_0.31.3_tokenizer_utils.py.txt"
TOK_SHA256 = "25784bb03c922d0d7832ce6c66a6cd4eb3a4820b6c5a8e583dedb63a018fb56a"
QWEN3_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mlx_lm_0.31.3_models_qwen3.py.txt"
QWEN3_SHA256 = "2284df96ecb669109b281df4534470b18f285aa9a5e41735ad682f601f93c639"
BARE = envpatches.MLX_LM_QWEN3_BARE_CHECKPOINT
BARE_SCRIPT = envpatches.LLM_SCRIPTS_DIR / BARE.script
DETOK = envpatches.MLX_LM_DETOKENIZER_TOKENMAP
DETOK_SCRIPT = envpatches.LLM_SCRIPTS_DIR / DETOK.script
FP32_SCRIPT = envpatches.LLM_SCRIPTS_DIR / FP32.script
MLX_ARGS = [
    "--decode-concurrency", "16", "--prompt-concurrency", "4", "--prompt-cache-size", "10",
    "--prefill-step-size", "768",
]
MAC_PINS = jobenv.recipe_pins(jobenv.recipe_for(jobenv.llm_env("mlx-darwin")))
CUDA_PINS = jobenv.recipe_pins(jobenv.recipe_for(jobenv.llm_env("cuda-linux")))
ALL_SCRIPTS = tuple(
    envpatches.LLM_SCRIPTS_DIR / patch.script for patch in envpatches.LLM_PATCHES
)
ALL_IDS = [patch.id for patch in envpatches.LLM_PATCHES]
ITEMS = envpatches.MLX_LM_DECIDE_ITEMS
ITEMS_HELPER = envpatches.MLX_LM_DECIDE_ITEMS_HELPER
ITEMS_SCRIPT = envpatches.LLM_SCRIPTS_DIR / ITEMS.script
ITEMS_HELPER_SCRIPT = envpatches.LLM_SCRIPTS_DIR / ITEMS_HELPER.script


def pristine() -> str:
    """Stock mlx-lm 0.31.3's mlx_lm/server.py, whole, as pip installs it."""
    return FIXTURE.read_text(encoding="utf-8").replace("\r\n", "\n")


def pristine_generate() -> str:
    return GEN_FIXTURE.read_text(encoding="utf-8").replace("\r\n", "\n")


def pristine_tokenizer_utils() -> str:
    return TOK_FIXTURE.read_text(encoding="utf-8").replace("\r\n", "\n")


def pristine_qwen3() -> str:
    return QWEN3_FIXTURE.read_text(encoding="utf-8").replace("\r\n", "\n")


def write_mlx_lm(
    package: Path,
    server_text: str,
    generate_text: str | None = None,
    version: str = "0.31.3",
) -> None:
    package.mkdir(parents=True)
    files = {
        "server.py": server_text,
        "generate.py": pristine_generate() if generate_text is None else generate_text,
        "tokenizer_utils.py": pristine_tokenizer_utils(),
        "_version.py": f'# Copyright\n\n__version__ = "{version}"\n',
    }
    for name, body in files.items():
        with open(package / name, "w", encoding="utf-8", newline="") as handle:
            handle.write(body)
    (package / "models").mkdir()
    with open(package / "models" / "qwen3.py", "w", encoding="utf-8", newline="") as handle:
        handle.write(pristine_qwen3())


def make_env(
    root: Path,
    server_text: str | None = None,
    generate_text: str | None = None,
    version: str = "0.31.3",
) -> Path:
    env = root / "llm-env"
    write_mlx_lm(
        env / "lib" / "python3.11" / "site-packages" / "mlx_lm",
        pristine() if server_text is None else server_text,
        generate_text,
        version,
    )
    (env / "bin").mkdir()
    (env / "bin" / "python").write_text("", encoding="utf-8")
    return env


def server_of(env: Path) -> Path:
    return env / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "server.py"


def generate_of(env: Path) -> Path:
    return env / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "generate.py"


def run_script(env: Path, script: Path = SCRIPT) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), str(env)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def patch_all(env: Path) -> None:
    for script in ALL_SCRIPTS:
        done = run_script(env, script)
        assert done.returncode == 0, done.stderr


def _script_namespace(script: Path = SCRIPT) -> dict:
    namespace: dict = {"__name__": script.stem}
    exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), namespace)
    return namespace


def test_the_fixture_is_the_stock_validator() -> None:
    raw = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == SERVER_SHA256
    text = pristine()
    assert text.count(PATCH.absent_marker) == 1
    assert PATCH.marker not in text


def test_the_applier_raises_the_cap_to_40_and_keeps_a_snapshot(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    done = run_script(env)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("PATCHED ")
    text = server_of(env).read_text(encoding="utf-8")
    assert text.count(PATCH.marker) == 1
    assert PATCH.absent_marker not in text
    script = _script_namespace()
    assert text.replace(script["NEW"], script["OLD"]) == pristine()
    assert Path(str(server_of(env)) + ".orig").read_text(encoding="utf-8") == pristine()
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(PATCH,))
    assert row["status"] == envpatches.APPLIED


def test_the_applier_is_idempotent(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    assert run_script(env).returncode == 0
    once = server_of(env).read_bytes()
    again = run_script(env)
    assert again.returncode == 0, again.stderr
    assert again.stdout.startswith("ALREADY_PATCHED ")
    assert server_of(env).read_bytes() == once


def test_a_moved_anchor_is_refused_by_name_and_touches_nothing(tmp_path: Path) -> None:
    moved = pristine().replace("max_val=11, whitelist=[-1]", "max_val=20, whitelist=[-1]")
    env = make_env(tmp_path, moved)
    done = run_script(env)
    assert done.returncode == 2
    assert "ANCHOR_NOT_FOUND" in done.stderr
    assert server_of(env).read_text(encoding="utf-8") == moved
    assert not Path(str(server_of(env)) + ".orig").exists()
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(PATCH,))
    assert row["status"] == envpatches.MISSING


def test_no_server_py_is_refused_by_name(tmp_path: Path) -> None:
    done = run_script(tmp_path / "nothing-here")
    assert done.returncode != 0
    assert "NOT_FOUND" in done.stderr


def test_the_script_and_the_table_name_the_same_strings() -> None:
    namespace = _script_namespace()
    assert namespace["REL"] == PATCH.rel_path
    assert namespace["MARKER"] == PATCH.marker
    assert namespace["ABSENT_MARKER"] == PATCH.absent_marker
    assert PATCH.marker in namespace["NEW"]
    assert namespace["OLD"].strip() == PATCH.absent_marker


def test_only_the_llm_rvc_and_tts_envs_carry_patches() -> None:
    # rvc carries the deepspeed stub resemble-enhance imports (CRU-79).
    assert envpatches.patched_job_types() == ("llm", "rvc", "tts")
    assert envpatches.patches_for("asr") is None
    assert envpatches.check("asr", Path("nowhere"), {}) == []


def test_the_patch_is_selected_by_the_recipe_not_by_a_backend_name(tmp_path: Path) -> None:
    assert PATCH.distribution in MAC_PINS
    assert PATCH.distribution not in CUDA_PINS
    env = make_env(tmp_path)
    assert FP32.distribution in MAC_PINS and FP32.distribution not in CUDA_PINS
    for pins in (CUDA_PINS, {}):
        rows = envpatches.check("llm", env, pins)
        assert [row["status"] for row in rows] == [envpatches.NOT_APPLICABLE] * len(ALL_IDS)
        assert [
            row["status"] for row in envpatches.apply("llm", env, Path(sys.executable), pins)
        ] == [envpatches.NOT_APPLICABLE] * len(ALL_IDS)
        assert server_of(env).read_text(encoding="utf-8") == pristine()
        assert generate_of(env).read_text(encoding="utf-8") == pristine_generate()


def test_apply_through_the_registry_patches_and_proves_it(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    said: list[str] = []
    rows = envpatches.apply("llm", env, Path(sys.executable), MAC_PINS, on_line=said.append)
    assert [row["id"] for row in rows] == ALL_IDS
    assert [row["status"] for row in rows] == [envpatches.APPLIED] * len(ALL_IDS)
    assert sum(line.startswith("PATCHED") for line in said) == len(ALL_IDS)


def _llm_install_ready(home: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[jobenv.EnvSpec, Path]:
    spec = jobenv.llm_env("mlx-darwin")
    directory = jobenv.env_dir(home, spec)
    (directory / "bin").mkdir(parents=True)
    (directory / "bin" / "python").write_text("", encoding="utf-8")
    recipe = jobenv.recipe_for(spec)
    jobenv._write_stamp(
        home, spec, "mlx-darwin", recipe=recipe, python_version="3.11.16",
        seconds=1.0, references=jobenv.recipe_direct_references(recipe),
    )
    monkeypatch.setattr(
        jobenv, "plan_install",
        lambda *a, **k: jobenv.EnvPlan(jobenv.PLAN_RECIPE, "test: the recipe moved"),
    )
    monkeypatch.setattr(jobenv, "_run", lambda command, failure, on_line: None)
    monkeypatch.setattr(jobenv, "env_status", lambda *a, **k: "status")
    return spec, directory


def test_install_env_applies_the_llm_table_before_the_stamp(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, directory = _llm_install_ready(home, monkeypatch)
    seen: list[tuple[str, Path, dict]] = []
    monkeypatch.setattr(
        envpatches, "apply",
        lambda job_type, env_dir, python, pins, **k: seen.append((job_type, env_dir, pins)) or [],
    )
    jobenv.install_env(home, spec, "mlx-darwin")
    assert [(job, env) for job, env, _ in seen] == [("llm", directory)]
    assert seen[0][2]["mlx-lm"] == "0.31.3"


def test_an_llm_patch_that_will_not_go_in_leaves_no_new_stamp(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _ = _llm_install_ready(home, monkeypatch)
    stamp = jobenv.stamp_path(home, spec)
    before = stamp.read_bytes()

    def refuse(*a, **k):
        raise envpatches.PatchError("mlx-lm-top-logprobs-40: ANCHOR_NOT_FOUND")

    monkeypatch.setattr(envpatches, "apply", refuse)
    with pytest.raises(jobenv.EnvError) as caught:
        jobenv.install_env(home, spec, "mlx-darwin")
    assert "ANCHOR_NOT_FOUND" in str(caught.value)
    assert stamp.read_bytes() == before


def test_the_engine_states_40_and_the_door_reads_40() -> None:
    assert MlxLmEngine.max_logprobs == 40
    reading = decide_reading("mlx-lm")
    assert reading.served is True
    assert reading.max_logprobs == 40
    assert "mlx-lm-top-logprobs-40" in reading.basis


def test_an_unpatched_env_is_refused_at_engine_start(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    engine = MlxLmEngine(python=env / "bin" / "python", log_path=tmp_path / "e.log")
    with pytest.raises(EngineError) as caught:
        engine.start(tmp_path / "weights", "m", 0, MLX_ARGS)
    message = str(caught.value)
    assert message.startswith("llm_env_unpatched:")
    assert "mlx-lm-top-logprobs-40 is missing" in message
    assert "crucible env patch llm" in message
    assert not (tmp_path / "e.log").exists(), "nothing was spawned"


def test_an_env_without_the_fp32_patch_is_refused_at_engine_start(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    assert run_script(env).returncode == 0
    engine = MlxLmEngine(python=env / "bin" / "python", log_path=tmp_path / "e.log")
    with pytest.raises(EngineError) as caught:
        engine.start(tmp_path / "weights", "m", 0, MLX_ARGS)
    message = str(caught.value)
    assert message.startswith("llm_env_unpatched:")
    assert "mlx-lm-fp32-logprobs is missing" in message
    assert not (tmp_path / "e.log").exists(), "nothing was spawned"


def test_a_patched_env_passes_the_gate(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    patch_all(env)
    engine = MlxLmEngine(python=env / "bin" / "python", log_path=tmp_path / "e.log")
    with pytest.raises(EngineError) as caught:
        engine.start(tmp_path / "no-weights", "m", 0, MLX_ARGS)
    assert "no model directory" in str(caught.value)


def test_an_argv_without_a_prefill_step_is_refused_at_engine_start(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    patch_all(env)
    args = list(MLX_ARGS)
    at = args.index("--prefill-step-size")
    del args[at : at + 2]
    engine = MlxLmEngine(python=env / "bin" / "python", log_path=tmp_path / "e.log")
    with pytest.raises(EngineError) as caught:
        engine.start(tmp_path / "weights", "m", 0, args)
    assert str(caught.value).startswith("mlx_lm_prefill_step_unset:")
    assert not (tmp_path / "e.log").exists(), "nothing was spawned"


@pytest.mark.parametrize("missing", REQUIRED_FLAGS)
def test_an_argv_that_does_not_state_its_batch_is_refused_at_engine_start(
    tmp_path: Path, missing: str
) -> None:
    env = make_env(tmp_path)
    patch_all(env)
    args = list(MLX_ARGS)
    at = args.index(missing)
    del args[at : at + 2]
    engine = MlxLmEngine(python=env / "bin" / "python", log_path=tmp_path / "e.log")
    with pytest.raises(EngineError) as caught:
        engine.start(tmp_path / "weights", "m", 0, args)
    message = str(caught.value)
    assert message.startswith("mlx_lm_flags_unstated:")
    assert missing in message
    assert not (tmp_path / "e.log").exists(), "nothing was spawned"


def test_the_generate_fixture_is_the_stock_file() -> None:
    raw = GEN_FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == GEN_SHA256
    text = pristine_generate()
    assert text.count(FP32.absent_marker) == 3
    assert FP32.marker not in text


def test_the_fp32_applier_patches_every_returned_site_and_keeps_a_snapshot(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    done = run_script(env, FP32_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("PATCHED ")
    text = generate_of(env).read_text(encoding="utf-8")
    assert text.count(FP32.marker) == 1
    assert FP32.absent_marker not in text
    assert text.count("logprobs, returned = _crucible_logprobs(logits, None)") == 1
    assert text.count("logprobs, returned = _crucible_logprobs(logits, -1)") == 2
    assert "return sampled, returned.squeeze(0)" in text
    assert "return y, returned" in text
    assert "self._next_logprobs = list(returned)" in text
    assert "sampled = sampler(logprobs)" in text
    assert "y = sampler(logprobs)" in text
    assert "sampled = sample_sampler(logprobs[e : e + 1])" in text
    assert "sampled = self.fallback_sampler(logprobs)" in text
    script = _script_namespace(FP32_SCRIPT)
    undone = text
    for old, new in [(script["HELPER_ANCHOR"], script["HELPER"])] + list(script["EDITS"]):
        undone = undone.replace(new, old)
    assert undone == pristine_generate()
    assert Path(str(generate_of(env)) + ".orig").read_text(encoding="utf-8") == (
        pristine_generate()
    )
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(FP32,))
    assert row["status"] == envpatches.APPLIED
    compile(text, "generate.py", "exec")


def test_the_fp32_applier_is_idempotent(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    assert run_script(env, FP32_SCRIPT).returncode == 0
    once = generate_of(env).read_bytes()
    again = run_script(env, FP32_SCRIPT)
    assert again.returncode == 0, again.stderr
    assert again.stdout.startswith("ALREADY_PATCHED ")
    assert generate_of(env).read_bytes() == once


def test_the_fp32_applier_refuses_another_mlx_lm_version(tmp_path: Path) -> None:
    env = make_env(tmp_path, version="0.31.4")
    done = run_script(env, FP32_SCRIPT)
    assert done.returncode == 2
    assert "VERSION_MISMATCH" in done.stderr
    assert generate_of(env).read_text(encoding="utf-8") == pristine_generate()
    assert not Path(str(generate_of(env)) + ".orig").exists()


def test_the_fp32_applier_writes_nothing_when_one_site_moved(tmp_path: Path) -> None:
    moved = pristine_generate().replace(
        "        self._next_logprobs = list(logprobs)\n",
        "        self._next_logprobs = [lp for lp in logprobs]\n",
    )
    env = make_env(tmp_path, generate_text=moved)
    done = run_script(env, FP32_SCRIPT)
    assert done.returncode == 2
    assert "ANCHOR_NOT_FOUND" in done.stderr
    assert generate_of(env).read_text(encoding="utf-8") == moved
    assert not Path(str(generate_of(env)) + ".orig").exists()
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(FP32,))
    assert row["status"] == envpatches.MISSING


def test_a_surviving_stock_site_reads_stale_not_applied(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    assert run_script(env, FP32_SCRIPT).returncode == 0
    text = generate_of(env).read_text(encoding="utf-8")
    text += "\nlogprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)\n"
    generate_of(env).write_text(text, encoding="utf-8")
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(FP32,))
    assert row["status"] == envpatches.STALE


def test_the_fp32_script_and_the_table_name_the_same_strings() -> None:
    namespace = _script_namespace(FP32_SCRIPT)
    assert namespace["REL"] == FP32.rel_path
    assert namespace["MARKER"] == FP32.marker
    assert namespace["ABSENT_MARKER"] == FP32.absent_marker
    assert FP32.marker in namespace["HELPER"]
    assert FP32.absent_marker not in namespace["HELPER"]
    assert all(FP32.absent_marker not in new for _, new in namespace["EDITS"])
    assert namespace["EXPECTED_VERSION"] == MAC_PINS["mlx-lm"]


def _mac(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli.common, "detect_backend", lambda: FAKE_MAC_BACKEND)


def _mac_llm_env(home: Path, server_text: str) -> Path:
    env = jobenv.env_dir(home, jobenv.llm_env("mlx-darwin"))
    write_mlx_lm(env / "lib" / "python3.11" / "site-packages" / "mlx_lm", server_text)
    return env


def _doctor(capsys: pytest.CaptureFixture[str]) -> dict:
    cli.main(["doctor", "--json"])
    return json.loads(capsys.readouterr().out)


def test_doctor_reports_an_unpatched_mac_llm_env_as_a_problem(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _mac(monkeypatch)
    assert cli.main(["init", "--enable-llm"]) == 0
    capsys.readouterr()
    _mac_llm_env(home, pristine())
    report = _doctor(capsys)
    rows = {row["id"]: row for row in report["llm_patches"]}
    assert set(rows) == set(ALL_IDS)
    assert all(row["status"] == "missing" for row in rows.values())
    assert any(p.startswith("llm_patch[mlx-lm-top-logprobs-40]: missing") for p in report["problems"])
    assert any(p.startswith("llm_patch[mlx-lm-fp32-logprobs]: missing") for p in report["problems"])


def test_doctor_reports_a_patched_mac_llm_env_as_sound(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _mac(monkeypatch)
    assert cli.main(["init", "--enable-llm"]) == 0
    capsys.readouterr()
    env = _mac_llm_env(home, pristine())
    (env / "bin").mkdir()
    (env / "bin" / "python").write_text("", encoding="utf-8")
    patch_all(env)
    report = _doctor(capsys)
    assert [row["status"] for row in report["llm_patches"]] == ["applied"] * len(ALL_IDS)
    assert not any("llm_patch" in p for p in report["problems"])


def test_doctor_says_not_applicable_on_cuda_linux(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli.common, "detect_backend", lambda: FAKE_BACKEND)
    assert cli.main(["init", "--enable-llm"]) == 0
    capsys.readouterr()
    report = _doctor(capsys)
    assert [row["status"] for row in report["llm_patches"]] == (
        ["not_applicable"] * len(ALL_IDS)
    )
    assert not any("llm_patch" in p for p in report["problems"])


def test_doctor_does_not_repeat_a_missing_env_as_a_patch_problem(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _mac(monkeypatch)
    assert cli.main(["init", "--enable-llm"]) == 0
    capsys.readouterr()
    report = _doctor(capsys)
    assert [row["status"] for row in report["llm_patches"]] == ["no_env"] * len(ALL_IDS)
    assert not any("llm_patch" in p for p in report["problems"])


def test_env_patch_llm_applies_and_exits_zero(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _mac(monkeypatch)
    assert cli.main(["init", "--enable-llm"]) == 0
    env = _mac_llm_env(home, pristine())
    python = jobenv.env_python(home, jobenv.llm_env("mlx-darwin"))
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    real = envpatches._run_script
    monkeypatch.setattr(
        envpatches, "_run_script", lambda argv: real([sys.executable, *argv[1:]])
    )
    capsys.readouterr()
    assert cli.main(["env", "patch", "llm"]) == 0
    out = capsys.readouterr().out
    assert "llm patch (mlx-lm-top-logprobs-40): applied" in out
    for patch_id in ALL_IDS:
        assert f"llm patch ({patch_id}): applied" in out
    assert PATCH.marker in server_of(env).read_text(encoding="utf-8")
    assert FP32.marker in generate_of(env).read_text(encoding="utf-8")


def test_env_patch_llm_refuses_by_name_when_the_anchor_moved(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _mac(monkeypatch)
    assert cli.main(["init", "--enable-llm"]) == 0
    _mac_llm_env(home, pristine().replace("max_val=11,", "max_val=12,"))
    python = jobenv.env_python(home, jobenv.llm_env("mlx-darwin"))
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    real = envpatches._run_script
    monkeypatch.setattr(
        envpatches, "_run_script", lambda argv: real([sys.executable, *argv[1:]])
    )
    capsys.readouterr()
    assert cli.main(["env", "patch", "llm"]) == 1
    err = capsys.readouterr().err
    assert "env_patch_failed" in err
    assert "ANCHOR_NOT_FOUND" in err


def test_env_patch_llm_with_no_env_has_nothing_to_do(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _mac(monkeypatch)
    assert cli.main(["init", "--enable-llm"]) == 0
    capsys.readouterr()
    assert cli.main(["env", "patch", "llm"]) == 0
    assert "nothing to patch" in capsys.readouterr().out


def helper_of(env: Path) -> Path:
    return env / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "_crucible_items.py"


def test_the_items_applier_adds_the_route_and_the_job_and_keeps_a_snapshot(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    done = run_script(env, ITEMS_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("PATCHED ")
    text = server_of(env).read_text(encoding="utf-8")
    assert text.count(ITEMS.marker) == 1
    assert text.count("_crucible_items.mlx_lm_serve_http(self)") == 1
    assert '"MlxLmItemsJob"' in text and "drain_batch = True" in text
    assert Path(str(server_of(env)) + ".orig").read_text(encoding="utf-8") == pristine()
    again = run_script(env, ITEMS_SCRIPT)
    assert again.stdout.startswith("ALREADY_PATCHED ")
    assert server_of(env).read_text(encoding="utf-8") == text
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(ITEMS,))
    assert row["status"] == envpatches.APPLIED


def test_the_items_applier_writes_nothing_when_an_anchor_moved(tmp_path: Path) -> None:
    moved = pristine().replace("# We got a request", "# A request arrived")
    env = make_env(tmp_path, moved)
    done = run_script(env, ITEMS_SCRIPT)
    assert done.returncode == 2 and "ANCHOR_NOT_FOUND" in done.stderr
    assert server_of(env).read_text(encoding="utf-8") == moved


def test_the_helper_is_items_forward_verbatim_and_placed_once(tmp_path: Path) -> None:
    from crucible.engines import items_forward

    env = make_env(tmp_path)
    done = run_script(env, ITEMS_HELPER_SCRIPT)
    assert done.returncode == 0 and done.stdout.startswith("PATCHED ")
    assert helper_of(env).read_bytes() == Path(items_forward.__file__).read_bytes()
    assert run_script(env, ITEMS_HELPER_SCRIPT).stdout.startswith("ALREADY_PATCHED ")
    assert ITEMS_HELPER.marker == f"ITEMS_VERSION = {items_forward.ITEMS_VERSION}"
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(ITEMS_HELPER,))
    assert row["status"] == envpatches.APPLIED


def _older_four(env: Path) -> None:
    for patch in envpatches.LLM_PATCHES:
        if patch not in envpatches.SELF_APPLIED_LLM_PATCHES:
            assert run_script(env, envpatches.LLM_SCRIPTS_DIR / patch.script).returncode == 0


def _scripts_with_this_python(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    ran: list[list[str]] = []

    def run(argv: list[str]) -> subprocess.CompletedProcess:
        ran.append(argv)
        return subprocess.run(
            [sys.executable, *argv[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=60, check=False,
        )

    monkeypatch.setattr(envpatches, "_run_script", run)
    return ran


def test_the_engine_applies_the_items_patches_itself_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(tmp_path)
    _older_four(env)
    ran = _scripts_with_this_python(monkeypatch)
    engine = MlxLmEngine(python=env / "bin" / "python", log_path=tmp_path / "e.log")
    with pytest.raises(EngineError) as caught:
        engine.start(tmp_path / "no-weights", "m", 0, MLX_ARGS)
    assert "no model directory" in str(caught.value)
    assert [Path(argv[1]).name for argv in ran] == [
        ITEMS.script, ITEMS_HELPER.script, DETOK.script,
        envpatches.MLX_LM_STRUCTURED_OUTPUT_HELPER.script,
        envpatches.MLX_LM_STRUCTURED_OUTPUT.script,
        BARE.script,
        envpatches.MLX_LM_TOOLS_ONLY_WHEN_SENT.script,
        envpatches.MLX_LM_TOOL_CALL_ENDS_REASONING.script,
    ]
    assert ITEMS.marker in server_of(env).read_text(encoding="utf-8")
    assert helper_of(env).is_file()


def test_an_items_patch_that_will_not_go_in_is_refused_by_name_at_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(tmp_path, pristine().replace("# We got a request", "# A request arrived"))
    _older_four(env)
    _scripts_with_this_python(monkeypatch)
    engine = MlxLmEngine(python=env / "bin" / "python", log_path=tmp_path / "e.log")
    with pytest.raises(EngineError) as caught:
        engine.start(tmp_path / "weights", "m", 0, MLX_ARGS)
    message = str(caught.value)
    assert message.startswith("llm_env_unpatched:") and "mlx-lm-decide-items" in message
    assert "crucible env patch llm" in message
    assert not (tmp_path / "e.log").exists(), "nothing was spawned"


def qwen3_of(env: Path) -> Path:
    return env / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "models" / "qwen3.py"


def test_the_qwen3_fixture_is_the_stock_file() -> None:
    raw = QWEN3_FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == QWEN3_SHA256
    assert BARE.marker not in pristine_qwen3()


def _sanitize(text: str, tied: bool) -> Callable[[dict], dict]:
    """The patched Model.sanitize, run on its own: no mlx is needed for a dict of names."""
    body = text[text.index("    def sanitize(self, weights):"):text.index("    def shard(")]
    namespace: dict = {}
    exec("class Model:\n" + body, namespace)
    model = namespace["Model"]()
    model.args = SimpleNamespace(tie_word_embeddings=tied)
    return model.sanitize


def test_the_bare_checkpoint_applier_reads_qwen3_embedding_s_layout(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    done = run_script(env, BARE_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("PATCHED ")
    text = qwen3_of(env).read_text(encoding="utf-8")
    assert text.count(BARE.marker) == 1
    assert Path(str(qwen3_of(env)) + ".orig").read_text(encoding="utf-8") == pristine_qwen3()
    again = run_script(env, BARE_SCRIPT)
    assert again.stdout.startswith("ALREADY_PATCHED ")
    untied = _sanitize(text, tied=False)
    bare = {"embed_tokens.weight": "E", "norm.weight": "N", "layers.0.mlp.up_proj.weight": "U"}
    assert untied(dict(bare)) == {
        "model.embed_tokens.weight": "E", "model.norm.weight": "N",
        "model.layers.0.mlp.up_proj.weight": "U", "lm_head.weight": "E",
    }, "prefixed, and the head given the input embeddings"
    chat = {"model.embed_tokens.weight": "E", "lm_head.weight": "H"}
    assert untied(dict(chat)) == chat, "a checkpoint with the prefix loads as before"
    assert _sanitize(text, tied=True)(dict(bare)) == {
        "model.embed_tokens.weight": "E", "model.norm.weight": "N",
        "model.layers.0.mlp.up_proj.weight": "U",
    }
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(BARE,))
    assert row["status"] == envpatches.APPLIED


def test_the_bare_checkpoint_applier_writes_nothing_when_sanitize_moved(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    moved = pristine_qwen3().replace("    def sanitize(self, weights):\n", "    def sanitize(self, w):\n")
    with open(qwen3_of(env), "w", encoding="utf-8", newline="") as handle:
        handle.write(moved)
    done = run_script(env, BARE_SCRIPT)
    assert done.returncode == 2 and "ANCHOR_NOT_FOUND" in done.stderr
    assert qwen3_of(env).read_text(encoding="utf-8") == moved


def tokenizer_utils_of(env: Path) -> Path:
    return env / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "tokenizer_utils.py"


def test_the_tokenizer_utils_fixture_is_the_stock_file() -> None:
    raw = TOK_FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == TOK_SHA256
    text = pristine_tokenizer_utils()
    assert text.count(DETOK.absent_marker) == 2
    assert DETOK.marker not in text


def test_the_detokenizer_applier_builds_the_table_once_and_keeps_a_snapshot(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path)
    done = run_script(env, DETOK_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("PATCHED ")
    text = tokenizer_utils_of(env).read_text(encoding="utf-8")
    assert DETOK.absent_marker not in text
    assert text.count("self.tokenmap = _crucible_tokenmap(") == 2
    assert text.count("def _crucible_tokenmap(") == 1
    snapshot = Path(str(tokenizer_utils_of(env)) + ".orig").read_text(encoding="utf-8")
    assert snapshot == pristine_tokenizer_utils()
    again = run_script(env, DETOK_SCRIPT)
    assert again.stdout.startswith("ALREADY_PATCHED ")
    assert tokenizer_utils_of(env).read_text(encoding="utf-8") == text
    [row] = envpatches.check_patches(env, MAC_PINS, patches=(DETOK,))
    assert row["status"] == envpatches.APPLIED


def test_the_detokenizer_applier_writes_nothing_when_a_site_moved(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    moved = pristine_tokenizer_utils().replace(
        "        self.tokenmap = [None] * len(tokenizer.vocab)\n",
        "        self.tokenmap = [None] * len(tokenizer.get_vocab())\n",
    )
    assert moved != pristine_tokenizer_utils()
    with open(tokenizer_utils_of(env), "w", encoding="utf-8", newline="") as handle:
        handle.write(moved)
    done = run_script(env, DETOK_SCRIPT)
    assert done.returncode == 2 and "ANCHOR_NOT_FOUND" in done.stderr
    assert tokenizer_utils_of(env).read_text(encoding="utf-8") == moved


class _CountingTokenizer:
    """A wrapper-shaped tokenizer whose `vocab` is a fresh dict on every read,
    as a fast HF tokenizer's is."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = vocab
        self.reads = 0

    @property
    def vocab(self) -> dict[str, int]:
        self.reads += 1
        return dict(self._vocab)


def test_the_patched_table_is_the_stock_table_and_is_built_once() -> None:
    helpers: dict = {}
    namespace = _script_namespace(DETOK_SCRIPT)
    exec(namespace["HELPER"].replace(namespace["HELPER_ANCHOR"], "\n"), helpers)
    vocab = {"a": 2, "<0x41>": 0, "bc": 1, "\u2581d": 3}
    stock_bpe: list = [None] * len(vocab)
    for value, tokenid in vocab.items():
        stock_bpe[tokenid] = value
    stock_spm: list = [""] * (max(vocab.values()) + 1)
    for value, tokenid in vocab.items():
        stock_spm[tokenid] = (
            bytes([int(value[3:5], 16)]) if value.startswith("<0x") else value.encode()
        )
    tokenizer = _CountingTokenizer(vocab)
    tables = [
        helpers["_crucible_tokenmap"](
            tokenizer, "_crucible_bpe_tokenmap", helpers["_crucible_bpe_tokenmap"]
        )
        for _ in range(5)
    ]
    assert tables[0] == stock_bpe
    assert all(table is tables[0] for table in tables), "one table, shared"
    assert tokenizer.reads == 1, "the vocabulary was read once, not once per request"
    spm = helpers["_crucible_tokenmap"](
        tokenizer, "_crucible_spm_tokenmap", helpers["_crucible_spm_tokenmap"]
    )
    assert spm == stock_spm and tokenizer.reads == 2


def test_the_detokenizer_script_and_the_table_name_the_same_strings() -> None:
    namespace = _script_namespace(DETOK_SCRIPT)
    assert namespace["MARKER"] == DETOK.marker
    assert namespace["ABSENT_MARKER"] == DETOK.absent_marker
    assert namespace["REL"] == DETOK.rel_path
    assert DETOK in envpatches.SELF_APPLIED_LLM_PATCHES


def _state_machine_of(text: str, has_thinking: bool, tools: bool) -> dict:
    """The patched _make_state_machine, run on its own with a stub tokenizer: the
    transitions it builds, by state."""
    start = text.index("    def _make_state_machine(")
    body = text[start:text.index("    def _is_batchable(", start)]
    namespace: dict = {"SequenceStateMachine": lambda transitions, initial: transitions}
    exec("class ResponseGenerator:\n" + body, namespace)
    generator = namespace["ResponseGenerator"]()
    generator._state_machine_cache = {}
    tokenizer = SimpleNamespace(
        eos_token_ids=[1], convert_ids_to_tokens=lambda t: "<eos>", encode=lambda *a, **k: [],
        has_thinking=has_thinking, think_start_tokens=(2,), think_end_tokens=(3,),
        think_start="<think>", think_end="</think>",
        has_tool_calling=True, tool_call_start_tokens=(4,), tool_call_end_tokens=(5,),
        tool_call_start="<tool_call>", tool_call_end="</tool_call>",
    )
    transitions, _ = generator._make_state_machine(
        "m", tokenizer, [], initial_state="reasoning", tools=tools
    )
    return transitions


def test_a_tool_call_written_while_thinking_ends_the_thinking(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    tools_only = envpatches.LLM_SCRIPTS_DIR / envpatches.MLX_LM_TOOLS_ONLY_WHEN_SENT.script
    ends = envpatches.LLM_SCRIPTS_DIR / envpatches.MLX_LM_TOOL_CALL_ENDS_REASONING.script
    assert run_script(env, tools_only).returncode == 0
    done = run_script(env, ends)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("PATCHED ")
    assert run_script(env, ends).stdout.startswith("ALREADY_PATCHED ")
    text = server_of(env).read_text(encoding="utf-8")
    assert text.count(envpatches.MLX_LM_TOOL_CALL_ENDS_REASONING.marker) == 1

    thinking = _state_machine_of(text, has_thinking=True, tools=True)
    assert ((4,), "tool") in thinking["reasoning"], "<tool_call> leaves the thinking"
    assert ((3,), "normal") in thinking["reasoning"], "</think> still ends it"
    assert ((5,), "normal") in thinking["tool"]
    no_tools = _state_machine_of(text, has_thinking=True, tools=False)
    assert "tool" not in no_tools and ((4,), "tool") not in no_tools["reasoning"]
    assert "reasoning" not in _state_machine_of(text, has_thinking=False, tools=True)

    before = make_env(tmp_path / "before")
    assert run_script(before, tools_only).returncode == 0
    unpatched = _state_machine_of(
        server_of(before).read_text(encoding="utf-8"), has_thinking=True, tools=True
    )
    assert ((4,), "tool") not in unpatched["reasoning"], "the bug: only </think> left it"

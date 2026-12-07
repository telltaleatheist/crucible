from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bump", REPO / "scripts" / "bump.py")
bump = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bump)

# CRU-44: <major>.<features>.<fixes> from the commits after the newest N.0.0.


def test_a_feature_raises_the_middle_number_and_zeroes_the_last() -> None:
    assert bump.version_from(3, []) == "3.0.0"
    assert bump.version_from(3, ["Fix a thing", "Cut 3.0.1", "Docs"]) == "3.0.2"
    assert bump.version_from(3, ["fix", "feat: measure voices", "fix", "fix"]) == "3.1.2"
    assert bump.version_from(3, ["feat(ui): pulse", "feat!: breaking", "x"]) == "3.2.1"
    assert bump.version_from(3, ["Cut 3.1.0"]) == "3.0.0"  # a release commit is not a change
    assert bump.version_from(3, ["features: no", "a feat: not first"]) == "3.0.2"


def _git(work: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=work, text=True)


def test_the_base_is_the_newest_commit_that_set_n_0_0(tmp_path: Path, monkeypatch) -> None:
    work = tmp_path / "repo"
    work.mkdir()
    _git(work, "init", "-q", "-b", "main")
    _git(work, "config", "user.email", "t@example")
    _git(work, "config", "user.name", "t")

    def commit(subject: str, version: str | None = None) -> None:
        if version is not None:
            (work / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
        else:
            (work / "notes.txt").write_text(subject)
        _git(work, "add", "-A")
        _git(work, "commit", "-q", "-m", subject)

    commit("start", "2.0.0")
    commit("a fix")
    commit("Cut 2.0.1", "2.0.1")
    commit("Crucible moves to 3.0.0", "3.0.0")
    monkeypatch.setattr(bump, "REPO", work)
    assert bump.computed_version() == "3.0.0"
    commit("Cut 3.0.0")
    commit("feat: versions from commits")
    assert bump.computed_version() == "3.1.0"
    commit("Fix the pulse")
    assert bump.computed_version() == "3.1.1"

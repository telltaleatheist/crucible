from __future__ import annotations

from pathlib import Path

import pytest

from crucible import modelcard
from crucible.manifests import ManifestError, load_all_manifests, load_manifest, parse_manifest

# CRU-15 / CRU-13: every model says dense or moe, and a block or form can carry a card.

_HEAD = """
[model]
id = "demo-4b"
family = "demo"
params_b = 4
{architecture}
context_default = 8192
trained_context = 32768
modalities = ["text"]

[backends.cuda-linux]
engine = "llama-server"
hf_repo = "someone/demo-4b-gguf"
revision = "0123456789abcdef0123456789abcdef01234567"
engine_args = ["--parallel", "1"]
"""

_ONE = """
file = "demo-4b-Q8_0.gguf"
bits = 8
memory_bytes_estimate = 5_000_000_000
"""

_SPEED = """
[backends.cuda-linux.card.write_alone]
tok_s = 97.5
basis = "measured"
machine = "owens-pc"
date = "2026-12-05"
"""

_RECALL = """
[backends.cuda-linux.card.recall]
tokens = 177661
found = 3
of = 3
basis = "measured"
machine = "owens-pc"
date = "2026-12-05"
"""

_FORMS = """
[[backends.cuda-linux.forms]]
name = "bf16"
bits = 16
file = "demo-4b-BF16.gguf"
memory_bytes_estimate = 9_000_000_000

[backends.cuda-linux.forms.card.write_alone]
tok_s = 30
basis = "measured"
machine = "owens-pc"
date = "2026-12-05"

[[backends.cuda-linux.forms]]
name = "q8_0"
bits = 8
file = "demo-4b-Q8_0.gguf"
memory_bytes_estimate = 5_000_000_000
"""


def _parse(tmp_path: Path, body: str, architecture: str = 'architecture = "dense"'):
    text = _HEAD.format(architecture=architecture) + body
    return parse_manifest(text, tmp_path / "demo-4b.toml", "demo-4b")


def _refused(tmp_path: Path, body: str, architecture: str = 'architecture = "dense"') -> str:
    with pytest.raises(ManifestError) as refused:
        _parse(tmp_path, body, architecture)
    return str(refused.value)


def test_architecture_is_required(tmp_path: Path) -> None:
    assert "missing required key(s) ['architecture']" in _refused(tmp_path, _ONE, "")


def test_architecture_is_dense_or_moe(tmp_path: Path) -> None:
    assert "['dense', 'moe']" in _refused(tmp_path, _ONE, 'architecture = "sparse"')


def test_active_params_is_for_a_moe_only(tmp_path: Path) -> None:
    said = _refused(tmp_path, _ONE, 'architecture = "dense"\nactive_params_b = 1')
    assert "stated on a dense model" in said
    assert "states model.active_params_b" in _refused(tmp_path, _ONE, 'architecture = "moe"')
    assert "below params_b" in _refused(
        tmp_path, _ONE, 'architecture = "moe"\nactive_params_b = 4'
    )
    moe = _parse(tmp_path, _ONE, 'architecture = "moe"\nactive_params_b = 1.5')
    assert (moe.architecture, moe.active_params_b) == ("moe", 1.5)


def test_a_block_card_parses_with_its_figures(tmp_path: Path) -> None:
    card = _parse(tmp_path, _ONE + _SPEED + _RECALL).spec("cuda-linux").card
    assert card is not None
    assert (card.write_alone.tok_s, card.write_alone.basis) == (97.5, "measured")
    assert card.write_at_4 is None
    assert (card.recall.tokens, card.recall.found, card.recall.of) == (177661, 3, 3)
    assert card.to_dict()["write_alone"]["date"] == "2026-12-05"
    assert _parse(tmp_path, _ONE).spec("cuda-linux").card is None


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ('basis = "measured"', 'basis = "guessed"', "is not one of"),
        ('date = "2026-12-05"', 'date = "5 December"', "not an ISO date"),
        ('date = "2026-12-05"', 'date = "2026-13-45"', "not an ISO date"),
        ('machine = "owens-pc"', 'machine = " "', "say which machine"),
        ("tok_s = 97.5", "tok_s = 0", "must be positive"),
        ('machine = "owens-pc"', "", "missing required key(s) ['machine']"),
    ],
)
def test_a_bad_figure_is_refused_by_name(
    old: str, new: str, said: str, tmp_path: Path
) -> None:
    assert said in _refused(tmp_path, _ONE + _SPEED.replace(old, new))


def test_a_recall_cannot_find_more_than_it_hid(tmp_path: Path) -> None:
    assert "found between 0 and of" in _refused(
        tmp_path, _ONE + _RECALL.replace("found = 3", "found = 4")
    )


def test_a_form_owns_its_card(tmp_path: Path) -> None:
    manifest = _parse(tmp_path, _FORMS)
    assert manifest.spec("cuda-linux", "bf16").card.write_alone.tok_s == 30
    assert manifest.spec("cuda-linux", "q8_0").card is None
    assert "stated on a block that has forms" in _refused(tmp_path, _SPEED + _FORMS)


def test_a_figure_states_its_engine_build_and_is_stale_only_when_it_differs(
    tmp_path: Path,
) -> None:
    from crucible import enginebuild

    placed = enginebuild.pinned("llama-server", "cuda-linux")
    current = _parse(tmp_path, _ONE + _SPEED + f'engine_build = "{placed}"\n')
    spec = current.spec("cuda-linux")
    assert spec.card.write_alone.engine_build == placed
    assert modelcard._speed(spec.card.write_alone, spec) == "97.5 (measured)"
    older = _parse(tmp_path, _ONE + _SPEED + 'engine_build = "llama.cpp b1"\n')
    spec = older.spec("cuda-linux")
    assert modelcard._speed(spec.card.write_alone, spec) == "97.5 (measured, stale)"
    unstated = _parse(tmp_path, _ONE + _SPEED).spec("cuda-linux")
    assert modelcard._speed(unstated.card.write_alone, unstated) == "97.5 (measured)"
    assert "does not name a llama-server version" in _refused(
        tmp_path, _ONE + _SPEED + "engine_build = 'last week'\n"
    )


def test_every_shipped_manifest_states_its_architecture() -> None:
    manifests = load_all_manifests()
    assert {m.architecture for m in manifests.values()} == {"dense", "moe"}
    assert [m.id for m in manifests.values() if m.architecture == "moe"] == ["qwen4-35b-a3b"]
    qwen4 = load_manifest("qwen4-35b-a3b")
    assert (qwen4.params_b, qwen4.active_params_b) == (35, 3)
    assert all(m.active_params_b is None for m in manifests.values() if m.id != qwen4.id)


def test_qwen4_cards_carry_the_measured_figures() -> None:
    pc = load_manifest("qwen4-35b-a3b").spec("cuda-linux").card
    mac = load_manifest("qwen4-35b-a3b").spec("mlx-darwin").card
    assert (pc.write_alone.tok_s, pc.write_at_4.tok_s) == (97.5, 187.6)
    assert (pc.recall.found, pc.recall.tokens) == (3, 177661)
    assert (mac.write_alone.tok_s, mac.write_at_4.tok_s, mac.read.tok_s) == (44.9, 95.2, 829)
    assert mac.recall.tokens == 916434
    assert load_manifest("qwen3.8-27b-8bit").spec("mlx-darwin").card.write_alone.tok_s == 18.8


def test_the_models_table_has_a_row_per_model_form_and_backend() -> None:
    rows = modelcard.rows()
    bside = [r for r in rows if r["manifest"].id == "qwen3.5-4b-bside"]
    assert sorted(r["form"] for r in bside if r["kind"] == "cuda-linux") == ["bf16", "q8_0"]
    text = modelcard.render()
    assert "| `qwen4-35b-a3b` | - | cuda-linux | moe | 35B (3B active) |" in text
    assert "3/3 at 916,434 (measured)" in text


def test_models_md_is_what_the_generator_writes() -> None:
    root = Path(__file__).resolve().parent.parent
    assert (root / modelcard.FILE_NAME).read_text(encoding="utf-8") == modelcard.render()

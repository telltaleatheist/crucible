from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import huggingface_hub
import pytest
from fastapi.testclient import TestClient

from crucible import weights
from crucible.backend import CUDA_LINUX, LLAMA_WINDOWS, MLX_DARWIN, Backend, Gpu
from crucible.capabilityclasses import BY_NAME, classes_for_model
from crucible.config import Config
from crucible.manifests import (
    ManifestError,
    aliases_of,
    load_all_manifests,
    load_manifest,
    manifests_dir,
)

from .fake_hub import CHUNK, FakeHub

GIB = 1024 ** 3
BASE = "qwen3.5-9b"
ALIAS = "qwen3.5-9b-vl"
ALIASES = {
    "qwen3.5-9b-vl": "qwen3.5-9b",
    "qwen3.8-27b-4bit-vl": "qwen3.8-27b-4bit",
}
MMPROJ = "mmproj-F16.gguf"

# Every text class reaches down to these since the floor went (docs/VERB-SIZING.md).
SMALL = ("qwen3.5-4b", "qwen3.5-2b", "qwen3.5-0.8b")


def _config(home: Path, backend_kind: str) -> Config:
    home.mkdir(parents=True, exist_ok=True)
    return Config(
        path=home / "config.toml",
        home=home,
        name="crucible@weights-of",
        host="127.0.0.1",
        port=7101,
        token="t",
        backend_kind=backend_kind,
        enable_echo=True,
        enable_llm=True,
        enable_asr=False,
        enable_tts=False,
        enable_align=False,
        enable_rvc=False,
        enable_denoise=False,
        desktop_allowance_bytes=3 * GIB,
        desktop_allowance_basis="stated",
        capability=None,
    )


def _backend(kind: str) -> Backend:
    return Backend(
        kind=kind,
        platform="win32" if kind == LLAMA_WINDOWS else "linux",
        arch="x86_64",
        gpu=Gpu(vendor="nvidia", name="RTX 3090 Ti", vram_bytes=25_757_220_864),
        detail="test double",
    )


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    fake = FakeHub(chunks=2)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake.snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake.hf_hub_download)
    return fake


@pytest.fixture
def catalog_dir(tmp_path: Path) -> Path:
    root = tmp_path / "models"
    root.mkdir()
    shipped = manifests_dir()
    for model_id in (BASE, "qwen3.5-4b"):
        (root / f"{model_id}.toml").write_text(
            (shipped / f"{model_id}.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    return root


def _alias_text(**overrides: Any) -> str:
    text = (manifests_dir() / f"{ALIAS}.toml").read_text(encoding="utf-8")
    for old, new in overrides.items():
        assert old in text, old
        text = text.replace(old, new, 1)
    return text


def _write_alias(root: Path, text: str, model_id: str = ALIAS) -> None:
    (root / f"{model_id}.toml").write_text(text, encoding="utf-8")


def _refusal(root: Path, model_id: str = ALIAS) -> str:
    with pytest.raises(ManifestError) as caught:
        load_manifest(model_id, root)
    return str(caught.value)


def test_a_well_formed_alias_loads_with_its_base_attached(catalog_dir: Path) -> None:
    _write_alias(catalog_dir, _alias_text())
    alias = load_manifest(ALIAS, catalog_dir)
    assert alias.weights_of == BASE
    assert alias.weights_base is not None and alias.weights_base.id == BASE
    assert alias.store_id == BASE
    base = load_manifest(BASE, catalog_dir)
    assert base.weights_of is None and base.weights_base is None
    assert base.store_id == BASE
    assert aliases_of(base) == (alias,)
    assert aliases_of(alias) == ()


def test_an_alias_of_a_model_the_catalog_does_not_ship_is_weights_of_unknown(
    catalog_dir: Path,
) -> None:
    _write_alias(
        catalog_dir,
        _alias_text(**{'weights_of = "qwen3.5-9b"': 'weights_of = "qwen3.5-10b"'}),
    )
    message = _refusal(catalog_dir)
    assert "weights_of_unknown" in message
    assert "qwen3.5-10b" in message


def test_an_alias_of_an_alias_is_weights_of_chain(catalog_dir: Path) -> None:
    _write_alias(catalog_dir, _alias_text())
    second = _alias_text(
        **{
            'id = "qwen3.5-9b-vl"': 'id = "qwen3.5-9b-vl2"',
            'weights_of = "qwen3.5-9b"': 'weights_of = "qwen3.5-9b-vl"',
        }
    )
    _write_alias(catalog_dir, second, "qwen3.5-9b-vl2")
    message = _refusal(catalog_dir, "qwen3.5-9b-vl2")
    assert "weights_of_chain" in message
    assert "qwen3.5-9b-vl" in message


def test_a_base_aliased_to_something_else_is_weights_of_chain(
    catalog_dir: Path,
) -> None:
    base = catalog_dir / f"{BASE}.toml"
    text = base.read_text(encoding="utf-8")
    text = text[: text.index("[local]\n")] + text[text.index("[backends.cuda-linux]"):]
    text = text.replace(
        'id = "qwen3.5-9b"\n', 'id = "qwen3.5-9b"\nweights_of = "qwen3.5-4b"\n', 1
    )
    base.write_text(text, encoding="utf-8")
    _write_alias(catalog_dir, _alias_text())
    message = _refusal(catalog_dir)
    assert "weights_of_chain" in message


def test_an_alias_of_itself_is_weights_of_chain(catalog_dir: Path) -> None:
    _write_alias(
        catalog_dir,
        _alias_text(**{'weights_of = "qwen3.5-9b"': 'weights_of = "qwen3.5-9b-vl"'}),
    )
    assert "weights_of_chain" in _refusal(catalog_dir)


@pytest.mark.parametrize(
    "old, new, named",
    [
        (
            'revision = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"',
            'revision = "0000000000000000000000000000000000000000"',
            "revision",
        ),
        ('hf_repo = "Qwen/Qwen3.5-9B"', 'hf_repo = "Qwen/Qwen3.5-9B-Base"', "hf_repo"),
        (
            'file = "Qwen3.5-9B-Q8_0.gguf"',
            # another 8-bit file, so the block's stated bits still agree with it
            'file = "Qwen3.5-9B-UD-Q8_K_XL.gguf"',
            "file",
        ),
    ],
)
def test_a_different_pin_on_a_shared_backend_is_weights_of_pin_mismatch(
    catalog_dir: Path, old: str, new: str, named: str
) -> None:
    _write_alias(catalog_dir, _alias_text(**{old: new}))
    message = _refusal(catalog_dir)
    assert "weights_of_pin_mismatch" in message
    assert named in message


@pytest.mark.parametrize(
    "old, new, named",
    [
        ("params_b = 9\n", "params_b = 8\n", "params_b"),
        ('family = "qwen3.5"', 'family = "qwen3.6"', "family"),
        ("trained_context = 262144", "trained_context = 131072", "trained_context"),
        ("[defaults]\nthinking = false", "[defaults]\nthinking = true", "defaults"),
    ],
)
def test_a_different_shared_fact_is_weights_of_fact_mismatch(
    catalog_dir: Path, old: str, new: str, named: str
) -> None:
    _write_alias(catalog_dir, _alias_text(**{old: new}))
    message = _refusal(catalog_dir)
    assert "weights_of_fact_mismatch" in message
    assert named in message


def test_an_alias_with_no_defaults_when_its_base_has_them_is_a_fact_mismatch(
    catalog_dir: Path,
) -> None:
    _write_alias(catalog_dir, _alias_text(**{"[defaults]\nthinking = false\n": ""}))
    assert "weights_of_fact_mismatch" in _refusal(catalog_dir)


def test_what_the_alias_serves_is_its_own(catalog_dir: Path) -> None:
    _write_alias(catalog_dir, _alias_text())
    alias = load_manifest(ALIAS, catalog_dir)
    base = load_manifest(BASE, catalog_dir)
    assert alias.modalities != base.modalities
    assert alias.serves(CUDA_LINUX) != base.serves(CUDA_LINUX)
    assert alias.display != base.display
    assert alias.spec(CUDA_LINUX).engine_args != base.spec(CUDA_LINUX).engine_args
    assert alias.spec(CUDA_LINUX).memory != base.spec(CUDA_LINUX).memory


def _tables(text: str) -> list[list[str]]:
    tables: list[list[str]] = []
    for line in text.splitlines(keepends=True):
        if line.startswith("[") or not tables:
            tables.append([])
        tables[-1].append(line)
    return tables


def test_a_backend_the_base_does_not_declare_is_weights_of_backend_missing(
    catalog_dir: Path,
) -> None:
    base = catalog_dir / f"{BASE}.toml"
    kept = [
        table for table in _tables(base.read_text(encoding="utf-8"))
        if not table[0].startswith("[backends.llama-windows")
    ]
    base.write_text("".join("".join(table) for table in kept), encoding="utf-8")
    assert "llama-windows" not in load_manifest(BASE, catalog_dir).backends
    _write_alias(catalog_dir, _alias_text())
    message = _refusal(catalog_dir)
    assert "weights_of_backend_missing" in message
    assert "llama-windows" in message


def test_an_8bit_27b_vision_alias_on_cuda_linux_is_weights_of_backend_missing(
    catalog_dir: Path,
) -> None:
    shipped = manifests_dir()
    (catalog_dir / "qwen3.8-27b-8bit.toml").write_text(
        (shipped / "qwen3.8-27b-8bit.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _write_alias(
        catalog_dir,
        """
[model]
id = "qwen3.8-27b-8bit-vl"
weights_of = "qwen3.8-27b-8bit"
family = "qwen3.8"
params_b = 27
trained_context = 262144
architecture = "dense"
context_default = 12288
modalities = ["text", "image"]
display = "Qwen 3.8 · 27B (8-bit) · with vision"
description = "retired"

[backends.cuda-linux]
engine = "vllm"
hf_repo = "Qwen/Qwen3.8-27B-FP8"
revision = "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"
serves = ["text", "image"]
memory_bytes_estimate = 50_725_919_915
engine_args = []
""",
        model_id="qwen3.8-27b-8bit-vl",
    )
    message = _refusal(catalog_dir, "qwen3.8-27b-8bit-vl")
    assert "weights_of_backend_missing" in message
    assert "cuda-linux" in message


def test_an_alias_with_a_local_form_is_weights_of_local(catalog_dir: Path) -> None:
    _write_alias(
        catalog_dir,
        _alias_text()
        + '\n[local]\nkind = "ollama"\ntag = "qwen3.5:9b-bf16"\n'
        "download_bytes = 1\nneeds_bytes = 2\nneeds_basis = \"declared\"\n",
    )
    assert "weights_of_local" in _refusal(catalog_dir)


@pytest.mark.parametrize("alias_id, base_id", sorted(ALIASES.items()))
def test_the_vision_forms_load_and_agree_with_their_bases(
    alias_id: str, base_id: str
) -> None:
    alias = load_manifest(alias_id)
    base = load_manifest(base_id)
    assert alias.weights_of == base_id
    for fact in ("family", "params_b", "trained_context", "defaults"):
        assert getattr(alias, fact) == getattr(base, fact), fact
    assert alias.modalities == ("text", "image")
    assert alias.display == f"{base.display} · with vision"
    assert alias.local is None
    assert (MLX_DARWIN in alias.backends) == (alias_id == "qwen3.5-9b-vl")
    if MLX_DARWIN in alias.backends:
        assert alias.spec(MLX_DARWIN).engine == "mlx-vlm"
    for kind, spec in alias.backends.items():
        base_spec = base.spec(kind)
        assert (spec.hf_repo, spec.revision, spec.file) == (
            base_spec.hf_repo, base_spec.revision, base_spec.file,
        )
        assert spec.serves == ("text", "image")
        if kind == CUDA_LINUX:
            assert "--language-model-only" not in spec.engine_args
            assert "--skip-mm-profiling" not in spec.engine_args
            flag = spec.engine_args.index("--limit-mm-per-prompt")
            assert json.loads(spec.engine_args[flag + 1]) == {"image": 8, "video": 0}
            assert (
                spec.memory.overhead_bytes - base_spec.memory.overhead_bytes
                == 2_040_109_466
            )
        if kind == LLAMA_WINDOWS:
            assert spec.mmproj == MMPROJ
            assert alias.extra_files(kind) == (MMPROJ,)
        else:
            assert alias.extra_files(kind) == ()


def test_the_vl_aliases_carry_the_tower_their_text_bases_do_not() -> None:
    nine = load_manifest(ALIAS).spec(CUDA_LINUX).memory
    assert nine.weights_bytes == load_manifest(BASE).spec(CUDA_LINUX).memory.weights_bytes + 912_020_960
    four = load_manifest("qwen3.8-27b-4bit-vl")
    assert (
        four.spec(CUDA_LINUX).memory.weights_bytes
        == four.weights_base.spec(CUDA_LINUX).memory.weights_bytes + 921_460_192
    )


def test_the_nine_b_vl_has_no_context_on_the_3090ti() -> None:
    """68.6 MB is left once the weights and overhead are out: 3 of vLLM's 16.5 MiB blocks,
    and a request holds 6 state blocks and the pool 1 null block before its first token.
    A per-token rate once read that as about 1,700 tokens; vLLM would refuse it."""
    terms = load_manifest(ALIAS).spec(CUDA_LINUX).memory
    budget = 25_757_220_864 - 3 * GIB
    assert terms.max_context(available_bytes=budget, concurrency=1) == 0
    terms = load_manifest("qwen3.8-27b-4bit-vl").spec(CUDA_LINUX).memory
    assert terms.max_context(available_bytes=budget, concurrency=1) == 0


def test_decide_lists_the_aliases_and_the_text_classes_do_not() -> None:
    expected_decide = {
        CUDA_LINUX: [
            "qwen3.8-27b-4bit-vl", "qwen3.5-9b-vl", "qwen4-35b-a3b", "qwen3.8-27b-4bit",
            "qwen3.5-9b", "qwen3.5-4b", "qwen3.5-2b", "qwen3.5-4b-8bit", "qwen3.5-0.8b",
        ],
        MLX_DARWIN: [
            "qwen3.8-27b-8bit", "qwen4-35b-a3b", "qwen3.8-27b-4bit", "qwen3.5-9b-vl",
            "qwen3.5-9b", "qwen3.5-4b", "qwen3.5-2b", "qwen3.5-0.8b",
        ],
        LLAMA_WINDOWS: [
            "qwen3.8-27b-4bit-vl", "qwen3.8-27b-4bit", "qwen3.5-9b-vl",
            "qwen3.5-9b", "qwen3.5-4b", "qwen3.5-2b", "qwen3.5-0.8b",
        ],
    }
    text = {
        "generate": {
            CUDA_LINUX: ["qwen4-35b-a3b", "qwen3.8-27b-4bit", "qwen3.5-9b", "qwen3.5-4b",
                         "qwen3.5-2b", "qwen3.5-4b-8bit", "qwen3.5-0.8b"],
            MLX_DARWIN: ["qwen3.8-27b-8bit", "qwen4-35b-a3b", "qwen3.8-27b-4bit", "qwen3.5-9b",
                         *SMALL],
            LLAMA_WINDOWS: ["qwen3.8-27b-4bit", "qwen3.5-9b", *SMALL],
        },
    }
    for backend, ids in expected_decide.items():
        assert [c.id for c in BY_NAME["decide"].candidates(backend)] == ids, backend
        assert (
            [c.id for c in BY_NAME["generate"].candidates(backend)]
            == text["generate"][backend]
        ), backend
    for alias_id in ALIASES:
        assert classes_for_model(alias_id) == ("decide",)


def test_the_small_tiers_are_untouched() -> None:
    for model_id in ("qwen3.5-4b", "qwen3.5-2b", "qwen3.5-0.8b"):
        manifest = load_manifest(model_id)
        assert manifest.weights_of is None
        assert aliases_of(manifest) == ()
        assert classes_for_model(model_id) == ("generate", "decide", "rerank")


def test_every_alias_the_catalog_ships_is_one_of_the_two() -> None:
    shipped = {
        m.id: m.weights_of for m in load_all_manifests().values() if m.weights_of
    }
    assert shipped == ALIASES


def test_an_alias_s_folder_is_its_base_s(tmp_path: Path) -> None:
    config = _config(tmp_path / "home", LLAMA_WINDOWS)
    alias, base = load_manifest(ALIAS), load_manifest(BASE)
    for kind in (CUDA_LINUX, LLAMA_WINDOWS):
        assert weights.subject_dir(config, alias, kind) == weights.subject_dir(
            config, base, kind
        ) == config.home / "models" / BASE / kind


def test_pulling_the_alias_pulls_the_base_then_only_its_own_file(
    tmp_path: Path, hub: FakeHub
) -> None:
    config = _config(tmp_path / "home", LLAMA_WINDOWS)
    alias, base = load_manifest(ALIAS), load_manifest(BASE)
    found = weights.pull(config, alias, alias.spec(LLAMA_WINDOWS))
    assert hub.allowed == [["Qwen3.5-9B-Q8_0.gguf"], [MMPROJ]]
    assert found.path == config.home / "models" / BASE / LLAMA_WINDOWS
    assert found.bytes == 2 * CHUNK
    assert weights.installed(config, base, base.spec(LLAMA_WINDOWS)) is not None
    assert not (config.home / "models" / ALIAS).exists()
    record = json.loads(
        weights.alias_record_path(config, alias, LLAMA_WINDOWS).read_text("utf-8")
    )
    assert record["weights_of"] == BASE and record["files"] == [MMPROJ]
    weights.pull(config, alias, alias.spec(LLAMA_WINDOWS))
    weights.pull(config, base, base.spec(LLAMA_WINDOWS))
    assert len(hub.allowed) == 2


def test_with_the_base_already_pulled_the_alias_fetches_only_its_file(
    tmp_path: Path, hub: FakeHub
) -> None:
    config = _config(tmp_path / "home", LLAMA_WINDOWS)
    alias, base = load_manifest(ALIAS), load_manifest(BASE)
    weights.pull(config, base, base.spec(LLAMA_WINDOWS))
    assert weights.installed(config, alias, alias.spec(LLAMA_WINDOWS)) is None
    with pytest.raises(weights.WeightsError, match=MMPROJ):
        weights.require_installed(config, alias, alias.spec(LLAMA_WINDOWS))
    hub.allowed.clear()
    weights.pull(config, alias, alias.spec(LLAMA_WINDOWS))
    assert hub.allowed == [[MMPROJ]]


def test_on_a_whole_repo_backend_the_alias_downloads_nothing_of_its_own(
    tmp_path: Path, hub: FakeHub
) -> None:
    config = _config(tmp_path / "home", CUDA_LINUX)
    alias, base = load_manifest(ALIAS), load_manifest(BASE)
    found = weights.pull(config, alias, alias.spec(CUDA_LINUX))
    assert hub.allowed == [None]
    assert found.bytes == 0
    assert found.path == weights.subject_dir(config, base, CUDA_LINUX)


def test_an_alias_with_no_base_installed_says_so(tmp_path: Path) -> None:
    config = _config(tmp_path / "home", LLAMA_WINDOWS)
    alias = load_manifest(ALIAS)
    with pytest.raises(weights.WeightsError) as caught:
        weights.require_installed(config, alias, alias.spec(LLAMA_WINDOWS))
    assert f"shares the weights of {BASE!r}" in str(caught.value)
    assert f"crucible models pull {ALIAS}" in str(caught.value)


def test_removing_the_base_while_the_alias_holds_it_is_weights_shared(
    tmp_path: Path, hub: FakeHub
) -> None:
    config = _config(tmp_path / "home", LLAMA_WINDOWS)
    alias, base = load_manifest(ALIAS), load_manifest(BASE)
    weights.pull(config, alias, alias.spec(LLAMA_WINDOWS))
    with pytest.raises(weights.WeightsShared) as caught:
        weights.remove(config, base, base.spec(LLAMA_WINDOWS))
    assert caught.value.code == "weights_shared"
    assert caught.value.aliases == (ALIAS,)
    assert ALIAS in str(caught.value)
    with pytest.raises(weights.WeightsShared):
        weights.pull(config, base, base.spec(LLAMA_WINDOWS), force=True)
    assert weights.installed(config, alias, alias.spec(LLAMA_WINDOWS)) is not None


def test_removing_the_alias_takes_only_its_file_then_the_base_may_go(
    tmp_path: Path, hub: FakeHub
) -> None:
    config = _config(tmp_path / "home", LLAMA_WINDOWS)
    alias, base = load_manifest(ALIAS), load_manifest(BASE)
    weights.pull(config, alias, alias.spec(LLAMA_WINDOWS))
    folder = weights.subject_dir(config, base, LLAMA_WINDOWS)
    gone = weights.remove(config, alias, alias.spec(LLAMA_WINDOWS))
    assert gone == folder
    assert not (folder / MMPROJ).exists()
    assert not weights.alias_record_path(config, alias, LLAMA_WINDOWS).exists()
    assert (folder / "Qwen3.5-9B-Q8_0.gguf").is_file()
    assert weights.installed(config, base, base.spec(LLAMA_WINDOWS)) is not None
    assert weights.installed(config, alias, alias.spec(LLAMA_WINDOWS)) is None
    weights.remove(config, base, base.spec(LLAMA_WINDOWS))
    assert not folder.exists()


def test_on_cuda_linux_a_pulled_alias_also_holds_the_base(
    tmp_path: Path, hub: FakeHub
) -> None:
    config = _config(tmp_path / "home", CUDA_LINUX)
    alias, base = load_manifest(ALIAS), load_manifest(BASE)
    weights.pull(config, base, base.spec(CUDA_LINUX))
    assert weights.installed(config, alias, alias.spec(CUDA_LINUX)) is not None
    assert weights.aliases_holding(config, base, CUDA_LINUX) == ()
    weights.pull(config, alias, alias.spec(CUDA_LINUX))
    assert weights.aliases_holding(config, base, CUDA_LINUX) == (ALIAS,)
    with pytest.raises(weights.WeightsShared):
        weights.remove(config, base, base.spec(CUDA_LINUX))
    weights.remove(config, alias, alias.spec(CUDA_LINUX))
    weights.remove(config, base, base.spec(CUDA_LINUX))


def test_a_cancelled_projector_pull_leaves_the_base_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hub: FakeHub
) -> None:
    config = _config(tmp_path / "home", LLAMA_WINDOWS)
    alias, base = load_manifest(ALIAS), load_manifest(BASE)
    weights.pull(config, base, base.spec(LLAMA_WINDOWS))

    def cancel(done: int, total: int | None, name: str) -> None:
        raise weights.PullCancelled("the caller cancelled")

    with pytest.raises(weights.PullCancelled):
        weights.pull(config, alias, alias.spec(LLAMA_WINDOWS), on_progress=cancel)
    folder = weights.subject_dir(config, base, LLAMA_WINDOWS)
    assert not (folder / MMPROJ).exists()
    assert weights.installed(config, base, base.spec(LLAMA_WINDOWS)) is not None


def _rows_through_the_api(
    make_client: Callable[..., TestClient],
    auth: dict[str, str],
    backend: Backend,
    path: str,
) -> Any:
    with make_client(enable_llm=True, backend=backend) as client:
        response = client.get(path, headers=auth)
        assert response.status_code == 200, response.text
        return response.json()


def test_the_catalog_counts_the_download_once_on_the_base(
    make_client: Callable[..., TestClient],
    auth: dict[str, str],
    home: Path,
    hub: FakeHub,
) -> None:
    backend = _backend(LLAMA_WINDOWS)
    config = _config(home, LLAMA_WINDOWS)
    alias = load_manifest(ALIAS)
    base = load_manifest(BASE)
    weights.pull(config, base, base.spec(LLAMA_WINDOWS))

    rows = {
        (r["kind"], r["id"]): r
        for r in _rows_through_the_api(make_client, auth, backend, "/v1/catalog")["rows"]
    }
    base_row, alias_row = rows[("model", BASE)], rows[("model", ALIAS)]
    assert base_row["shares_weights_of"] is None
    assert base_row["missing_files"] is None
    assert alias_row["shares_weights_of"] == BASE
    assert alias_row["installed"] is False
    assert alias_row["missing_files"] == [MMPROJ]
    assert alias_row["expected_bytes"] is None

    weights.pull(config, alias, alias.spec(LLAMA_WINDOWS))
    rows = {
        (r["kind"], r["id"]): r
        for r in _rows_through_the_api(make_client, auth, backend, "/v1/catalog")["rows"]
    }
    base_row, alias_row = rows[("model", BASE)], rows[("model", ALIAS)]
    assert alias_row["installed"] is True
    assert alias_row["missing_files"] == []
    stamp = json.loads(
        (weights.subject_dir(config, base, LLAMA_WINDOWS) / weights.STAMP_NAME)
        .read_text("utf-8")
    )
    assert base_row["installed_bytes"] == stamp["bytes"]
    assert alias_row["installed_bytes"] == 2 * CHUNK


def test_a_no_extras_alias_expects_zero_bytes_of_its_own(
    make_client: Callable[..., TestClient], auth: dict[str, str]
) -> None:
    rows = _rows_through_the_api(make_client, auth, _backend(CUDA_LINUX), "/v1/catalog")
    alias_row = next(r for r in rows["rows"] if r["id"] == ALIAS)
    assert alias_row["expected_bytes"] == 0
    assert alias_row["missing_files"] == []
    assert alias_row["shares_weights_of"] == BASE


def test_models_and_info_rows_carry_weights_of(
    make_client: Callable[..., TestClient], auth: dict[str, str], fake_env: Path
) -> None:
    models = {
        r["id"]: r
        for r in _rows_through_the_api(
            make_client, auth, _backend(CUDA_LINUX), "/v1/models"
        )
    }
    for model_id, row in models.items():
        assert row["weights_of"] == ALIASES.get(model_id), model_id
    info = _rows_through_the_api(make_client, auth, _backend(CUDA_LINUX), "/v1/info")
    llm = next(c for c in info["capabilities"] if c["job_type"] == "llm")
    assert {r["id"]: r["weights_of"] for r in llm["models"]} == {
        model_id: ALIASES.get(model_id) for model_id in models
    }
    assert f"shares the weights of {BASE!r}" in models[ALIAS]["reason"]


def test_an_alias_never_reads_as_held_in_the_ollama_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crucible import ollamastore
    from crucible.jobs.llm import model_rows
    from crucible.residency import Residency

    from .test_ollama_copy_row import a_store

    store = tmp_path / "ollama"
    a_store(store, "qwen3.5:9b-bf16")
    monkeypatch.setenv(ollamastore.STORE_ENV, str(store))
    config = _config(tmp_path / "home", LLAMA_WINDOWS)
    rows = {
        row["id"]: row
        for row in model_rows(config, _backend(LLAMA_WINDOWS), Residency(config))
    }
    assert rows[BASE]["ollama_copy"] is not None
    assert rows[ALIAS]["ollama_copy"] is None
    assert rows[ALIAS]["installed"] is False


def test_the_api_refuses_the_base_by_name_and_names_the_alias(
    make_client: Callable[..., TestClient],
    auth: dict[str, str],
    home: Path,
    hub: FakeHub,
) -> None:
    config = _config(home, CUDA_LINUX)
    alias = load_manifest(ALIAS)
    weights.pull(config, alias, alias.spec(CUDA_LINUX))
    with make_client(enable_llm=True) as client:
        response = client.delete(f"/v1/catalog/model/{BASE}", headers=auth)
        assert response.status_code == 409, response.text
        error = response.json()["error"]
        assert error["code"] == "weights_shared"
        assert error["details"]["aliases"] == [ALIAS]
        assert ALIAS in error["message"]
        assert client.delete(f"/v1/catalog/model/{ALIAS}", headers=auth).status_code == 204
        assert client.delete(f"/v1/catalog/model/{BASE}", headers=auth).status_code == 204


def test_an_alias_holding_the_card_holds_its_base_even_unpulled(
    make_client: Callable[..., TestClient],
    auth: dict[str, str],
    home: Path,
    hub: FakeHub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    config = _config(home, CUDA_LINUX)
    base = load_manifest(BASE)
    weights.pull(config, base, base.spec(CUDA_LINUX))
    with make_client(enable_llm=True) as client:
        residency = client.app.state.residency
        with monkeypatch.context() as patch:
            patch.setattr(
                type(residency), "resident",
                property(lambda self: SimpleNamespace(id=ALIAS, kind="llm")),
            )
            response = client.delete(f"/v1/catalog/model/{BASE}", headers=auth)
    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["code"] == "subject_in_use"
    assert error["details"]["fact"] == "resident"
    assert ALIAS in error["details"]["who"]
    assert weights.installed(config, base, base.spec(CUDA_LINUX)) is not None


def test_the_cli_refuses_the_base_by_name(
    home: Path,
    hub: FakeHub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from crucible import cli

    config = _config(home, CUDA_LINUX)
    alias = load_manifest(ALIAS)
    weights.pull(config, alias, alias.spec(CUDA_LINUX))
    monkeypatch.setattr(cli.common, "load_config", lambda: config)
    monkeypatch.setattr(cli.common, "detect_backend", lambda: _backend(CUDA_LINUX))

    class Args:
        kind = "model"
        id = BASE
        json = False

    assert cli.weights.cmd_remove(Args()) != 0
    err = capsys.readouterr().err
    assert "weights_shared" in err and ALIAS in err
    Args.id = ALIAS
    assert cli.weights.cmd_remove(Args()) == 0
    Args.id = BASE
    assert cli.weights.cmd_remove(Args()) == 0


def test_the_windows_migration_removes_the_alias_before_its_base(
    tmp_path: Path, hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crucible.host import cleanup_record, installer
    from crucible.host.catalog import StoppedWindowsCatalog

    from .test_host import FakeCatalog, migration

    home = tmp_path / "home"
    config = _config(home, LLAMA_WINDOWS)
    alias = load_manifest(ALIAS)
    weights.pull(config, alias, alias.spec(LLAMA_WINDOWS))
    keys = {("model", BASE), ("model", ALIAS)}
    cleanup_record.record_cleanup(home, keys)
    stopped = StoppedWindowsCatalog(
        config, _backend(LLAMA_WINDOWS), cleanup_record.cleanup_subjects(home)
    )
    assert {row.key for row in stopped.installed_subjects()} == keys
    guest = FakeCatalog("guest", sorted(keys))
    events: list[installer.Event] = []
    migration(stopped, guest, events, home).migrate_weights(allow_pull=False)
    assert stopped.installed_subjects() == []
    assert not weights.subject_dir(config, alias, LLAMA_WINDOWS).exists()

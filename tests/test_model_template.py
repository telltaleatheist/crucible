"""A manifest's [template]: a chat template Crucible ships beside the manifests and llama-server
reads in place of the GGUF's own (crucible/manifests.py TemplateSpec, engines/llama_server.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from crucible.engines import engine_load_args
from crucible.manifests import ManifestError, load_manifest, manifests_dir

QWEN4 = "qwen4-35b-a3b"


def _args(model_id: str) -> list[str]:
    manifest = load_manifest(model_id)
    return engine_load_args(
        manifest, manifest.spec("cuda-linux"), Path("/weights"), None,
        context=manifest.context_for("cuda-linux"),
    )


def test_qwen4_is_started_with_its_shipped_template_and_jinja_once() -> None:
    args = _args(QWEN4)
    at = args.index("--chat-template-file")
    assert Path(args[at + 1]) == manifests_dir() / "templates" / "qwen4-35b-a3b.jinja"
    assert args.count("--jinja") == 1


def test_a_model_without_a_template_is_started_with_the_gguf_s_own() -> None:
    assert "--chat-template-file" not in _args("qwen3.5-4b-bside")


def test_the_shipped_qwen4_template_takes_an_unknown_content_part() -> None:
    text = (manifests_dir() / "templates" / "qwen4-35b-a3b.jinja").read_text(encoding="utf-8")
    assert "raise_exception('Unexpected content part type'" not in text
    assert "{{- item | tojson -}}" in text


def _write(tmp: Path, template: str, engine: str = "llama-server") -> Path:
    source = (manifests_dir() / f"{QWEN4}.toml").read_text(encoding="utf-8")
    source = source.replace('file = "qwen4-35b-a3b.jinja"', f'file = "{template}"')
    if engine != "llama-server":
        source = source.replace('engine = "llama-server"', f'engine = "{engine}"')
    (tmp / "templates").mkdir(exist_ok=True)
    (tmp / "templates" / "qwen4-35b-a3b.jinja").write_text("{{ x }}", encoding="utf-8")
    (tmp / f"{QWEN4}.toml").write_text(source, encoding="utf-8")
    return tmp


def test_a_template_that_is_not_shipped_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRUCIBLE_MODELS_DIR", str(_write(tmp_path, "missing.jinja")))
    with pytest.raises(ManifestError, match="does not exist"):
        load_manifest(QWEN4)


def test_a_template_path_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRUCIBLE_MODELS_DIR", str(_write(tmp_path, "../x.jinja")))
    with pytest.raises(ManifestError, match="file name"):
        load_manifest(QWEN4)


def test_a_multi_slot_load_gives_every_slot_the_context_asked_for() -> None:
    """A session that needs 2,048 tokens a request gets a pool for all 4 of Qwen4's slots,
    not 2,048 shared by four (owens-pc, 2026-12-06)."""
    from crucible.engines.llama_server import slots_context

    spec = load_manifest(QWEN4).spec("cuda-linux")
    assert slots_context(spec, 2048) == 8192
    assert slots_context(spec, spec.max_context) == spec.max_context
    assert slots_context(spec, 100_000) == spec.max_context
    one_slot = load_manifest("qwen3.5-4b-bside").spec("cuda-linux")
    assert slots_context(one_slot, 2048) == 2048

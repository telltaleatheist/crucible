from __future__ import annotations

from . import enginebuild
from .backend import CUDA_LINUX, LLAMA_WINDOWS, MLX_DARWIN
from .manifests import BackendSpec, ModelCard, ModelManifest, load_all_manifests

# docs/MODELS.md (CRU-15). Owen, 2026-12-06: "we should probably create a table of measured
# values for every model, and we can compare that table of measured values (dense or moe? how
# much ram does the 4 bit use? how much ram does the 8 bit use? etc) against what the user has
# available on their gpu". One row per model x form x backend, written from the manifests by
# scripts/gen-models-doc.py and checked by scripts/check-generated.sh. A value nobody measured
# is a dash, never a guess.

FILE_NAME = "docs/MODELS.md"

BACKEND_ORDER = (CUDA_LINUX, MLX_DARWIN, LLAMA_WINDOWS)

DASH = "-"

GIB = 1024**3


def _number(value: float) -> str:
    return f"{value:_}".replace("_", ",") if isinstance(value, int) else f"{value:,.1f}"


def _params(manifest: ModelManifest) -> str:
    if manifest.active_params_b is None:
        return f"{manifest.params_b:g}B"
    return f"{manifest.params_b:g}B ({manifest.active_params_b:g}B active)"


def _memory(spec: BackendSpec) -> str:
    basis = DASH if spec.memory is None else spec.memory.basis
    text = f"{spec.memory_bytes_estimate / GIB:.1f} GiB"
    return f"{text} ({'estimate' if spec.memory is None else basis})"


def _kv(spec: BackendSpec) -> str:
    terms = spec.memory
    if terms is None:
        return DASH
    if terms.kv_blocks is not None:
        rate = terms.kv_blocks.bytes // terms.kv_blocks.tokens
        return f"{rate:,} B ({terms.basis}, from vLLM blocks)"
    assert terms.kv_bytes_per_token is not None
    return f"{terms.kv_bytes_per_token:,} B ({terms.basis})"


def _stale(figure: object, spec: BackendSpec) -> str | None:
    """Why a card figure is stale (CRU-24): only where it states its engine_build and that
    build's version is not the one Crucible pins for the block's engine and backend. A figure
    that states no build is not called stale; nobody knows."""
    return enginebuild.stale_reason(
        spec.engine, spec.backend, getattr(figure, "engine_build", None)
    )


def _basis(figure: object, spec: BackendSpec) -> str:
    basis = figure.basis  # type: ignore[attr-defined]
    return f"{basis}, stale" if _stale(figure, spec) is not None else basis


def _speed(figure: object, spec: BackendSpec) -> str:
    if figure is None:
        return DASH
    return f"{_number(figure.tok_s)} ({_basis(figure, spec)})"  # type: ignore[attr-defined]


def _recall(card: ModelCard | None, spec: BackendSpec) -> str:
    if card is None or card.recall is None:
        return DASH
    found = card.recall
    return f"{found.found}/{found.of} at {found.tokens:,} ({_basis(found, spec)})"


def _context(manifest: ModelManifest, kind: str) -> str:
    return f"{manifest.max_context_for(kind):,} (trained {manifest.trained_context:,})"


def _specs(manifest: ModelManifest, kind: str) -> list[tuple[str, BackendSpec]]:
    block = manifest.block(kind)
    if not block.forms:
        return [(DASH, block)]
    return [(entry.name, block.with_form(entry.name, manifest.id)) for entry in block.forms]


def rows() -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for manifest in load_all_manifests().values():
        for kind in BACKEND_ORDER:
            if not manifest.supports(kind):
                continue
            for form, spec in _specs(manifest, kind):
                card = spec.card
                found.append({
                    "manifest": manifest, "kind": kind, "form": form, "spec": spec,
                    "card": card,
                    "cells": [
                        f"`{manifest.id}`", form, kind, manifest.architecture,
                        _params(manifest),
                        DASH if spec.bits is None else str(spec.bits),
                        _memory(spec), _kv(spec), _context(manifest, kind),
                        DASH if card is None else _speed(card.write_alone, spec),
                        DASH if card is None else _speed(card.write_at_4, spec),
                        DASH if card is None else _speed(card.read, spec),
                        _recall(card, spec),
                    ],
                })
    return sorted(found, key=_size_order)


def _size_order(row: dict[str, object]) -> tuple[object, ...]:
    """Smallest to largest, parameter count first and bits second (Owen, 2026-12-06: "it
    should have the model cards sorted from smallest to largest, preferring high parameter
    count over high bit quant"), the order the `largest` pick ranks by. A tie falls to the
    model id, the form and the backend."""
    manifest = row["manifest"]
    spec = row["spec"]
    return (
        manifest.params_b,  # type: ignore[attr-defined]
        0 if spec.bits is None else spec.bits,  # type: ignore[attr-defined]
        manifest.id,  # type: ignore[attr-defined]
        "" if row["form"] == DASH else row["form"],
        BACKEND_ORDER.index(row["kind"]),  # type: ignore[arg-type]
    )


HEADER = (
    "Model", "Form", "Backend", "Architecture", "Parameters", "Bits", "Memory", "KV per token",
    "Context", "Writing alone, tok/s", "Writing 4 at once, tok/s", "Reading, tok/s", "Recall",
)


def _sources(found: list[dict[str, object]]) -> list[str]:
    lines: list[str] = []
    for row in found:
        card = row["card"]
        if card is None:
            continue
        manifest = row["manifest"]
        label = f"`{manifest.id}`"  # type: ignore[attr-defined]
        if row["form"] != DASH:
            label += f" {row['form']}"
        label += f" on {row['kind']}"
        for name, figure in (
            ("writing alone", card.write_alone),  # type: ignore[attr-defined]
            ("writing 4 at once", card.write_at_4),  # type: ignore[attr-defined]
            ("reading", card.read),  # type: ignore[attr-defined]
            ("recall", card.recall),  # type: ignore[attr-defined]
        ):
            if figure is None:
                continue
            note = "" if figure.note is None else f": {figure.note}"
            engine = (
                "" if figure.engine_build is None  # type: ignore[attr-defined]
                else f", {figure.engine_build}"  # type: ignore[attr-defined]
            )
            stale = _stale(figure, row["spec"])  # type: ignore[arg-type]
            lines.append(
                f"- {label}, {name}: {figure.basis}, {figure.machine}, {figure.date}"
                f"{engine}{note}" + ("" if stale is None else f". STALE: {stale}")
            )
    return lines


def render() -> str:
    found = rows()
    out = [
        "# Models",
        "",
        "<!-- Generated by scripts/gen-models-doc.py from crucible/models/*.toml. Do not edit "
        "by hand: change a manifest, then run ./scripts/check-generated.sh --fix. -->",
        "",
        "Every model Crucible ships, one row per model, form (precision) and backend, with what "
        "has been measured of it. Rows run from smallest to largest: by parameter count (the "
        "total, so Qwen4's 35B sorts at 35), then bits, then model id, form and backend. Owen, 2026-12-06: \"we should probably create a table of "
        "measured values for every model, and we can compare that table of measured values "
        "(dense or moe? how much ram does the 4 bit use? how much ram does the 8 bit use? "
        "etc) against what the user has available on their gpu\".",
        "",
        "Each value carries its basis in brackets: `measured` (taken on a machine), `computed` "
        "(worked out from the model's config) or `declared` (stated, not yet taken). A dash is "
        "a figure nobody has measured. A figure marked `stale` was measured under an engine "
        "build older than the one Crucible now pins; it is shown, but it should be measured "
        "again. Memory is the model's whole load at its default context "
        "(`memory_bytes_estimate`); KV per token is what each token of context adds. The "
        "same fields are in `GET /v1/models` (`architecture`, `active_params_b`, `card`).",
        "",
        "| " + " | ".join(HEADER) + " |",
        "|" + "|".join("---" for _ in HEADER) + "|",
    ]
    for row in found:
        out.append("| " + " | ".join(row["cells"]) + " |")  # type: ignore[arg-type]
    out += ["", "## Where each speed and recall figure comes from", ""]
    out += _sources(found)
    out += [
        "",
        "Provenance for the memory figures is in each manifest's `[backends.<kind>.memory]` "
        "table and its comments; the runs behind the speeds are in `docs/MEASUREMENTS.md`.",
        "",
    ]
    return "\n".join(out)

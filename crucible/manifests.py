from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date as _date
from pathlib import Path
from typing import Any

from .backend import CUDA_LINUX, LLAMA_WINDOWS, MLX_DARWIN
from .classnames import RETRIEVAL_PACKAGE
from .errors import CrucibleError
from .memorybudget import available_bytes, gib_text
from .precision import MIN_WEIGHT_BITS, below_floor, gguf_bits, implied_bits
from .reasoningformats import REASONING_FORMATS
from .tomltable import HF_REPO_PATTERN, MODEL_ID_PATTERN, REVISION_PATTERN, check_table
from .toolformats import TOOL_FORMATS
from .verbspec import EmbedSpec, RerankSpec, VerbSpecError, parse_embed, parse_rerank

MODELS_DIR_ENV = "CRUCIBLE_MODELS_DIR"

MODELS_PULL_COMMAND = "crucible models pull"

TEXT_FAMILY = "text"
PAGES_FAMILY = "pages"

BACKEND_ENGINES: dict[str, dict[str, str]] = {
    CUDA_LINUX: {TEXT_FAMILY: "vllm", PAGES_FAMILY: "vllm"},
    MLX_DARWIN: {TEXT_FAMILY: "mlx-lm", PAGES_FAMILY: "mlx-vlm"},
    LLAMA_WINDOWS: {TEXT_FAMILY: "llama-server", PAGES_FAMILY: "llama-server"},
}


def class_family(modalities: "tuple[str, ...] | list[str]") -> str:
    return PAGES_FAMILY if "image" in modalities else TEXT_FAMILY


def engine_for(backend_kind: str, modalities: "tuple[str, ...] | list[str]") -> str:
    engines = BACKEND_ENGINES.get(backend_kind)
    if engines is None:
        raise ManifestError(
            f"{backend_kind!r} is not a Crucible backend; the backends are "
            f"{sorted(BACKEND_ENGINES)}"
        )
    family = class_family(modalities)
    found = engines.get(family)
    if found is None:
        raise ManifestError(
            f"{backend_kind!r} serves no {family!r} engine; it serves "
            f"{sorted(engines)}"
        )
    return found


# The engine that serves one GGUF file, and the backends that have it. On llama-windows it
# is the only engine; on cuda-linux it serves a block that names a GGUF `file`, and vLLM
# serves a block that is a whole HF repo. Owen, 2026-10-09: B-Sides only ever sends one
# request at a time, so its models gain nothing from vLLM's batching and pay its minutes of
# compile and graph capture on every swap; they are GGUF on llama-server, text stays vLLM.
# The engine is still read off the block, never chosen by naming it: the weights' form
# (one GGUF, or a repo) decides it, and the `engine` key has to agree.
GGUF_ENGINE = "llama-server"

# The Mac joined on 2026-12-05 for Qwen4-35B-A3B, which mlx-lm cannot serve from disk the way
# llama.cpp maps its n-gram table (CRU-8): a block that names a GGUF `file` runs on
# llama-server there too, and every other Mac block stays mlx-lm or mlx-vlm.
GGUF_BACKENDS: frozenset[str] = frozenset({LLAMA_WINDOWS, CUDA_LINUX, MLX_DARWIN})


def block_engine(
    backend_kind: str, modalities: "tuple[str, ...] | list[str]", *, gguf: bool
) -> str:
    """The engine a backend block runs on: llama-server for one GGUF file where the backend
    has it, otherwise the backend's engine for the family (engine_for)."""
    if gguf and backend_kind in GGUF_BACKENDS:
        return GGUF_ENGINE
    return engine_for(backend_kind, modalities)


MODALITIES: frozenset[str] = frozenset({"text", "image"})

SKIP_MM_PROFILING = "--skip-mm-profiling"

LANGUAGE_MODEL_ONLY = "--language-model-only"

DEFAULTS_KEYS: dict[str, type] = {
    "temperature": float,
    "top_p": float,
    "top_k": int,
    "max_tokens": int,
    "repetition_penalty": float,
    "thinking": bool,
}

DEFAULTS_WIRE_KEYS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "repetition_penalty",
)

NUMBER: tuple[type, ...] = (int, float)

_MODEL_REQUIRED: dict[str, Any] = {
    "id": str,
    "family": str,
    "params_b": NUMBER,
    "architecture": str,
    "context_default": int,
    "trained_context": int,
    "modalities": list,
}
_MODEL_OPTIONAL: dict[str, Any] = {
    "active_params_b": NUMBER,
    "display": str,
    "description": str,
    "weights_of": str,
}
_BACKEND_REQUIRED: dict[str, type] = {
    "engine": str,
    "hf_repo": str,
    "revision": str,
}
_BACKEND_OPTIONAL: dict[str, type] = {
    "memory_bytes_estimate": int,
    "forms": list,
    "bits": int,
    "engine_args": list,
    "file": str,
    "mmproj": str,
    "context_default": int,
    "max_context": int,
    "memory": dict,
    "serves": list,
    "card": dict,
}

_MEMORY_REQUIRED: dict[str, type] = {
    "weights_bytes": int,
    "overhead_bytes": int,
    "basis": str,
    "measured_at_context": int,
}

# How a block's KV is stated: vLLM's own block layout on a vLLM block, a per-token rate on
# every other engine (MemoryTerms).
_MEMORY_KV_RATE: dict[str, type] = {"kv_bytes_per_token": int}
_MEMORY_KV_BLOCKS: dict[str, type] = {"kv_blocks": dict}
_KV_BLOCKS_REQUIRED: dict[str, type] = {"tokens": int, "bytes": int, "state_blocks": int}

MEMORY_BASES: frozenset[str] = frozenset({"measured", "computed", "declared"})

# A model's architecture (CRU-13, Owen 2026-12-06: "dense or moe?"): a dense model reads all
# its parameters for every token, a mixture of experts (moe) only its `active_params_b`.
ARCHITECTURES: tuple[str, ...] = ("dense", "moe")

# A block's (or form's) CARD (CRU-15, Owen 2026-12-06: "a model card in each model file. and
# maybe we should have a separate model card for each quant"): the speed and recall measured
# for this one set of weights on one backend, each figure with its basis, machine and date.
# Memory is not repeated here: the block's `memory` table owns it, and the card refers to it.
# A figure nobody took is left out, and docs/MODELS.md prints a dash.
_CARD_SPEED_FIGURES: tuple[str, ...] = ("write_alone", "write_at_4", "read")
_CARD_FIGURE_COMMON: dict[str, type] = {"basis": str, "machine": str, "date": str}
# `engine_build` (CRU-24): the engine the figure was taken under, as its measuring run said it
# ("vllm 0.29.0", "llama.cpp b13002-metal"). Optional; where it is stated and its version is not
# the build Crucible pins for the block's engine and backend, docs/MODELS.md marks the figure
# stale (crucible/enginebuild.py).
_CARD_FIGURE_OPTIONAL: dict[str, type] = {"note": str, "engine_build": str}
_CARD_SPEED_REQUIRED: dict[str, Any] = {"tok_s": NUMBER, **_CARD_FIGURE_COMMON}
_CARD_RECALL_REQUIRED: dict[str, Any] = {
    "tokens": int, "found": int, "of": int, **_CARD_FIGURE_COMMON,
}

# A backend block's FORMS (docs/FITS-AND-THE-CARD.md section 8): the same weights in more
# than one precision, best first, each one GGUF file of the block's repo at the block's
# revision. Each form owns what differs between them; the block keeps what they share
# (engine, repo, revision, serves, engine_args, context).
_FORM_REQUIRED: dict[str, type] = {
    "name": str,
    "bits": int,
    "file": str,
    "memory_bytes_estimate": int,
}
_FORM_OPTIONAL: dict[str, type] = {
    "memory": dict,
    "card": dict,
}

# What a block with forms leaves to its forms: stating one of these at the block as well
# would be one fact with two owners (docs/ARCHITECTURE.md R1).
FORM_OWNED_KEYS: tuple[str, ...] = ("file", "bits", "memory_bytes_estimate", "memory", "card")

FORM_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")

MEMORY_TERMS_TOLERANCE = 0.05

LOCAL_KINDS: frozenset[str] = frozenset({"ollama", "gguf"})

NEEDS_BASES: frozenset[str] = frozenset({"measured", "declared"})

_LOCAL_COMMON_REQUIRED: dict[str, type] = {
    "kind": str,
    "download_bytes": int,
    "needs_bytes": int,
    "needs_basis": str,
}
_LOCAL_KIND_REQUIRED: dict[str, dict[str, type]] = {
    "ollama": {
        "tag": str,
    },
    "gguf": {
        "hf_repo": str,
        "revision": str,
        "file": str,
    },
}
_LOCAL_KIND_OPTIONAL: dict[str, dict[str, type]] = {
    "ollama": {},
    "gguf": {
        "mmproj": str,
    },
}


def fingerprint(model_id: str, revision: str) -> str:
    return f"{model_id}@{revision}"


class ManifestError(CrucibleError):
    ...


@dataclass(frozen=True)
class KvBlocks:
    """vLLM's KV pool as vLLM itself sizes it: whole blocks of ``tokens`` tokens and
    ``bytes`` bytes each, drawn from one pool. A request at ``context`` takes
    ceil(context / tokens) attention blocks plus ``state_blocks`` that do not grow with
    its length (a hybrid model's linear-attention state: 2 per state group in vLLM's
    'align' mamba cache mode, the one prefix caching selects), and the pool holds one
    null block back for good (vllm/v1/core/kv_cache_utils.py, check_enough_kv_cache_memory).

    A per-token rate cannot say this. On qwen3.8-27b-4bit (vLLM 0.29) the blocks are 784
    tokens of 49 MiB and a request holds 6 of them before its first token, so a pool
    planned at 86,251 B/token plus 1,024 tokens of slack (2026-11-11, 11,317 tokens in
    1,070,797,895 B) was 15 + 6 + 1 blocks short of the 20 it bought, and vLLM refused it."""

    tokens: int
    bytes: int
    state_blocks: int

    def request_blocks(self, context: int) -> int:
        return -(-context // self.tokens) + self.state_blocks

    def pool_bytes(self, context: int, concurrency: int) -> int:
        return self.bytes * (self.request_blocks(context) * concurrency + 1)

    def context_in(self, pool_bytes: int, concurrency: int) -> int:
        per_request = (pool_bytes // self.bytes - 1) // concurrency
        return max(0, per_request - self.state_blocks) * self.tokens

    def to_dict(self) -> dict[str, Any]:
        return {"tokens": self.tokens, "bytes": self.bytes, "state_blocks": self.state_blocks}


@dataclass(frozen=True)
class MemoryTerms:
    """What a load holds: fixed weights and overhead, and KV that grows with context.
    The KV is stated one of two ways, never both: ``kv_blocks``, vLLM's own block
    layout (every vLLM block states it), or ``kv_bytes_per_token``, a rate (llama-server
    and MLX, which allocate by the token)."""

    weights_bytes: int
    overhead_bytes: int
    kv_bytes_per_token: int | None
    basis: str
    measured_at_context: int
    kv_blocks: KvBlocks | None = None

    def __post_init__(self) -> None:
        if (self.kv_bytes_per_token is None) == (self.kv_blocks is None):
            raise ValueError(
                "memory terms state exactly one of kv_bytes_per_token and kv_blocks, "
                f"got {self.kv_bytes_per_token!r} and {self.kv_blocks!r}"
            )

    @property
    def fixed_bytes(self) -> int:
        return self.weights_bytes + self.overhead_bytes

    def kv_bytes(self, *, context: int, concurrency: int) -> int:
        """The KV pool ``concurrency`` requests of ``context`` tokens need."""
        if context <= 0:
            raise ValueError(f"context must be positive, got {context}")
        if concurrency <= 0:
            raise ValueError(f"concurrency must be positive, got {concurrency}")
        if self.kv_blocks is not None:
            return self.kv_blocks.pool_bytes(context, concurrency)
        assert self.kv_bytes_per_token is not None
        return self.kv_bytes_per_token * context * concurrency

    def context_in(self, kv_bytes: int, *, concurrency: int) -> int:
        """The longest context ``concurrency`` requests each get from a KV pool of
        ``kv_bytes``."""
        if concurrency <= 0:
            raise ValueError(f"concurrency must be positive, got {concurrency}")
        if kv_bytes <= 0:
            return 0
        if self.kv_blocks is not None:
            return self.kv_blocks.context_in(kv_bytes, concurrency)
        assert self.kv_bytes_per_token is not None
        return kv_bytes // (self.kv_bytes_per_token * concurrency)

    def bytes_for(self, *, context: int, concurrency: int) -> int:
        return self.fixed_bytes + self.kv_bytes(context=context, concurrency=concurrency)

    def max_context(self, *, available_bytes: int, concurrency: int) -> int:
        return self.context_in(available_bytes - self.fixed_bytes, concurrency=concurrency)

    def kv_words(self) -> str:
        """How the KV is sized, for a sentence: its rate or its block layout."""
        if self.kv_blocks is not None:
            blocks = self.kv_blocks
            return (
                f"{blocks.tokens:_}-token blocks of {blocks.bytes / 1024**2:.1f} MiB, "
                f"{blocks.state_blocks} state blocks a request ({self.basis})"
            )
        return f"{self.kv_bytes_per_token:_} B/token ({self.basis})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights_bytes": self.weights_bytes,
            "overhead_bytes": self.overhead_bytes,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "kv_blocks": None if self.kv_blocks is None else self.kv_blocks.to_dict(),
            "basis": self.basis,
            "measured_at_context": self.measured_at_context,
        }


@dataclass(frozen=True)
class CardFigure:
    """One measured speed on a card: `tok_s`, with the `basis` it stands on, the `machine`
    that took it, the ISO `date`, and a `note` saying under what conditions (slots, depth)."""

    tok_s: float
    basis: str
    machine: str
    date: str
    note: str | None = None
    engine_build: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tok_s": self.tok_s, "basis": self.basis, "machine": self.machine,
            "date": self.date, "note": self.note, "engine_build": self.engine_build,
        }


@dataclass(frozen=True)
class RecallFigure:
    """A long-context recall run on a card: a document of `tokens` tokens holding `of`
    facts, `found` of them recalled, with basis, machine, date and note as CardFigure."""

    tokens: int
    found: int
    of: int
    basis: str
    machine: str
    date: str
    note: str | None = None
    engine_build: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens, "found": self.found, "of": self.of, "basis": self.basis,
            "machine": self.machine, "date": self.date, "note": self.note,
            "engine_build": self.engine_build,
        }


@dataclass(frozen=True)
class ModelCard:
    """What has been measured of one set of weights on one backend, besides its memory
    (MemoryTerms): writing speed alone and with 4 requests at once (the total), prompt
    reading speed, and long-context recall. A figure never measured is None."""

    write_alone: CardFigure | None = None
    write_at_4: CardFigure | None = None
    read: CardFigure | None = None
    recall: RecallFigure | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "write_alone": None if self.write_alone is None else self.write_alone.to_dict(),
            "write_at_4": None if self.write_at_4 is None else self.write_at_4.to_dict(),
            "read": None if self.read is None else self.read.to_dict(),
            "recall": None if self.recall is None else self.recall.to_dict(),
        }


@dataclass(frozen=True)
class BackendSpec:

    backend: str
    engine: str
    hf_repo: str
    revision: str
    memory_bytes_estimate: int
    engine_args: tuple[str, ...]
    context_default: int | None
    max_context: int | None = None
    memory: "MemoryTerms | None" = None
    file: str | None = None
    mmproj: str | None = None
    serves: tuple[str, ...] = ()
    bits: int | None = None
    # The block's forms, best first, when it states more than one (empty: the block IS its
    # one form). A block with forms is read through ModelManifest.spec, which hands back
    # one form flattened into a spec (`with_form`), and `form` names which. The block as
    # stated (ModelManifest.block) holds only what the forms share: its file, bits and
    # memory are None and its memory_bytes_estimate 0, and it is never loaded.
    forms: "tuple[ModelForm, ...]" = ()
    form: str | None = None
    card: "ModelCard | None" = None

    @property
    def files(self) -> tuple[str, ...]:
        return tuple(name for name in (self.file, self.mmproj) if name is not None)

    @property
    def form_names(self) -> tuple[str, ...]:
        return tuple(entry.name for entry in self.forms)

    def form_named(self, name: str, model_id: str) -> "ModelForm":
        for entry in self.forms:
            if entry.name == name:
                return entry
        raise UnknownForm(model_id, self.backend, name, self.form_names)

    def with_form(self, name: str, model_id: str) -> "BackendSpec":
        """This block as its form `name`: the form's file, bits and memory in place of the
        block's, and `form` saying which it is."""
        chosen = self.form_named(name, model_id)
        return replace(
            self,
            file=chosen.file,
            bits=chosen.bits,
            memory_bytes_estimate=chosen.memory_bytes_estimate,
            memory=chosen.memory,
            card=chosen.card,
            form=chosen.name,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "engine": self.engine,
            "hf_repo": self.hf_repo,
            "revision": self.revision,
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "engine_args": list(self.engine_args),
            "context_default": self.context_default,
            "max_context": self.max_context,
            "memory": None if self.memory is None else self.memory.to_dict(),
            "file": self.file,
            "mmproj": self.mmproj,
            "serves": list(self.serves),
            "bits": self.bits,
            "form": self.form,
            "card": None if self.card is None else self.card.to_dict(),
            "forms": [entry.to_dict() for entry in self.forms],
        }


@dataclass(frozen=True)
class ModelForm:
    """One form of a block's weights: a precision, its file, and what it takes on a card."""

    name: str
    bits: int
    file: str
    memory_bytes_estimate: int
    memory: "MemoryTerms | None" = None
    card: "ModelCard | None" = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bits": self.bits,
            "file": self.file,
            "memory_bytes_estimate": self.memory_bytes_estimate,
            "memory": None if self.memory is None else self.memory.to_dict(),
            "card": None if self.card is None else self.card.to_dict(),
        }


class UnknownForm(CrucibleError):
    """A form name a model's block does not state, or any form named for a block that has
    one. `code` is the wire's."""

    code = "unknown_form"

    def __init__(
        self, model_id: str, backend_kind: str, name: str, forms: tuple[str, ...]
    ) -> None:
        self.model_id = model_id
        self.backend = backend_kind
        self.name = name
        self.forms = forms
        if forms:
            said = (
                f"model {model_id!r} has no form {name!r} on {backend_kind}; its forms "
                f"are {list(forms)}, best first. Omit `form` to take the one this "
                "card fits"
            )
        else:
            said = (
                f"model {model_id!r} has one form on {backend_kind}, so there is no "
                f"form {name!r} to choose; omit `form`"
            )
        super().__init__(said)

    def details(self) -> dict[str, Any]:
        return {"model": self.model_id, "form": self.name, "forms": list(self.forms)}


@dataclass(frozen=True)
class HostFit:
    """What a host gives a model: its card's total less the desktop allowance, the same
    `available_bytes` the capability record and every verb's fit read. A form is picked
    against this and nothing live (free memory, what is resident), so a host's pick moves
    only when its card or its allowance does."""

    backend_kind: str
    card: str
    total_bytes: int
    desktop_allowance_bytes: int

    @property
    def available_bytes(self) -> int:
        return available_bytes(self.total_bytes, self.desktop_allowance_bytes)

    def words(self) -> str:
        return (
            f"{self.card} gives a model {gib_text(self.available_bytes, 2)} "
            f"({gib_text(self.total_bytes, 2)} less the "
            f"{gib_text(self.desktop_allowance_bytes, 2)} desktop allowance)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend_kind,
            "card": self.card,
            "total_bytes": self.total_bytes,
            "desktop_allowance_bytes": self.desktop_allowance_bytes,
            "available_bytes": self.available_bytes,
        }


@dataclass(frozen=True)
class FormPick:
    """The form a host serves of a block with forms, and why. `fits` is None where no card
    is known (a catalog read with no host registered: the manifest's first form, not
    weighed against anything)."""

    form: ModelForm
    fits: bool | None
    reason: str
    host: HostFit | None
    fitting: tuple[str, ...]

    def form_fits(self, name: str) -> bool | None:
        if self.host is None:
            return None
        return name in self.fitting

    def to_dict(self) -> dict[str, Any]:
        return {
            "form": self.form.name,
            "bits": self.form.bits,
            "fits": self.fits,
            "reason": self.reason,
            "host": None if self.host is None else self.host.to_dict(),
        }


def _need_words(form: ModelForm) -> str:
    return f"{form.name} needs {gib_text(form.memory_bytes_estimate, 2)}"


def pick_form(model_id: str, spec: BackendSpec, host: HostFit | None) -> FormPick:
    """The best form of `spec` that fits `host`: the first, in the manifest's best-first
    order, whose memory_bytes_estimate is within the host's available bytes, which is the
    fit a verb's candidate is held to with no working context (fit.Candidate.holds). With
    no form fitting, the smallest is TRIED, as a model named by id is (docs/VERB-SIZING.md),
    and the reason carries the numbers. Never reads what is installed: a better form that
    fits and is not downloaded is reported as needing a pull, never passed over."""
    if not spec.forms:
        raise ValueError(f"{model_id}'s {spec.backend} block has no forms to pick from")
    if host is None:
        first = spec.forms[0]
        return FormPick(
            form=first,
            fits=None,
            reason=(
                f"no card is known here, so {first.name}, the manifest's first and best "
                "form; a server picks against its own card"
            ),
            host=None,
            fitting=(),
        )
    room = host.available_bytes
    fitting = tuple(f.name for f in spec.forms if f.memory_bytes_estimate <= room)
    passed: list[ModelForm] = []
    for candidate in spec.forms:
        if candidate.memory_bytes_estimate > room:
            passed.append(candidate)
            continue
        over = ""
        if passed:
            verb = "does" if len(passed) == 1 else "do"
            over = f"; {', '.join(_need_words(f) for f in passed)}, which {verb} not fit"
        best = "the best form" if not passed else "the best form that fits"
        return FormPick(
            form=candidate,
            fits=True,
            reason=f"{_need_words(candidate)} and {host.words()}: {best}{over}",
            host=host,
            fitting=fitting,
        )
    smallest = min(spec.forms, key=lambda f: f.memory_bytes_estimate)
    return FormPick(
        form=smallest,
        fits=False,
        reason=(
            f"no form fits: {', '.join(_need_words(f) for f in spec.forms)}, and "
            f"{host.words()}. {smallest.name}, the smallest, is tried, as a model "
            "named by id is"
        ),
        host=host,
        fitting=(),
    )


# The host whose card picks forms in this process. The server (api.create_app) and the CLI
# (cli.common.here) register a reader of the live config, so a re-measured allowance moves
# the pick without a restart. A process that registers none (the lineup generator, a test
# reading the catalog) reads a block with forms as its first form, and the pick says so.
_host_fit: Callable[[], HostFit] | None = None


def use_host_fit(reader: Callable[[], HostFit] | None) -> None:
    global _host_fit
    _host_fit = reader


def host_fit_of(config: Any, backend: Any) -> HostFit:
    """This host as forms are picked against it: the detected card's total (the figure
    every fit on this host reads, `backend.gpu.vram_bytes`) and the config's allowance."""
    return HostFit(
        backend_kind=backend.kind,
        card=backend.gpu.name,
        total_bytes=backend.gpu.vram_bytes,
        desktop_allowance_bytes=config.desktop_allowance_bytes,
    )


def use_host(config: Any, backend: Any) -> None:
    """Register this process's host: a reader of the live config, so the pick follows a
    re-measured allowance."""
    use_host_fit(lambda: host_fit_of(config, backend))


# This machine's own measured memory terms (crucible/measure.py terms_for): given a model, a
# backend kind, a form and the manifest's terms, the terms a measuring run on this machine
# found, or None. They stand before the manifest's wherever the block is read as a spec, so a
# load, a fit and /v1/models all weigh the same figures. Registered by the server and the CLI
# (`use_measured_terms`); with none registered the manifest's terms stand.
_MEASURED_TERMS: "Callable[[str, str, str | None, MemoryTerms | None], MemoryTerms | None] | None" = None


def use_measured_terms(
    reader: "Callable[[str, str, str | None, MemoryTerms | None], MemoryTerms | None] | None",
) -> None:
    global _MEASURED_TERMS
    _MEASURED_TERMS = reader


def host_fit(backend_kind: str) -> HostFit | None:
    if _host_fit is None:
        return None
    found = _host_fit()
    return found if found.backend_kind == backend_kind else None


@dataclass(frozen=True)
class ModelDefaults:

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    repetition_penalty: float | None = None
    thinking: bool | None = None

    def stated(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for key in DEFAULTS_KEYS:
            value = getattr(self, key)
            if value is not None:
                values[key] = value
        return values

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in DEFAULTS_KEYS}


NO_DEFAULTS = ModelDefaults()


@dataclass(frozen=True)
class LocalForm:

    kind: str
    download_bytes: int
    needs_bytes: int
    needs_basis: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "download_bytes": self.download_bytes,
            "needs_bytes": self.needs_bytes,
            "needs_basis": self.needs_basis,
        }


@dataclass(frozen=True)
class OllamaLocal(LocalForm):
    tag: str

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "tag": self.tag}


@dataclass(frozen=True)
class GgufLocal(LocalForm):
    hf_repo: str
    revision: str
    file: str
    mmproj: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "hf_repo": self.hf_repo,
            "revision": self.revision,
            "file": self.file,
            "mmproj": self.mmproj,
        }


@dataclass(frozen=True)
class ToolsSpec:
    """A chat model's [tools] table: the tool-call `format` its chat template is trained
    on, and the `basis` sentence saying where that was read."""

    format: str
    basis: str

    def to_dict(self) -> dict[str, str]:
        return {"format": self.format, "basis": self.basis}


TEMPLATES_DIR_NAME = "templates"


@dataclass(frozen=True)
class TemplateSpec:
    """A model's [template] table: a Jinja chat template Crucible ships beside the
    manifests (models/templates/<file>) and llama-server reads in place of the GGUF's own
    (`--chat-template-file`), and the `basis` saying what it changes and why."""

    file: str
    basis: str
    path: Path

    def to_dict(self) -> dict[str, str]:
        return {"file": self.file, "basis": self.basis}


def _parse_template(table: Any, path: Path, backends: dict[str, Any]) -> TemplateSpec:
    where = f"{path.name} [template]"
    if not isinstance(table, dict):
        raise ManifestError(f"{where} must be a table")
    stray = sorted(set(table) - {"file", "basis"})
    if stray:
        raise ManifestError(f"{where}: unknown key(s) {stray}; it has exactly file and basis")
    name, basis = table.get("file"), table.get("basis")
    if not isinstance(name, str) or name != Path(name).name or not name.endswith(".jinja"):
        raise ManifestError(
            f"{where}: `file` is a .jinja file name in models/{TEMPLATES_DIR_NAME}/, got "
            f"{name!r}"
        )
    if not isinstance(basis, str) or not basis.strip():
        raise ManifestError(
            f"{where}: `basis` must say what the template changes from the model's own "
            "and why"
        )
    others = sorted(kind for kind, block in backends.items() if block.engine != GGUF_ENGINE)
    if others:
        raise ManifestError(
            f"{where}: a shipped template is read by {GGUF_ENGINE} only "
            f"(--chat-template-file), and the {others} block(s) run another engine"
        )
    found = path.parent / TEMPLATES_DIR_NAME / name
    if not found.is_file():
        raise ManifestError(f"{where}: {found} does not exist")
    return TemplateSpec(file=name, basis=basis.strip(), path=found)


def _parse_tools(table: Any, path: Path) -> ToolsSpec:
    where = f"{path.name} [tools]"
    if not isinstance(table, dict):
        raise ManifestError(f"{where} must be a table")
    stray = sorted(set(table) - {"format", "basis"})
    if stray:
        raise ManifestError(f"{where}: unknown key(s) {stray}; it has exactly format and basis")
    fmt, basis = table.get("format"), table.get("basis")
    if fmt not in TOOL_FORMATS:
        raise ManifestError(
            f"{where}: format {fmt!r} is not a tool-call format this build knows; "
            f"they are {sorted(TOOL_FORMATS)}"
        )
    if not isinstance(basis, str) or not basis.strip():
        raise ManifestError(
            f"{where}: `basis` must say where the format was read (the model's chat "
            "template, its card)"
        )
    return ToolsSpec(format=fmt, basis=basis.strip())


@dataclass(frozen=True)
class ReasoningSpec:
    """A chat model's [reasoning] table: the reasoning `format` its chat template and
    weights write (how the thinking is set apart from the answer), and the `basis`
    sentence saying where that was read."""

    format: str
    basis: str

    def to_dict(self) -> dict[str, str]:
        return {"format": self.format, "basis": self.basis}


def _parse_reasoning(table: Any, path: Path) -> ReasoningSpec:
    where = f"{path.name} [reasoning]"
    if not isinstance(table, dict):
        raise ManifestError(f"{where} must be a table")
    stray = sorted(set(table) - {"format", "basis"})
    if stray:
        raise ManifestError(f"{where}: unknown key(s) {stray}; it has exactly format and basis")
    fmt, basis = table.get("format"), table.get("basis")
    if fmt not in REASONING_FORMATS:
        raise ManifestError(
            f"{where}: format {fmt!r} is not a reasoning format this build knows; "
            f"they are {sorted(REASONING_FORMATS)}"
        )
    if not isinstance(basis, str) or not basis.strip():
        raise ManifestError(
            f"{where}: `basis` must say where the format was read (the model's chat "
            "template, its card)"
        )
    return ReasoningSpec(format=fmt, basis=basis.strip())


@dataclass(frozen=True)
class ModelManifest:
    id: str
    family: str
    params_b: int | float
    architecture: str
    context_default: int
    trained_context: int
    modalities: tuple[str, ...]
    backends: dict[str, BackendSpec]
    path: Path
    defaults: ModelDefaults = NO_DEFAULTS
    display: str | None = None
    description: str | None = None
    local: LocalForm | None = None
    weights_of: str | None = None
    weights_base: "ModelManifest | None" = field(
        default=None, compare=False, repr=False
    )
    # The model writes vectors (`embed`) or judges relevance with its own prompt
    # (`rerank`): its [embed] or [rerank] table (crucible/verbspec.py).
    embed: EmbedSpec | None = None
    rerank: RerankSpec | None = None
    # The tool-call format its chat template is trained on; None refuses `tools`.
    tools: ToolsSpec | None = None
    # How its thinking is set apart from its answer; None leaves the thinking (if any)
    # wherever the engine puts it without being told.
    reasoning: ReasoningSpec | None = None
    # A chat template Crucible ships in place of the GGUF's own (llama-server only).
    template: "TemplateSpec | None" = None
    # A mixture of experts reads this many billion parameters a token (None: dense, all of
    # params_b).
    active_params_b: int | float | None = None

    weights_family = "models"

    @property
    def package(self) -> str | None:
        """The optional package this model is in (classnames.PACKAGE_NAMES): a model that
        embeds or reranks with its own prompt is in `retrieval`, every other in none."""
        if self.embed is not None or self.rerank is not None:
            return RETRIEVAL_PACKAGE
        return None

    @property
    def pull_command(self) -> str:
        return f"{MODELS_PULL_COMMAND} {self.id}"

    def aliases(self) -> "tuple[ModelManifest, ...]":
        return aliases_of(self)

    @property
    def store_id(self) -> str:
        return self.id if self.weights_of is None else self.weights_of

    def extra_files(self, backend_kind: str) -> tuple[str, ...]:
        spec = self.spec(backend_kind)
        if self.weights_base is None:
            return ()
        shared = self.weights_base.spec(backend_kind).files
        return tuple(name for name in spec.files if name not in shared)

    def supports(self, backend_kind: str) -> bool:
        return backend_kind in self.backends

    def context_for(self, backend_kind: str) -> int:
        found = self.backends.get(backend_kind)
        if found is None or found.context_default is None:
            return self.context_default
        return found.context_default

    def max_context_for(self, backend_kind: str) -> int:
        found = self.backends.get(backend_kind)
        if found is None or found.max_context is None:
            return self.context_for(backend_kind)
        return found.max_context

    def fingerprint_for(self, backend_kind: str) -> str | None:
        found = self.backends.get(backend_kind)
        return None if found is None else fingerprint(self.id, found.revision)

    def serves(self, backend_kind: str) -> tuple[str, ...]:
        return self.block(backend_kind).serves

    def block(self, backend_kind: str) -> BackendSpec:
        """The backend block as the manifest states it. For a block with forms that is
        the part the forms share (no file, bits or memory); what loads is `spec`'s."""
        found = self.backends.get(backend_kind)
        if found is None:
            raise ManifestError(
                f"model {self.id!r} has no {backend_kind} block; {self.path.name} "
                f"declares {sorted(self.backends)}"
            )
        return found

    def form_pick(
        self, backend_kind: str, host: HostFit | None = None
    ) -> FormPick | None:
        """The form a host serves of a block with forms, and why; None for a block with
        one form. `host` is the host to pick for; omitted, this process's registered host
        (use_host), and with none registered the manifest's first form, unweighed."""
        found = self.block(backend_kind)
        if not found.forms:
            return None
        return pick_form(self.id, found, host if host is not None else host_fit(backend_kind))

    def spec(
        self, backend_kind: str, form: str | None = None, *, host: HostFit | None = None
    ) -> BackendSpec:
        """The block a pull, a load and a fit read: for a block with forms, the form
        named, or with none named the one the host's card takes (form_pick, with `host`
        as it reads it). Naming a form of a block that has one is UnknownForm."""
        found = self.block(backend_kind)
        if not found.forms:
            if form is not None:
                raise UnknownForm(self.id, backend_kind, form, ())
            return self._measured_here(found, backend_kind)
        if form is None:
            pick = self.form_pick(backend_kind, host)
            assert pick is not None
            form = pick.form.name
        return self._measured_here(found.with_form(form, self.id), backend_kind)

    def _measured_here(self, spec: BackendSpec, backend_kind: str) -> BackendSpec:
        """`spec` with this machine's own measured memory terms in place of the manifest's,
        where a measuring run found them (use_measured_terms). Terms measured under an older
        engine build still stand (measure.terms_for says why); the card flags them stale."""
        if _MEASURED_TERMS is None or spec.memory is None or spec.engine == "vllm":
            return spec
        terms = _MEASURED_TERMS(self.id, backend_kind, spec.form, spec.memory)
        if terms is None:
            return spec
        served = spec.context_default or self.context_default
        return replace(
            spec, memory=terms,
            memory_bytes_estimate=terms.bytes_for(context=served, concurrency=1),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "family": self.family,
            "params_b": self.params_b,
            "architecture": self.architecture,
            "active_params_b": self.active_params_b,
            "context_default": self.context_default,
            "trained_context": self.trained_context,
            "modalities": list(self.modalities),
            "display": self.display,
            "description": self.description,
            "defaults": self.defaults.to_dict(),
            "weights_of": self.weights_of,
            "embed": None if self.embed is None else self.embed.to_dict(),
            "tools": None if self.tools is None else self.tools.to_dict(),
            "reasoning": None if self.reasoning is None else self.reasoning.to_dict(),
            "rerank": None if self.rerank is None else self.rerank.to_dict(),
            "backends": {k: v.to_dict() for k, v in sorted(self.backends.items())},
        }


def manifests_dir() -> Path:
    override = os.environ.get(MODELS_DIR_ENV)
    if override is not None and override != "":
        path = Path(override).expanduser()
        if not path.is_dir():
            raise ManifestError(
                f"{MODELS_DIR_ENV}={override!r} is not a directory"
            )
        return path
    path = Path(__file__).resolve().parent / "models"
    if not path.is_dir():
        raise ManifestError(
            f"no model manifests at {path}; they are package data and this "
            f"install has lost them, or ${MODELS_DIR_ENV} must point at them"
        )
    return path


_DEFAULT_BOUNDS: dict[str, tuple[Any, str]] = {
    "temperature": (lambda v: v >= 0.0, "must be zero or more (0 is greedy)"),
    "top_p": (lambda v: 0.0 < v <= 1.0, "must be above 0 and at most 1"),
    "top_k": (
        lambda v: v >= 1,
        "must be at least 1; to leave top-k alone, omit the key rather than "
        "writing a number that means 'off' on one engine and nothing on the other",
    ),
    "max_tokens": (lambda v: v >= 1, "must be at least 1"),
    "repetition_penalty": (lambda v: v > 0.0, "must be above 0 (1.0 is no penalty)"),
    "thinking": (lambda v: True, ""),
}


def _default_value(where: str, key: str, kind: type, value: Any) -> Any:
    if kind is bool:
        if not isinstance(value, bool):
            raise ManifestError(f"{where}: {key} must be bool, got {type(value).__name__}")
        return value
    if kind is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ManifestError(f"{where}: {key} must be int, got {type(value).__name__}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(
            f"{where}: {key} must be a number, got {type(value).__name__}"
        )
    return float(value)


def _parse_defaults(table: Any, path: Path) -> ModelDefaults:
    where = f"{path.name} [defaults]"
    if not isinstance(table, dict):
        raise ManifestError(f"{where}: must be a table")
    unknown = sorted(set(table) - set(DEFAULTS_KEYS))
    if unknown:
        raise ManifestError(
            f"{where}: unknown key(s) {unknown}; this table takes exactly "
            f"{sorted(DEFAULTS_KEYS)} — the only knobs both vLLM and mlx-lm "
            "honour. A key no engine reads would be a number in a file that "
            "looks like it is doing something"
        )
    if not table:
        raise ManifestError(
            f"{where}: the table is empty. A model that states no defaults says "
            "so by having no [defaults] table at all; an empty one reads as a "
            "decision somebody made and then forgot to write down"
        )
    values: dict[str, Any] = {}
    for key, kind in DEFAULTS_KEYS.items():
        if key not in table:
            continue
        value = _default_value(where, key, kind, table[key])
        test, why = _DEFAULT_BOUNDS[key]
        if not test(value):
            raise ManifestError(f"{where}: {key} is {value!r} and {why}")
        values[key] = value
    return ModelDefaults(**values)


_GGUF_FILE = ".gguf"


def _gguf_name(where: str, key: str, value: str) -> str:
    if value == "" or value.strip() != value:
        raise ManifestError(f"{where}: {key} must be a file name, got {value!r}")
    if not value.endswith(_GGUF_FILE):
        raise ManifestError(
            f"{where}: {key} {value!r} does not end in {_GGUF_FILE!r}; llama-server "
            "reads nothing else, and a name without the extension is usually a "
            "repo id or a directory rather than the file"
        )
    bits = gguf_bits(value)
    if below_floor(bits):
        raise ManifestError(
            f"{where}: {key} {value!r} is a {bits}-bit quantization, and nothing "
            f"under {MIN_WEIGHT_BITS} bits is ever offered (Owen, 2026-09-26: "
            "\"no less than 4\")"
        )
    return value


def _check_hf_pin(where: str, table: dict[str, Any]) -> None:
    if not HF_REPO_PATTERN.match(table["hf_repo"]):
        raise ManifestError(
            f"{where}: hf_repo {table['hf_repo']!r} is not an <owner>/<name> "
            "HuggingFace repo id"
        )
    if not REVISION_PATTERN.match(table["revision"]):
        raise ManifestError(
            f"{where}: revision {table['revision']!r} must be a full 40-character "
            "commit sha, so a pull is reproducible; branch names are not pins"
        )


def _local_kind(where: str, table: Any) -> str:
    if not isinstance(table, dict):
        raise ManifestError(f"{where}: must be a table")
    if "kind" not in table:
        raise ManifestError(
            f"{where}: missing required key(s) ['kind']; the kinds are "
            f"{sorted(LOCAL_KINDS)}"
        )
    kind = table["kind"]
    if not isinstance(kind, str) or kind not in LOCAL_KINDS:
        raise ManifestError(
            f"{where}: kind {kind!r} is not a local form Crucible knows; the "
            f"kinds are {sorted(LOCAL_KINDS)}"
        )
    return kind


def _check_local_sizes(where: str, table: dict[str, Any]) -> None:
    download = table["download_bytes"]
    needs = table["needs_bytes"]
    if download <= 0:
        raise ManifestError(f"{where}: download_bytes must be positive, got {download}")
    if needs <= 0:
        raise ManifestError(f"{where}: needs_bytes must be positive, got {needs}")
    if needs < download:
        raise ManifestError(
            f"{where}: needs_bytes ({needs}) is less than download_bytes "
            f"({download}); a model cannot run in less memory than its weights "
            "occupy, so one of the two numbers is wrong"
        )
    basis = table["needs_basis"]
    if basis not in NEEDS_BASES:
        raise ManifestError(
            f"{where}: needs_basis {basis!r} must be one of {sorted(NEEDS_BASES)}"
        )


def _ollama_local(
    where: str, table: dict[str, Any], common: dict[str, Any], modalities: tuple[str, ...]
) -> OllamaLocal:
    tag = table["tag"]
    name, colon, version = tag.partition(":")
    if colon == "" or name == "" or version == "" or tag.split() != [tag]:
        raise ManifestError(
            f"{where}: tag {tag!r} must be <name>:<tag>; a bare name is "
            "`:latest`, which is a floating pointer and not a pin"
        )
    return OllamaLocal(**common, tag=tag)


def _local_mmproj(
    where: str, mmproj: str | None, file: str, modalities: tuple[str, ...]
) -> str | None:
    reads_images = "image" in modalities
    if reads_images and mmproj is None:
        raise ManifestError(
            f"{where}: [model] modalities declares 'image' and this block has no "
            "mmproj. llama-server serves a vision model as a text tower plus a "
            "projector; without the projector it loads, answers /v1/models, and "
            "refuses every page. Name the mmproj file"
        )
    if mmproj is not None:
        mmproj = _gguf_name(where, "mmproj", mmproj)
    if mmproj is not None and not reads_images:
        raise ManifestError(
            f"{where}: mmproj {mmproj!r} names a vision projector, but [model] "
            f"modalities is {list(modalities)}. A projector nothing here sends a "
            "page to is a file nobody would load; either offer 'image' or take "
            "it out"
        )
    if mmproj == file:
        raise ManifestError(
            f"{where}: mmproj and file are the same name {file!r}; the projector "
            "is a second file"
        )
    return mmproj


def _gguf_local(
    where: str, table: dict[str, Any], common: dict[str, Any], modalities: tuple[str, ...]
) -> GgufLocal:
    _check_hf_pin(where, table)
    file = _gguf_name(where, "file", table["file"])
    mmproj = _local_mmproj(where, table.get("mmproj"), file, modalities)
    return GgufLocal(
        **common,
        hf_repo=table["hf_repo"],
        revision=table["revision"],
        file=file,
        mmproj=mmproj,
    )


_LOCAL_BUILDERS = {"ollama": _ollama_local, "gguf": _gguf_local}


def _parse_local(
    table: Any, path: Path, modalities: tuple[str, ...]
) -> LocalForm:
    where = f"{path.name} [local]"
    kind = _local_kind(where, table)
    check_table(
        where,
        table,
        {**_LOCAL_COMMON_REQUIRED, **_LOCAL_KIND_REQUIRED[kind]},
        _LOCAL_KIND_OPTIONAL[kind],
        error=ManifestError,
    )
    _check_local_sizes(where, table)
    common = {
        "kind": kind,
        "download_bytes": table["download_bytes"],
        "needs_bytes": table["needs_bytes"],
        "needs_basis": table["needs_basis"],
    }
    return _LOCAL_BUILDERS[kind](where, table, common, modalities)


def _parse_serves(
    where: str, block: dict[str, Any], modalities: "list[str] | tuple[str, ...]"
) -> tuple[str, ...]:
    if "serves" not in block:
        return tuple(modalities)
    served = block["serves"]
    if not served:
        raise ManifestError(
            f"{where}: serves is empty; a backend that serves nothing is not a "
            "backend. Omit the key to serve everything [model] modalities "
            f"declares ({list(modalities)})"
        )
    for index, entry in enumerate(served):
        if not isinstance(entry, str):
            raise ManifestError(
                f"{where}: serves[{index}] must be a string, got "
                f"{type(entry).__name__}"
            )
        if entry not in MODALITIES:
            raise ManifestError(
                f"{where}: serves[{index}] is {entry!r}; Crucible knows "
                f"{sorted(MODALITIES)}"
            )
    if len(set(served)) != len(served):
        raise ManifestError(f"{where}: serves lists a modality twice: {served}")
    beyond = [entry for entry in served if entry not in modalities]
    if beyond:
        raise ManifestError(
            f"{where}: serves_not_subset — serves {served} names {beyond}, which "
            f"[model] modalities {list(modalities)} does not. What the weights "
            "accept is the model's; a backend may serve less of it, never more"
        )
    return tuple(served)


_TOP_LEVEL_TABLES = frozenset(
    {
        "model", "backends", "defaults", "local", "embed", "rerank", "tools", "reasoning",
        "template",
    }
)


def _check_document(document: dict[str, Any], path: Path) -> None:
    unknown = sorted(set(document) - _TOP_LEVEL_TABLES)
    if unknown:
        raise ManifestError(
            f"{path.name}: unknown top-level table(s) {unknown}; a manifest has "
            "exactly [model], [backends.<kind>], an optional [defaults], an "
            "optional [local], an optional [tools], an optional [reasoning] and, for "
            "a model that embeds or reranks, its [embed] or [rerank]"
        )
    if "model" not in document:
        raise ManifestError(f"{path.name}: missing the [model] table")
    if "backends" not in document:
        raise ManifestError(f"{path.name}: missing every [backends.<kind>] table")


def _check_model_id(path: Path, model_id: str, expected_id: str) -> None:
    if "/" in model_id:
        raise ManifestError(
            f"{path.name}: manifest_model_id_slash — model.id {model_id!r} "
            "contains '/', which is reserved: a model id with a slash is an "
            "UPSTREAM model id (`<upstream>/<model>`), and the chat door tells "
            "the two apart by that one character"
        )
    if not MODEL_ID_PATTERN.match(model_id):
        raise ManifestError(
            f"{path.name}: model.id {model_id!r} must be lower-case and start with "
            "a letter or digit ([a-z0-9][a-z0-9._-]*)"
        )
    if model_id != expected_id:
        raise ManifestError(
            f"{path.name}: model.id is {model_id!r} but the file is named "
            f"{expected_id!r}; the id and the filename are the same thing"
        )


def _check_weights_of(path: Path, model: dict[str, Any], has_local: bool) -> None:
    weights_of = model.get("weights_of")
    if weights_of is None:
        return
    if not MODEL_ID_PATTERN.match(weights_of):
        raise ManifestError(
            f"{path.name}: weights_of_unknown — model.weights_of "
            f"{weights_of!r} is not a model id ([a-z0-9][a-z0-9._-]*)"
        )
    if weights_of == model["id"]:
        raise ManifestError(
            f"{path.name}: weights_of_chain — model.weights_of names this "
            "model itself. A model that shares its own weights shares "
            "nothing; omit the key"
        )
    if has_local:
        raise ManifestError(
            f"{path.name}: weights_of_local — this model shares the weights "
            f"of {weights_of!r} and carries a [local] table. The local form "
            f"belongs to the model that owns the download; take [local] out "
            f"of this file"
        )


def _check_model_sizes(path: Path, model: dict[str, Any]) -> None:
    if model["params_b"] <= 0:
        raise ManifestError(
            f"{path.name}: model.params_b must be positive, got {model['params_b']}"
        )
    if model["trained_context"] <= 0:
        raise ManifestError(
            f"{path.name}: model.trained_context must be positive, got "
            f"{model['trained_context']}"
        )
    if model["context_default"] > model["trained_context"]:
        raise ManifestError(
            f"{path.name}: model.context_default is {model['context_default']} "
            f"and the weights are trained at {model['trained_context']}. A host "
            f"may serve less than the checkpoint supports; it cannot serve more"
        )
    if model["context_default"] <= 0:
        raise ManifestError(
            f"{path.name}: model.context_default must be positive, got "
            f"{model['context_default']}"
        )


def _check_architecture(path: Path, model: dict[str, Any]) -> None:
    if model["architecture"] not in ARCHITECTURES:
        raise ManifestError(
            f"{path.name}: model.architecture is {model['architecture']!r}; it is one of "
            f"{list(ARCHITECTURES)}"
        )
    active = model.get("active_params_b")
    if model["architecture"] == "dense":
        if active is not None:
            raise ManifestError(
                f"{path.name}: model.active_params_b is stated on a dense model; a dense "
                "model reads all its parameters a token, and only a mixture of experts "
                "(architecture = \"moe\") has fewer active"
            )
        return
    if active is None:
        raise ManifestError(
            f"{path.name}: an architecture = \"moe\" model states model.active_params_b, "
            "the parameters (in billions) it reads a token"
        )
    if active <= 0 or active >= model["params_b"]:
        raise ManifestError(
            f"{path.name}: model.active_params_b is {active}, which must be above 0 and "
            f"below params_b ({model['params_b']}); a mixture of experts activates part "
            "of its parameters"
        )


def _check_model_labels(path: Path, model: dict[str, Any], has_local: bool) -> None:
    for key in ("display", "description"):
        if key in model and model[key].strip() == "":
            raise ManifestError(
                f"{path.name}: model.{key} is empty; a display fact nobody wrote "
                "is said by omitting the key, not by an empty string a screen "
                "would print as nothing"
            )
    unnamed = sorted(key for key in ("display", "description") if key not in model)
    if has_local and unnamed:
        raise ManifestError(
            f"{path.name}: [local] is present but [model] is missing {unnamed}; "
            "the lineup that table feeds is drawn as a tile, and a tile "
            "needs its label and its sentence from the same file as its "
            "numbers"
        )


def _check_modalities(path: Path, modalities: list[Any]) -> None:
    if not modalities:
        raise ManifestError(
            f"{path.name}: model.modalities is empty; a model that accepts no "
            f"input at all is not a model. It takes one or more of "
            f"{sorted(MODALITIES)}"
        )
    for index, entry in enumerate(modalities):
        if not isinstance(entry, str):
            raise ManifestError(
                f"{path.name}: model.modalities[{index}] must be a string, got "
                f"{type(entry).__name__}"
            )
        if entry not in MODALITIES:
            raise ManifestError(
                f"{path.name}: model.modalities[{index}] is {entry!r}; Crucible "
                f"knows {sorted(MODALITIES)}"
            )
    if len(set(modalities)) != len(modalities):
        raise ManifestError(
            f"{path.name}: model.modalities lists a modality twice: {modalities}"
        )


def _parse_model(document: dict[str, Any], path: Path, expected_id: str) -> dict[str, Any]:
    model = document["model"]
    if not isinstance(model, dict):
        raise ManifestError(f"{path.name}: [model] must be a table")
    check_table(
        f"{path.name} [model]", model, _MODEL_REQUIRED, _MODEL_OPTIONAL,
        error=ManifestError,
    )
    has_local = "local" in document
    _check_model_id(path, model["id"], expected_id)
    _check_weights_of(path, model, has_local)
    _check_model_sizes(path, model)
    _check_architecture(path, model)
    _check_model_labels(path, model, has_local)
    _check_modalities(path, model["modalities"])
    return model


def _check_engine(
    where: str,
    kind: str,
    block: dict[str, Any],
    serves_here: tuple[str, ...],
    modalities: list[str],
) -> None:
    engine = block["engine"]
    gguf = "file" in block or "forms" in block
    expected = block_engine(kind, serves_here, gguf=gguf)
    if engine == expected:
        return
    if kind in GGUF_BACKENDS and kind != LLAMA_WINDOWS and GGUF_ENGINE in (engine, expected):
        weights = (
            f"names a GGUF `file` ({block['file']!r})"
            if "file" in block
            else "states its forms, each one GGUF `file`"
            if gguf
            else "names no `file`, so its weights are the whole repo"
        )
        raise ManifestError(
            f"{where}: engine {engine!r}, and this block {weights}. On {kind} "
            f"{GGUF_ENGINE} serves one GGUF file and "
            f"{engine_for(kind, serves_here)!r} serves a repo; the weights' form "
            f"decides the engine, so this block's is {expected!r}"
        )
    family = class_family(serves_here)
    raise ManifestError(
        f"{where}: engine {engine!r} does not serve {family!r} models on "
        f"{kind}; that pairing's engine is {expected!r}. The family is "
        f"read off [model] modalities = {list(modalities)} as this block "
        f"serves them ({list(serves_here)}; `serves` narrows, never "
        "widens) and not out of the engine name, so an engine cannot be "
        "chosen by naming it"
    )


def _backend_engine_args(where: str, block: dict[str, Any]) -> tuple[str, ...]:
    engine_args = block.get("engine_args", [])
    for index, argument in enumerate(engine_args):
        if not isinstance(argument, str):
            raise ManifestError(
                f"{where}: engine_args[{index}] must be a string, got "
                f"{type(argument).__name__}"
            )
    return tuple(engine_args)


def _check_llama_files(where: str, block: dict[str, Any], serves_here: tuple[str, ...]) -> None:
    if "file" not in block and "forms" not in block:
        raise ManifestError(
            f"{where}: llama-server needs `file`, the one GGUF in "
            f"{block['hf_repo']!r} this row is. A GGUF repo holds every "
            "quantization of a model and this server pulls one"
        )
    if "image" in serves_here and "mmproj" not in block:
        raise ManifestError(
            f"{where}: [model] modalities declares 'image' and this block "
            f"serves it ({list(serves_here)}), and it names no `mmproj`. Half a vision model is a model "
            "that loads and then cannot see; the projector is not "
            "optional (docs/internals/config-envs-weights.md, \"Model manifests\")"
        )
    if "image" not in serves_here and "mmproj" in block:
        raise ManifestError(
            f"{where}: mmproj {block['mmproj']!r} names a vision "
            f"projector, and this block serves {list(serves_here)}. Either "
            "serve 'image' here or take the projector out"
        )
    for key in ("file", "mmproj"):
        name = block.get(key)
        if name is not None and (name != Path(name).name or name.startswith(".")):
            raise ManifestError(
                f"{where}: {key} {name!r} must be a plain file name "
                "inside the repo, not a path"
            )


def _check_backend_files(
    where: str, kind: str, block: dict[str, Any], serves_here: tuple[str, ...]
) -> None:
    if block["engine"] == GGUF_ENGINE:
        _check_llama_files(where, block, serves_here)
        return
    if "forms" in block:
        raise ManifestError(
            f"{where}: forms on a {block['engine']!r} block. A form is one GGUF file "
            f"of the block's repo at its revision, which {GGUF_ENGINE} loads; with "
            f"{block['engine']!r} the whole repo is the weights, and a second "
            "precision of it is a second repo — a second model id today"
        )
    extra = sorted({"file", "mmproj"} & set(block))
    if extra:
        raise ManifestError(
            f"{where}: {extra} belong to a llama-windows block, or a "
            f"{GGUF_ENGINE} block on another backend that has it. On "
            f"{kind} with {block['engine']!r} the whole repo is the weights and "
            "there is no file to choose"
        )


def _check_vision_flags(
    where: str, serves_here: tuple[str, ...], engine_args: tuple[str, ...]
) -> None:
    if "image" in serves_here and SKIP_MM_PROFILING in engine_args:
        raise ManifestError(
            f"{where}: engine_args carries {SKIP_MM_PROFILING!r} while "
            f"[model] modalities declares 'image' and this block serves it. "
            f"That flag stops vLLM "
            f"reserving for an image, so it belongs only to a model this "
            f"server serves text-only; take it out and measure "
            f"--gpu-memory-utilization again with the image profiled in "
            f"(docs/internals/config-envs-weights.md, \"Model manifests\")"
        )
    if "image" in serves_here and LANGUAGE_MODEL_ONLY in engine_args:
        raise ManifestError(
            f"{where}: engine_args carries {LANGUAGE_MODEL_ONLY!r} while "
            f"[model] modalities declares 'image' and this block serves it. "
            f"That flag makes vLLM skip "
            f"loading the vision tower, so this engine would answer every "
            f"page from the text alone — a well-formed reading of something "
            f"it was never shown. It belongs only to a model this server "
            f"serves text-only"
        )


def _backend_context(where: str, block: dict[str, Any], trained: int) -> int | None:
    backend_context = block.get("context_default")
    if backend_context is not None and backend_context <= 0:
        raise ManifestError(
            f"{where}: context_default must be positive, got {backend_context}"
        )
    if backend_context is not None and backend_context > trained:
        raise ManifestError(
            f"{where}: context_default is {backend_context} and the weights "
            f"are trained at {trained}. An accelerator with "
            f"room to spare does not give a checkpoint a longer memory"
        )
    return backend_context


def _backend_max_context(
    where: str, block: dict[str, Any], trained: int, served_here: int
) -> int | None:
    block_max = block.get("max_context")
    if block_max is None:
        return None
    if block_max <= 0:
        raise ManifestError(f"{where}: max_context must be positive, got {block_max}")
    if block_max > trained:
        raise ManifestError(
            f"{where}: max_context is {block_max} and the weights are "
            f"trained at {trained}. No load may start "
            "an engine past what the checkpoint's positions reach"
        )
    if block_max < served_here:
        raise ManifestError(
            f"{where}: max_context is {block_max} and this block serves "
            f"{served_here} by default. The largest context a load may "
            "ask for cannot be smaller than the one a load that asks for "
            "nothing gets; lower context_default or raise max_context"
        )
    return block_max


def _check_memory_values(where: str, table: dict[str, Any]) -> None:
    for key in ("weights_bytes", "kv_bytes_per_token"):
        if key in table and table[key] <= 0:
            raise ManifestError(f"{where}: {key} must be positive, got {table[key]}")
    if table["overhead_bytes"] < 0:
        raise ManifestError(
            f"{where}: overhead_bytes cannot be negative, got "
            f"{table['overhead_bytes']}"
        )
    if table["basis"] not in MEMORY_BASES:
        raise ManifestError(
            f"{where}: basis {table['basis']!r} is not one "
            f"of {sorted(MEMORY_BASES)}"
        )
    if table["measured_at_context"] <= 0:
        raise ManifestError(
            f"{where}: measured_at_context must be positive, got "
            f"{table['measured_at_context']}"
        )


def _check_memory_agrees(where: str, terms: MemoryTerms, served: int, stated: int) -> None:
    if terms.measured_at_context != served:
        raise ManifestError(
            f"{where}: measured_at_context is "
            f"{terms.measured_at_context} and this block serves "
            f"{served}. An estimate is only true at the context it was "
            f"taken at; state the terms at the context this block runs, "
            f"or move the block's context_default to match what was "
            f"measured (docs/FITS-AND-THE-CARD.md section 0b)"
        )
    from_terms = terms.bytes_for(context=served, concurrency=1)
    drift = abs(from_terms - stated) / stated
    if drift > MEMORY_TERMS_TOLERANCE:
        raise ManifestError(
            f"{where}: the terms come to {from_terms} bytes at "
            f"{served} tokens and memory_bytes_estimate says {stated} — "
            f"{drift:.1%} apart, past the {MEMORY_TERMS_TOLERANCE:.0%} a "
            f"parts-against-whole reading is allowed. One of the two is "
            f"wrong and the manifest does not say which; check for GB "
            f"where GiB was meant, and for KV terms computed from config.json "
            f"on a backend whose card says otherwise"
        )


def _parse_kv_blocks(where: str, table: Any) -> KvBlocks:
    if not isinstance(table, dict):
        raise ManifestError(f"{where}: must be a table")
    check_table(where, table, _KV_BLOCKS_REQUIRED, error=ManifestError)
    for key in ("tokens", "bytes"):
        if table[key] <= 0:
            raise ManifestError(f"{where}: {key} must be positive, got {table[key]}")
    if table["state_blocks"] < 0:
        raise ManifestError(
            f"{where}: state_blocks cannot be negative, got {table['state_blocks']}"
        )
    return KvBlocks(
        tokens=table["tokens"], bytes=table["bytes"], state_blocks=table["state_blocks"]
    )


def _parse_memory(
    where: str, block: dict[str, Any], served: int, engine: str
) -> MemoryTerms | None:
    table = block.get("memory")
    if table is None:
        return None
    memory_where = f"{where}.memory"
    if not isinstance(table, dict):
        raise ManifestError(f"{memory_where}: must be a table")
    # vLLM allocates KV in whole blocks, and a hybrid model's blocks are hundreds of
    # tokens with state blocks on top (KvBlocks): a rate cannot say what its pool needs.
    kv = _MEMORY_KV_BLOCKS if engine == "vllm" else _MEMORY_KV_RATE
    if engine == "vllm" and "kv_bytes_per_token" in table:
        raise ManifestError(
            f"{memory_where}: a vLLM block states its KV as kv_blocks = {{ tokens, bytes, "
            "state_blocks }, not kv_bytes_per_token: vLLM sizes the pool in whole blocks "
            "(its log's \"Setting attention block size to N tokens\"), and a rate "
            "under-asks for a hybrid model's state blocks (KvBlocks in crucible/manifests.py)"
        )
    check_table(memory_where, table, {**_MEMORY_REQUIRED, **kv}, error=ManifestError)
    _check_memory_values(memory_where, table)
    terms = MemoryTerms(
        weights_bytes=table["weights_bytes"],
        overhead_bytes=table["overhead_bytes"],
        kv_bytes_per_token=table.get("kv_bytes_per_token"),
        kv_blocks=(
            _parse_kv_blocks(f"{memory_where}.kv_blocks", table["kv_blocks"])
            if "kv_blocks" in table
            else None
        ),
        basis=table["basis"],
        measured_at_context=table["measured_at_context"],
    )
    _check_memory_agrees(memory_where, terms, served, block["memory_bytes_estimate"])
    return terms


MAX_STATED_BITS = 32


def _check_stated_bits(where: str, spec: BackendSpec) -> None:
    """`bits` is the block's weight precision, the second key of the automatic pick
    (docs/VERB-SIZING.md rule 3). Stated, so the pick never reads it out of a name; checked
    against what the block's file, repo and dtype imply, so the two can never disagree."""
    if spec.bits is None:
        return
    if below_floor(spec.bits):
        raise ManifestError(
            f"{where}: bits = {spec.bits}, and nothing under {MIN_WEIGHT_BITS} bits "
            "is ever offered (Owen, 2026-09-26: \"no less than 4\")"
        )
    if spec.bits > MAX_STATED_BITS:
        raise ManifestError(
            f"{where}: bits = {spec.bits}; no weights are wider than "
            f"{MAX_STATED_BITS} bits"
        )
    implied = implied_bits(replace(spec, bits=None))
    if implied is not None and implied != spec.bits:
        raise ManifestError(
            f"{where}: bits = {spec.bits}, but the block's file, repo or dtype says "
            f"{implied}-bit; one of the two is wrong"
        )


def _backend_block(where: str, kind: str, block: Any) -> dict[str, Any]:
    if kind not in BACKEND_ENGINES:
        raise ManifestError(
            f"{where}: {kind!r} is not a Crucible backend; the backends are "
            f"{sorted(BACKEND_ENGINES)}"
        )
    if not isinstance(block, dict):
        raise ManifestError(f"{where}: must be a table")
    check_table(where, block, _BACKEND_REQUIRED, _BACKEND_OPTIONAL, error=ManifestError)
    return block


def _check_estimate(where: str, table: dict[str, Any]) -> None:
    if table["memory_bytes_estimate"] <= 0:
        raise ManifestError(
            f"{where}: memory_bytes_estimate must be positive, got "
            f"{table['memory_bytes_estimate']}"
        )


def _check_block_numbers(where: str, block: dict[str, Any]) -> None:
    """A block with forms leaves file, bits and memory to them; a block without states
    its own estimate."""
    if "forms" in block:
        stated = [key for key in FORM_OWNED_KEYS if key in block]
        if stated:
            raise ManifestError(
                f"{where}: {stated} stated on a block that has forms. Each form states "
                "its own file, bits, memory_bytes_estimate, memory and card; the block keeps "
                "only what its forms share, so no number has two owners"
            )
        return
    if "memory_bytes_estimate" not in block:
        raise ManifestError(f"{where}: missing required key(s) ['memory_bytes_estimate']")
    _check_estimate(where, block)


def _check_card_figure(where: str, table: dict[str, Any]) -> None:
    if table["basis"] not in MEMORY_BASES:
        raise ManifestError(
            f"{where}: basis {table['basis']!r} is not one of {sorted(MEMORY_BASES)}"
        )
    for key in ("machine",):
        if not table[key].strip():
            raise ManifestError(f"{where}: {key} is empty; say which machine took the figure")
    stated = table["date"]
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", stated):
            raise ValueError(stated)
        _date.fromisoformat(stated)
    except ValueError:
        raise ManifestError(
            f"{where}: date {stated!r} is not an ISO date (YYYY-MM-DD, quoted)"
        ) from None
    if "note" in table and not table["note"].strip():
        raise ManifestError(f"{where}: note is empty; leave it out instead")


def _check_engine_build(where: str, table: dict[str, Any], engine: str) -> None:
    """A stated engine_build must name the engine's version, or it could never be compared
    with the pinned build and would hide a stale figure."""
    from .enginebuild import version_of

    if "engine_build" in table and version_of(engine, table["engine_build"]) is None:
        raise ManifestError(
            f"{where}: engine_build {table['engine_build']!r} does not name a {engine} "
            "version; say it as the measuring run printed it (\"vllm 0.29.0\", "
            "\"llama.cpp b13002\") or leave it out"
        )


def _card_table(
    where: str, table: dict[str, Any], key: str, required: dict[str, Any], engine: str
) -> dict[str, Any]:
    figure = table[key]
    figure_where = f"{where}.{key}"
    if not isinstance(figure, dict):
        raise ManifestError(f"{figure_where}: must be a table")
    check_table(figure_where, figure, required, _CARD_FIGURE_OPTIONAL, error=ManifestError)
    _check_card_figure(figure_where, figure)
    _check_engine_build(figure_where, figure, engine)
    return figure


def _parse_card(where: str, block: dict[str, Any], engine: str) -> ModelCard | None:
    table = block.get("card")
    if table is None:
        return None
    card_where = f"{where}.card"
    allowed = {key: dict for key in (*_CARD_SPEED_FIGURES, "recall")}
    check_table(card_where, table, {}, allowed, error=ManifestError)
    figures: dict[str, Any] = {}
    for key in _CARD_SPEED_FIGURES:
        if key in table:
            found = _card_table(card_where, table, key, _CARD_SPEED_REQUIRED, engine)
            if found["tok_s"] <= 0:
                raise ManifestError(f"{card_where}.{key}: tok_s must be positive")
            figures[key] = CardFigure(
                tok_s=found["tok_s"], basis=found["basis"], machine=found["machine"],
                date=found["date"], note=found.get("note"),
                engine_build=found.get("engine_build"),
            )
    if "recall" in table:
        found = _card_table(card_where, table, "recall", _CARD_RECALL_REQUIRED, engine)
        if found["tokens"] <= 0 or found["of"] <= 0 or not 0 <= found["found"] <= found["of"]:
            raise ManifestError(
                f"{card_where}.recall: tokens and of must be positive and found between 0 "
                f"and of, got tokens {found['tokens']}, found {found['found']} of {found['of']}"
            )
        figures["recall"] = RecallFigure(
            tokens=found["tokens"], found=found["found"], of=found["of"],
            basis=found["basis"], machine=found["machine"], date=found["date"],
            note=found.get("note"), engine_build=found.get("engine_build"),
        )
    return ModelCard(**figures)


def _form_table(where: str, entry: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ManifestError(f"{where}: must be a table ([[...forms]])")
    check_table(where, entry, _FORM_REQUIRED, _FORM_OPTIONAL, error=ManifestError)
    if not FORM_NAME_PATTERN.match(entry["name"]):
        raise ManifestError(
            f"{where}: name {entry['name']!r} must be lower-case and start with a "
            "letter or digit ([a-z0-9][a-z0-9_.-]*); it is what a request's `form` says"
        )
    _check_estimate(where, entry)
    file = _gguf_name(where, "file", entry["file"])
    if file != Path(file).name or file.startswith("."):
        raise ManifestError(
            f"{where}: file {file!r} must be a plain file name inside the repo, not a path"
        )
    return entry


def _check_form_order(where: str, forms: list[ModelForm]) -> None:
    """Best first: each form narrower and smaller than the one before, so the first that
    fits is the best that fits and a later form is never picked over a better one."""
    for before, after in zip(forms, forms[1:]):
        if after.bits >= before.bits or after.memory_bytes_estimate >= before.memory_bytes_estimate:
            raise ManifestError(
                f"{where}: forms are best first, each narrower and smaller than the one "
                f"before; {after.name!r} ({after.bits}-bit, {after.memory_bytes_estimate} "
                f"bytes) follows {before.name!r} ({before.bits}-bit, "
                f"{before.memory_bytes_estimate} bytes)"
            )


def _parse_forms(
    where: str, block: dict[str, Any], served: int, shared: BackendSpec
) -> tuple[ModelForm, ...]:
    entries = block["forms"]
    if len(entries) < 2:
        raise ManifestError(
            f"{where}: forms lists {len(entries)} form(s). A block with one form says "
            "so by stating its file, bits and memory itself; forms are for two or more"
        )
    forms: list[ModelForm] = []
    for index, entry in enumerate(entries):
        form_where = f"{where}.forms[{index}]"
        table = _form_table(form_where, entry)
        form = ModelForm(
            name=table["name"],
            bits=table["bits"],
            file=table["file"],
            memory_bytes_estimate=table["memory_bytes_estimate"],
            memory=_parse_memory(form_where, table, served, shared.engine),
            card=_parse_card(form_where, table, shared.engine),
        )
        _check_stated_bits(form_where, replace(shared, file=form.file, bits=form.bits))
        forms.append(form)
    for key in ("name", "file"):
        values = [getattr(form, key) for form in forms]
        if len(set(values)) != len(values):
            raise ManifestError(f"{where}: two forms state the same {key}: {values}")
    if block.get("mmproj") in {form.file for form in forms}:
        raise ManifestError(
            f"{where}: mmproj is also a form's file; the projector is a second file"
        )
    _check_form_order(where, forms)
    return tuple(forms)


def _parse_backend(kind: str, block: Any, path: Path, model: dict[str, Any]) -> BackendSpec:
    where = f"{path.name} [backends.{kind}]"
    block = _backend_block(where, kind, block)
    modalities = model["modalities"]
    serves_here = _parse_serves(where, block, modalities)
    _check_engine(where, kind, block, serves_here, modalities)
    _check_hf_pin(where, block)
    _check_block_numbers(where, block)
    engine_args = _backend_engine_args(where, block)
    _check_backend_files(where, kind, block, serves_here)
    _check_vision_flags(where, serves_here, engine_args)
    trained = model["trained_context"]
    backend_context = _backend_context(where, block, trained)
    served = backend_context or model["context_default"]
    block_max = _backend_max_context(where, block, trained, served)
    spec = BackendSpec(
        backend=kind,
        engine=block["engine"],
        hf_repo=block["hf_repo"],
        revision=block["revision"],
        memory_bytes_estimate=block.get("memory_bytes_estimate", 0),
        engine_args=engine_args,
        context_default=backend_context,
        max_context=block_max,
        memory=_parse_memory(where, block, served, block["engine"]),
        file=block.get("file"),
        mmproj=block.get("mmproj"),
        serves=serves_here,
        bits=block.get("bits"),
        card=_parse_card(where, block, block["engine"]),
    )
    if "forms" in block:
        return replace(spec, forms=_parse_forms(where, block, served, spec))
    _check_stated_bits(where, spec)
    return spec


def _parse_backends(table: Any, path: Path, model: dict[str, Any]) -> dict[str, BackendSpec]:
    if not isinstance(table, dict):
        raise ManifestError(f"{path.name}: [backends] must hold one table per backend")
    if not table:
        raise ManifestError(
            f"{path.name}: no backend blocks; a model nothing can serve is not a model"
        )
    return {kind: _parse_backend(kind, block, path, model) for kind, block in table.items()}


def _parse_verbs(
    document: dict[str, Any], path: Path, modalities: tuple[str, ...]
) -> tuple[EmbedSpec | None, RerankSpec | None]:
    """A model's [embed] or [rerank] table: the input format that belongs to its weights
    (crucible/verbspec.py). One model is one or the other, and reads text only."""
    stated = [name for name in ("embed", "rerank") if name in document]
    if not stated:
        return None, None
    if len(stated) > 1:
        raise ManifestError(
            f"{path.name}: [embed] and [rerank] both; a model writes vectors or judges "
            "relevance with its own prompt, never both"
        )
    if modalities != ("text",):
        raise ManifestError(
            f"{path.name}: [{stated[0]}] on a model whose modalities are "
            f"{list(modalities)}; its format is written for text alone"
        )
    try:
        if "embed" in document:
            return parse_embed(document["embed"], f"{path.name} [embed]"), None
        return None, parse_rerank(document["rerank"], f"{path.name} [rerank]")
    except VerbSpecError as exc:
        raise ManifestError(str(exc)) from None


def _parse(document: dict[str, Any], path: Path, expected_id: str) -> ModelManifest:
    _check_document(document, path)
    model = _parse_model(document, path, expected_id)
    backends = _parse_backends(document["backends"], path, model)
    modalities = tuple(model["modalities"])
    embed, rerank = _parse_verbs(document, path, modalities)
    defaults = document.get("defaults")
    local = document.get("local")
    return ModelManifest(
        id=model["id"],
        family=model["family"],
        params_b=model["params_b"],
        architecture=model["architecture"],
        active_params_b=model.get("active_params_b"),
        context_default=model["context_default"],
        trained_context=model["trained_context"],
        modalities=modalities,
        backends=backends,
        path=path,
        defaults=NO_DEFAULTS if "defaults" not in document else _parse_defaults(defaults, path),
        display=model.get("display"),
        description=model.get("description"),
        weights_of=model.get("weights_of"),
        local=None if "local" not in document else _parse_local(local, path, modalities),
        embed=embed,
        rerank=rerank,
        tools=None if "tools" not in document else _parse_tools(document["tools"], path),
        reasoning=(
            None
            if "reasoning" not in document
            else _parse_reasoning(document["reasoning"], path)
        ),
        template=(
            None
            if "template" not in document
            else _parse_template(document["template"], path, backends)
        ),
    )


WEIGHTS_OF_SHARED_FACTS: tuple[str, ...] = (
    "family",
    "params_b",
    "architecture",
    "active_params_b",
    "trained_context",
    "defaults",
)

WEIGHTS_OF_PIN_FIELDS: tuple[str, ...] = ("hf_repo", "revision", "file")


def _weights_base(manifest: ModelManifest, directory: Path) -> ModelManifest:
    where = manifest.path.name
    base_id = manifest.weights_of
    base_path = directory / f"{base_id}.toml"
    if not base_path.is_file():
        known = sorted(p.stem for p in directory.glob("*.toml"))
        raise ManifestError(
            f"{where}: weights_of_unknown — model.weights_of is {base_id!r} and "
            f"there is no {base_path.name} beside it; this catalog ships {known}"
        )
    base = _load_unresolved(base_id, directory)
    if base.weights_of is not None:
        raise ManifestError(
            f"{where}: weights_of_chain — model.weights_of is {base_id!r}, which "
            f"itself shares the weights of {base.weights_of!r}. An alias names "
            "the model that OWNS the download; a folder has one owner, so an "
            "alias of an alias is refused, and so is aliasing a base to "
            "something else"
        )
    return base


def _differing(here: Any, there: Any, names: tuple[str, ...], there_name: str) -> tuple[list[str], str]:
    differing = [name for name in names if getattr(here, name) != getattr(there, name)]
    detail = "; ".join(
        f"{name}: {getattr(here, name)!r} here, {getattr(there, name)!r} in {there_name}"
        for name in differing
    )
    return differing, detail


def _check_shared_facts(manifest: ModelManifest, base: ModelManifest) -> None:
    differing, detail = _differing(manifest, base, WEIGHTS_OF_SHARED_FACTS, base.path.name)
    if differing:
        raise ManifestError(
            f"{manifest.path.name}: weights_of_fact_mismatch — this model shares the weights "
            f"of {manifest.weights_of!r} and states {differing} differently ({detail}). "
            "These are facts about the weights, and the weights are one set of "
            "bytes"
        )


def _check_shared_pins(manifest: ModelManifest, base: ModelManifest) -> None:
    where = manifest.path.name
    for kind, spec in sorted(manifest.backends.items()):
        base_spec = base.backends.get(kind)
        if base_spec is None:
            raise ManifestError(
                f"{where}: weights_of_backend_missing — [backends.{kind}] is "
                f"declared here and {base.path.name} declares no {kind} block "
                f"(it declares {sorted(base.backends)}). There is no download of "
                f"{manifest.weights_of!r} on {kind} to share"
            )
        if spec.forms or base_spec.forms:
            raise ManifestError(
                f"{where}: weights_of_forms — [backends.{kind}] shares "
                f"{manifest.weights_of!r}'s download and one of the two blocks states "
                "forms. Which form an alias shares is not something a manifest says "
                "yet; give the alias its own block"
            )
        pins, detail = _differing(spec, base_spec, WEIGHTS_OF_PIN_FIELDS, base.path.name)
        if pins:
            raise ManifestError(
                f"{where}: weights_of_pin_mismatch — [backends.{kind}] shares "
                f"{manifest.weights_of!r}'s download and pins it differently ({detail}). "
                "One folder holds one pin"
            )


def resolve_weights_of(manifest: ModelManifest, directory: Path) -> ModelManifest:
    if manifest.weights_of is None:
        return manifest
    base = _weights_base(manifest, directory)
    _check_shared_facts(manifest, base)
    _check_shared_pins(manifest, base)
    return replace(manifest, weights_base=base)


def parse_manifest(
    text: str, path: Path, expected_id: str, *, directory: Path | None = None
) -> ModelManifest:
    manifest = _parse_text(text, path, expected_id)
    return resolve_weights_of(
        manifest, directory if directory is not None else path.parent
    )


def _parse_text(text: str, path: Path, expected_id: str) -> ModelManifest:
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ManifestError(f"{path.name}: not valid TOML: {exc}") from exc
    return _parse(document, path, expected_id)


def _load_unresolved(model_id: str, root: Path) -> ModelManifest:
    path = root / f"{model_id}.toml"
    if not path.is_file():
        known = sorted(p.stem for p in root.glob("*.toml"))
        raise ManifestError(
            f"no manifest for model {model_id!r} at {path}; this build ships {known}"
        )
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"could not read {path}: {exc}") from exc
    return _parse_text(text, path, model_id)


def load_manifest(model_id: str, directory: Path | None = None) -> ModelManifest:
    root = directory if directory is not None else manifests_dir()
    return resolve_weights_of(_load_unresolved(model_id, root), root)


def aliases_of(manifest: ModelManifest) -> tuple[ModelManifest, ...]:
    if manifest.weights_of is not None:
        return ()
    found = load_all_manifests(manifest.path.parent)
    return tuple(
        other for other in found.values() if other.weights_of == manifest.id
    )


def load_all_manifests(directory: Path | None = None) -> dict[str, ModelManifest]:
    root = directory if directory is not None else manifests_dir()
    manifests: dict[str, ModelManifest] = {}
    for path in sorted(root.glob("*.toml"), key=lambda p: p.stem):
        manifests[path.stem] = load_manifest(path.stem, root)
    return manifests

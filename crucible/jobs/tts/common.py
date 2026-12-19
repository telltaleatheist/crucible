from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, cast

from ... import accelerator, engines, hosttools, jobenv, ttsplan, voicerepo, weights
from ...backend import MLX_DARWIN
from ...cardkinds import KIND_TTS
from ...clock import utcnow
from ...config import Config
from ...engines import EngineError, NarratorEngine, find_free_port, start_engine
from ...errors import ApiError
from ...narratorengines import (
    DOCUMENT_READERS,
    DRAMA3,
    DRAMA3_MLX_SERVING_ENV,
    HIGGS_V3,
    NARRATOR_ENGINE_EDGES,
    engine_unavailable,
)
from ...narratorvoices import not_served_here, write_document
from ...residency import (
    DEFAULT_READY_TIMEOUT_SECONDS,
    Occupant,
    Residency,
    ResidentVoice,
    say_to,
)
from ...voicecatalog import load_all_voices, ref_state, unserved_pins, unserved_ref_state
from ...voicereference import ReferenceError, VoiceReference, parse_reference
from ...voices import VoiceBackendSpec, VoiceError, VoiceManifest
from ..base import ModelDescriptor
from ..template import ManifestCatalog

__all__ = [
    "describe_voices",
    "known_voice",
    "load_voices",
    "occupy_voice",
    "require_loadable",
    "require_reference",
    "voice_provenance",
    "voice_rows",
]


def stored_reference(manifest: VoiceManifest) -> VoiceReference | None:
    """A zero-shot voice's own reference: its stored clip (`[voice.anchor]`, Owen 2026-12-13:
    "ref clips for zero shot can be added to crucible as model entries, just like a normal
    model, but the have the model set to the base model instead of a fine tune"). None
    when the voice stores none."""
    import hashlib

    from ...voiceanchor import verify

    if manifest.kind != "zeroshot" or manifest.anchor is None:
        return None
    try:
        audio = verify(manifest).read_bytes()
    except (VoiceError, OSError) as exc:
        raise ApiError(400, "reference_required", str(exc), {"voice": manifest.id}) from None
    return VoiceReference(
        audio=audio, transcript=manifest.anchor.transcript, name=f"{manifest.id} (stored)",
        seconds=manifest.anchor.seconds, sha256=hashlib.sha256(audio).hexdigest())


def require_reference(
    manifest: VoiceManifest, reference: Any
) -> VoiceReference | None:
    """A zero-shot load's reference: the request's own clip when it carries one (it overrides
    the voice's stored clip), else the stored clip, else `reference_required`."""
    if manifest.kind == "zeroshot":
        if reference is None and manifest.anchor is not None:
            return stored_reference(manifest)
        if reference is None:
            raise ApiError(
                400,
                "reference_required",
                f"voice {manifest.id!r} is a zeroshot voice: it is the base "
                "weights conditioned on a recording, and this load carries no "
                "`params.reference`. Send "
                '`{"data": "<base64 wav>", "transcript": "<the book-exact text '
                'spoken in it>"}`. Without one the engine would come up in the '
                "model's own voice — a different speaker at 12 % of the "
                "narrator ceiling — under this voice's id",
                {"voice": manifest.id, "kind": manifest.kind},
            )
    elif reference is not None:
        raise ApiError(
            400,
            "reference_not_allowed",
            f"voice {manifest.id!r} is a {manifest.kind} voice and this load "
            "carries a `params.reference`. A checkpoint's voice is in its "
            "weights and a token voice's is in the engine; a reference here "
            "would clone from the clip and leave the weights this load names "
            "doing nothing",
            {"voice": manifest.id, "kind": manifest.kind},
        )
    if reference is None:
        return None
    try:
        return parse_reference(reference.model_dump())
    except ReferenceError as exc:
        raise ApiError(
            400, exc.code, str(exc), {"voice": manifest.id}
        ) from None


VOICES: ManifestCatalog[VoiceManifest] = ManifestCatalog(
    lambda: load_all_voices(),
    VoiceError,
    unreadable_code="voices_unreadable",
    what="voice manifests",
    unknown="manifest for voice",
    unknown_code="unknown_voice",
)


def load_voices() -> dict[str, VoiceManifest]:
    return VOICES.all()


def known_voice(voice_id: str) -> VoiceManifest:
    return VOICES.known(voice_id)


def is_voice(model_id: str) -> bool:
    """Whether ``model_id`` names a voice this server can load (test voices too: they load
    by name), for the doors that take a text model or a voice: a lease and a queue session."""
    try:
        return model_id in load_voices()
    except ApiError:
        return False


def describe_voices(config: Config, residency: Residency) -> list[ModelDescriptor]:
    backend_kind = config.backend_kind
    rows: list[ModelDescriptor] = []
    # Test voices stay in (voices.TEST_KEY): this is the list a job's `model` is checked
    # against (jobs.resolve_model), and a test voice is loaded by naming it. What apps are
    # offered is voice_rows, the catalog and the capability candidates, which skip them.
    for manifest in load_voices().values():
        if manifest.supports(backend_kind):
            spec = manifest.spec(backend_kind)
            revision, source, estimate = (
                spec.weights_identity,
                spec.hf_repo if spec.hf_repo is not None else f"path:{spec.path}",
                spec.memory_bytes_estimate,
            )
            installed = weights.installed(config, manifest, spec) is not None
        else:
            revision, source, estimate, installed = "", "", 0, False
        rows.append(
            ModelDescriptor(
                id=manifest.id,
                revision=revision,
                source=source,
                installed=installed,
                resident=residency.is_resident(KIND_TTS, manifest.id),
                vram_bytes=estimate,
            )
        )
    return rows


def _orphan(
    voice_id: str, source: str | None, residency: Residency,
    *, store: Any | None,
) -> bool | None:
    if store is None:
        return None
    if source != "local":
        return False
    if residency.is_resident(KIND_TTS, voice_id):
        return False
    running = store.running
    if running is not None and running.model == voice_id:
        return False
    return not any(job.model == voice_id for job in store.queued())


VOICE_ROW_FIELDS: dict[str, Any] = {
    "id": None, "display": None, "kind": None, "language": None,
    "narrator_engine": None, "backend_supported": False, "installed": False,
    "resident": False, "orphan": None, "loadable": False, "reason": None,
    "revision": None, "fingerprint": None, "source": None, "identity_basis": None,
    "memory_bytes_estimate": None, "estimate_basis": None, "serving": None,
    "max_chars": None, "max_chars_basis": None, "pace_basis": None,
    "inherited_from": None, "manifest": None, "sample_rate": None, "takes": 0,
    "needs_reference": False, "pace": None,
    "ref": None, "latest_revision": None, "update_available": False,
    "update_checked_at": None, "update_error": None,
    "sampling": None, "edge_fade_ms": None, "edges": None, "chunk_gap": None,
    "reference_seconds_cap": None, "allowed_controls": None,
    "history_modes": ["none"], "anchor": None, "anchors": [], "anchor_layout": None,
    "target_chars": None,
    "adapter": None, "base_revision": None,
}


def voice_row(**fields: Any) -> dict[str, Any]:
    stray = sorted(set(fields) - set(VOICE_ROW_FIELDS))
    if stray:
        raise KeyError(f"a /v1/voices row has no field(s) {stray}")
    return {**VOICE_ROW_FIELDS, **fields}


def _unloadable_reason(
    config: Config, backend: Any, manifest: VoiceManifest, spec: VoiceBackendSpec,
    is_installed: bool,
) -> str | None:
    env = jobenv.env_status(
        config.home,
        jobenv.tts_env(manifest.narrator_engine, backend.kind),
        backend.kind,
    )
    unserved = not_served_here(manifest, backend.kind)
    if unserved is not None:
        return unserved
    estimate = spec.memory_bytes_estimate
    if estimate > backend.gpu.vram_bytes:
        return (
            f"needs {estimate / 1024 ** 3:.1f} GiB and "
            f"{backend.gpu.name} has {backend.gpu.vram_bytes / 1024 ** 3:.1f}"
            " GiB in total"
        )
    if not env.installed:
        return (
            f"the tts env for {manifest.narrator_engine} is not ready: "
            f"{env.detail}"
        )
    if not is_installed and spec.source == weights.LOCAL:
        return (
            f"no weights at {spec.path} — this voice names a directory on "
            "this server, which Crucible does not fetch and cannot replace"
        )
    if not is_installed:
        directory = weights.subject_dir(config, manifest, backend.kind)
        return f"no weights at {directory} — run `{manifest.pull_command}`"
    return None


def _backend_fields(
    config: Config, backend: Any, manifest: VoiceManifest
) -> dict[str, Any]:
    unavailable = engine_unavailable(manifest.narrator_engine, backend.kind)
    if unavailable is not None:
        return {"backend_supported": False, "reason": unavailable}
    if not manifest.supports(backend.kind):
        return {
            "backend_supported": False,
            "reason": (
                f"{manifest.path.name} has no {backend.kind} block; it declares "
                f"{sorted(manifest.backends)}"
            ),
        }
    spec = manifest.spec(backend.kind)
    is_installed = weights.installed(config, manifest, spec) is not None
    reason = _unloadable_reason(config, backend, manifest, spec, is_installed)
    return {
        "backend_supported": True,
        "installed": is_installed,
        "loadable": reason is None,
        "reason": reason,
        "revision": spec.weights_identity,
        "fingerprint": manifest.fingerprint(backend.kind),
        **voice_identity(spec),
        "source": spec.source,
        "identity_basis": spec.identity_basis,
        "memory_bytes_estimate": spec.memory_bytes_estimate,
        "estimate_basis": spec.estimate_basis,
        "max_chars": spec.max_chars,
        "max_chars_basis": spec.max_chars_basis,
        **_arm_facts(spec),
        "edges": voice_edges(manifest, spec),
    }


def voice_identity(spec: VoiceBackendSpec) -> dict[str, str | None]:
    """The fingerprint's parts as fields (BF-16): `adapter`, the Drama 3 LoRA's sha12 or null,
    and `base_revision`, the weights it runs over. The same voice on two machines has the same
    id and adapter; the base differs per machine by design (the PC's GPTQ int4, the Mac's pin),
    so a voice without an adapter compares by `revision`."""
    identity = spec.weights_identity
    if spec.adapter is None or identity is None or "+lora-" not in identity:
        return {"adapter": None, "base_revision": identity}
    base, _, adapter = identity.partition("+lora-")
    return {"adapter": adapter, "base_revision": base}


def voice_edges(manifest: VoiceManifest, spec: VoiceBackendSpec) -> dict[str, bool | float] | None:
    """How this voice's chunks join on this arm: the engine's numbers, or the fades its manifest
    states instead. None for an engine with no row, which nothing here serves."""
    engine = NARRATOR_ENGINE_EDGES.get(manifest.narrator_engine)
    if engine is None:
        return None
    stated = spec.to_dict()["edge_fade_ms"]
    if stated is None:
        return dict(engine)
    return {**engine, "fade_in_ms": stated["in"], "fade_out_ms": stated["out"]}


def _arm_facts(spec: VoiceBackendSpec) -> dict[str, Any]:
    facts = spec.to_dict()
    return {
        "sampling": facts["sampling"],
        "edge_fade_ms": facts["edge_fade_ms"],
        "reference_seconds_cap": facts["reference_seconds_cap"],
        "allowed_controls": facts["allowed_controls"],
    }


def _served_voice_row(
    config: Config, backend: Any, residency: Residency, manifest: VoiceManifest,
    *, store: Any | None,
) -> dict[str, Any]:
    on_backend = _backend_fields(config, backend, manifest)
    return voice_row(
        id=manifest.id,
        display=manifest.display,
        kind=manifest.kind,
        language=manifest.language,
        narrator_engine=manifest.narrator_engine,
        resident=residency.is_resident(KIND_TTS, manifest.id),
        orphan=_orphan(
            manifest.id, on_backend.get("source"), residency, store=store
        ),
        serving=None if manifest.serving is None else manifest.serving.to_dict(),
        pace_basis=manifest.pace_basis,
        inherited_from=manifest.inherited_from,
        manifest=manifest.manifest_source,
        sample_rate=manifest.sample_rate,
        takes=len(manifest.takes),
        # A zero-shot voice with its own stored clip renders without one; a caller may still
        # send its own (kind `zeroshot` accepts a reference either way).
        needs_reference=manifest.kind == "zeroshot" and manifest.anchor is None,
        pace=manifest.pace.to_dict(),
        chunk_gap=None if manifest.chunk_gap is None else manifest.chunk_gap.to_dict(),
        history_modes=(
            ["none", "previous", "anchor+previous", "anchor", "anchor+recent"]
            if manifest.narrator_engine == DRAMA3 else ["none"]
        ),
        anchor=(None if manifest.anchor is None else {
            "seconds": manifest.anchor.seconds, "sha256": manifest.anchor.sha256,
            "transcript_preview": manifest.anchor.preview()}),
        # CRU-88: every stored anchor, most preferred first.
        anchors=[{"seconds": a.seconds, "sha256": a.sha256, "transcript_preview": a.preview()}
                 for a in manifest.anchors],
        anchor_layout=(manifest.effective_anchor_layout
                       if manifest.narrator_engine == DRAMA3 else None),
        target_chars=manifest.pace.target_chars,
        **ref_state(config.home, manifest),
        **on_backend,
    )


def voice_rows(
    config: Config, backend: Any, residency: Residency,
    *, store: Any | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for manifest in load_voices().values():
        if manifest.test:
            continue  # a screening voice is loaded by name, never listed (voices.TEST_KEY)
        rows.append(
            _served_voice_row(
                config, backend, residency, manifest, store=store
            )
        )
    for voice_id, (revision, why) in sorted(unserved_pins().items()):
        rows.append(
            voice_row(
                id=voice_id, display=voice_id, orphan=False, reason=why,
                revision=revision, source="pinned", manifest="repo",
                **unserved_ref_state(config.home, voice_id),
            )
        )
    return rows


def require_loadable(
    config: Config, backend: Any, voice_id: str, drama3_engine: str | None = None
) -> tuple[VoiceManifest, VoiceBackendSpec, Any]:
    backend_kind = backend.kind
    manifest = known_voice(voice_id)
    unavailable = engine_unavailable(manifest.narrator_engine, backend_kind)
    if unavailable is not None:
        raise ApiError(
            409,
            "engine_not_available_here",
            f"cannot load {voice_id!r}: {unavailable}",
            {"voice": voice_id, "backend": backend_kind,
             "engine": manifest.narrator_engine},
        )
    if not manifest.supports(backend_kind):
        raise ApiError(
            400,
            "backend_unsupported",
            f"voice {voice_id!r} has no {backend_kind} block; {manifest.path.name} "
            f"declares {sorted(manifest.backends)}",
            {"voice": voice_id, "backend": backend_kind,
             "declared": sorted(manifest.backends)},
        )
    if manifest.narrator_engine == HIGGS_V3 and manifest.serving is None:
        raise ApiError(
            409,
            "engine_footprint_unset",
            f"cannot load {voice_id!r}: this server's config states no "
            f"[tts.{HIGGS_V3}] table, so there is no serving width for it. The engine's "
            "own voices take it from the box, as pinned voices do. "
            f"{voicerepo.footprint_unset(HIGGS_V3)}",
            {"voice": voice_id, "engine": HIGGS_V3},
        )
    unserved = not_served_here(manifest, backend_kind)
    if unserved is not None:
        raise ApiError(
            409,
            "voice_not_served_here",
            f"cannot load {voice_id!r} on {backend_kind}: {unserved}",
            {"voice": voice_id, "backend": backend_kind, "kind": manifest.kind},
        )
    spec = manifest.spec(backend_kind)
    accelerator.refuse_if_larger_than_host(
        model_id=voice_id,
        need_bytes=voice_load_plan(config, backend, manifest, spec).floor_bytes,
        host_total_bytes=backend.gpu.vram_bytes,
        host_name=backend.gpu.name,
    )
    env_spec = (
        jobenv.tts_env(manifest.narrator_engine, backend_kind,
                       DRAMA3_MLX_SERVING_ENV if drama3_engine == "mlx" else None)
        if manifest.narrator_engine == DRAMA3 and drama3_engine is not None
        else jobenv.tts_env(manifest.narrator_engine, backend_kind)
    )
    try:
        python = jobenv.require_env(config.home, env_spec, backend_kind)
    except jobenv.EnvError as exc:
        raise ApiError(
            409,
            "env_missing",
            f"cannot load {voice_id!r}: {exc}",
            {
                "voice": voice_id,
                "narrator_engine": manifest.narrator_engine,
                "env": str(jobenv.env_dir(config.home, env_spec)),
            },
        ) from None
    try:
        installed = weights.require_installed(config, manifest, spec)
    except weights.WeightsError as exc:
        raise ApiError(
            409,
            "voice_not_installed",
            str(exc),
            {
                "voice": voice_id,
                "source": spec.source,
                "hf_repo": spec.hf_repo,
                "revision": spec.revision,
                "path": spec.path,
            },
        ) from None
    return manifest, spec, (python, installed)


def voice_provenance(backend_kind: str, voice_id: str | None) -> dict[str, Any] | None:
    if voice_id is None:
        return None
    manifest = known_voice(voice_id)
    spec = manifest.backends.get(backend_kind)
    if spec is None:
        return {
            "id": voice_id,
            "revision": None,
            "identity_basis": None,
            "fingerprint": None,
        }
    return {
        "id": voice_id,
        "revision": spec.weights_identity,
        "identity_basis": spec.identity_basis,
        "fingerprint": manifest.fingerprint(backend_kind),
    }


def started_levers(manifest: VoiceManifest, spec: VoiceBackendSpec) -> dict[str, Any]:
    """The [tts.<engine>] numbers a voice loads with, as merged into its manifest from
    the config (voicerepo.merge): what Settings compares with the file."""
    serving = manifest.serving
    return {
        "memory_bytes_estimate": spec.memory_bytes_estimate,
        "max_num_seqs": None if serving is None else serving.max_num_seqs,
        "mem_fraction": None if serving is None else serving.mem_fraction,
        "context_length": None if serving is None else serving.context_length,
    }


def voice_load_plan(
    config: Config, backend: Any, manifest: VoiceManifest, spec: VoiceBackendSpec
) -> "ttsplan.LoadPlan":
    return ttsplan.load_plan(
        manifest,
        spec,
        backend.kind,
        total_bytes=backend.gpu.vram_bytes,
        desktop_allowance_bytes=config.desktop_allowance_bytes,
    )


def _serving_width(manifest: VoiceManifest, serving_width: int | None) -> int | None:
    if manifest.serving is None:
        return None
    if serving_width is None:
        return manifest.serving.max_num_seqs
    return min(serving_width, manifest.serving.max_num_seqs)



def drama3_launch(home: Path, launch: dict[str, Any] | None = None,
                  backend_kind: str | None = None) -> dict[str, Any]:
    """What a Drama 3 narrator is started with (CRU-63): a job's resolved options
    (drama3options.Drama3Options.launch), else this machine's `[tts.drama3]` defaults
    (on cuda-linux, sglang: CRU-56)."""
    if launch is not None:
        return dict(launch)
    from ...config import tts_engine_footprints
    from ...drama3options import resolve

    return resolve(tts_engine_footprints(home).get(DRAMA3), {},
                   backend_kind=backend_kind).launch()


def _build_narrator(
    home: Path,
    manifest: VoiceManifest,
    spec: VoiceBackendSpec,
    weights_dir: Path,
    python: Path,
    log_path: Path,
    reference: VoiceReference | None,
    serving_width: int | None,
    launch: dict[str, Any] | None = None,
) -> NarratorEngine:
    voices = (
        write_document(home, manifest, spec, weights_dir, reference)
        if manifest.narrator_engine in DOCUMENT_READERS
        else None
    )
    serving = manifest.serving
    launch = (drama3_launch(home, launch, spec.backend)
              if manifest.narrator_engine == DRAMA3 else None)
    drama3_mlx = (_drama3_mlx(home, launch, spec.adapter)
                  if launch is not None else None)
    drama3_sgl = (_drama3_sgl(home, launch, weights_dir, python, spec.adapter)
                  if launch is not None else None)
    return engines.build_voice_engine(
        manifest.narrator_engine,
        python,
        log_path,
        serving_stack=(
            None if manifest.narrator_engine == DRAMA3
            else jobenv.tts_env(manifest.narrator_engine, spec.backend).serving_stack
        ),
        max_num_seqs=_serving_width(manifest, serving_width),
        mem_fraction=None if serving is None else serving.mem_fraction,
        context_length=(
            launch["context_length"]
            if launch is not None
            else None if serving is None else serving.context_length
        ),
        stall_guard=None if serving is None else serving.stall_guard_env,
        voices=voices,
        mlx_total_bytes=(
            accelerator.probe_unified_memory()[1]
            if spec.backend == MLX_DARWIN and manifest.narrator_engine == HIGGS_V3
            else None
        ),
        audiocpp_server=(
            hosttools.audiocpp_path(home)
            if manifest.narrator_engine == DRAMA3 and drama3_mlx is None
            and drama3_sgl is None
            else None
        ),
        drama3_cache_dir=(
            home / "cache" / DRAMA3
            if manifest.narrator_engine == DRAMA3 and drama3_mlx is None
            and drama3_sgl is None
            else None
        ),
        drama3_mlx=drama3_mlx,
        drama3_sgl=drama3_sgl,
        drama3_stall_guard_s=None if launch is None else launch.get("stall_guard_s"),
    )


def _drama3_sgl(home: Path, launch: dict[str, Any], weights_dir: Path,
                python: Path, adapter: str | None = None) -> "engines.Drama3Sgl | None":
    """Drama 3 on sglang-omni (CRU-56) when the launch says so (cuda-linux): the voice's
    cuda-linux weights directory is the model, served from the env the worker runs in
    (tts-higgs-v3-sgl020), with the int4 base's codec. An adapter voice's directory is the
    plain int4 base, and `adapter` the LoRA directory the server applies over it."""
    from ...drama3options import SGLANG

    if launch.get("serving_env") != SGLANG:
        return None
    return engines.Drama3Sgl(
        env_prefix=Path(python).parent.parent, model_dir=Path(weights_dir),
        codec_dir=_drama3_codec_dir(home, Path(weights_dir)),
        width=int(launch["max_num_seqs"]), history_codes=launch.get("history_codes"),
        lora_dir=None if adapter is None else Path(adapter))


def _drama3_codec_dir(home: Path, weights_dir: Path) -> Path:
    """The directory holding Fish's codec.pth: the voice's own when it carries one (the
    int4 base does), else the int4 base's."""
    if (weights_dir / "codec.pth").is_file():
        return weights_dir
    from ...config import load_config

    base = known_voice("drama3-zeroshot")
    found = weights.installed(load_config(home), base, base.spec("cuda-linux"))
    if found is None or not (Path(found.path) / "codec.pth").is_file():
        raise EngineError(
            f"Drama 3's codec (codec.pth) is in neither {weights_dir} nor the int4 base's "
            "weights; pull the base with `crucible pull drama3-zeroshot`")
    return Path(found.path)


def adapter_8bit_refusal(adapter: str | None, weights: str | None) -> str | None:
    """Why mlx_weights 8bit cannot run `adapter`, or None: a LoRA adapter is trained on the
    int4 base (and runs over its exact MLX copy), so on another base it drifts."""
    if adapter is not None and weights == "8bit":
        return ("mlx_weights 8bit does not run an adapter voice: its LoRA adapter was trained "
                "on the int4 base and drifts on another base. Leave mlx_weights at 4bit for "
                "this voice")
    return None


def _drama3_mlx(home: Path, launch: dict[str, Any],
                adapter: str | None = None) -> "engines.Drama3Mlx | None":
    """Drama 3's MLX backend when the launch says so (a job's `engine`, else `[tts.drama3]
    serving_env = "mlx"`; CRU-60/63): its pulled weights (the launch's `mlx_weights`, 4bit
    unless it says 8bit), and the launch's width. None is audio.cpp."""
    from ... import drama3mlx
    from ...config import load_config

    if launch.get("serving_env") != DRAMA3_MLX_SERVING_ENV:
        return None
    weights = launch.get("mlx_weights") or drama3mlx.DEFAULT_WEIGHTS
    refusal = adapter_8bit_refusal(adapter, weights)
    if refusal is not None:
        raise EngineError(refusal)
    directory = drama3mlx.installed_dir(load_config(home), weights)
    if directory is None:
        repo = drama3mlx.WEIGHTS[weights][1].hf_repo
        raise EngineError(
            f'[tts.drama3] serving_env = "{DRAMA3_MLX_SERVING_ENV}" runs Drama 3 on MLX '
            f"({weights}), but its weights ({repo}) are not pulled here. Run "
            f"`{drama3mlx.install_command(weights)}`"
        )
    return engines.Drama3Mlx(model_dir=directory, width=int(launch["max_num_seqs"]),
                             overlay_bits=launch.get("overlay_bits"),
                             overlay_scope=launch.get("overlay_scope"),
                             history_codes=launch.get("history_codes"),
                             trained_base=weights == "int4")


def confirm_voice_loaded(
    engine: NarratorEngine,
    manifest: VoiceManifest,
    weights_dir: Path,
    say: Callable[[str], None],
) -> dict[str, Any]:
    say(f"loading {manifest.id} into narrator from {weights_dir}")
    loaded = engine.load(
        voice=manifest.id, weights_dir=weights_dir, warm=True, on_progress=say
    )
    reported = loaded.get("sampleRate")
    if not isinstance(reported, int) or isinstance(reported, bool):
        raise EngineError(
            f"{engine.name} loaded {manifest.id} and reported sampleRate "
            f"{reported!r}, which is not a sample rate. Every duration and "
            "every byte count downstream is derived from it"
        )
    if reported != manifest.sample_rate:
        raise EngineError(
            f"{engine.name} renders {manifest.id} at {reported} Hz, but "
            f"{manifest.path.name} declares {manifest.sample_rate}. Crucible "
            "refuses rather than resampling: a FLAC written at the manifest's "
            "rate from bytes generated at the engine's is a chunk of the "
            "wrong length, and nothing in the file would say so. Fix the "
            "manifest, or find out why the engine changed"
        )
    say(
        f"narrator loaded {manifest.id}: engine {loaded.get('engine')!r}, "
        f"backend {loaded.get('backend')!r}, {reported} Hz"
    )
    return loaded


def occupy_voice(
    residency: Residency,
    manifest: VoiceManifest,
    spec: VoiceBackendSpec,
    weights_dir: Path,
    python: Path,
    *,
    reference: VoiceReference | None = None,
    timeout: float = DEFAULT_READY_TIMEOUT_SECONDS,
    on_progress: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool],
    serving_width: int | None = None,
    launch: dict[str, Any] | None = None,
) -> ResidentVoice:
    say = say_to(on_progress)

    def start() -> Occupant:
        log_path = residency.log_path_for(manifest.id)
        engine = _build_narrator(
            residency.home,
            manifest,
            spec,
            weights_dir,
            python,
            log_path,
            reference,
            serving_width,
            launch,
        )
        port = find_free_port()
        say(
            f"starting narrator ({manifest.narrator_engine}) for {manifest.id} "
            f"on {spec.backend}; log {log_path}"
            + (f"; MLX weights {engine._drama3_mlx.model_dir}"
               if getattr(engine, "_drama3_mlx", None) is not None else "")
        )
        start_engine(
            engine,
            weights_dir,
            manifest.id,
            port,
            [],
            say,
            timeout,
            cancelled=cancelled,
            confirm=lambda: confirm_voice_loaded(engine, manifest, weights_dir, say),
        )
        resident = _resident_record(
            residency, manifest, spec, weights_dir, reference, log_path, launch)
        return Occupant(resident, engine=engine)

    swapped = try_swap_voice(
        residency, manifest, spec, weights_dir, say=say, launch=launch, reference=reference)
    if swapped is not None:
        return swapped
    return cast(ResidentVoice, residency.occupy(KIND_TTS, manifest.id, start, say=say))


def _resident_record(
    residency: Residency,
    manifest: VoiceManifest,
    spec: VoiceBackendSpec,
    weights_dir: Path,
    reference: VoiceReference | None,
    log_path: Path,
    launch: dict[str, Any] | None,
) -> ResidentVoice:
    return ResidentVoice(
        voice_id=manifest.id,
        backend=spec.backend,
        narrator_engine=manifest.narrator_engine,
        revision=spec.weights_identity,
        fingerprint=manifest.fingerprint(spec.backend),
        sample_rate=manifest.sample_rate,
        max_chars=spec.max_chars,
        memory_bytes_estimate=spec.memory_bytes_estimate,
        log_path=log_path,
        loaded_at=utcnow(),
        reference=None if reference is None else reference.to_report(),
        levers={
            **started_levers(manifest, spec),
            **(drama3_launch(residency.home, launch, spec.backend)
               if manifest.narrator_engine == DRAMA3 else {}),
        },
        adapter=spec.adapter,
        base=str(weights_dir) if spec.adapter is not None else None,
    )


# ---- hot swap between adapter voices (CRU-72) ---------------------------------------------

#: The rank a swap always has room for: the adapter wrappers and buffers are built at least
#: this wide (crucible_higgs.engine.drama3.lora.SWAP_RANK_FLOOR).
SWAP_RANK_FLOOR = 16


def _adapter_facts(directory: str) -> tuple[int, str | None]:
    """(rank, the base pin it was trained against) from an adapter directory's adapter.json."""
    import json

    meta = json.loads((Path(directory) / "adapter.json").read_text(encoding="utf-8"))
    bases = meta.get("bases") or {}
    pin = bases.get(meta.get("trained_against") or "cuda-linux") or bases.get("cuda-linux")
    return int(meta["rank"]), pin


def swap_refusal(
    residency: Residency,
    manifest: VoiceManifest,
    spec: VoiceBackendSpec,
    weights_dir: Path,
    launch: dict[str, Any] | None = None,
) -> str | None:
    """Why `manifest` cannot take the resident voice's place by swapping adapters in place,
    or None when it can: both are Drama 3 adapter voices on one backend, over one base
    directory, started with the same engine options, a rank that fits, on one base pin. A
    fused voice, another base or another backend is a full reload."""
    resident = residency.resident_voice
    if resident is None or residency.voice_engine is None:
        return "no voice is resident"
    if resident.voice_id == manifest.id:
        return "it is already resident"
    if manifest.narrator_engine != DRAMA3 or resident.narrator_engine != DRAMA3:
        return "only Drama 3 adapter voices swap"
    if spec.adapter is None or resident.adapter is None:
        return "a fused or base voice is a different set of weights"
    if resident.backend != spec.backend:
        return f"the resident voice runs on {resident.backend}, this one on {spec.backend}"
    if resident.base != str(weights_dir):
        return "the resident voice runs over another base directory"
    wanted = drama3_launch(residency.home, launch, spec.backend)
    levers = resident.levers or {}
    differs = sorted(k for k, v in wanted.items() if levers.get(k) != v)
    if differs:
        return f"the engine was started with other options ({', '.join(differs)})"
    try:
        have_rank, have_pin = _adapter_facts(resident.adapter)
        new_rank, new_pin = _adapter_facts(spec.adapter)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return f"an adapter.json is unreadable ({exc})"
    if have_pin != new_pin:
        return f"it was trained against {new_pin!r}, the resident one against {have_pin!r}"
    if new_rank > max(have_rank, SWAP_RANK_FLOOR):
        return f"rank {new_rank} is above the {max(have_rank, SWAP_RANK_FLOOR)} the engine reserved"
    return None


def try_swap_voice(
    residency: Residency,
    manifest: VoiceManifest,
    spec: VoiceBackendSpec,
    weights_dir: Path,
    *,
    say: Callable[[str], None],
    launch: dict[str, Any] | None = None,
    reference: VoiceReference | None = None,
) -> ResidentVoice | None:
    """Swap the resident Drama 3 adapter voice for `manifest` in place, when it can be
    (`swap_refusal`), and answer its resident record; None when it cannot or the engine
    refused, in which case the caller loads it the ordinary way (the resident is unloaded
    first). The engine takes the swap between requests, and the residency refuses it while
    a job or a stream holds the engine, so a swap never lands under a render."""
    why = swap_refusal(residency, manifest, spec, weights_dir, launch)
    if why is not None:
        if why != "it is already resident" and why != "no voice is resident":
            say(f"not swapping to {manifest.id}: {why}; loading it")
        return None
    engine = residency.voice_engine
    assert engine is not None
    started = time.perf_counter()
    facts: dict[str, Any] = {}

    def swap(previous: Any) -> ResidentVoice:
        document = write_document(residency.home, manifest, spec, weights_dir, None)
        engine.adopt_voices(document)
        loaded = engine.load(voice=manifest.id, weights_dir=weights_dir, warm=False,
                             on_progress=say)
        reported = loaded.get("sampleRate")
        if reported != manifest.sample_rate:
            raise EngineError(
                f"{engine.name} swapped to {manifest.id} and reports {reported!r} Hz; the "
                f"manifest declares {manifest.sample_rate}")
        swapped = loaded.get("swap")
        if not isinstance(swapped, dict):
            raise EngineError(
                f"{engine.name} answered the load of {manifest.id} without a swap: it "
                "reloaded nothing and swapped nothing, so the resident voice is unknown")
        facts.update(swapped)
        return _resident_record(
            residency, manifest, spec, weights_dir, reference, previous.log_path, launch)

    try:
        resident = cast(ResidentVoice, residency.swap_resident(
            KIND_TTS, manifest.id, swap, say=say))
    except EngineError as exc:
        # The engine kept its old adapter (a refusal) or is unusable (swap_fatal): either
        # way the ordinary path unloads it and starts the voice fresh.
        say(f"swap to {manifest.id} did not take ({exc}); loading it the ordinary way")
        return None
    say(f"{manifest.id}: adapter swapped in {facts.get('seconds', '?')} s on the engine "
        f"(rank {facts.get('rank', '?')}), {time.perf_counter() - started:.2f} s end to end")
    return resident


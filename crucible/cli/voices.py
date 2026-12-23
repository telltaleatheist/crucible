from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
from pathlib import Path

from .. import jobenv, weights
from ..client import transport
from ..client.connection import Connection
from ..config import config_path, crucible_home
from ..errors import ConfigError
from ..narratorengines import engine_unavailable
from ..tomltable import REVISION_PATTERN
from ..voicecatalog import (
    check_updates,
    following_pin,
    load_all_voices,
    load_voice,
    pull_target,
    refresh_ref,
)
from ..voicerefs import VoiceRefError, resolve_ref
from ..voices import VoiceError
from . import common
from .api_cmd import report_http_error
from .common import EXIT_OK, _fail


def cmd_voices_list(args: argparse.Namespace) -> int:
    config, backend = common.here()
    try:
        manifests = load_all_voices()
    except VoiceError as exc:
        return _fail(str(exc))
    rows = []
    for manifest in manifests.values():
        if not manifest.supports(backend.kind):
            rows.append(
                {
                    "id": manifest.id,
                    "backend_supported": False,
                    "installed": False,
                    "detail": f"no {backend.kind} block; declares "
                    f"{sorted(manifest.backends)}",
                }
            )
            continue
        spec = manifest.spec(backend.kind)
        found = weights.installed(config, manifest, spec)
        rows.append(
            {
                "id": manifest.id,
                "display": manifest.display,
                "kind": manifest.kind,
                "narrator_engine": manifest.narrator_engine,
                "backend_supported": True,
                "installed": found is not None,
                "hf_repo": spec.hf_repo,
                "revision": spec.weights_identity,
                "source": spec.source,
                "identity_basis": spec.identity_basis,
                "memory_bytes_estimate": spec.memory_bytes_estimate,
                "estimate_basis": spec.estimate_basis,
                "max_chars": spec.max_chars,
                "max_chars_basis": spec.max_chars_basis,
                "pace_basis": manifest.pace_basis,
                "inherited_from": manifest.inherited_from,
                "manifest": manifest.manifest_source,
                "detail": (
                    f"{found.bytes / 1e9:.2f} GB at {found.path}"
                    if found is not None
                    else f"no weights at {spec.path} — this voice names a "
                    "directory on this server, which Crucible does not fetch "
                    "and cannot replace"
                    if spec.source == weights.LOCAL
                    else f"not pulled — `crucible voices pull {manifest.id}`"
                ),
            }
        )
    if args.json:
        print(json.dumps(rows, indent=2))
        return EXIT_OK
    for row in rows:
        mark = "installed" if row["installed"] else (
            "unsupported" if not row["backend_supported"] else "not pulled"
        )
        print(f"{row['id']:<22} {mark:<12} {row['detail']}")
    return EXIT_OK


def cmd_voices_pull(args: argparse.Namespace) -> int:
    config, backend = common.here()
    if args.all == (args.voice is not None):
        return _fail(
            "name one voice (`crucible voices pull mistborn`) or pass --all to move "
            "every voice installed here to the revision its tag names now"
        )
    try:
        voice_ids = [args.voice] if args.voice is not None else _installed_following(
            config, backend
        )
    except VoiceError as exc:
        return _fail(str(exc))
    if not voice_ids:
        print("no installed voice here follows a tag; nothing to move")
    for voice_id in voice_ids:
        code = _pull_one(config, backend, voice_id, force=args.force)
        if code != EXIT_OK:
            return code
    return EXIT_OK


def _installed_following(config, backend) -> list[str]:
    return [
        voice.id
        for voice in load_all_voices().values()
        if voice.supports(backend.kind)
        and voice.spec(backend.kind).source == weights.PINNED
        and following_pin(voice.id) is not None
        and weights.installed(config, voice, voice.spec(backend.kind)) is not None
    ]


def _pull_one(config, backend, voice_id: str, *, force: bool) -> int:
    looked = refresh_ref(config.home, voice_id)
    if looked is not None and looked.error is not None:
        print(f"{voice_id}: {looked.error}")
    try:
        manifest = load_voice(voice_id)
        target = pull_target(config.home, manifest)
    except VoiceError as exc:
        return _fail(str(exc))
    unavailable = engine_unavailable(target.narrator_engine, backend.kind)
    if unavailable is not None:
        return _fail(f"voice {voice_id!r}: {unavailable}")
    if not target.supports(backend.kind):
        return _fail(
            f"voice {voice_id!r} has no {backend.kind} block; "
            f"{target.path.name} declares {sorted(target.backends)}"
        )
    if target is not manifest:
        refused = _refuse_if_loaded(config, backend, voice_id)
        if refused is not None:
            return refused
    spec = target.spec(backend.kind)
    if spec.source == weights.LOCAL:
        print(f"{target.id}: {spec.path} for {backend.kind}")
    else:
        print(f"{target.id}: {spec.hf_repo}@{spec.revision[:12]} for {backend.kind}")
    try:
        result = weights.pull(
            config, target, spec, force=force,
            on_line=lambda line: print(f"  {line}"),
        )
    except weights.WeightsError as exc:
        return _fail(str(exc))
    print(f"{target.id}: {result.bytes / 1e9:.2f} GB at {result.path}")
    return EXIT_OK


def _refuse_if_loaded(config, backend, voice_id: str) -> int | None:
    server = common.server_here(config, backend)
    if server is None:
        return None
    try:
        activity = transport.call(server, "GET", "/v1/activity")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return _fail(
            f"the server at {server.url} did not say what it has loaded ({exc}), so "
            f"voice {voice_id!r} is not moved underneath it. Run `crucible voices "
            f"pull {voice_id}` again"
        )
    resident = activity.get("resident") if isinstance(activity, dict) else None
    if isinstance(resident, dict) and resident.get("id") == voice_id:
        return _fail(
            f"voice {voice_id!r} is loaded on the server at {server.url}, and its "
            "weights are not swapped underneath it; this machine stays on the "
            "revision it has. Unload it (`crucible api job submit --type "
            f"unload-voice --follow`), then run `crucible voices pull {voice_id}`"
        )
    return None


def cmd_voices_check_updates(args: argparse.Namespace) -> int:
    config, backend = common.here()
    server = common.server_here(config, backend)
    try:
        rows = (
            check_updates(config.home)
            if server is None
            else transport.call(server, "POST", "/v1/voices/updates")["voices"]
        )
    except urllib.error.HTTPError as exc:
        return report_http_error(exc, server)
    except (urllib.error.URLError, OSError) as exc:
        return _fail(
            f"server_unreachable: the server here stopped answering ({exc}). Run "
            "`crucible voices check-updates` again"
        )
    except VoiceError as exc:
        return _fail(str(exc))
    if args.json:
        print(json.dumps(rows, indent=2))
        return EXIT_OK
    for row in rows:
        print(_update_line(row))
    return EXIT_OK


def _update_line(row: dict) -> str:
    here = (row.get("revision") or "nothing")[:12]
    latest = (row.get("latest_revision") or "unknown")[:12]
    if row.get("update_error"):
        state = f"hub did not answer; staying on {here}: {row['update_error']}"
    elif row.get("update_available"):
        state = f"{here} -> {latest}: run `crucible voices pull {row['id']}`"
    else:
        state = f"current at {here}"
    return f"{row['id']:<22} {row['hf_repo']}@{row['ref']}  {state}"


def _repo_at(reference: str) -> tuple[str, str] | None:
    repo, sep, revision = reference.partition("@")
    if not sep or "/" not in repo:
        return None
    return repo, revision


def _repo_manifest_for(reference: str):
    from ..voicerepo import Pin, fetch_repo_manifest, parse_repo_manifest

    named = _repo_at(reference)
    if named is None:
        path = Path(reference)
        if not path.is_file():
            raise VoiceError(
                f"{reference!r} is neither an <owner>/<name>@<sha> reference nor "
                "a file on this machine"
            )
        return parse_repo_manifest(path.read_text(encoding="utf-8"), path), None
    repo, revision = named
    if not REVISION_PATTERN.match(revision):
        try:
            revision = resolve_ref(crucible_home(), repo, revision)
        except VoiceRefError as exc:
            raise VoiceError(str(exc)) from None
    pin = Pin(id="probe", hf_repo=repo, revision=revision, path=Path(reference))
    text, path = fetch_repo_manifest(crucible_home(), pin)
    return parse_repo_manifest(text, path), pin


def _pin_through_the_server(
    server: Connection, voice_id: str, repo: str, revision: str
) -> Path | int:
    try:
        answer = transport.call(
            server,
            "PUT",
            f"/v1/voices/{voice_id}",
            json_body={"pin": {"hf_repo": repo, "revision": revision}},
        )
    except urllib.error.HTTPError as exc:
        return report_http_error(exc, server)
    except (urllib.error.URLError, OSError) as exc:
        return _fail(
            f"server_unreachable: the server at {server.url} answered a moment "
            f"ago and not now ({exc}); nothing was pinned. Run `crucible voices "
            f"pin {voice_id} {repo}@{revision}` again"
        )
    return Path(answer["path"])


def cmd_voices_pin(args: argparse.Namespace) -> int:
    from ..voicerepo import Pin, home_pins_path, voice_for_pin, write_home_pin

    named = _repo_at(args.reference)
    if named is None:
        return _fail(
            f"{args.reference!r} is not an <owner>/<name>@<sha> reference. A pin "
            "is a repo AND a commit: the manifest at that sha and the weights at "
            "that sha are the same commit, which is the whole point"
        )
    repo, revision = named
    config, backend = common.here()
    server = common.server_here(config, backend)
    try:
        voice = voice_for_pin(
            Pin(id=args.voice, hf_repo=repo, revision=revision, path=home_pins_path())
        )
        if server is None:
            pin = write_home_pin(args.voice, repo, revision)
        else:
            written = _pin_through_the_server(server, args.voice, repo, revision)
            if isinstance(written, int):
                return written
            pin = Pin(id=args.voice, hf_repo=repo, revision=revision, path=written)
    except VoiceError as exc:
        return _fail(str(exc))
    print(f"{args.voice}: {pin.hf_repo}@{pin.revision[:12]} -> {pin.path}")
    if server is not None:
        print(f"  written by the server at {server.url}, which checked the voice is not loaded")
    print(f"  {voice.display} ({voice.kind}, {voice.narrator_engine}), arms "
          f"{sorted(voice.backends)}")
    print(f"  pull the weights with `crucible voices pull {args.voice}`")
    return EXIT_OK


def cmd_voices_check(args: argparse.Namespace) -> int:
    from ..config import tts_engine_footprints
    from ..voicerepo import Pin, footprint_unset, merge

    try:
        repo, pin = _repo_manifest_for(args.reference)
    except VoiceError as exc:
        return _fail(str(exc))
    engine = repo.voice["narrator_engine"]
    try:
        footprint = tts_engine_footprints(crucible_home()).get(engine)
    except ConfigError as exc:
        return _fail(f"config_unreadable: {exc}")
    if footprint is None:
        return _fail(
            f"engine_footprint_unset: this manifest is served by {engine!r} and "
            f"this machine's config states no [tts.{engine}] table, so the "
            "checks that depend on what the engine costs here cannot run and a "
            f"server here would refuse the voice. {footprint_unset(engine)}"
        )
    identity = (
        Pin(id=args.id, hf_repo=pin.hf_repo, revision=pin.revision, path=pin.path)
        if pin is not None
        else Pin(
            id=args.id,
            hf_repo="checked/locally",
            revision="0" * 40,
            path=Path(args.reference),
        )
    )
    try:
        voice = merge(repo, identity, footprint)
    except VoiceError as exc:
        return _fail(str(exc))
    if args.json:
        print(json.dumps(voice.to_dict(), indent=2))
        return EXIT_OK
    print(f"{voice.display} ({voice.kind}, {voice.narrator_engine}, "
          f"{voice.language}, {voice.sample_rate} Hz)")
    pace = voice.pace
    if pace.pace_chars_per_sec is None:
        print("pace:     not measured — an uncertified voice (docs/internals/voices.md, \"The voice schema\")")
    else:
        print(
            f"pace:     {pace.pace_chars_per_sec} chars/s ({voice.pace_basis}), "
            f"band {pace.min_chars_per_sec}-{pace.max_chars_per_sec}"
        )
        if voice.inherited_from is not None:
            print(f"          inherited from {voice.inherited_from}")
    if pace.safe_min_chars is not None:
        print(f"packs:    {pace.safe_min_chars}-{pace.safe_max_chars} chars")
    elif pace.target_chars is not None:
        print(f"packs:    {pace.target_chars} chars")
    for arm in sorted(voice.backends):
        spec = voice.backends[arm]
        cap = (
            "not measured"
            if spec.max_chars is None
            else f"{spec.max_chars} ({spec.max_chars_basis})"
        )
        print(
            f"{arm}: cap {cap}, sampling "
            + ", ".join(f"{k} {v}" for k, v in sorted(spec.sampling.items()))
        )
    print(f"takes:    {len(voice.takes)} rung(s)")
    return EXIT_OK


def cmd_voices_card(args: argparse.Namespace) -> int:
    from .. import voicecard
    from ..voicerepo import REPO_MANIFEST_NAME
    from ..weights import hf_token_at

    try:
        repo, pin = _repo_manifest_for(args.reference)
    except VoiceError as exc:
        return _fail(str(exc))
    if pin is None:
        if args.upload:
            return _fail(
                "--upload needs an <owner>/<name>@<sha> reference: a local file "
                "names no repo to commit to"
            )
        print("---")
        print(voicecard.render_frontmatter(repo, ""))
        print("---")
        print()
        print(voicecard.render_limits(repo), end="")
        return EXIT_OK

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        return _fail(f"huggingface_hub is not importable: {exc}")
    token = hf_token_at(config_path(crucible_home()))
    try:
        card_path = hf_hub_download(
            repo_id=pin.hf_repo,
            filename="README.md",
            revision=pin.revision,
            local_dir=str(
                crucible_home()
                / "voice-manifests"
                / pin.hf_repo.replace("/", "--")
                / pin.revision
            ),
            token=token,
        )
    except Exception as exc:
        return _fail(
            f"could not read README.md from {pin.hf_repo}@{pin.revision[:12]}: "
            f"{type(exc).__name__}: {exc}"
        )
    existing = Path(card_path).read_text(encoding="utf-8")
    try:
        rendered, added = voicecard.render_card(repo, existing)
    except VoiceError as exc:
        return _fail(str(exc))
    if added:
        print(
            "note: this card had no limits section; one was ADDED after the "
            "frontmatter"
        )
    if not args.upload:
        print(rendered, end="")
        print(
            f"\n--- not uploaded. Pass --upload to commit this README.md to "
            f"{pin.hf_repo}, rendered from its own {REPO_MANIFEST_NAME}.",
        )
        return EXIT_OK
    if rendered == existing:
        print(f"{pin.hf_repo}: the card already says what the manifest says")
        return EXIT_OK
    try:
        HfApi(token=token).upload_file(
            path_or_fileobj=rendered.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=pin.hf_repo,
            commit_message=(
                f"Render README.md from {REPO_MANIFEST_NAME} "
                f"(crucible voices card)"
            ),
        )
    except Exception as exc:
        return _fail(f"could not upload README.md to {pin.hf_repo}: {exc}")
    print(f"{pin.hf_repo}: README.md rendered from {REPO_MANIFEST_NAME} and pushed")
    return EXIT_OK


def cmd_voices_export(args: argparse.Namespace) -> int:
    from .. import voicecard
    from ..voices import MANIFEST_REPO

    try:
        manifest = load_voice(args.voice)
    except VoiceError as exc:
        return _fail(str(exc))
    if manifest.manifest_source == MANIFEST_REPO:
        return _fail(
            f"voice {args.voice!r} already comes out of a repo manifest at its "
            "pin, so there is nothing to convert. Read it with `crucible voices "
            "check`"
        )
    try:
        text, dropped = voicecard.export_manifest(
            manifest,
            pace_basis=args.pace_basis,
            measured_from=args.measured_from,
            inherited_from=args.inherited_from,
            max_chars_basis=args.max_chars_basis,
            uncertified=args.uncertified,
            edges=args.edges,
        )
    except VoiceError as exc:
        return _fail(str(exc))
    if args.out is not None:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"{args.voice}: wrote {args.out}")
    else:
        print(text, end="")
    print(f"\n# {len(dropped)} row(s) this file does NOT carry:", file=sys.stderr)
    for line in dropped:
        print(f"#   {line}", file=sys.stderr)
    return EXIT_OK


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    voices = subparsers.add_parser("voices", help="list and pull voice weights")
    voice_commands = voices.add_subparsers(dest="voices_command", required=True)

    voices_list = voice_commands.add_parser(
        "list", help="every voice manifest this build ships and where it stands here"
    )
    voices_list.add_argument("--json", action="store_true", help="machine-readable")
    voices_list.set_defaults(func=cmd_voices_list)

    voices_pull = voice_commands.add_parser(
        "pull",
        help="fetch a voice's weights at its pin: the tag's current commit, or the exact sha",
    )
    voices_pull.add_argument(
        "voice", nargs="?", default=None, help="the Crucible voice id, e.g. deathstalker"
    )
    voices_pull.add_argument(
        "--all",
        action="store_true",
        help="move every voice installed here to the revision its tag names now",
    )
    voices_pull.add_argument(
        "--force", action="store_true", help="re-pull even if it is already installed"
    )
    voices_pull.set_defaults(func=cmd_voices_pull)

    voices_updates = voice_commands.add_parser(
        "check-updates",
        help="look up each voice's tag on the Hub and say which a pull would move",
    )
    voices_updates.add_argument("--json", action="store_true", help="machine-readable")
    voices_updates.set_defaults(func=cmd_voices_check_updates)

    voices_pin = voice_commands.add_parser(
        "pin", help="point a voice id at a repo and commit (docs/internals/voices.md, \"Pins\")"
    )
    voices_pin.add_argument("voice", help="the Crucible voice id, e.g. mistborn")
    voices_pin.add_argument(
        "reference", help="<owner>/<name>@<40-character sha>"
    )
    voices_pin.set_defaults(func=cmd_voices_pin)

    voices_check = voice_commands.add_parser(
        "check",
        help="parse a crucible-voice.toml exactly as the loader would",
    )
    voices_check.add_argument(
        "reference", help="<owner>/<name>@<sha>, or a path to a local file"
    )
    voices_check.add_argument(
        "--id",
        default="probe",
        help="the id to check it under; only the refusal messages see it",
    )
    voices_check.add_argument("--json", action="store_true", help="machine-readable")
    voices_check.set_defaults(func=cmd_voices_check)

    voices_card = voice_commands.add_parser(
        "card", help="render a repo's README.md from its crucible-voice.toml"
    )
    voices_card.add_argument(
        "reference", help="<owner>/<name>@<sha>, or a path to a local file"
    )
    voices_card.add_argument(
        "--upload",
        action="store_true",
        help="commit the rendered README.md to the repo (needs an HF token)",
    )
    voices_card.set_defaults(func=cmd_voices_card)

    voices_export = voice_commands.add_parser(
        "export",
        help="a packaged manifest as a crucible-voice.toml, machine rows dropped",
    )
    voices_export.add_argument("voice", help="the Crucible voice id")
    voices_export.add_argument("--out", help="write here instead of to stdout")
    voices_export.add_argument(
        "--pace-basis",
        choices=("measured", "inherited"),
        help="how this voice's pace was got; the packaged schema cannot say",
    )
    voices_export.add_argument(
        "--measured-from",
        help="what a measured pace was measured on; required with "
        "--pace-basis measured",
    )
    voices_export.add_argument(
        "--inherited-from",
        help="which run and checkpoint an inherited pace came from, and why "
        "these weights have no ladder; required with --pace-basis inherited",
    )
    voices_export.add_argument(
        "--max-chars-basis",
        choices=("measured", "placeholder"),
        help="how the per-arm caps were got; the packaged schema cannot say",
    )
    voices_export.add_argument(
        "--uncertified",
        action="store_true",
        help="say on purpose that this voice has no measured pace",
    )
    voices_export.add_argument(
        "--edges",
        choices=("percentile",),
        help="the band's two edges came off a distribution, not off the pace",
    )
    voices_export.set_defaults(func=cmd_voices_export)

    voices_fused = voice_commands.add_parser(
        "install-fused",
        help="install a fused Drama 3 fine-tune export as a voice (Mac): its GGUF is built "
        "from the pulled base with the overlay swapped in at F16",
    )
    voices_fused.add_argument("export", help="the export directory (voice.json + overlay)")
    voices_fused.add_argument("--id", required=True, help="the voice id to install it as")
    voices_fused.add_argument(
        "--target-chars", type=int, default=None,
        help="the chunk length the voice packs toward (default: voice.json's `target_chars`)")
    voices_fused.add_argument(
        "--max-chars", type=int, default=None,
        help="the arm's cap on a chunk, in characters (default: voice.json's `max_chars`)")
    voices_fused.add_argument(
        "--max-chars-basis", choices=("measured", "placeholder"), default=None,
        help="how --max-chars was got (default: voice.json's `max_chars_basis`, else "
        "placeholder)")
    voices_fused.set_defaults(func=cmd_voices_install_fused)

    voices_convert = voice_commands.add_parser(
        "convert-lora",
        help="convert a Drama 3 training run's lora-NNNNN.pt into a Crucible adapter "
        "directory (adapter.safetensors + adapter.json)",
    )
    voices_convert.add_argument("lora", help="the training run's lora-NNNNN.pt")
    voices_convert.add_argument("out", help="the adapter directory to write")
    voices_convert.add_argument(
        "--voice-json", default=None,
        help="the export's voice.json (alpha, bases, prompt and sampling travel with the adapter)")
    voices_convert.add_argument(
        "--alpha", type=float, default=None,
        help="the LoRA's alpha (default: voice.json's fused.alpha)")
    voices_convert.add_argument(
        "--dtype", choices=("float32", "bfloat16"), default="float32",
        help="how the factors are stored (default float32: exactly what training wrote)")
    voices_convert.set_defaults(func=cmd_voices_convert_lora)

    voices_lora = voice_commands.add_parser(
        "install-lora",
        help="install a converted Drama 3 LoRA adapter as a voice that runs over the pulled "
        "base at run time (opt-in; install-fused stays the fused default)",
    )
    voices_lora.add_argument("adapter", help="the adapter directory (convert-lora's output)")
    voices_lora.add_argument("--id", required=True, help="the voice id to install it as")
    voices_lora.add_argument("--target-chars", type=int, default=None)
    voices_lora.add_argument("--max-chars", type=int, default=None)
    voices_lora.add_argument(
        "--max-chars-basis", choices=("measured", "placeholder"), default=None)
    voices_lora.add_argument(
        "--production", action="store_true",
        help="install a status:test export as an ordinary voice: listed in /v1/voices and the "
        "catalog like any other, not a screening voice")
    voices_lora.add_argument(
        "--display", default=None,
        help="the voice's display name (default: an earlier install of this id keeps its own, "
        "else --like's, else the export's voice name)")
    voices_lora.add_argument(
        "--like", default=None, metavar="VOICE_ID",
        help="an installed voice (the fused build this adapter replaces) whose display, pace, "
        "chunk caps and guards this voice inherits where its own id has none, as install-fused "
        "carries them across a re-install")
    voices_lora.set_defaults(func=cmd_voices_install_lora)

    voices_set_anchor = voice_commands.add_parser(
        "set-anchor",
        help="keep a real recording with a voice as its anchor clip (for `history: anchor`)",
    )
    voices_set_anchor.add_argument("voice", help="an installed voice id")
    voices_set_anchor.add_argument("wav", help="the clip: a PCM wav of at most 30 seconds")
    voices_set_anchor.add_argument(
        "--text", required=True, help="the exact transcript of what is said in the clip")
    voices_set_anchor.add_argument(
        "--add", action="store_true",
        help="keep this clip after the voice's other anchors (any number; the first is the "
        "most preferred) instead of replacing them (CRU-88: `history: anchor+recent` feeds "
        "the first `anchors` of them)")
    voices_set_anchor.set_defaults(func=cmd_voices_set_anchor)

    voices_layout = voice_commands.add_parser(
        "anchor-layout",
        help="show or set where a Drama 3 voice's anchors go: `history` (earlier turns, the "
        "default) or `references` (system-block references, for voices trained that way)")
    voices_layout.add_argument("voice", help="an installed voice id")
    voices_layout.add_argument(
        "layout", nargs="?", choices=("history", "references"), default=None,
        help="the layout to set; leave it out to show the voice's")
    voices_layout.set_defaults(func=cmd_voices_anchor_layout)

    voices_pause = voice_commands.add_parser(
        "pause-cap",
        help="show or set the longest pause a Drama 3 voice's narrator makes: the stall guard "
        "allows pauses up to it and trims longer ones back to it")
    voices_pause.add_argument("voice", help="an installed voice id")
    voices_pause.add_argument(
        "seconds", nargs="?", default=None,
        help="the longest pause in seconds, or `off` to remove it; leave it out to show it")
    voices_pause.set_defaults(func=cmd_voices_pause_cap)

    voices_zs = voice_commands.add_parser(
        "add-zeroshot",
        help="add a zero-shot speaker as its own voice: a zeroshot base's weights with this "
        "clip stored as its reference (a job's own reference still overrides it)",
    )
    voices_zs.add_argument("id", help="the new voice id, e.g. thirdreich-zs")
    voices_zs.add_argument("wav", help="the reference clip: a PCM wav of at most 30 seconds")
    voices_zs.add_argument(
        "--text", required=True, help="the exact transcript of what is said in the clip")
    voices_zs.add_argument(
        "--base", default="drama3-zeroshot", help="the zeroshot voice whose weights it uses")
    voices_zs.add_argument("--display", default=None, help="the name apps show")
    voices_zs.set_defaults(func=cmd_voices_add_zeroshot)

    voices_remove = voice_commands.add_parser(
        "remove",
        help="remove a voice this machine added (its manifest and stored clip); never "
        "weights or adapters, and never a voice the install ships",
    )
    voices_remove.add_argument("voice", help="the voice id")
    voices_remove.set_defaults(func=cmd_voices_remove)

    voices_clear_anchor = voice_commands.add_parser(
        "clear-anchor", help="remove a voice's stored anchor clip")
    voices_clear_anchor.add_argument("voice", help="an installed voice id")
    voices_clear_anchor.set_defaults(func=cmd_voices_clear_anchor)

    voices_retire = voice_commands.add_parser(
        "retire-fused",
        help="list the fused Drama 3 builds an installed, verified adapter makes redundant "
        "(never deletes anything)",
    )
    voices_retire.add_argument(
        "--json", action="store_true", help="the report as JSON")
    voices_retire.set_defaults(func=cmd_voices_retire_fused)


def caller_path(raw: str) -> Path:
    """A path the person typed, read from THEIR directory. The installed `crucible` launcher
    `cd`s to the Crucible home before it starts Python, so a relative path would otherwise be
    read from there; POSIX sh leaves the caller's directory in OLDPWD when it does."""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    caller = os.environ.get("OLDPWD")
    try:
        launched_from_home = Path.cwd().resolve() == crucible_home().resolve()
    except OSError:
        launched_from_home = False
    if launched_from_home and caller and Path(caller).is_dir():
        return (Path(caller) / path).resolve()
    return path.resolve()


def cmd_voices_install_fused(args: argparse.Namespace) -> int:
    from .. import drama3fused

    config, backend = common.here()
    export = caller_path(args.export)
    if not (export / "voice.json").is_file():
        return _fail(
            f"no voice.json in {export}. Give the export directory as an absolute path"
        )
    try:
        done = drama3fused.install(
            config, backend.kind, export, args.id,
            target_chars=args.target_chars,
            max_chars=args.max_chars, max_chars_basis=args.max_chars_basis,
        )
    except (drama3fused.FusedInstallError, VoiceError, jobenv.EnvError) as exc:
        return _fail(str(exc))
    print(f"{done.voice_id}: {done.gguf} ({'built' if done.built else 'cached'})")
    return EXIT_OK


def cmd_voices_convert_lora(args: argparse.Namespace) -> int:
    from .. import drama3lora

    config, backend = common.here()
    lora = caller_path(args.lora)
    voice_json = caller_path(args.voice_json) if args.voice_json else None
    try:
        drama3lora.convert(
            config, backend.kind, lora, caller_path(args.out), voice_json=voice_json,
            alpha=args.alpha, dtype=args.dtype)
    except (drama3lora.AdapterInstallError, jobenv.EnvError) as exc:
        return _fail(str(exc))
    return EXIT_OK


def cmd_voices_install_lora(args: argparse.Namespace) -> int:
    from .. import drama3lora

    config, backend = common.here()
    adapter = caller_path(args.adapter)
    try:
        done = drama3lora.install(
            config, backend.kind, adapter, args.id, target_chars=args.target_chars,
            max_chars=args.max_chars, max_chars_basis=args.max_chars_basis,
            production=args.production, display=args.display, like=args.like)
    except (drama3lora.AdapterInstallError, VoiceError, jobenv.EnvError) as exc:
        return _fail(str(exc))
    print(f"{done.voice_id}: {done.identity} ({'placed' if done.copied else 'cached'} "
          f"{done.directory})")
    return EXIT_OK


def cmd_voices_set_anchor(args: argparse.Namespace) -> int:
    from .. import voiceanchor

    try:
        manifest = voiceanchor.set_anchor(args.voice, caller_path(args.wav), args.text,
                                          add=bool(getattr(args, "add", False)))
    except VoiceError as exc:
        return _fail(str(exc))
    at = len(manifest.anchors) - 1
    anchor = manifest.anchors[at]
    print(f"{manifest.id}: anchor {at + 1} of {len(manifest.anchors)}, {anchor.seconds:.1f} s, "
          f"sha256 {anchor.sha256[:12]}, kept at {manifest.anchor_path(at)}")
    return EXIT_OK


def cmd_voices_pause_cap(args: argparse.Namespace) -> int:
    from .. import voiceanchor
    from ..voicecatalog import load_voice

    try:
        if args.seconds is None:
            manifest = load_voice(args.voice)
        else:
            try:
                seconds = None if args.seconds == "off" else float(args.seconds)
            except ValueError:
                return _fail(f"{args.seconds!r} is not a number of seconds, or `off`")
            manifest = voiceanchor.set_pause_cap(args.voice, seconds)
    except VoiceError as exc:
        return _fail(str(exc))
    cap = manifest.pause_cap_s
    print(f"{manifest.id}: " + (
        "no longest pause stated; nothing is trimmed" if cap is None else
        f"pauses longer than {cap:g} s are rendered again, then trimmed to {cap:g} s"))
    if args.seconds is not None:
        print("A voice that is loaded now takes this the next time it loads.")
    return EXIT_OK


def cmd_voices_anchor_layout(args: argparse.Namespace) -> int:
    from .. import voiceanchor
    from ..voicecatalog import load_voice

    try:
        if args.layout is None:
            manifest = load_voice(args.voice)
        else:
            manifest = voiceanchor.set_anchor_layout(args.voice, args.layout)
    except VoiceError as exc:
        return _fail(str(exc))
    where = ("system-block references" if manifest.effective_anchor_layout == "references"
             else "earlier turns (history)")
    print(f"{manifest.id}: anchor_layout {manifest.effective_anchor_layout} "
          f"(anchors go in as {where}; {len(manifest.anchors)} stored)")
    return EXIT_OK


def cmd_voices_add_zeroshot(args: argparse.Namespace) -> int:
    from .. import voiceanchor

    try:
        manifest = voiceanchor.add_zeroshot(
            args.id, args.base, caller_path(args.wav), args.text, display=args.display)
    except VoiceError as exc:
        return _fail(str(exc))
    print(f"{manifest.id}: zero-shot on {args.base}'s weights, reference "
          f"{manifest.anchor.seconds:.1f} s, sha256 {manifest.anchor.sha256[:12]}")
    return EXIT_OK


def cmd_voices_remove(args: argparse.Namespace) -> int:
    from ..voices import remove_home_voice

    try:
        removed = remove_home_voice(args.voice)
    except VoiceError as exc:
        return _fail(str(exc))
    if not removed:
        return _fail(f"{args.voice!r} is not a voice this machine added; nothing removed")
    print(f"{args.voice}: removed (manifest and stored clip; weights and adapters kept)")
    return EXIT_OK


def cmd_voices_clear_anchor(args: argparse.Namespace) -> int:
    from .. import voiceanchor

    try:
        cleared = voiceanchor.clear_anchor(args.voice)
    except VoiceError as exc:
        return _fail(str(exc))
    print(f"{args.voice}: " + ("anchors removed" if cleared else "had no stored anchor"))
    return EXIT_OK


def cmd_voices_retire_fused(args: argparse.Namespace) -> int:
    """List what an installed adapter makes redundant; delete nothing."""
    from .. import drama3retire

    config, backend = common.here()
    report = drama3retire.report(config, backend.kind)
    if args.json:
        import json

        print(json.dumps(report, indent=2))
    else:
        print(drama3retire.render(report))
    return EXIT_OK

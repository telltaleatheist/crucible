from __future__ import annotations

from typing import Any

from .. import ttsstream, voiceanchor
from ..drama3options import STREAM_HISTORY_MODES, StreamDrama3Options, resolve_stream
from ..errors import ApiError
from ..narratorengines import DRAMA3, HIGGS_V3
from ..narratorvoices import take_sampling
from ..voices import VoiceError, VoiceManifest

# DRAMA3: audiocpp_server runs one session at a time (no model advertises parallel slots).
STREAM_BATCH_WIDTH = {HIGGS_V3: 1, DRAMA3: 1}


def batch_width_for(narrator_engine: str) -> int:
    widths = ttsstream.STREAM_BATCH_WIDTH
    width = widths.get(narrator_engine)
    if width is None:
        raise ApiError(
            500,
            "unknown_narrator_engine",
            f"no measured streaming batch width for narrator engine "
            f"{narrator_engine!r}; this build knows "
            f"{sorted(widths)}",
        )
    return width


def require_streamable(manifest: VoiceManifest, backend_kind: str) -> None:
    if not manifest.supports(backend_kind):
        raise ApiError(
            400,
            "backend_unsupported",
            f"voice {manifest.id!r} has no {backend_kind} block",
        )


def require_stream_options(
    manifest: VoiceManifest, history: str | None, anchors: int | str | None
) -> StreamDrama3Options | None:
    """CRU-90: a stream's Drama 3 `history` and `anchors`, resolved (request > the stream's
    speed-first defaults, drama3options.resolve_stream) and checked against the voice, or
    None for a voice of another engine, which refuses them by name (`history` none excepted,
    as a job's is)."""
    if manifest.narrator_engine != DRAMA3:
        stated = [name for name, value in (("history", history), ("anchors", anchors))
                  if value is not None and not (name == "history" and value == "none")]
        if stated:
            raise ApiError(
                400,
                "option_unsupported",
                f"{stated} are Drama 3 stream options, and {manifest.id!r} is a "
                f"{manifest.narrator_engine} voice",
                {"options": stated, "narrator_engine": manifest.narrator_engine},
            )
        return None
    try:
        options = resolve_stream(history=history, anchors=anchors,
                                 available=len(manifest.anchors),
                                 anchor_layout=manifest.effective_anchor_layout)
    except ValueError as exc:
        raise ApiError(400, "option_malformed", str(exc), {}) from None
    if options.history not in STREAM_HISTORY_MODES:
        raise ApiError(
            400,
            "history_with_stream",
            f"history {options.history!r} feeds each chunk the previous accepted take, which "
            f"a stream doesn't keep (its rows are spoken as they arrive); a stream takes "
            f"{list(STREAM_HISTORY_MODES)}",
            {"history": options.history, "supported": list(STREAM_HISTORY_MODES)},
        )
    if options.history == "anchor":
        if options.anchors == 0:
            raise ApiError(
                400, "history_malformed",
                "history `anchor` feeds only real anchors, and `anchors` is 0; ask for 1 or "
                "more, or history none",
                {"history": "anchor", "anchors": 0})
        if not manifest.anchors:
            raise ApiError(
                400, "anchor_missing",
                f"history `anchor` on {manifest.id!r}: the voice has no stored anchor clip. "
                "Store one (`crucible voices set-anchor "
                f"{manifest.id} <clip.wav> --text \"<exact transcript>\"`), or open with "
                "history none",
                {"voice": manifest.id})
        try:
            voiceanchor.verify_all(manifest, options.used)
        except VoiceError as exc:
            raise ApiError(400, "anchor_missing", str(exc), {"voice": manifest.id}) from exc
    return options


def require_sayable(
    manifest: VoiceManifest, take: int
) -> dict[str, Any] | None:
    return take_sampling(manifest, take)

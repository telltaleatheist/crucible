"""`[tts.<engine>]`: what narrator's engine costs on this machine and how it is started.

`memory_bytes_estimate` (with `estimate_basis` and, for a declared number, its
`estimate_note`), `max_num_seqs` and its note, and the optional `mem_fraction`,
`context_length` and `serving_env` with theirs. A voice reads them when it loads (voicerepo.merge), so a
voice already on the card keeps the numbers it was started with until it loads again;
Settings shows those and offers the reload.

Settings changes one engine's table through this module and the config reader's own
rules (config.tts_engine_record): a lever without its note, a fraction outside (0, 1)
or a declared estimate with no note is refused here exactly as the file would be.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Config, rewrite_config, tts_engine_record
from .errors import ConfigError
from .narratorengines import HIGGS_V3, lever_table_start

LEVER_KEYS: tuple[str, ...] = (
    "memory_bytes_estimate",
    "estimate_basis",
    "estimate_note",
    "max_num_seqs",
    "max_num_seqs_note",
    "mem_fraction",
    "mem_fraction_note",
    "context_length",
    "context_length_note",
    "serving_env",
    "serving_env_note",
    # CRU-63: Drama 3's render defaults.
    "history",
    "history_note",
    "temperature",
    "top_p",
    "top_k",
    "sampling_note",
    "min_lane_chunks",
    "min_lane_chunks_note",
    "lane_scope",
    "lane_scope_note",
    "overlay_bits",
    "overlay_bits_note",
    "overlay_scope",
    "overlay_scope_note",
    "history_codes",
    "history_codes_note",
    "stall_guard_s",
    "stall_guard_s_note",
    "mlx_weights",
    "mlx_weights_note",
    # CRU-88.
    "history_chunks",
    "history_chunks_note",
    "anchors",
    "anchors_note",
)

UNSET = "engine_footprint_unset"
UNKNOWN = "tts_lever_unknown"
INVALID = "tts_lever_invalid"


def set_levers(config: Config, engine: str, patch: dict[str, Any]) -> Path:
    """Write `patch` into `[tts.<engine>]` (None removes an optional key) and keep the
    rest of the table and every other engine's as they were."""
    current = config.engine_footprint(engine)
    if current is None and engine != HIGGS_V3:
        # An engine added after a box's `crucible init` (Drama 3): its table starts from the
        # numbers this build declares for the box's backend, and nothing else changes until
        # then. Higgs's table is init's alone, and a box without one is refused by name.
        current = lever_table_start(engine, config.backend_kind)
    if current is None:
        raise ConfigError(
            f"{UNSET}: this config states no [tts.{engine}] table, so there is nothing "
            "to change. `crucible install tts` writes it with the numbers this build "
            "declares"
        )
    unknown = sorted(set(patch) - set(LEVER_KEYS))
    if unknown:
        raise ConfigError(
            f"{UNKNOWN}: {unknown} are not [tts.{engine}] keys; they are {list(LEVER_KEYS)}"
        )
    merged = current.to_dict()
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    try:
        written = tts_engine_record(engine, merged)
    except ConfigError as exc:
        raise ConfigError(f"{INVALID}: {exc}") from None
    footprints = tuple(
        written if entry.engine == engine else entry for entry in config.tts_engines
    )
    if all(entry.engine != engine for entry in config.tts_engines):
        footprints = (*footprints, written)
    return rewrite_config(config, tts_engines=footprints)


__all__ = ["INVALID", "LEVER_KEYS", "UNKNOWN", "UNSET", "set_levers"]

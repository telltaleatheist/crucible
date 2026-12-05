"""`[catalog] removed_models`: a model a person removed on this machine stays removed.

Owen, 2026-12-05: "some people who use crucible might still want the 27b. it should just
say the package isnt available. like if they called cogito 14b. thats not available on
the system, so it should tell them that" (Dispatch decision #377). So removing a model
(DELETE /v1/catalog/model/<id>, `crucible api catalog-remove model <id>`) records it here:

- install-on-submit never pulls it back; a request naming it is refused
  `model_not_installed`, with the command that installs it on purpose;
- no automatic pick (generate's largest, decide, rerank, every capability row) takes it;
- the catalog still lists it, marked `removed_here`;
- an explicit install (`crucible models pull <id>`, POST /v1/tasks pull) installs it
  again and clears the mark.

Each change re-records the capability record, since the automatic picks are read from it
(verbmodel._registered).
"""

from __future__ import annotations

from .backend import Backend
from .config import Config, load_config, rewrite_config

TABLE = "catalog"
KEY = "removed_models"
# The catalog kind whose removal is recorded: models are what a verb picks and what
# install-on-submit pulls by name.
KIND = "model"


def install_command(model_id: str) -> str:
    return f"crucible models pull {model_id}"


def refusal_words(model_id: str) -> str:
    return (
        f"{model_id!r} is not installed on this machine: it was removed here, and it is "
        "not installed again on its own. To install it on purpose, run "
        f"`{install_command(model_id)}` (or submit a pull task)"
    )


def _write(config: Config, backend: Backend, removed: frozenset[str]) -> None:
    rewrite_config(
        config, unowned={TABLE: {KEY: sorted(removed) if removed else None}}
    )
    fresh = load_config(config.home, tolerate_stale_record=True)
    if fresh.capability is not None:
        from .capabilitystore import decide_for, write_capability

        write_capability(fresh, backend, decide_for(fresh, backend), {})
    config.adopt(load_config(config.home, tolerate_stale_record=True))


def mark(config: Config, backend: Backend, model_ids: tuple[str, ...]) -> bool:
    """Record `model_ids` as removed here; False when every one already was."""
    removed = config.removed_models | frozenset(model_ids)
    if removed == config.removed_models:
        return False
    _write(config, backend, removed)
    return True


def clear(config: Config, backend: Backend, model_ids: tuple[str, ...]) -> bool:
    """Forget that `model_ids` were removed here; False when none was."""
    removed = config.removed_models - frozenset(model_ids)
    if removed == config.removed_models:
        return False
    _write(config, backend, removed)
    return True

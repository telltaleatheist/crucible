"""Settlement.keep_warm: a model kept on the card after a call likely to be followed by another
(the Messages door), holding nothing while anything else waits, and settled when it runs out."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from crucible.settle import Settlement


class _Residency:
    claimed_by = None

    def __init__(self, model: str | None) -> None:
        self.resident = None if model is None else SimpleNamespace(id=model, kind="model")
        self.unloaded: list[str] = []

    def claim_to_clear(self, holder: str, held: Any) -> bool:
        return held() is None

    def unload(self, model: str) -> None:
        self.unloaded.append(model)
        self.resident = None

    def release(self, holder: str) -> None:
        return None


class _Store:
    def __init__(self) -> None:
        self.waiting: list[Any] = []

    def occupied_by_anything_but(self, job_id: str | None) -> None:
        return None

    def queued(self, *, calls: bool = False) -> list[Any]:
        return list(self.waiting)


class _Sessions:
    def current(self) -> None:
        return None


def _settlement(model: str | None = "m") -> tuple[Settlement, _Residency, _Store]:
    residency, store = _Residency(model), _Store()
    settlement = Settlement(
        residency=residency, store=store, sessions=_Sessions(), inflight=[], log=lambda _: None
    )
    return settlement, residency, store


def test_a_warm_model_is_held_and_not_settled() -> None:
    settlement, residency, _ = _settlement()
    settlement.keep_warm("m", 60, "claude-cli")
    held = settlement.holder()
    assert held is not None and held.fact == "a warm hold"
    assert settlement.settle("the last chat completion finished") is None
    assert residency.unloaded == []


def test_anything_waiting_for_the_card_ends_the_hold() -> None:
    settlement, residency, store = _settlement()
    settlement.keep_warm("m", 60, "claude-cli")
    store.waiting.append(object())
    assert settlement.holder() is None


def test_a_hold_on_another_model_holds_nothing() -> None:
    settlement, _, _ = _settlement("other")
    settlement.keep_warm("m", 60, "claude-cli")
    assert settlement.holder() is None


def test_the_card_is_settled_when_the_hold_runs_out() -> None:
    settlement, residency, _ = _settlement()
    settlement.keep_warm("m", 0.05, "claude-cli")
    import time

    deadline = time.monotonic() + 5
    while residency.unloaded == [] and time.monotonic() < deadline:
        time.sleep(0.05)
    assert residency.unloaded == ["m"]

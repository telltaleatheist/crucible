from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from crucible.cli.card_cmd import card_lines
from crucible.desktop_app import screens

# CRU-48 step C: the activity, the window and the CLI say what is on the card and what each
# part counts for.

ACTIVITY: dict[str, Any] = {
    "slots": {"accelerated": {"busy": 1, "of": 1}, "side": {"busy": 1, "of": 1, "on": True}},
    "budget": {
        "total_bytes": 24_000_000_000, "desktop_bytes": 2_000_000_000,
        "room_bytes": 22_000_000_000, "counted_bytes": 10_569_645_440,
        "allowance_bytes": 325_058_560, "unknown": [],
        "items": [
            {"what": "job", "lane": "lane", "job_id": "a1", "type": "rvc", "id": "sigma",
             "bytes": 5_122_293_760},
            {"what": "job", "lane": "side", "job_id": "b2", "type": "rvc", "id": "sigma",
             "bytes": 5_122_293_760},
            {"what": "allowance", "id": "one more process on the GPU", "bytes": 325_058_560},
        ],
    },
}


def test_the_window_says_what_the_card_holds_and_that_two_jobs_run() -> None:
    card = screens.budget_fact(ACTIVITY)
    assert card is not None and card.label == "On the card"
    assert "rvc sigma (beside)" in card.value and "of 20.5 GB" in card.value
    side = screens.side_lane_fact(ACTIVITY)
    assert side is not None and side.value == "One job running beside the other"
    assert screens.side_lane_fact({"slots": {"side": {"on": False}}}).value == "Off"
    view = screens.activity_view(ACTIVITY, None, None)
    assert [fact.label for fact in view.card] == ["On the card", "Two jobs at once"]


def test_the_cli_lists_every_part_and_the_room() -> None:
    lines = card_lines(ACTIVITY)
    assert lines[0].startswith("card: 10.57 GB counted of 22.00 GB room")
    assert lines[1] == "side lane: on, running a job"
    assert any("job (side)  rvc sigma b2: 5.12 GB" in line for line in lines)
    assert card_lines({"budget": {}, "slots": {}})[-1] == "  nothing is loaded or running"


def test_activity_carries_the_budget(client: TestClient, auth: dict[str, str]) -> None:
    budget = client.get("/v1/activity", headers=auth).json()["budget"]
    assert budget["room_bytes"] == budget["total_bytes"] - budget["desktop_bytes"]
    assert budget["items"] == [] and budget["counted_bytes"] == 0


def test_nothing_counted_reads_as_zero_not_as_unmeasured() -> None:
    line = card_lines({"budget": {"counted_bytes": 0, "room_bytes": 23_000_000_000},
                       "slots": {}})[0]
    assert line.startswith("card: 0.00 GB counted of 23.00 GB room")

"""`crucible card`: what is on the card, what each part counts for, and what is running where
(CRU-48). It reads GET /v1/activity's `budget`, `running` and `slots`; nothing is probed."""
from __future__ import annotations

import argparse
from typing import Any

from ..client.connection import Connection
from ..client.transport import call
from . import api_cmd

DESCRIPTION = (
    "What is on this server's card and what each part counts for: the resident model, every "
    "running job (on the lane, or beside it) at its peak measured here, the per-process "
    "allowance, and the room the card has. The side lane runs an RVC or transcription job "
    "beside the lane's when that arithmetic says it fits."
)


def _size(value: Any) -> str:
    if not isinstance(value, (int, float)) or value <= 0:
        return "not measured"
    return f"{value / 1e9:.2f} GB"


def card_lines(activity: dict[str, Any]) -> list[str]:
    budget = activity.get("budget") or {}
    side = (activity.get("slots") or {}).get("side") or {}
    lines = [
        f"card: {(budget.get('counted_bytes') or 0) / 1e9:.2f} GB counted of "
        f"{_size(budget.get('room_bytes'))} "
        f"room ({_size(budget.get('total_bytes'))} in all, "
        f"{_size(budget.get('desktop_bytes'))} kept for the desktop)",
        f"side lane: {'on' if side.get('on') else 'off'}"
        + (", running a job" if side.get("busy") else ""),
        f"per-process allowance: {_size(budget.get('allowance_bytes'))}",
    ]
    for item in budget.get("items") or []:
        what = item.get("what")
        if what == "resident":
            lines.append(f"  resident  {item.get('kind')} {item.get('id')}: {_size(item.get('bytes'))}")
        elif what == "job":
            lines.append(f"  job ({item.get('lane')})  {item.get('type')} {item.get('id') or ''} "
                         f"{item.get('job_id')}: {_size(item.get('bytes'))}")
        else:
            lines.append(f"  {item.get('id')}: {_size(item.get('bytes'))}")
    if not budget.get("items"):
        lines.append("  nothing is loaded or running")
    return lines


def cmd_card(connection: Connection, args: argparse.Namespace) -> int:
    for line in card_lines(call(connection, "GET", "/v1/activity")):
        print(line)
    return 0


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "card", help="what is on the card and what each part counts for",
        description=DESCRIPTION,
    )
    api_cmd.add_args(parser.add_argument_group("server"), api_cmd.CONNECTION_ARGS)
    parser.set_defaults(func=api_cmd.command, api_func=cmd_card)

from __future__ import annotations

import argparse
import sys
from typing import Any

from ..client.connection import Connection
from ..client.transport import call, follow
from ..memorybudget import gib_text
from . import api_cmd
from .common import EXIT_OK, EXIT_REFUSED

# A run a guard ended is a result (a limit is kept), but it measured no figure.
EXIT_STOPPED = 3

DESCRIPTION = (
    "Load a model through this machine's Crucible, serve one real chat while sampling the "
    "card and the model's host memory, unload it, and keep what it took (peak minus the "
    "baseline just before the load) with the machine, date, engine build and launch flags. "
    "Run it when nothing else is using the machine: it is refused while anything is "
    "resident or queued, and when the card's own arithmetic says the load will not fit what "
    "is free. The result is kept in measurements.json under the Crucible home and shown on "
    "the model's card in `GET /v1/models` (`card.measured_memory`); a snippet for a shipped "
    "manifest is printed. A watchdog ends the engine if it passes a memory cap, if free "
    "memory falls under a floor or if swap grows; that run is kept as a limit (\"did not "
    "fit at context N\"), nothing is left resident, and the exit status is 3."
)


def cmd_measure(connection: Connection, args: argparse.Namespace) -> int:
    body: dict[str, Any] = {"type": "measure", "model": args.model}
    if args.form is not None:
        body["form"] = args.form
    if args.context is not None:
        body["context"] = args.context
    if args.cap_bytes is not None:
        body["cap_bytes"] = args.cap_bytes
    if args.free_floor is not None:
        body["free_floor"] = args.free_floor
    accepted = call(connection, "POST", "/v1/tasks", json_body=body)
    task_id = accepted["task_id"]
    for event in follow(connection, f"/v1/tasks/{task_id}/events"):
        data = event.get("data") or {}
        if event.get("event") == "step":
            print(f"  {data.get('name')}", file=sys.stderr)
    state = call(connection, "GET", f"/v1/tasks/{task_id}")
    if state["state"] != "done":
        error = state.get("error") or {}
        print(
            f"crucible: measuring {args.model} {state['state']}: "
            f"{error.get('code', '')} {error.get('message', '')}".rstrip(),
            file=sys.stderr,
        )
        return EXIT_REFUSED
    if "limit" in state["result"]:
        stopped = state["result"]["limit"]
        print(f"STOPPED  {stopped['model']} {stopped['message']}")
        print(f"  on {stopped['machine']}, {stopped['date']}; kept as this card's limit. "
              "Nothing is left resident.")
        return EXIT_STOPPED
    found = state["result"]["measurement"]
    card = found["card_bytes"]
    host = found["host_bytes"]
    print(
        f"{found['model']}" + (f" ({found['form']})" if found["form"] else "")
        + f" on {found['machine']} at {found['context']:,} tokens, {found['date']}:"
    )
    if card is not None:
        print(f"  card:  {gib_text(card, 2)} ({card:,} B) over a baseline of "
              f"{gib_text(found['card_before_bytes'], 2)}")
        if host is not None:
            print(f"  host:  {gib_text(host, 2)} ({host:,} B) held by its processes")
    elif host is not None:
        # One pool, so no card line: its whole figure is host memory.
        print(f"  unified memory:  {gib_text(host, 2)} ({host:,} B) held by its processes")
    print(f"  {found['reads']} reads, every {found['sample_s']} s; "
          f"{found['prompt_tokens']} prompt and {found['reply_tokens']} reply tokens")
    print(f"  engine: {found['engine_build']}")
    print()
    print(state["result"]["snippet"])
    return EXIT_OK


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "measure", help="measure what a model really takes on this machine",
        description=DESCRIPTION,
    )
    parser.add_argument("model", help="the model id (GET /v1/models)")
    parser.add_argument("--form", default=None,
                        help="which form of a model that has several (default: the one "
                             "this card takes)")
    parser.add_argument("--context", type=int, default=None,
                        help="the context to load at (default: the model's own for this "
                             "backend)")
    parser.add_argument("--cap-bytes", type=int, default=None,
                        help="end the engine if it holds more host memory than this "
                             "(default: what is free less a margin). Mostly for testing "
                             "the guard: a low value stops the run on purpose")
    parser.add_argument("--free-floor", type=float, default=None,
                        help="end the engine if free memory falls under this fraction of "
                             "the total (default 0.15 on a Mac, 0.08 elsewhere); a high "
                             "value stops the run on purpose")
    api_cmd.add_args(parser.add_argument_group("server"), api_cmd.CONNECTION_ARGS)
    parser.set_defaults(func=api_cmd.command, api_func=cmd_measure)

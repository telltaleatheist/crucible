"""`crucible gpu`: who is using this machine's GPU (CRU-67). Advisory; GET /v1/gpu has the data.

    crucible gpu                         show the marks, Crucible's own use and the line
    crucible gpu mark --who X --why Y    mark the GPU in use (prints the id)
    crucible gpu release ID              release any mark, whoever set it
    crucible gpu wait --who X            join the line (the push is the websocket /v1/gpu/events)
"""
from __future__ import annotations

import argparse
from typing import Any

from ..client.connection import Connection
from ..client.transport import call
from . import api_cmd

DESCRIPTION = (
    "Who is using this machine's GPU, why, since when and until when. A mark is advisory: it "
    "blocks nothing, it only records. Crucible's own use (resident model, claim, update hold, "
    "running jobs) shows beside it."
)


def _mark_line(mark: dict[str, Any]) -> str:
    until = ""
    if mark.get("until"):
        until = f", until {mark['until']}" + (" (stale)" if mark.get("stale") else "")
    pid = ""
    if mark.get("pid"):
        pid = f", pid {mark['pid']} ({mark['pid_space']}, {mark['liveness']})"
    return (f"  {mark['id']}  {mark['who']}: {mark.get('why') or 'no reason given'}"
            f", since {mark['since']}{until}{pid}")


def gpu_lines(body: dict[str, Any]) -> list[str]:
    lines = ["GPU: " + ("free" if body.get("free") else "in use")]
    lines += [_mark_line(mark) for mark in body.get("marks") or []]
    use = body.get("crucible") or {}
    resident = use.get("resident")
    if resident:
        lines.append(f"  Crucible: {resident['kind']} {resident['id']} resident")
    if use.get("claim"):
        lines.append(f"  Crucible: card claimed by {use['claim']['held_by']}")
    if use.get("updating"):
        lines.append(f"  Crucible: update hold ({use['updating'].get('by') or 'a deploy'})")
    for job in use.get("running") or []:
        lines.append(f"  Crucible: running {job['type']} for {job.get('client') or 'a client'}")
    for place, waiter in enumerate(body.get("waiters") or [], start=1):
        lines.append(f"  waiting #{place}  {waiter['who']}: {waiter.get('why') or ''}".rstrip())
    return lines


def cmd_gpu(connection: Connection, args: argparse.Namespace) -> int:
    action = getattr(args, "action", None)
    if action == "mark":
        body = {"who": args.who, "why": args.why, "pid": args.pid,
                "pid_space": args.pid_space, "until": args.until}
        made = call(connection, "POST", "/v1/gpu/marks",
                    json_body={k: v for k, v in body.items() if v is not None})
        print(made["id"])
    elif action == "release":
        call(connection, "DELETE", f"/v1/gpu/marks/{args.id}")
        print(f"released {args.id}")
    elif action == "wait":
        body = {"who": args.who, "why": args.why}
        made = call(connection, "POST", "/v1/gpu/waiters",
                    json_body={k: v for k, v in body.items() if v is not None})
        print(made["id"])
    else:
        for line in gpu_lines(call(connection, "GET", "/v1/gpu")):
            print(line)
    return 0


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("gpu", help="who is using the GPU", description=DESCRIPTION)
    api_cmd.add_args(parser.add_argument_group("server"), api_cmd.CONNECTION_ARGS)
    parser.set_defaults(func=api_cmd.command, api_func=cmd_gpu)
    actions = parser.add_subparsers(dest="action")
    mark = actions.add_parser("mark", help="mark the GPU in use")
    mark.add_argument("--who", required=True)
    mark.add_argument("--why")
    mark.add_argument("--pid", type=int, help="the process to watch; the mark clears when it exits")
    mark.add_argument("--pid-space", choices=("windows", "wsl", "mac"))
    mark.add_argument("--until", help="ISO 8601 time you expect to be done")
    release = actions.add_parser("release", help="release a mark (anyone's)")
    release.add_argument("id")
    wait = actions.add_parser("wait", help="join the line for the GPU")
    wait.add_argument("--who", required=True)
    wait.add_argument("--why")

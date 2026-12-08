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
    "fit at context N\"), nothing is left resident, and the exit status is 3. A run "
    "measured under an engine build older than the one Crucible now places is stale "
    "(`card.measured_memory.stale`); `crucible measure --stale` lists those and measures "
    "each again. On its last load it also measures writing speed alone and 4 at once (or "
    "as many as the engine admits), prompt reading speed and a three-fact recall check, "
    "and those stand on this machine's card before the manifest's; `--no-speed` skips them."
)


def stale_runs(rows: list[dict[str, Any]]) -> list[tuple[str, str | None, str]]:
    """(model, form, reason) for every model and form whose run on this machine is stale,
    from GET /v1/models rows: the row's own card, or each form's where the model has forms."""
    found: list[tuple[str, str | None, str]] = []
    for row in rows:
        cards = (
            [(entry["name"], entry.get("card")) for entry in row["forms"]]
            if row.get("forms")
            else [(row.get("form"), row.get("card"))]
        )
        for form, card in cards:
            memory = (card or {}).get("measured_memory") or {}
            if memory.get("stale"):
                found.append((row["id"], form, memory.get("stale_reason") or "stale"))
    return found


def cache_lines(found: dict[str, Any]) -> list[str]:
    """The cache the model can give back, apart from what it must hold (CRU-25)."""
    lines: list[str] = []
    mapped = found.get("mapped_bytes")
    if mapped:
        lines.append(f"  mapped:  {gib_text(mapped, 2)} of its weights read from disk as "
                     "needed (page cache it benefits from, not required)")
    cache = found.get("cache_bytes")
    if cache:
        lines.append(f"  cache:   {gib_text(cache, 2)} of file pages resident after the "
                     "chat, which the system can take back")
    return lines


def speed_lines(speed: dict[str, Any] | None) -> list[str]:
    """What the speed steps found, one line a figure, then their notes."""
    if not speed:
        return []
    lines: list[str] = []
    for name, label in (
        ("write_alone", "writing alone"), ("write_at_4", "writing at once"),
        ("read", "reading"),
    ):
        figure = speed.get(name)
        if figure is not None:
            lines.append(f"  {label + ':':<17}{figure['tok_s']:,} tok/s ({figure['note']})")
    recall = speed.get("recall")
    if recall is not None:
        lines.append(f"  {'recall:':<17}{recall['found']} of {recall['of']} at "
                     f"{recall['tokens']:,} tokens")
    lines += [f"  note: {note}" for note in speed.get("notes") or []]
    return lines


def table_lines(view: dict[str, Any]) -> list[str]:
    """This machine's table (GET /v1/measurements), one line a model and form."""
    lines = []
    for row in view["rows"]:
        label = row["model"] + (f" ({row['form']})" if row["form"] else "")
        status = row["status"]
        if row["inferred_from"]:
            source = row["inferred_from"]
            status += " from " + source["model"] + (
                f" ({source['form']})" if source["form"] else ""
            )
        measured = row["measured"] or {}
        took = (
            "" if not measured.get("total_bytes")
            else f", took {gib_text(measured['total_bytes'], 1)} at "
            f"{measured['context']:,}"
        )
        stale = " STALE: " + measured["stale_reason"] if measured.get("stale") else ""
        lines.append(f"  {label:<34} needs {gib_text(row['need_bytes'], 1):>9}  "
                     f"{status}{took}{'' if row['installed'] else ', not installed'}{stale}")
    return lines


def _measure_climb(connection: Connection, args: argparse.Namespace) -> int:
    view = call(connection, "GET", "/v1/measurements")
    kind = args.kind if args.kind not in (None, "llm") else None
    climb = view["kind_climbs"][kind] if kind is not None else (
        view.get("climb_with_downloads") or view["climb"] if args.download else view["climb"]
    )
    print(f"{view['card']}: {gib_text(view['available_bytes'], 2)} for a model.")
    lines = table_lines(view) if kind is None else other_lines(view, kind)
    for line in lines:
        print(line)
    if climb["start"] is None:
        print("crucible: no model is installed for this backend, so there is nothing to "
              "measure", file=sys.stderr)
        return EXIT_REFUSED
    print()
    print(climb["consent"])
    if not args.yes:
        if not sys.stdin.isatty():
            print("crucible: say --yes to measure without being asked", file=sys.stderr)
            return EXIT_REFUSED
        if input("Measure this machine now? [y/N] ").strip().lower() not in ("y", "yes"):
            print("not measured")
            return EXIT_OK
    body: dict[str, Any] = {"type": "measure-climb", "consent": True}
    if args.download and kind is None:
        body["download"] = True
    if kind is not None:
        body["kind"] = kind
    if args.margin is not None:
        body["margin"] = args.margin
    if args.no_speed:
        body["speed"] = False
    accepted = call(connection, "POST", "/v1/tasks", json_body=body)
    task_id = accepted["task_id"]
    for event in follow(connection, f"/v1/tasks/{task_id}/events"):
        data = event.get("data") or {}
        if event.get("event") == "step":
            print(f"  {data.get('name')}", file=sys.stderr)
    state = call(connection, "GET", f"/v1/tasks/{task_id}")
    record = state.get("result") or {}
    for step in record.get("steps") or []:
        label = step["model"] + (f" ({step['form']})" if step["form"] else "")
        took = "" if not step["total_bytes"] else f" ({gib_text(step['total_bytes'], 2)})"
        where = f" at {step['context']:,}" if step["context"] else ""
        print(f"{label}{where}: {step['outcome']}{took}")
    bound = record.get("upper_bound")
    if bound:
        print(f"upper bound here: {bound['model']}"
              + (f" ({bound['form']})" if bound["form"] else ""))
    if state["state"] == "cancelled":
        print("stopped; every result before it is kept")
        return EXIT_OK
    if state["state"] != "done":
        error = state.get("error") or {}
        print(f"crucible: the climb {state['state']}: {error.get('code', '')} "
              f"{error.get('message', '')}".rstrip(), file=sys.stderr)
        return EXIT_REFUSED
    print()
    after = call(connection, "GET", "/v1/measurements")
    for line in (table_lines(after) if kind is None else other_lines(after, kind)):
        print(line)
    return EXIT_OK


def other_lines(view: dict[str, Any], kind: str) -> list[str]:
    """One kind's rows of this machine's table (CRU-32)."""
    lines = []
    for row in view.get("other_rows") or []:
        if row["kind"] != kind:
            continue
        status = row["status"]
        if row.get("inferred_from"):
            status += " from " + row["inferred_from"]["model"]
        measured = row.get("measured") or {}
        took = (
            "" if not measured.get("total_bytes")
            else f", took {gib_text(measured['total_bytes'], 1)}"
        )
        need = "" if not row.get("need_bytes") else f"needs {gib_text(row['need_bytes'], 1)}  "
        speed = measured.get("speed") or {}
        pace = "" if not speed else f", {speed['name']} {speed['value']}"
        stale = "" if not row.get("stale") else f"  STALE: {row['stale_reason']}"
        lines.append(f"  {row['model']:<34} {need}{status}{took}{pace}"
                     + ("" if row["installed"] else ", not installed") + stale)
    return lines


def cmd_measure(connection: Connection, args: argparse.Namespace) -> int:
    if args.climb:
        if args.model is not None or args.form is not None or args.stale:
            print("crucible: --climb measures this machine's installed models in turn; give "
                  "it no model, --form or --stale", file=sys.stderr)
            return EXIT_REFUSED
        return _measure_climb(connection, args)
    if args.stale:
        if args.model is not None or args.form is not None:
            print("crucible: --stale measures every stale model again; give it no model "
                  "or --form", file=sys.stderr)
            return EXIT_REFUSED
        return _measure_stale(connection, args)
    if args.model is None:
        print("crucible: say which model to measure, or --stale", file=sys.stderr)
        return EXIT_REFUSED
    if args.kind not in (None, "llm"):
        return _measure_kind(connection, args)
    return _measure_one(connection, args, args.model, args.form)


def _measure_kind(connection: Connection, args: argparse.Namespace) -> int:
    """A voice, music or image model (CRU-28): two jobs, one small and one larger."""
    body: dict[str, Any] = {"type": "measure", "kind": args.kind, "model": args.model}
    for name in ("cap_bytes", "free_floor"):
        if getattr(args, name) is not None:
            body[name] = getattr(args, name)
    accepted = call(connection, "POST", "/v1/tasks", json_body=body)
    task_id = accepted["task_id"]
    for event in follow(connection, f"/v1/tasks/{task_id}/events"):
        data = event.get("data") or {}
        if event.get("event") == "step":
            print(f"  {data.get('name')}", file=sys.stderr)
    state = call(connection, "GET", f"/v1/tasks/{task_id}")
    if state["state"] != "done":
        error = state.get("error") or {}
        print(f"crucible: measuring {args.model} {state['state']}: {error.get('code', '')} "
              f"{error.get('message', '')}".rstrip(), file=sys.stderr)
        return EXIT_REFUSED
    for line in kind_lines(state["result"]):
        print(line)
    return EXIT_STOPPED if state["result"].get("stopped") else EXIT_OK


def kind_lines(record: dict[str, Any]) -> list[str]:
    axis = record.get("axis") or {}
    lines = [f"{record['model']} ({record['kind']}) on {record['machine']}, {record['date']}:"]
    for point in record.get("points") or []:
        if "stopped" in point:
            lines.append(f"  at {point['asked']:g} {axis.get('unit', '')}: {point['stopped']}")
            continue
        took = point["card_bytes"] if point.get("card_bytes") is not None else point.get(
            "host_bytes")
        lines.append(
            f"  {point['size']:.2f} {axis.get('unit', '')}: {gib_text(took or 0, 2)}, loaded "
            f"in {point['load_s']:.1f} s, the job took {point['job_s']:.1f} s"
        )
    if axis.get("grows") is False:
        lines.append(f"  {axis['name']}: no cost measurable between the two")
    elif axis.get("per_unit_bytes"):
        lines.append(f"  {axis['name']}: {axis['per_unit_bytes']:,} B more per {axis['unit']}")
    speed = record.get("speed")
    if speed:
        lines.append(f"  {speed['name']}: {speed['value']} ({speed['note']})")
    return lines


def _measure_stale(connection: Connection, args: argparse.Namespace) -> int:
    found = stale_runs(call(connection, "GET", "/v1/models"))
    if not found:
        print("nothing measured on this machine is stale")
        return EXIT_OK
    print(f"{len(found)} stale on this machine:")
    for model, form, reason in found:
        print(f"  {model}" + (f" ({form})" if form else "") + f": {reason}")
    worst = EXIT_OK
    for index, (model, form, _) in enumerate(found, 1):
        print()
        print(f"[{index}/{len(found)}] measuring {model}" + (f" ({form})" if form else ""))
        status = _measure_one(connection, args, model, form)
        worst = max(worst, status)
    return worst


def _measure_one(
    connection: Connection, args: argparse.Namespace, model: str, form: str | None
) -> int:
    body: dict[str, Any] = {"type": "measure", "model": model}
    if form is not None:
        body["form"] = form
    if args.context is not None:
        body["context"] = args.context
    if args.single:
        body["single"] = True
    if args.confirm:
        body["confirm"] = True
    if args.no_speed:
        body["speed"] = False
    if args.cap_bytes is not None:
        body["cap_bytes"] = args.cap_bytes
    if args.free_floor is not None:
        body["free_floor"] = args.free_floor
    if args.hard_cap_bytes is not None:
        body["hard_cap_bytes"] = args.hard_cap_bytes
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
            f"crucible: measuring {model} {state['state']}: "
            f"{error.get('code', '')} {error.get('message', '')}".rstrip(),
            file=sys.stderr,
        )
        return EXIT_REFUSED
    result = state["result"]
    if "limit" in result:
        stopped = result["limit"]
        print(f"STOPPED  {stopped['model']} {stopped['message']}")
        print(f"  on {stopped['machine']}, {stopped['date']}; kept as this card's limit. "
              "Nothing is left resident.")
        if result.get("measurement"):
            print("  (what was measured before it is kept)")
        return EXIT_STOPPED
    found = result["measurement"]
    terms = result.get("terms")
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
    for line in cache_lines(found):
        print(line)
    print(f"  {found['reads']} reads, every {found['sample_s']} s; "
          f"{found['prompt_tokens']} prompt and {found['reply_tokens']} reply tokens")
    print(f"  engine: {found['engine_build']}")
    for line in speed_lines(found.get("speed")):
        print(line)
    if terms is not None:
        print(f"  fixed cost:      {gib_text(terms['fixed_bytes'], 2)} "
              f"({terms['fixed_bytes']:,} B, weights and overhead)")
        print(f"  per token:       {terms['kv_bytes_per_token']:,} B per token of KV pool "
              f"({terms['kv_source']}; {terms['confidence']} confidence)")
        print(f"  largest context: {terms['max_context']:,} tokens within "
              f"{terms['margin']:.0%} of what was free (limited by {terms['limited_by']})"
              + ("" if terms["confirmed"] is None else f"; confirmed: {terms['confirmed']}"))
    print()
    print(result["snippet"])
    return EXIT_OK


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "measure", help="measure what a model really takes on this machine",
        description=DESCRIPTION,
    )
    parser.add_argument("model", nargs="?", default=None,
                        help="the model id (GET /v1/models); leave it out with --stale")
    parser.add_argument("--kind", default=None,
                        choices=("llm", "tts", "image", "audio", "asr", "embed", "rerank", "rvc"),
                        help="the kind of model: a voice (tts), an image, an audio (music), "
                             "a transcriber (asr), an embedding or a rerank model is measured "
                             "by its own load and one job at two sizes (default: a chat "
                             "model)")
    parser.add_argument("--climb", action="store_true",
                        help="measure this machine: from the largest installed model the "
                             "card's arithmetic says fits, up while each fits with room to "
                             "spare, down while each does not, until the upper bound; "
                             "everything smaller is then marked fits (inferred). It asks "
                             "first")
    parser.add_argument("--download", action="store_true",
                        help="with --climb: also climb models this machine does not have, "
                             "pulling each into the model store when the climb reaches it "
                             "(the question first says how much)")
    parser.add_argument("--yes", action="store_true",
                        help="with --climb: do not ask, now is a fine time")
    parser.add_argument("--margin", type=float, default=None,
                        help="with --climb: the room to spare, as a fraction of what was "
                             "free, below which no larger model is tried (default 0.10)")
    parser.add_argument("--stale", action="store_true",
                        help="list every model whose run here was measured under an older "
                             "engine build than the one Crucible now places, and measure "
                             "each again in turn")
    parser.add_argument("--form", default=None,
                        help="which form of a model that has several (default: the one "
                             "this card takes)")
    parser.add_argument("--context", type=int, default=None,
                        help="the larger context of the climb (default: the smaller of the "
                             "model's own and 4x 4,096); with --single, the one load")
    parser.add_argument("--single", action="store_true",
                        help="one load at --context (or the model's default) and no "
                             "terms, instead of the climb")
    parser.add_argument("--confirm", action="store_true",
                        help="after the climb, load once at the largest context it "
                             "computed to check it")
    parser.add_argument("--no-speed", action="store_true",
                        help="measure memory only: skip writing speed (alone and 4 at "
                             "once), reading speed and the three-fact recall check")
    parser.add_argument("--cap-bytes", type=int, default=None,
                        help="end the engine if it holds more host memory than this "
                             "(default: what is free less a margin). Mostly for testing "
                             "the guard: a low value stops the run on purpose")
    parser.add_argument("--hard-cap-bytes", type=int, default=None,
                        help="the kernel's cap on the engine by itself, for testing it: a "
                             "cgroup's memory.high on Linux (a throttle, never a kill), a "
                             "Job Object on Windows (default: the watchdog's cap)")
    parser.add_argument("--free-floor", type=float, default=None,
                        help="end the engine if free memory falls under this fraction of "
                             "the total (default 0.15 on a Mac, 0.08 elsewhere); a high "
                             "value stops the run on purpose")
    api_cmd.add_args(parser.add_argument_group("server"), api_cmd.CONNECTION_ARGS)
    parser.set_defaults(func=api_cmd.command, api_func=cmd_measure)

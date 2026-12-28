"""Record and replay stepped OA experiments with player-view observations."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .__main__ import fingerprint, start_skirmish
from .control import StepGate
from .journal import Journal, JournalError, load_journal
from .mcp import MCPError, OAClient
from .visibility import (VisibilityError, diagnostic_events, player_events,
                         player_observation, speech_events)
from .terrain import terrain_from_map


def parse_scenario(value: Any, chunks: int) -> dict[str, Any]:
    """Validate the supported, deliberately small scenario language."""
    if not isinstance(value, dict) or set(value) != {"version", "moves"} or value["version"] != 1 or type(value["version"]) is not int:
        raise ValueError("Scenario must contain version 1 and moves")
    moves = value["moves"]
    if not isinstance(moves, list) or len(moves) > chunks:
        raise ValueError("Scenario moves must be a list with at most one move per chunk")
    last_chunk = -1
    for move in moves:
        if not isinstance(move, dict) or set(move) != {"chunk", "dx", "dz"}:
            raise ValueError("Each move must contain chunk, dx and dz")
        chunk, dx, dz = move["chunk"], move["dx"], move["dz"]
        if (any(type(item) is not int for item in (chunk, dx, dz))
                or not last_chunk < chunk < chunks
                or not (-4096 <= dx <= 4096 and -4096 <= dz <= 4096)
                or (dx == 0 and dz == 0)):
            raise ValueError("Invalid, duplicate or unordered move")
        last_chunk = chunk
    return {"version": 1, "moves": moves}


async def observe(client: OAClient) -> dict[str, Any]:
    status = await client.tool("game.status", {"awareness": "player"})
    units = await client.tool("units.list", {"awareness": "player"})
    sight = await client.tool("map.visibility", {"layer": "sight"})
    radar = await client.tool("map.radar")
    return player_observation(status, units, sight, radar)


async def _read_events_raw(client: OAClient, cursor: int) -> tuple[int, list[dict[str, Any]]]:
    response = await client.tool("events.read", {"after": cursor})
    oldest, newest, events = response.get("oldest"), response.get("next"), response.get("events")
    if (type(oldest) is not int or type(newest) is not int or not isinstance(events, list)
            or newest < cursor or (newest > cursor and oldest > cursor + 1)):
        raise MCPError("OA event buffer lost events or returned invalid sequence")
    sequence = [event.get("seq") if isinstance(event, dict) else None for event in events]
    if sequence != list(range(cursor + 1, newest + 1)):
        raise MCPError("OA event buffer returned an incomplete or unordered sequence")
    return newest, events


async def read_events(client: OAClient, cursor: int, player: int) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    newest, events = await _read_events_raw(client, cursor)
    # Speech notes (OA's spoken lines) ride along for diagnostics; callers that
    # do not journal them simply ignore the third element.
    return newest, player_events(events, player), speech_events(events)


async def read_events_with_diagnostics(client: OAClient, cursor: int,
                                       player: int) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """read_events plus OA's diagnostic notes (console/ticker/alert/...).

    A per-tick simulation error OA reports is posted to the match log and kept
    as a diagnostic note; the player-view filter drops it, so the baseline
    client journals it separately (the short-clock-step diagnostics of the
    2026-12-28 fix series). Returns (newest, player_events, speech, diagnostics).
    """
    newest, events = await _read_events_raw(client, cursor)
    return (newest, player_events(events, player), speech_events(events),
            diagnostic_events(events))


async def execute(args: argparse.Namespace, expected: list[dict[str, Any]] | None) -> None:
    journal = Journal(args.output, expected)
    gate: StepGate | None = None
    try:
        if args.control_prefix is not None:
            gate = StepGate(args.control_prefix)
        supplied = None
        if args.scenario is not None:
            supplied = parse_scenario(json.loads(args.scenario.read_text(encoding="utf-8")), args.chunks)
        recorded = expected[0]["data"] if expected is not None else None
        if recorded is not None and recorded.get("format") not in (1, 2, 3):
            raise JournalError("Unsupported journal format")
        if recorded is not None and recorded["format"] == 1:
            if supplied is not None:
                raise JournalError("A legacy replay does not accept a scenario")
            scenario = None
        elif recorded is not None:
            recorded_scenario = recorded.get("scenario")
            scenario = parse_scenario(recorded_scenario, args.chunks) if recorded_scenario is not None else None
            if supplied is not None and supplied != scenario:
                raise JournalError("Scenario differs from the original recording")
        else:
            scenario = supplied
        sample_ticks = args.sample_ticks
        if recorded is not None and recorded["format"] == 3:
            recorded_sample = recorded.get("sample_ticks")
            if type(recorded_sample) is not int or not 1 <= recorded_sample <= 100_000:
                raise JournalError("Invalid recorded sampling interval")
            if sample_ticks is not None and sample_ticks != recorded_sample:
                raise JournalError("Sampling interval differs from the original recording")
            sample_ticks = recorded_sample
        elif recorded is not None and sample_ticks is not None:
            raise JournalError("A legacy replay does not accept a sampling interval")
        if sample_ticks is not None and args.chunks * ((args.ticks + sample_ticks - 1) // sample_ticks) > 5000:
            raise ValueError("Scenario exceeds the limit of 5000 observation steps")
        exe_hash = hashlib.sha256(args.oa_bin.read_bytes()).hexdigest()
        data_hash = fingerprint(args.game_dir.resolve())
        config = {"format": 3 if sample_ticks is not None else (2 if scenario is not None else 1), "seed": args.seed, "expected_map": args.map_name or args.expected_map,
                  "ticks": args.ticks, "chunks": args.chunks,
                  "oa_sha256": exe_hash, "game_data_sha256": data_hash}
        if scenario is not None:
            config["scenario"] = scenario
        if sample_ticks is not None:
            config["sample_ticks"] = sample_ticks
        if expected is not None and expected[0]["data"] != config:
            raise JournalError("Replay settings, engine or game-data fingerprint differ")
        journal.append("run_started", config)
        async with OAClient(args.oa_bin, args.game_dir, args.seed, args.timeout) as client:
            required = {"game.status", "units.list", "map.visibility", "map.radar", "events.read",
                        "orders.issue", "clock.step", "ui.wait", "ui.click", "ui.tree"}
            missing = required - client.tools.keys()
            if missing:
                raise MCPError(f"OA lacks required MCP tools: {', '.join(sorted(missing))}")
            setup = await start_skirmish(client, args.map_name or args.expected_map, select_map=bool(args.map_name))
            match_data = {"setup": setup, "server": client.server}
            if expected is None or "terrain" in expected[journal.sequence]["data"]:
                match_data["terrain"] = terrain_from_map(await client.tool("map.info", {"cell": 64}))
            journal.append("match_started", match_data)
            observation = await observe(client)
            player = observation["player"]
            cursor, events, _ = await read_events(client, 0, player)
            journal.append("observation", observation)
            for event in events:
                journal.append("event", event)
            commanders = [u for u in observation["units"]
                          if u.get("owner") == player and u.get("type") in ("ARMCOM", "CORCOM")]
            if len(commanders) != 1:
                raise MCPError("Expected one local commander")
            commander = commanders[0]
            moves = scenario["moves"] if scenario is not None else [{"chunk": 0, "dx": 100, "dz": 0}]
            moves_by_chunk = {move["chunk"]: move for move in moves}
            for index in range(args.chunks):
                move = moves_by_chunk.get(index)
                if move is not None:
                    current = next((u for u in observation["units"]
                                    if u.get("id") == commander["id"] and u.get("owner") == player), None)
                    if current is None:
                        raise MCPError("Local commander is unavailable for a scenario move")
                    x, _, z = current["position"]
                    command = {"units": [commander["id"]], "kind": "move",
                               "point": [x + move["dx"], z + move["dz"]]}
                remaining = args.ticks
                first_step = True
                while remaining:
                    step_ticks = min(remaining, sample_ticks or args.ticks)
                    manual = await gate.checkpoint(observation["tick"]) if gate else False
                    if args.pace_ms and not manual:
                        await asyncio.sleep(args.pace_ms / 1000)
                        if gate:
                            await gate.checkpoint(observation["tick"])
                    if move is not None and first_step:
                        journal.append("order_intent", {"tick": observation["tick"], "arguments": command})
                    journal.append("step_intent", {"from_tick": observation["tick"], "ticks": step_ticks})
                    if move is not None and first_step:
                        order_task = asyncio.create_task(client.tool("orders.issue", command))
                        await asyncio.sleep(0)
                        step_task = asyncio.create_task(client.tool("clock.step", {"ticks": step_ticks}))
                        order, step = await asyncio.gather(order_task, step_task)
                        if not (observation["tick"] < order.get("applied_tick", -1) <= observation["tick"] + step_ticks):
                            raise MCPError("Order was not applied during the requested step")
                        journal.append("order_result", {"applied_tick": order["applied_tick"]})
                    else:
                        step = await client.tool("clock.step", {"ticks": step_ticks})
                    if step.get("ran") != step_ticks or step.get("tick") != observation["tick"] + step_ticks:
                        raise MCPError("Clock stopped before the end of the requested step")
                    journal.append("step_result", {"tick": step["tick"], "ran": step["ran"]})
                    observation = await observe(client)
                    if observation["tick"] != step["tick"]:
                        raise MCPError("Observation does not match the step tick")
                    cursor, events, _ = await read_events(client, cursor, player)
                    for event in events:
                        journal.append("event", event)
                    journal.append("observation", observation)
                    remaining -= step_ticks
                    first_step = False
            final = next((u for u in observation["units"] if u.get("id") == commander["id"]), None)
            if scenario is None and (final is None or final.get("position") == commander["position"]):
                raise MCPError("Commander did not move")
            journal.append("run_finished", {"tick": observation["tick"]})
        journal.close()
        if gate:
            try:
                gate.finish(True)
            except OSError:
                pass
    except BaseException as error:
        if not journal.file.closed:
            try:
                journal.append("run_failed", {"error": str(error)}, verify=False)
            finally:
                journal.close()
        if gate:
            try:
                gate.finish(False)
            except OSError:
                pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "replay"))
    parser.add_argument("--oa-bin", type=Path, required=True)
    parser.add_argument("--game-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file; never overwritten")
    parser.add_argument("--source", type=Path, help="Complete JSONL journal to replay")
    parser.add_argument("--scenario", type=Path, help="JSON move scenario; replay uses the recorded scenario by default")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--expected-map", default="Canal Crossing")
    parser.add_argument("--map", dest="map_name", help="Select a map from OA’s skirmish map list")
    parser.add_argument("--ticks", type=int, default=120, choices=range(30, 100001), metavar="30..100000")
    parser.add_argument("--chunks", type=int, default=3, choices=range(1, 101), metavar="1..100")
    parser.add_argument("--sample-ticks", type=int, choices=range(1, 100001), metavar="1..100000", help="Maximum ticks between observations")
    parser.add_argument("--pace-ms", type=int, default=0, choices=range(0, 10001), metavar="0..10000", help="Wall-clock delay before each observation step")
    parser.add_argument("--control-prefix", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    if args.timeout <= 0 or (args.mode == "replay") != (args.source is not None):
        parser.error("--timeout must be positive; --source is required only for replay")
    try:
        expected = load_journal(args.source) if args.source else None
        asyncio.run(execute(args, expected))
        print(f"{args.mode}: OK; journal: {args.output}")
        return 0
    except (MCPError, VisibilityError, JournalError, OSError, ValueError, KeyError) as error:
        print(f"{args.mode}: failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

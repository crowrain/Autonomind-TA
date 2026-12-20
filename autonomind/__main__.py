"""Run the stage 0 OA integration check or record a stepped session."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .mcp import MCPError, MCPToolError, OAClient

REQUIRED = {"game.info", "game.status", "ui.wait", "ui.click", "ui.tree", "units.list",
            "units.types", "orders.issue", "clock.step", "map.visibility"}


def fingerprint(path: Path) -> str:
    """Hash names and contents of all data files without storing their contents."""
    result = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        relative = file.relative_to(path).as_posix().encode("utf-8")
        digest = hashlib.sha256()
        with file.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        result.update(len(relative).to_bytes(4, "big") + relative + digest.digest())
    return result.hexdigest()


def visible_controls(nodes: list[dict[str, Any]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for node in nodes:
        if node.get("visible") and node.get("name"):
            result[node["name"]] = node.get("text") or node.get("value_text") or ""
        result.update(visible_controls(node.get("children", [])))
    return result


def visible_node(nodes: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for node in nodes:
        if node.get("visible") and node.get("name") == name:
            return node
        found = visible_node(node.get("children", []), name)
        if found is not None:
            return found
    return None


async def select_skirmish_map(client: OAClient, expected_map: str) -> None:
    """Select an off-page map even when OA exposes no list scroll controls."""
    try:
        await client.tool("ui.select", {"list": "MAPNAMES", "item": expected_map})
        return
    except MCPToolError as error:
        if "the row is off the page" not in str(error) and "the row did not come onto the page" not in str(error):
            raise

    async def listing() -> dict[str, Any]:
        tree = await client.tool("ui.tree")
        node = visible_node(tree.get("roots", []), "MAPNAMES")
        if node is None or not isinstance(node.get("items"), list):
            raise MCPError("Map list is unavailable")
        return node

    node = await listing()
    items = node["items"]
    if expected_map not in items:
        raise MCPError(f"Map {expected_map!r} is not in the map list")
    target = items.index(expected_map)
    first = node.get("first_visible")
    if type(first) is not int or not 0 <= first < len(items):
        raise MCPError("Map list has no visible row")
    # Selecting a visible row focuses the list, so keyboard navigation works.
    await client.tool("ui.select", {"list": "MAPNAMES", "row": first})
    previous = None
    for _ in range(min(len(items) + 1, 512)):
        node = await listing()
        if node["items"] != items:
            raise MCPError("Map list changed during selection")
        current = node.get("selected")
        if type(current) is not int or not 0 <= current < len(items):
            raise MCPError("Map list selection is unavailable")
        if current == target:
            await client.tool("ui.select", {"list": "MAPNAMES", "item": expected_map})
            return
        if current == previous:
            raise MCPError("Map list did not move during keyboard navigation")
        previous = current
        await client.tool("ui.key", {"chord": "Down" if target > current else "Up",
                                     "repeat": min(30, abs(target - current))})
    raise MCPError("Map selection exceeded the navigation limit")


async def start_skirmish(client: OAClient, expected_map: str, *, select_map: bool = False) -> dict[str, str]:
    for name, args in [
        ("ui.wait", {"screen": "main_menu", "timeout_ms": 20000}),
        ("ui.click", {"name": "SINGLE", "expect_screen": "main_menu"}),
        ("ui.wait", {"screen": "single_player", "timeout_ms": 20000}),
        ("ui.click", {"name": "Skirmish", "expect_screen": "single_player"}),
        ("ui.wait", {"screen": "skirmish", "timeout_ms": 20000}),
    ]:
        result = await client.tool(name, args)
        if name == "ui.wait" and not result.get("ok"):
            raise MCPError(f"Screen did not appear: {args['screen']}")
    setup = {}
    for _ in range(2 if select_map else 1):
        if select_map:
            await client.tool("ui.click", {"name": "SelectMap", "expect_screen": "skirmish"})
            selected = await client.tool("ui.wait", {"screen": "map_selection", "timeout_ms": 20000})
            if not selected.get("ok"):
                raise MCPError("Map selection screen did not appear")
            await select_skirmish_map(client, expected_map)
            await client.tool("ui.click", {"name": "LOAD", "expect_screen": "map_selection"})
            returned = await client.tool("ui.wait", {"screen": "skirmish", "timeout_ms": 20000})
            if not returned.get("ok"):
                raise MCPError("Skirmish setup did not return after map selection")
        setup = visible_controls((await client.tool("ui.tree"))["roots"])
        if setup.get("MapName") == expected_map:
            break
    if setup.get("MapName") != expected_map:
        raise MCPError(f"Expected default map {expected_map!r}, got {setup.get('MapName')!r}")
    if setup.get("Player0") != "Player" or setup.get("Player1") != "Computer":
        raise MCPError("Expected a local player and a computer opponent")
    await client.tool("ui.click", {"name": "Start", "expect_screen": "skirmish"})
    ready = await client.tool("ui.wait", {"screen": "match", "timeout_ms": 20000})
    if not ready.get("ok"):
        raise MCPError("Match did not start")
    return {name: setup.get(name, "") for name in (
        "MapName", "Player0", "Player1", "Side0", "Side1", "Difficulty",
        "StartLocation", "CommanderDeath", "Mapping", "LineOfSight",
    )}


async def snapshot(client: OAClient) -> dict[str, Any]:
    status = await client.tool("game.status", {"awareness": "player"})
    units = await client.tool("units.list", {"awareness": "player"})
    if status.get("tick") != units.get("tick"):
        raise MCPError("Status and units have different ticks")
    return {"tick": status["tick"], "status": status, "units": units["units"]}


async def run(args: argparse.Namespace) -> dict[str, Any]:
    data = args.game_dir.resolve()
    async with OAClient(args.oa_bin, data, args.seed, args.timeout) as client:
        missing = REQUIRED - client.tools.keys()
        if missing:
            raise MCPError(f"OA lacks required MCP tools: {', '.join(sorted(missing))}")
        setup = await start_skirmish(client, args.expected_map)
        info = await client.tool("game.info")
        before = await snapshot(client)
        if not before["status"].get("in_match"):
            raise MCPError("No match is running")
        opponents = [p for p in before["status"]["players"] if p.get("computer")]
        if len(opponents) != 1 or opponents[0].get("economy") is not None:
            raise MCPError("Player awareness did not hide the opponent's economy")
        if any(u.get("owner") == opponents[0]["slot"] for u in before["units"]):
            raise MCPError("Expected the enemy commander to start outside sight")
        own = await client.tool("units.list", {"owner": "me", "awareness": "player"})
        commanders = [unit for unit in own["units"] if unit.get("type") in ("ARMCOM", "CORCOM")]
        if not commanders:
            raise MCPError("No local commander found")
        commander = commanders[0]
        types = await client.tool("units.types", {"type": commander["type"]})
        visibility = await client.tool("map.visibility", {"layer": "sight"})
        if not types or not visibility:
            raise MCPError("Unit type or visibility data was empty")

        # A stepped OA holds orders until a step applies them. Send both requests
        # without waiting for the order's reply, then correlate replies by ID.
        x, _, z = commander["position"]
        order_task = asyncio.create_task(client.tool("orders.issue", {
            "units": [commander["id"]], "kind": "move", "point": [x + 100, z],
        }))
        await asyncio.sleep(0)
        step_task = asyncio.create_task(client.tool("clock.step", {"ticks": args.ticks}))
        order, step = await asyncio.gather(order_task, step_task)
        after = await snapshot(client)
        if after["tick"] != before["tick"] + args.ticks or step.get("ran") != args.ticks:
            raise MCPError("Stepped clock did not advance by the requested number of ticks")
        if not (before["tick"] < order.get("applied_tick", -1) <= after["tick"]):
            raise MCPError("Order was not applied during the requested step")
        positions = [u["position"] for u in after["units"] if u.get("id") == commander["id"]]
        if len(positions) != 1 or positions[0] == commander["position"]:
            raise MCPError("Commander did not move during the check")

        observations = [before, after]
        steps = [step]
        for _ in range(args.chunks - 1):
            previous_tick = observations[-1]["tick"]
            next_step = await client.tool("clock.step", {"ticks": args.ticks})
            next_state = await snapshot(client)
            if next_step.get("ran") != args.ticks or next_state["tick"] != previous_tick + args.ticks:
                raise MCPError("Stepped clock stopped before the end of the experiment")
            steps.append(next_step)
            observations.append(next_state)

        return {
            "format": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "platform": platform.platform(),
            "server": client.server,
            "oa_executable_sha256": hashlib.sha256(args.oa_bin.read_bytes()).hexdigest(),
            "game_data_sha256": fingerprint(data),
            "seed": args.seed,
            "setup": setup,
            "match": info,
            "tools": {name: client.tools[name].get("inputSchema") for name in sorted(REQUIRED)},
            "observations": observations,
            "steps": steps,
            "check": {"commander_id": commander["id"], "start": commander["position"],
                      "end": positions[0], "requested_ticks": args.ticks,
                      "order_applied_tick": order["applied_tick"], "step": step,
                      "enemy_economy_hidden": True, "enemy_units_visible_at_start": False},
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oa-bin", type=Path, required=True, help="OA executable")
    parser.add_argument("--game-dir", type=Path, required=True, help="Installed TA data directory")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--expected-map", default="Canal Crossing",
                        help="Check the fresh skirmish's default map; does not select a map")
    parser.add_argument("--ticks", type=int, default=120, choices=range(30, 100001), metavar="30..100000")
    parser.add_argument("--chunks", type=int, default=1, choices=range(1, 101), metavar="1..100",
                        help="Number of fixed-length simulation steps to record")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--output", type=Path, help="Create a new JSON report; refuses to overwrite")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        result = asyncio.run(run(args))
        output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as file:
                file.write(output)
            print(f"Stage 0 check passed; report: {args.output}")
        else:
            print(output, end="")
        return 0
    except (MCPError, OSError, ValueError, KeyError) as error:
        print(f"Stage 0 check failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""A deterministic, player-view first battle on Canal Crossing."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from .__main__ import fingerprint, start_skirmish
from .control import StepGate
from .defense import CommanderDefense, armed_types, load_weapon_ranges, unit_ranges, point as unit_point
from .experiment import observe, read_events
from .journal import Journal, JournalError
from .llm import LLMError, apply_battle_economy_guard, battle_context, battle_plan, validate_profile
from .mcp import MCPError, MCPToolError, OAClient
from .metal import deposit_cells, extractor_point, metal_grid, metal_sites, over_deposit
from .visibility import VisibilityError, player_events
from .terrain import terrain_from_map


class BattleError(ValueError):
    pass


UNTIL_GAME_OVER_TICKS = 10_000_000


def battle_end_tick(start_tick: int, args: argparse.Namespace) -> int:
    """Horizon of the battle: ticks × chunks, or a generous safety cap in until-victory mode."""
    if getattr(args, "until_game_over", False):
        return start_tick + UNTIL_GAME_OVER_TICKS
    return start_tick + args.ticks * args.chunks


def observation_budget_ok(args: argparse.Namespace) -> bool:
    """Until-victory runs do not know the step count in advance; the safety cap bounds them."""
    if getattr(args, "until_game_over", False):
        return True
    return args.chunks * ((args.ticks + args.sample_ticks - 1) // args.sample_ticks) <= 5000


def opening_metal_sites(map_info: dict[str, Any] | None, origin: tuple[int, int],
                        width: int, height: int) -> list[dict[str, Any]]:
    bx, bz = origin
    sites = metal_sites(map_info, origin, width, height, limit=32,
                        reserved=((bx + 150, bz), (bx + 250, bz + 200), origin))
    for site in sites:
        site["point"] = extractor_point(map_info, site)
    return sites


class FirstBattlePolicy:
    """Fixed ARM air strategy; only current player-view enemies can be targeted."""

    buildings = (("ARMSOLAR", 150, 0), ("ARMMEX", 0, 160), ("ARMAP", 250, 200))
    opening_offsets = {
        "ARMSOLAR": ((150, 0), (-150, 0), (0, 150), (0, -150),
                     (150, 150), (-150, 150), (150, -150), (-150, -150),
                     (250, 0), (-250, 0), (0, 250), (0, -250)),
        "ARMAP": ((250, 200), (-250, 200), (250, -200), (-250, -200),
                  (0, 250), (250, 0), (-250, 0), (0, -250),
                  (350, 0), (-350, 0), (0, 350), (0, -350)),
    }

    def __init__(self, commander: dict[str, Any], width: int, height: int, *, coordinate_economy: bool = False,
                 metal_map: dict[str, Any] | None = None, defense_catalog: dict[str, Any] | None = None,
                 defense_enabled: bool = True, defense_ranges: dict[str, int] | None = None):
        if commander.get("type") != "ARMCOM" or not isinstance(commander.get("position"), list):
            raise BattleError("First battle requires the ARM commander")
        if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
                or len(commander["position"]) != 3
                or any(type(value) is not int for value in commander["position"])):
            raise BattleError("Invalid map dimensions or commander position")
        self.commander_id = commander["id"]
        x, _, z = commander["position"]
        if any(not (0 <= x + dx < width and 0 <= z + dz < height) for _, dx, dz in self.buildings):
            raise BattleError("Planned buildings are outside the map")
        self.origin = (x, z)
        self.metal_sites = opening_metal_sites(metal_map, self.origin, width, height)
        self.deposits = deposit_cells(metal_map)
        self.deposit_cell = metal_map.get("cell") if isinstance(metal_map, dict) else None
        self.metal_site_index = 0
        self.destination = [max(0, min(width - 1, width - x - 300)),
                            max(0, min(height - 1, height - z - 300))]
        self.index = 0
        self.pending_tick: int | None = None
        self.opening_point: list[int] | None = None
        self.opening_site_index = {"ARMSOLAR": 0, "ARMAP": 0}
        self.launched = False
        self.current_target: int | None = None
        self.last_seen_tick: int | None = None
        self.assigned_units: tuple[int, ...] = ()
        self.observed_targets: set[int] = set()
        self.attack_orders = 0
        self.combat_retry_after = 0
        self.waves_ordered = 0
        self.phase = "prepare"
        self.group_size = 3
        self.allow_risky_actions = True
        self.energy_target = 1
        self.extra_solar_pending: dict[str, Any] | None = None
        self.extra_solar_failed = False
        self.extra_solar_bad_sites: set[tuple[int, int]] = set()
        self.last_solar_count: int | None = None
        self.coordinate_economy = coordinate_economy
        self.wave_started = False
        self.width, self.height = width, height
        catalog = defense_catalog if defense_catalog is not None else {'types': [{'type': 'ARMCOM', 'weapons': ['unknown']}]}
        self.defense = CommanderDefense(width, height, armed_types(catalog),
            {u['type'].upper() for u in catalog['types'] if isinstance(u, dict) and isinstance(u.get('type'), str)
             and isinstance(u.get('weapons'), list) and all(isinstance(w, str) for w in u['weapons'])},
            unit_ranges(catalog, defense_ranges or {}))
        self.defense_enabled = defense_enabled
        self.defense_status: dict[str, Any] | None = None

    def metal_site(self) -> dict[str, Any] | None:
        if self.metal_site_index < len(self.metal_sites):
            return {**self.metal_sites[self.metal_site_index], "source": "map.info"}
        return None

    def _remember_opening_point(self, point: list[int]) -> list[int]:
        self.opening_point = point
        return point

    def retry_metal_site(self) -> bool:
        """Advance to another mapped candidate after a failed placement."""
        if self.metal_site_index + 1 < len(self.metal_sites):
            self.metal_site_index += 1
            self.pending_tick = None
            return True
        return False

    def retry_opening_site(self, typ: str) -> bool:
        if typ == "ARMMEX":
            return self.retry_metal_site()
        offsets = self.opening_offsets.get(typ, ())
        if self.opening_site_index.get(typ, len(offsets)) + 1 < len(offsets):
            self.opening_site_index[typ] += 1
            self.pending_tick = None
            return True
        return False

    def decide(self, observation: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
        tick, player = observation["tick"], observation["player"]
        units = observation["units"]
        own = [u for u in units if u.get("owner") == player]
        commander = next((u for u in own if u.get("id") == self.commander_id and u.get("type") == "ARMCOM"), None)
        if commander is None:
            self.phase = "commander_lost"
            return self.phase, None, "commander_lost"
        if self.defense_status and self.defense_status.get('state') == 'resuming':
            target = next((u for u in own if u.get('id') == self.defense_status.get('target')), None)
            if target and target.get('build') == 100:
                self.defense_status = {**self.defense_status, 'state': 'completed'}
        enemies = [u for u in units if u.get('owner') != player]
        if self.defense_enabled:
            task = None
            if self.index < len(self.buildings) and self.pending_tick is not None:
                task = {'type': self.buildings[self.index][0], 'point': self.opening_point, 'kind': 'opening'}
            elif self.extra_solar_pending:
                task = {'type': 'ARMSOLAR', 'point': self.extra_solar_pending['point'], 'kind': 'extra_solar'}
            action, state = self.defense.evaluate(tick, commander, enemies, task)
            if state != 'none':
                self.defense_status = {'state': state, 'reason': self.defense.reason,
                                       'reason_details': self.defense.reason_details,
                                       'point': self.defense.destination,
                                       'task': self.defense.interrupted}
            if state in ('retreat', 'waiting'):
                self.phase = 'commander_retreat' if state == 'retreat' else 'commander_evading'
                return self.phase, action, None
            if state == 'resume':
                interrupted = self.defense.interrupted
                self.defense.interrupted = None
                if interrupted:
                    location = interrupted.get('point')
                    frames = [u for u in own if u.get('type') == interrupted['type'] and u.get('build') != 100
                              and unit_point(u) is not None and isinstance(location, list)
                              and (unit_point(u)[0] - location[0]) ** 2 + (unit_point(u)[1] - location[1]) ** 2 <= 128 ** 2]
                    if interrupted['kind'] == 'opening':
                        self.pending_tick = tick if frames else None
                    else:
                        if frames and self.extra_solar_pending:
                            self.extra_solar_pending['tick'] = tick
                        else:
                            self.extra_solar_pending = None
                    if frames:
                        self.phase = 'resume_construction'
                        self.defense_status = {**self.defense_status, 'state': 'resuming', 'target': frames[0]['id']}
                        return self.phase, {'units': [self.commander_id], 'kind': 'repair', 'target': frames[0]['id'], 'append': False}, None
        while self.index < len(self.buildings):
            typ, dx, dz = self.buildings[self.index]
            self.phase = f"build_{typ.lower()}"
            if any(u.get("type") == typ and u.get("build") == 100 for u in own):
                self.index += 1
                self.pending_tick = None
                continue
            if self.pending_tick is None:
                self.pending_tick = tick
                if typ == "ARMMEX":
                    site = self.metal_site()
                    if site is None:
                        return self.phase, None, "construction_no_site:ARMMEX"
                    point = site["point"]
                else:
                    offsets = self.opening_offsets[typ]
                    while True:
                        dx, dz = offsets[self.opening_site_index[typ]]
                        point = [self.origin[0] + dx, self.origin[1] + dz]
                        blocked = any(u.get("id") != self.commander_id and isinstance(u.get("position"), list)
                                      and len(u["position"]) == 3
                                      and type(u["position"][0]) is int and type(u["position"][2]) is int
                                      and (u["position"][0] - point[0]) ** 2 + (u["position"][2] - point[1]) ** 2 < 128 ** 2
                                      for u in own)
                        if (32 <= point[0] < self.width - 32 and 32 <= point[1] < self.height - 32
                                and not blocked
                                and not over_deposit(self.deposits, self.deposit_cell, point)):
                            break
                        if not self.retry_opening_site(typ):
                            return self.phase, None, f"construction_no_site:{typ}"
                        self.pending_tick = tick
                return self.phase, {"units": [self.commander_id], "kind": "build", "type": typ,
                                    "point": self._remember_opening_point(point)}, None
            unfinished = any(u.get("type") == typ and u.get("build") != 100 for u in own)
            if tick - self.pending_tick >= 600 and commander.get("order") == "Standby" and not unfinished:
                if self.retry_opening_site(typ):
                    return self.phase, None, None
                return self.phase, None, f"construction_no_site:{typ}"
            if tick - self.pending_tick >= 6000:
                if not unfinished and self.retry_opening_site(typ):
                    return self.phase, None, None
                return self.phase, None, f"construction_timeout:{typ}"
            return self.phase, None, None
        # Additional economy never interrupts the opening or an existing commander order.
        solar_count = sum(u.get("type") == "ARMSOLAR" and u.get("build") == 100 for u in own)
        if self.last_solar_count is not None and solar_count < self.last_solar_count:
            self.extra_solar_bad_sites.clear()
            self.extra_solar_failed = False
        self.last_solar_count = solar_count
        if self.extra_solar_pending:
            if solar_count > self.extra_solar_pending["completed_before"]:
                self.extra_solar_pending = None
            elif (tick - self.extra_solar_pending["tick"] >= 6000 or
                  (tick - self.extra_solar_pending["tick"] >= 600
                   and commander.get("order") == "Standby"
                   and not any(u.get("type") == "ARMSOLAR" and u.get("build") != 100 for u in own))):
                self.extra_solar_bad_sites.add(tuple(self.extra_solar_pending["point"]))
                self.extra_solar_pending = None
        pos = commander.get("position")
        factory = next((u for u in own if u.get("type") == "ARMAP" and u.get("build") == 100), None)
        aircraft_in_progress = any(u.get("type") == "ARMTHUND" and type(u.get("build")) in (int, float)
                                   and u["build"] < 100 for u in own)
        factory_busy = factory is not None and factory.get("order") == "BuildingBuild"
        energy = observation.get("economy", {}).get("energy", {})
        amount, storage = energy.get("amount"), energy.get("storage")
        critical_energy = (type(amount) in (int, float) and type(storage) in (int, float)
                           and storage > 0 and amount / storage <= 0.1)
        nearby_enemy = (isinstance(pos, list) and len(pos) == 3 and any(
            u.get("owner") != player and (not self.defense_enabled or self.defense.is_threat(u)) and isinstance(u.get("position"), list) and len(u["position"]) == 3
            and all(type(v) is int for v in (pos[0], pos[2], u["position"][0], u["position"][2]))
            and (u["position"][0] - pos[0]) ** 2 + (u["position"][2] - pos[2]) ** 2 <= 600 ** 2
            for u in units))
        if (factory is None and commander.get("order") == "Standby" and not nearby_enemy
                and not self.extra_solar_pending
                and not any(u.get("type") == "ARMSOLAR" and u.get("build") != 100 for u in own)):
            # Reuse the bounded opening placement logic without interrupting an active build.
            self.index = 2
            self.pending_tick = None
            self.opening_site_index["ARMAP"] = 0
            return self.decide(observation)
        if (self.energy_target > solar_count and not self.extra_solar_pending and not self.extra_solar_failed
                and commander.get("order") == "Standby" and not nearby_enemy
                and not any(u.get("type") == "ARMSOLAR" and u.get("build") != 100 for u in own)
                and (not self.coordinate_economy or critical_energy
                     or not (aircraft_in_progress or factory_busy))):
            for dx, dz in ((-200, 0), (0, -200), (350, -200), (-200, 350), (500, 0), (0, 500)):
                x, z = self.origin[0] + dx, self.origin[1] + dz
                if (not (32 <= x < self.width - 32 and 32 <= z < self.height - 32)
                        or (x, z) in self.extra_solar_bad_sites
                        or over_deposit(self.deposits, self.deposit_cell, [x, z])):
                    continue
                occupied = any(isinstance(u.get("position"), list) and len(u["position"]) == 3
                               and type(u["position"][0]) is int and type(u["position"][2]) is int
                               and (u["position"][0] - x) ** 2 + (u["position"][2] - z) ** 2 < 160 ** 2
                               for u in own if u.get("id") != self.commander_id)
                if not occupied:
                    self.extra_solar_pending = {"tick": tick, "completed_before": solar_count, "point": [x, z]}
                    return "build_extra_solar", {"units": [self.commander_id], "kind": "build",
                                                  "type": "ARMSOLAR", "point": [x, z]}, None
            self.extra_solar_failed = True
        aircraft = sorted((u for u in own if u.get("type") == "ARMTHUND" and u.get("build") == 100),
                          key=lambda u: u["id"])
        if self.coordinate_economy and self.launched and not aircraft:
            if factory is None:
                self.phase = "wait_for_factory_rebuild"
                return self.phase, None, None
            self.launched = False
            self.pending_tick = None
            self.wave_started = False
            self.current_target = None
            self.last_seen_tick = None
            self.assigned_units = ()
        if not self.launched:
            self.phase = "produce_aircraft"
            if len(aircraft) < self.group_size:
                if self.coordinate_economy:
                    if factory is None:
                        self.phase = "wait_for_factory_rebuild"
                        return self.phase, None, None
                    if self.extra_solar_pending:
                        self.pending_tick = None
                        self.phase = "wait_for_energy_construction"
                        return self.phase, None, None
                    if aircraft_in_progress or factory_busy:
                        if self.pending_tick is None:
                            self.pending_tick = tick
                        elif tick - self.pending_tick >= 18000:
                            return self.phase, None, "production_timeout"
                        return self.phase, None, None
                    if factory.get("order") != "Standby":
                        return self.phase, None, None
                    self.pending_tick = tick
                    if not self.wave_started:
                        self.waves_ordered += 1
                        self.wave_started = True
                    return self.phase, {"units": [factory["id"]], "kind": "factory",
                                        "type": "ARMTHUND", "count": 1}, None
                if self.pending_tick is None:
                    factory = next((u for u in own if u.get("type") == "ARMAP" and u.get("build") == 100), None)
                    if factory is None:
                        self.phase = "wait_for_factory_rebuild"
                        return self.phase, None, None
                    self.pending_tick = tick
                    self.waves_ordered += 1
                    return self.phase, {"units": [factory["id"]], "kind": "factory",
                                    "type": "ARMTHUND", "count": self.group_size}, None
                if tick - self.pending_tick >= 18000:
                    return self.phase, None, "production_timeout"
                return self.phase, None, None
            self.launched = True
            self.pending_tick = None
        if not aircraft:
            factory = next((u for u in own if u.get("type") == "ARMAP" and u.get("build") == 100), None)
            if factory is None:
                self.phase = "wait_for_factory_rebuild"
                return self.phase, None, None
            self.phase = "produce_aircraft"
            self.launched = False
            self.pending_tick = tick
            self.current_target = None
            self.last_seen_tick = None
            self.assigned_units = ()
            self.waves_ordered += 1
            return self.phase, {"units": [factory["id"]], "kind": "factory",
                                "type": "ARMTHUND", "count": self.group_size}, None
        unit_ids = tuple(u["id"] for u in aircraft[:64])
        enemies = [u for u in units if u.get("owner") != player and type(u.get("id")) is int
                   and type(u.get("health")) is int and u["health"] > 0]
        self.observed_targets.update(u["id"] for u in enemies)
        if tick < self.combat_retry_after:
            self.phase = "wait_for_combat_retry"
            return self.phase, None, None
        if self.current_target is not None:
            if any(unit["id"] == self.current_target for unit in enemies):
                self.last_seen_tick = tick
                self.phase = "engage"
                return self.phase, None, None
            if self.last_seen_tick is not None and tick - self.last_seen_tick < 1800:
                self.phase = "engage_last_order"
                return self.phase, None, None
            self.current_target = None
            self.assigned_units = ()
        if enemies and self.allow_risky_actions:
            target = min(enemies, key=lambda u: (0 if u.get("type") == "CORCOM" else 1, u["id"]))
            self.phase = "engage"
            self.current_target = target["id"]
            self.assigned_units = unit_ids
            self.last_seen_tick = tick
            self.attack_orders += 1
            return self.phase, {"units": list(unit_ids), "kind": "attack", "target": target["id"]}, None
        self.phase = "scout"
        if not self.allow_risky_actions:
            return self.phase, None, None
        if unit_ids != self.assigned_units:
            self.assigned_units = unit_ids
            return self.phase, {"units": list(unit_ids), "kind": "move", "point": self.destination}, None
        return self.phase, None, None


def verify_catalog(commander: dict[str, Any], factory: dict[str, Any]) -> None:
    commander_types = commander.get("types")
    factory_types = factory.get("types")
    if not isinstance(commander_types, list) or not isinstance(factory_types, list):
        raise BattleError("Unit catalogue is missing")
    armcom = next((unit for unit in commander_types if unit.get("type") == "ARMCOM"), None)
    armap = next((unit for unit in factory_types if unit.get("type") == "ARMAP"), None)
    if (armcom is None or armap is None or
            not {"ARMSOLAR", "ARMMEX", "ARMAP"}.issubset(set(armcom.get("builds", []))) or
            "ARMTHUND" not in armap.get("builds", [])):
        raise BattleError("Required build options are unavailable in this game content")


def step_reports_game_over(step: dict[str, Any]) -> bool:
    events = step.get("events")
    return isinstance(events, list) and any(
        event == "game_over" or (isinstance(event, dict) and
        (event.get("event") == "game_over" or event.get("kind") == "game_over"))
        for event in events
    )


async def advance_clock(client: OAClient, start_tick: int, ticks: int, smooth: bool) -> dict[str, Any]:
    """Advance in small, paced chunks for viewing while preserving observation intervals."""
    if not smooth:
        return await client.tool('clock.step', {'ticks': ticks})
    total, events = 0, []
    while total < ticks:
        before = time.monotonic()
        count = min(3, ticks - total)
        result = await client.tool('clock.step', {'ticks': count})
        ran, tick = result.get('ran'), result.get('tick')
        if type(ran) is not int or type(tick) is not int or not 0 <= ran <= count or tick != start_tick + total + ran:
            raise MCPError('Invalid clock step result')
        if isinstance(result.get('events'), list):
            events.extend(result['events'])
        total += ran
        if step_reports_game_over(result):
            break
        if ran != count:
            raise MCPError('Clock stopped before the end of the requested step')
        await asyncio.sleep(max(0, count / 30 - (time.monotonic() - before)))
    return {'ran': total, 'tick': start_tick + total, 'events': events}


async def terminal_match_result(client: OAClient, cursor: int, player: int) -> tuple[int, list[dict[str, Any]], dict[str, Any] | None]:
    """Read the final result event, which remains available after OA tears down the match."""
    response = await client.tool("events.read", {"after": cursor})
    oldest, newest, events = response.get("oldest"), response.get("next"), response.get("events")
    if (type(oldest) is not int or type(newest) is not int or not isinstance(events, list)
            or newest < cursor or (newest > cursor and oldest > cursor + 1)):
        raise MCPError("OA event buffer lost terminal events")
    sequence = [event.get("seq") if isinstance(event, dict) else None for event in events]
    if sequence != list(range(cursor + 1, newest + 1)):
        raise MCPError("OA event buffer returned an incomplete terminal event sequence")
    ended = next((event for event in reversed(events)
                  if event.get("event") == "match" and event.get("change") == "ended"), None)
    if ended is None:
        return newest, player_events(events, player), None
    results = ended.get("results")
    local_result = next((result for result in results if isinstance(result, dict)
                         and result.get("slot") == player), None) if isinstance(results, list) else None
    outcome = local_result.get("outcome") if local_result else None
    if outcome not in ("won", "lost", "draw"):
        outcome = None
    winner = ended.get("winner") if isinstance(ended.get("winner"), str) else None
    return newest, player_events(events, player), {"winner": winner, "player_outcome": outcome}


async def execute(args: argparse.Namespace) -> None:
    journal = Journal(args.output)
    gate: StepGate | None = None
    try:
        profile = validate_profile(json.loads(args.llm_profile.read_text(encoding="utf-8"))) if args.llm_profile else None
        if args.control_prefix is not None:
            gate = StepGate(args.control_prefix)
        if not observation_budget_ok(args):
            raise BattleError("Scenario exceeds the limit of 5000 observation steps")
        expected_map = args.map_name or args.expected_map
        config = {"format": 4, "scenario": "llm-air-battle" if profile else "first-battle", "seed": args.seed,
                  "expected_map": expected_map, "ticks": args.ticks, "chunks": args.chunks,
                  "sample_ticks": args.sample_ticks,
                  "knowledge_mode": args.knowledge_mode if profile else None,
                  "oa_sha256": hashlib.sha256(args.oa_bin.read_bytes()).hexdigest(),
                  "game_data_sha256": fingerprint(args.game_dir.resolve())}
        config['smooth_playback'] = getattr(args, 'smooth_playback', False)
        if getattr(args, "until_game_over", False):
            config["until_game_over"] = True
        ranges_requested = getattr(args, 'experimental_defense_ranges', False)
        ranges = load_weapon_ranges(config['game_data_sha256'], config['oa_sha256']) if ranges_requested else {}
        config['defense_ranges'] = 'active' if ranges else ('unavailable' if ranges_requested else 'off')
        if profile:
            config["llm"] = profile
        journal.append("run_started", config)
        async with OAClient(args.oa_bin, args.game_dir, args.seed, args.timeout) as client:
            required = {"game.status", "units.list", "units.types", "map.info", "map.visibility",
                        "map.radar", "events.read", "orders.issue", "clock.step", "ui.wait", "ui.click", "ui.tree"}
            missing = required - client.tools.keys()
            if missing:
                raise MCPError(f"OA lacks required MCP tools: {', '.join(sorted(missing))}")
            setup = await start_skirmish(client, expected_map, select_map=bool(args.map_name))
            if setup.get("MapName") != expected_map or setup.get("Side0") != "Arm" or setup.get("StartLocation") != "Fixed":
                raise BattleError("Air battle requires the requested map, ARM and fixed start")
            commander_catalog = await client.tool("units.types", {"type": "ARMCOM"})
            factory_catalog = await client.tool("units.types", {"type": "ARMAP"})
            defense_catalog = await client.tool("units.types")
            verify_catalog(commander_catalog, factory_catalog)
            build_options = {typ: next(unit["builds"] for unit in catalog["types"]
                                       if unit.get("type") == typ)
                             for typ, catalog in (("ARMCOM", commander_catalog), ("ARMAP", factory_catalog))}
            map_info = await client.tool("map.info", {"cell": 64})
            metal_map = await metal_grid(client, map_info)
            journal.append("match_started", {"setup": setup, "server": client.server,
                                             "map": {"width": map_info.get("width"), "height": map_info.get("height")},
                                             "terrain": terrain_from_map(map_info)})
            observation = await observe(client)
            player = observation["player"]
            commanders = [u for u in observation["units"] if u.get("owner") == player and u.get("type") == "ARMCOM"]
            if len(commanders) != 1:
                raise BattleError("Expected one local ARM commander")
            policy = FirstBattlePolicy(commanders[0], map_info.get("width"), map_info.get("height"),
                                       coordinate_economy=bool(profile), metal_map=metal_map,
                                       defense_catalog=defense_catalog,
                                       defense_ranges=ranges)
            cursor, events, _ = await read_events(client, 0, player)
            journal.append("observation", observation)
            for event in events:
                journal.append("event", event)
            end_tick = battle_end_tick(observation["tick"], args)
            previous_phase = None
            next_plan_tick = observation["tick"]
            plan_valid_until = -1
            reason = "tick_limit"
            final_tick = observation["tick"]
            final_outcome = None
            previous_llm_observation = None
            last_applied_order = None
            previous_economy_task = None
            previous_defense_status = None
            commander_lost_deadline: int | None = None
            while observation["tick"] < end_tick:
                if observation["game"].get("game_over"):
                    reason = "game_over"
                    final_outcome = observation["game"].get("outcome")
                    break
                manual = await gate.checkpoint(observation["tick"]) if gate else False
                if args.pace_ms and not manual:
                    await asyncio.sleep(args.pace_ms / 1000)
                    if gate:
                        await gate.checkpoint(observation["tick"])
                if profile and commander_lost_deadline is None and observation["tick"] >= next_plan_tick:
                    next_plan_tick = observation["tick"] + profile["interval_ticks"]
                    state = battle_context(observation, policy, build_options,
                                           previous_llm_observation, last_applied_order,
                                           knowledge_enabled=args.knowledge_mode == "on")
                    previous_llm_observation = observation
                    journal.append("llm_context", state)
                    try:
                        proposed, metrics = battle_plan(profile, state)
                        applied, safety_override = apply_battle_economy_guard(proposed, state)
                        policy.group_size = applied["attack_group"]
                        policy.allow_risky_actions = applied["risk"]
                        policy.energy_target = applied["energy_target"]
                        plan_valid_until = observation["tick"] + profile["valid_ticks"]
                        decision = {"tick": observation["tick"], "status": "accepted", "plan": applied,
                                    "valid_until": plan_valid_until, "metrics": metrics}
                        if safety_override:
                            decision["proposed_plan"] = proposed
                            decision["safety_override"] = safety_override
                        journal.append("llm_decision", decision)
                    except LLMError as error:
                        status = "retained" if observation["tick"] < plan_valid_until else "fallback"
                        if status == "fallback":
                            policy.group_size = 3
                            policy.allow_risky_actions = True
                            policy.energy_target = 1
                        journal.append("llm_decision", {"tick": observation["tick"], "status": status,
                                     "error": str(error), "valid_until": plan_valid_until})
                        if status == "fallback":
                            plan_valid_until = -1
                if profile and plan_valid_until >= 0 and observation["tick"] >= plan_valid_until:
                    policy.group_size = 3
                    policy.allow_risky_actions = True
                    policy.energy_target = 1
                    plan_valid_until = -1
                    journal.append("llm_decision", {"tick": observation["tick"], "status": "fallback",
                                 "error": "plan_expired"})
                phase, command, terminal = policy.decide(observation)
                if policy.defense_status != previous_defense_status:
                    journal.append('defense', {'tick': observation['tick'], **policy.defense_status})
                    previous_defense_status = policy.defense_status.copy()
                if terminal == "commander_lost":
                    # OA may finish the match several ticks after the destruction event.
                    # Wait without issuing orders; never infer a winner from the loss alone.
                    if commander_lost_deadline is None:
                        commander_lost_deadline = min(end_tick, observation["tick"] + 600)
                    if observation["tick"] < commander_lost_deadline:
                        terminal = None
                solar_count = sum(u.get("owner") == player and u.get("type") == "ARMSOLAR"
                                  and u.get("build") == 100 for u in observation["units"])
                economy_task = (policy.energy_target, bool(policy.extra_solar_pending),
                                policy.extra_solar_failed, solar_count)
                if profile and economy_task != previous_economy_task:
                    journal.append("economy_task", {"tick": observation["tick"],
                                   "energy_target": policy.energy_target,
                                   "completed": solar_count,
                                   "status": "failed" if policy.extra_solar_failed else
                                             "building" if policy.extra_solar_pending else
                                             "achieved" if solar_count >= policy.energy_target else "waiting"})
                    previous_economy_task = economy_task
                if phase != previous_phase or command is not None:
                    journal.append("battle_decision", {"tick": observation["tick"], "phase": phase,
                                                       "action": command.get("kind") if command else None,
                                                       "waves_ordered": policy.waves_ordered,
                                                       "attack_orders": policy.attack_orders})
                    previous_phase = phase
                if terminal:
                    reason = terminal
                    break
                step_ticks = min(args.sample_ticks, end_tick - observation["tick"])
                if commander_lost_deadline is not None:
                    step_ticks = min(step_ticks, commander_lost_deadline - observation["tick"])
                if command is not None:
                    if phase == "build_armmex":
                        journal.append("metal_site", {"tick": observation["tick"], **policy.metal_site()})
                    journal.append("order_intent", {"tick": observation["tick"], "arguments": command})
                journal.append("step_intent", {"from_tick": observation["tick"], "ticks": step_ticks})
                if command is not None:
                    order_task = asyncio.create_task(client.tool("orders.issue", command))
                    await asyncio.sleep(0)
                    step_task = asyncio.create_task(advance_clock(client, observation['tick'], step_ticks, config['smooth_playback']))
                    order, step = await asyncio.gather(order_task, step_task, return_exceptions=True)
                    if isinstance(step, BaseException):
                        raise step
                    if isinstance(order, MCPToolError) and phase in ('commander_retreat', 'resume_construction'):
                        journal.append('order_rejected', {'tick': observation['tick'], 'error': str(order), 'phase': phase})
                        policy.defense_status = {**policy.defense_status, 'state': 'order_refused'}
                        journal.append('defense', {'tick': observation['tick'], **policy.defense_status})
                        previous_defense_status = policy.defense_status.copy()
                    elif isinstance(order, MCPToolError) and phase == "build_extra_solar":
                        policy.extra_solar_bad_sites.add(tuple(policy.extra_solar_pending["point"]))
                        policy.extra_solar_pending = None
                        journal.append("order_rejected", {"tick": observation["tick"], "error": str(order)})
                    elif (isinstance(order, MCPToolError) and phase in ("build_armsolar", "build_armmex", "build_armap")
                          and policy.retry_opening_site(phase.removeprefix("build_").upper())):
                        journal.append("order_rejected", {"tick": observation["tick"], "error": str(order),
                                                          "phase": phase})
                    elif (isinstance(order, MCPToolError) and command["kind"] in ("attack", "move")
                          and "the order was refused" in str(order)):
                        if command["kind"] == "attack":
                            policy.attack_orders -= 1
                        policy.current_target = None
                        policy.last_seen_tick = None
                        policy.assigned_units = ()
                        policy.combat_retry_after = observation["tick"] + 600
                        journal.append("order_rejected", {"tick": observation["tick"], "error": str(order),
                                                          "phase": phase})
                    elif isinstance(order, BaseException):
                        raise order
                    else:
                        if not (observation["tick"] < order.get("applied_tick", -1) <= observation["tick"] + step_ticks):
                            raise MCPError("Order was not applied during the requested step")
                        journal.append("order_result", {"applied_tick": order["applied_tick"]})
                        last_applied_order = {"kind": command["kind"], "applied_tick": order["applied_tick"]}
                        if "type" in command:
                            last_applied_order["type"] = command["type"]
                else:
                    step = await advance_clock(client, observation['tick'], step_ticks, config['smooth_playback'])
                ran, tick = step.get("ran"), step.get("tick")
                if type(ran) is not int or type(tick) is not int or not 0 <= ran <= step_ticks or tick != observation["tick"] + ran:
                    raise MCPError("Invalid clock step result")
                journal.append("step_result", {"tick": tick, "ran": ran})
                final_tick = tick
                if step_reports_game_over(step):
                    # The match status and units are gone after game_over, but OA keeps
                    # the public match-ended result in its event buffer.
                    try:
                        cursor, final_events, result = await terminal_match_result(client, cursor, player)
                        for event in final_events:
                            journal.append("event", event)
                        if result is not None:
                            final_outcome = result["player_outcome"]
                            journal.append("match_result", result)
                    except MCPError as error:
                        journal.append("match_result_unavailable", {"error": str(error)})
                    journal.append("terminal_event", {"tick": tick, "event": "game_over",
                                                        "outcome": final_outcome})
                    reason = "game_over"
                    break
                observation = await observe(client)
                if observation["tick"] != tick:
                    raise MCPError("Observation does not match the step tick")
                cursor, events, _ = await read_events(client, cursor, player)
                for event in events:
                    journal.append("event", event)
                journal.append("observation", observation)
                if observation["game"].get("game_over"):
                    reason = "game_over"
                    final_outcome = observation["game"].get("outcome")
                    break
                if ran != step_ticks:
                    raise MCPError("Clock stopped before the end of the requested step")
            if reason == "tick_limit" and commander_lost_deadline is not None:
                reason = "commander_lost"
            journal.append("run_finished", {"tick": final_tick,
                                            "reason": reason, "outcome": final_outcome,
                                            "phase": policy.phase, "observed_targets": len(policy.observed_targets),
                                            "attack_orders": policy.attack_orders,
                                            "waves_ordered": policy.waves_ordered})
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
    parser.add_argument("--oa-bin", type=Path, required=True)
    parser.add_argument("--game-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--expected-map", default="Canal Crossing")
    parser.add_argument("--map", dest="map_name", help="Select a map from OA's skirmish map list")
    parser.add_argument("--ticks", type=int, default=240, choices=range(30, 100001), metavar="30..100000")
    parser.add_argument("--chunks", type=int, default=100, choices=range(1, 101), metavar="1..100")
    parser.add_argument("--until-game-over", action="store_true",
                        help="Ignore the tick limit and run until OA decides the match (annihilation or commander death)")
    parser.add_argument("--sample-ticks", type=int, default=120, choices=range(1, 100001), metavar="1..100000")
    parser.add_argument("--pace-ms", type=int, default=0, choices=range(0, 10001), metavar="0..10000")
    parser.add_argument("--smooth-playback", action="store_true", help="Pace battle at approximately 30 game ticks per second")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--control-prefix", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--llm-profile", type=Path)
    parser.add_argument("--experimental-defense-ranges", action="store_true",
                        help="Experiment with content-specific weapon ranges for commander defense")
    parser.add_argument("--knowledge-mode", choices=("on", "off"), default="on",
                        help="Include the curated Core Prime mechanics in llm-air-battle prompts")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        asyncio.run(execute(args))
        print(f"battle: OK; journal: {args.output}")
        return 0
    except (MCPError, VisibilityError, JournalError, BattleError, OSError, ValueError, KeyError) as error:
        print(f"battle: failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

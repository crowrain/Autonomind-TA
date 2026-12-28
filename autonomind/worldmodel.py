"""Migration stage 2: the pure world-model reducer (shadow mode).

The reducer builds an immutable ``WorldSnapshot`` (a plain JSON-serialisable
dict) from the previous snapshot, the allowed player-view observation, events
and queues.  It issues no orders: v1 commands stay untouched (migration plan,
stage 2 — «считать параллельно с v1 без выдачи приказов»).

Visibility semantics (architecture.md, «Модель мира и память»):

- A unit disappearing from view does not confirm destruction: enemy units
  become ``stale`` and age out of the active set, but are archived as
  ``expired``, never as destroyed.
- Radar contacts reveal position only, never a unit type, and carry a lower
  confidence than direct sight.
- OA reuses unit ids after death: every id carries a generation.  On reuse
  (type change, or reappearance after a confirmed death) the generation is
  incremented and the previous history is archived, never mixed.
- While the game is paused, memory does not age: aging uses active ticks
  (ticks elapsed while the match was not paused).
- Unknown values stay unknown: an own unit missing from an observation
  without a destruction event is ``unknown``, not ``lost``.
- Damage without a visible source raises the danger of the sector and allows
  guard/recon proposals downstream; it is never explained by an invented
  enemy.

The reducer is deterministic: the same observation/event sequence always
produces identical snapshots (repeat reads give equal snapshots, a stage-2
acceptance criterion).
"""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Any

WORLD_MODEL_VERSION = 2

#: Sectors form a 3x3 grid over the map extent; zone ids are issued to the
#: planner by the context layer and must match these names.
SECTORS_PER_AXIS = 3
ZONE_NAMES = {
    (0, 0): "nw", (1, 0): "n", (2, 0): "ne",
    (0, 1): "w", (1, 1): "center", (2, 1): "e",
    (0, 2): "sw", (1, 2): "s", (2, 2): "se",
}
ZONE_BY_SECTOR = {f"{sx}{sz}": name for (sx, sz), name in ZONE_NAMES.items()}

#: Default map extent (world units) when no sight grid is available.
DEFAULT_EXTENT = 4096.0
#: Threat decay window in active ticks (about 2 minutes at 30 tps).
THREAT_DECAY_TICKS = 3600
#: An enemy unseen for this many active ticks leaves the active set (archived
#: as expired; this is not a destruction).
ENEMY_STALE_TICKS = 7200
#: Radius (world units) inside which a visible enemy explains sector damage.
VISIBLE_EXPLAIN_RADIUS = 900.0

THREAT_WEIGHT_SIGHT = 12.0
THREAT_WEIGHT_RADAR = 4.0
THREAT_WEIGHT_DAMAGE_UNKNOWN = 8.0
THREAT_WEIGHT_DAMAGE_VISIBLE = 4.0


class WorldModelError(ValueError):
    """The observation cannot be reduced to a world snapshot."""


# --------------------------------------------------------------------- catalogue
#
# Type classification comes from the game catalogue, not from name suffixes.
# The OA catalogue records carry ``speed`` (0 for structures) and ``builds``
# (the types a unit can construct).  A constructor is a unit whose ``builds``
# contain at least one structure: this identifies the commander and the
# construction K-bots exactly, and excludes combat K-bots whose names merely
# end in "CK" (ARMROCK "Rocket Kbot" has an empty ``builds`` list and cannot
# build anything) as well as factories (they build units, not structures).
# Suffix heuristics miss real constructors too (ARMACK, ARMCA, the T2
# air constructors), so the catalogue is the only reliable source.

def _catalogue_records(catalog: Any) -> dict[str, Any] | None:
    """Flat {TYPE: record} view of a catalogue, or None when unusable.

    Accepts both the flat mapping the v2 modules use and OA's raw
    ``{"types": [records]}`` format (the engine normalises anyway; this keeps
    the helpers safe against a raw catalogue).
    """
    if not isinstance(catalog, dict) or not catalog:
        return None
    types = catalog.get("types")
    if isinstance(types, list):
        flat: dict[str, Any] = {}
        for record in types:
            if isinstance(record, dict) and isinstance(record.get("type"), str):
                flat[record["type"].upper()] = record
        return flat or None
    return catalog


def is_structure_type(catalog: Any, typ: str) -> bool:
    """True when the catalogue lists ``typ`` as a structure (speed 0)."""
    records = _catalogue_records(catalog)
    if records is None:
        return False
    record = records.get(str(typ).upper())
    return isinstance(record, dict) and record.get("speed") == 0


def is_constructor_type(catalog: Any, typ: str) -> bool:
    """True when the catalogue lists ``typ`` as able to build structures."""
    records = _catalogue_records(catalog)
    if records is None:
        return False
    record = records.get(str(typ).upper())
    if not isinstance(record, dict):
        return False
    builds = record.get("builds")
    if not isinstance(builds, list) or not builds:
        return False
    return any(is_structure_type(records, built) for built in builds
               if isinstance(built, str))


def structure_types(catalog: Any, side: str | None = None) -> set[str]:
    """Catalogue structure types (speed 0), optionally filtered by side.

    A record without a ``side`` field cannot be side-checked and is included
    (the catalogue of the installed game is the authority; an unusable
    catalogue yields the empty set, never a guess).
    """
    records = _catalogue_records(catalog)
    if records is None:
        return set()
    wanted = side.upper() if isinstance(side, str) and side else None
    out: set[str] = set()
    for typ, record in records.items():
        if not isinstance(record, dict) or record.get("speed") != 0:
            continue
        if wanted is not None:
            record_side = record.get("side")
            if isinstance(record_side, str) and record_side.upper() != wanted:
                continue
        out.add(str(typ).upper())
    return out


def constructor_types(catalog: Any) -> set[str]:
    """Catalogue types that can construct structures (commanders, K-bots)."""
    records = _catalogue_records(catalog)
    if records is None:
        return set()
    return {str(typ).upper() for typ in records if is_constructor_type(records, typ)}


def _position(unit: dict[str, Any]) -> tuple[float, float] | None:
    pos = unit.get("position")
    if isinstance(pos, list) and len(pos) >= 3 and all(type(v) in (int, float) for v in pos[:3]):
        return float(pos[0]), float(pos[2])
    return None


def extent_from_observation(observation: dict[str, Any]) -> tuple[float, float]:
    """Map extent in world units, derived from the sight grid when present."""
    sight = observation.get("sight")
    if isinstance(sight, dict):
        width, height, cell = sight.get("w"), sight.get("h"), sight.get("cell")
        if all(type(v) is int and v > 0 for v in (width, height, cell)):
            return float(width * cell), float(height * cell)
    return DEFAULT_EXTENT, DEFAULT_EXTENT


def sector_of(position: tuple[float, float], extent: tuple[float, float]) -> str:
    """Deterministic sector id ('00'..'22') for a world-space position."""
    width, height = extent
    x = min(max(position[0], 0.0), width - 1e-6) / width
    z = min(max(position[1], 0.0), height - 1e-6) / height
    sx = min(int(x * SECTORS_PER_AXIS), SECTORS_PER_AXIS - 1)
    sz = min(int(z * SECTORS_PER_AXIS), SECTORS_PER_AXIS - 1)
    return f"{sx}{sz}"


def zone_of_sector(sector: str) -> str:
    return ZONE_BY_SECTOR.get(sector, "center")


def direction_between(origin: tuple[int, int], target: tuple[int, int]) -> str:
    """Compass direction from an origin sector to a target sector."""
    dx, dz = target[0] - origin[0], target[1] - origin[1]
    if dx == 0 and dz == 0:
        return "here"
    vertical = "n" if dz < 0 else "s"
    horizontal = "w" if dx < 0 else "e"
    if dx == 0:
        return vertical
    if dz == 0:
        return horizontal
    return vertical + horizontal


def _sector_coords(sector: str) -> tuple[int, int]:
    return int(sector[0]), int(sector[1])


class WorldModel:
    """Incremental reducer: observation + events + queues -> snapshot."""

    def __init__(self, run_id: str, player: int = 0, *,
                 event_window: int = 200, damage_window: int = 20,
                 threat_decay_ticks: int = THREAT_DECAY_TICKS,
                 enemy_stale_ticks: int = ENEMY_STALE_TICKS,
                 commander_type: str = "ARMCOM",
                 catalog: dict[str, Any] | None = None):
        if not isinstance(run_id, str) or not run_id:
            raise WorldModelError("run_id is required")
        self.run_id = run_id
        self.player = player
        self.event_window = max(1, event_window)
        self.damage_window = max(1, damage_window)
        self.threat_decay_ticks = max(1, threat_decay_ticks)
        self.enemy_stale_ticks = max(1, enemy_stale_ticks)
        self.commander_type = commander_type.upper()
        # Optional flat {TYPE: record} catalogue: when present, builder and
        # combat counts are classified by the game data (builds/speed) instead
        # of the name-suffix heuristic.
        self._catalog = catalog if isinstance(catalog, dict) and catalog else None
        self._seq = 0
        self._active_tick = 0
        self._last_tick: int | None = None
        self._prev_economy: dict[str, float] | None = None
        self._prev_tick: int | None = None
        self._own: dict[int, dict[str, Any]] = {}
        self._enemies: dict[int, dict[str, Any]] = {}
        # Last generation per id, kept across deaths so an OA id reuse is
        # recognised as a new appearance (architecture: reused ids account for
        # owner and appearance generation).
        self._generation_own: dict[int, int] = {}
        self._generation_enemy: dict[int, int] = {}
        self._archive: list[dict[str, Any]] = []
        self._losses: Counter[str] = Counter()
        self._sectors: dict[str, dict[str, Any]] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=self.event_window)
        self._extent: tuple[float, float] | None = None
        self._snapshot: dict[str, Any] | None = None
        self._radar_list: list[dict[str, Any]] = []
        self._economy_delta: dict[str, float] | None = None
        self._economy_delta_seconds: float | None = None
        self._economy_current: dict[str, float] = {}
        self._damage_without_visible_source = 0
        self._first_damage_tick: int | None = None

    # ------------------------------------------------------------------ public
    @property
    def snapshot(self) -> dict[str, Any] | None:
        return self._snapshot

    def update(self, observation: dict[str, Any],
               events: list[dict[str, Any]] | None = None,
               queues: dict[int, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
        """Reduce one observation into a new snapshot and return it."""
        if not isinstance(observation, dict):
            raise WorldModelError("Observation must be a dict")
        tick = observation.get("tick")
        player = observation.get("player")
        if type(tick) is not int or type(player) is not int:
            raise WorldModelError("Observation lacks tick or player")
        if self._last_tick is not None and tick < self._last_tick:
            raise WorldModelError("Observation tick went backwards")
        units = observation.get("units")
        if not isinstance(units, list):
            raise WorldModelError("Observation has no units")
        game = observation.get("game") if isinstance(observation.get("game"), dict) else {}
        paused = game.get("paused") is True

        self._seq += 1
        if self._last_tick is not None and tick > self._last_tick and not paused:
            self._active_tick += tick - self._last_tick
        elif self._last_tick is None:
            self._active_tick = max(self._active_tick, 0)
        self._last_tick = tick
        if self._extent is None:
            self._extent = extent_from_observation(observation)
        extent = self._extent

        events = [event for event in (events or []) if isinstance(event, dict)]
        for event in events:
            self._events.append({key: event[key] for key in ("tick", "event", "unit", "owner", "order")
                                 if key in event})
        self._radar_list = [
            {"x": contact["x"], "z": contact["z"]}
            for contact in (observation.get("radar_contacts") or [])
            if isinstance(contact, dict) and type(contact.get("x")) in (int, float)
            and type(contact.get("z")) in (int, float)
        ][:64]

        self._reduce_own(units, events, tick)
        self._reduce_enemies(units, events, tick)
        self._expire_stale_enemies(tick)
        self._reduce_economy(observation, tick)
        self._reduce_sectors(events, tick)

        snapshot = self._build_snapshot(observation, game, tick, queues or {})
        self._snapshot = snapshot
        return snapshot

    # ------------------------------------------------------------------ own units
    def _reduce_own(self, units: list[dict[str, Any]], events: list[dict[str, Any]],
                    tick: int) -> None:
        seen: set[int] = set()
        destroyed_ids = {event.get("unit") for event in events
                         if event.get("event") == "unit_destroyed" and event.get("owner") == self.player}
        for unit in units:
            if unit.get("owner") != self.player:
                continue
            unit_id = unit.get("id")
            if type(unit_id) is not int:
                continue
            seen.add(unit_id)
            typ = str(unit.get("type") or "unknown").upper()
            record = self._own.get(unit_id)
            if record is None or record["type"] != typ or record["status"] == "lost":
                generation = self._generation_own.get(unit_id, 0) + 1
                self._generation_own[unit_id] = generation
                if record is not None:
                    self._archive_record(record, "reused")
                record = {"id": unit_id, "type": typ, "generation": generation,
                          "damage": []}
                self._own[unit_id] = record
            position = _position(unit)
            record.update({
                "type": typ, "health": unit.get("health"), "position": list(position) if position else None,
                "build": unit.get("build"), "order": unit.get("order"),
                "status": "active", "last_seen_tick": tick, "last_seen_active": self._active_tick,
            })
        # Own units missing from the observation: an own destruction event is
        # the only confirmation of a loss; anything else stays unknown.
        # Two-phase: collect decisions first, mutate second (a loss pops the
        # record out of the active map).
        missing_losses: list[tuple[int, dict[str, Any]]] = []
        for unit_id, record in self._own.items():
            if unit_id in seen:
                continue
            if unit_id in destroyed_ids:
                if record["status"] in ("active", "unknown"):
                    missing_losses.append((unit_id, record))
            elif record["status"] == "active":
                record["status"] = "unknown"
                record["last_seen_active"] = self._active_tick
        for unit_id, record in missing_losses:
            if self._own.get(unit_id) is record:
                self._confirm_loss(record, tick)
        for event in events:
            if (event.get("event") == "unit_destroyed" and event.get("owner") == self.player
                    and type(event.get("unit")) is int and event["unit"] in self._own):
                record = self._own[event["unit"]]
                if record["status"] in ("active", "unknown"):
                    self._confirm_loss(record, event.get("tick") if type(event.get("tick")) is int else tick)

    def _confirm_loss(self, record: dict[str, Any], tick: int) -> None:
        record["status"] = "lost"
        record["lost_tick"] = tick
        self._losses[record["type"]] += 1
        self._archive_record(record, "lost")
        self._own.pop(record["id"], None)

    def _archive_record(self, record: dict[str, Any], reason: str) -> None:
        self._archive.append({**record, "archived_at_tick": self._last_tick,
                              "archived_reason": reason})
        if len(self._archive) > 500:
            del self._archive[: len(self._archive) - 500]

    # ------------------------------------------------------------------ enemies
    def _reduce_enemies(self, units: list[dict[str, Any]], events: list[dict[str, Any]],
                        tick: int) -> None:
        seen: set[int] = set()
        for unit in units:
            if unit.get("owner") == self.player:
                continue
            unit_id = unit.get("id")
            if type(unit_id) is not int:
                continue
            seen.add(unit_id)
            typ = str(unit.get("type") or "unknown").upper()
            record = self._enemies.get(unit_id)
            if record is None or record["type"] != typ or record["status"] == "gone":
                generation = self._generation_enemy.get(unit_id, 0) + 1
                self._generation_enemy[unit_id] = generation
                if record is not None:
                    self._archive_record(record, "reused")
                record = {"id": unit_id, "type": typ, "generation": generation,
                          "damage": []}
                self._enemies[unit_id] = record
            position = _position(unit)
            record.update({
                "type": typ, "health": unit.get("health"),
                "position": list(position) if position else None,
                "status": "visible", "source": "sight",
                "last_seen_tick": tick, "last_seen_active": self._active_tick,
            })
        # A visible enemy disappearing is not a destruction: it becomes stale.
        for unit_id, record in self._enemies.items():
            if unit_id not in seen and record["status"] == "visible":
                record["status"] = "stale"
        for event in events:
            if event.get("event") != "unit_destroyed" or type(event.get("unit")) is not int:
                continue
            record = self._enemies.get(event["unit"])
            if record is not None and record["status"] in ("visible", "stale"):
                # An enemy destruction event confirms the kill. The standard
                # player-event filter drops enemy-owned events, so this
                # branch only fires when such an event is supplied anyway;
                # it never invents a destruction from mere absence.
                record["status"] = "gone"
                record["gone_tick"] = event.get("tick") if type(event.get("tick")) is int else tick
                self._archive_record(record, "destroyed")
                self._enemies.pop(event["unit"], None)

    def _expire_stale_enemies(self, tick: int) -> None:
        for unit_id, record in list(self._enemies.items()):
            if record["status"] == "stale" and \
                    self._active_tick - record.get("last_seen_active", self._active_tick) > self.enemy_stale_ticks:
                record["status"] = "gone"
                record["gone_reason"] = "expired_unseen"
                self._archive_record(record, "expired")
                self._enemies.pop(unit_id, None)

    # ------------------------------------------------------------------ economy
    def _reduce_economy(self, observation: dict[str, Any], tick: int) -> None:
        economy = observation.get("economy")
        if not isinstance(economy, dict):
            return
        current: dict[str, float] = {}
        for name in ("metal", "energy"):
            value = economy.get(name)
            if isinstance(value, dict) and type(value.get("amount")) in (int, float):
                current[name] = float(value["amount"])
        self._economy_current = current
        self._economy_delta = None
        if self._prev_economy is not None and self._prev_tick is not None and tick > self._prev_tick:
            elapsed = tick - self._prev_tick
            self._economy_delta = {
                name: round(current[name] - self._prev_economy[name], 3)
                for name in current if name in self._prev_economy
            }
            self._economy_delta_seconds = round(elapsed / 30.0, 2)
        else:
            self._economy_delta = None
        self._prev_economy = current
        self._prev_tick = tick

    # ------------------------------------------------------------------ sectors
    def _note_sector(self, sector: str, *, weight: float, source: str, confidence: float,
                     position: tuple[float, float] | None, tick: int) -> None:
        record = self._sectors.setdefault(sector, {"raw": 0.0, "sources": Counter(),
                                                   "positions": [], "last_contact_active": None,
                                                   "confidence": 0.0})
        record["raw"] = min(200.0, record["raw"] + weight)
        record["sources"][source] += 1
        record["confidence"] = max(record["confidence"], confidence)
        record["last_contact_active"] = self._active_tick
        record["last_contact_tick"] = tick
        if position is not None and len(record["positions"]) < 50:
            record["positions"].append(list(position))

    def _sector_threats(self) -> list[dict[str, Any]]:
        commander = self._commander_position()
        origin = _sector_coords(sector_of(commander, self._extent)) if commander else (1, 1)
        threats = []
        for sector, record in self._sectors.items():
            last = record.get("last_contact_active")
            if last is None:
                continue
            age = max(0, self._active_tick - last)
            factor = max(0.0, 1.0 - age / self.threat_decay_ticks)
            effective = record["raw"] * factor
            if effective <= 0.05:
                continue
            coords = _sector_coords(sector)
            distances = []
            if commander is not None:
                for position in record["positions"]:
                    distances.append(math.dist(commander, position))
            threats.append({
                "sector": sector, "zone": zone_of_sector(sector),
                "direction": direction_between(origin, coords),
                "threat": min(100, round(effective, 2)),
                # Confidence combines source reliability (sight 1.0, damage
                # 0.6-0.9, radar 0.5) with recency decay.
                "confidence": round(min(record.get("confidence", 1.0), factor), 3),
                "last_contact_tick": record.get("last_contact_tick"),
                "active_ticks_since_contact": age,
                "sources": dict(record["sources"]),
                "distance_cells": round(min(distances) / (self._extent[0] / 64.0), 1) if distances and self._extent else None,
            })
        threats.sort(key=lambda item: (-item["threat"], item["sector"]))
        return threats

    def _reduce_sectors(self, events: list[dict[str, Any]], tick: int) -> None:
        visible_enemies = [record for record in self._enemies.values()
                           if record["status"] == "visible"]
        for event in events:
            kind = event.get("event")
            if kind == "unit_damaged" and event.get("owner") == self.player:
                unit_id = event.get("unit")
                record = self._own.get(unit_id) if type(unit_id) is int else None
                position = record.get("position") if record else None
                position = tuple(position) if position else None
                explained = any(
                    position is not None and enemy.get("position")
                    and math.dist(position, enemy["position"]) <= VISIBLE_EXPLAIN_RADIUS
                    for enemy in visible_enemies)
                if position is None:
                    continue
                sector = sector_of(position, self._extent)
                if explained:
                    self._note_sector(sector, weight=THREAT_WEIGHT_DAMAGE_VISIBLE,
                                      source="damage_visible", confidence=0.9,
                                      position=position, tick=tick)
                else:
                    # Damage without a visible source: the sector becomes
                    # dangerous; no enemy is invented to explain it.
                    self._note_sector(sector, weight=THREAT_WEIGHT_DAMAGE_UNKNOWN,
                                      source="damage_unknown", confidence=0.6,
                                      position=position, tick=tick)
                    self._damage_without_visible_source += 1
                    if self._first_damage_tick is None:
                        self._first_damage_tick = tick
                if record is not None and type(record.get("health")) in (int, float):
                    history = record.setdefault("damage", [])
                    history.append({"tick": tick, "health": record["health"],
                                    "source": "visible" if explained else "unknown"})
                    if len(history) > self.damage_window:
                        del history[: len(history) - self.damage_window]
        # Direct sight of enemies is the strongest threat signal.
        for record in visible_enemies:
            position = tuple(record["position"]) if record.get("position") else None
            if position is None:
                continue
            self._note_sector(sector_of(position, self._extent),
                              weight=THREAT_WEIGHT_SIGHT, source="sight",
                              confidence=1.0, position=position, tick=tick)
        # Radar contacts: position only, never a type, lower confidence.
        for contact in self._radar_list:
            position = (float(contact["x"]), float(contact["z"]))
            self._note_sector(sector_of(position, self._extent),
                              weight=THREAT_WEIGHT_RADAR, source="radar",
                              confidence=0.5, position=position, tick=tick)

    # ------------------------------------------------------------------ snapshot
    def _commander_position(self) -> tuple[float, float] | None:
        for record in self._own.values():
            if record["type"] == self.commander_type and record["status"] == "active" \
                    and record.get("position"):
                return tuple(record["position"])
        return None

    def _commander_state(self) -> dict[str, Any] | None:
        for record in self._own.values():
            if record["type"] != self.commander_type:
                continue
            health = record.get("health")
            return {
                "id": record["id"], "type": record["type"], "generation": record["generation"],
                "health": health if type(health) in (int, float) else None,
                "position": record.get("position"),
                "status": record.get("status"),
                "last_seen_tick": record.get("last_seen_tick"),
                "damage_window": list(record.get("damage") or [])[-5:],
            }
        return None

    def _build_snapshot(self, observation: dict[str, Any], game: dict[str, Any],
                        tick: int, queues: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
        economy_out: dict[str, Any] = {}
        economy = observation.get("economy") if isinstance(observation.get("economy"), dict) else {}
        for name in ("metal", "energy"):
            value = economy.get(name)
            if not isinstance(value, dict):
                continue
            item: dict[str, Any] = {}
            for key in ("amount", "storage", "income", "expense"):
                if type(value.get(key)) in (int, float):
                    item[key] = value[key]
            delta = (self._economy_delta or {}).get(name)
            if delta is not None:
                item["delta_since_previous"] = delta
            economy_out[name] = item
        own_out = {str(unit_id): {key: record.get(key) for key in
                                  ("id", "type", "generation", "health", "position", "build",
                                   "order", "status", "last_seen_tick")}
                   for unit_id, record in sorted(self._own.items())}
        for record in own_out.values():
            record["damage_window"] = len(self._own[record["id"]].get("damage") or [])
        enemies_out = {str(unit_id): {key: record.get(key) for key in
                                      ("id", "type", "generation", "health", "position",
                                       "status", "source", "last_seen_tick")}
                       for unit_id, record in sorted(self._enemies.items())}
        radar_out = [{"x": contact.get("x"), "z": contact.get("z"), "tick": tick}
                     for contact in self._radar_list]
        queues_out: dict[str, list[dict[str, Any]]] = {}
        for unit_id, orders in sorted(queues.items()):
            # OA unit orders arrive as {"primary": [...], "secondary": [...]}.
            order_list = [order for order in
                          ((orders.get("primary") or []) + (orders.get("secondary") or []))
                          if isinstance(order, dict)] if isinstance(orders, dict) else \
                         [order for order in (orders or []) if isinstance(order, dict)]
            if not order_list:
                continue
            queues_out[str(unit_id)] = [
                {"build": str(order.get("build") or "").upper(),
                 "count": order.get("parameter_2") if type(order.get("parameter_2")) in (int, float) else 1}
                for order in order_list][:8]
        commander = self._commander_state()
        sectors_out = {}
        for sector in sorted(self._sectors):
            record = self._sectors[sector]
            last = record.get("last_contact_active")
            if last is None:
                continue
            age = max(0, self._active_tick - last)
            factor = max(0.0, 1.0 - age / self.threat_decay_ticks)
            if record["raw"] * factor <= 0.05:
                continue
            sectors_out[sector] = {"zone": zone_of_sector(sector),
                                   "threat": min(100, round(record["raw"] * factor, 2)),
                                   "sources": dict(record["sources"]),
                                   "last_contact_tick": record.get("last_contact_tick")}
        return {
            "model_version": WORLD_MODEL_VERSION,
            "run_id": self.run_id,
            "tick": tick,
            "active_tick": self._active_tick,
            "seq": self._seq,
            "player": self.player,
            "paused": game.get("paused") is True,
            "game": {key: game[key] for key in ("in_match", "paused", "speed", "unit_limit",
                                                "game_over", "outcome") if key in game},
            "economy": economy_out,
            "economy_delta_seconds": getattr(self, "_economy_delta_seconds", None),
            "commander": commander,
            "own": own_out,
            "enemies": enemies_out,
            "radar": radar_out,
            "sectors": sectors_out,
            "threats": self._sector_threats(),
            "losses": dict(sorted(self._losses.items())),
            "damage_without_visible_source": self._damage_without_visible_source,
            "first_damage_tick": self._first_damage_tick,
            "construction": self._construction_state(own_out),
            "production_queues": queues_out,
            "events_recent": list(self._events)[-50:],
        }

    @staticmethod
    def _construction_state(own_out: dict[str, dict[str, Any]]) -> dict[str, Any]:
        complete: Counter[str] = Counter()
        in_progress: list[dict[str, Any]] = []
        for record in own_out.values():
            typ = record.get("type")
            build = record.get("build")
            if not isinstance(typ, str):
                continue
            if build == 100:
                complete[typ] += 1
            elif type(build) in (int, float) and build > 0:
                in_progress.append({"type": typ, "position": record.get("position"),
                                    "progress": build})
        return {"complete": dict(sorted(complete.items())), "in_progress": in_progress}

    # ------------------------------------------------------------------ helpers
    def zone_of(self, position) -> str:
        """Zone id of a world-space (x, z) position in the context's zone space.

        Without a resolved extent (no sight grid yet) the position cannot be
        attributed to a zone: "center" is the neutral answer, never a guess
        about a distant zone.  The same mapping the sectors use, so coverage
        accounting and the context's zone view agree.
        """
        if self._extent is None or position is None:
            return "center"
        try:
            point = (float(position[0]), float(position[1]))
        except (TypeError, ValueError, IndexError, KeyError):
            return "center"
        return zone_of_sector(sector_of(point, self._extent))

    def plan_progress(self, plan: dict[str, Any]) -> list[dict[str, Any]]:
        """Progress of a plan's construction entries against this snapshot.

        Counts completed and in-progress structures per (type, zone) so a
        repeated plan never duplicates an order (architecture: «Повтор плана
        не дублирует заказ»).
        """
        result = []
        complete = Counter()
        in_progress: Counter[tuple[str, str]] = Counter()
        for record in (self._snapshot or {}).get("own", {}).values():
            typ = record.get("type")
            if not isinstance(typ, str):
                continue
            position = record.get("position")
            zone = zone_of_sector(sector_of(tuple(position), self._extent)) if position else "center"
            build = record.get("build")
            if build == 100:
                complete[(typ, zone)] += 1
            elif type(build) in (int, float) and build > 0:
                in_progress[(typ, zone)] += 1
        for entry in plan.get("construction") or []:
            typ = str(entry.get("type", "")).upper()
            zone = entry.get("zone")
            count = entry.get("count")
            have = complete.get((typ, zone), 0) + in_progress.get((typ, zone), 0)
            result.append({"type": typ, "zone": zone, "count": count,
                           "complete": complete.get((typ, zone), 0),
                           "in_progress": in_progress.get((typ, zone), 0),
                           "remaining": max(0, (count if type(count) is int else 0) - have)})
        return result

    def builders_available(self) -> int:
        """Completed constructor units currently known (commander + K-bots).

        With a catalogue, constructor status comes from the game data (a unit
        that builds structures), so combat K-bots whose names end in "CK"
        (ARMROCK) are not miscounted and advanced constructors (ARMACK, ARMCA,
        T2 air constructors) are not missed.  Without a catalogue the legacy
        name-suffix heuristic is the fallback.
        """
        count = 0
        for record in self._own.values():
            if record["status"] != "active" or record.get("build") != 100:
                continue
            typ = record["type"]
            if self._catalog is not None:
                if is_constructor_type(self._catalog, typ):
                    count += 1
            elif typ.endswith(("COM", "CK")):
                count += 1
        return count

    def ready_combat_units(self) -> int:
        """Completed non-constructor, non-structure combat units.

        With a catalogue, structures (speed 0) and constructors are excluded
        by game data; without one, only the constructor name suffix is
        excluded (structures may then be miscounted — the catalogue is the
        authority and the engine always passes it).
        """
        count = 0
        for record in self._own.values():
            if record["status"] != "active" or record.get("build") != 100:
                continue
            typ = record["type"]
            if self._catalog is not None:
                if is_constructor_type(self._catalog, typ) or is_structure_type(self._catalog, typ):
                    continue
            elif typ.endswith(("COM", "CK")):
                continue
            if record.get("position") is not None:
                count += 1
        return count

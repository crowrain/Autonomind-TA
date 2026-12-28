"""Migration stage 5: the strategic plan contract, validator, fixed plans and arbiter.

Both v2 strategies — fixed and LLM — produce one plan type (architecture:
«В v2 обе стратегии, фиксированная и LLM, формируют один тип плана»).  The
validator enforces the closed schema from docs/architecture.md: allowed
enumerations, per-group percentages summing to 100, quantity limits, and
feasibility against the world (zones, technologies, builders, production
roles).  An impossible or contradictory plan is rejected whole with a stable
reason code; the model never sets coordinates, target ids, MCP commands or
executable code.

The arbiter gives every unit one owner per step and reserves construction
budget and factory slots, so a plan cannot double-spend a builder, re-order a
construction or attack an invisible target (stage-5 acceptance criteria).
"""

from __future__ import annotations

import math
from typing import Any

from .v2context import anti_air_types
from .worldmodel import constructor_types

PLAN_SCHEMA_VERSION = 2

PHASES = frozenset({"development", "expand", "defense", "emergency_defense", "offense", "retreat"})
OBJECTIVES = frozenset({"preserve_base", "destroy_enemy_base", "map_control", "economic_superiority"})
COMMANDER_MODES = frozenset({"protected", "mobile"})
ARMY_STANCES = frozenset({"defensive", "aggressive"})
REPLAN_EVENTS = frozenset({"commander_damaged", "factory_destroyed", "enemy_withdrawal",
                           "plan_expired", "base_damaged", "army_wiped", "economy_crisis"})
PRIORITY_KEYS = ("economy", "defense", "army", "recon")
PRODUCTION_KEYS = ("anti_air", "ground_combat", "constructors")
PLAN_KEYS = frozenset({"version", "phase", "objective", "priorities", "commander",
                       "construction", "production", "army", "replan_on"})

MAX_CONSTRUCTION_ENTRIES = 8
MAX_CONSTRUCTION_COUNT = 8
MAX_REPLAN_EVENTS = 6
#: Concurrent construction tasks one builder can carry in a plan window.
CONSTRUCTION_LOAD_PER_BUILDER = 4
#: Emergency commander health threshold (fixed trigger, not model-chosen).
COMMANDER_CRITICAL_HEALTH = 1500


class PlanError(ValueError):
    """A plan violates the closed schema; ``reason`` is a stable code."""

    def __init__(self, reason: str, message: str | None = None):
        self.reason = reason
        super().__init__(message or reason)


def normalize_catalog(catalog: Any) -> dict[str, Any] | None:
    """Normalise a game catalogue to the flat {TYPE: record} form.

    OA's ``units.types`` returns ``{"types": [records]}``; the v2 modules work
    with a flat mapping.  Already-flat mappings (tests) pass through unchanged.
    """
    if not isinstance(catalog, dict):
        return None
    types = catalog.get("types")
    if isinstance(types, list):
        out: dict[str, Any] = {}
        for record in types:
            if isinstance(record, dict) and isinstance(record.get("type"), str):
                out[record["type"].upper()] = record
        return out or None
    return catalog


def _require_mapping(value: Any, keys: frozenset[str], what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PlanError(f"bad_{what}", f"{what} must be an object")
    unknown = set(value) - keys
    if unknown:
        raise PlanError(f"unknown_field:{sorted(unknown)[0]}", f"{what} has unknown fields")
    missing = keys - set(value)
    if missing:
        raise PlanError(f"missing_field:{sorted(missing)[0]}", f"{what} lacks fields")
    return value


def _percent_group(value: Any, keys: tuple[str, ...], what: str) -> dict[str, int]:
    group = _require_mapping(value, frozenset(keys), what)
    for key in keys:
        item = group[key]
        if type(item) is not int or not 0 <= item <= 100:
            raise PlanError(f"bad_{what}_value", f"{what}.{key} must be an integer 0..100")
    if sum(group[key] for key in keys) != 100:
        raise PlanError(f"{what}_not_sum_100", f"{what} percentages must sum to 100")
    return {key: group[key] for key in keys}


def validate_plan(raw: Any, *, catalog: dict[str, Any] | None = None,
                  zones: Any = None, builders_available: int | None = None,
                  ready_combat: int | None = None,
                  side: str | None = None) -> dict[str, Any]:
    """Validate one raw plan against the closed schema and the world.

    ``side`` (e.g. "ARM") restricts construction types to the player's side
    when catalogue records carry a ``side`` field: the other side's units are
    not buildable by this player, so such a plan is infeasible and is
    rejected whole (``wrong_side_type:<type>``).  Records without a ``side``
    field cannot be side-checked and pass this check.

    Returns a normalised plan (canonical key order, upper-cased types).
    Raises :class:`PlanError` with a stable reason code on any violation.
    """
    if not isinstance(raw, dict):
        raise PlanError("not_an_object", "Plan must be a JSON object")
    plan = _require_mapping(raw, PLAN_KEYS, "plan")
    if plan["version"] != PLAN_SCHEMA_VERSION or type(plan["version"]) is not int:
        raise PlanError("bad_version", f"Plan version must be {PLAN_SCHEMA_VERSION}")
    if plan["phase"] not in PHASES:
        raise PlanError("bad_phase", f"Unknown phase {plan['phase']!r}")
    if plan["objective"] not in OBJECTIVES:
        raise PlanError("bad_objective", f"Unknown objective {plan['objective']!r}")
    priorities = _percent_group(plan["priorities"], PRIORITY_KEYS, "priorities")

    commander = _require_mapping(plan["commander"], frozenset({"mode", "allow_expansion"}), "commander")
    if commander["mode"] not in COMMANDER_MODES:
        raise PlanError("bad_commander_mode", f"Unknown commander mode {commander['mode']!r}")
    if type(commander["allow_expansion"]) is not bool:
        raise PlanError("bad_commander", "commander.allow_expansion must be a boolean")

    construction = plan["construction"]
    if not isinstance(construction, list):
        raise PlanError("bad_construction", "construction must be a list")
    if len(construction) > MAX_CONSTRUCTION_ENTRIES:
        raise PlanError("too_many_construction_entries", "Too many construction entries")
    normalised_construction: list[dict[str, Any]] = []
    seen_entries: set[tuple[str, str]] = set()
    total_construct = 0
    zone_list = tuple(zones) if zones is not None else None
    for entry in construction:
        item = _require_mapping(entry, frozenset({"type", "zone", "count"}), "construction_entry")
        typ = item["type"]
        if not isinstance(typ, str) or not typ:
            raise PlanError("bad_construction_type", "construction type must be a string")
        typ = typ.upper()
        zone = item["zone"]
        if not isinstance(zone, str) or not zone:
            raise PlanError("bad_construction_zone", "construction zone must be a string")
        count = item["count"]
        if type(count) is not int or not 1 <= count <= MAX_CONSTRUCTION_COUNT:
            raise PlanError("construction_count_out_of_range",
                            f"construction count must be 1..{MAX_CONSTRUCTION_COUNT}")
        if zone_list is not None and zone not in zone_list:
            raise PlanError(f"unknown_zone:{zone}", f"Zone {zone!r} is not available")
        if catalog is not None and typ not in catalog:
            raise PlanError(f"unknown_unit_type:{typ}", f"Type {typ} is not in the game catalogue")
        if catalog is not None and side is not None:
            record = catalog.get(typ)
            record_side = record.get("side") if isinstance(record, dict) else None
            if isinstance(record_side, str) and record_side.upper() != side.upper():
                raise PlanError(f"wrong_side_type:{typ}",
                                f"Type {typ} belongs to the {record_side} side, not {side}")
        if (typ, zone) in seen_entries:
            raise PlanError(f"duplicate_construction:{typ}:{zone}",
                            "A repeated plan must not duplicate an order")
        seen_entries.add((typ, zone))
        total_construct += count
        normalised_construction.append({"type": typ, "zone": zone, "count": count})
    if builders_available is not None and \
            total_construct > builders_available * CONSTRUCTION_LOAD_PER_BUILDER:
        raise PlanError("insufficient_builders",
                        f"Construction load {total_construct} exceeds "
                        f"{builders_available} builder(s) x {CONSTRUCTION_LOAD_PER_BUILDER}")

    production = _percent_group(plan["production"], PRODUCTION_KEYS, "production")
    if production["constructors"] > 0 and builders_available == 0:
        raise PlanError("constructors_without_builders",
                        "No constructor exists to produce more constructors")
    if production["anti_air"] > 0 and catalog is not None and not anti_air_types(catalog):
        raise PlanError("no_anti_air_capability",
                        "The side cannot build any anti-air unit")

    army = _require_mapping(plan["army"],
                            frozenset({"stance", "reserve_percent", "allow_counterattack"}), "army")
    if army["stance"] not in ARMY_STANCES:
        raise PlanError("bad_stance", f"Unknown army stance {army['stance']!r}")
    reserve = army["reserve_percent"]
    if type(reserve) is not int or not 0 <= reserve <= 95:
        raise PlanError("reserve_out_of_range", "army.reserve_percent must be 0..95")
    if type(army["allow_counterattack"]) is not bool:
        raise PlanError("bad_counterattack", "army.allow_counterattack must be a boolean")

    replan_on = plan["replan_on"]
    if not isinstance(replan_on, list) or len(replan_on) > MAX_REPLAN_EVENTS:
        raise PlanError("bad_replan_on", f"replan_on must be a list of up to {MAX_REPLAN_EVENTS} events")
    for event in replan_on:
        if event not in REPLAN_EVENTS:
            raise PlanError(f"unknown_replan_event:{event}", f"Unknown replan event {event!r}")
    if len(set(replan_on)) != len(replan_on):
        raise PlanError("duplicate_replan_event", "replan_on contains duplicates")

    normalised = {
        "version": PLAN_SCHEMA_VERSION,
        "phase": plan["phase"],
        "objective": plan["objective"],
        "priorities": priorities,
        "commander": {"mode": commander["mode"], "allow_expansion": commander["allow_expansion"]},
        "construction": normalised_construction,
        "production": production,
        "army": {"stance": army["stance"], "reserve_percent": reserve,
                 "allow_counterattack": army["allow_counterattack"]},
        "replan_on": list(replan_on),
    }
    _check_consistency(normalised)
    return normalised


def _check_consistency(plan: dict[str, Any]) -> None:
    """Contradictory plans are rejected whole (stage-5 criterion)."""
    phase, objective = plan["phase"], plan["objective"]
    if phase in ("emergency_defense", "retreat") and plan["commander"]["mode"] != "protected":
        raise PlanError("emergency_requires_protected_commander",
                        "Emergency phases require a protected commander")
    if phase in ("emergency_defense", "retreat") and plan["army"]["stance"] != "defensive":
        raise PlanError("emergency_requires_defensive_stance",
                        "Emergency phases require a defensive stance")
    if phase in ("offense", "expand") and objective == "preserve_base":
        raise PlanError("objective_conflicts_with_phase",
                        "An offensive phase cannot keep the preserve_base objective")
    if phase == "emergency_defense" and objective != "preserve_base":
        raise PlanError("emergency_requires_preserve_base",
                        "Emergency defense must preserve the base")


def fixed_plan(style: str, snapshot: dict[str, Any] | None = None, *,
               catalog: dict[str, Any] | None = None, zones: Any = None,
               build_targets: dict[str, str] | None = None) -> dict[str, Any]:
    """Deterministic feasible plan mirroring the v1 survival strategies.

    ``build_targets`` maps v1 construction roles (metal, energy, factory,
    defense) to concrete catalogue types resolved by the executor; entries
    are emitted only for roles the executor actually resolved, so the fixed
    plan stays feasible without guessing game data.
    """
    if style not in ("defense", "offense"):
        raise PlanError("bad_style", "Fixed plans exist for defense and offense only")
    snapshot = snapshot or {}
    situation_threat = bool(snapshot.get("threats"))
    commander = snapshot.get("commander") or {}
    health = commander.get("health")
    commander_critical = type(health) in (int, float) and health <= COMMANDER_CRITICAL_HEALTH
    if style == "defense" or situation_threat or commander_critical:
        phase = "emergency_defense" if commander_critical else "defense"
        priorities = {"economy": 25, "defense": 40, "army": 25, "recon": 10}
        stance, reserve = "defensive", 60
        targets = ["defense", "metal", "energy", "factory"]
    else:
        phase = "offense"
        priorities = {"economy": 30, "defense": 15, "army": 40, "recon": 15}
        stance, reserve = "aggressive", 30
        targets = ["metal", "energy", "factory", "defense"]
    builders = _snapshot_builders(snapshot, catalog)
    construction = []
    # A plan with zero known builders cannot order any construction: the
    # entries would be deferred by the arbiter anyway, and emitting them
    # would make the fixed plan infeasible (or crash the validator).  The
    # executor keeps its own construction logic either way.
    if build_targets and builders != 0:
        for role in targets:
            typ = build_targets.get(role)
            if isinstance(typ, str) and typ:
                construction.append({"type": typ.upper(), "zone": "center", "count": 1})
    # Production shares must stay feasible for this side: a role the side
    # cannot build (no anti-air in the catalogue, no constructor in the
    # snapshot) gets zero and its share moves to ground combat.
    from .v2context import anti_air_types
    aa_available = catalog is None or bool(anti_air_types(catalog))
    constructors_possible = builders is None or builders > 0
    if style == "defense":
        production = {"anti_air": 20 if aa_available else 0,
                      "ground_combat": 60, "constructors": 20 if constructors_possible else 0}
    else:
        production = {"anti_air": 10 if aa_available else 0,
                      "ground_combat": 70, "constructors": 20 if constructors_possible else 0}
    leftover = 100 - sum(production.values())
    production["ground_combat"] += leftover
    plan = {
        "version": PLAN_SCHEMA_VERSION,
        "phase": phase,
        "objective": "preserve_base" if phase in ("defense", "emergency_defense") else "destroy_enemy_base",
        "priorities": priorities,
        "commander": {"mode": "protected", "allow_expansion": style == "offense" and not commander_critical},
        "construction": construction,
        "production": production,
        "army": {"stance": stance, "reserve_percent": reserve,
                 "allow_counterattack": stance == "aggressive"},
        "replan_on": ["commander_damaged", "factory_destroyed", "enemy_withdrawal", "plan_expired"],
    }
    return validate_plan(plan, catalog=catalog, zones=zones,
                         builders_available=builders)


def _snapshot_builders(snapshot: dict[str, Any],
                       catalog: dict[str, Any] | None = None) -> int | None:
    """Completed constructors in the snapshot, or None when unknown.

    With a catalogue, constructor status comes from the game data (a unit
    that builds structures), so combat K-bots whose names end in "CK"
    (ARMROCK) are not miscounted.  Without one, the legacy name-suffix
    heuristic applies.  An empty ``own`` map means the snapshot carries no
    own-unit data at all: the count is unknown (None), not zero.  A non-empty
    ``own`` without constructors yields a known zero — zero is a real value
    (zero construction budget), never conflated with unknown (PR #77
    semantics, extended to the fixed-plan generator).
    """
    own = snapshot.get("own") or {}
    if not own:
        return None
    if catalog:
        constructors = constructor_types(catalog)
        return sum(1 for record in own.values()
                   if record.get("status") == "active" and record.get("build") == 100
                   and str(record.get("type", "")).upper() in constructors)
    return sum(1 for record in own.values()
               if record.get("status") == "active" and record.get("build") == 100
               and str(record.get("type", "")).endswith(("COM", "CK")))


def reserve_units(ready_combat: int, reserve_percent: int) -> int:
    """Reserve rounds up from the number of ready combat units (architecture)."""
    if ready_combat <= 0:
        return 0
    return math.ceil(ready_combat * reserve_percent / 100)


def plan_to_v1_config(plan: dict[str, Any]) -> dict[str, Any]:
    """Deterministic mapping of a validated plan onto the v1 executor knobs.

    This is the compatibility bridge: the v1 executor (SurvivalPolicy) keeps
    its rules, and the plan reaches it through the four bounded knobs it
    already consumes (attack_group, factory_queue, max_builders, risk).  The
    mapping is closed and tested so a plan change produces a predictable
    executor change (stage-4 adapter boundary).
    """
    priorities = plan["priorities"]
    stance = plan["army"]["stance"]
    attack_group = 6 if stance == "defensive" else 3
    if priorities["army"] < 20:
        attack_group += 1
    elif priorities["army"] > 50:
        attack_group -= 1
    attack_group = max(2, min(8, attack_group))
    factory_queue = 3 if priorities["defense"] >= 35 else 5
    construction_load = sum(entry["count"] for entry in plan["construction"])
    max_builders = 2 if (priorities["economy"] >= 25 or construction_load >= 3) else 1
    risky = (plan["phase"] in ("offense", "expand", "development")
             and stance == "aggressive"
             and plan["objective"] != "preserve_base"
             and plan["phase"] != "emergency_defense")
    return {"attack_group": attack_group, "factory_queue": factory_queue,
            "max_builders": max_builders, "risk": risky}


class Arbiter:
    """Single-owner resource claims for one step (stage 5: no double spend).

    Every unit, builder, site and budget line has at most one owner per step.
    A preempting claim records why the previous owner lost it, so interrupted
    work is observable instead of silently dropped (architecture: «У каждого
    юнита один владелец очереди на шаг»).
    """

    def __init__(self) -> None:
        self._claims: dict[tuple[str, str], str] = {}
        self._events: list[dict[str, Any]] = []

    def claim(self, kind: str, key: str, owner: str) -> bool:
        """Claim a resource; False when another owner already holds it."""
        claim_key = (kind, key)
        if claim_key in self._claims:
            return False
        self._claims[claim_key] = owner
        return True

    def release(self, owner: str) -> list[tuple[str, str]]:
        """Release every claim of one owner; returns the released keys."""
        released = [key for key, holder in self._claims.items() if holder == owner]
        for key in released:
            del self._claims[key]
        return released

    def release_key(self, kind: str, key: str) -> None:
        self._claims.pop((kind, key), None)

    def preempt(self, kind: str, key: str, new_owner: str, reason: str) -> dict[str, Any]:
        """Take a claim over from its current owner, recording the reason."""
        previous = self._claims.get((kind, key))
        self._claims[(kind, key)] = new_owner
        event = {"kind": kind, "key": key, "previous_owner": previous,
                 "new_owner": new_owner, "reason": reason}
        self._events.append(event)
        return event

    def holder(self, kind: str, key: str) -> str | None:
        return self._claims.get((kind, key))

    def claims_of(self, owner: str) -> list[tuple[str, str]]:
        return sorted(key for key, holder in self._claims.items() if holder == owner)

    @property
    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for kind, _key in self._claims:
            by_kind[kind] = by_kind.get(kind, 0) + 1
        return {"claims": dict(sorted(by_kind.items())), "preemptions": len(self._events)}


def arbitrate_construction(plan: dict[str, Any], arbiter: Arbiter, plan_id: str,
                           builders_available: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reserve construction work for one plan; returns (accepted, deferred).

    A plan never double-spends a builder: entries beyond the available
    builder load are deferred (with a bounded wait upstream), not silently
    dropped.  Each accepted entry claims a construction slot owned by the
    plan, so a repeated plan re-uses its own claims instead of duplicating
    orders.
    """
    accepted: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    budget = (builders_available if builders_available is not None else 2) * CONSTRUCTION_LOAD_PER_BUILDER
    used = 0
    for entry in plan.get("construction") or []:
        key = f"{entry['type']}:{entry['zone']}"
        owner = f"plan:{plan_id}"
        if arbiter.holder("construction", key) == owner:
            accepted.append(entry)  # our own earlier claim: repeat, not duplicate
            continue
        if used + entry["count"] > budget:
            deferred.append({**entry, "deferred_reason": "insufficient_builder_budget"})
            continue
        if not arbiter.claim("construction", key, owner):
            holder = arbiter.holder("construction", key)
            deferred.append({**entry, "deferred_reason": f"claimed_by:{holder}"})
            continue
        used += entry["count"]
        accepted.append(entry)
    return accepted, deferred

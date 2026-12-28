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
#: Upper bound of one construction entry's ``count``.  Since the unified
#: deficit semantics (PR #84) ``count`` is the TARGET total for the type --
#: built + started + tasked + new -- so this limit bounds the target, not
#: the new work.  The new work a target implies is what the builder budget
#: constrains (``construction_new_work``); a target above the old per-entry
#: cap of 8 is legitimate when its deficit fits the budget (the fix2 control
#: series rejected 40 such plans -- targets 9..13 whose deficits fit -- only
#: because the schema still read the cap as a new-work limit).  32 is a
#: generous representation bound: the budget check, not this constant, is
#: what keeps plans feasible.
MAX_CONSTRUCTION_TARGET = 32
MAX_REPLAN_EVENTS = 6
#: Concurrent construction tasks one builder can carry in a plan window.
CONSTRUCTION_LOAD_PER_BUILDER = 4
#: Emergency commander health threshold (fixed trigger, not model-chosen).
COMMANDER_CRITICAL_HEALTH = 1500
#: Radius (squared, world units) inside which an observed frame stands at a
#: build task's site -- the same 96 px rule the v1 reconciliation uses to
#: tie a task to its structure.
_SITE_FRAME_RADIUS_SQ = 96 ** 2


class PlanError(ValueError):
    """A plan violates the closed schema; ``reason`` is a stable code."""

    def __init__(self, reason: str, message: str | None = None,
                 details: dict[str, Any] | None = None):
        self.reason = reason
        #: Structured diagnostics for the journal (e.g. the deficit detail of
        #: an insufficient_builders rejection: what was asked, what the world
        #: already covered and what was charged).  Optional and additive.
        self.details = details
        super().__init__(message or reason)


def _site_has_frame(frames: list | None, point) -> bool:
    """Whether an observed frame of the type stands at the task's site."""
    if not frames or point is None:
        return False
    reach = _SITE_FRAME_RADIUS_SQ
    for position in frames:
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            continue
        dx = float(position[0]) - float(point[0])
        # Snapshot positions are (x, z) pairs; raw OA records carry (x, y, z).
        # The last coordinate is z in both shapes.
        dz = float(position[-1]) - float(point[1])
        if dx * dx + dz * dz <= reach:
            return True
    return False


class ConstructionCoverage:
    """What the world already covers toward construction targets.

    A plan's ``count`` is the TARGET total including built, started and
    actively tasked structures (the contract since stage 5), so the budget
    question is never the target sum but the NEW work it implies: the
    deficit against what already covers the target.  This is the one
    accounting shared by the context (what the planner sees), the validator
    (feasibility), the arbiter (budget reservation) and the executor (task
    injection) -- a plan cannot pass one layer and fail another (the control
    series' ``insufficient_builders`` rejections charged the full target sum
    while the executor only ever built the deficit; a 7/5/2 plan over 6/4/1
    already covered needs 3 units of work, not 14).

    Counting rules -- one owner per unit of work:

    - a completed or in-progress structure counts once, attributed to the
      zone of its position (observability; the budget itself is type-level
      because the frozen v1 executor sites a target near the base regardless
      of the zone label -- zone fidelity is a stage-4 executor concern);
    - an active task counts only while its structure is not yet observed: a
      task whose site already holds a matching frame (the foundation, the v1
      96 px rule) is the same work as the structure, so a foundation and its
      assigned task are never counted twice;
    - a task without a site (unsited pending work) and a structure without a
      position carry no zone and cover their type at the type level.

    ``is_structure`` (catalogue-driven) keeps mobile units out of the
    structure counts; without a catalogue every started frame counts (never
    a guess about classification, just the observed fact).
    """

    def __init__(self, own_records=(), active_tasks=(), *, zone_of=None,
                 is_structure=None):
        self.by_type_zone: dict[tuple[str, str], int] = {}
        self.unsited_by_type: dict[str, int] = {}
        frames: dict[str, list] = {}
        for record in own_records:
            if not isinstance(record, dict) or record.get("status") != "active":
                continue
            build = record.get("build")
            if not (type(build) in (int, float) and build > 0):
                continue
            typ = str(record.get("type", "")).upper()
            if not typ:
                continue
            if is_structure is not None and not is_structure(typ):
                continue
            position = record.get("position")
            zone = None
            if zone_of is not None and isinstance(position, (list, tuple)) and len(position) >= 2:
                try:
                    zone = zone_of(position)
                except (TypeError, ValueError, IndexError):
                    zone = None
            if zone is None:
                self.unsited_by_type[typ] = self.unsited_by_type.get(typ, 0) + 1
            else:
                self.by_type_zone[(typ, zone)] = self.by_type_zone.get((typ, zone), 0) + 1
                frames.setdefault(typ, []).append(position)
        for task in active_tasks:
            typ = str(getattr(task, "unit_type", "") or "").upper()
            if not typ:
                continue
            point = getattr(task, "point", None)
            if point is not None and _site_has_frame(frames.get(typ), point):
                continue  # the foundation is counted; the task is the same work
            zone = None
            if zone_of is not None and isinstance(point, (list, tuple)) and len(point) >= 2:
                try:
                    zone = zone_of(point)
                except (TypeError, ValueError, IndexError):
                    zone = None
            if zone is None:
                self.unsited_by_type[typ] = self.unsited_by_type.get(typ, 0) + 1
            else:
                self.by_type_zone[(typ, zone)] = self.by_type_zone.get((typ, zone), 0) + 1

    @property
    def by_type(self) -> dict[str, int]:
        """Per-type covered count -- the unit the builder budget constrains."""
        totals: dict[str, int] = {}
        for (typ, _zone), count in self.by_type_zone.items():
            totals[typ] = totals.get(typ, 0) + count
        for typ, count in self.unsited_by_type.items():
            totals[typ] = totals.get(typ, 0) + count
        return totals

    def view(self) -> dict[str, Any]:
        """Serializable view for the context and the journal."""
        return {"by_type": dict(sorted(self.by_type.items())),
                "by_type_zone": {f"{typ}:{zone}": count
                                 for (typ, zone), count in sorted(self.by_type_zone.items())},
                "unsited_by_type": dict(sorted(self.unsited_by_type.items()))}

    @classmethod
    def from_by_type(cls, by_type: dict[str, int]) -> "ConstructionCoverage":
        """Rebuild a coverage object from a type-level view (fixtures, replay).

        The zone attribution is not recoverable from a ``by_type`` view, so
        the coverage carries no zone: exactly what ``construction_new_work``
        and the budget check read (they consume the type level only).  Used
        to re-validate recorded rejections against the coverage the context
        offered at request time.
        """
        obj = cls()
        for typ, count in (by_type or {}).items():
            if type(count) is int and count > 0 and typ:
                obj.unsited_by_type[str(typ).upper()] = count
        return obj


def construction_new_work(entries: list[dict[str, Any]],
                          coverage: ConstructionCoverage | None) -> tuple[list[int], dict[str, int]]:
    """New construction work a plan implies -- the one budget calculation.

    ``entries`` are normalised construction entries {type, zone, count};
    ``coverage`` is the world state the plan is judged against (the state at
    response arrival).  Returns ``(per_entry, per_type)``: each entry's new
    work -- its target minus the coverage that covers it, consumed in plan
    order so a type spread over several entries is charged once -- and the
    per-type totals.  The sum is what the builder budget constrains and what
    the executor injects: validator, arbiter and executor all read it here.
    Without coverage the target sum is the new work (conservative).
    """
    covered_left = dict(coverage.by_type) if coverage is not None else {}
    per_entry: list[int] = []
    for entry in entries:
        typ = str(entry.get("type", "")).upper()
        count = entry.get("count")
        count = count if type(count) is int and count > 0 else 0
        have = covered_left.get(typ, 0)
        new = max(0, count - have)
        covered_left[typ] = max(0, have - count)
        per_entry.append(new)
    per_type: dict[str, int] = {}
    for entry, new in zip(entries, per_entry):
        typ = str(entry.get("type", "")).upper()
        per_type[typ] = per_type.get(typ, 0) + new
    return per_entry, per_type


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
                  side: str | None = None,
                  coverage: ConstructionCoverage | None = None) -> dict[str, Any]:
    """Validate one raw plan against the closed schema and the world.

    ``side`` (e.g. "ARM") restricts construction types to the player's side
    when catalogue records carry a ``side`` field: the other side's units are
    not buildable by this player, so such a plan is infeasible and is
    rejected whole (``wrong_side_type:<type>``).  Records without a ``side``
    field cannot be side-checked and pass this check.

    ``coverage`` is the world state the plan is judged against (the state at
    response arrival): ``count`` is the target total, so the builder budget
    constrains the NEW work the targets imply -- the deficit against what is
    already built, started and actively tasked -- not the target sum (the
    unified ``construction_new_work`` calculation shared with the arbiter and
    the executor).  Without coverage the target sum is charged (conservative).
    Every strict check stays: catalogue membership, side, zones, count range,
    duplicate entries, percentage sums and phase/objective consistency.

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
        # ``count`` is the TARGET total for the type (built + started +
        # tasked + new), so the range bounds the target, not the new work;
        # the builder budget constrains the deficit the target implies
        # (construction_new_work below).  Zero is rejected with its own
        # reason: a zero target orders nothing and, for a type already
        # covered, would read as a demand to demolish -- which the contract
        # does not offer.  Both rejections stay whole-plan (strictness kept).
        if count == 0:
            raise PlanError("construction_count_zero",
                            "construction count must be at least 1; a zero target orders nothing")
        if type(count) is not int or count < 0 or count > MAX_CONSTRUCTION_TARGET:
            raise PlanError("construction_count_out_of_range",
                            f"construction count must be an integer 1..{MAX_CONSTRUCTION_TARGET}")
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
    if builders_available is not None:
        budget = builders_available * CONSTRUCTION_LOAD_PER_BUILDER
        _new_work, new_work_by_type = construction_new_work(normalised_construction, coverage)
        new_work_total = sum(new_work_by_type.values())
        if new_work_total > budget:
            details = {"new_work": dict(sorted(new_work_by_type.items())),
                       "new_work_total": new_work_total,
                       "target_total": total_construct,
                       "budget": budget,
                       "builders": builders_available}
            if coverage is not None:
                details["covered"] = coverage.view()
            covered_part = total_construct - new_work_total if coverage is not None else 0
            raise PlanError("insufficient_builders",
                            f"New construction work {new_work_total} (target total "
                            f"{total_construct}, covered {covered_part}) exceeds "
                            f"{builders_available} builder(s) x "
                            f"{CONSTRUCTION_LOAD_PER_BUILDER} = {budget}",
                            details=details)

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
               build_targets: dict[str, str] | None = None,
               coverage: ConstructionCoverage | None = None) -> dict[str, Any]:
    """Deterministic feasible plan mirroring the v1 survival strategies.

    ``build_targets`` maps v1 construction roles (metal, energy, factory,
    defense) to concrete catalogue types resolved by the executor; entries
    are emitted only for roles the executor actually resolved, so the fixed
    plan stays feasible without guessing game data.

    ``coverage`` is judged against the same world state as an LLM plan (the
    unified deficit calculation), so a fixed plan can never violate the
    builder budget the validator enforces.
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
                         builders_available=builders, coverage=coverage)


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


def plan_to_v1_config(plan: dict[str, Any],
                      new_work_total: int | None = None) -> dict[str, Any]:
    """Deterministic mapping of a validated plan onto the v1 executor knobs.

    This is the compatibility bridge: the v1 executor (SurvivalPolicy) keeps
    its rules, and the plan reaches it through the four bounded knobs it
    already consumes (attack_group, factory_queue, max_builders, risk).  The
    mapping is closed and tested so a plan change produces a predictable
    executor change (stage-4 adapter boundary).

    ``new_work_total`` is the deficit calculation the validator/arbiter/
    executor already share (``construction_new_work``): the max_builders knob
    reads the NEW work the plan implies, not the target sum (a target of 11
    over 7 covered is 4 units of work, not 11).  Without it the target sum is
    the conservative fallback (the historical reading).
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
    construction_load = (new_work_total if new_work_total is not None
                         else sum(entry["count"] for entry in plan["construction"]))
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
                           builders_available: int | None = None,
                           coverage: ConstructionCoverage | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reserve construction work for one plan; returns (accepted, deferred).

    A plan never double-spends a builder: entries beyond the available
    builder load are deferred (with a bounded wait upstream), not silently
    dropped.  Each accepted entry claims a construction slot owned by the
    plan, so a repeated plan re-uses its own claims instead of duplicating
    orders.

    The budget is charged with the NEW work each entry implies -- its target
    minus the coverage that covers it, consumed in plan order (the unified
    ``construction_new_work`` calculation, the same one the validator and the
    executor use): a target already built, started or tasked costs the
    arbiter nothing, and a 7/5/2 plan over 6/4/1 already covered reserves 3
    builder slots, not 14.  Without coverage the target sum is charged
    (conservative, the historical semantics).
    """
    accepted: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    budget = (builders_available if builders_available is not None else 2) * CONSTRUCTION_LOAD_PER_BUILDER
    entries = plan.get("construction") or []
    per_entry_new_work, _per_type = construction_new_work(entries, coverage)
    used = 0
    for entry, entry_new_work in zip(entries, per_entry_new_work):
        key = f"{entry['type']}:{entry['zone']}"
        owner = f"plan:{plan_id}"
        if arbiter.holder("construction", key) == owner:
            accepted.append(entry)  # our own earlier claim: repeat, not duplicate
            continue
        if used + entry_new_work > budget:
            deferred.append({**entry, "deferred_reason": "insufficient_builder_budget"})
            continue
        if not arbiter.claim("construction", key, owner):
            holder = arbiter.holder("construction", key)
            deferred.append({**entry, "deferred_reason": f"claimed_by:{holder}"})
            continue
        used += entry_new_work
        accepted.append(entry)
    return accepted, deferred

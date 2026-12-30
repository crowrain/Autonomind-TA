"""Migration stage 3: strategic context assembly from the world snapshot.

The context is the only input an LLM planner sees. It is built exclusively
from the world snapshot (which itself is built from the player-view filtered
observation), so no hidden data can leak: radar contacts stay position-only,
stale enemies carry the type they had while visible, and nothing is invented
(architecture: «Видеопоток и обзор зрителя исключены из входов агента»,
«Радиоконтакт не раскрывает тип юнита»).

Stage-3 acceptance criteria (docs/migration-v2.md):

- Token/character limit: the serialized context never exceeds ``max_chars``;
  oversized contexts shrink through a deterministic ladder and are marked
  ``truncated``.
- No hidden data: only player-view fields appear (tested against a snapshot
  reduced from a filtered observation).
- A calm base and an under-attack base produce visibly different contexts.
- The four v1 output fields (attack_group, factory_queue, max_builders, risk)
  are carried in a separate ``v1_projection`` section so the old and the new
  input can be compared separately without mixing them.
"""

from __future__ import annotations

import json
from typing import Any

from .knowledge import KNOWLEDGE_CHECKED, KNOWLEDGE_VERSION, relevant_rules
from .worldmodel import (ZONE_NAMES, is_constructor_type, is_structure_type,
                         structure_types)

#: Context shape version.  2 adds the executor-capability facts
#: (``construction_options.buildable_types``, ``situation.economy_saturated``)
#: after the 2026-12-28 control series showed the model requesting structures
#: the execution bridge can never place.  Additive and backwards compatible:
#: readers of older contexts keep working (the fields simply are not there).
#: 3 replaces the target-sum budget rule with the unified deficit calculation
#: (``construction_options.covered_by_type``, ``covered_by_type_zone``,
#: ``max_new_count``) after the fix1 control series showed the validator and
#: arbiter charging the full target sum while the executor only ever built
#: the deficit.  Additive and backwards compatible: readers of older contexts
#: keep working (the fields simply are not there).
#: 4 separates the allowed TARGET total (``max_target_count``) from the new-
#: work budget after the fix2 control series showed the model requesting
#: legitimate targets of 9..13 (whose deficits fit the budget) and having 41
#: plans rejected whole because the schema still read ``count`` as a per-entry
#: new-work limit.  Additive and backwards compatible: readers of older
#: contexts keep working (the fields simply are not there).
#: 5 adds ``planner_feedback`` (D.1): the engine's last rejection (reason,
#: new-work vs budget, builders) so the next request can fix the specific
#: mistake instead of repeating it -- the fix5 series re-rejected the same
#: ``insufficient_builders`` mistake 21 times across three battles.  Additive:
#: absent when no rejection has happened yet.
CONTEXT_SCHEMA_VERSION = 5

#: Hard serialization budget for the context (characters). The v1 LLM plan
#: request serialises its state compactly; 12k chars is a comparable bound
#: with headroom for the richer v2 sections.
DEFAULT_MAX_CHARS = 12000

#: Zones issued to the planner (the context layer owns zone ids).
AVAILABLE_ZONES = tuple(sorted(ZONE_NAMES.values(), key=lambda name: (name != "center", name)))

_V1_FIELDS = ("attack_group", "factory_queue", "max_builders", "risk")

# Deterministic shrink ladder: each step drops detail until the context fits.
_SHRINK_STEPS = ("trim_history_and_threats", "knowledge_ids_only", "drop_knowledge",
                 "drop_enemies_stale", "drop_zones", "drop_history", "drop_v1_projection",
                 # Last-resort steps for long matches (d1c3fix Barrier Reef
                 # 4242 died at tick 285120: production_queues grows with
                 # every factory and the full catalogue list never shrinks).
                 # Detail is dropped only; the planner keeps the decision
                 # anchors, coverage and budget facts.
                 "drop_production_queues", "trim_construction_types",
                 "drop_zone_facts_and_failures")


class ContextError(ValueError):
    """The context cannot be built within its budget (fail closed)."""


def air_threat_types(catalog: dict[str, Any] | None) -> set[str]:
    """Catalog-driven air-raider types (fighters, bombers, gunships)."""
    if not isinstance(catalog, dict):
        return set()
    return {name for name, record in catalog.items()
            if isinstance(record, dict) and any(
                word in (str(record.get("name", "")) + " " + str(record.get("description", ""))).lower()
                for word in ("fighter", "bomber", "gunship"))}


def anti_air_types(catalog: dict[str, Any] | None) -> set[str]:
    """Catalog-driven mobile anti-air types (named 'Anti-Air', mobile)."""
    if not isinstance(catalog, dict):
        return set()
    return {name for name, record in catalog.items()
            if isinstance(record, dict) and "anti-air" in (
                str(record.get("name", "")) + " " + str(record.get("description", ""))).lower()
            and record.get("speed", 0) > 0}


def situation(snapshot: dict[str, Any], catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministic decision anchors derived from the snapshot.

    These booleans give the planner unambiguous anchors (an under-attack base
    is not a judgement call) without revealing anything beyond the player view.
    """
    commander = snapshot.get("commander") or {}
    health = commander.get("health")
    commander_critical = (type(health) in (int, float) and health <= 1500) or commander.get("status") != "active"
    threats = snapshot.get("threats") or []
    air_types = air_threat_types(catalog)
    visible_enemies = [record for record in (snapshot.get("enemies") or {}).values()
                       if record.get("status") == "visible"]
    air_threat = any(str(record.get("type", "")).upper() in air_types for record in visible_enemies)
    economy = snapshot.get("economy") or {}
    strained = False
    for name in ("metal", "energy"):
        item = economy.get(name) or {}
        amount, storage = item.get("amount"), item.get("storage")
        net = None
        if type(item.get("income")) in (int, float) and type(item.get("expense")) in (int, float):
            net = item["income"] - item["expense"]
        low_reserve = type(amount) in (int, float) and type(storage) in (int, float) \
            and storage > 0 and amount / storage <= 0.15
        if low_reserve or (net is not None and net < 0):
            strained = True
    construction = snapshot.get("construction") or {}
    # Storage saturation anchor: when both reserves are near their cap, extra
    # economy structures add almost nothing (income is wasted) — the control
    # series asked for 7-8 extractors at storage_fraction 1.0 and burned whole
    # plans on the builder budget.  Deterministic player-view fact, not a
    # judgement call.
    economy_saturated = True
    for name in ("metal", "energy"):
        item = economy.get(name) or {}
        amount, storage = item.get("amount"), item.get("storage")
        if not (type(amount) in (int, float) and type(storage) in (int, float)
                and storage > 0 and amount / storage >= 0.9):
            economy_saturated = False
            break
    return {
        "under_attack": bool(threats) or snapshot.get("damage_without_visible_source", 0) > 0,
        "air_threat": air_threat,
        "commander_critical": commander_critical,
        "economy_strained": strained,
        "economy_saturated": economy_saturated,
        "base_under_construction": bool(construction.get("in_progress")),
        "enemies_visible": len(visible_enemies),
        "radar_contacts": len(snapshot.get("radar") or []),
        "max_threat": max((item.get("threat", 0) for item in threats), default=0),
    }


class _SnapshotPolicyAdapter:
    """Minimal policy-like surface for the shared knowledge selector."""

    def __init__(self, style: str, phase: str):
        self.style = style
        self.phase = phase
        self.tasks: dict[str, Any] = {}
        self.extra_solar_pending = None


def _knowledge_section(snapshot: dict[str, Any], style: str, phase: str,
                       catalog: dict[str, Any] | None, enabled: bool,
                       ids_only: bool = False) -> dict[str, Any]:
    if not enabled:
        return {"enabled": False, "version": KNOWLEDGE_VERSION,
                "source_checked": KNOWLEDGE_CHECKED, "rules": []}
    units = []
    for record in (snapshot.get("own") or {}).values():
        units.append({"owner": snapshot.get("player"), "type": record.get("type"),
                      "build": record.get("build"), "position": record.get("position")})
    for record in (snapshot.get("enemies") or {}).values():
        units.append({"owner": (snapshot.get("player", 0) + 1) % 2, "type": record.get("type"),
                      "build": record.get("build"), "position": record.get("position")})
    pseudo_observation = {"tick": snapshot.get("tick"),
                          "economy": snapshot.get("economy") or {},
                          "units": units}
    selected = relevant_rules(pseudo_observation, _SnapshotPolicyAdapter(style, phase))
    rules = selected.get("rules") or []
    if ids_only:
        rules = [{"id": rule.get("id")} for rule in rules]
    return {"enabled": True, "version": KNOWLEDGE_VERSION,
            "source_checked": KNOWLEDGE_CHECKED, "rules": rules}


def _zones_section(snapshot: dict[str, Any], zones: tuple[str, ...]) -> dict[str, Any]:
    by_zone: dict[str, float] = {}
    for sector, record in (snapshot.get("sectors") or {}).items():
        zone = record.get("zone")
        by_zone[zone] = max(by_zone.get(zone, 0.0), float(record.get("threat", 0.0)))
    return {zone: {"threat": round(by_zone.get(zone, 0.0), 2),
                   "known": zone in zones} for zone in AVAILABLE_ZONES}


def build_context(snapshot: dict[str, Any], *, style: str,
                   plan_history: list[dict[str, Any]] | None = None,
                   zones: tuple[str, ...] | list[str] | None = None,
                   catalog: dict[str, Any] | None = None,
                   knowledge_enabled: bool = True,
                   max_chars: int = DEFAULT_MAX_CHARS,
                   current_v1: dict[str, Any] | None = None,
                   side: str | None = None,
                   build_targets: dict[str, str] | None = None,
                   coverage: Any = None,
                   site_facts: dict[str, Any] | None = None,
                   build_failures: dict[str, Any] | None = None,
                   planner_feedback: dict[str, Any] | None = None) -> dict[str, Any]:
    """Assemble the bounded strategic context for one snapshot.

    ``plan_history`` carries previously applied plans (newest first):
    ``{plan_id, tick, phase, objective, priorities, source, valid_until}``.
    ``current_v1`` carries the live v1 output fields for separate comparison.
    ``side`` (e.g. "ARM") filters the construction catalogue offered to the
    planner: the validator rejects the other side's types, so the context
    must not offer them either.
    ``build_targets`` maps the executor's construction roles to concrete
    types (``SurvivalPolicy.role_types`` via ``V2Engine._build_targets``).
    It tells the planner which structures the execution bridge can actually
    place — without it the context offered 61 catalogue types while only the
    six role types ever became tasks (control series 2026-12-28: 76% of the
    requested construction units were silently unrealisable).
    ``coverage`` is the :class:`~autonomind.v2plan.ConstructionCoverage` of
    this snapshot: what the world already covers toward construction targets
    (built, started, tasked -- foundation and assigned task counted once).
    The context exposes it so the planner budgets the NEW work the validator
    will charge, not the target sum (fix1 control series 2026-12-28: plans
    rejected for a target sum the deficit calculation would have fit).
    ``site_facts`` (B.2) is the per-zone placement view the engine derives
    from the executor's read-only siting state (``zone_facts``): metal
    deposits, blocked/hazard/contested sites and realized structures per
    zone, with an evidence-based availability verdict, so the planner is told
    explicitly where construction cannot be realised.  ``build_failures`` (B.2)
    is the engine's fresh failure memory per type: why a type produces no
    construction right now (its re-injection is suppressed until the memory
    expires).  Both are additive and optional: readers of older contexts keep
    working (the fields simply are not there).
    """
    if not isinstance(snapshot, dict) or "tick" not in snapshot:
        raise ContextError("Snapshot is required")
    if style not in ("defense", "offense"):
        raise ContextError("Unknown survival style")
    if max_chars < 2000:
        raise ContextError("Context budget is implausibly small")
    zone_list = tuple(zones) if zones else AVAILABLE_ZONES
    plan_history = list(plan_history or [])
    phase = str((plan_history[0] or {}).get("phase", "")) if plan_history else ""

    commander = snapshot.get("commander") or {}
    health = commander.get("health")
    damage_window = commander.get("damage_window") or []
    commander_section = {
        "health": health if type(health) in (int, float) else None,
        "status": commander.get("status"),
        "position": commander.get("position"),
        "damage_recent": damage_window[-5:],
    }

    threats = (snapshot.get("threats") or [])[:5]
    # Visible enemy composition: types were seen while visible, so they are
    # player-view facts. Stale enemies keep the type they had at last sight
    # (never a guess about what they are now).
    visible_by_type: dict[str, int] = {}
    stale_enemies: list[dict[str, Any]] = []
    for record in (snapshot.get("enemies") or {}).values():
        typ = str(record.get("type", "unknown"))
        if record.get("status") == "visible":
            visible_by_type[typ] = visible_by_type.get(typ, 0) + 1
        else:
            stale_enemies.append({"type": typ,
                                  "last_seen_tick": record.get("last_seen_tick")})
    stale_enemies.sort(key=lambda item: (-(item["last_seen_tick"] or 0), item["type"]))
    enemies_section = {"visible_by_type": dict(sorted(visible_by_type.items())),
                       "stale": stale_enemies[:8]}
    economy_in = snapshot.get("economy") or {}
    economy: dict[str, Any] = {}
    for name in ("metal", "energy"):
        item = economy_in.get(name)
        if not isinstance(item, dict):
            continue
        out = dict(item)
        income, expense = item.get("income"), item.get("expense")
        if type(income) in (int, float) and type(expense) in (int, float):
            out["net_per_second"] = round(income - expense, 3)
        amount, storage = item.get("amount"), item.get("storage")
        if type(amount) in (int, float) and type(storage) in (int, float) and storage > 0:
            out["storage_fraction"] = round(amount / storage, 3)
        economy[name] = out

    own = snapshot.get("own") or {}
    army_by_type: dict[str, int] = {}
    ready_combat = 0
    builders = 0
    if not catalog:
        # Legacy heuristic without a catalogue: by_type keeps every completed
        # own unit (as before); builders are the COM/CK-suffixed entries and
        # ready_combat everything else.
        for record in own.values():
            typ = str(record.get("type", ""))
            if record.get("status") != "active" or record.get("build") != 100:
                continue
            army_by_type[typ] = army_by_type.get(typ, 0) + 1
            if not typ.endswith(("COM", "CK")):
                ready_combat += 1
        builders = sum(count for typ, count in army_by_type.items()
                       if typ.endswith(("COM", "CK")))
    else:
        # Catalogue classification (game data is authoritative): constructors
        # are builders; structures belong to the base section; the army lists
        # mobile non-constructor units only.  Combat K-bots whose names end
        # in "CK" (ARMROCK) are not miscounted as builders.
        for record in own.values():
            typ = str(record.get("type", ""))
            if record.get("status") != "active" or record.get("build") != 100:
                continue
            if is_constructor_type(catalog, typ):
                builders += 1
                continue
            if is_structure_type(catalog, typ):
                continue
            army_by_type[typ] = army_by_type.get(typ, 0) + 1
            ready_combat += 1
    construction_options = _construction_options(catalog, side, builders,
                                                 build_targets=build_targets,
                                                 coverage=coverage,
                                                 site_facts=site_facts,
                                                 build_failures=build_failures)
    construction = snapshot.get("construction") or {}
    base_section = {
        "complete": construction.get("complete") or {},
        "in_progress": construction.get("in_progress") or [],
        "production_queues": snapshot.get("production_queues") or {},
    }
    army_section = {"ready_combat": ready_combat, "by_type": dict(sorted(army_by_type.items())),
                    "builders": builders}

    context: dict[str, Any] = {
        "schema": {"version": CONTEXT_SCHEMA_VERSION,
                   "model_version": snapshot.get("model_version"),
                   "tick": snapshot.get("tick"), "run_id": snapshot.get("run_id")},
        "scenario": {"style": style,
                     "objective": ("keep the ARM commander alive and defend the base"
                                   if style == "defense" else
                                   "keep the ARM commander alive while scouting and attacking visible enemies")},
        "situation": situation(snapshot, catalog),
        "commander": commander_section,
        "threats": threats,
        "enemies": enemies_section,
        "economy": economy,
        "army": army_section,
        "construction_options": construction_options,
        "base": base_section,
        "losses": {"by_type": snapshot.get("losses") or {},
                   "damage_without_visible_source": snapshot.get("damage_without_visible_source", 0)},
        "zones": _zones_section(snapshot, zone_list),
        "v1_projection": ({key: current_v1.get(key) for key in _V1_FIELDS}
                          if isinstance(current_v1, dict) else None),
        "plan_history": plan_history[:3],
        # D.1 rejection feedback: only when the engine has a rejection to
        # report; absent (not null) keeps older readers and budgets intact.
        **({"planner_feedback": planner_feedback} if isinstance(planner_feedback, dict) and planner_feedback else {}),
        "knowledge": _knowledge_section(snapshot, style, phase, catalog, knowledge_enabled),
        "limits": {"max_chars": max_chars, "truncated": False},
    }

    # Deterministic shrink ladder (stage 3: the token limit is checked on
    # identical snapshots and the result stays deterministic).
    trimmed_history = trimmed_threats = False
    for step in _SHRINK_STEPS:
        if len(json.dumps(context, ensure_ascii=False, separators=(",", ":"))) <= max_chars:
            break
        context["limits"]["truncated"] = True
        if step == "trim_history_and_threats":
            context["plan_history"] = context["plan_history"][:1]
            context["threats"] = context["threats"][:3]
            trimmed_history = trimmed_threats = True
        elif step == "knowledge_ids_only":
            context["knowledge"] = _knowledge_section(snapshot, style, phase, catalog,
                                                      knowledge_enabled, ids_only=True)
        elif step == "drop_knowledge":
            context["knowledge"] = {"enabled": False, "version": KNOWLEDGE_VERSION,
                                    "source_checked": KNOWLEDGE_CHECKED, "rules": [],
                                    "dropped": "context_budget"}
        elif step == "drop_enemies_stale":
            enemies = context.get("enemies")
            if isinstance(enemies, dict):
                enemies["stale"] = []
        elif step == "drop_zones":
            context.pop("zones", None)
        elif step == "drop_history":
            context.pop("plan_history", None)
        elif step == "drop_v1_projection":
            context.pop("v1_projection", None)
        elif step == "drop_production_queues":
            base = context.get("base")
            if isinstance(base, dict):
                base["production_queues"] = {}
        elif step == "trim_construction_types":
            options = context.get("construction_options")
            if isinstance(options, dict) and isinstance(options.get("buildable_types"), list) \
                    and options.get("buildable_types"):
                options["types"] = sorted(options["buildable_types"])
                options["types_note"] = "trimmed to buildable_types for context budget"
        elif step == "drop_zone_facts_and_failures":
            options = context.get("construction_options")
            if isinstance(options, dict):
                for key in ("zone_facts", "unavailable_zones", "recent_build_failures"):
                    options.pop(key, None)
    if len(json.dumps(context, ensure_ascii=False, separators=(",", ":"))) > max_chars:
        raise ContextError("Context exceeds its budget even after trimming")
    del trimmed_history, trimmed_threats
    return context


def _construction_options(catalog: dict[str, Any] | None,
                          side: str | None, builders: int,
                          build_targets: dict[str, str] | None = None,
                          coverage: Any = None,
                          site_facts: dict[str, Any] | None = None,
                          build_failures: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construction feasibility facts the validator enforces (stage-5/6).

    The model cannot comply with rules it cannot see: the closed schema limits
    construction types to the catalogue and the total count to the builder
    capacity (``CONSTRUCTION_LOAD_PER_BUILDER`` per builder).  Both facts are
    part of the context so a plan is judged against rules the planner knew.
    Without a catalogue the type list stays unknown (None) — never a guess.

    ``buildable_types`` (from the executor's resolved roles) narrows the list
    to what the execution bridge can actually place: a structure outside it
    is recorded as a production intent and never built, so the planner must
    know which types carry real construction work.  ``None`` while the
    executor's roles are unresolved (before its first decide()) — never a
    guess.

    ``coverage`` (a :class:`~autonomind.v2plan.ConstructionCoverage`) exposes
    what the world already covers toward construction targets, by type and by
    (type, zone): the budget the validator charges is the NEW work -- the
    target sum minus this coverage -- so the planner calibrates against the
    same number the validator, the arbiter and the executor use.  ``None``
    when the coverage is not resolved: the budget fields stay, the rule text
    keeps the conservative target-sum reading.

    ``site_facts`` (B.2) and ``build_failures`` (B.2) are the engine's
    per-zone placement view and fresh failure memory; both are additive and
    optional (``None`` keeps older readers working).  See :func:`build_context`.
    """
    from .v2plan import CONSTRUCTION_LOAD_PER_BUILDER  # local import: v2plan imports this module
    from .v2plan import MAX_CONSTRUCTION_TARGET
    types = sorted(structure_types(catalog, side)) if catalog else None
    buildable: list[str] | None = None
    if isinstance(build_targets, dict) and build_targets:
        buildable = sorted({str(typ).upper() for typ in build_targets.values()
                            if isinstance(typ, str) and typ})
    options: dict[str, Any] = {
        "types": types,
        "buildable_types": buildable,
        "builders": builders,
        "load_per_builder": CONSTRUCTION_LOAD_PER_BUILDER,
        "max_target_count": MAX_CONSTRUCTION_TARGET,
    }
    if builders is not None:
        options["max_new_count"] = builders * CONSTRUCTION_LOAD_PER_BUILDER
    if isinstance(site_facts, dict) and site_facts:
        options["zone_facts"] = site_facts
        options["unavailable_zones"] = sorted(zone for zone, fact in site_facts.items()
                                              if isinstance(fact, dict) and fact.get("available") is False)
    if isinstance(build_failures, dict) and build_failures:
        options["recent_build_failures"] = build_failures
    if coverage is not None:
        view = coverage.view()
        options["covered_by_type"] = view["by_type"]
        options["covered_by_type_zone"] = view["by_type_zone"]
        options["rule"] = ("construction types must come from construction_options.types; "
                           "copy each type string exactly as listed (e.g. ARMRAD, not ARMRADAR) "
                           "-- any type outside the list rejects the whole plan; "
                           "prefer construction_options.buildable_types for construction entries: "
                           "those are the structures the executor can actually place, a type outside "
                           "buildable_types is only recorded as a production intent and never built; "
                           "count is the TARGET total for the type including what is already built, "
                           "started or tasked (1..max_target_count); covered_by_type shows what "
                           "already counts toward each type; the budget constrains the NEW work "
                           "(count minus covered), summed across all construction entries in plan "
                           "order, which must not exceed max_new_count, the capacity of the known "
                           "builders -- exceeding it rejects the plan (insufficient_builders); a "
                           "target above 8 is legitimate when its deficit fits the budget, but a "
                           "target above max_target_count is rejected (construction_count_out_of_"
                           "range) and a zero count is rejected (construction_count_zero); "
                           "when situation.economy_saturated is true the reserves are full: extra "
                           "extractors/solar add almost nothing, prefer defense and military within "
                           "the budget")
        if options.get("unavailable_zones"):
            options["rule"] += ("; construction_options.zone_facts shows where the executor can "
                                "actually place (metal deposits, blocked/contested sites, realized "
                                "structures per zone) -- a zone in construction_options.unavailable_zones "
                                "has no buildable ground (no deposits and nothing built there, or every "
                                "deposit contested), so a target there is NOT realised there: prefer an "
                                "available zone; construction_options.recent_build_failures lists types "
                                "whose construction keeps losing orders/sites -- the engine suppresses "
                                "re-injecting them until the failures expire, so prefer another type or "
                                "wait for the suppression to lapse")
    else:
        options["rule"] = ("construction types must come from construction_options.types; "
                           "copy each type string exactly as listed (e.g. ARMRAD, not ARMRADAR) "
                           "-- any type outside the list rejects the whole plan; "
                           "prefer construction_options.buildable_types for construction entries: "
                           "those are the structures the executor can actually place, a type outside "
                           "buildable_types is only recorded as a production intent and never built; "
                           "count is the TARGET total for the type including built, started and "
                           "tasked structures (1..max_target_count); the budget constrains the NEW "
                           "work (count minus what is already covered), summed across all "
                           "construction entries, which must not exceed max_new_count; a target "
                           "above max_target_count is rejected and a zero count is rejected; "
                           "when situation.economy_saturated is true the reserves are full: extra "
                           "extractors/solar add almost nothing, prefer defense and military within "
                           "the budget")
        if options.get("unavailable_zones"):
            options["rule"] += ("; a zone in construction_options.unavailable_zones has no buildable "
                                "ground right now -- prefer an available zone")
    if buildable is None:
        options["buildable_note"] = ("executor construction roles are not resolved yet; "
                                     "construction entries are checked against types")
    if types is None:
        options["types_note"] = "catalogue unavailable: construction types unknown"
    return options


def serialize_context(context: dict[str, Any]) -> str:
    return json.dumps(context, ensure_ascii=False, separators=(",", ":"))

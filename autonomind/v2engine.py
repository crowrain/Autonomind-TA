"""Migration stage 6: the v2 engine — planner lifecycle, safe execution, observability.

The engine wires the v2 layers into one loop without changing v1 behaviour:

    world model (stage 2)  ->  context (stage 3)  ->  planner (fixed | LLM)
    ->  plan validator (stage 5)  ->  arbiter (stage 5)  ->  executor adapter

Safety properties (docs/migration-v2.md, stage 6; docs/architecture.md):

- One in-flight LLM request at a time; the match step never waits for the
  network, so a slow server cannot delay the commander rescue (the emergency
  guard is computed locally from the world snapshot every step).
- A response is rejected when it is expired, stale (a critical change —
  commander damage or factory loss — happened after the request), from a
  changed model profile, or violates the closed schema; the engine keeps the
  compatible plan until its validity ends and then falls back to the fixed
  plan of the scenario.
- After game_over no new plans or orders are applied.
- Every decision is journalled (request, applied plan, rejection with a
  stable reason, fallback, emergency, preemption) and the applied-plan
  sequence is reproducible offline from the journal without the model
  (``replay_v2_decisions``).

The executor adapter maps a validated plan onto the v1 executor knobs
(``plan_to_v1_config``) and injects plan-directed construction tasks into the
existing task system; the v1 rules themselves are untouched (stage-4 adapter
boundary, reversible: engine=v1 remains the default).
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .llm import LLMError, request as llm_request, validate_profile
from .policy import BuildTask
from .v2context import AVAILABLE_ZONES, build_context, serialize_context
from .v2managers import ArmyManager, CommanderManager, ProductionManager, merge_orders
from .v2plan import (COMMANDER_CRITICAL_HEALTH, Arbiter, ConstructionCoverage,
                     PlanError, arbitrate_construction, construction_new_work,
                     fixed_plan, normalize_catalog, plan_to_v1_config,
                     validate_plan)
from .worldmodel import WorldModel, is_structure_type

V2_JOURNAL_FORMAT = 5

#: Critical changes that invalidate an in-flight (stale) response.
STALE_TRIGGERS = frozenset({"commander_damaged", "factory_destroyed"})
#: Replan triggers the engine always honours, whatever the plan lists.
MANDATORY_TRIGGERS = frozenset({"commander_damaged", "factory_destroyed"})

V2_INSTRUCTION = (
    "You are an RTS strategic planner for Total Annihilation (ARM side). "
    "Use only this player-visible JSON. Return ONLY a JSON object with exactly these fields: "
    "version (integer 2), phase (one of development, expand, defense, emergency_defense, offense, retreat), "
    "objective (one of preserve_base, destroy_enemy_base, map_control, economic_superiority), "
    "priorities (object with economy, defense, army, recon; integers 0..100 summing to exactly 100), "
    "commander (object: mode protected|mobile, allow_expansion true|false), "
    "construction (list of at most 8 entries {type, zone, count 1..32}; type must be one of "
    "construction_options.types — the structures of this side from the game catalogue, "
    "copied exactly as spelled in that list, never invented or extended; "
    "for construction entries prefer construction_options.buildable_types — the structures "
    "this executor can actually place; a type outside buildable_types is only recorded as a "
    "production intent and never built (when buildable_types is null the executor roles are "
    "not resolved yet); "
    "zone from the listed zones; count is the TARGET total for the type including "
    "what is already built, started or tasked (construction_options.covered_by_type "
    "shows what already counts toward each type); a target above 8 is legitimate when its "
    "deficit fits the budget; the budget constrains the NEW work: the sum of (count minus "
    "covered) across all construction entries in plan order must not exceed "
    "construction_options.max_new_count, the capacity of the known builders -- exceeding it "
    "rejects the plan (insufficient_builders); a count above 32 rejects "
    "(construction_count_out_of_range) and a count of 0 rejects (construction_count_zero); "
    "entries for the SAME type in different zones share ONE target total: their counts are "
    "checked against the same covered count in plan order, so requesting 14 in one zone and "
    "16 in another for a type with 10 covered charges 20 units of new work, not 4 and 6; "
    "keep the summed new work for a type within max_new_count across all its entries; "
    "when planner_feedback.last_rejection is present, fix exactly that mistake (usually "
    "lower the summed new work or merge same-type entries) instead of repeating it; "
    "when situation.economy_saturated is true the reserves are full: extra extractors/solar "
    "add almost nothing, prefer defense and military within the budget), "
    "construction_options.zone_facts shows where the executor can actually place (metal deposits, "
    "blocked/contested sites and realized structures per zone): a zone in construction_options."
    "unavailable_zones has no buildable ground, so a target there is NOT realised there — prefer an "
    "available zone; construction_options.recent_build_failures lists types whose construction keeps "
    "losing orders/sites (the engine suppresses re-injecting them until the failures expire), so "
    "prefer another type or wait for the suppression to lapse; "
    "production (object with anti_air, ground_combat, constructors; integers 0..100 summing to exactly 100), "
    "army (object: stance defensive|aggressive, reserve_percent integer 0..95, allow_counterattack true|false), "
    "replan_on (list of up to 6 of commander_damaged, factory_destroyed, enemy_withdrawal, plan_expired, "
    "base_damaged, army_wiped, economy_crisis). "
    "Respect the scenario objective and the supplied Core Prime mechanics, which are reference facts, "
    "not observations. Never invent hidden enemies or unit types; radar contacts have no type. "
    "Do not output coordinates, unit ids, target ids, orders, MCP commands or code. "
    "Your plan is executed through bounded levers only: the v1 fields in v1_projection "
    "(attack_group, factory_queue, max_builders, risk) and construction tasks for buildable_types; "
    "army.stance feeds attack_group and risk; production shares now drive the real factory "
    "queues (the executor routes each factory towards the role furthest below its target "
    "share, judged against the current composition, what the factory can build and the metal "
    "reserve); army.reserve_percent holds that share of ready combat units at the base and "
    "army.allow_counterattack decides whether recalled units re-engage a visible enemy near "
    "the base after a threat passes — a threat to the commander or base recalls available "
    "groups home regardless of these fields; the commander fields are recorded for planning "
    "continuity. Calibrate the levers that change execution. "
    "commander.mode protected means the local CommanderManager escorts the commander, "
    "keeps him in the safe base zone and limits remote construction while threatened; "
    "commander.mode mobile with allow_expansion true lets the manager treat him as "
    "expansion/combat and leave him to the executor's build work when no threat is "
    "visible; a damaged or threatened commander is retreated/recovered locally "
    "regardless of this preference (immediate defense never waits for the LLM). "
    "A plan that is impossible or contradictory is rejected whole. /no_think"
)

#: Maximum length of a rejected proposal excerpt kept in the journal for
#: diagnostics (the model's plan output is not a secret; its reasoning is
#: never recorded, and the excerpt stays bounded).
REJECTED_PROPOSAL_MAX_CHARS = 1200

#: Build-failure reasons that mark work unproductive at its site (B.2).  A
#: task that hits one of these lost its order or its site -- the accounting
#: of the fix2 control series (36 missing_build_order, 18 site_contested,
#: 9 order_wiped_by_defense transitions across the three battles) showed the
#: same types re-injected into the same contested areas while the executor
#: kept burning attempts there.
BUILD_FAILURE_REASONS = frozenset({"missing_build_order", "site_contested", "attempt_limit",
                                   "structure_lost", "builder_lost", "site_blocked_by_enemy"})
#: Failure memory window in ticks: a failure stops suppressing injection
#: after this long (bounded, never a permanent block).
FAILURE_MEMORY_TICKS = 7200
#: A type with at least this many fresh failures has its re-injection
#: suppressed (with the failure detail journalled and shown in the context).
FAILURE_SUPPRESS_COUNT = 3
#: Maximum failures kept per type in the memory.
FAILURE_MEMORY_CAP = 8
#: Live injected tasks allowed per completed builder.  Injecting far beyond
#: builder capacity (fix3: 184 created for 2 builders) only manufactured
#: pending tasks that starved into ``no_available_site``; the backlog is
#: bounded here so a plan's deficit is worked through, not queued forever.
INJECTED_TASKS_PER_BUILDER = 2

#: D.1 predictive replanning.  The fix5 control series lost 11 of 38
#: rejections to ``expired_on_arrival`` because a ~6 s wall-clock answer
#: advanced 5-7.4k game ticks while ``valid_ticks`` was 3600, and requests
#: were only started when no plan was valid, so a valid fixed plan suppressed
#: the LLM for its whole validity.  The engine now (a) starts a request when
#: the remaining validity falls to the predicted tick latency, (b) adapts the
#: arrival window to the measured tick latency, and (c) retries rejections on
#: a bounded backoff while keeping the still-valid plan.  All measurements are
#: in game ticks, never wall time, so they replay from the journal.
LATENCY_HISTORY_CAP = 8
LATENCY_SAFETY_FACTOR = 1.25
LEAD_MIN_TICKS = 240
LEAD_MAX_FACTOR = 3.0          # lead never exceeds 3 x valid_ticks
ARRIVAL_WINDOW_MAX_FACTOR = 3.0
REJECTION_BACKOFF_BASE_TICKS = 240
REJECTION_BACKOFF_MAX_TICKS = 1440
MIN_REQUEST_GAP_TICKS = 240
#: Construction-only rejection reasons for which the other, independent
#: sections of a plan may be salvaged (D.1 sectional check).  The merged plan
#: is always re-validated whole against the current world; a schema,
#: consistency or feasibility failure of any other section still rejects.
SALVAGEABLE_CONSTRUCTION_REASONS = frozenset({
    "insufficient_builders", "construction_count_zero",
    "construction_count_out_of_range", "too_many_construction_entries"})
#: Radius (squared) inside which an enemy hold or a hazard makes a metal
#: site contested -- the v1 executor's own contested radius.
_CONTESTED_RADIUS_SQ = 192 ** 2


class V2EngineError(ValueError):
    pass


def _proposal_excerpt(raw: Any) -> str:
    """Bounded serialisation of a rejected plan proposal for the journal.

    Diagnostics need to know *what* the model proposed when a plan is
    rejected (the smoke runs could not answer this: rejections carried only
    reason codes).  The proposal is the model's plan output — not a secret
    and not internal reasoning — but it stays bounded and is never treated
    as a plan: only the journal reads it.
    """
    try:
        text = json.dumps(raw, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        text = str(raw)
    return text[:REJECTED_PROPOSAL_MAX_CHARS]


def _default_request(profile: dict[str, Any], context: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Real LLM request for the v2 plan (same bounded client as v1)."""
    import time
    body = {"model": profile["model"],
            "messages": [{"role": "system", "content": V2_INSTRUCTION},
                         {"role": "user", "content": serialize_context(context)}],
            "temperature": 0, "max_tokens": 1024,
            "response_format": {"type": "json_object"}}
    start = time.monotonic()
    result = llm_request(profile, "/chat/completions", body)
    try:
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str) or len(content) > 8192:
            raise LLMError("Invalid v2 plan content")
        parsed = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise LLMError("LLM did not return a JSON v2 plan") from error
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    metrics = {"latency_ms": round((time.monotonic() - start) * 1000),
               "prompt_tokens": usage.get("prompt_tokens"),
               "completion_tokens": usage.get("completion_tokens")}
    return parsed, metrics


class V2Engine:
    """Per-match v2 orchestration; the v1 executor keeps its rules."""

    def __init__(self, *, run_id: str, style: str, profile: dict[str, Any] | None = None,
                 planner: str = "fixed", catalog: dict[str, Any] | None = None,
                 zones: tuple[str, ...] | None = None, executor: Any = None,
                 request_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[Any, dict[str, Any]]] | None = None,
                 logger: Callable[[str], None] | None = None,
                 side: str = "ARM"):
        if style not in ("defense", "offense"):
            raise V2EngineError("Unknown survival style")
        if planner not in ("fixed", "llm"):
            raise V2EngineError("Planner must be fixed or llm")
        if planner == "llm" and profile is None:
            raise V2EngineError("The llm planner requires a profile")
        self.run_id = run_id
        self.style = style
        # The survival scenarios are ARM-only; the side restricts construction
        # types to what this player can actually build (the validator rejects
        # the other side's types, so the context must not offer them).
        self.side = side
        self.profile = validate_profile(profile) if profile else None
        self.planner = planner
        # OA returns {"types": [records]}; the v2 modules use {TYPE: record}.
        self.catalog = normalize_catalog(catalog)
        self.zones = tuple(zones) if zones else AVAILABLE_ZONES
        self.executor = executor
        self.request_fn = request_fn or _default_request
        self.logger = logger or (lambda message: None)
        self.world = WorldModel(run_id, catalog=self.catalog)
        self.arbiter = Arbiter()
        self._plan_counter = 0
        self._active_plan: dict[str, Any] | None = None
        self._active_plan_id: str | None = None
        self._plan_source: str = "fixed"
        self._valid_until_tick = -1
        self._last_snapshot: dict[str, Any] | None = None
        self._critical_tick = -1
        self._game_over = False
        self._in_flight: Any = None
        self._in_flight_meta: dict[str, Any] | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v2-plan")
        self._plan_history: list[dict[str, Any]] = []
        # Injection bookkeeping: plan_id -> {task_id: entry_key}.
        self._injected: dict[str, dict[str, str]] = {}
        self._production_claimed: dict[str, int] = {}
        self._task_counter = 0
        self._current_v1: dict[str, Any] | None = None
        self.context_chars_last = 0
        # Request throttling: at most one request per planning interval, even
        # after rejections (v1 semantics: next_plan_tick = tick + interval).
        self._next_request_tick = 0
        # B.2 build-task observation: the last seen state of every executor
        # task (failure transitions feed the failure memory; injected-task
        # lifecycle events are journalled with their real coordinates).
        self._task_states: dict[str, tuple] = {}
        self._build_failures: dict[str, list[dict[str, Any]]] = {}
        self._task_evicted: set[str] = set()
        # C.1/C.2 plan-driven managers: production re-routes the real factory
        # queues, army executes stance/reserve/counterattack with recall.  They
        # propose orders (no side effects); the engine arbitrates and the
        # runner merges them with the v1 executor's actions (one owner/unit).
        self.production_manager = ProductionManager()
        self.army_manager = ArmyManager()
        self.commander_manager = CommanderManager()
        # D.1 latency/rejection state (game ticks only).
        self._latency_ticks_history: list[int] = []
        self._rejection_streak = 0
        self._last_rejection: dict[str, Any] | None = None
        self._active_plan_applied_tick: int | None = None
        self._last_llm_construction: list[dict[str, Any]] | None = None
        self._retry_pending = False
        self._commander_restrict_remote = False

    # ------------------------------------------------------------------ public
    def close(self) -> None:
        self._pool.shutdown(wait=False)

    # ------------------------------------------------------------------ B.2 observation
    def _observe_build_tasks(self, snapshot: dict[str, Any]) -> list[dict[str, Any]]:
        """Watch the executor's build tasks for failures and lifecycle events.

        Runs once per step before the plan is applied: the executor state is
        the one the previous step's orders produced (v1 reconciles tasks in
        its own decide(), which the runner calls after the engine step), so
        observations lag one step -- irrelevant for a failure memory measured
        in thousands of ticks and for journalled lifecycle events.

        Failure memory (all tasks, injected and executor-native): a task
        entering a BUILD_FAILURE_REASONS state records {reason, zone, tick}
        for its type -- the zone comes from the point the task held at the
        previous observation, because the reset clears it in the same call.
        This is how executor-native failures (build-012/013 of the fix2
        series) stop the engine from re-injecting the same type into the same
        contested area.

        Lifecycle events (injected tasks only): sited / evicted / resited /
        completed / failed, each with the task's real coordinates and zone --
        the journal then shows where plan-directed work was actually placed
        and whether an eviction recovered (B.2: «проверь реальные координаты
        и восстановление после вытеснения»).
        """
        records: list[dict[str, Any]] = []
        tick = snapshot["tick"]
        tasks = getattr(self.executor, "tasks", None)
        if not isinstance(tasks, dict):
            self._task_states = {}
            return records
        injected_ids = {task_id for bucket in self._injected.values()
                        for task_id in bucket}
        # task_id -> requested zone ("TYPE@zone" bucket key), for the
        # requested-vs-actual sector check on sited/resited events.
        injected_zone = {task_id: key.rsplit("@", 1)[-1]
                         for bucket in self._injected.values() for task_id, key in bucket.items()}
        seen: set[str] = set()
        for task_id, task in tasks.items():
            seen.add(task_id)
            typ = str(getattr(task, "unit_type", "") or "").upper()
            point = getattr(task, "point", None)
            point_key = tuple(point) if isinstance(point, (list, tuple)) and len(point) >= 2 else None
            status = getattr(task, "status", None)
            last_error = getattr(task, "last_error", None)
            previous = self._task_states.get(task_id)
            if typ and last_error in BUILD_FAILURE_REASONS and (previous is None
                                                                or previous[1] != last_error):
                prev_point = previous[2] if previous else None
                zone = self.world.zone_of(prev_point) if prev_point else None
                failures = self._build_failures.setdefault(typ, [])
                failures.append({"reason": last_error, "zone": zone, "tick": tick,
                                 "task_id": task_id})
                del failures[:-FAILURE_MEMORY_CAP]
            if task_id in injected_ids:
                zone = self.world.zone_of(point_key) if point_key else None
                if point_key is not None and status == "assigned" and (previous is None
                        or previous[2] != point_key):
                    event = "resited" if task_id in self._task_evicted else "sited"
                    self._task_evicted.discard(task_id)
                    records.append({"kind": "v2_task_event",
                                    "data": {"tick": tick, "task_id": task_id, "type": typ,
                                             "event": event, "point": list(point_key),
                                             "zone": zone,
                                             "requested_zone": injected_zone.get(task_id),
                                             "zone_match": injected_zone.get(task_id) == zone,
                                             "attempts": getattr(task, "attempts", None)}})
                if last_error in ("site_contested", "order_wiped_by_defense") and (previous is None
                        or previous[1] != last_error):
                    self._task_evicted.add(task_id)
                    prev_point = previous[2] if previous else None
                    records.append({"kind": "v2_task_event",
                                    "data": {"tick": tick, "task_id": task_id, "type": typ,
                                             "event": "evicted", "reason": last_error,
                                             "point": list(prev_point) if prev_point else None,
                                             "zone": self.world.zone_of(prev_point) if prev_point else None}})
                # Lifecycle events fire on the TRANSITION into the state, not
                # on every observation of it (a task observed "done" across N
                # steps is one completion, not N).
                if status == "done" and (previous is None or previous[0] != "done"):
                    records.append({"kind": "v2_task_event",
                                    "data": {"tick": tick, "task_id": task_id, "type": typ,
                                             "event": "completed",
                                             "point": list(point_key) if point_key else None,
                                             "zone": zone}})
                    self._task_evicted.discard(task_id)
                elif status == "failed" and (previous is None or previous[0] != "failed"):
                    records.append({"kind": "v2_task_event",
                                    "data": {"tick": tick, "task_id": task_id, "type": typ,
                                             "event": "failed", "reason": last_error,
                                             "point": list(point_key) if point_key else None,
                                             "zone": zone,
                                             "attempts": getattr(task, "attempts", None)}})
                    self._task_evicted.discard(task_id)
            self._task_states[task_id] = (status, last_error, point_key)
        for task_id in list(self._task_states):
            if task_id not in seen:
                del self._task_states[task_id]
                self._task_evicted.discard(task_id)
        return records

    def _fresh_failures(self, typ: str, tick: int) -> list[dict[str, Any]]:
        return [item for item in self._build_failures.get(typ, [])
                if tick - item.get("tick", -FAILURE_MEMORY_TICKS) <= FAILURE_MEMORY_TICKS]

    def _failure_suppressed(self, typ: str, tick: int) -> bool:
        return len(self._fresh_failures(typ, tick)) >= FAILURE_SUPPRESS_COUNT

    def _failure_view(self, typ: str, tick: int) -> dict[str, Any]:
        fresh = self._fresh_failures(typ, tick)
        return {"failures": len(fresh),
                "reasons": sorted({item["reason"] for item in fresh}),
                "zones": sorted({item["zone"] for item in fresh if item.get("zone")}),
                "last_tick": max((item.get("tick", 0) for item in fresh), default=None),
                "suppresses_injection_until_tick":
                    max((item.get("tick", 0) for item in fresh), default=tick) + FAILURE_MEMORY_TICKS
                    if fresh else None}

    def _recent_build_failures(self, tick: int) -> dict[str, Any]:
        """Failure memory for the context: every type with a fresh failure.

        B.2: the planner must see why a type produces no construction (its
        work keeps losing orders/sites and the engine suppresses re-injection
        until the memory expires) so it can choose another type or zone.
        """
        out: dict[str, Any] = {}
        for typ in sorted(self._build_failures):
            fresh = self._fresh_failures(typ, tick)
            if fresh:
                out[typ] = self._failure_view(typ, tick)
        return out

    def note_v1_state(self, config: dict[str, Any], allow_risky: bool) -> None:
        """Record the live v1 output fields for the separate comparison."""
        self._current_v1 = {"attack_group": config.get("attack_group"),
                            "factory_queue": config.get("factory_queue"),
                            "max_builders": config.get("max_builders"),
                            "risk": allow_risky}

    def step(self, observation: dict[str, Any],
             events: list[dict[str, Any]] | None = None,
             queues: dict[int, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
        """One engine step: world update, emergency, planning, arbitration, apply.

        Returns the step result with journal records; never blocks on the LLM.
        """
        records: list[dict[str, Any]] = []
        snapshot = self.world.update(observation, events, queues)
        # B.2: observe the executor's build tasks (failure memory + injected
        # task lifecycle with real coordinates) before this step's plan is
        # applied; the executor state is the one the previous orders produced.
        records.extend(self._observe_build_tasks(snapshot))
        game_over = bool((snapshot.get("game") or {}).get("game_over"))
        if game_over:
            self._game_over = True
        critical = self._detect_critical(snapshot)
        if set(critical) & STALE_TRIGGERS:
            self._critical_tick = snapshot["tick"]
        emergency = self._emergency_guard(snapshot, critical)
        if emergency is not None:
            records.append({"kind": "v2_emergency",
                            "data": {"tick": snapshot["tick"], **emergency}})
            self.logger(f"v2: emergency {emergency['trigger']} @ tick {snapshot['tick']}")

        plan, source, plan_id = self._plan_lifecycle(snapshot, critical, records)
        arbitration = self._arbitrate(plan, plan_id, snapshot)

        # C.1/C.2: the plan-driven managers propose orders from the validated
        # plan (production re-routes the factory queues; army executes
        # stance/reserve/counterattack with recall).  They never wait for the
        # LLM and never order an attack at an invisible unit; the runner merges
        # them with the v1 executor's actions (one owner per unit).
        manager_orders: list = []
        prod_active = False
        self._commander_restrict_remote = False
        if plan is not None and not self._game_over:
            manager_orders, manager_records, prod_active, self._commander_restrict_remote = self._plan_manager_orders(
                plan, plan_id, snapshot, emergency, critical, queues or {}, arbitration)
            records.extend(manager_records)

        apply_result: dict[str, Any] = {"config": None, "risk": None, "tasks_created": [],
                                        "tasks_cancelled": [], "production_targets": []}
        if plan is not None and not self._game_over:
            apply_result = self._apply(plan, plan_id, snapshot, arbitration, emergency,
                                       prod_active=prod_active,
                                       restrict_remote=self._commander_restrict_remote)
            records.extend(apply_result.pop("records", []))

        self._last_snapshot = snapshot
        applied_tick = self._active_plan_applied_tick
        age = snapshot["tick"] - applied_tick if type(applied_tick) is int else None
        if source == "llm":
            plan_class = "fresh_llm" if age == 0 else "llm_extension"
        elif source == "fallback_fixed":
            plan_class = "fallback"
        else:
            plan_class = "fixed"
        step_record = {
            "tick": snapshot["tick"], "seq": snapshot["seq"],
            "plan_id": plan_id, "plan_source": source,
            "plan_class": plan_class, "plan_age_ticks": age,
            "phase": (plan or {}).get("phase"), "objective": (plan or {}).get("objective"),
            "stance": ((plan or {}).get("army") or {}).get("stance"),
            "emergency": emergency is not None,
            "commander_mode": self.commander_manager.mode,
            "config": apply_result.get("config"), "risk": apply_result.get("risk"),
            "tasks_created": apply_result.get("tasks_created"),
            "tasks_cancelled": apply_result.get("tasks_cancelled"),
            "arbitration": arbitration,
            "snapshot": {"tick": snapshot["tick"], "active_tick": snapshot["active_tick"],
                         "commander_health": (snapshot.get("commander") or {}).get("health"),
                         "threats": len(snapshot.get("threats") or []),
                         "enemies_visible": sum(1 for record in (snapshot.get("enemies") or {}).values()
                                                if record.get("status") == "visible"),
                         "metal": ((snapshot.get("economy") or {}).get("metal") or {}).get("amount"),
                         "energy": ((snapshot.get("economy") or {}).get("energy") or {}).get("amount")},
        }
        records.insert(0, {"kind": "v2_step", "data": step_record})
        return {"snapshot": snapshot, "plan": plan, "plan_source": source,
                "plan_id": plan_id, "emergency": emergency, "apply": apply_result,
                "arbitration": arbitration, "records": records,
                "manager_orders": manager_orders, "production_manager_active": prod_active}

    # ------------------------------------------------------------------ C managers
    def _plan_manager_orders(self, plan: dict[str, Any], plan_id: str | None,
                             snapshot: dict[str, Any], emergency: dict[str, Any] | None,
                             critical: list[str], queues: dict[int, Any],
                             arbitration: dict[str, Any]) -> tuple[list, list[dict[str, Any]], bool, bool]:
        """Run the production, army and commander managers.

        Returns ``(orders, records, prod_active, restrict_remote)``.
        ``restrict_remote`` limits plan-injected construction outside the base
        zone (retreat/recovery/emergency or a threat near the commander).

        ``prod_active`` is True when the production manager took the factory
        queues: the engine then zeroes the ``factory_queue`` knob so the v1
        executor issues no competing factory order (one owner per factory).
        """
        records: list[dict[str, Any]] = []
        orders: list = []
        if plan is None or plan_id is None:
            return orders, records, False, False
        config = plan_to_v1_config(plan)
        prod_orders, prod_journal, prod_active = self.production_manager.plan_orders(
            snapshot=snapshot, plan=plan, catalog=self.catalog, executor=self.executor,
            queues=queues, arbiter=self.arbiter, plan_id=plan_id,
            depth=config["factory_queue"], tick=snapshot["tick"])
        for entry in prod_journal:
            records.append({"kind": "v2_manager", "data": {"tick": snapshot["tick"],
                                                           "plan_id": plan_id,
                                                           "plan_source": self._plan_source,
                                                           **entry}})
        orders.extend(prod_orders)
        base = getattr(self.executor, "base", None)
        base_zone = self.world.zone_of(base) if base else None
        army_orders, army_journal = self.army_manager.plan_orders(
            snapshot=snapshot, plan=plan, executor=self.executor, queues=queues,
            arbiter=self.arbiter, plan_id=plan_id, tick=snapshot["tick"],
            catalog=self.catalog, base_zone=base_zone, emergency=emergency, critical=critical)
        for entry in army_journal:
            records.append({"kind": "v2_manager", "data": {"tick": snapshot["tick"],
                                                           "plan_id": plan_id,
                                                           "plan_source": self._plan_source,
                                                           **entry}})
        orders.extend(army_orders)
        claimed_units = {unit for order in orders for unit in order.units}
        commander_orders, commander_journal, restrict_remote = self.commander_manager.plan_orders(
            snapshot=snapshot, plan=plan, executor=self.executor, queues=queues,
            arbiter=self.arbiter, plan_id=plan_id, tick=snapshot["tick"],
            catalog=self.catalog, base_zone=base_zone, emergency=emergency,
            critical=critical, already_claimed=claimed_units)
        for entry in commander_journal:
            records.append({"kind": "v2_manager", "data": {"tick": snapshot["tick"],
                                                            "plan_id": plan_id,
                                                            "plan_source": self._plan_source,
                                                            **entry}})
        orders.extend(commander_orders)
        return orders, records, prod_active, restrict_remote

    def merge_manager_orders(self, v1_actions: list, manager_orders: list,
                             tick: int | None = None) -> tuple[list, list[dict[str, Any]]]:
        """Resolve v1/manager ownership for one step; return (actions, records)."""
        records: list[dict[str, Any]] = []
        merged = merge_orders(v1_actions, manager_orders, records, tick=tick)
        return merged, records

    # ------------------------------------------------------------------ critical
    def _detect_critical(self, snapshot: dict[str, Any]) -> list[str]:
        """Replan/critical triggers derived from the snapshot transition."""
        critical: list[str] = []
        previous = self._last_snapshot
        commander = snapshot.get("commander") or {}
        prev_commander = (previous or {}).get("commander") or {}
        health = commander.get("health")
        prev_health = prev_commander.get("health")
        if type(health) in (int, float) and type(prev_health) in (int, float) and health < prev_health:
            critical.append("commander_damaged")
        if type(health) in (int, float) and health <= COMMANDER_CRITICAL_HEALTH:
            critical.append("commander_damaged")
        if previous is not None:
            prev_complete = (previous.get("construction") or {}).get("complete") or {}
            prev_factories = {name for name in prev_complete if name.endswith("LAB")}
            now_complete = set((snapshot.get("construction") or {}).get("complete") or {})
            if prev_factories and not (prev_factories & now_complete):
                critical.append("factory_destroyed")
            for record in (previous.get("enemies") or {}).values():
                if record.get("status") != "visible":
                    continue
                current = (snapshot.get("enemies") or {}).get(str(record.get("id")))
                if current is None or current.get("status") != "visible":
                    critical.append("enemy_withdrawal")
                    break
        if self._valid_until_tick >= 0 and snapshot["tick"] >= self._valid_until_tick:
            critical.append("plan_expired")
        return sorted(set(critical))

    def _emergency_guard(self, snapshot: dict[str, Any], critical: list[str]) -> dict[str, Any] | None:
        """Local, always-available commander rescue; independent of the LLM."""
        commander = snapshot.get("commander") or {}
        health = commander.get("health")
        if commander.get("status") not in (None, "active"):
            return {"trigger": "commander_lost", "detail": {"status": commander.get("status")}}
        if type(health) in (int, float) and health <= COMMANDER_CRITICAL_HEALTH:
            return {"trigger": "commander_critical_health",
                    "detail": {"health": health, "threshold": COMMANDER_CRITICAL_HEALTH}}
        if "commander_damaged" in critical:
            return {"trigger": "commander_damaged", "detail": {"health": health}}
        return None

    # ------------------------------------------------------------------ planning
    def _predicted_latency_ticks(self) -> int:
        """Expected request-to-arrival latency in game ticks (D.1).

        Mean of observed arrival latencies with a safety margin; before any
        observation the plan validity is the only scale, so the first lead
        is the whole validity (request as early as possible).  Tick-based,
        never wall time, so the same journal replays to the same prediction.
        """
        valid_ticks = (self.profile or {}).get("valid_ticks", 3600) if self.profile else 3600
        if not self._latency_ticks_history:
            return valid_ticks
        mean = sum(self._latency_ticks_history) / len(self._latency_ticks_history)
        return max(LEAD_MIN_TICKS, int(mean * LATENCY_SAFETY_FACTOR) + LEAD_MIN_TICKS)

    def _arrival_window_ticks(self) -> int:
        """Longest arrival latency (ticks) still accepted as applicable.

        At least ``valid_ticks`` (the historical strict rule, preserved
        before any latency history); afterwards the measured latency band,
        capped at ARRIVAL_WINDOW_MAX_FACTOR x validity.  Pace correction,
        not a plan extension: an accepted plan still expires ``valid_ticks``
        after arrival, and critical-change / re-validation checks still
        reject a response whose world has moved on.
        """
        valid_ticks = (self.profile or {}).get("valid_ticks", 3600) if self.profile else 3600
        if not self._latency_ticks_history:
            return valid_ticks
        predicted = int(sum(self._latency_ticks_history) / len(self._latency_ticks_history)
                        * LATENCY_SAFETY_FACTOR) + LEAD_MIN_TICKS
        return max(valid_ticks, min(int(valid_ticks * ARRIVAL_WINDOW_MAX_FACTOR), predicted))

    def _rejection_backoff_ticks(self) -> int:
        """Bounded retry delay after a rejection: the still-valid plan keeps
        executing; only the next request is delayed by this backoff."""
        return min(REJECTION_BACKOFF_MAX_TICKS,
                   REJECTION_BACKOFF_BASE_TICKS * (2 ** max(0, self._rejection_streak - 1)))

    def _record_rejection(self, *, reason: str, tick: int, plan_id: str | None,
                          details: dict[str, Any] | None = None) -> int:
        """Remember a rejection for the next context; return the retry tick."""
        self._rejection_streak += 1
        feedback: dict[str, Any] = {"reason": reason, "tick": tick, "plan_id": plan_id}
        if details:
            feedback["new_work_total"] = details.get("new_work_total")
            feedback["budget"] = details.get("budget")
            feedback["builders"] = details.get("builders")
            feedback["new_work"] = details.get("new_work")
            feedback["target_total"] = details.get("target_total")
            if isinstance(details.get("covered"), dict):
                feedback["covered_by_type"] = details["covered"].get("by_type")
        if reason == "insufficient_builders":
            feedback["hint"] = ("Reduce the summed NEW work across ALL construction "
                                "entries (same type in several zones shares one "
                                "covered count) to at most budget, or drop entries.")
        elif reason in SALVAGEABLE_CONSTRUCTION_REASONS:
            feedback["hint"] = ("Fix the construction entries only; the other "
                                "sections were kept. Re-check counts against "
                                "construction_options.covered_by_type.")
        self._last_rejection = feedback
        self._retry_pending = True
        return tick + self._rejection_backoff_ticks()

    def _plan_lifecycle(self, snapshot: dict[str, Any], critical: list[str],
                        records: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str, str | None]:
        tick = snapshot["tick"]
        # 1. Collect a finished in-flight response (non-blocking).
        if self._in_flight is not None and self._in_flight.done():
            self._collect_response(snapshot, records)
            self._in_flight = None
            self._in_flight_meta = None
        # 2. Replan need (D.1 predictive): no plan, expiry, an honoured
        #    critical trigger, or remaining validity has fallen to the
        #    predicted latency -- start early so a fresh plan arrives before
        #    the current one expires instead of falling back first.  Critical
        #    triggers bypass the request rate limit; predictive requests
        #    respect it.
        lead = min(self._predicted_latency_ticks(),
                   int((self.profile or {}).get("valid_ticks", 3600) * LEAD_MAX_FACTOR))
        critical_trigger = bool(set(critical) & (MANDATORY_TRIGGERS
                                                 | set((self._active_plan or {}).get("replan_on") or [])))
        needs_replan = (self._active_plan is None
                        or self._valid_until_tick <= tick
                        or critical_trigger
                        or self._retry_pending
                        or self._valid_until_tick - tick <= lead)
        if (self.planner == "llm" and needs_replan and not self._game_over
                and self._in_flight is None
                and (critical_trigger or tick >= self._next_request_tick)):
            self._start_request(snapshot, records)
        # 3. Use the active plan while it is valid.
        if self._active_plan is not None and self._valid_until_tick > tick:
            return self._active_plan, self._plan_source, self._active_plan_id
        # 4. Expire the old plan (recorded), then fall back to the fixed plan.
        #    The old plan's unstarted work is freed or transferred by
        #    _register_plan -- the replacing fallback plan's construction
        #    types decide which pending tasks keep their queue place (B.2,
        #    no cancel-then-reinject churn) -- so the old id must stay active
        #    until the fallback is registered.
        if self._active_plan is not None:
            was_llm = self._plan_source == "llm"
            records.append({"kind": "v2_plan_decision",
                            "data": {"tick": tick, "plan_id": self._active_plan_id,
                                     "status": "expired" if was_llm else "renewed",
                                     "reason": "plan_expired" if was_llm else "fixed_plan_renewed",
                                     "valid_until": self._valid_until_tick}})
            self._release_plan_claims()
        valid_ticks = (self.profile or {}).get("valid_ticks", 3600)
        fallback = fixed_plan(self.style, snapshot, catalog=self.catalog, zones=self.zones,
                              build_targets=self._build_targets(),
                              coverage=self._coverage(snapshot))
        source = "fallback_fixed" if self._plan_source == "llm" else "fixed"
        self._register_plan(fallback, source, tick=tick,
                            valid_until=tick + valid_ticks if self.profile else tick + 3600,
                            records=records)
        records.append({"kind": "v2_plan_decision",
                        "data": {"tick": tick, "plan_id": self._active_plan_id,
                                 "status": "fallback", "reason": source,
                                 "plan": fallback, "valid_until": self._valid_until_tick}})
        return fallback, source, self._active_plan_id

    def _start_request(self, snapshot: dict[str, Any], records: list[dict[str, Any]]) -> None:
        tick = snapshot["tick"]
        self._retry_pending = False
        # D.1: the profile interval is an upper bound on calm spacing, not a
        # gate -- the predictive lead in _plan_lifecycle decides when the
        # next request is due; here only a minimum gap prevents a storm.
        self._next_request_tick = tick + MIN_REQUEST_GAP_TICKS
        self._plan_counter += 1
        plan_id = f"v2p-{self._plan_counter:04d}"
        context = build_context(snapshot, style=self.style, plan_history=self._plan_history,
                                zones=self.zones, catalog=self.catalog, side=self.side,
                                current_v1=self._current_v1,
                                build_targets=self._build_targets(),
                                coverage=self._coverage(snapshot),
                                site_facts=self._site_facts_by_zone(snapshot),
                                build_failures=self._recent_build_failures(snapshot["tick"]),
                                planner_feedback=self._last_rejection)
        serialized = serialize_context(context)
        self.context_chars_last = len(serialized)
        context_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
        records.append({"kind": "v2_context",
                        "data": {"tick": tick, "plan_id": plan_id, "context": context,
                                 "v1_projection": context.get("v1_projection"),
                                 "context_hash": context_hash, "context_chars": len(serialized)}})
        records.append({"kind": "v2_plan_request",
                        "data": {"tick": tick, "plan_id": plan_id,
                                 "profile_version": (self.profile or {}).get("version"),
                                 "model": (self.profile or {}).get("model"),
                                 "requested_at_tick": tick}})
        profile = self.profile
        assert profile is not None
        # The builder count the context offered at request time: a plan can fit
        # this budget and still be rejected on arrival when the world changed
        # (a builder lost between request and response).  Recording it makes
        # that temporal mismatch visible in the journal without re-running.
        self._in_flight_meta = {"plan_id": plan_id, "requested_at_tick": tick,
                                "profile_version": profile.get("version"),
                                "profile_model": profile.get("model"),
                                "builders_at_request": self.world.builders_available(),
                                "arrival_window_ticks": self._arrival_window_ticks(),
                                "predicted_latency_ticks": self._predicted_latency_ticks()}
        self._in_flight = self._pool.submit(self.request_fn, profile, context)
        self.logger(f"v2: plan request {plan_id} @ tick {tick}")

    def _collect_response(self, snapshot: dict[str, Any],
                          records: list[dict[str, Any]]) -> None:
        tick = snapshot["tick"]
        meta = self._in_flight_meta or {}
        plan_id = meta.get("plan_id")
        requested_at = meta.get("requested_at_tick")
        arrival_latency = (tick - requested_at) if type(requested_at) is int else None

        def reject(reason: str, **extra: Any) -> None:
            """Record a rejection, keep any still-valid plan, schedule retry."""
            retry_at = self._record_rejection(reason=reason, tick=tick,
                                              plan_id=plan_id,
                                              details=extra.pop("deficit", None))
            data: dict[str, Any] = {"tick": tick, "plan_id": plan_id,
                                    "status": "rejected", "reason": reason,
                                    "arrival_latency_ticks": arrival_latency,
                                    "retry_at_tick": retry_at,
                                    "kept_plan_id": self._active_plan_id,
                                    "kept_valid_until": self._valid_until_tick
                                    if self._active_plan is not None else None,
                                    **extra}
            # A rejection never evicts a still-valid plan: it keeps
            # executing (kept_plan_id/kept_valid_until) until its own expiry.
            self._next_request_tick = retry_at
            records.append({"kind": "v2_plan_decision", "data": data})
            self.logger(f"v2: plan {plan_id} rejected ({reason})")

        try:
            raw, metrics = self._in_flight.result()
        except Exception as error:  # LLMError and transport failures: keep the match alive
            reject("llm_error", error=f"{type(error).__name__}: {error}"[:300], metrics=None)
            return
        if arrival_latency is not None:
            self._latency_ticks_history.append(arrival_latency)
            del self._latency_ticks_history[:-LATENCY_HISTORY_CAP]
        # Profile change: the response no longer belongs to this match's profile.
        current_version = (self.profile or {}).get("version")
        if (meta.get("profile_version") != current_version
                or meta.get("profile_model") != (self.profile or {}).get("model")):
            reject("profile_changed", expected=meta.get("profile_version"),
                   actual=current_version, metrics=metrics)
            return
        # A critical change after the request invalidates the stale answer.
        if type(requested_at) is int and requested_at < self._critical_tick:
            reject("stale_critical_change", metrics=metrics)
            return
        # Expired on arrival -- against the pace-adaptive arrival window
        # recorded at request time, not a fixed valid_ticks when the game
        # tick pace has been measured (see _arrival_window_ticks).  Without
        # latency history the window is exactly valid_ticks (strict).
        valid_ticks = (self.profile or {}).get("valid_ticks", 3600)
        arrival_window = meta.get("arrival_window_ticks") or valid_ticks
        if type(requested_at) is int and tick > requested_at + arrival_window:
            reject("expired_on_arrival", valid_ticks=valid_ticks,
                   arrival_window_ticks=arrival_window,
                   predicted_latency_ticks=meta.get("predicted_latency_ticks"),
                   metrics=metrics)
            return
        try:
            coverage = self._coverage(snapshot)
            plan = validate_plan(raw, catalog=self.catalog, zones=self.zones,
                                 builders_available=self.world.builders_available(),
                                 side=self.side,
                                 ready_combat=self.world.ready_combat_units(),
                                 coverage=coverage)
        except PlanError as error:
            # D.1 sectional salvage: a construction-only failure may keep
            # the plan's independent sections (priorities/production/army/
            # commander/phase) if -- and only if -- swapping in the
            # currently executing plan's construction re-validates whole
            # against the current world.  Any other failure rejects whole.
            if error.reason in SALVAGEABLE_CONSTRUCTION_REASONS and isinstance(raw, dict):
                salvaged = self._try_construction_salvage(
                    raw, coverage, tick, plan_id, records, error, metrics, meta)
                if salvaged:
                    return
            data: dict[str, Any] = {"tick": tick, "plan_id": plan_id,
                                    "status": "rejected", "reason": error.reason,
                                    "error": str(error)[:300],
                                    "proposal": _proposal_excerpt(raw),
                                    "metrics": metrics,
                                    "arrival_latency_ticks": arrival_latency}
            if error.details:
                data["deficit"] = error.details
            if error.reason == "insufficient_builders":
                data["builders_at_request"] = meta.get("builders_at_request")
                data["builders_now"] = self.world.builders_available()
            # _record_rejection via reject() would lose proposal/deficit
            # ordering; record here then journal the enriched data.
            retry_at = self._record_rejection(reason=error.reason, tick=tick,
                                              plan_id=plan_id,
                                              details=error.details)
            self._next_request_tick = retry_at
            data["retry_at_tick"] = retry_at
            data["kept_plan_id"] = self._active_plan_id
            data["kept_valid_until"] = (self._valid_until_tick
                                        if self._active_plan is not None else None)
            records.append({"kind": "v2_plan_decision", "data": data})
            self.logger(f"v2: plan {plan_id} rejected ({error.reason})")
            return
        self._rejection_streak = 0
        self._last_rejection = None
        self._retry_pending = False
        self._last_llm_construction = plan.get("construction")
        self._register_plan(plan, "llm", plan_id=plan_id, tick=tick,
                            valid_until=tick + valid_ticks, records=records)
        records.append({"kind": "v2_plan_decision",
                        "data": {"tick": tick, "plan_id": plan_id, "status": "accepted",
                                 "plan": plan, "valid_until": self._valid_until_tick,
                                 "arrival_latency_ticks": arrival_latency,
                                 "metrics": metrics}})
        self.logger(f"v2: plan {plan_id} accepted @ tick {tick}")

    def _try_construction_salvage(self, raw: dict[str, Any],
                                  coverage: Any, tick: int, plan_id: str | None,
                                  records: list[dict[str, Any]], original: PlanError,
                                  metrics: dict[str, Any] | None,
                                  meta: dict[str, Any]) -> bool:
        """Accept a plan whose only fault is its construction section.

        Donor construction, in order: the currently executing plan's
        construction (by definition applicable a moment ago), then a fresh
        fixed plan for this snapshot.  The merged plan must pass the full
        validator against the current world -- sections are independent
        levers, but compatibility (phase/commander/army consistency, builder
        budget) is re-proven, never assumed.  Returns True when accepted.
        """
        # Only a previously ACCEPTED LLM plan is a donor: salvaging from
        # the initial/fixed plan would silently turn the first LLM answer
        # into fixed construction and mask the model's budget mistake.
        donors: list[tuple[str, Any]] = []
        if self._last_llm_construction is not None:
            donors.append(("previous_llm_plan", self._last_llm_construction))
        seen: set[str] = set()
        for source, construction in donors:
            key = json.dumps(construction, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            merged = dict(raw)
            merged["construction"] = construction
            try:
                plan = validate_plan(merged, catalog=self.catalog, zones=self.zones,
                                     builders_available=self.world.builders_available(),
                                     side=self.side,
                                     ready_combat=self.world.ready_combat_units(),
                                     coverage=coverage)
            except PlanError:
                continue
            self._rejection_streak = 0
            self._last_rejection = None
            self._retry_pending = False
            self._last_llm_construction = plan.get("construction")
            valid_ticks = (self.profile or {}).get("valid_ticks", 3600)
            self._register_plan(plan, "llm", plan_id=plan_id, tick=tick,
                                valid_until=tick + valid_ticks, records=records)
            salvage_data: dict[str, Any] = {"tick": tick, "plan_id": plan_id,
                                     "status": "accepted", "plan": plan,
                                     "valid_until": self._valid_until_tick,
                                     "metrics": metrics,
                                     "salvaged_construction": True,
                                     "salvage_reason": original.reason,
                                     "salvage_error": str(original)[:300],
                                     "construction_source": source,
                                     "rejected_proposal": _proposal_excerpt(raw)}
            if original.details:
                salvage_data["deficit"] = original.details
            if original.reason == "insufficient_builders":
                salvage_data["builders_at_request"] = meta.get("builders_at_request")
                salvage_data["builders_now"] = self.world.builders_available()
            records.append({"kind": "v2_plan_decision", "data": salvage_data})
            self.logger(f"v2: plan {plan_id} accepted with salvaged construction ({source})")
            return True
        return False

    def _register_plan(self, plan: dict[str, Any], source: str, *, tick: int,
                       valid_until: int, plan_id: str | None = None,
                       records: list[dict[str, Any]] | None = None) -> None:
        if plan_id is None:
            self._plan_counter += 1
            plan_id = f"v2p-{self._plan_counter:04d}"
        previous_id = self._active_plan_id
        if previous_id is not None and previous_id != plan_id:
            # A replaced plan stops owning its reservations and its unstarted
            # work; the preemption is observable (arbiter events, records).
            # The cancellation is journalled like the _apply path: an unstarted
            # task of a replaced plan must not disappear silently (the control
            # battle's v2build-0006/0008/0009 vanished here without records).
            # B.2: pending work the replacing plan asks for too is transferred
            # (ownership only -- the task keeps its queue place and keeps
            # counting towards the target) instead of being cancelled and
            # re-injected a step later under a new id (pointless repetition).
            self.arbiter.release(f"plan:{previous_id}")
            transfer_types = {str(entry.get("type", "")).upper()
                              for entry in plan.get("construction") or []
                              if isinstance(entry, dict)}
            cancelled, transferred = self._cancel_injections_for(plan_id,
                                                                 transfer_types=transfer_types)
            if (cancelled or transferred) and records is not None:
                records.append({"kind": "v2_construction",
                                "data": {"tick": tick, "plan_id": previous_id,
                                         "created": [], "cancelled": cancelled,
                                         "transferred": transferred,
                                         "production_targets": [], "deduped_existing": {}}})
        self._active_plan = plan
        self._active_plan_id = plan_id
        self._plan_source = source
        self._valid_until_tick = valid_until
        self._active_plan_applied_tick = tick
        self._plan_history.insert(0, {"plan_id": plan_id, "tick": tick,
                                      "phase": plan["phase"], "objective": plan["objective"],
                                      "priorities": plan["priorities"], "source": source,
                                      "valid_until": valid_until})
        del self._plan_history[3:]

    def _build_targets(self) -> dict[str, str] | None:
        """Resolve v1 construction roles to concrete types via the executor."""
        role_types = getattr(self.executor, "role_types", None)
        if not isinstance(role_types, dict):
            return None
        return {role: str(typ) for role, typ in role_types.items() if isinstance(typ, str)}

    def _active_construction_tasks(self) -> list[Any]:
        """Live construction tasks: injected and executor-native, pending/assigned."""
        tasks = getattr(self.executor, "tasks", None)
        if not isinstance(tasks, dict):
            return []
        return [task for task in tasks.values()
                if getattr(task, "status", None) in ("pending", "assigned")]

    def _coverage(self, snapshot: dict[str, Any]) -> ConstructionCoverage:
        """What the world already covers toward construction targets.

        The one accounting shared by context, validator, arbiter and executor
        (:class:`~autonomind.v2plan.ConstructionCoverage`): completed and
        in-progress structures of this side plus live construction tasks, a
        foundation and its assigned task counted once.  ``snapshot`` is the
        state the plan is judged against -- at request time for the context,
        at arrival for the validator/arbiter/executor (the world may have
        changed in between; the rejection carries both builder counts).
        """
        catalog = self.catalog
        is_structure = None
        if catalog:
            def is_structure(typ: str) -> bool:
                return is_structure_type(catalog, typ)
        return ConstructionCoverage((snapshot.get("own") or {}).values(),
                                    self._active_construction_tasks(),
                                    zone_of=self.world.zone_of,
                                    is_structure=is_structure)

    def _site_facts_by_zone(self, snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Per-zone placement facts for the context (B.2).

        Reads the executor's own siting state (read-only ``site_facts``) and
        maps every point to the context's zone space, then adds the realized
        structures per zone from the snapshot.  The availability verdict is
        evidence-based, never a guess:

        - a zone with no metal deposits and no realized structure is
          unavailable -- the frozen v1 executor sites most roles near the
          base and metal roles at deposits, so there is nothing here to
          build and nothing was ever built here (the fix2 series: the far
          zones requested by the model received no structure in any battle);
        - a zone whose every metal deposit is contested (an enemy hold or a
          hazard within the executor's contested radius) with no realized
          structure is unavailable -- sites there lose orders (the fix2
          series' contested metal area);
        - otherwise the zone is available.
        """
        facts = getattr(self.executor, "site_facts", None)
        if not callable(facts):
            return {}
        try:
            raw = facts()
        except Exception:  # a read-only diagnostic must never break the step
            return {}
        if not isinstance(raw, dict):
            return {}
        zones: dict[str, dict[str, Any]] = {}

        def zone_of_point(point) -> str | None:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                return None
            try:
                return self.world.zone_of((point[0], point[-1]))
            except (TypeError, ValueError, IndexError):
                return None

        for zone in self.zones:
            zones[zone] = {"metal_sites": 0, "blocked_sites": 0, "hazard_sites": 0,
                           "contested_sites": 0, "realized": 0, "available": True,
                           "note": None}
        metal_points = [p for p in (raw.get("metal_sites") or []) if zone_of_point(p)]
        risky_points = [p for p in (raw.get("enemy_holds") or []) + (raw.get("hazard_points") or [])
                        if isinstance(p, (list, tuple)) and len(p) >= 2]
        for point in metal_points:
            zone = zone_of_point(point)
            if zone is None:
                continue
            zones[zone]["metal_sites"] += 1
            near_risk = any(
                (float(point[0]) - float(risk[0])) ** 2
                + (float(point[-1]) - float(risk[-1])) ** 2 <= _CONTESTED_RADIUS_SQ
                for risk in risky_points)
            if near_risk:
                zones[zone]["contested_sites"] += 1
        for key, field in (("blocked_points", "blocked_sites"),
                           ("hazard_points", "hazard_sites")):
            for point in raw.get(key) or []:
                zone = zone_of_point(point)
                if zone is not None:
                    zones[zone][field] += 1
        for record in (snapshot.get("own") or {}).values():
            if record.get("status") != "active":
                continue
            build = record.get("build")
            if not (type(build) in (int, float) and build > 0):
                continue
            zone = zone_of_point(record.get("position"))
            if zone is not None and zone in zones:
                zones[zone]["realized"] += 1
        for zone, item in zones.items():
            if item["realized"] > 0:
                continue  # structures stand here: the zone takes construction
            if item["metal_sites"] == 0:
                item["available"] = False
                item["note"] = ("no metal deposits observed and nothing built here; "
                                "the executor sites most structures near the base and "
                                "metal structures at deposits -- a target in this zone "
                                "is not realised here")
            elif item["contested_sites"] >= item["metal_sites"]:
                item["available"] = False
                item["note"] = ("every observed metal deposit is contested or hazardous "
                                "and nothing was built here; sites lose orders -- prefer "
                                "another zone")
        return zones

    # ------------------------------------------------------------------ arbitration
    def _arbitrate(self, plan: dict[str, Any] | None, plan_id: str | None,
                   snapshot: dict[str, Any]) -> dict[str, Any]:
        if plan is None or plan_id is None:
            return {"claims": {}, "preemptions": 0, "deferred": [], "accepted": []}
        # A known builder count is passed as-is: zero builders mean zero
        # construction budget (the plan's entries are deferred, not guessed).
        # The budget is charged with the NEW work each entry implies -- the
        # unified deficit calculation against the arrival state, the same
        # numbers the validator checked and the executor will inject.
        accepted, deferred = arbitrate_construction(
            plan, self.arbiter, plan_id,
            builders_available=self.world.builders_available(),
            coverage=self._coverage(snapshot))
        return {"claims": self.arbiter.summary()["claims"],
                "preemptions": len(self.arbiter.events),
                "deferred": deferred,
                "accepted": [f"{entry['type']}@{entry['zone']}" for entry in accepted]}

    def _release_plan_claims(self) -> None:
        if self._active_plan_id is not None:
            self.arbiter.release(f"plan:{self._active_plan_id}")

    # ------------------------------------------------------------------ execution
    def _apply(self, plan: dict[str, Any], plan_id: str, snapshot: dict[str, Any],
               arbitration: dict[str, Any], emergency: dict[str, Any] | None,
               prod_active: bool = False, restrict_remote: bool = False) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        # The coverage and the new-work total are computed once and shared:
        # the validator charged them, the arbiter reserved them, the executor
        # injects them, and the max_builders knob now reads the same number
        # instead of the target sum (a target of 11 over 7 covered is 4 units
        # of work -- the fix2 report's residual limitation 6).
        coverage = self._coverage(snapshot)
        _per_entry, new_work_by_type = construction_new_work(plan.get("construction") or [],
                                                             coverage)
        config = plan_to_v1_config(plan,
                                   new_work_total=sum(new_work_by_type.values()))
        risk = config["risk"]
        if emergency is not None or plan["phase"] in ("emergency_defense", "retreat"):
            risk = False  # emergency and retreat never permit risky actions
        accepted_keys = set(arbitration.get("accepted") or [])
        tasks_created: list[str] = []
        production_targets: list[str] = []
        deduped_existing: dict[str, int] = {}
        zone_outcomes: list[dict[str, Any]] = []
        suppressed_types: dict[str, Any] = {}
        # Per-step cleanup of leftover buckets of older plans; the transfer of
        # same-type work happens at plan replacement (_register_plan).
        tasks_cancelled, _tasks_transferred = self._cancel_injections_for(plan_id)
        if self.executor is not None:
            # C.1: while the production manager owns the factory queues, the v1
            # executor must not issue a competing factory order -- zeroing the
            # factory_queue knob makes v1's _factory_orders skip every factory
            # (one owner per factory).  The manager's own orders carry the plan
            # shares; the knob value is preserved for the v1-fallback path.
            factory_queue = 0 if prod_active else config["factory_queue"]
            # The journal must show the knob the executor ACTUALLY received
            # (zeroed while the production manager owns the queues), not the
            # plan mapping's value.
            config["factory_queue"] = factory_queue
            self.executor.config.update({"attack_group": config["attack_group"],
                                         "factory_queue": factory_queue,
                                         "max_builders": config["max_builders"]})
            self.executor.allow_risky_actions = risk
            (tasks_created, production_targets, deduped_existing,
             zone_outcomes, suppressed_types) = self._apply_construction(
                plan, snapshot, accepted_keys, plan_id, coverage=coverage,
                restrict_remote=restrict_remote,
                base_zone=(self.world.zone_of(self.executor.base)
                           if getattr(self.executor, "base", None) else None))
        apply_result = {"config": config, "risk": risk, "tasks_created": tasks_created,
                        "tasks_cancelled": tasks_cancelled,
                        "production_targets": production_targets,
                        "suppressed_construction": suppressed_types, "records": records}
        if (tasks_created or tasks_cancelled or production_targets or deduped_existing
                or zone_outcomes or suppressed_types) \
                and self.executor is not None:
            records.append({"kind": "v2_construction",
                            "data": {"tick": snapshot["tick"], "plan_id": plan_id,
                                     "created": tasks_created, "cancelled": tasks_cancelled,
                                     "production_targets": production_targets,
                                     "deduped_existing": dict(sorted(deduped_existing.items())),
                                      "zone_outcome": zone_outcomes,
                                      "suppressed": dict(sorted(suppressed_types.items())),
                                      "coverage": coverage.view()}})
        return apply_result

    def _live_injected_tasks(self) -> list[tuple[str, str]]:
        """(task_id, unit_type) of injected tasks still pending or assigned."""
        tasks = getattr(self.executor, "tasks", None)
        if not isinstance(tasks, dict):
            return []
        result = []
        for bucket in self._injected.values():
            for task_id in bucket:
                task = tasks.get(task_id)
                if task is not None and task.status in ("pending", "assigned"):
                    result.append((task_id, task.unit_type))
        return result

    def _apply_construction(self, plan: dict[str, Any], snapshot: dict[str, Any],
                            accepted_keys: set[str], plan_id: str,
                            coverage: ConstructionCoverage | None = None,
                            restrict_remote: bool = False,
                            base_zone: str | None = None) -> tuple[list[str], list[str], dict[str, int], list[dict[str, Any]], dict[str, Any]]:
        """Inject plan-directed construction tasks into the v1 task system.

        Only entries the arbiter accepted are injected.  The plan's ``count``
        is the TARGET total including what is already built or started, and
        the accounting is per unit type: the v1 executor sites structures by
        its own rules, so a target is realised near the base regardless of
        the zone label (zone fidelity is a stage-4 executor concern).  Live
        injected tasks count towards the target, so a repeated plan never
        duplicates an order; a lost task (builder gone, order wiped) is
        replaced up to the target.

        B.2 adds two observability/safety layers on top:

        - a type whose construction recently failed (BUILD_FAILURE_REASONS,
          FAILURE_SUPPRESS_COUNT fresh failures within FAILURE_MEMORY_TICKS)
          is not re-injected -- the failure detail is journalled and shown in
          the context, and the suppression expires with the memory (bounded,
          never a permanent block; executor-native needs-driven tasks keep
          running either way);
        - every accepted entry carries a zone outcome: the target, what the
          coverage already holds in the requested zone and elsewhere (the
          real placement), the new work charged, how much was injected and
          why an entry produced nothing -- «фактическое размещение» becomes
          measurable per entry per battle.

        Returns ``(created, production, deduped, zone_outcomes, suppressed)``.
        """
        created: list[str] = []
        production: list[str] = []
        deduped: dict[str, int] = {}
        zone_outcomes: list[dict[str, Any]] = []
        suppressed: dict[str, Any] = {}
        role_by_type: dict[str, str] = {}
        role_types = getattr(self.executor, "role_types", None)
        # The executor fills role_types on its first decide(); before that a
        # construction type is "not yet known", not "not a structure" — the
        # entry is retried on a later step instead of being mislabelled a
        # production target.
        roles_known = isinstance(role_types, dict) and bool(role_types)
        if roles_known:
            for role, typ in role_types.items():
                if isinstance(typ, str):
                    role_by_type[typ.upper()] = role
        # Per-type target and current stock (structures anywhere + live tasks).
        type_target: dict[str, int] = {}
        for entry in plan.get("construction") or []:
            type_target[entry["type"]] = type_target.get(entry["type"], 0) + entry["count"]
        live_by_type: dict[str, int] = {}
        for _task_id, typ in self._live_injected_tasks():
            live_by_type[typ] = live_by_type.get(typ, 0) + 1
        # The executor's own tasks (needs-driven build-*, never injected here)
        # are work towards the same target: a plan asking for a lab while the
        # executor already rebuilds one must not spawn a competing duplicate.
        # Without this the two task sources duplicate the same type and fight
        # over the few builders (control battle 2026-12-28: executor lab
        # rebuilds and three LLM-plan ARMLAB injections competed for the single
        # surviving builder until four tasks failed on attempt limits).
        # Injected tasks are excluded here: they are already counted via
        # ``live_by_type``.
        executor_active_by_type: dict[str, int] = {}
        tasks = getattr(self.executor, "tasks", None)
        if isinstance(tasks, dict):
            injected_ids = {task_id for bucket in self._injected.values()
                            for task_id in bucket}
            for task_id, task in tasks.items():
                if task_id in injected_ids:
                    continue
                if task.status in ("pending", "assigned"):
                    typ = str(getattr(task, "unit_type", "") or "")
                    if typ:
                        executor_active_by_type[typ] = executor_active_by_type.get(typ, 0) + 1
        # The unified coverage accounting (ConstructionCoverage): completed
        # and in-progress structures plus live tasks, a foundation and its
        # still-assigned task counted once -- the same numbers the validator
        # charged and the arbiter reserved against.  The old three-way sum
        # counted a rising structure and its task twice, under-filling targets
        # (a target of 3 with one rising frame and one pending task read as
        # fully covered and injected nothing).
        if coverage is None:
            coverage = self._coverage(snapshot)
        per_entry_new, deficit = construction_new_work(plan.get("construction") or [], coverage)
        # The dedup record keeps its meaning -- how much of a target the
        # executor's OWN active tasks already cover (structures and injected
        # tasks subtracted first) -- so the journal shows why no task was
        # injected for a type the executor already works on.
        structures_by_type: dict[str, int] = {}
        for record in (snapshot.get("own") or {}).values():
            if record.get("status") != "active":
                continue
            build = record.get("build")
            if build == 100 or (type(build) in (int, float) and build > 0):
                typ = str(record.get("type", ""))
                structures_by_type[typ] = structures_by_type.get(typ, 0) + 1
        for typ, target in type_target.items():
            covered = min(executor_active_by_type.get(typ, 0),
                          max(0, target - structures_by_type.get(typ, 0) - live_by_type.get(typ, 0)))
            if covered:
                deduped[typ] = covered
        # Sector availability (evidence-based, read-only): a metal entry in
        # a sector whose deposits are all contested/absent is not injected
        # -- the sector is reported unavailable instead of burning a task
        # that the executor would fail.  Other roles still attempt their
        # zoned site search, but the verdict is recorded on the outcome.
        zone_facts = self._site_facts_by_zone(snapshot) if snapshot.get("own") else {}
        builders = self.world.builders_available()
        live_injected = len(self._live_injected_tasks())
        injected_cap = builders * INJECTED_TASKS_PER_BUILDER if builders > 0 else None
        for entry_index, entry in enumerate(plan.get("construction") or []):
            key = f"{entry['type']}@{entry['zone']}"
            if key not in accepted_keys:
                continue
            typ = entry["type"]
            entry_new_work = (per_entry_new[entry_index]
                              if entry_index < len(per_entry_new) else entry["count"])
            covered_total = coverage.by_type.get(typ, 0)
            covered_in_zone = coverage.by_type_zone.get((typ, entry["zone"]), 0)
            outcome: dict[str, Any] = {"type": typ, "zone": entry["zone"],
                                       "target": entry["count"],
                                       "covered_in_zone": covered_in_zone,
                                       "covered_elsewhere": max(0, covered_total - covered_in_zone),
                                       "new_work": entry_new_work, "injected": 0,
                                       "suppressed": None}
            zone_outcomes.append(outcome)
            if restrict_remote and base_zone is not None and entry["zone"] != base_zone:
                # C.3: while the commander is retreating/recovering or a
                # threat is near him, plan-injected work outside the base
                # zone is not started -- reported, never silently moved.
                outcome["blocked_reason"] = "remote_build_limited_by_commander"
                outcome["commander_mode"] = self.commander_manager.mode
                continue
            role = role_by_type.get(typ)
            if role is None:
                if not roles_known:
                    continue  # executor not initialised yet; retry later
                # Not a structure role: record the production intent once.
                already = self._production_claimed.get(typ, 0)
                target = type_target.get(typ, entry["count"])
                if target > already:
                    production.extend([typ] * (target - already))
                    self._production_claimed[typ] = target
                continue
            zone_fact = zone_facts.get(entry["zone"]) or {}
            if zone_fact.get("available") is False:
                outcome["unavailable"] = zone_fact.get("note")
                if role == "metal":
                    # Deposit-based: no usable deposit in this sector means
                    # no task can be sited there -- report it, do not queue
                    # a doomed task (no silent substitution into another
                    # sector: the zone is carried on the task).
                    continue
            if self._failure_suppressed(typ, snapshot["tick"]):
                # B.2: this type keeps losing orders/sites -- do not burn
                # more builders on it while the failure memory is fresh.
                outcome["suppressed"] = self._failure_view(typ, snapshot["tick"])
                suppressed[typ] = outcome["suppressed"]
                continue
            to_create = min(deficit.get(typ, 0), entry["count"], 4)  # bounded per step
            if injected_cap is not None:
                room = injected_cap - live_injected
                if room <= 0:
                    outcome["blocked_reason"] = "injected_task_cap"
                    continue
                to_create = min(to_create, room)
            if to_create <= 0:
                continue
            bucket = self._injected.setdefault(plan_id, {})
            for _ in range(to_create):
                self._task_counter += 1
                task_id = f"v2build-{self._task_counter:04d}"
                self.executor.tasks[task_id] = BuildTask(
                    task_id, role, typ, snapshot["tick"], zone=entry["zone"],
                    updated_tick=snapshot["tick"])
                bucket[task_id] = key
                created.append(task_id)
            live_injected += to_create
            outcome["injected"] = to_create
            deficit[typ] = deficit.get(typ, 0) - to_create
        return created, production, deduped, zone_outcomes, suppressed

    def _cancel_injections_for(self, keep_plan_id: str | None,
                               transfer_types: set[str] | None = None) -> tuple[list[str], list[str]]:
        """Free pending work of replaced plans; keep the current plan's tasks.

        Assigned tasks keep their builder (the OA order already exists and
        completes naturally) and stay tracked as live work; pending tasks of
        a replaced plan are freed.  The cancellation is recorded for
        observability (a preemption, not a silent drop).

        B.2 removes the churn: a pending task whose type the replacing plan
        asks for too is TRANSFERRED to the replacing plan's bucket instead of
        being cancelled and re-injected a step later (the fix2 series
        cancelled 24 pending tasks in one battle and re-created the same work
        under new ids -- pointless repetition and duplicate task traffic).
        The transferred task keeps its place in the executor queue and keeps
        counting towards the target through the coverage accounting; only its
        ownership changes.  Returns ``(cancelled, transferred)``.
        """
        cancelled: list[str] = []
        transferred: list[str] = []
        tasks = getattr(self.executor, "tasks", None)
        transfer_types = {str(typ).upper() for typ in (transfer_types or ())}
        for plan_id, bucket in list(self._injected.items()):
            if plan_id == keep_plan_id:
                continue
            for task_id in list(bucket):
                task = tasks.get(task_id) if isinstance(tasks, dict) else None
                if task is None:
                    del bucket[task_id]  # already gone from the executor
                elif (task.status == "pending"
                      and str(getattr(task, "unit_type", "") or "").upper() in transfer_types
                      and keep_plan_id is not None):
                    self._injected.setdefault(keep_plan_id, {})[task_id] = bucket.pop(task_id)
                    transferred.append(task_id)
                elif task.status == "pending":
                    del tasks[task_id]
                    del bucket[task_id]
                    cancelled.append(task_id)
                # assigned tasks stay in the bucket: they remain live work
            if not bucket:
                del self._injected[plan_id]
        return cancelled, transferred

    # ------------------------------------------------------------------ observability
    def state(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "planner": self.planner,
                "plan_id": self._active_plan_id, "plan_source": self._plan_source,
                "valid_until": self._valid_until_tick,
                "in_flight": self._in_flight is not None,
                "commander_mode": self.commander_manager.mode,
                "arbitration": self.arbiter.summary()}


def replay_v2_decisions(path: Any) -> dict[str, Any]:
    """Offline check: reproduce the applied-plan sequence from a v2 journal.

    Reads one JSONL journal and returns the sequence of requested/applied/
    rejected plans, fallbacks and emergencies without calling the model
    (architecture: «Офлайн-проверка LLM воспроизводит решения по записи»).
    Each applied plan is re-validated against the closed schema (structure
    only; catalogue feasibility needs the stand's game data).
    """
    from pathlib import Path
    from .report import read_trace
    records = read_trace(Path(path))
    applied: list[dict[str, Any]] = []
    requested: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    expired: list[dict[str, Any]] = []
    fallbacks: list[dict[str, Any]] = []
    emergencies: list[dict[str, Any]] = []
    game_over_tick: int | None = None
    orders_after_game_over: list[int] = []
    schema_violations: list[dict[str, Any]] = []
    for record in records:
        kind, data = record.get("kind"), record.get("data") or {}
        if kind == "v2_plan_request":
            requested.append({"tick": data.get("tick"), "plan_id": data.get("plan_id"),
                              "profile_version": data.get("profile_version")})
        elif kind == "v2_plan_decision":
            status = data.get("status")
            entry = {"tick": data.get("tick"), "plan_id": data.get("plan_id"),
                     "reason": data.get("reason"), "valid_until": data.get("valid_until")}
            if status == "accepted":
                plan = data.get("plan")
                try:
                    validate_plan(plan)  # schema-level re-check, no catalogue
                except PlanError as error:
                    schema_violations.append({"tick": entry["tick"], "plan_id": entry["plan_id"],
                                              "reason": error.reason})
                applied.append({**entry, "phase": (plan or {}).get("phase"),
                                "objective": (plan or {}).get("objective"), "source": "llm"})
            elif status == "fallback":
                plan = data.get("plan")
                try:
                    validate_plan(plan)
                except PlanError as error:
                    schema_violations.append({"tick": entry["tick"], "plan_id": entry["plan_id"],
                                              "reason": error.reason})
                fallbacks.append({**entry, "phase": (plan or {}).get("phase"),
                                  "source": data.get("reason")})
            elif status == "expired":
                # Normal lifecycle end of a plan's validity, not a rejection.
                expired.append(entry)
            elif status == "rejected":
                rejected.append(entry)
        elif kind == "v2_emergency":
            emergencies.append({"tick": data.get("tick"), "trigger": data.get("trigger")})
        elif kind == "v2_step":
            tick = data.get("tick")
            if (type(tick) is int and game_over_tick is not None
                    and tick >= game_over_tick and data.get("config") is not None):
                orders_after_game_over.append(tick)
        elif kind == "run_finished":
            if data.get("game_over"):
                game_over_tick = data.get("tick")
    return {
        "requested": requested,
        "applied_plans": applied,
        "fallbacks": fallbacks,
        "rejected": rejected,
        "expired": expired,
        "emergencies": emergencies,
        "schema_violations": schema_violations,
        "orders_after_game_over": orders_after_game_over,
        "consistent": not schema_violations and not orders_after_game_over,
        "records_total": len(records),
    }

"""Migration stage C: the plan-driven production and army managers (C.1/C.2).

Before this module the v2 plan reached the frozen v1 executor only through the
four bounded knobs (attack_group, factory_queue, max_builders, risk) plus
injected construction tasks; ``production``, ``army.stance``,
``army.reserve_percent`` and ``army.allow_counterattack`` were recorded for
planning continuity but nothing acted on them (the instruction said so).  C
makes the validated plan change actual orders:

- :class:`ProductionManager` re-routes the real factory queues towards the
  plan's target production shares, judging against the current composition
  (completed + queued units by role), what each factory can actually build
  (catalogue ``builds``) and the metal/energy reserve.  While it is active the
  engine zeroes the ``factory_queue`` knob so the v1 executor issues no
  competing factory order (one owner per factory); when it cannot act it hands
  back to the v1 path (recorded, never a silent gap).
- :class:`ArmyManager` executes ``stance``/``reserve_percent``/
  ``allow_counterattack``: it holds the reserve at the base, recalls available
  groups off far routes when the commander or base is threatened, and returns
  them to task after the threat passes (counterattack only when allowed and
  only at a VISIBLE target).  It never orders an attack at an invisible unit
  and never waits for the LLM -- the threat response is computed from the local
  snapshot every step, like the emergency guard.

Both managers propose :class:`ManagerOrder` values (no side effects); the
engine arbitrates them and :func:`merge_orders` gives every unit one owner per
step, a defensive recall preempting an offensive v1 attack with a recorded
reason (architecture: «У каждого юнита один владелец очереди на шаг»).
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field
from typing import Any

from .policy import Action
from .v2plan import reserve_units
from .worldmodel import constructor_types, is_structure_type


#: Roles the production contract names (docs/architecture.md, plan contract).
PRODUCTION_ROLES = ("anti_air", "ground_combat", "constructors")
#: A metal reserve fraction at or below which the factory queue is capped.
RESOURCE_STRAIN_FRACTION = 0.15
#: Distance (squared, world units) beyond which a combat unit is "on a far
#: route" and eligible for recall -- the v1 base-defence radius.
FAR_ROUTE_RADIUS_SQ = 900 ** 2
#: Radius (squared) around the base inside which a counterattack may engage a
#: visible enemy without leaving the reserve undefended.
COUNTERATTACK_RADIUS_SQ = 1400 ** 2
#: Maximum batched move order size (OA accepts a batch per order).
_MAX_BATCH = 64
#: A recall order that has made no substantial progress (below) for this
#: long is considered stuck: one re-issue recomputes the path, then the
#: throttle below applies again (never a free re-issue every step).
RECALL_STUCK_TICKS = 1200
#: Distance improvement (squared world units) that counts as progress toward
#: the base while recalled.
RECALL_PROGRESS_SQ = 32 ** 2
#: Tolerance for recognising a queued move as "already going home": the move
#: point must lie within this radius of the base.
_HOME_POINT_TOLERANCE_SQ = 96 ** 2


@dataclass
class ManagerOrder:
    """One order a manager proposes for the executor to send.

    ``units`` are the unit ids the order touches (the ownership key);
    ``defensive`` marks an order that preempts an offensive v1 order for the
    same unit during the merge (a recall outranks an attack).  ``deviation``
    records why the order departs from the plan's literal ask (resource strain,
    capability gap, ownership) -- journalled, never silently dropped.
    """

    direction: str                 # "production" | "army"
    target: str                    # human-readable goal ("constructors gap", "recall from north")
    arguments: dict[str, Any]      # orders.issue arguments
    reason: str                    # journal reason
    units: tuple[int, ...]         # ownership key
    defensive: bool = False
    deviation: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_action(self, priority: bool = False) -> Action:
        return Action(self.arguments, self.reason, priority=priority or self.defensive)


# --------------------------------------------------------------------- catalogue helpers

def _classify(typ: str, catalog: dict[str, Any] | None,
              aa_types: set[str], constructors: set[str]) -> str | None:
    """Map a producible/buildable type to a production role, or None."""
    typ = str(typ).upper()
    if typ in constructors:
        return "constructors"
    if typ in aa_types:
        return "anti_air"
    record = (catalog or {}).get(typ)
    if not isinstance(record, dict):
        return "ground_combat"
    if record.get("speed", 0) == 0:      # a structure: not a combat role here
        return None
    weapons = record.get("weapons") or []
    if not any(isinstance(w, str) and w and w.upper() != "NOWEAPON" for w in weapons):
        return None                        # unarmed mobile unit: not ground combat
    return "ground_combat"


def _queue_orders(queues: dict[int, Any], unit_id: int) -> list[dict[str, Any]]:
    """Normalise one unit's OA orders to a list of order dicts."""
    raw = queues.get(unit_id)
    if isinstance(raw, dict):
        return [o for o in ((raw.get("primary") or []) + (raw.get("secondary") or []))
                if isinstance(o, dict)]
    if isinstance(raw, list):
        return [o for o in raw if isinstance(o, dict)]
    return []


def _queue_count(order: dict[str, Any]) -> int:
    """Units an OA queue entry represents.

    OA serialises a factory build's remaining count in ``parameter_2``
    (the same field ``policy._factory_orders`` and ``worldmodel`` read); a
    queue entry coalesces repeated appends, so reading ``count`` -- which
    OA orders do not carry -- undercounts the queue and the manager keeps
    ordering the role it has just queued.  ``count`` is accepted for
    scripted/test queues; anything else counts as one unit.
    """
    for key in ("parameter_2", "count"):
        value = order.get(key)
        if type(value) in (int, float) and value > 0:
            return int(value)
    return 1


# --------------------------------------------------------------------- production (C.1)

class ProductionManager:
    """Routes the real factory queues towards the plan's production shares."""

    def plan_orders(self, *, snapshot: dict[str, Any], plan: dict[str, Any],
                    catalog: dict[str, Any] | None, executor: Any,
                    queues: dict[int, Any], arbiter: Any, plan_id: str,
                    depth: int, tick: int) -> tuple[list[ManagerOrder], list[dict[str, Any]], bool]:
        """Return ``(orders, journal_entries, manager_active)``.

        ``manager_active`` is False when the manager cannot act (no catalogue,
        no factory role, no completed factory): the engine then hands the
        factory queues back to the v1 executor (recorded, not a silent gap).
        """
        orders: list[ManagerOrder] = []
        journal: list[dict[str, Any]] = []
        if not isinstance(catalog, dict) or not catalog:
            return orders, journal, False
        role_types = getattr(executor, "role_types", None)
        if not isinstance(role_types, dict) or not role_types.get("factory"):
            return orders, journal, False
        factory_type = str(role_types["factory"]).upper()
        builds = ((catalog.get(factory_type) or {}).get("builds")) if isinstance(catalog.get(factory_type), dict) else None
        if not isinstance(builds, list) or not builds:
            return orders, journal, False
        aa_types = _aa_types(catalog)
        constructors = constructor_types(catalog)
        # What each factory can build, by role.
        producible_by_role: dict[str, list[str]] = {role: [] for role in PRODUCTION_ROLES}
        for typ in builds:
            role = _classify(str(typ), catalog, aa_types, constructors)
            if role:
                producible_by_role[role].append(str(typ).upper())
        producible_types = {t for products in producible_by_role.values() for t in products}
        if not any(producible_by_role.values()):
            return orders, journal, False
        # Completed factories.
        own = snapshot.get("own") or {}
        factories = sorted((int(rec["id"]) for rec in own.values()
                            if rec.get("status") == "active" and rec.get("build") == 100
                            and str(rec.get("type", "")).upper() == factory_type
                            and rec.get("id") is not None))
        if not factories:
            return orders, journal, False
        # Current composition by role: completed mobile units + queued builds.
        composition = {role: 0 for role in PRODUCTION_ROLES}
        for rec in own.values():
            if rec.get("status") != "active" or rec.get("build") != 100:
                continue
            typ = str(rec.get("type", "")).upper()
            record = catalog.get(typ)
            if not isinstance(record, dict) or record.get("speed", 0) == 0:
                continue  # structures are not production-role units
            role = _classify(typ, catalog, aa_types, constructors)
            if role:
                composition[role] += 1
        for unit_id in factories:
            for order in _queue_orders(queues, unit_id):
                built = str(order.get("build") or "").upper()
                role = _classify(built, catalog, aa_types, constructors)
                if role and built in producible_types:
                    # Queued (incl. the unit currently building, which OA
                    # keeps as a queue entry) counts at its real multiplicity
                    # -- parameter_2, not the absent "count" key.
                    composition[role] += _queue_count(order)
        total = sum(composition.values())
        target = plan.get("production") or {}
        # Resource strain caps the queue depth (do not over-queue on a drained
        # reserve); the deviation is journalled.
        strained = _metal_strained(snapshot)
        effective_depth = 1 if strained else max(1, depth)
        for factory_id in factories:
            queued = sum(_queue_count(order) for order in _queue_orders(queues, factory_id))
            if queued >= effective_depth:
                continue
            owner = f"plan:{plan_id}"
            claim_key = str(factory_id)
            holder = arbiter.holder("factory", claim_key)
            if holder is not None and holder != owner:
                # Another plan owns this factory this step: do not compete.
                journal.append({"tick": tick, "plan_id": plan_id, "direction": "production",
                                "factory_id": factory_id, "result": "skipped",
                                "deviation_reason": f"factory_claimed_by:{holder}"})
                continue
            if holder is None:
                arbiter.claim("factory", claim_key, owner)
            # else: our own claim from an earlier step of this plan -- proceed.
            # Pick the producible role furthest below its target share.
            best_role, best_gap = None, 0.0
            for role in PRODUCTION_ROLES:
                products = producible_by_role.get(role) or []
                if not products:
                    continue
                current_share = (100.0 * composition[role] / total) if total else 0.0
                gap = float(target.get(role, 0)) - current_share
                if gap > best_gap:
                    best_role, best_gap = role, gap
            if best_role is None:
                # Composition already meets/exceeds every producible target:
                # idle this factory this step (the window rebalances as units
                # are produced and lost).  Recorded, not a silent gap.
                journal.append({"tick": tick, "plan_id": plan_id, "direction": "production",
                                "factory_id": factory_id, "result": "idle",
                                "deviation_reason": "composition_meets_targets",
                                "composition": dict(composition), "target": dict(target)})
                continue
            product = self._pick_product(factory_id, producible_by_role[best_role])
            deviation = "resource_strain_depth_capped" if strained else None
            # Project this order into the composition before the next factory
            # decides: two factories seeing the same pre-order composition
            # would both order the same (under-target) role -- the ARMCK
            # excess of the fix3 series.  Losses and completions re-enter
            # through next step's snapshot; this projection only covers
            # orders issued within this one step.
            composition[best_role] += 1
            total += 1
            orders.append(ManagerOrder(
                direction="production",
                target=f"{best_role} gap {best_gap:.0f}pp at factory {factory_id}",
                arguments={"units": [factory_id], "kind": "factory", "type": product,
                           "count": 1, "append": True},
                reason=f"plan production {best_role} -> factory {factory_id}: {product}",
                units=(factory_id,),
                deviation=deviation,
                meta={"role": best_role, "product": product, "gap_pp": round(best_gap, 1),
                      "composition": dict(composition), "target": dict(target),
                      "queue_depth": queued + 1, "strained": strained}))
            journal.append({"tick": tick, "plan_id": plan_id, "direction": "production",
                            "factory_id": factory_id, "product": product, "role": best_role,
                            "result": "ordered", "gap_pp": round(best_gap, 1),
                            "queue_depth": queued + 1, "strained": strained,
                            "deviation_reason": deviation})
        return orders, journal, True

    def _pick_product(self, factory_id: int, products: list[str]) -> str:
        """Deterministic rotation within a role so production spreads."""
        products = sorted(products)
        if not products:
            return ""
        return products[factory_id % len(products)]


def _aa_types(catalog: dict[str, Any]) -> set[str]:
    from .v2context import anti_air_types
    return anti_air_types(catalog)


def _metal_strained(snapshot: dict[str, Any]) -> bool:
    economy = snapshot.get("economy") or {}
    metal = economy.get("metal") or {}
    amount, storage = metal.get("amount"), metal.get("storage")
    income, expense = metal.get("income"), metal.get("expense")
    if type(amount) in (int, float) and type(storage) in (int, float) and storage > 0:
        if amount / storage <= RESOURCE_STRAIN_FRACTION:
            return True
    if type(income) in (int, float) and type(expense) in (int, float) and income - expense < 0:
        return True
    return False


# --------------------------------------------------------------------- army (C.2)

class ArmyManager:
    """Executes stance / reserve_percent / allow_counterattack with recall."""

    def __init__(self) -> None:
        # unit_id -> tick recalled (for the return-to-task bookkeeping).
        self._recalled: dict[int, int] = {}
        # unit_id -> recall bookkeeping for duplicate suppression:
        # {"tick": last issue tick, "best_dist_sq": best distance to base,
        #  "progress_tick": tick of last substantial progress,
        #  "target_key": guard id or ("move", base) the order was issued for,
        #  "reissue_tick": tick of last stuck re-issue (throttle)}.
        # The queue alone cannot suppress duplicates: OA consumes a guard
        # order as soon as the unit starts executing it, so the next
        # observation's queue is empty while the unit is already marching
        # home (the v1 small-army guard re-issues every step for the same
        # reason).  Suppression therefore keys on the issued state and the
        # unit's progress, with the queue check as a pre-start backstop.
        self._recall_state: dict[int, dict[str, Any]] = {}
        # unit_id -> (enemy_id, tick) of the last counterattack issued.
        self._counterattack_state: dict[int, tuple[int, int]] = {}

    def plan_orders(self, *, snapshot: dict[str, Any], plan: dict[str, Any],
                    executor: Any, queues: dict[int, Any], arbiter: Any,
                    plan_id: str, tick: int, catalog: dict[str, Any] | None,
                    base_zone: str | None,
                    emergency: dict[str, Any] | None,
                    critical: list[str]) -> tuple[list[ManagerOrder], list[dict[str, Any]]]:
        orders: list[ManagerOrder] = []
        journal: list[dict[str, Any]] = []
        army = plan.get("army") or {}
        reserve_percent = army.get("reserve_percent", 0)
        allow_counterattack = bool(army.get("allow_counterattack", False))
        own = snapshot.get("own") or {}
        # Ready combat units (completed, mobile, non-constructor, positioned).
        combat: list[dict[str, Any]] = []
        commander_pos = None
        commander_id = None
        for rec in own.values():
            if rec.get("status") != "active" or rec.get("build") != 100:
                continue
            typ = str(rec.get("type", "")).upper()
            if typ == "ARMCOM":
                commander_pos = _point(rec.get("position"))
                if commander_id is None and rec.get("id") is not None:
                    commander_id = int(rec["id"])
            if catalog is not None:
                record = catalog.get(typ)
                if not isinstance(record, dict) or record.get("speed", 0) == 0:
                    continue
                if typ in constructor_types(catalog):
                    continue
            else:
                if typ.endswith(("COM", "CK")):
                    continue
            pos = _point(rec.get("position"))
            if pos is None:
                continue
            combat.append({"id": int(rec["id"]), "type": typ, "pos": pos})
        if not combat:
            return orders, journal
        # Drop bookkeeping for units that are gone (dead / out of view): a
        # stale entry must never suppress a fresh recall for a reused id.
        live_ids = {unit["id"] for unit in combat}
        for stale_id in [uid for uid in self._recall_state if uid not in live_ids]:
            del self._recall_state[stale_id]
        base = _point(getattr(executor, "base", None)) or commander_pos
        if base is None:
            return orders, journal
        ready = len(combat)
        reserve = reserve_units(ready, reserve_percent)
        threatened = (emergency is not None or "commander_damaged" in critical
                      or _base_threatened(snapshot, base, base_zone))
        # Partition: near base (reserve pool) vs far (on a route).
        near, far = [], []
        for unit in combat:
            if _dist_sq(unit["pos"], base) <= FAR_ROUTE_RADIUS_SQ:
                near.append(unit)
            else:
                far.append(unit)
        near_count = len(near)
        # Recall trigger: a threat recalls every available far group; absent a
        # threat, only enough far units are recalled to restore the reserve.
        recall_ids: list[int] = []
        if threatened:
            for unit in far:
                if not _engaged(queues, unit["id"]):
                    recall_ids.append(unit["id"])
            recall_reason = "threat_recall"
        else:
            deficit = reserve - near_count
            if deficit > 0:
                for unit in sorted(far, key=lambda u: (_dist_sq(u["pos"], base), u["id"])):
                    if deficit <= 0:
                        break
                    if not _engaged(queues, unit["id"]):
                        recall_ids.append(unit["id"])
                        deficit -= 1
                recall_reason = "reserve_restore"
            else:
                recall_reason = None
        if recall_ids:
            target = _guard_target(snapshot, executor, base, commander_pos)
            # The move target is the integer wire point actually sent:
            # a float base (e.g. 2352.0) is refused by OA, and the
            # de-duplication state must key on the sent point.
            wire_base = _oa_point(base, extent=_map_extent(executor))
            target_key: Any = (("guard", target["id"])
                               if target is not None and target.get("kind") == "guard"
                               and commander_id is not None
                               else ("move", wire_base))
            by_id = {unit["id"]: unit for unit in far}
            issue: list[tuple[int, str]] = []       # (unit_id, issue_reason)
            skipped_duplicate: list[int] = []
            for unit_id in recall_ids:
                dist_sq = _dist_sq(by_id[unit_id]["pos"], base)
                state = self._recall_state.get(unit_id)
                if state is not None and dist_sq < state["best_dist_sq"] - RECALL_PROGRESS_SQ:
                    state["best_dist_sq"] = dist_sq
                    state["progress_tick"] = tick
                if state is not None and state.get("target_key") == target_key:
                    # Already recalled to this target.  A live queue entry
                    # (order not yet started) or a unit that has made
                    # progress since the last substantial improvement is
                    # executing: do not reset it every step.  Only a unit
                    # with no progress for a full window earns one
                    # re-issue that recomputes the path (throttled; this
                    # also covers an order OA refused or dropped, which
                    # likewise shows as no progress).
                    stuck = (tick - state.get("progress_tick", tick) >= RECALL_STUCK_TICKS
                             and tick - state.get("reissue_tick", -10 ** 9) >= RECALL_STUCK_TICKS)
                    if not stuck:
                        skipped_duplicate.append(unit_id)
                        continue
                    issue.append((unit_id, "recall_stuck"))
                elif state is not None and state.get("target_key") != target_key:
                    issue.append((unit_id, "recall_target_changed"))
                elif _recall_in_queue(queues, unit_id, target_key):
                    # Someone (v1's small-army guard) already ordered this
                    # recall and it has not started yet: do not duplicate it.
                    skipped_duplicate.append(unit_id)
                else:
                    issue.append((unit_id, "first"))
            if issue:
                for start in range(0, len(issue), _MAX_BATCH):
                    chunk = issue[start:start + _MAX_BATCH]
                    batch = tuple(unit_id for unit_id, _reason in chunk)
                    if target is not None and target.get("kind") == "guard":
                        arguments = {"units": list(batch), "kind": "guard", "target": target["id"],
                                     "append": False}
                    elif wire_base is not None:
                        arguments = {"units": list(batch), "kind": "move",
                                     "point": list(wire_base), "append": False}
                    else:
                        continue  # no usable integer point: send nothing
                    for unit_id, issue_reason in chunk:
                        self._recalled[unit_id] = tick
                        arbiter.claim("unit", str(unit_id), f"plan:{plan_id}:recall")
                        previous = self._recall_state.get(unit_id) or {}
                        self._recall_state[unit_id] = {
                            "tick": tick,
                            "best_dist_sq": min(previous.get("best_dist_sq", _dist_sq(by_id[unit_id]["pos"], base)),
                                                 _dist_sq(by_id[unit_id]["pos"], base)),
                            "progress_tick": tick,
                            "target_key": target_key,
                            "reissue_tick": tick if issue_reason == "recall_stuck" else previous.get("reissue_tick", 0),
                        }
                    orders.append(ManagerOrder(
                        direction="army", target=recall_reason or "recall",
                        arguments=arguments,
                        reason=f"army {recall_reason}: {len(batch)} unit(s) to base",
                        units=batch, defensive=True,
                        meta={"reason": recall_reason, "threatened": threatened,
                              "reserve": reserve, "near": near_count, "ready": ready,
                              "issue_reasons": {str(uid): reason for uid, reason in chunk}}))
            journal.append({"tick": tick, "plan_id": plan_id, "direction": "army",
                            "event": "recall", "reason": recall_reason,
                            "units": [uid for uid, _reason in issue],
                            "skipped_duplicate": skipped_duplicate,
                            "issue_reasons": {str(uid): reason for uid, reason in issue},
                            "threatened": threatened,
                            "reserve": reserve, "near": near_count, "ready": ready})
        # Return to task / counterattack once the threat has passed.
        if not threatened and self._recalled:
            idle_at_base = [u for u in near if u["id"] in self._recalled]
            if allow_counterattack and idle_at_base:
                enemy = _visible_enemy_near(snapshot, base)
                if enemy is not None:
                    # Do not re-issue an attack the unit already carries: the
                    # same visible enemy would otherwise be re-ordered every
                    # step (an executing attack order leaves the queue just
                    # like a guard order, so issued-state memory suppresses
                    # the duplicate for one stuck window).
                    fresh = []
                    for u in idle_at_base:
                        previous = self._counterattack_state.get(u["id"])
                        if previous is not None and previous[0] == enemy["id"] \
                                and tick - previous[1] < RECALL_STUCK_TICKS:
                            continue
                        if _has_target(queues, u["id"], enemy["id"], ("attack", "suppress")):
                            continue
                        fresh.append(u)
                    for u in fresh:
                        self._counterattack_state[u["id"]] = (enemy["id"], tick)
                    if fresh:
                        arguments = {"units": [u["id"] for u in fresh], "kind": "attack",
                                     "target": enemy["id"], "append": False}
                        orders.append(ManagerOrder(
                            direction="army", target=f"counterattack visible {enemy['id']}",
                            arguments=arguments,
                            reason=f"army counterattacks visible unit {enemy['id']}",
                            units=tuple(u["id"] for u in fresh),
                            meta={"counterattack": True, "threatened": False}))
                        journal.append({"tick": tick, "plan_id": plan_id, "direction": "army",
                                        "event": "counterattack", "target": enemy["id"],
                                        "units": [u["id"] for u in fresh],
                                        "skipped_duplicate": [u["id"] for u in idle_at_base
                                                              if u["id"] not in {f["id"] for f in fresh}]})
            for unit in idle_at_base:
                self._recalled.pop(unit["id"], None)
                self._recall_state.pop(unit["id"], None)
            if idle_at_base and not (allow_counterattack and _visible_enemy_near(snapshot, base)):
                journal.append({"tick": tick, "plan_id": plan_id, "direction": "army",
                                "event": "recall_cleared", "units": [u["id"] for u in idle_at_base],
                                "note": "threat passed; units hold at base (v1 resumes the task "
                                        "when the plan allows risky actions)"})
        return orders, journal


#: CommanderManager (C.3) modes.  The LLM states a preference
#: (``commander.mode`` protected|mobile, ``allow_expansion``, phase and army
#: stance); the manager derives one of these modes from that preference plus
#: the local snapshot -- damage and visible threats override the preference
#: immediately, without waiting for the next LLM answer.
COMMANDER_MODES = ("development", "expansion", "protected", "combat",
                   "retreat", "recovery", "emergency")
#: Health fractions of the maximum health seen this match (ARMCOM starts at
#: 3000): at or below CRITICAL the commander is in emergency, at or below
#: RETREAT he retreats, and recovery only exits at RECOVERY_EXIT.
COMMANDER_CRITICAL_FRACTION = 0.5
COMMANDER_RETREAT_FRACTION = 0.67
COMMANDER_RECOVERY_EXIT_FRACTION = 0.95
#: Visible enemy inside this radius of the commander is a near threat.
COMMANDER_THREAT_RADIUS_SQ = 900 ** 2
#: The v1 home radius: remote work beyond this is limited in protected mode.
COMMANDER_BUILD_RANGE_SQ = 1024 ** 2
#: Safe-zone offsets are tried up to this distance from the base.
SAFE_ZONE_OFFSET = 512
#: How long a threat must be absent before retreat/recovery can stand down.
THREAT_CLEAR_TICKS = 240
ESCORT_MAX_UNITS = 3
ESCORT_RADIUS_SQ = 900 ** 2
REPAIR_RADIUS_SQ = 900 ** 2


class CommanderManager:
    """Executes the plan's commander preferences locally (C.3).

    Single owner of commander-affecting orders: escort guards, retreat /
    safe-zone moves and repair requests are proposed here (no side effects);
    ``merge_orders`` gives every unit one owner per step, with defensive
    retreat moves preempting a v1 build order and journalled.  Only visible
    data is used -- visible enemies, snapshot threats, health and positions.
    It never attacks and never waits for the LLM: damage and near threats
    change the mode on the same step.
    """

    def __init__(self) -> None:
        self.mode: str | None = None
        # ARMCOM maximum health (game data); raised if a larger value is
        # ever observed.  A floor matters: the first observation of a
        # match may already be damaged (a resume), and fractions must be
        # judged against the full-health scale, not against that first hit.
        self._max_health: float | None = 3000.0
        self._prev_health: float | None = None
        self._threat_clear_since: int | None = None
        # unit_id -> issued-state for escort guards (duplicate suppression).
        self._escort_state: dict[int, dict[str, Any]] = {}
        # unit_id -> issued-state for commander safe-zone moves.
        self._move_state: dict[int, dict[str, Any]] = {}
        # builder_id -> (tick, commander health at issue) for repair dedup.
        self._repair_state: dict[int, tuple[int, float]] = {}

    # ------------------------------------------------------------------ modes
    def _desired_mode(self, *, plan: dict[str, Any], health: float,
                      threat_near: bool, damaged_recent: bool,
                      emergency: dict[str, Any] | None) -> tuple[str, str]:
        max_health = self._max_health or health or 1.0
        fraction = health / max_health if max_health > 0 else 1.0
        if fraction <= COMMANDER_CRITICAL_FRACTION or (
                emergency and emergency.get("trigger") == "commander_critical_health"):
            return "emergency", "commander_critical_health"
        if fraction <= COMMANDER_RETREAT_FRACTION or (damaged_recent and threat_near):
            return "retreat", "commander_damaged_under_threat" if damaged_recent else "commander_low_health"
        if self.mode in ("retreat", "emergency") and not threat_near:
            return "recovery", "threat_passed_after_retreat"
        if fraction < COMMANDER_RECOVERY_EXIT_FRACTION and self.mode == "recovery" and not threat_near:
            return "recovery", "repair_in_progress"
        if fraction < 1.0 and self.mode == "recovery":
            return "recovery", "repair_in_progress"
        if threat_near:
            return "protected", "threat_near_commander"
        commander = plan.get("commander") or {}
        phase = plan.get("phase") or ""
        stance = ((plan.get("army") or {}).get("stance") or "")
        if commander.get("mode") == "mobile" and commander.get("allow_expansion"):
            if phase == "offense" and stance == "aggressive":
                return "combat", "plan_mobile_aggressive_offense"
            if phase in ("development", "expand", "offense"):
                return "expansion", "plan_mobile_allow_expansion"
        if phase == "development":
            return "development", "plan_development"
        if commander.get("mode") == "protected":
            return "protected", "plan_commander_protected"
        return "protected", "default_protected"

    def _safe_point(self, *, commander_pos, base, visible_enemies,
                    executor: Any = None) -> tuple[int, int]:
        """Safe-zone point in OA wire format: two whole numbers.

        Candidates stay within the commander build range of the base (the
        v1 home radius) and use only visible enemy positions.  Every
        candidate is normalised with :func:`_oa_point` (integer, clamped to
        the map) and checked for reachability *after* rounding; the winner
        maximises the distance to the nearest visible enemy, tie-broken by
        closeness to the base.  The returned tuple is exactly what the
        order carries, so de-duplication and queue checks compare against
        the point actually sent -- never against a float original.
        """
        extent = _map_extent(executor)
        if base is None:
            point = _oa_point(commander_pos, extent=extent)
            return point if point is not None else (0, 0)
        if not visible_enemies:
            point = _oa_point(base, extent=extent)
            if point is not None and _reachable_point(executor, point, extent):
                return point
            fallback = _oa_point(commander_pos, extent=extent)
            return point if point is not None else (fallback if fallback is not None else (0, 0))
        centroid = (sum(pos[0] for pos in visible_enemies) / len(visible_enemies),
                    sum(pos[1] for pos in visible_enemies) / len(visible_enemies))
        away = (base[0] - centroid[0], base[1] - centroid[1])
        norm = (away[0] ** 2 + away[1] ** 2) ** 0.5 or 1.0
        raw_candidates = [base]
        for offset in (SAFE_ZONE_OFFSET, SAFE_ZONE_OFFSET // 2):
            point = (base[0] + away[0] / norm * offset,
                     base[1] + away[1] / norm * offset)
            if _dist_sq(point, base) <= COMMANDER_BUILD_RANGE_SQ:
                raw_candidates.append(point)
        candidates: list[tuple[int, int]] = []
        for raw in raw_candidates:
            point = _oa_point(raw, extent=extent)
            if point is not None and _reachable_point(executor, point, extent) \
                    and point not in candidates:
                candidates.append(point)
        if not candidates:
            # No reachable candidate: fall back to the normalised base
            # (bounds-checked) rather than sending a float or nothing.
            point = _oa_point(base, extent=extent)
            return point if point is not None else (0, 0)

        def score(point):
            nearest = min(_dist_sq(point, enemy) for enemy in visible_enemies)
            return (nearest, -_dist_sq(point, base))
        return max(candidates, key=score)

    # ------------------------------------------------------------------ orders
    def plan_orders(self, *, snapshot: dict[str, Any], plan: dict[str, Any],
                    executor: Any, queues: dict[int, Any], arbiter: Any,
                    plan_id: str, tick: int, catalog: dict[str, Any] | None,
                    base_zone: str | None, emergency: dict[str, Any] | None,
                    critical: list[str], already_claimed: set[int] | None = None
                    ) -> tuple[list[ManagerOrder], list[dict[str, Any]], bool]:
        """Return ``(orders, journal, restrict_remote)`` for this step."""
        orders: list[ManagerOrder] = []
        journal: list[dict[str, Any]] = []
        already_claimed = already_claimed or set()
        commander = snapshot.get("commander") or {}
        health = commander.get("health")
        commander_pos = _point(commander.get("position"))
        if not isinstance(health, (int, float)) or commander_pos is None or commander.get("id") is None:
            return orders, journal, False
        commander_id = int(commander["id"])
        if self._max_health is None or health > self._max_health:
            self._max_health = float(health)
        damaged_recent = ("commander_damaged" in critical
                          or (self._prev_health is not None and health < self._prev_health))
        self._prev_health = float(health)
        visible_enemies = []
        for rec in (snapshot.get("enemies") or {}).values():
            if rec.get("status") != "visible":
                continue
            pos = _point(rec.get("position"))
            if pos is not None:
                visible_enemies.append(pos)
        threat_near = any(_dist_sq(pos, commander_pos) <= COMMANDER_THREAT_RADIUS_SQ
                          for pos in visible_enemies)
        if not threat_near:
            if self._threat_clear_since is None:
                self._threat_clear_since = tick
        else:
            self._threat_clear_since = None
        desired, reason = self._desired_mode(plan=plan, health=float(health),
                                             threat_near=threat_near,
                                             damaged_recent=damaged_recent,
                                             emergency=emergency)
        # Hysteresis: retreat/emergency stand down only through recovery once
        # the threat has been clear for THREAT_CLEAR_TICKS; recovery stands
        # down only at full repair.  _desired_mode already routes damaged
        # retreats to recovery; the clear-tick gate holds retreat while the
        # threat is fresh.
        if self.mode in ("retreat", "emergency") and desired not in ("retreat", "emergency", "recovery"):
            if (self._threat_clear_since is None
                    or tick - self._threat_clear_since < THREAT_CLEAR_TICKS
                    or float(health) / (self._max_health or health) < COMMANDER_RECOVERY_EXIT_FRACTION):
                desired, reason = "recovery", "holding_recovery_until_threat_clear_and_repaired"
        restrict_remote = desired in ("retreat", "recovery", "emergency") or threat_near
        base = _point(getattr(executor, "base", None)) or commander_pos
        safe_point = self._safe_point(commander_pos=commander_pos, base=base,
                                      visible_enemies=visible_enemies,
                                      executor=executor)
        if desired != self.mode:
            journal.append({"tick": tick, "plan_id": plan_id, "direction": "commander",
                            "event": "mode_change", "from_mode": self.mode, "mode": desired,
                            "reason": reason, "plan_commander_mode": (plan.get("commander") or {}).get("mode"),
                            "allow_expansion": (plan.get("commander") or {}).get("allow_expansion"),
                            "phase": plan.get("phase"), "health": health,
                            "max_health": self._max_health, "threat_near": threat_near,
                            "safe_point": list(safe_point), "base_zone": base_zone,
                            "restrict_remote": restrict_remote})
            self.mode = desired
        # Escort: idle combat units near the commander guard him in the
        # protective modes; in combat/expansion only under a near threat.
        want_escort = desired in ("protected", "retreat", "recovery", "emergency") or threat_near
        if want_escort:
            orders.extend(self._escort_orders(snapshot, commander_id, commander_pos,
                                              catalog, queues, arbiter, plan_id, tick,
                                              already_claimed, journal, defensive=desired != "development"))
        # Safe-zone / retreat moves (defensive: preempt a v1 build order).
        move = self._commander_move(commander_id, commander_pos, safe_point, base,
                                    desired, plan, health, threat_near, queues,
                                    arbiter, plan_id, tick, journal)
        if move is not None:
            orders.append(move)
        # Repair by a nearest idle constructor while damaged.
        if float(health) < (self._max_health or float(health)) and desired in (
                "protected", "retreat", "recovery", "emergency"):
            repair = self._repair_order(snapshot, commander_id, commander_pos,
                                        catalog, queues, arbiter, plan_id, tick,
                                        already_claimed, journal)
            if repair is not None:
                orders.append(repair)
        return orders, journal, restrict_remote

    def _escort_orders(self, snapshot, commander_id, commander_pos, catalog,
                       queues, arbiter, plan_id, tick, already_claimed, journal,
                       defensive: bool) -> list[ManagerOrder]:
        own = snapshot.get("own") or {}
        candidates = []
        for rec in own.values():
            if rec.get("status") != "active" or rec.get("build") != 100:
                continue
            typ = str(rec.get("type", "")).upper()
            if typ == "ARMCOM" or int(rec.get("id", -1)) == commander_id:
                continue
            if catalog is not None:
                record = catalog.get(typ)
                if not isinstance(record, dict) or record.get("speed", 0) == 0:
                    continue
                if typ in constructor_types(catalog):
                    continue
            elif typ.endswith(("COM", "CK")):
                continue
            pos = _point(rec.get("position"))
            if pos is None or rec.get("id") is None or int(rec["id"]) in already_claimed:
                continue
            if _dist_sq(pos, commander_pos) > ESCORT_RADIUS_SQ or _engaged(queues, int(rec["id"])):
                continue
            if any(str(order.get("kind", "")).lower() == "build" for order in _queue_orders(queues, int(rec["id"]))):
                continue
            candidates.append((int(rec["id"]), pos))
        candidates.sort(key=lambda item: (_dist_sq(item[1], commander_pos), item[0]))
        picked = []
        for unit_id, pos in candidates[:ESCORT_MAX_UNITS]:
            state = self._escort_state.get(unit_id)
            if state is not None and state.get("target_key") == ("guard", commander_id):
                if state["best_dist_sq"] > _dist_sq(pos, commander_pos) + RECALL_PROGRESS_SQ:
                    state["best_dist_sq"] = _dist_sq(pos, commander_pos)
                    state["progress_tick"] = tick
                stuck = (tick - state.get("progress_tick", tick) >= RECALL_STUCK_TICKS
                         and tick - state.get("reissue_tick", -10 ** 9) >= RECALL_STUCK_TICKS)
                if not stuck:
                    continue
                picked.append((unit_id, "escort_stuck"))
                continue
            if _has_target(queues, unit_id, commander_id, ("guard",)):
                continue
            picked.append((unit_id, "first"))
        if not picked:
            return []
        batch = tuple(uid for uid, _ in picked)
        for unit_id, issue_reason in picked:
            arbiter.claim("unit", str(unit_id), f"plan:{plan_id}:escort")
            previous = self._escort_state.get(unit_id) or {}
            self._escort_state[unit_id] = {
                "target_key": ("guard", commander_id), "best_dist_sq": previous.get("best_dist_sq", 0.0),
                "progress_tick": tick,
                "reissue_tick": tick if issue_reason == "escort_stuck" else previous.get("reissue_tick", 0)}
        journal.append({"tick": tick, "plan_id": plan_id, "direction": "commander",
                        "event": "escort", "mode": self.mode, "units": list(batch),
                        "target": commander_id,
                        "issue_reasons": {str(uid): r for uid, r in picked}})
        return [ManagerOrder(direction="commander", target=f"escort commander {commander_id}",
                             arguments={"units": list(batch), "kind": "guard",
                                        "target": commander_id, "append": False},
                             reason=f"commander {self.mode}: escort guards commander",
                             units=batch, defensive=defensive,
                             meta={"mode": self.mode})]

    def _commander_move(self, commander_id, commander_pos, safe_point, base,
                        mode, plan, health, threat_near, queues, arbiter,
                        plan_id, tick, journal) -> ManagerOrder | None:
        want = False
        reason = None
        if mode in ("emergency", "retreat"):
            want = threat_near or _dist_sq(commander_pos, safe_point) > 256 ** 2
            reason = "commander_emergency_retreat" if mode == "emergency" else "commander_retreat"
        elif mode == "recovery":
            want = _dist_sq(commander_pos, safe_point) > 384 ** 2
            reason = "commander_recovery_hold_safe_zone"
        elif mode == "protected":
            if threat_near and _dist_sq(commander_pos, safe_point) > 256 ** 2:
                want, reason = True, "commander_protected_safe_zone"
            elif not (plan.get("commander") or {}).get("allow_expansion") \
                    and _dist_sq(commander_pos, base) > COMMANDER_BUILD_RANGE_SQ:
                want, reason = True, "commander_remote_build_limited"
        if not want:
            return None
        state = self._move_state.get(commander_id)
        if state is not None and state.get("target_key") == ("move", safe_point):
            if state["best_dist_sq"] > _dist_sq(commander_pos, safe_point) + RECALL_PROGRESS_SQ:
                state["best_dist_sq"] = _dist_sq(commander_pos, safe_point)
                state["progress_tick"] = tick
            # Refusal accounting: an order OA refused (or dropped) never
            # enters the queue and the unit makes no progress.  That is
            # distinguishable from an executing order (queue entry present
            # or distance improving), so re-issue promptly -- once per
            # 240-tick window -- instead of waiting for the stuck window.
            # A genuinely stuck executing order still waits 1200 ticks.
            in_queue = _recall_in_queue(queues, commander_id, ("move", safe_point))
            no_progress = tick - state.get("progress_tick", tick) >= 240
            if no_progress and not in_queue \
                    and tick - state.get("reissue_tick", -10 ** 9) >= 240:
                issue_reason = "commander_move_no_progress"
            elif (tick - state.get("progress_tick", tick) >= RECALL_STUCK_TICKS
                  and tick - state.get("reissue_tick", -10 ** 9) >= RECALL_STUCK_TICKS):
                issue_reason = "commander_move_stuck"
            else:
                return None
        elif _recall_in_queue(queues, commander_id, ("move", safe_point)):
            return None
        else:
            issue_reason = "first"
        arbiter.claim("unit", str(commander_id), f"plan:{plan_id}:commander")
        previous = self._move_state.get(commander_id) or {}
        self._move_state[commander_id] = {
            "target_key": ("move", safe_point),
            "best_dist_sq": min(previous.get("best_dist_sq", _dist_sq(commander_pos, safe_point)),
                                _dist_sq(commander_pos, safe_point)),
            "progress_tick": tick,
            "reissue_tick": tick if issue_reason in ("commander_move_stuck", "commander_move_no_progress") else previous.get("reissue_tick", 0)}
        journal.append({"tick": tick, "plan_id": plan_id, "direction": "commander",
                        "event": "move", "mode": mode, "units": [commander_id],
                        "safe_point": list(safe_point), "reason": reason,
                        "issue_reason": issue_reason, "threat_near": threat_near})
        return ManagerOrder(direction="commander", target=f"commander safe zone {safe_point}",
                            arguments={"units": [commander_id], "kind": "move",
                                       "point": list(safe_point), "append": False},
                            reason=f"commander {mode}: move to safe zone",
                            units=(commander_id,), defensive=True,
                            meta={"mode": mode, "safe_point": list(safe_point)})

    def _repair_order(self, snapshot, commander_id, commander_pos, catalog,
                      queues, arbiter, plan_id, tick, already_claimed, journal
                      ) -> ManagerOrder | None:
        health = (snapshot.get("commander") or {}).get("health")
        builders = []
        for rec in (snapshot.get("own") or {}).values():
            if rec.get("status") != "active" or rec.get("build") != 100 or rec.get("id") is None:
                continue
            typ = str(rec.get("type", "")).upper()
            if int(rec["id"]) == commander_id or int(rec["id"]) in already_claimed:
                continue
            if catalog is not None:
                if typ not in constructor_types(catalog):
                    continue
            elif not typ.endswith(("COM", "CK")):
                continue
            pos = _point(rec.get("position"))
            if pos is None or _dist_sq(pos, commander_pos) > REPAIR_RADIUS_SQ:
                continue
            if _queue_orders(queues, int(rec["id"])):
                continue  # busy: v1 keeps the builder (one owner per unit)
            builders.append((int(rec["id"]), pos))
        if not builders:
            return None
        builders.sort(key=lambda item: (_dist_sq(item[1], commander_pos), item[0]))
        builder_id = builders[0][0]
        previous = self._repair_state.get(builder_id)
        if _has_target(queues, builder_id, commander_id, ("repair",)):
            return None
        if previous is not None and tick - previous[0] < RECALL_STUCK_TICKS \
                and isinstance(health, (int, float)) and health <= previous[1]:
            return None  # already repairing, no progress yet -- do not duplicate
        self._repair_state[builder_id] = (tick, float(health) if isinstance(health, (int, float)) else 0.0)
        arbiter.claim("unit", str(builder_id), f"plan:{plan_id}:commander_repair")
        journal.append({"tick": tick, "plan_id": plan_id, "direction": "commander",
                        "event": "repair", "mode": self.mode, "units": [builder_id],
                        "target": commander_id, "health": health})
        return ManagerOrder(direction="commander", target=f"repair commander {commander_id}",
                            arguments={"units": [builder_id], "kind": "repair",
                                       "target": commander_id, "append": False},
                            reason=f"commander {self.mode}: repair commander",
                            units=(builder_id,), defensive=False,
                            meta={"mode": self.mode})


# --------------------------------------------------------------------- army helpers

def _recall_in_queue(queues: dict[int, Any], unit_id: int, target_key: Any) -> bool:
    """Whether the unit already carries a live recall order for this target.

    A ``guard`` order to the same commander id, or a ``move``/``patrol`` to
    a point at the base, is the order this manager would issue again -- the
    queue check is what stops the every-step re-issue.
    """
    for order in _queue_orders(queues, unit_id):
        kind = str(order.get("kind", "")).lower()
        if isinstance(target_key, tuple) and target_key and target_key[0] == "guard":
            if "guard" in kind and order.get("target") == target_key[1]:
                return True
        elif isinstance(target_key, tuple) and len(target_key) == 2:
            if "move" in kind or "patrol" in kind:
                # Compare against the point actually sent (integer wire
                # format): an order OA accepted carries the rounded point,
                # so exact equality after normalisation is the primary
                # test; the old tolerance remains only for queue points
                # that do not normalise (foreign orders).
                sent = _oa_point(order.get("point"))
                wanted = _oa_point(target_key[1])
                if sent is not None and wanted is not None:
                    if sent == wanted:
                        return True
                elif isinstance(target_key[1], (list, tuple)):
                    point = _point(order.get("point"))
                    if point is not None and _dist_sq(point, target_key[1]) <= _HOME_POINT_TOLERANCE_SQ:
                        return True
    return False


def _has_target(queues: dict[int, Any], unit_id: int, target: int,
                kinds: tuple[str, ...]) -> bool:
    return any(order.get("target") == target
               and any(piece in str(order.get("kind", "")).lower() for piece in kinds)
               for order in _queue_orders(queues, unit_id))


def _point(pos: Any) -> tuple[float, float] | None:
    if isinstance(pos, (list, tuple)) and len(pos) >= 2:
        try:
            return float(pos[0]), float(pos[-1])
        except (TypeError, ValueError):
            return None
    return None


def _map_extent(executor: Any) -> tuple[int, int] | None:
    """Map extent (width, height) in world units from the executor terrain.

    ``SurvivalPolicy.terrain_map`` carries ``cells_x`` / ``cells_z`` / ``cell``
    from ``map.info``; absent or malformed data yields None (bounds unknown,
    never guessed).
    """
    info = getattr(executor, "terrain_map", None)
    if not isinstance(info, dict):
        return None
    nx, nz, cell = info.get("cells_x"), info.get("cells_z"), info.get("cell")
    if type(nx) is int and type(nz) is int and type(cell) is int and nx > 0 and nz > 0 and cell > 0:
        return nx * cell, nz * cell
    return None


def _oa_point(point: Any, *, extent: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """Normalise a world point to OA's wire format: two whole numbers.

    ``orders.issue`` refuses any other shape -- ``"a point is two or three
    whole numbers"`` -- and that includes whole-number *floats* such as
    ``2352.0`` (the D.1/C.3 control series rejected 152/152 CommanderManager
    safe-zone moves for exactly this).  Coordinates are rounded to the
    nearest integer and clamped into the map bounds when the extent is
    known.  Returns None for non-finite or unusable input; callers must
    not send such a point.
    """
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return None
    try:
        x_raw, z_raw = float(point[0]), float(point[-1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x_raw) and math.isfinite(z_raw)):
        return None
    x = int(math.floor(x_raw + 0.5))
    z = int(math.floor(z_raw + 0.5))
    if extent is not None:
        x = min(max(x, 0), max(0, extent[0] - 1))
        z = min(max(z, 0), max(0, extent[1] - 1))
    return x, z


def _reachable_point(executor: Any, point: tuple[int, int],
                     extent: tuple[int, int] | None) -> bool:
    """Whether a rounded point is on reachable ground, when knowable.

    Uses the executor's own reachable-cell flood (``SurvivalPolicy``) when
    available; with no terrain data the bounds check is the only evidence
    and the point is accepted -- reachability is never guessed, and an
    unknown terrain never blocks an order on its own.
    """
    if extent is not None and not (0 <= point[0] < extent[0] and 0 <= point[1] < extent[1]):
        return False
    info = getattr(executor, "terrain_map", None)
    cell = info.get("cell") if isinstance(info, dict) else None
    reachable = getattr(executor, "_reachable_cells", None)
    if type(cell) is not int or cell <= 0 or not callable(reachable):
        return True
    try:
        cells = reachable()
    except Exception:
        return True
    if not cells:
        return True
    return (point[0] // cell, point[1] // cell) in cells


def _dist_sq(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _engaged(queues: dict[int, Any], unit_id: int) -> bool:
    """Whether the unit already carries an attack/suppress order (committed)."""
    for order in _queue_orders(queues, unit_id):
        if str(order.get("kind", "")).lower() in ("attack", "suppress"):
            return True
    return False


def _base_threatened(snapshot: dict[str, Any], base: tuple[float, float],
                     base_zone: str | None = None) -> bool:
    """A visible enemy near the base, or a threat in/near the base's zone."""
    for rec in (snapshot.get("enemies") or {}).values():
        if rec.get("status") != "visible":
            continue
        pos = _point(rec.get("position"))
        if pos is not None and _dist_sq(pos, base) <= FAR_ROUTE_RADIUS_SQ:
            return True
    for threat in snapshot.get("threats") or []:
        if float(threat.get("threat", 0)) < 20.0:
            continue
        # A threat in the base's own zone, or close to the commander, counts
        # as a base threat; a distant-sector threat does not recall the army.
        if base_zone is not None and threat.get("zone") == base_zone:
            return True
        distance = threat.get("distance_cells")
        if isinstance(distance, (int, float)) and distance <= 12:
            return True
    return False


def _guard_target(snapshot: dict[str, Any], executor: Any, base: tuple[float, float],
                  commander_pos: tuple[float, float] | None) -> dict[str, Any] | None:
    """Guard the living commander when known, else move to the base point."""
    if commander_pos is not None:
        for rec in (snapshot.get("own") or {}).values():
            if str(rec.get("type", "")).upper() == "ARMCOM" and rec.get("status") == "active":
                return {"kind": "guard", "id": int(rec["id"])}
    return {"kind": "move"}


def _visible_enemy_near(snapshot: dict[str, Any], base: tuple[float, float]) -> dict[str, Any] | None:
    """The nearest VISIBLE enemy near the base (never an invisible target)."""
    best = None
    for rec in (snapshot.get("enemies") or {}).values():
        if rec.get("status") != "visible":
            continue
        pos = _point(rec.get("position"))
        if pos is None or _dist_sq(pos, base) > COUNTERATTACK_RADIUS_SQ:
            continue
        if best is None or _dist_sq(pos, base) < _dist_sq(best["pos"], base):
            best = {"id": int(rec.get("id", 0)), "pos": pos}
    return best


# --------------------------------------------------------------------- ownership merge

def merge_orders(v1_actions: list[Action], manager_orders: list[ManagerOrder],
                 journal: list[dict[str, Any]], tick: int | None = None) -> list[Action]:
    """Give every unit one owner per step (architecture stage-5 criterion).

    Defensive manager orders (recalls) preempt an offensive v1 order for the
    same unit -- the contested units are dropped from the v1 order (a batch is
    split, a single-unit order is removed) and the preemption is journalled.
    Non-defensive manager orders yield to v1 (the frozen executor keeps the
    unit).  Factory orders never collide (the engine zeroes the factory_queue
    knob while the production manager is active).
    """
    merged = list(v1_actions)
    for order in manager_orders:
        if order.direction == "production":
            merged.append(order.to_action())
            continue
        contested = _contested_units(merged, order.units)
        if not contested:
            merged.append(order.to_action())
            continue
        if order.defensive:
            # Preempt: strip the contested units from the v1 orders.
            for action in list(merged):
                overlap = [uid for uid in action.units if uid in contested]
                if not overlap:
                    continue
                if len(overlap) == len(action.units):
                    merged.remove(action)
                else:
                    idx = merged.index(action)
                    merged[idx] = Action({**action.arguments,
                                          "units": [uid for uid in action.units if uid not in contested]},
                                         action.reason, task_id=action.task_id,
                                         priority=action.priority)
            journal.append({"tick": tick, "direction": "army", "event": "preemption",
                            "units": sorted(contested), "reason": order.reason,
                            "detail": "defensive recall preempted an offensive v1 order"})
            merged.append(order.to_action())
        else:
            journal.append({"tick": tick, "direction": "army", "event": "yielded",
                            "units": sorted(contested), "reason": order.reason,
                            "detail": "v1 executor keeps the unit (one owner per step)"})
    return merged


def _contested_units(actions: list[Action], units: tuple[int, ...]) -> set[int]:
    wanted = set(units)
    return {uid for action in actions for uid in action.units if uid in wanted}

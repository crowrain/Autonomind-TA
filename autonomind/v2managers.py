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
            target_key: Any = (("guard", target["id"])
                               if target is not None and target.get("kind") == "guard"
                               and commander_id is not None
                               else ("move", base))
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
                    else:
                        arguments = {"units": list(batch), "kind": "move", "point": list(base),
                                     "append": False}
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

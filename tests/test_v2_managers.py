"""C.1/C.2 acceptance tests: the validated plan changes ACTUAL orders.

The core criterion (docs/migration-v2.md, stage C): for each direction, on
IDENTICAL snapshots with DIFFERENT plans, the actual orders change.  Plus the
safety properties: immediate defence without the LLM, one owner per unit, no
attacks at invisible targets, and the decision journal (plan_id, source,
target, order, result, deviation).

The managers are driven directly (deterministic) and through the engine
(wiring, merge, journal).
"""

import unittest

from autonomind.v2engine import V2Engine
from autonomind.v2managers import (ArmyManager, ManagerOrder, ProductionManager,
                                   merge_orders)
from autonomind.v2plan import Arbiter
from autonomind.policy import Action

from tests.test_v2engine import FakeExecutor, observation


# A catalogue where the factory role builds one unit per production role, so
# the manager's role routing is observable (the test_v2engine catalogue has a
# constructor-only factory).  ARMJETH is the anti-air unit (name "Anti-Air",
# mobile); ARMPW is ground combat (armed, mobile); ARMCK is a constructor.
MANAGER_CATALOG = {
    "ARMCOM": {"name": "Arm Commander", "side": "ARM", "speed": 78643,
               "builds": ["ARMLLT", "ARMEX", "ARMSOLAR", "ARMLAB"]},
    "ARMCK": {"name": "Arm Construction K-bot", "side": "ARM", "speed": 52428,
              "builds": ["ARMLLT", "ARMEX"]},
    "ARMLAB": {"name": "Arm Laboratory", "side": "ARM", "speed": 0,
               "builds": ["ARMCK", "ARMPW", "ARMJETH"]},
    "ARMPW": {"name": "Arm Plasma Bot", "side": "ARM", "speed": 40, "builds": [],
              "weapons": ["BLAH"]},
    "ARMJETH": {"name": "Anti-Air Kbot", "side": "ARM", "speed": 55, "builds": [],
                "weapons": ["BLAH"]},
    "ARMLLT": {"name": "Arm Light Laser Tower", "side": "ARM", "speed": 0, "builds": []},
    "ARMEX": {"name": "Arm Metal Extractor", "side": "ARM", "speed": 0, "builds": []},
    "ARMSOLAR": {"name": "Arm Solar Collector", "side": "ARM", "speed": 0, "builds": []},
}


def _unit(uid, typ, x, z, build=100, owner=0, health=400):
    return {"id": uid, "type": typ, "owner": owner, "position": [x, 0, z],
            "health": health, "build": build}


def _combat(uid, x, z):
    return _unit(uid, "ARMPW", x, z)  # armed mobile non-constructor -> combat


def _snapshot(units, *, tick=0, economy=None, enemies=None, threats=None):
    obs = observation(tick, units=units)
    if economy is not None:
        obs["economy"] = economy
    engine = V2Engine(run_id="t", style="offense", planner="fixed",
                      catalog=MANAGER_CATALOG)
    snap = engine.world.update(obs)
    if enemies:
        snap["enemies"] = {str(e["id"]): {**e, "status": "visible"} for e in enemies}
    if threats:
        snap["threats"] = threats
    engine.close()
    return snap


def _plan(production=None, army=None):
    from tests.test_v2engine import llm_plan_raw
    kw = {}
    if production is not None:
        kw["production"] = production
    if army is not None:
        kw["army"] = army
    return llm_plan_raw(**kw)


# --------------------------------------------------------------------- C.1 production

class ProductionManagerTests(unittest.TestCase):
    def _snapshot(self, ground=0, extra_constructors=0):
        units = [_unit(1, "ARMCOM", 500, 500, health=3000), _unit(2, "ARMCK", 520, 500),
                 _unit(3, "ARMLAB", 600, 500)]
        for i in range(extra_constructors):
            units.append(_unit(30 + i, "ARMCK", 620 + i * 10, 520))
        for i in range(ground):
            units.append(_combat(20 + i, 640 + i * 10, 540))
        return _snapshot(units)

    def _orders(self, plan, snap, queues=None, depth=3, strained=False):
        mgr = ProductionManager()
        executor = FakeExecutor()
        executor.base = (500, 500)
        orders, journal, active = mgr.plan_orders(
            snapshot=snap, plan=plan, catalog=MANAGER_CATALOG, executor=executor,
            queues=queues or {}, arbiter=Arbiter(), plan_id="v2p-0001", depth=depth, tick=100)
        return orders, journal, active

    def test_different_plans_produce_different_factory_orders(self):
        # Identical snapshot (factory builds ARMCK/ARMPW/ARMJETH; composition
        # 2 constructors + 6 ground).  Plan A wants constructors, plan B wants
        # anti-air -> the ACTUAL product ordered differs.
        snap = self._snapshot(ground=6)
        plan_a = _plan(production={"anti_air": 0, "ground_combat": 40, "constructors": 60})
        plan_b = _plan(production={"anti_air": 40, "ground_combat": 50, "constructors": 10})
        orders_a, _ja, active_a = self._orders(plan_a, snap)
        orders_b, _jb, active_b = self._orders(plan_b, snap)
        self.assertTrue(active_a and active_b)
        self.assertEqual(orders_a[0].arguments["type"], "ARMCK")    # constructor gap
        self.assertEqual(orders_b[0].arguments["type"], "ARMJETH")  # anti-air gap
        self.assertNotEqual(orders_a[0].arguments["type"], orders_b[0].arguments["type"])

    def test_current_composition_shifts_the_order(self):
        # Same plan (50/50/0): a ground-heavy base routes the factory to
        # constructors, a constructor-saturated base routes it to ground.
        plan = _plan(production={"anti_air": 0, "ground_combat": 50, "constructors": 50})
        orders_ground_heavy, _, _ = self._orders(plan, self._snapshot(ground=6))
        orders_constructors, _, _ = self._orders(
            plan, self._snapshot(ground=0, extra_constructors=6))
        self.assertEqual(orders_ground_heavy[0].arguments["type"], "ARMCK")   # constructors under target
        self.assertEqual(orders_constructors[0].arguments["type"], "ARMPW")   # constructors saturated

    def test_queued_units_count_towards_composition(self):
        # The factory already queues 6 constructors (depth 8): the constructor
        # share saturates and the next order flips to ground combat.
        snap = self._snapshot(ground=6)
        plan = _plan(production={"anti_air": 0, "ground_combat": 60, "constructors": 40})
        without, _, _ = self._orders(plan, snap, depth=8)
        self.assertEqual(without[0].arguments["type"], "ARMCK")  # constructors under target
        queues = {3: {"primary": [{"build": "ARMCK", "count": 6}], "secondary": []}}
        with_queue, _, _ = self._orders(plan, snap, queues=queues, depth=8)
        self.assertEqual(with_queue[0].arguments["type"], "ARMPW")  # constructors saturated by the queue

    def test_parameter_2_queue_counts_multiplicity(self):
        # OA serialises a factory queue entry's remaining count in
        # parameter_2 (no "count" key); 6 queued constructors must saturate
        # the constructor share exactly as the count-keyed form does.
        snap = self._snapshot(ground=6)
        plan = _plan(production={"anti_air": 0, "ground_combat": 60, "constructors": 40})
        queues = {3: {"primary": [{"build": "ARMCK", "parameter_2": 6}], "secondary": []}}
        orders, _, _ = self._orders(plan, snap, queues=queues, depth=8)
        self.assertEqual(orders[0].arguments["type"], "ARMPW")  # queue saturates constructors

    def test_two_factories_do_not_duplicate_the_same_role(self):
        # Both factories see one projected composition: the first factory's
        # order closes the constructor gap, so the second factory takes the
        # next role instead of ordering a second constructor.
        units = [_unit(1, "ARMCOM", 500, 500, health=3000), _unit(2, "ARMCK", 520, 500),
                 _unit(3, "ARMLAB", 600, 500), _unit(4, "ARMLAB", 620, 500)]
        units += [_combat(20 + i, 640 + i * 10, 540) for i in range(6)]
        plan = _plan(production={"anti_air": 0, "ground_combat": 70, "constructors": 30})
        mgr = ProductionManager()
        executor = FakeExecutor()
        executor.base = (500, 500)
        orders, _journal, active = mgr.plan_orders(
            snapshot=_snapshot(units), plan=plan, catalog=MANAGER_CATALOG,
            executor=executor, queues={}, arbiter=Arbiter(), plan_id="v2p-0001",
            depth=3, tick=100)
        self.assertTrue(active)
        self.assertEqual([o.arguments["type"] for o in orders], ["ARMCK", "ARMPW"])

    def test_no_factory_manager_inactive(self):
        snap = _snapshot([_unit(1, "ARMCOM", 500, 500, health=3000), _unit(2, "ARMCK", 520, 500)])
        orders, _journal, active = self._orders(_plan(), snap)
        self.assertFalse(active)
        self.assertEqual(orders, [])

    def test_resource_strain_caps_the_queue_depth(self):
        # A drained metal reserve caps the queue depth at 1 and marks the
        # deviation (do not over-queue on a drained reserve).
        units = [_unit(1, "ARMCOM", 500, 500, health=3000), _unit(2, "ARMCK", 520, 500),
                 _unit(3, "ARMLAB", 600, 500)] + [_combat(20 + i, 640 + i * 10, 540) for i in range(6)]
        strained_economy = {"metal": {"amount": 10.0, "storage": 3000.0, "income": 1.0, "expense": 5.0},
                            "energy": {"amount": 900.0, "storage": 3000.0, "income": 40.0, "expense": 20.0}}
        snap = _snapshot(units, economy=strained_economy)
        plan = _plan(production={"anti_air": 0, "ground_combat": 0, "constructors": 100})
        orders, journal, active = self._orders(plan, snap, depth=5)
        self.assertTrue(active)
        self.assertTrue(orders)
        self.assertTrue(all(o.meta.get("strained") for o in orders))
        self.assertTrue(all(o.deviation == "resource_strain_depth_capped" for o in orders))

    def test_idle_when_composition_meets_targets(self):
        # Composition already exceeds every producible target -> the factory
        # idles this step, recorded (not a silent gap).
        snap = self._snapshot(ground=0, extra_constructors=8)  # constructors ~90%
        # every producible role's share is at or above its target
        plan = _plan(production={"anti_air": 0, "ground_combat": 0, "constructors": 100})
        orders, journal, active = self._orders(plan, snap)
        self.assertTrue(active)
        self.assertEqual(orders, [])
        self.assertTrue(any(j.get("result") == "idle" for j in journal))


# --------------------------------------------------------------------- C.2 army

class ArmyManagerTests(unittest.TestCase):
    def _base_snapshot(self, far=(), near=(), commander_health=3000, enemies=None, threats=None):
        units = [_unit(1, "ARMCOM", 500, 500, health=commander_health),
                 _unit(2, "ARMCK", 520, 500)]
        units += list(near)
        units += list(far)
        return _snapshot(units, enemies=enemies, threats=threats)

    def _orders(self, plan, snap, queues=None, emergency=None, critical=None):
        mgr = ArmyManager()
        executor = FakeExecutor()
        executor.base = (500, 500)
        return mgr.plan_orders(snapshot=snap, plan=plan, executor=executor,
                               queues=queues or {}, arbiter=Arbiter(), plan_id="v2p-0001",
                               tick=100, catalog=MANAGER_CATALOG, base_zone="w",
                               emergency=emergency, critical=critical or [])

    def test_different_plans_produce_different_army_orders(self):
        # Identical snapshot: 4 combat units far from base.  Plan A keeps no
        # reserve (aggressive) -> no recall; plan B keeps 90% reserve -> the far
        # units are recalled to base.  The ACTUAL orders differ.
        far = [_combat(10 + i, 3000 + i * 20, 3000) for i in range(4)]
        snap = self._base_snapshot(far=far)
        plan_a = _plan(army={"stance": "aggressive", "reserve_percent": 0, "allow_counterattack": True})
        plan_b = _plan(army={"stance": "defensive", "reserve_percent": 90, "allow_counterattack": False})
        orders_a, _ja = self._orders(plan_a, snap)
        orders_b, _jb = self._orders(plan_b, snap)
        self.assertEqual(orders_a, [])                        # no reserve to hold
        self.assertTrue(orders_b)                             # recall to restore reserve
        self.assertTrue(all(o.defensive for o in orders_b))
        self.assertEqual(orders_b[0].arguments["kind"], "guard")  # guard the commander

    def test_recall_on_commander_threat(self):
        # A threatened commander recalls available far groups even with no
        # reserve requirement (immediate defence, independent of reserve).
        far = [_combat(10 + i, 3000 + i * 20, 3000) for i in range(3)]
        snap = self._base_snapshot(far=far)
        plan = _plan(army={"stance": "aggressive", "reserve_percent": 0, "allow_counterattack": True})
        emergency = {"trigger": "commander_critical_health", "detail": {"health": 800}}
        orders, journal = self._orders(plan, snap, emergency=emergency)
        self.assertTrue(orders)
        self.assertTrue(all(o.defensive for o in orders))
        self.assertTrue(any(j.get("event") == "recall" and j.get("reason") == "threat_recall"
                            for j in journal))

    def test_recall_on_visible_enemy_near_base(self):
        far = [_combat(10, 3000, 3000)]
        enemies = [{"id": 50, "type": "ARMPW", "owner": 1, "position": [600, 0, 600]}]
        snap = self._base_snapshot(far=far, enemies=enemies)
        plan = _plan(army={"stance": "aggressive", "reserve_percent": 0, "allow_counterattack": True})
        orders, journal = self._orders(plan, snap)
        self.assertTrue(orders)  # enemy near base -> threat -> recall
        self.assertTrue(orders[0].defensive)

    def test_no_attack_on_invisible_target(self):
        # A stale (invisible) enemy near base must NOT trigger a counterattack.
        near = [_combat(10, 550, 550)]
        snap = self._base_snapshot(near=near)
        snap["enemies"] = {"50": {"id": 50, "type": "ARMPW", "owner": 1,
                                  "position": [600, 0, 600], "status": "stale"}}
        plan = _plan(army={"stance": "defensive", "reserve_percent": 0, "allow_counterattack": True})
        orders, _journal = self._orders(plan, snap)
        self.assertFalse(any(o.arguments.get("kind") == "attack" for o in orders))

    def test_counterattack_only_when_allowed_and_visible(self):
        # A recalled unit at base counterattacks a VISIBLE enemy just beyond the
        # defence radius only when allow_counterattack is set; the threat has
        # passed (the enemy is outside the recall radius).
        near = [_combat(10, 550, 550)]
        executor = FakeExecutor()
        executor.base = (500, 500)
        # enemy at distance 1000 from base: beyond FAR_ROUTE_RADIUS (900, not a
        # threat) but inside COUNTERATTACK_RADIUS (1400).
        enemy = {"id": 50, "type": "ARMPW", "owner": 1, "position": [1500, 0, 500]}
        plan_allow = _plan(army={"stance": "defensive", "reserve_percent": 0, "allow_counterattack": True})
        plan_deny = _plan(army={"stance": "defensive", "reserve_percent": 0, "allow_counterattack": False})

        snap_visible = self._base_snapshot(near=near, enemies=[enemy])
        mgr = ArmyManager()
        mgr._recalled[10] = 50
        orders_allow, _ = mgr.plan_orders(
            snapshot=snap_visible, plan=plan_allow, executor=executor, queues={},
            arbiter=Arbiter(), plan_id="v2p-1", tick=200, catalog=MANAGER_CATALOG,
            base_zone="w", emergency=None, critical=[])
        attacks = [o for o in orders_allow if o.arguments.get("kind") == "attack"]
        self.assertTrue(attacks)
        self.assertEqual(attacks[0].arguments["target"], 50)  # the VISIBLE enemy

        mgr_deny = ArmyManager()
        mgr_deny._recalled[10] = 50
        orders_deny, _ = mgr_deny.plan_orders(
            snapshot=snap_visible, plan=plan_deny, executor=executor, queues={},
            arbiter=Arbiter(), plan_id="v2p-1", tick=200, catalog=MANAGER_CATALOG,
            base_zone="w", emergency=None, critical=[])
        self.assertFalse(any(o.arguments.get("kind") == "attack" for o in orders_deny))

    def test_return_after_threat_is_journalled(self):
        # Threat passed + counterattack not allowed -> the recalled units hold
        # at base and the recall_cleared event is journalled (v1 resumes the
        # task when the plan allows risky actions).
        near = [_combat(10, 550, 550)]
        executor = FakeExecutor()
        executor.base = (500, 500)
        snap = self._base_snapshot(near=near)  # no enemies, no threats
        plan = _plan(army={"stance": "defensive", "reserve_percent": 0, "allow_counterattack": False})
        mgr = ArmyManager()
        mgr._recalled[10] = 50
        orders, journal = mgr.plan_orders(
            snapshot=snap, plan=plan, executor=executor, queues={}, arbiter=Arbiter(),
            plan_id="v2p-1", tick=200, catalog=MANAGER_CATALOG, base_zone="w",
            emergency=None, critical=[])
        self.assertFalse(any(o.arguments.get("kind") == "attack" for o in orders))
        self.assertTrue(any(j.get("event") == "recall_cleared" for j in journal))

    def test_recall_not_reissued_while_guard_in_queue(self):
        # The fix3 series re-issued the same guard every step: the queue
        # check must suppress the duplicate while the order is live.
        far = [_combat(10, 3000, 3000)]
        snap = self._base_snapshot(far=far)
        plan = _plan(army={"stance": "defensive", "reserve_percent": 90, "allow_counterattack": False})
        mgr = ArmyManager()
        executor = FakeExecutor()
        executor.base = (500, 500)
        first, _ = mgr.plan_orders(snapshot=snap, plan=plan, executor=executor, queues={},
                                   arbiter=Arbiter(), plan_id="v2p-1", tick=100,
                                   catalog=MANAGER_CATALOG, base_zone="w",
                                   emergency=None, critical=[])
        self.assertTrue(first)
        queues = {10: {"primary": [{"kind": "Guard", "target": 1}], "secondary": []}}
        second, journal = mgr.plan_orders(snapshot=snap, plan=plan, executor=executor,
                                          queues=queues, arbiter=Arbiter(), plan_id="v2p-1",
                                          tick=220, catalog=MANAGER_CATALOG, base_zone="w",
                                          emergency=None, critical=[])
        self.assertEqual(second, [])
        self.assertTrue(any(j.get("event") == "recall" and j.get("skipped_duplicate") == [10]
                            for j in journal))

    def test_recall_not_reissued_while_executing_without_queue_entry(self):
        # OA consumes a guard order once the unit starts marching, so the
        # next observation's queue is empty although the recall is live.
        # Issued-state memory (not the queue) must suppress the duplicate.
        far = [_combat(10, 3000, 3000)]
        snap = self._base_snapshot(far=far)
        plan = _plan(army={"stance": "defensive", "reserve_percent": 90, "allow_counterattack": False})
        mgr = ArmyManager()
        executor = FakeExecutor()
        executor.base = (500, 500)
        first, _ = mgr.plan_orders(snapshot=snap, plan=plan, executor=executor, queues={},
                                   arbiter=Arbiter(), plan_id="v2p-1", tick=100,
                                   catalog=MANAGER_CATALOG, base_zone="w", emergency=None, critical=[])
        self.assertTrue(first)
        orders, journal = mgr.plan_orders(snapshot=snap, plan=plan, executor=executor, queues={},
                                          arbiter=Arbiter(), plan_id="v2p-1", tick=220,
                                          catalog=MANAGER_CATALOG, base_zone="w",
                                          emergency=None, critical=[])
        self.assertEqual(orders, [])  # executing: no re-issue despite empty queue
        self.assertTrue(any(j.get("event") == "recall" and j.get("skipped_duplicate") == [10]
                            for j in journal))

    def test_recall_suppressed_while_unit_makes_progress(self):
        # A unit closing on the base (distance shrinking) is never
        # re-ordered, however long the march takes.
        snap_far = self._base_snapshot(far=[_combat(10, 3000, 3000)])
        snap_closer = self._base_snapshot(far=[_combat(10, 2000, 2000)])
        plan = _plan(army={"stance": "defensive", "reserve_percent": 90, "allow_counterattack": False})
        mgr = ArmyManager()
        executor = FakeExecutor()
        executor.base = (500, 500)
        mgr.plan_orders(snapshot=snap_far, plan=plan, executor=executor, queues={},
                        arbiter=Arbiter(), plan_id="v2p-1", tick=100,
                        catalog=MANAGER_CATALOG, base_zone="w", emergency=None, critical=[])
        orders, _ = mgr.plan_orders(snapshot=snap_closer, plan=plan, executor=executor, queues={},
                                    arbiter=Arbiter(), plan_id="v2p-1", tick=100 + 2400,
                                    catalog=MANAGER_CATALOG, base_zone="w",
                                    emergency=None, critical=[])
        self.assertEqual(orders, [])  # progress refreshes the window

    def test_recall_stuck_reissue_is_throttled(self):
        far = [_combat(10, 3000, 3000)]
        snap = self._base_snapshot(far=far)
        plan = _plan(army={"stance": "defensive", "reserve_percent": 90, "allow_counterattack": False})
        mgr = ArmyManager()
        executor = FakeExecutor()
        executor.base = (500, 500)
        queues = {10: {"primary": [{"kind": "Guard", "target": 1}], "secondary": []}}
        mgr.plan_orders(snapshot=snap, plan=plan, executor=executor, queues={},
                        arbiter=Arbiter(), plan_id="v2p-1", tick=100,
                        catalog=MANAGER_CATALOG, base_zone="w", emergency=None, critical=[])
        # Unit never moved, order still queued: after the stuck window one
        # re-issue is allowed, the next step is suppressed again.
        orders, _ = mgr.plan_orders(snapshot=snap, plan=plan, executor=executor, queues=queues,
                                    arbiter=Arbiter(), plan_id="v2p-1", tick=100 + 1200,
                                    catalog=MANAGER_CATALOG, base_zone="w",
                                    emergency=None, critical=[])
        self.assertTrue(orders)
        self.assertEqual(orders[0].meta["issue_reasons"]["10"], "recall_stuck")
        orders, _ = mgr.plan_orders(snapshot=snap, plan=plan, executor=executor, queues=queues,
                                    arbiter=Arbiter(), plan_id="v2p-1", tick=100 + 1200 + 120,
                                    catalog=MANAGER_CATALOG, base_zone="w",
                                    emergency=None, critical=[])
        self.assertEqual(orders, [])

    def test_counterattack_not_reissued_while_attack_in_queue(self):
        near = [_combat(10, 550, 550)]
        enemy = {"id": 50, "type": "ARMPW", "owner": 1, "position": [1500, 0, 500]}
        snap = self._base_snapshot(near=near, enemies=[enemy])
        plan = _plan(army={"stance": "defensive", "reserve_percent": 0, "allow_counterattack": True})
        mgr = ArmyManager()
        mgr._recalled[10] = 50
        executor = FakeExecutor()
        executor.base = (500, 500)
        queues = {10: {"primary": [{"kind": "Attack", "target": 50}], "secondary": []}}
        orders, _ = mgr.plan_orders(snapshot=snap, plan=plan, executor=executor, queues=queues,
                                    arbiter=Arbiter(), plan_id="v2p-1", tick=200,
                                    catalog=MANAGER_CATALOG, base_zone="w",
                                    emergency=None, critical=[])
        self.assertFalse(any(o.arguments.get("kind") == "attack" for o in orders))

    def test_distant_threat_does_not_recall(self):
        # A threat far from the base zone must not recall the army home.
        far = [_combat(10, 3000, 3000)]
        snap = self._base_snapshot(far=far, threats=[
            {"sector": "22", "zone": "se", "threat": 80.0, "distance_cells": 40.0}])
        plan = _plan(army={"stance": "aggressive", "reserve_percent": 0, "allow_counterattack": True})
        orders, _journal = self._orders(plan, snap)
        self.assertEqual(orders, [])  # reserve 0, distant threat -> no recall


# --------------------------------------------------------------------- ownership merge

class MergeOwnershipTests(unittest.TestCase):
    def test_defensive_recall_preempts_offensive_attack(self):
        v1 = [Action({"units": [10], "kind": "attack", "target": 50, "append": False},
                     "army attacks visible unit 50")]
        recall = _recall_order((10,))
        journal = []
        merged = merge_orders(v1, [recall], journal, tick=100)
        self.assertFalse(any(a.arguments.get("kind") == "attack" for a in merged))
        self.assertTrue(any(a.arguments.get("kind") == "guard" for a in merged))
        self.assertTrue(any(j["event"] == "preemption" for j in journal))

    def test_batch_attack_is_split_not_dropped_whole(self):
        v1 = [Action({"units": [10, 11, 12], "kind": "attack", "target": 50, "append": False},
                     "army attacks")]
        recall = _recall_order((11,))
        journal = []
        merged = merge_orders(v1, [recall], journal, tick=100)
        attack = [a for a in merged if a.arguments.get("kind") == "attack"]
        self.assertEqual(attack[0].arguments["units"], [10, 12])  # 11 removed
        self.assertTrue(any(j["event"] == "preemption" for j in journal))

    def test_non_defensive_order_yields_to_v1(self):
        v1 = [Action({"units": [10], "kind": "attack", "target": 50, "append": False},
                     "army attacks")]
        yield_order = _recall_order((10,), defensive=False)
        journal = []
        merged = merge_orders(v1, [yield_order], journal, tick=100)
        self.assertTrue(any(a.arguments.get("kind") == "attack" for a in merged))
        self.assertFalse(any(a.arguments.get("kind") == "guard" for a in merged))
        self.assertTrue(any(j["event"] == "yielded" for j in journal))

    def test_production_orders_pass_through(self):
        v1 = []
        prod = _production_order(3)
        journal = []
        merged = merge_orders(v1, [prod], journal, tick=100)
        self.assertEqual(len([a for a in merged if a.arguments.get("kind") == "factory"]), 1)


def _recall_order(units, defensive=True):
    return ManagerOrder(direction="army", target="threat_recall",
                        arguments={"units": list(units), "kind": "guard", "target": 1,
                                   "append": False},
                        reason="army threat_recall", units=tuple(units), defensive=defensive)


def _production_order(factory_id):
    return ManagerOrder(direction="production", target="ground gap",
                        arguments={"units": [factory_id], "kind": "factory", "type": "ARMPW",
                                   "count": 1, "append": True},
                        reason="plan production ground", units=(factory_id,))


# --------------------------------------------------------------------- engine wiring

class EngineWiringTests(unittest.TestCase):
    def test_engine_returns_manager_orders_and_merges(self):
        # A snapshot with a factory (builds all three roles) and ground units;
        # the fixed offense plan routes the factory.  engine.step returns
        # manager_orders and zeroes the factory_queue knob while the manager
        # owns the queues.
        units = [_unit(1, "ARMCOM", 500, 500, health=3000), _unit(2, "ARMCK", 520, 500),
                 _unit(3, "ARMLAB", 600, 500)] + [_combat(20 + i, 640 + i * 10, 540)
                                                   for i in range(6)]
        obs = observation(0, units=units)
        engine = V2Engine(run_id="t", style="offense", planner="fixed",
                          catalog=MANAGER_CATALOG, executor=FakeExecutor())
        engine.executor.base = (500, 500)
        result = engine.step(obs)
        self.assertIn("manager_orders", result)
        self.assertTrue(result["production_manager_active"])
        self.assertEqual(engine.executor.config["factory_queue"], 0)  # v1 suppressed
        prod = [o for o in result["manager_orders"] if o.direction == "production"]
        self.assertTrue(prod)
        merged, records = engine.merge_manager_orders([], result["manager_orders"], tick=0)
        self.assertTrue(any(a.arguments.get("kind") == "factory" for a in merged))
        engine.close()

    def test_immediate_defence_without_llm(self):
        # No LLM (fixed planner); a commander under fire still triggers the
        # recall from the local snapshot.
        units = [_unit(1, "ARMCOM", 500, 500, health=800), _unit(2, "ARMCK", 520, 500),
                 _combat(10, 3000, 3000)]
        obs = observation(0, units=units)
        engine = V2Engine(run_id="t", style="offense", planner="fixed",
                          catalog=MANAGER_CATALOG, executor=FakeExecutor())
        engine.executor.base = (500, 500)
        result = engine.step(obs)
        self.assertTrue(result["emergency"])  # fired locally, no LLM
        recalls = [o for o in result["manager_orders"] if o.direction == "army" and o.defensive]
        self.assertTrue(recalls)
        engine.close()

    def test_manager_journal_carries_plan_id_and_source(self):
        units = [_unit(1, "ARMCOM", 500, 500, health=3000), _unit(2, "ARMCK", 520, 500),
                 _unit(3, "ARMLAB", 600, 500)] + [_combat(20 + i, 640 + i * 10, 540)
                                                   for i in range(6)]
        obs = observation(0, units=units)
        engine = V2Engine(run_id="t", style="offense", planner="fixed",
                          catalog=MANAGER_CATALOG, executor=FakeExecutor())
        engine.executor.base = (500, 500)
        result = engine.step(obs)
        manager_records = [r for r in result["records"] if r["kind"] == "v2_manager"]
        self.assertTrue(manager_records)
        for record in manager_records:
            data = record["data"]
            self.assertIn("plan_id", data)
            self.assertIn("plan_source", data)
            self.assertIn("direction", data)
        engine.close()


if __name__ == "__main__":
    unittest.main()

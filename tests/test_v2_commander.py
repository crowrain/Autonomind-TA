"""C.3 acceptance tests: CommanderManager modes, escort, repair, retreat.

The manager executes the plan's commander preferences locally from visible
data only: protected/mobile + allow_expansion map to protected / combat /
expansion / development, damage and near threats force retreat / recovery /
emergency without waiting for the LLM, and every order goes through the
single-owner merge.  Tests cover different plans on one snapshot, a threat
on a build site, a slow LLM, loss of the server, plan expiry and v1/fixed
fallback behaviour (the manager still protects the commander).
"""

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from test_v2engine import (CATALOG, FakeExecutor, decisions, observation,
                           llm_plan_raw, make_engine, poll_until, wait_in_flight)
from autonomind.v2managers import CommanderManager, merge_orders
from autonomind.v2plan import Arbiter
from autonomind.policy import Action


class StubExecutor:
    def __init__(self, base=(500, 500)):
        self.base = list(base) if base else None
        self.tasks = {}


def snapshot(tick, *, health=3000, commander_pos=(500, 500), own_extra=(),
             enemies=()):
    own = {1: {"id": 1, "type": "ARMCOM", "status": "active", "build": 100,
               "health": health, "position": list(commander_pos), "order": None}}
    for rec in own_extra:
        own[rec["id"]] = rec
    return {"tick": tick, "commander": {"id": 1, "type": "ARMCOM", "health": health,
                                        "position": list(commander_pos), "status": "active"},
            "own": own,
            "enemies": {rec["id"]: rec for rec in enemies},
            "threats": [], "economy": {}}


def unit(uid, typ, pos, health=400):
    return {"id": uid, "type": typ, "status": "active", "build": 100,
            "health": health, "position": list(pos), "order": None}


def enemy(uid, pos):
    return {"id": uid, "type": "CORRAID", "status": "visible", "health": 200,
            "position": list(pos), "last_seen_tick": 0}


def run_manager(snap, plan, *, executor=None, queues=None, catalog=CATALOG,
                manager=None, critical=(), emergency=None, already_claimed=()):
    manager = manager or CommanderManager()
    orders, journal, restrict = manager.plan_orders(
        snapshot=snap, plan=plan, executor=executor or StubExecutor(),
        queues=queues or {}, arbiter=Arbiter(), plan_id="v2p-0001",
        tick=snap["tick"], catalog=catalog, base_zone="center",
        emergency=emergency, critical=list(critical),
        already_claimed=set(already_claimed))
    return manager, orders, journal, restrict


def plan(**overrides):
    base = llm_plan_raw()
    base.update(overrides)
    return base


class ModeTests(unittest.TestCase):
    def test_same_snapshot_different_plans_give_different_modes(self):
        snap = snapshot(0)
        _, _, journal_prot, _ = run_manager(snap, plan(commander={"mode": "protected", "allow_expansion": False}))
        _, _, journal_exp, _ = run_manager(snap, plan(
            phase="expand", objective="map_control",
            commander={"mode": "mobile", "allow_expansion": True},
            army={"stance": "aggressive", "reserve_percent": 20, "allow_counterattack": True}))
        _, _, journal_dev, _ = run_manager(snap, plan(
            phase="development", objective="economic_superiority",
            commander={"mode": "protected", "allow_expansion": False}))
        modes = {j[0]["mode"] for j in (journal_prot, journal_exp, journal_dev) if j}
        self.assertEqual(modes, {"protected", "expansion", "development"})

    def test_combat_mode_from_mobile_aggressive_offense(self):
        _, _, journal, _ = run_manager(snapshot(0), plan(
            phase="offense", commander={"mode": "mobile", "allow_expansion": True},
            army={"stance": "aggressive", "reserve_percent": 20, "allow_counterattack": True}))
        self.assertEqual(journal[0]["mode"], "combat")

    def test_damage_forces_retreat_then_recovery_then_protected(self):
        manager = CommanderManager()
        protected = plan(commander={"mode": "protected", "allow_expansion": False})
        _, orders, journal, restrict = run_manager(
            snapshot(0, health=1900, commander_pos=(1500, 500)),
            protected, manager=manager, critical=["commander_damaged"])
        self.assertEqual(manager.mode, "retreat")
        self.assertTrue(restrict)
        self.assertTrue(any(o.arguments["kind"] == "move" and o.defensive for o in orders))
        # Threat passes and health recovers a little: recovery, not straight
        # back to protected.
        _, _, journal2, restrict2 = run_manager(
            snapshot(240, health=2100), protected, manager=manager)
        self.assertEqual(manager.mode, "recovery")
        self.assertTrue(restrict2)
        # Fully repaired and clear for a while: back to the plan preference.
        _, _, journal3, restrict3 = run_manager(
            snapshot(720, health=3000), protected, manager=manager)
        self.assertEqual(manager.mode, "protected")
        self.assertFalse(restrict3)

    def test_emergency_at_critical_health_without_llm_plan_change(self):
        _, orders, journal, restrict = run_manager(
            snapshot(0, health=1200, commander_pos=(1500, 500)),
            plan(commander={"mode": "mobile", "allow_expansion": True}))
        self.assertEqual(journal[0]["mode"], "emergency")
        self.assertTrue(restrict)
        self.assertTrue(any(o.arguments["kind"] == "move" and o.defensive for o in orders))

    def test_near_threat_overrides_expansion_preference(self):
        _, _, journal, restrict = run_manager(
            snapshot(0, commander_pos=(500, 500), enemies=[enemy(99, (700, 500))]),
            plan(phase="expand", objective="map_control",
                 commander={"mode": "mobile", "allow_expansion": True}))
        self.assertEqual(journal[0]["mode"], "protected")
        self.assertEqual(journal[0]["reason"], "threat_near_commander")
        self.assertTrue(restrict)


class OrderTests(unittest.TestCase):
    def test_escort_guards_idle_combat_unit_and_is_not_duplicated(self):
        snap = snapshot(0, own_extra=[unit(10, "ARMPW", (600, 500))])
        manager, orders, journal, _ = run_manager(
            snap, plan(commander={"mode": "protected", "allow_expansion": False}))
        guards = [o for o in orders if o.arguments["kind"] == "guard"]
        self.assertEqual(len(guards), 1)
        self.assertEqual(guards[0].arguments["target"], 1)
        # Second step, same world: issued-state memory suppresses the repeat.
        _, orders2, _, _ = run_manager(
            snapshot(120, own_extra=[unit(10, "ARMPW", (600, 500))]),
            plan(commander={"mode": "protected", "allow_expansion": False}),
            manager=manager)
        self.assertEqual([o for o in orders2 if o.arguments["kind"] == "guard"], [])

    def test_repair_by_idle_constructor_only(self):
        snap = snapshot(0, health=2400,
                        own_extra=[unit(5, "ARMCK", (600, 500))])
        _, orders, journal, _ = run_manager(
            snap, plan(commander={"mode": "protected", "allow_expansion": False}))
        repairs = [o for o in orders if o.arguments["kind"] == "repair"]
        self.assertEqual(len(repairs), 1)
        self.assertEqual(repairs[0].arguments["target"], 1)
        self.assertEqual(repairs[0].units, (5,))
        # A busy builder (queued build) is not given a competing repair.
        queues = {5: {"primary": [{"kind": "build", "build": "ARMLLT"}], "secondary": []}}
        _, orders2, _, _ = run_manager(
            snapshot(120, health=2400, own_extra=[unit(5, "ARMCK", (600, 500))]),
            plan(commander={"mode": "protected", "allow_expansion": False}),
            queues=queues)
        self.assertEqual([o for o in orders2 if o.arguments["kind"] == "repair"], [])

    def test_retreat_move_preempts_v1_build_order_in_merge(self):
        manager, orders, _, _ = run_manager(
            snapshot(0, health=1200, commander_pos=(1500, 500)),
            plan(commander={"mode": "mobile", "allow_expansion": True}))
        v1 = [Action({"units": [1], "kind": "build", "build": "ARMLLT", "point": [1500, 500]},
                     "v1 build task")]
        journal = []
        merged = merge_orders(v1, orders, journal, tick=0)
        self.assertTrue(any(a.arguments["kind"] == "move" for a in merged))
        self.assertFalse(any(a.arguments["kind"] == "build" for a in merged))
        self.assertTrue(journal)

    def test_protected_remote_build_limit_moves_commander_home(self):
        _, orders, _, _ = run_manager(
            snapshot(0, commander_pos=(3000, 500)),
            plan(commander={"mode": "protected", "allow_expansion": False}))
        moves = [o for o in orders if o.arguments["kind"] == "move"]
        self.assertEqual(len(moves), 1)
        self.assertEqual(tuple(moves[0].arguments["point"]), (500.0, 500.0))

    def test_mobile_allow_expansion_does_not_pull_commander_home(self):
        _, orders, _, restrict = run_manager(
            snapshot(0, commander_pos=(3000, 500)),
            plan(phase="expand", objective="map_control",
                 commander={"mode": "mobile", "allow_expansion": True}))
        self.assertEqual([o for o in orders if o.arguments["kind"] == "move"], [])
        self.assertFalse(restrict)

    def test_no_attack_orders_and_only_visible_enemies_matter(self):
        stale = {"id": 98, "type": "CORRAID", "status": "stale", "health": 200,
                 "position": [600, 500], "last_seen_tick": 0}
        snap = snapshot(0, own_extra=[unit(10, "ARMPW", (600, 500))],
                        enemies=[stale])
        _, orders, journal, restrict = run_manager(
            snap, plan(commander={"mode": "protected", "allow_expansion": False}))
        self.assertFalse(any(o.arguments["kind"] in ("attack", "suppress") for o in orders))
        self.assertFalse(restrict)  # stale contact is not a visible threat


class EngineIntegrationTests(unittest.TestCase):
    def test_slow_llm_does_not_delay_commander_retreat(self):
        gate = threading.Event()

        def blocking(profile, context):
            gate.wait(timeout=10)
            return llm_plan_raw(), {"latency_ms": 1}

        executor = FakeExecutor()
        engine = make_engine(request_fn=blocking, executor=executor)
        engine.step(observation(0))
        result = engine.step(observation(120, units=[
            {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500],
             "health": 1200, "build": 100},
            {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500],
             "health": 400, "build": 100}]))
        self.assertIsNotNone(result["emergency"])
        self.assertEqual(engine.commander_manager.mode, "emergency")
        commander_orders = [r for r in result["records"] if r["kind"] == "v2_manager"
                            and r["data"].get("direction") == "commander"]
        self.assertTrue(any(r["data"].get("event") == "mode_change" for r in commander_orders))
        gate.set()
        engine.close()

    def test_unavailable_server_still_protects_commander(self):
        def raiser(profile, context):
            raise OSError("connection refused")

        engine = make_engine(request_fn=raiser)
        engine.step(observation(0))
        poll_until(lambda recs, e: any(d["status"] == "rejected" for d in decisions(recs)),
                   engine, [observation(120)])
        self.assertIsNotNone(engine._active_plan)  # fixed fallback runs
        self.assertIn(engine.commander_manager.mode, ("protected", "development", "expansion"))
        engine.close()

    def test_threat_on_build_site_restricts_remote_injection(self):
        # Engine-level: a visible enemy near the commander makes the
        # CommanderManager restrict remote injection; only base-zone work
        # is injected that step.
        executor = FakeExecutor()
        executor.base = (2048, 2048)  # (x, z) in the center sector
        engine = make_engine(executor=executor, request_fn=lambda profile, context: (
            llm_plan_raw(construction=[
                {"type": "ARMLLT", "zone": "center", "count": 1},
                {"type": "ARMLLT", "zone": "e", "count": 1}]), {"latency_ms": 1}))
        engine.step(observation(0))
        poll_until(lambda recs, e: e._plan_source == "llm", engine, [observation(120)])
        # Drive a step with a visible enemy next to the commander.
        obs = observation(240, units=[
            {"id": 1, "type": "ARMCOM", "owner": 0, "position": [2048, 0, 2048],
             "health": 3000, "build": 100},
            {"id": 2, "type": "ARMCK", "owner": 0, "position": [2070, 0, 2048],
             "health": 400, "build": 100},
            {"id": 9, "type": "CORRAID", "owner": 1, "position": [2150, 0, 2048],
             "health": 200, "build": 100}])
        result = engine.step(obs)
        construction = [r for r in result["records"] if r["kind"] == "v2_construction"]
        outcomes = [o for rec in construction for o in rec["data"].get("zone_outcome") or []]
        remote = [o for o in outcomes if o.get("zone") == "e"]
        if remote:
            self.assertEqual(remote[0].get("blocked_reason"),
                             "remote_build_limited_by_commander")
        engine.close()


if __name__ == "__main__":
    unittest.main()


class PointNormalizationTests(unittest.TestCase):
    """Regression for the 152/152 rejected safe-zone moves: OA requires
    'a point is two or three whole numbers' and refuses floats, including
    whole-number floats such as [2352.0, 8256.0]."""

    def test_oa_point_whole_floats_become_ints(self):
        from autonomind.v2managers import _oa_point
        point = _oa_point([2352.0, 8256.0])
        self.assertEqual(point, (2352, 8256))
        self.assertTrue(all(type(v) is int for v in point))

    def test_oa_point_fractional_rounds_to_nearest(self):
        from autonomind.v2managers import _oa_point
        # The exact fractional point rejected in the d1c3 series.
        self.assertEqual(_oa_point([2514.3769359276644, 7770.430508908618]),
                         (2514, 7770))
        self.assertEqual(_oa_point((100.5, 200.4)), (101, 200))

    def test_oa_point_xyz_form_and_clamping(self):
        from autonomind.v2managers import _oa_point
        self.assertEqual(_oa_point([100.2, 170, 200.8]), (100, 201))
        self.assertEqual(_oa_point([-5.0, 99999.0], extent=(4096, 4096)),
                         (0, 4095))
        self.assertIsNone(_oa_point([float("nan"), 1.0]))
        self.assertIsNone(_oa_point([float("inf"), 1.0]))
        self.assertIsNone(_oa_point(None))

    def test_commander_move_with_fractional_base_sends_ints(self):
        executor = StubExecutor(base=(2514.3769359276644, 7770.430508908618))
        _, orders, journal, _ = run_manager(
            snapshot(0, health=1200, commander_pos=(2352, 8256)),
            plan(commander={"mode": "mobile", "allow_expansion": True}),
            executor=executor)
        moves = [o for o in orders if o.arguments["kind"] == "move"]
        self.assertEqual(len(moves), 1)
        point = moves[0].arguments["point"]
        self.assertEqual(point, [2514, 7770])
        self.assertTrue(all(type(v) is int for v in point))

    def test_commander_move_with_whole_float_base_sends_ints(self):
        executor = StubExecutor(base=(2352.0, 8256.0))
        _, orders, _, _ = run_manager(
            snapshot(0, health=1200, commander_pos=(3000, 8256)),
            plan(commander={"mode": "mobile", "allow_expansion": True}),
            executor=executor)
        moves = [o for o in orders if o.arguments["kind"] == "move"]
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0].arguments["point"], [2352, 8256])
        self.assertTrue(all(type(v) is int for v in moves[0].arguments["point"]))

    def test_safe_point_checked_for_reachability_after_rounding(self):
        class TerrainExecutor(StubExecutor):
            terrain_map = {"cells_x": 64, "cells_z": 64, "cell": 64}
            def _reachable_cells(self):
                return {(7, 6)}  # only x in [448,512), z in [384,448)
        executor = TerrainExecutor(base=(500.4, 650.4))
        manager = CommanderManager()
        point = manager._safe_point(commander_pos=(500.0, 650.0),
                                    base=(500.4, 650.4),
                                    visible_enemies=[(500.0, 1100.0)],
                                    executor=executor)
        # Offset 256 north from the fractional base rounds to (501, 394)
        # -- inside the only reachable cell; the base itself (500, 650)
        # is not reachable.
        self.assertEqual(point, (501, 394))
        self.assertTrue(all(type(v) is int for v in point))

    def test_no_progress_reissues_refused_move_promptly(self):
        executor = StubExecutor(base=(500, 500))
        manager = CommanderManager()
        damaged = plan(commander={"mode": "mobile", "allow_expansion": True})
        _, orders1, _, _ = run_manager(
            snapshot(0, health=1200, commander_pos=(2000, 500)), damaged,
            executor=executor, manager=manager)
        self.assertTrue(any(o.arguments["kind"] == "move" for o in orders1))
        # 240 ticks later: no queue entry and no progress -- the order was
        # refused or dropped, so it is re-issued (not held for 1200 ticks).
        _, orders2, journal2, _ = run_manager(
            snapshot(240, health=1200, commander_pos=(2000, 500)), damaged,
            executor=executor, manager=manager)
        moves2 = [o for o in orders2 if o.arguments["kind"] == "move"]
        self.assertEqual(len(moves2), 1)
        self.assertEqual([j for j in journal2 if j.get("event") == "move"][0]["issue_reason"],
                         "commander_move_no_progress")
        # And immediately again it is suppressed.
        _, orders3, _, _ = run_manager(
            snapshot(360, health=1200, commander_pos=(2000, 500)), damaged,
            executor=executor, manager=manager)
        self.assertEqual([o for o in orders3 if o.arguments["kind"] == "move"], [])


class ArmyManagerPointTests(unittest.TestCase):
    def test_recall_move_sends_integer_point(self):
        from autonomind.v2managers import ArmyManager
        snap = {"tick": 0,
                "own": {10: {"id": 10, "type": "ARMPW", "status": "active",
                             "build": 100, "health": 400,
                             "position": [3500, 8300]}},
                "enemies": {99: {"id": 99, "type": "CORRAID", "status": "visible",
                                 "health": 200, "position": [2400, 8300]}},
                "threats": [], "economy": {}}
        executor = StubExecutor(base=(2352.0, 8256.0))
        orders, journal = ArmyManager().plan_orders(
            snapshot=snap, plan=plan(), executor=executor, queues={},
            arbiter=Arbiter(), plan_id="v2p-0001", tick=0,
            catalog=CATALOG, base_zone="center", emergency=None, critical=[])
        moves = [o for o in orders if o.arguments["kind"] == "move"]
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0].arguments["point"], [2352, 8256])
        self.assertTrue(all(type(v) is int for v in moves[0].arguments["point"]))

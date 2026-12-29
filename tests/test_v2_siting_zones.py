"""B.2.1/B.2.2: zoned siting and the no-builder wait.

A v2-injected task carries its plan zone into the executor: the site search
runs inside that sector (four directions, different plans on one snapshot
give different sectors), a metal sector without usable deposits is reported
unavailable instead of queuing a doomed task, and a task waiting for a free
builder does not burn its ``no_available_site`` bound (fix3: 37 failures
were builder starvation mislabelled as site absence).  Unzoned v1-native
tasks keep the previous behaviour exactly.
"""

import unittest

from autonomind.policy import BaselinePolicy, BuildTask
from autonomind.v2plan import ConstructionCoverage

from tests.test_baseline import build_order, catalog, unit
from tests.test_baseline import observation as baseline_observation
from tests.test_v2_b2 import _FactsExecutor, _engine
from tests.test_v2engine import llm_plan_raw
from tests.test_v2engine import observation as v2_observation


def _policy_with_base(base=(1024, 1024), metal=()):
    data = {"width": 2048, "height": 2048, "cell": 64, "metal": list(metal)}
    policy = BaselinePolicy(catalog(), data, siting_revision=15)
    commander = unit(1, "ARMCOM", base)
    policy._ensure_roles([commander])
    return policy, commander


class ZonedSitingTests(unittest.TestCase):
    def test_all_four_directions_site_inside_their_sector(self):
        policy, commander = _policy_with_base()
        for zone in ("n", "e", "s", "w"):
            task = BuildTask(f"t-{zone}", "energy", "ARMSOLAR", 0, zone=zone)
            point = policy._choose_point(task, commander, [commander])
            self.assertIsNotNone(point, f"zone {zone} should have a site")
            rect = policy._zone_rect(zone)
            self.assertTrue(policy._in_rect(point, rect),
                            f"zone {zone}: point {point} outside rect {rect}")

    def test_different_zones_on_one_snapshot_give_different_sectors(self):
        policy, commander = _policy_with_base()
        points = {}
        for zone in ("n", "s", "e", "w"):
            task = BuildTask(f"t-{zone}", "energy", "ARMSOLAR", 0, zone=zone)
            points[zone] = policy._choose_point(task, commander, [commander])
        self.assertTrue(all(points.values()))
        self.assertLess(points["n"][1], points["s"][1])      # north above south
        self.assertLess(points["w"][0], points["e"][0])      # west left of east
        self.assertNotEqual(points["n"], points["s"])

    def test_unzoned_task_keeps_base_radius_search(self):
        policy, commander = _policy_with_base()
        task = BuildTask("t", "energy", "ARMSOLAR", 0)
        point = policy._choose_point(task, commander, [commander])
        self.assertIsNotNone(point)
        self.assertLessEqual(policy._distance(point, (1024, 1024)),
                             policy.config["point_search_radius"] ** 2)

    def test_metal_task_sites_only_on_a_deposit_in_its_zone(self):
        # Deposit at world (416, 416) -- the nw sector.
        policy, commander = _policy_with_base(
            metal=({"x": 6, "z": 6, "amount": 400},))
        inside = BuildTask("m1", "metal", "ARMMEX", 0, zone="nw")
        self.assertEqual(policy._choose_point(inside, commander, [commander]),
                         (416, 416))
        outside = BuildTask("m2", "metal", "ARMMEX", 0, zone="ne")
        self.assertIsNone(policy._choose_point(outside, commander, [commander]))

    def test_no_free_builder_does_not_start_the_no_site_timer(self):
        policy, commander = _policy_with_base()
        assigned = BuildTask("build-001", "metal", "ARMMEX", 0,
                             point=(416, 416), builder_id=1, status="assigned",
                             attempts=1, updated_tick=10000)
        waiting = BuildTask("v2build-0001", "energy", "ARMSOLAR", 0, zone="center")
        policy.tasks = {"build-001": assigned, "v2build-0001": waiting}
        queues = {1: {"primary": [build_order("ARMMEX", (416, 416))],
                      "secondary": []}}
        policy.decide(baseline_observation([commander], tick=10000), queues)
        self.assertEqual(waiting.status, "pending")
        self.assertIsNone(waiting.no_site_since)  # waiting for a builder, not a site


class EngineZoneThreadingTests(unittest.TestCase):
    def test_injected_task_carries_its_zone(self):
        engine = _engine()
        engine.world.update(v2_observation(0))
        plan = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "n", "count": 1}])
        snapshot = {"tick": 120, "own": {}}
        engine._apply_construction(plan, snapshot, {"ARMLLT@n"}, "v2p-0001",
                                   coverage=ConstructionCoverage([], []))
        tasks = list(engine.executor.tasks.values())
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].zone, "n")
        self.assertEqual(tasks[0].view()["zone"], "n")
        engine.close()

    def test_metal_in_unavailable_zone_is_not_injected(self):
        # No metal deposits anywhere: every sector is unavailable, so a
        # metal entry must be reported unavailable, not queued doomed.
        executor = _FactsExecutor({"blocked_points": [], "hazard_points": [],
                                   "enemy_holds": [], "metal_sites": []})
        engine = _engine(executor)
        engine.world.update(v2_observation(0))
        plan = llm_plan_raw(construction=[{"type": "ARMEX", "zone": "n", "count": 1}])
        snapshot = {"tick": 120, "own": {"1": {"type": "ARMCOM", "status": "active",
                                                "build": 100, "position": [500, 0, 500]}}}
        _created, _prod, _dedup, outcomes, _suppressed = engine._apply_construction(
            plan, snapshot, {"ARMEX@n"}, "v2p-0001",
            coverage=ConstructionCoverage([], []))
        self.assertEqual(_created, [])
        self.assertEqual(outcomes[0]["injected"], 0)
        self.assertTrue(outcomes[0].get("unavailable"))
        engine.close()


if __name__ == "__main__":
    unittest.main()

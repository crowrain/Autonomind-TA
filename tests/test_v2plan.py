"""Stage-5 acceptance tests: plan contract, validator, fixed plans, arbiter.

Plan criteria (docs/migration-v2.md, stage 5): tests exclude double spend,
repeated construction, attacks on invisible targets and task loss after a
withdrawal; the fixed v2 plan completes trial matches of both strategies.
"""

import unittest

from autonomind.v2plan import (Arbiter, PlanError, arbitrate_construction, fixed_plan,
                               plan_to_v1_config, reserve_units, validate_plan)

CATALOG = {
    "ARMCOM": {"name": "Arm Commander", "builds": ["ARMLLT", "ARMPW"], "speed": 0},
    "ARMCK": {"name": "Arm Construction K-bot", "builds": [], "speed": 50},
    "ARMEX": {"name": "Arm Metal Extractor", "builds": [], "speed": 0},
    "ARMSOLAR": {"name": "Arm Solar Collector", "builds": [], "speed": 0},
    "ARMLAB": {"name": "Arm Laboratory", "builds": ["ARMCK", "ARMPW"], "speed": 0},
    "ARMPW": {"name": "Arm Plasma Bot", "builds": [], "speed": 40, "weapons": ["BLAH"]},
    "ARMLLT": {"name": "Arm Light Laser Tower", "builds": [], "speed": 0},
    "ARMJETH": {"name": "Anti-Air Kbot", "builds": [], "speed": 55},
}

ZONES = ("nw", "n", "ne", "w", "center", "e", "sw", "s", "se")


def valid_raw(**overrides):
    plan = {
        "version": 2,
        "phase": "defense",
        "objective": "preserve_base",
        "priorities": {"economy": 25, "defense": 40, "army": 25, "recon": 10},
        "commander": {"mode": "protected", "allow_expansion": False},
        "construction": [{"type": "ARMLLT", "zone": "center", "count": 1}],
        "production": {"anti_air": 20, "ground_combat": 60, "constructors": 20},
        "army": {"stance": "defensive", "reserve_percent": 60, "allow_counterattack": False},
        "replan_on": ["commander_damaged", "factory_destroyed"],
    }
    plan.update(overrides)
    return plan


class SchemaTests(unittest.TestCase):
    def test_valid_plan_is_normalised(self):
        plan = validate_plan(valid_raw(), catalog=CATALOG, zones=ZONES)
        self.assertEqual(plan["version"], 2)
        self.assertEqual(plan["construction"][0]["type"], "ARMLLT")
        self.assertEqual(set(plan["priorities"]), {"economy", "defense", "army", "recon"})
        self.assertEqual(sum(plan["priorities"].values()), 100)

    def test_rejects_non_objects_and_unknown_or_missing_fields(self):
        for raw in ("text", 42, None, []):
            with self.assertRaises(PlanError) as ctx:
                validate_plan(raw)
            self.assertEqual(ctx.exception.reason, "not_an_object")
        raw = valid_raw()
        raw["extra"] = 1
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw)
        self.assertTrue(ctx.exception.reason.startswith("unknown_field"))
        raw = valid_raw()
        del raw["army"]
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw)
        self.assertTrue(ctx.exception.reason.startswith("missing_field"))

    def test_model_cannot_set_targets_coordinates_or_code(self):
        # The closed schema has no field for targets, coordinates, MCP
        # commands or code; anything of the sort is rejected whole.
        for forbidden in ({"attack_target": 5}, {"target_id": 7}, {"orders": ["move"]},
                          {"mcp": {"tool": "unit.move"}}, {"code": "print(1)"},
                          {"position": [1, 2]}, {"coordinates": [[0, 0]]}):
            raw = valid_raw()
            raw.update(forbidden)
            with self.assertRaises(PlanError) as ctx:
                validate_plan(raw)
            self.assertTrue(ctx.exception.reason.startswith("unknown_field"),
                            f"field {forbidden} must be rejected")

    def test_enums_and_limits(self):
        cases = [
            ({"version": 1}, "bad_version"),
            ({"phase": "sleep"}, "bad_phase"),
            ({"objective": "world_domination"}, "bad_objective"),
            ({"commander": {"mode": "suicidal", "allow_expansion": False}}, "bad_commander_mode"),
            ({"army": {"stance": "timid", "reserve_percent": 10, "allow_counterattack": False}}, "bad_stance"),
            ({"army": {"stance": "defensive", "reserve_percent": 96, "allow_counterattack": False}}, "reserve_out_of_range"),
            ({"army": {"stance": "defensive", "reserve_percent": 10, "allow_counterattack": "yes"}}, "bad_counterattack"),
            ({"replan_on": ["launch_missiles"]}, "unknown_replan_event"),
            ({"replan_on": ["commander_damaged"] * 7}, "bad_replan_on"),
            ({"replan_on": ["commander_damaged", "commander_damaged"]}, "duplicate_replan_event"),
        ]
        for overrides, reason in cases:
            with self.assertRaises(PlanError) as ctx:
                validate_plan(valid_raw(**overrides))
            self.assertTrue(ctx.exception.reason.startswith(reason),
                            f"{overrides} -> {ctx.exception.reason}, expected {reason}")

    def test_percentage_groups_must_sum_to_100(self):
        raw = valid_raw()
        raw["priorities"] = {"economy": 50, "defense": 40, "army": 25, "recon": 10}
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw)
        self.assertEqual(ctx.exception.reason, "priorities_not_sum_100")
        raw = valid_raw()
        raw["production"] = {"anti_air": 20, "ground_combat": 60, "constructors": 30}
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw)
        self.assertEqual(ctx.exception.reason, "production_not_sum_100")
        raw = valid_raw()
        raw["priorities"] = {"economy": 25.5, "defense": 40, "army": 25, "recon": 10}
        with self.assertRaises(PlanError):
            validate_plan(raw)

    def test_construction_feasibility(self):
        raw = valid_raw()
        raw["construction"] = [{"type": "CORCK", "zone": "center", "count": 1}]
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw, catalog=CATALOG, zones=ZONES)
        self.assertTrue(ctx.exception.reason.startswith("unknown_unit_type"))
        raw = valid_raw()
        raw["construction"] = [{"type": "ARMLLT", "zone": "middle_earth", "count": 1}]
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw, catalog=CATALOG, zones=ZONES)
        self.assertTrue(ctx.exception.reason.startswith("unknown_zone"))
        raw = valid_raw()
        raw["construction"] = [{"type": "ARMLLT", "zone": "center", "count": 0}]
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw, catalog=CATALOG, zones=ZONES)
        self.assertEqual(ctx.exception.reason, "construction_count_out_of_range")
        raw = valid_raw()
        raw["construction"] = [{"type": "ARMLLT", "zone": "center", "count": 2},
                               {"type": "ARMLLT", "zone": "center", "count": 1}]
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw, catalog=CATALOG, zones=ZONES)
        self.assertTrue(ctx.exception.reason.startswith("duplicate_construction"))
        raw = valid_raw()
        raw["construction"] = [{"type": "ARMLLT", "zone": "center", "count": 8}] * 9
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw, catalog=CATALOG, zones=ZONES)
        self.assertEqual(ctx.exception.reason, "too_many_construction_entries")
        # Builder load: 2 builders carry at most 8 concurrent tasks.
        raw = valid_raw()
        raw["construction"] = [{"type": "ARMLLT", "zone": "center", "count": 8},
                               {"type": "ARMPW", "zone": "nw", "count": 8}]
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw, catalog=CATALOG, zones=ZONES, builders_available=2)
        self.assertEqual(ctx.exception.reason, "insufficient_builders")

    def test_production_roles_must_exist(self):
        # A side without any anti-air capability cannot commit to anti-air.
        raw = valid_raw()
        raw["production"] = {"anti_air": 100, "ground_combat": 0, "constructors": 0}
        no_aa_catalog = {"ARMCOM": {"name": "Arm Commander", "builds": [], "speed": 0},
                         "ARMLLT": {"name": "Arm Light Laser Tower", "builds": [], "speed": 0}}
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw, catalog=no_aa_catalog)
        self.assertEqual(ctx.exception.reason, "no_anti_air_capability")
        # Without any constructor there is nothing to produce more constructors with.
        raw = valid_raw()
        raw["construction"] = []
        raw["production"] = {"anti_air": 0, "ground_combat": 50, "constructors": 50}
        with self.assertRaises(PlanError) as ctx:
            validate_plan(raw, catalog=CATALOG, builders_available=0)
        self.assertEqual(ctx.exception.reason, "constructors_without_builders")

    def test_contradictory_plans_rejected_whole(self):
        cases = [
            ({"phase": "emergency_defense", "objective": "preserve_base",
              "commander": {"mode": "mobile", "allow_expansion": False},
              "army": {"stance": "defensive", "reserve_percent": 60, "allow_counterattack": False}},
             "emergency_requires_protected_commander"),
            ({"phase": "emergency_defense", "objective": "preserve_base",
              "army": {"stance": "aggressive", "reserve_percent": 60, "allow_counterattack": True}},
             "emergency_requires_defensive_stance"),
            ({"phase": "offense", "objective": "preserve_base"}, "objective_conflicts_with_phase"),
            ({"phase": "emergency_defense", "objective": "destroy_enemy_base"},
             "emergency_requires_preserve_base"),
        ]
        for overrides, reason in cases:
            with self.assertRaises(PlanError) as ctx:
                validate_plan(valid_raw(**overrides))
            self.assertEqual(ctx.exception.reason, reason)


class FixedPlanTests(unittest.TestCase):
    def test_fixed_plans_are_feasible_for_both_strategies(self):
        for style in ("defense", "offense"):
            plan = fixed_plan(style, catalog=CATALOG, zones=ZONES,
                              build_targets={"metal": "ARMEX", "energy": "ARMSOLAR",
                                             "factory": "ARMLAB", "defense": "ARMLLT"})
            # validate_plan ran inside fixed_plan; re-check the contract.
            validate_plan(plan, catalog=CATALOG, zones=ZONES)
            self.assertIn(plan["phase"], ("defense", "offense", "emergency_defense"))
            self.assertEqual(sum(plan["priorities"].values()), 100)
            self.assertEqual(sum(plan["production"].values()), 100)

    def test_fixed_plan_is_deterministic(self):
        snapshot = {"commander": {"health": 3000}, "threats": [], "own": {}}
        first = fixed_plan("offense", snapshot, catalog=CATALOG, zones=ZONES)
        second = fixed_plan("offense", snapshot, catalog=CATALOG, zones=ZONES)
        self.assertEqual(first, second)

    def test_commander_critical_switches_to_emergency_defense(self):
        snapshot = {"commander": {"health": 900}, "threats": [], "own": {}}
        plan = fixed_plan("offense", snapshot, catalog=CATALOG, zones=ZONES)
        self.assertEqual(plan["phase"], "emergency_defense")
        self.assertEqual(plan["commander"]["mode"], "protected")
        self.assertEqual(plan["army"]["stance"], "defensive")

    def test_visible_threat_switches_defense_fixed_plan_to_defense_phase(self):
        snapshot = {"commander": {"health": 3000},
                    "threats": [{"sector": "11", "threat": 30}], "own": {}}
        plan = fixed_plan("defense", snapshot, catalog=CATALOG, zones=ZONES)
        self.assertEqual(plan["phase"], "defense")
        self.assertEqual(plan["army"]["stance"], "defensive")

    def test_fixed_plan_without_build_targets_has_no_construction(self):
        plan = fixed_plan("defense", {}, catalog=CATALOG, zones=ZONES)
        self.assertEqual(plan["construction"], [])


class ReserveAndMappingTests(unittest.TestCase):
    def test_reserve_rounds_up_from_ready_units(self):
        self.assertEqual(reserve_units(10, 35), 4)
        self.assertEqual(reserve_units(10, 0), 0)
        self.assertEqual(reserve_units(0, 50), 0)
        self.assertEqual(reserve_units(7, 100), 7)
        self.assertEqual(reserve_units(3, 10), 1)

    def test_plan_maps_onto_v1_knobs_within_limits(self):
        defensive = fixed_plan("defense", {}, catalog=CATALOG, zones=ZONES)
        config = plan_to_v1_config(defensive)
        self.assertEqual(set(config), {"attack_group", "factory_queue", "max_builders", "risk"})
        self.assertTrue(2 <= config["attack_group"] <= 8)
        self.assertTrue(1 <= config["factory_queue"] <= 5)
        self.assertTrue(1 <= config["max_builders"] <= 3)
        self.assertFalse(config["risk"])  # defensive plans never allow risky actions

        aggressive = fixed_plan("offense", {"commander": {"health": 3000}, "threats": [], "own": {}},
                                catalog=CATALOG, zones=ZONES)
        config = plan_to_v1_config(aggressive)
        self.assertTrue(config["risk"])
        self.assertLess(config["attack_group"], 6)

    def test_mapping_is_deterministic_and_bounded(self):
        for phase in ("development", "expand", "defense", "offense", "retreat", "emergency_defense"):
            raw = valid_raw(phase=phase,
                            objective="preserve_base" if phase in ("defense", "emergency_defense", "retreat")
                            else "destroy_enemy_base",
                            commander={"mode": "protected", "allow_expansion": False},
                            army={"stance": "defensive" if phase in ("defense", "emergency_defense", "retreat")
                                  else "aggressive",
                                  "reserve_percent": 40, "allow_counterattack": False})
            plan = validate_plan(raw, catalog=CATALOG, zones=ZONES)
            config = plan_to_v1_config(plan)
            self.assertTrue(2 <= config["attack_group"] <= 8)
            self.assertTrue(1 <= config["factory_queue"] <= 5)
            self.assertTrue(1 <= config["max_builders"] <= 3)


class ArbiterTests(unittest.TestCase):
    def test_no_double_spend_of_a_resource(self):
        arbiter = Arbiter()
        self.assertTrue(arbiter.claim("builder", "unit-7", "task-build-001"))
        self.assertFalse(arbiter.claim("builder", "unit-7", "task-build-002"))
        self.assertEqual(arbiter.holder("builder", "unit-7"), "task-build-001")
        # Different resources are independent.
        self.assertTrue(arbiter.claim("builder", "unit-8", "task-build-002"))

    def test_release_frees_the_claim(self):
        arbiter = Arbiter()
        arbiter.claim("site", "point-1", "task-a")
        released = arbiter.release("task-a")
        self.assertEqual(released, [("site", "point-1")])
        self.assertTrue(arbiter.claim("site", "point-1", "task-b"))

    def test_preemption_records_the_reason(self):
        arbiter = Arbiter()
        arbiter.claim("unit", "unit-3", "army-attack")
        event = arbiter.preempt("unit", "unit-3", "defense-rescue", "commander_under_fire")
        self.assertEqual(event["previous_owner"], "army-attack")
        self.assertEqual(event["new_owner"], "defense-rescue")
        self.assertEqual(event["reason"], "commander_under_fire")
        self.assertEqual(arbiter.holder("unit", "unit-3"), "defense-rescue")
        self.assertEqual(arbiter.events[0]["reason"], "commander_under_fire")

    def test_claims_of_and_summary(self):
        arbiter = Arbiter()
        arbiter.claim("builder", "unit-1", "task-a")
        arbiter.claim("site", "point-9", "task-a")
        arbiter.claim("budget", "metal", "task-b")
        self.assertEqual(arbiter.claims_of("task-a"), [("builder", "unit-1"), ("site", "point-9")])
        summary = arbiter.summary()
        self.assertEqual(summary["claims"], {"budget": 1, "builder": 1, "site": 1})
        self.assertEqual(summary["preemptions"], 0)


class ConstructionArbitrationTests(unittest.TestCase):
    def test_construction_within_budget_is_accepted(self):
        arbiter = Arbiter()
        plan = {"construction": [{"type": "ARMLLT", "zone": "center", "count": 2},
                                 {"type": "ARMPW", "zone": "nw", "count": 1}]}
        accepted, deferred = arbitrate_construction(plan, arbiter, "plan-1", builders_available=2)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(deferred, [])

    def test_repeated_plan_does_not_duplicate_orders(self):
        arbiter = Arbiter()
        plan = {"construction": [{"type": "ARMLLT", "zone": "center", "count": 2}]}
        first, _ = arbitrate_construction(plan, arbiter, "plan-1", builders_available=2)
        second, deferred = arbitrate_construction(plan, arbiter, "plan-1", builders_available=2)
        self.assertEqual(first, second)  # the plan's own claims are reused
        self.assertEqual(deferred, [])

    def test_over_budget_entries_are_deferred_with_a_reason(self):
        arbiter = Arbiter()
        plan = {"construction": [{"type": "ARMLLT", "zone": "center", "count": 4},
                                 {"type": "ARMPW", "zone": "nw", "count": 4}]}
        accepted, deferred = arbitrate_construction(plan, arbiter, "plan-1", builders_available=1)
        # One builder carries 4 tasks: the first entry fits, the second waits.
        self.assertEqual([entry["type"] for entry in accepted], ["ARMLLT"])
        self.assertEqual(deferred[0]["deferred_reason"], "insufficient_builder_budget")

    def test_two_plans_cannot_claim_the_same_construction(self):
        arbiter = Arbiter()
        plan = {"construction": [{"type": "ARMLLT", "zone": "center", "count": 1}]}
        arbitrate_construction(plan, arbiter, "plan-1", builders_available=2)
        accepted, deferred = arbitrate_construction(plan, arbiter, "plan-2", builders_available=2)
        self.assertEqual(accepted, [])
        self.assertTrue(deferred[0]["deferred_reason"].startswith("claimed_by:plan:plan-1"))


if __name__ == "__main__":
    unittest.main()
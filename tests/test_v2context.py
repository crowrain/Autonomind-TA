"""Stage-3 acceptance tests for the strategic context builder.

Plan criteria (docs/migration-v2.md, stage 3): on identical snapshots the
token limit, the absence of hidden data and the distinguishability of a calm
base versus an assault are verified; the old (v1) and new inputs are kept
separate.
"""

import json
import unittest

from autonomind.v2context import (AVAILABLE_ZONES, DEFAULT_MAX_CHARS, ContextError, build_context,
                                  serialize_context, situation)
from autonomind.worldmodel import WorldModel

CATALOG = {
    # Realistic OA catalogue semantics: structures have speed 0; a
    # constructor is a unit whose builds contain structures; ARMROCK
    # ("Rocket Kbot") is a combat unit despite the "CK" suffix and builds
    # nothing (the name-suffix heuristic would miscount it as a builder).
    "ARMCOM": {"name": "Arm Commander", "side": "ARM", "speed": 78643,
               "builds": ["ARMPW", "ARMEX"]},
    "ARMCK": {"name": "Arm Construction K-bot", "side": "ARM", "speed": 50,
              "builds": ["ARMEX"]},
    "ARMPW": {"name": "Arm Plasma Bot", "side": "ARM", "speed": 40, "builds": [],
              "weapons": ["BLAH"]},
    "ARMEX": {"name": "Arm Metal Extractor", "side": "ARM", "speed": 0, "builds": []},
    "ARMJETH": {"name": "Anti-Air Kbot", "side": "ARM", "speed": 55, "builds": []},
    "ARMROCK": {"name": "Rocket Kbot", "side": "ARM", "speed": 78643, "builds": []},
    "CORCK": {"name": "Core Construction Bot", "side": "CORE", "speed": 45,
              "builds": ["CORV"]},
    "CORV": {"name": "Core Video Unit", "side": "CORE", "speed": 0, "builds": []},
    "ARMAATA": {"name": "Arm Fighter", "side": "ARM", "speed": 200, "builds": []},
    "CORBOMB": {"name": "Core Bomber", "side": "CORE", "speed": 180, "builds": []},
}


def observation(tick, units, radar=None):
    return {
        "tick": tick, "player": 0,
        "game": {"in_match": True, "paused": False, "speed": 10, "unit_limit": 250},
        "economy": {"metal": {"amount": 800.0, "storage": 3000.0, "income": 4.0, "expense": 2.0},
                    "energy": {"amount": 900.0, "storage": 3000.0, "income": 40.0, "expense": 20.0}},
        "units": units,
        "radar_contacts": radar or [],
        "sight": {"w": 64, "h": 64, "cell": 64, "player": 0, "layer": "sight", "rle": [[4096, 1]]},
    }


def calm_snapshot():
    model = WorldModel("ctx-calm")
    return model.update(observation(0, [
        {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500], "health": 3000, "build": 100},
        {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500], "health": 400, "build": 100},
        {"id": 3, "type": "ARMPW", "owner": 0, "position": [540, 0, 510], "health": 300, "build": 100},
    ]))


def assault_snapshot():
    model = WorldModel("ctx-assault")
    model.update(observation(0, [
        {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500], "health": 3000, "build": 100},
        {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500], "health": 400, "build": 100},
        {"id": 50, "type": "CORCK", "owner": 1, "position": [1600, 0, 500], "health": 400, "build": 100},
        {"id": 51, "type": "CORBOMB", "owner": 1, "position": [1650, 0, 420], "health": 700, "build": 100},
    ]))
    return model.update(observation(
        600, [
            {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500], "health": 1200, "build": 100},
            {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500], "health": 400, "build": 100},
            {"id": 50, "type": "CORCK", "owner": 1, "position": [1580, 0, 500], "health": 400, "build": 100},
            {"id": 51, "type": "CORBOMB", "owner": 1, "position": [1630, 0, 440], "health": 700, "build": 100},
        ],
        radar=[{"x": 1500, "y": 0, "z": 1500, "radar": True, "sonar": False}]),
        events=[{"tick": 590, "event": "unit_damaged", "unit": 1, "owner": 0, "order": None}])


class LimitTests(unittest.TestCase):
    def test_context_fits_the_budget_and_marks_truncation(self):
        snapshot = assault_snapshot()
        history = [{"plan_id": f"p{i}", "tick": i, "phase": "defense",
                    "objective": "preserve_base", "priorities": {"economy": 25, "defense": 40,
                                                                 "army": 25, "recon": 10},
                    "source": "fixed", "valid_until": i + 3600} for i in range(10)]
        context = build_context(snapshot, style="defense", plan_history=history,
                                catalog=CATALOG, max_chars=3000)
        self.assertLessEqual(len(serialize_context(context)), 3000)
        self.assertTrue(context["limits"]["truncated"])

    def test_generous_budget_keeps_everything(self):
        context = build_context(calm_snapshot(), style="offense", catalog=CATALOG,
                                max_chars=20000)
        self.assertFalse(context["limits"]["truncated"])
        self.assertIn("zones", context)
        self.assertIn("plan_history", context)
        self.assertIn("v1_projection", context)
        self.assertTrue(context["knowledge"]["rules"])

    def test_identical_snapshots_give_identical_contexts(self):
        first = build_context(calm_snapshot(), style="defense", catalog=CATALOG)
        second = build_context(calm_snapshot(), style="defense", catalog=CATALOG)
        self.assertEqual(serialize_context(first), serialize_context(second))

    def test_implausible_inputs_fail_closed(self):
        with self.assertRaises(ContextError):
            build_context(calm_snapshot(), style="attack")  # type: ignore[arg-type]
        with self.assertRaises(ContextError):
            build_context(calm_snapshot(), style="defense", max_chars=10)
        with self.assertRaises(ContextError):
            build_context({"no_tick": True}, style="defense")


class HiddenDataTests(unittest.TestCase):
    def test_no_hidden_enemy_data_in_context(self):
        # A unit outside the player view never enters the observation, so it
        # cannot enter the snapshot or the context.
        snapshot = assault_snapshot()
        context = build_context(snapshot, style="defense", catalog=CATALOG)
        # Only the two visible enemies are represented.
        self.assertEqual(set(snapshot["enemies"]), {"50", "51"})
        self.assertEqual(set(context["enemies"]["visible_by_type"]), {"CORCK", "CORBOMB"})
        # No invented enemy types in any observation section. Knowledge rules
        # may mention unit names as sourced mechanics facts; observations may
        # not.
        observation_sections = json.dumps({
            "enemies": context["enemies"], "threats": context["threats"],
            "zones": context.get("zones"), "losses": context["losses"],
            "situation": context["situation"]}, ensure_ascii=False)
        for hidden in ("ARMAATA", "CORFH", "CORMAKR", "ARMAATA"):
            self.assertNotIn(hidden, observation_sections)

    def test_radar_contact_has_no_type(self):
        snapshot = assault_snapshot()
        context = build_context(snapshot, style="defense", catalog=CATALOG)
        self.assertTrue(snapshot["radar"])
        for contact in context.get("threats", []):
            for source in contact.get("sources", {}):
                self.assertIn(source, ("sight", "radar", "damage_visible", "damage_unknown"))

    def test_situation_uses_catalog_for_air_threat(self):
        snapshot = assault_snapshot()
        self.assertTrue(situation(snapshot, CATALOG)["air_threat"])
        # Without the catalog the air threat stays unknown rather than guessed.
        self.assertFalse(situation(snapshot, None)["air_threat"])


class DistinguishabilityTests(unittest.TestCase):
    def test_calm_base_and_assault_contexts_differ(self):
        calm = build_context(calm_snapshot(), style="offense", catalog=CATALOG)
        assault = build_context(assault_snapshot(), style="offense", catalog=CATALOG)
        self.assertNotEqual(serialize_context(calm), serialize_context(assault))
        self.assertFalse(calm["situation"]["under_attack"])
        self.assertTrue(assault["situation"]["under_attack"])
        self.assertTrue(assault["situation"]["commander_critical"])
        self.assertFalse(calm["situation"]["commander_critical"])
        self.assertTrue(assault["threats"])
        self.assertEqual(calm["threats"], [])
        self.assertGreater(assault["losses"]["damage_without_visible_source"], 0)

    def test_v1_projection_is_separate_and_complete(self):
        current = {"attack_group": 5, "factory_queue": 3, "max_builders": 2, "risk": True}
        context = build_context(calm_snapshot(), style="defense", catalog=CATALOG,
                                current_v1=current)
        projection = context["v1_projection"]
        self.assertEqual(set(projection), {"attack_group", "factory_queue", "max_builders", "risk"})
        self.assertEqual(projection, current)
        # The v2 plan data lives in its own sections, never inside v1_projection.
        self.assertNotIn("priorities", projection)
        # Unknown v1 state stays unknown.
        other = build_context(calm_snapshot(), style="defense", catalog=CATALOG)
        self.assertIsNone(other["v1_projection"])

    def test_zones_cover_all_available_names(self):
        context = build_context(calm_snapshot(), style="defense", catalog=CATALOG)
        self.assertEqual(set(context["zones"]), set(AVAILABLE_ZONES))
        self.assertTrue(context["zones"]["center"]["known"])


class ConstructionOptionsTests(unittest.TestCase):
    """The context must offer the same feasibility facts the validator enforces.

    The smoke runs rejected plans with ``unknown_unit_type`` (the model had
    no catalogue to choose from) and ``insufficient_builders`` (the builder
    capacity rule was nowhere visible).  Both facts now live in the context.
    """

    def test_construction_options_list_side_structures(self):
        context = build_context(calm_snapshot(), style="offense", catalog=CATALOG, side="ARM")
        options = context["construction_options"]
        # ARM structures of the fixture catalogue, sorted and deterministic.
        self.assertEqual(options["types"], ["ARMEX"])
        self.assertNotIn("CORV", options["types"])  # the other side is not offered

    def test_side_filter_selects_the_other_side(self):
        context = build_context(calm_snapshot(), style="offense", catalog=CATALOG, side="CORE")
        self.assertEqual(context["construction_options"]["types"], ["CORV"])

    def test_capacity_matches_the_validator_rule(self):
        context = build_context(calm_snapshot(), style="offense", catalog=CATALOG, side="ARM")
        options = context["construction_options"]
        self.assertEqual(options["builders"], 2)  # ARMCOM + ARMCK
        self.assertEqual(options["load_per_builder"], 4)
        # The budget the validator charges is the NEW work capacity, not the
        # target sum: a count is the target total, covered_by_type shows what
        # already counts toward it (the unified deficit calculation).
        self.assertEqual(options["max_new_count"],
                         options["builders"] * options["load_per_builder"])
        self.assertIn("max_new_count", options["rule"])
        self.assertNotIn("max_total_count", options)

    def test_coverage_is_exposed_by_type_and_zone(self):
        # The fix1 control series charged the validator the full target sum
        # while the executor built only the deficit; the context now carries
        # the coverage the validator charges against, by type and zone.
        from autonomind.v2plan import ConstructionCoverage
        coverage = ConstructionCoverage(
            [{"type": "ARMLLT", "status": "active", "build": 100, "position": [500, 500]},
             {"type": "ARMLLT", "status": "active", "build": 40, "position": [560, 500]},
             {"type": "ARMSOLAR", "status": "active", "build": 100, "position": [600, 500]},
             {"type": "ARMCOM", "status": "active", "build": 100, "position": [500, 500]}],
            [], zone_of=lambda pos: "center",
            is_structure=lambda typ: typ in ("ARMLLT", "ARMSOLAR", "ARMEX"))
        context = build_context(calm_snapshot(), style="offense", catalog=CATALOG,
                                side="ARM", coverage=coverage)
        options = context["construction_options"]
        self.assertEqual(options["covered_by_type"], {"ARMLLT": 2, "ARMSOLAR": 1})
        self.assertEqual(sum(options["covered_by_type_zone"].values()), 3)
        self.assertIn("max_new_count", options["rule"])
        self.assertIn("covered_by_type", options["rule"])
        # Without coverage the conservative target-sum rule stays.
        plain = build_context(calm_snapshot(), style="offense", catalog=CATALOG, side="ARM")
        self.assertNotIn("covered_by_type", plain["construction_options"])

    def test_construction_rule_demands_exact_type_spelling(self):
        # The control battle's unknown_unit_type rejections were near-miss
        # tokens (ARMRADAR for ARMRAD, ARMAMAAP for ARMAAP): the rule must
        # tell the model to copy the listed strings exactly.  The validator
        # stays strict either way — this only sharpens the entry.
        context = build_context(calm_snapshot(), style="offense", catalog=CATALOG, side="ARM")
        rule = context["construction_options"]["rule"]
        self.assertIn("exactly", rule)
        self.assertIn("ARMRAD", rule)

    def test_without_catalogue_types_stay_unknown(self):
        context = build_context(calm_snapshot(), style="offense")
        options = context["construction_options"]
        self.assertIsNone(options["types"])
        self.assertIn("types_note", options)
        # The legacy suffix count still feeds the capacity (ARMCOM + ARMCK).
        self.assertEqual(options["builders"], 2)
        self.assertEqual(options["max_new_count"], 8)

    def test_army_section_excludes_structures_and_constructors(self):
        model = WorldModel("ctx-army")
        snapshot = model.update(observation(0, [
            {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500], "health": 3000, "build": 100},
            {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500], "health": 400, "build": 100},
            {"id": 3, "type": "ARMROCK", "owner": 0, "position": [540, 0, 510], "health": 300, "build": 100},
            {"id": 4, "type": "ARMPW", "owner": 0, "position": [560, 0, 510], "health": 300, "build": 100},
            {"id": 5, "type": "ARMEX", "owner": 0, "position": [580, 0, 520], "health": 500, "build": 100},
        ]))
        context = build_context(snapshot, style="offense", catalog=CATALOG, side="ARM")
        army = context["army"]
        # ARMROCK is combat (not a builder); ARMPW is combat; the ARMEX
        # structure belongs to the base section, not the army.
        self.assertEqual(army["by_type"], {"ARMROCK": 1, "ARMPW": 1})
        self.assertEqual(army["ready_combat"], 2)
        self.assertEqual(army["builders"], 2)
        self.assertEqual(context["construction_options"]["builders"], 2)
        # Structures remain visible in the base section.
        self.assertIn("ARMEX", context["base"]["complete"])

    def test_army_section_legacy_behaviour_without_catalogue(self):
        snapshot = calm_snapshot()  # ARMCOM + ARMCK + ARMPW, no catalogue
        context = build_context(snapshot, style="offense")
        army = context["army"]
        # Legacy: by_type keeps every completed own unit; builders are the
        # COM/CK-suffixed entries; ready_combat everything else.
        self.assertEqual(army["by_type"], {"ARMCK": 1, "ARMCOM": 1, "ARMPW": 1})
        self.assertEqual(army["ready_combat"], 1)
        self.assertEqual(army["builders"], 2)

    def test_construction_options_are_deterministic(self):
        first = build_context(calm_snapshot(), style="offense", catalog=CATALOG, side="ARM")
        second = build_context(calm_snapshot(), style="offense", catalog=CATALOG, side="ARM")
        self.assertEqual(first["construction_options"], second["construction_options"])


class BuildableTypesTests(unittest.TestCase):
    """The context must disclose which structures the executor can place.

    Control series 2026-12-28 (seeds 4242-4244): the context offered 61
    catalogue types while the execution bridge only ever placed the six
    executor role types.  76% of the construction units requested by accepted
    plans (ARMFLAK, ARMVULC, ARMRAD, ARMROCK, ...) were silently recorded as
    production intents and never built; the model never asked for ARMLLT, the
    one defence structure the executor can place.  ``buildable_types`` makes
    the real capability visible (the validator stays as strict as before).
    """

    def test_buildable_types_lists_the_executor_roles(self):
        context = build_context(
            calm_snapshot(), style="offense", catalog=CATALOG, side="ARM",
            build_targets={"metal": "ARMEX", "energy": "ARMEX",
                           "factory": "ARMEX", "defense": "armex"})
        options = context["construction_options"]
        # Upper-cased, deduplicated, sorted: deterministic and canonical.
        self.assertEqual(options["buildable_types"], ["ARMEX"])
        self.assertNotIn("buildable_note", options)
        # The full catalogue list stays for reference, and the rule points
        # the planner at the buildable subset.
        self.assertIn("ARMEX", options["types"])
        self.assertIn("buildable_types", options["rule"])
        self.assertIn("never built", options["rule"])

    def test_buildable_types_null_while_roles_unresolved(self):
        # Before the executor's first decide() the roles are unknown: the
        # field stays None with a note, never a guessed list.
        context = build_context(calm_snapshot(), style="offense",
                                catalog=CATALOG, side="ARM")
        options = context["construction_options"]
        self.assertIsNone(options["buildable_types"])
        self.assertIn("buildable_note", options)
        context = build_context(calm_snapshot(), style="offense",
                                catalog=CATALOG, side="ARM", build_targets={})
        self.assertIsNone(context["construction_options"]["buildable_types"])

    def test_economy_saturation_anchor(self):
        # Both reserves at their cap: the anchor is true (extra economy adds
        # nothing).  A drained reserve is not saturation.
        def snap(metal_fraction, energy_fraction):
            return {"tick": 0, "player": 0,
                    "commander": {"health": 3000, "status": "active"},
                    "threats": [], "enemies": {}, "radar": [],
                    "construction": {},
                    "economy": {
                        "metal": {"amount": 3000 * metal_fraction, "storage": 3000,
                                  "income": 1.0, "expense": 1.0},
                        "energy": {"amount": 3000 * energy_fraction, "storage": 3000,
                                   "income": 10.0, "expense": 10.0}}}
        self.assertTrue(situation(snap(1.0, 1.0))["economy_saturated"])
        self.assertTrue(situation(snap(0.95, 0.9))["economy_saturated"])
        self.assertFalse(situation(snap(1.0, 0.5))["economy_saturated"])
        self.assertFalse(situation(snap(0.1, 0.1))["economy_saturated"])
        # Unknown reserves never count as saturated.
        unknown = snap(1.0, 1.0)
        unknown["economy"]["metal"]["storage"] = 0
        self.assertFalse(situation(unknown)["economy_saturated"])

    def test_context_situation_carries_the_saturation_anchor(self):
        model = WorldModel("ctx-saturated")
        snapshot = model.update(observation(0, [
            {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500],
             "health": 3000, "build": 100},
        ]))
        # The fixture observation has 800/3000 metal and 900/3000 energy:
        # not saturated.  A full-reserve observation flips the anchor.
        self.assertFalse(build_context(
            snapshot, style="offense", catalog=CATALOG,
            side="ARM")["situation"]["economy_saturated"])
        full = {"tick": 120, "player": 0,
                "game": {"in_match": True, "paused": False, "speed": 10,
                         "unit_limit": 250},
                "economy": {"metal": {"amount": 1250.0, "storage": 1250.0,
                                      "income": 4.0, "expense": 2.0},
                            "energy": {"amount": 1350.0, "storage": 1350.0,
                                       "income": 40.0, "expense": 20.0}},
                "units": [{"id": 1, "type": "ARMCOM", "owner": 0,
                           "position": [500, 0, 500], "health": 3000, "build": 100}],
                "radar_contacts": [],
                "sight": {"w": 64, "h": 64, "cell": 64, "player": 0,
                          "layer": "sight", "rle": [[4096, 1]]}}
        model2 = WorldModel("ctx-saturated-2")
        saturated = model2.update(full)
        context = build_context(saturated, style="offense", catalog=CATALOG,
                                side="ARM",
                                build_targets={"metal": "ARMEX"})
        self.assertTrue(context["situation"]["economy_saturated"])
        self.assertFalse(context["situation"]["economy_strained"])


if __name__ == "__main__":
    unittest.main()


class ContextBudgetLongMatchTests(unittest.TestCase):
    """Regression: d1c3fix Barrier Reef 4242 died at tick 285120 with
    'Context exceeds its budget even after trimming' once many factories
    made production_queues huge.  The last-resort shrink steps must fit
    even a bloated snapshot instead of raising."""

    def test_bloated_long_match_snapshot_still_fits(self):
        from tests.test_v2engine import CATALOG
        own = {1: {"id": 1, "type": "ARMCOM", "status": "active", "build": 100,
                   "health": 3000, "position": [500, 500]}}
        queues = {}
        for factory in range(60):
            queues[str(100 + factory)] = [{"build": "ARMPW", "count": 2}] * 8
        snapshot = {
            "tick": 285120, "run_id": "long-match", "model_version": 2,
            "player": 0,
            "commander": {"id": 1, "type": "ARMCOM", "health": 3000,
                          "position": [500, 500], "status": "active",
                          "damage_window": []},
            "own": own,
            "enemies": {str(200 + i): {"id": 200 + i, "type": "CORRAID",
                                       "status": "visible", "health": 200,
                                       "position": [900 + i * 10, 500],
                                       "last_seen_tick": 285000}
                        for i in range(40)},
            "radar": [{"x": 1000, "z": 1000}] * 64,
            "economy": {"metal": {"amount": 100.0, "storage": 3000.0,
                                  "income": 10.0, "expense": 12.0},
                        "energy": {"amount": 100.0, "storage": 3000.0,
                                   "income": 40.0, "expense": 20.0}},
            "threats": [{"sector": "11", "zone": "center", "direction": "here",
                         "threat": 90.0, "confidence": 1.0,
                         "last_contact_tick": 285000,
                         "active_ticks_since_contact": 120, "sources": {"sight": 5},
                         "distance_cells": 3.0} for _ in range(5)],
            "sectors": {}, "losses": {"ARMPW": 30}, "damage_without_visible_source": 3,
            "construction": {"complete": {"ARMLAB": 12, "ARMLLT": 8},
                             "in_progress": []},
            "production_queues": queues,
            "events_recent": [],
        }
        context = build_context(snapshot, style="offense", catalog=CATALOG,
                                side="ARM",
                                build_targets={"metal": "ARMEX", "energy": "ARMSOLAR",
                                               "factory": "ARMLAB", "defense": "ARMLLT"},
                                site_facts={zone: {"metal_sites": 3, "blocked_sites": 1,
                                                   "hazard_sites": 0, "contested_sites": 1,
                                                   "realized": 2, "available": True,
                                                   "note": None}
                                            for zone in AVAILABLE_ZONES})
        self.assertLessEqual(len(serialize_context(context)), DEFAULT_MAX_CHARS)
        self.assertTrue(context["limits"]["truncated"])

"""Stage-3 acceptance tests for the strategic context builder.

Plan criteria (docs/migration-v2.md, stage 3): on identical snapshots the
token limit, the absence of hidden data and the distinguishability of a calm
base versus an assault are verified; the old (v1) and new inputs are kept
separate.
"""

import json
import unittest

from autonomind.v2context import (AVAILABLE_ZONES, ContextError, build_context,
                                  serialize_context, situation)
from autonomind.worldmodel import WorldModel

CATALOG = {
    "ARMCOM": {"name": "Arm Commander", "builds": ["ARMLLT", "ARMPW"], "speed": 0},
    "ARMCK": {"name": "Arm Construction K-bot", "builds": [], "speed": 50},
    "ARMPW": {"name": "Arm Plasma Bot", "builds": [], "speed": 40, "weapons": ["BLAH"]},
    "ARMJETH": {"name": "Anti-Air Kbot", "builds": [], "speed": 55},
    "CORCK": {"name": "Core Construction Bot", "builds": [], "speed": 45},
    "CORV": {"name": "Core Video Unit", "builds": [], "speed": 0},
    "ARMAATA": {"name": "Arm Fighter", "builds": [], "speed": 200},
    "CORBOMB": {"name": "Core Bomber", "builds": [], "speed": 180},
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


if __name__ == "__main__":
    unittest.main()
import re
import unittest

from autonomind.knowledge import KNOWLEDGE_CHECKED, KNOWLEDGE_VERSION, RULES, relevant_rules
from test_baseline import observation, unit


class FakePolicy:
    def __init__(self, style=None, phase="", tasks=None, extra_solar_pending=None):
        self.style = style
        self.phase = phase
        self.tasks = tasks or {}
        self.extra_solar_pending = extra_solar_pending


def ids(result):
    return [rule["id"] for rule in result["rules"]]


class KnowledgeTests(unittest.TestCase):
    def test_version_and_provenance(self):
        self.assertEqual(KNOWLEDGE_VERSION, "coreprime-ta-base-6")
        self.assertRegex(KNOWLEDGE_CHECKED, r"^\d{4}-\d{2}-\d{2}$")
        seen = set()
        for rule in RULES:
            self.assertNotIn(rule["id"], seen, f"duplicate rule id {rule['id']}")
            seen.add(rule["id"])
            self.assertTrue(rule["text"].strip())
            self.assertTrue(rule["tags"])
            self.assertTrue(rule["source"].startswith("https://guide.coreprime.net/"))

    def test_core_rules_always_selected(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        selected = ids(relevant_rules(obs, FakePolicy()))
        for core in ("cp-ta-metal-extractor-energy", "cp-ta-arm-solar-cost-output",
                     "cp-ta-metal-extractor-placement", "cp-ta-building-resource-stall"):
            self.assertIn(core, selected)

    def test_disabled_returns_empty(self):
        result = relevant_rules(observation([]), FakePolicy(), enabled=False)
        self.assertFalse(result["enabled"])
        self.assertEqual(result["rules"], [])

    def test_low_energy_adds_cascade(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        obs["economy"] = {"energy": {"amount": 10, "storage": 1000}}
        self.assertIn("cp-ta-energy-depletion-cascade", ids(relevant_rules(obs, FakePolicy())))
        obs["economy"] = {"energy": {"amount": 500, "storage": 1000}}
        self.assertNotIn("cp-ta-energy-depletion-cascade", ids(relevant_rules(obs, FakePolicy())))

    def test_building_adds_construction_rules(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        selected = ids(relevant_rules(obs, FakePolicy(phase="build_metal")))
        for rule in ("cp-ta-building-decay", "cp-ta-commander-strongest-builder",
                     "cp-ta-builder-help-stacking"):
            self.assertIn(rule, selected)
        self.assertNotIn("cp-ta-arm-light-laser-tower", selected)

    def test_defense_style_adds_defense_and_commander_rules(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        selected = ids(relevant_rules(obs, FakePolicy(style="defense")))
        for rule in ("cp-ta-arm-light-laser-tower", "cp-ta-defense-placement-faces-enemy",
                     "cp-ta-anti-air-response", "cp-ta-radar-early-warning",
                     "cp-ta-keep-commander-home"):
            self.assertIn(rule, selected)

    def test_offense_style_adds_commander_and_radar_but_not_defense_placement(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        selected = ids(relevant_rules(obs, FakePolicy(style="offense")))
        self.assertIn("cp-ta-keep-commander-home", selected)
        self.assertIn("cp-ta-radar-early-warning", selected)
        self.assertNotIn("cp-ta-defense-placement-faces-enemy", selected)

    def test_visible_enemies_add_concentrated_fire(self):
        with_enemy = observation([unit(1, "ARMCOM", (100, 100)), unit(22, "CORAK", (300, 300), owner=1)])
        self.assertIn("cp-ta-concentrated-fire", ids(relevant_rules(with_enemy, FakePolicy(style="defense"))))
        alone = observation([unit(1, "ARMCOM", (100, 100))])
        self.assertNotIn("cp-ta-concentrated-fire", ids(relevant_rules(alone, FakePolicy(style="defense"))))

    def test_survival_style_adds_idle_builder_rules(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        selected = ids(relevant_rules(obs, FakePolicy(style="offense")))
        self.assertIn("cp-ta-reclaim-static", selected)
        self.assertIn("cp-ta-repair-rate", selected)

    def test_low_metal_adds_synthesizer(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        obs["economy"] = {"metal": {"amount": 100, "storage": 1000}}
        self.assertIn("cp-ta-metal-synthesizer", ids(relevant_rules(obs, FakePolicy())))

    def test_low_energy_adds_wind_alternative(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        obs["economy"] = {"energy": {"amount": 100, "storage": 1000}}
        selected = ids(relevant_rules(obs, FakePolicy()))
        self.assertIn("cp-ta-energy-depletion-cascade", selected)
        self.assertIn("cp-ta-arm-wind-generator", selected)

    def test_late_tick_adds_t2_chain(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))], tick=12000)
        self.assertIn("cp-ta-t2-energy-chain", ids(relevant_rules(obs, FakePolicy())))
        early = observation([unit(1, "ARMCOM", (100, 100))], tick=1000)
        self.assertNotIn("cp-ta-t2-energy-chain", ids(relevant_rules(early, FakePolicy())))

    def test_building_adds_kbot_and_storage_rules(self):
        obs = observation([unit(1, "ARMCOM", (100, 100))])
        selected = ids(relevant_rules(obs, FakePolicy(phase="build_metal")))
        self.assertIn("cp-ta-arm-ck-output-storage", selected)
        self.assertIn("cp-ta-storage-capacity", selected)


if __name__ == "__main__":
    unittest.main()

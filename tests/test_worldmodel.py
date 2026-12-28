"""Stage-2 acceptance tests for the pure world-model reducer.

Plan criteria (docs/migration-v2.md, stage 2): repeat reads give identical
snapshots; tests cover disappearance from view, radar, reused ids, pause and
builder loss; v1 orders are not changed (the reducer is pure and issues no
actions).
"""

import json
import unittest

from autonomind.worldmodel import (WorldModel, WorldModelError, direction_between,
                                   sector_of, zone_of_sector)


def observation(tick, units=None, economy=None, radar=None, paused=False, player=0):
    return {
        "tick": tick, "player": player,
        "game": {"in_match": True, "paused": paused, "speed": 10, "unit_limit": 250,
                 "game_over": False, "outcome": None},
        "economy": economy or {"metal": {"amount": 1000.0, "storage": 3000.0, "income": 5.0, "expense": 1.0},
                               "energy": {"amount": 1500.0, "storage": 3000.0, "income": 50.0, "expense": 10.0}},
        "units": units or [],
        "radar_contacts": radar or [],
        "sight": {"w": 64, "h": 64, "cell": 64, "player": player, "layer": "sight",
                  "rle": [[4096, 1]]},
    }


def own(unit_id, typ, x=500, z=500, health=300, build=100, order=None):
    return {"id": unit_id, "type": typ, "owner": 0, "position": [x, 0, z],
            "health": health, "build": build, "order": order}


def enemy(unit_id, typ, x=900, z=500, health=400):
    return {"id": unit_id, "type": typ, "owner": 1, "position": [x, 0, z],
            "health": health, "build": 100}


def base_units():
    return [own(1, "ARMCOM", 500, 500, 3000), own(2, "ARMCK", 520, 500, 400),
            enemy(50, "CORCK", 900, 500)]


class DeterminismTests(unittest.TestCase):
    def test_repeat_reads_give_identical_snapshots(self):
        snapshots = []
        for _ in range(2):
            model = WorldModel("run-a")
            model.update(observation(0, base_units()))
            model.update(observation(120, base_units()))
            model.update(observation(240, base_units(),
                                     radar=[{"x": 1200, "y": 0, "z": 700, "radar": True, "sonar": False}]))
            snapshots.append(json.loads(json.dumps(model.snapshot, sort_keys=True)))
        self.assertEqual(snapshots[0], snapshots[1])

    def test_snapshot_is_json_serialisable(self):
        model = WorldModel("run-b")
        snapshot = model.update(observation(0, base_units()))
        json.dumps(snapshot)  # must not raise

    def test_invalid_observation_fails_closed(self):
        model = WorldModel("run-c")
        with self.assertRaises(WorldModelError):
            model.update({"tick": "x", "player": 0, "units": []})
        with self.assertRaises(WorldModelError):
            model.update(observation(0, "not-a-list"))  # type: ignore[arg-type]


class VisibilityTests(unittest.TestCase):
    def test_disappearance_from_view_does_not_confirm_destruction(self):
        model = WorldModel("run-d")
        model.update(observation(0, base_units()))
        # The enemy leaves the sight grid: it becomes stale, never destroyed.
        later = model.update(observation(600, [own(1, "ARMCOM"), own(2, "ARMCK")]))
        self.assertEqual(later["enemies"]["50"]["status"], "stale")
        # No destruction was invented: losses count only confirmed own losses.
        self.assertEqual(later["losses"], {})
        # After the stale window the unit leaves the active set, archived as
        # expired — still not as destroyed.
        aged = model.update(observation(8000, [own(1, "ARMCOM"), own(2, "ARMCK")]))
        self.assertNotIn("50", aged["enemies"])
        archived = [item for item in model._archive if item["id"] == 50]
        self.assertTrue(archived)
        self.assertEqual(archived[-1]["archived_reason"], "expired")
        self.assertEqual(aged["losses"], {})

    def test_radar_reveals_position_but_never_type(self):
        model = WorldModel("run-e")
        snapshot = model.update(observation(
            0, [own(1, "ARMCOM")],
            radar=[{"x": 1900, "y": 0, "z": 500, "radar": True, "sonar": False}]))
        # A radar contact raises the sector threat...
        self.assertTrue(snapshot["threats"])
        self.assertIn("radar", snapshot["threats"][0]["sources"])
        self.assertEqual(snapshot["threats"][0]["confidence"], 0.5)
        # ...but creates no unit record and reveals no type anywhere.
        self.assertEqual(snapshot["enemies"], {})
        text = json.dumps(snapshot)
        self.assertNotIn("CORCK", text)
        self.assertNotIn("type", snapshot["radar"][0])

    def test_reused_id_gets_a_new_generation_and_clean_history(self):
        model = WorldModel("run-f")
        model.update(observation(0, [own(1, "ARMCOM"), own(7, "ARMPW", 600, 500)]))
        model.update(observation(120, [own(1, "ARMCOM"), own(7, "ARMPW", 610, 500, health=200)]))
        # id 7 dies (confirmed) and OA reuses id 7 for a different unit.
        model.update(observation(240, [own(1, "ARMCOM")]),
                     events=[{"tick": 230, "event": "unit_destroyed", "unit": 7,
                              "owner": 0, "order": None}])
        lost = model.update(observation(360, [own(1, "ARMCOM"),
                                              {"id": 7, "type": "ARMPLASMA", "owner": 0,
                                               "position": [620, 0, 510], "health": 900, "build": 100}]))
        record = lost["own"]["7"]
        self.assertEqual(record["type"], "ARMPLASMA")
        self.assertEqual(record["generation"], 2)
        self.assertEqual(record["damage_window"], 0)  # old damage history was not mixed in
        self.assertEqual(lost["losses"], {"ARMPW": 1})

    def test_own_builder_loss_is_confirmed_by_event_only(self):
        model = WorldModel("run-g")
        model.update(observation(0, [own(1, "ARMCOM"), own(2, "ARMCK")]))
        # Absence without an event stays unknown, not lost.
        unknown = model.update(observation(120, [own(1, "ARMCOM")]))
        self.assertEqual(unknown["own"]["2"]["status"], "unknown")
        self.assertEqual(unknown["losses"], {})
        self.assertEqual(model._own[2]["status"], "unknown")
        # A destruction event confirms the loss and counts it.
        destroyed = model.update(observation(240, [own(1, "ARMCOM")]),
                                 events=[{"tick": 235, "event": "unit_destroyed",
                                          "unit": 2, "owner": 0, "order": None}])
        self.assertEqual(destroyed["losses"], {"ARMCK": 1})
        self.assertNotIn("2", destroyed["own"])
        self.assertEqual(model.builders_available(), 1)

    def test_damage_without_visible_source_raises_sector_danger(self):
        model = WorldModel("run-h")
        model.update(observation(0, [own(1, "ARMCOM", 500, 500), own(2, "ARMPW", 520, 500)]))
        # No enemy is visible; the commander takes damage.
        damaged = model.update(observation(
            120, [{"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500],
                   "health": 2500, "build": 100},
                  own(2, "ARMPW", 520, 500)]),
            events=[{"tick": 110, "event": "unit_damaged", "unit": 1, "owner": 0, "order": None}])
        self.assertEqual(damaged["damage_without_visible_source"], 1)
        self.assertEqual(damaged["first_damage_tick"], 120)
        self.assertTrue(damaged["threats"])
        self.assertIn("damage_unknown", damaged["threats"][0]["sources"])
        # No enemy was invented to explain the damage.
        self.assertEqual(damaged["enemies"], {})

    def test_visible_enemy_explains_damage_and_raises_threat(self):
        model = WorldModel("run-i")
        model.update(observation(0, base_units()))
        damaged = model.update(observation(
            120, base_units()),
            events=[{"tick": 110, "event": "unit_damaged", "unit": 1, "owner": 0, "order": None}])
        self.assertEqual(damaged["damage_without_visible_source"], 0)
        self.assertIn("damage_visible", damaged["threats"][0]["sources"])


class PauseTests(unittest.TestCase):
    def test_pause_does_not_age_memory(self):
        model = WorldModel("run-j")
        model.update(observation(0, base_units()))
        # Enemy leaves view, then the match pauses for many observations.
        model.update(observation(600, [own(1, "ARMCOM"), own(2, "ARMCK")]))
        for tick in (720, 840, 960):
            paused = model.update(observation(tick, [own(1, "ARMCOM"), own(2, "ARMCK")],
                                              paused=True))
        # Active ticks did not advance during the pause: the stale enemy has
        # not aged out and threats did not decay further.
        self.assertLess(paused["active_tick"], 700)
        self.assertTrue(paused["paused"])

    def test_active_ticks_advance_only_when_unpaused(self):
        model = WorldModel("run-k")
        model.update(observation(0, base_units()))
        after = model.update(observation(300, base_units()))
        self.assertEqual(after["active_tick"], 300)
        paused = model.update(observation(300, base_units(), paused=True))
        self.assertEqual(paused["active_tick"], 300)  # same tick, paused: no ageing
        resumed = model.update(observation(600, base_units()))
        self.assertEqual(resumed["active_tick"], 600)


class SectorTests(unittest.TestCase):
    def test_sector_and_zone_are_deterministic(self):
        extent = (4096.0, 4096.0)
        self.assertEqual(sector_of((100, 100), extent), "00")
        self.assertEqual(zone_of_sector("00"), "nw")
        self.assertEqual(sector_of((2100, 2100), extent), "11")
        self.assertEqual(zone_of_sector("11"), "center")
        # Out-of-range positions clamp instead of crashing.
        self.assertEqual(sector_of((-50, 99999), extent), "02")

    def test_direction_between_sectors(self):
        self.assertEqual(direction_between((1, 1), (0, 1)), "w")
        self.assertEqual(direction_between((1, 1), (2, 0)), "ne")
        self.assertEqual(direction_between((1, 1), (1, 1)), "here")


class PurityTests(unittest.TestCase):
    def test_reducer_issues_no_actions(self):
        model = WorldModel("run-l")
        snapshot = model.update(observation(0, base_units()))
        # The snapshot carries state only: no action/order fields exist.
        text = json.dumps(snapshot)
        self.assertNotIn('"actions"', text)
        self.assertNotIn('"kind": "move"', text)
        self.assertNotIn('"kind": "factory"', text)

    def test_plan_progress_prevents_duplicate_orders(self):
        model = WorldModel("run-m")
        model.update(observation(0, [
            own(1, "ARMCOM"),
            {"id": 10, "type": "ARMLLT", "owner": 0, "position": [600, 0, 500], "health": 750, "build": 100},
            {"id": 11, "type": "ARMLLT", "owner": 0, "position": [620, 0, 520], "health": 300, "build": 45},
        ]))
        plan = {"version": 2, "construction": [{"type": "ARMLLT", "zone": "nw", "count": 3}]}
        progress = model.plan_progress(plan)
        self.assertEqual(progress[0]["complete"], 1)
        self.assertEqual(progress[0]["in_progress"], 1)
        self.assertEqual(progress[0]["remaining"], 1)  # 3 requested, 2 already exist/under way


if __name__ == "__main__":
    unittest.main()
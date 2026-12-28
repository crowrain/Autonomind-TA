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


# ---------------------------------------------------------------------------
# Catalogue-driven classification (constructor/structure identification)
# ---------------------------------------------------------------------------

CATALOGUE = {"types": [
    {"type": "ARMCOM", "side": "ARM", "speed": 78643, "name": "Commander",
     "builds": ["ARMSOLAR", "ARMMEX", "ARMLAB"]},
    {"type": "ARMCK", "side": "ARM", "speed": 52428, "name": "Tech Level 1",
     "builds": ["ARMSOLAR", "ARMMEX", "ARMLAB"]},
    {"type": "ARMACK", "side": "ARM", "speed": 60000, "name": "Tech Level 2",
     "builds": ["ARMSOLAR", "ARMALAB"]},
    {"type": "ARMCA", "side": "ARM", "speed": 50000, "name": "Tech Level 1",
     "builds": ["ARMSOLAR", "ARMALAB"]},
    {"type": "ARMROCK", "side": "ARM", "speed": 78643, "name": "Rocket Kbot",
     "builds": []},
    {"type": "ARMPW", "side": "ARM", "speed": 117964, "name": "Infantry Kbot",
     "builds": []},
    {"type": "ARMSOLAR", "side": "ARM", "speed": 0, "name": "Produces Energy",
     "builds": []},
    {"type": "ARMMEX", "side": "ARM", "speed": 0, "name": "Extracts Metal",
     "builds": []},
    {"type": "ARMLAB", "side": "ARM", "speed": 0, "name": "Produces Kbots",
     "builds": ["ARMCK", "ARMPW", "ARMROCK"]},
    {"type": "CORCOM", "side": "CORE", "speed": 70123, "name": "Commander",
     "builds": ["CORSOLAR"]},
    {"type": "CORSOLAR", "side": "CORE", "speed": 0, "name": "Produces Energy",
     "builds": []},
]}


class CatalogueClassificationTests(unittest.TestCase):
    def test_constructor_types_come_from_builds_not_name_suffixes(self):
        from autonomind.worldmodel import constructor_types
        constructors = constructor_types(CATALOGUE)
        # Commanders and construction K-bots build structures.
        self.assertIn("ARMCOM", constructors)
        self.assertIn("ARMCK", constructors)
        # Advanced constructors the suffix heuristic misses are included.
        self.assertIn("ARMACK", constructors)
        self.assertIn("ARMCA", constructors)
        self.assertIn("CORCOM", constructors)
        # Combat K-bots with a "CK" suffix build nothing: not constructors.
        self.assertNotIn("ARMROCK", constructors)
        # Factories build units, not structures: not constructors.
        self.assertNotIn("ARMLAB", constructors)
        # Mobile combat units are not constructors.
        self.assertNotIn("ARMPW", constructors)
        self.assertNotIn("ARMROCK", constructors)

    def test_structure_types_use_speed_and_optional_side_filter(self):
        from autonomind.worldmodel import structure_types
        all_structures = structure_types(CATALOGUE)
        self.assertEqual(all_structures, {"ARMSOLAR", "ARMMEX", "ARMLAB", "CORSOLAR"})
        arm_only = structure_types(CATALOGUE, "ARM")
        self.assertEqual(arm_only, {"ARMSOLAR", "ARMMEX", "ARMLAB"})
        self.assertNotIn("CORSOLAR", arm_only)
        # An unusable catalogue yields the empty set, never a guess.
        self.assertEqual(structure_types(None), set())
        self.assertEqual(structure_types({}), set())

    def test_builders_available_counts_catalogue_constructors(self):
        model = WorldModel("run-cat", catalog=CATALOGUE)
        model.update(observation(0, [
            own(1, "ARMCOM"), own(2, "ARMCK"), own(3, "ARMROCK"),
            {"id": 4, "type": "ARMSOLAR", "owner": 0, "position": [600, 0, 520],
             "health": 200, "build": 100},
        ]))
        # ARMCOM + ARMCK are constructors; ARMROCK (combat, "CK" suffix) is
        # not; the solar collector is a structure, not a builder.
        self.assertEqual(model.builders_available(), 2)

    def test_builders_available_falls_back_to_suffix_without_catalogue(self):
        model = WorldModel("run-nocat")
        model.update(observation(0, [own(1, "ARMCOM"), own(2, "ARMCK"), own(3, "ARMROCK")]))
        # Legacy heuristic: every "CK"/"COM" suffix counts (the known flaw).
        self.assertEqual(model.builders_available(), 3)

    def test_ready_combat_excludes_structures_and_constructors_with_catalogue(self):
        model = WorldModel("run-cat2", catalog=CATALOGUE)
        model.update(observation(0, [
            own(1, "ARMCOM"), own(2, "ARMCK"), own(3, "ARMROCK"), own(4, "ARMPW"),
            {"id": 5, "type": "ARMSOLAR", "owner": 0, "position": [600, 0, 520],
             "health": 200, "build": 100},
        ]))
        # Only the mobile non-constructor units are combat: ARMROCK + ARMPW.
        self.assertEqual(model.ready_combat_units(), 2)

    def test_ready_combat_without_catalogue_keeps_legacy_behaviour(self):
        model = WorldModel("run-nocat2")
        model.update(observation(0, [
            own(1, "ARMCOM"), own(3, "ARMROCK"), own(4, "ARMPW"),
            {"id": 5, "type": "ARMSOLAR", "owner": 0, "position": [600, 0, 520],
             "health": 200, "build": 100},
        ]))
        # Legacy behaviour kept for catalogue-less callers, with both known
        # miscounts: ARMROCK is excluded by the "CK" suffix (it is combat),
        # and the ARMSOLAR structure is counted as combat.  ARMCOM does not.
        self.assertEqual(model.ready_combat_units(), 2)  # ARMPW + ARMSOLAR

    def test_zero_builders_is_a_known_zero_with_a_catalogue(self):
        model = WorldModel("run-zero", catalog=CATALOGUE)
        model.update(observation(0, [own(3, "ARMROCK"), own(4, "ARMPW")]))
        # Combat units only: the builder count is a known zero, not unknown.
        self.assertEqual(model.builders_available(), 0)


if __name__ == "__main__":
    unittest.main()

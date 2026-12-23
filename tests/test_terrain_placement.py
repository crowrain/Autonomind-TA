"""Terrain analysis for chokepoint-aware defense placement."""
import unittest

from autonomind.policy import BaselinePolicy, BuildTask
from autonomind.survival import SurvivalPolicy
from autonomind.terrain_placement import SLOPE_LIMIT, barrier_grid, defense_sites
from test_baseline import catalog, unit


def terrain_map(nx=32, nz=32, cell=16, sea=0, heights=None, features=None, metal=None):
    """A synthetic map.info grid: flat land at height 50 unless overridden."""
    if heights is None:
        heights = [50] * (nx * nz)
    return {"width": nx * cell, "height": nz * cell, "cell": cell,
            "cells_x": nx, "cells_z": nz, "sea": sea, "heights": heights,
            "features": features or [], "metal": metal or []}


def feature(name, x0, z0, x1, z1, cell=16):
    """A feature covering the inclusive cell rectangle [x0..x1] x [z0..z1]."""
    return {"name": name, "x": x0 * cell, "z": z0 * cell,
            "footprint_x": x1 - x0 + 1, "footprint_z": z1 - z0 + 1}


def survival_catalog():
    types = catalog()["types"]
    types.append({"type": "ARMLLT", "builds": [], "weapons": ["LASER"], "speed": 0})
    for record in types:
        if record["type"] == "ARMCOM":
            record["builds"] = record["builds"] + ["ARMLLT"]
    return {"types": types}


class BarrierGridTests(unittest.TestCase):
    def test_water_blocks(self):
        heights = [50] * 16
        heights[5] = 5  # below sea level 10
        grid = barrier_grid(terrain_map(nx=4, nz=4, sea=10, heights=heights))
        self.assertTrue(grid[5])
        self.assertFalse(grid[0])

    def test_steep_slope_blocks_both_cells(self):
        heights = [50] * 16
        heights[1] = 50 + SLOPE_LIMIT
        grid = barrier_grid(terrain_map(nx=4, nz=4, heights=heights))
        self.assertTrue(grid[0])
        self.assertTrue(grid[1])

    def test_gentle_slope_stays_open(self):
        heights = [50] * 16
        heights[1] = 50 + SLOPE_LIMIT - 1
        grid = barrier_grid(terrain_map(nx=4, nz=4, heights=heights))
        self.assertFalse(grid[0])
        self.assertFalse(grid[1])

    def test_feature_off_metal_blocks(self):
        grid = barrier_grid(terrain_map(features=[feature("Rock", 10, 10, 12, 12)]))
        self.assertTrue(grid[10 * 32 + 10])
        self.assertTrue(grid[12 * 32 + 12])
        self.assertFalse(grid[0])

    def test_feature_on_metal_stays_passable(self):
        metal = [{"x": 5, "z": 5, "amount": 400}]
        metal += [{"x": i, "z": 0, "amount": 10} for i in range(20)]
        grid = barrier_grid(terrain_map(features=[feature("Ore", 5, 5, 5, 5)], metal=metal))
        self.assertFalse(grid[5 * 32 + 5])

    def test_invalid_grid_returns_none(self):
        self.assertIsNone(barrier_grid(None))
        self.assertIsNone(barrier_grid({}))
        self.assertIsNone(barrier_grid({"cell": 16, "cells_x": 2, "cells_z": 2,
                                        "sea": 0, "heights": [1, 2, 3]}))


class DefenseSitesTests(unittest.TestCase):
    def test_missing_terrain_returns_empty(self):
        self.assertEqual(defense_sites({"width": 1024, "height": 1024, "cell": 16},
                                       (512, 512), 1024, 1024), [])

    def test_open_map_starts_at_base(self):
        base = (520, 520)
        sites = defense_sites(terrain_map(nx=64, nz=64), base, 1024, 1024, max_radius=320)
        self.assertTrue(sites)
        self.assertEqual(sites[0], base)
        for sx, sz in sites:
            self.assertLessEqual((sx - base[0]) ** 2 + (sz - base[1]) ** 2, (320 + 16) ** 2)

    def test_prefers_barrier_side(self):
        # Block north of the base: the best site moves north (smaller z).
        base_n = (520, 808)
        north = defense_sites(terrain_map(nx=64, nz=64,
                                          features=[feature("Rock", 30, 12, 34, 16)]),
                              base_n, 1024, 1024)
        self.assertTrue(north)
        self.assertLess(north[0][1], base_n[1])
        # Block south of the base: the best site moves south (larger z).
        base_s = (520, 232)
        south = defense_sites(terrain_map(nx=64, nz=64,
                                          features=[feature("Rock", 30, 48, 34, 52)]),
                              base_s, 1024, 1024)
        self.assertTrue(south)
        self.assertGreater(south[0][1], base_s[1])


class DefensePlacementTests(unittest.TestCase):
    def test_defense_style_enables_terrain(self):
        self.assertTrue(SurvivalPolicy(survival_catalog(), terrain_map(), "defense").terrain_defense)
        self.assertFalse(SurvivalPolicy(survival_catalog(), terrain_map(), "offense").terrain_defense)
        self.assertFalse(BaselinePolicy(catalog(), terrain_map()).terrain_defense)

    def test_defense_task_uses_terrain_site(self):
        world = terrain_map(nx=48, nz=48)
        policy = SurvivalPolicy(survival_catalog(), world, "defense")
        policy.base = (392, 392)
        builder = unit(1, "ARMCOM", policy.base)
        task = BuildTask("t1", "defense", "ARMLLT", 0)
        point = policy._choose_point(task, builder, [builder])
        sites = defense_sites(world, policy.base, world["width"], world["height"])
        self.assertIn(point, sites)

    def test_defense_task_falls_back_without_terrain(self):
        world = {"width": 2048, "height": 2048, "cell": 64, "metal": []}
        policy = SurvivalPolicy(survival_catalog(), world, "defense")
        policy.base = (1024, 1024)
        builder = unit(1, "ARMCOM", policy.base)
        task = BuildTask("t1", "defense", "ARMLLT", 0)
        point = policy._choose_point(task, builder, [builder])
        self.assertEqual(point, (1024 + 150, 1024))  # first fixed offset

    def test_baseline_keeps_fixed_offsets(self):
        world = terrain_map(nx=48, nz=48)
        policy = BaselinePolicy(catalog(), world)
        policy.base = (392, 392)
        builder = unit(1, "ARMCOM", policy.base)
        task = BuildTask("t1", "defense", "ARMLLT", 0)
        point = policy._choose_point(task, builder, [builder])
        self.assertEqual(point, (392 + 150, 392))


class ReachableCellsTests(unittest.TestCase):
    # builder_max_climb defaults to 20: a step wider than that is a cliff OA
    # will not route a builder across, a step within it is climbable ground.
    CLIFF = 50 + 40
    SLOPE = 50 + 16

    def _policy(self, wall):
        nx = nz = 8
        heights = [50] * (nx * nz)
        for cz in range(nz):
            heights[cz * nx + 4] = wall
        policy = BaselinePolicy(catalog(), terrain_map(nx=nx, nz=nz, cell=16, heights=heights))
        policy.base = (16, 16)  # cell (1, 1), base side of the wall
        return policy

    def test_cliff_blocks_reachability(self):
        reachable = self._policy(self.CLIFF)._reachable_cells()
        self.assertIn((1, 1), reachable)
        self.assertNotIn((6, 1), reachable)

    def test_gentle_slope_stays_reachable(self):
        self.assertIn((6, 1), self._policy(self.SLOPE)._reachable_cells())

    def test_open_map_reaches_every_cell(self):
        policy = BaselinePolicy(catalog(), terrain_map(nx=8, nz=8, cell=16))
        policy.base = (16, 16)
        self.assertEqual(len(policy._reachable_cells()), 64)

    def test_point_ok_rejects_a_site_across_a_cliff(self):
        policy = self._policy(self.CLIFF)
        builder = unit(1, "ARMCOM", (16, 16))
        self.assertTrue(policy._point_ok((16, 16), builder, [builder], []))
        self.assertFalse(policy._point_ok((96, 16), builder, [builder], []))

    def test_reachability_consults_the_terrain_grid(self):
        # The metal grid is fetched at plot resolution and can alias a narrow
        # cliff into flat ground, so reachability must flood over the coarser
        # terrain grid the caller supplies instead of the metal grid.
        nx = nz = 8
        metal = terrain_map(nx=nx, nz=nz, cell=16, heights=[50] * (nx * nz))
        cliffed = [50] * (nx * nz)
        for cz in range(nz):
            cliffed[cz * nx + 4] = 50 + 64
        terrain = terrain_map(nx=nx, nz=nz, cell=16, heights=cliffed)
        policy = BaselinePolicy(catalog(), metal, terrain=terrain)
        policy.base = (16, 16)
        reachable = policy._reachable_cells()
        self.assertIn((1, 1), reachable)
        self.assertNotIn((6, 1), reachable)


if __name__ == "__main__":
    unittest.main()
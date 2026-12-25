"""Tests for metal site selection and extractor placement."""

import unittest

from autonomind.mcp import MCPToolError
from autonomind.metal import (PLOT_PIXELS, deposit_cells, extractor_point,
                              fallback_cells, metal_grid, over_deposit)


def plot_grid(amounts: dict[tuple[int, int], int]) -> dict:
    return {"cell": PLOT_PIXELS,
            "metal": [{"x": x, "z": z, "amount": amount}
                      for (x, z), amount in sorted(amounts.items())]}


class ExtractorPointTests(unittest.TestCase):
    def test_plot_resolution_centers_the_block_on_the_deposit(self):
        # A 3x3 deposit straddles coarse grid cells; from an edge plot the
        # ordered point must move to the deposit centre (The Pass geometry).
        grid = plot_grid({(x, z): 223 for x in range(33, 36) for z in range(19, 22)})
        site = {"point": [35 * PLOT_PIXELS + 8, 21 * PLOT_PIXELS + 8]}
        self.assertEqual(extractor_point(grid, site),
                         [34 * PLOT_PIXELS + 8, 20 * PLOT_PIXELS + 8])

    def test_plot_resolution_prefers_the_richer_block(self):
        # The site plot is an edge plot of the deposit; the block centred on
        # the deposit beats blocks pulled toward the poorer ground.
        grid = plot_grid({(10, 10): 5, (11, 10): 5, (12, 10): 5,
                          (10, 11): 5, (11, 11): 5, (12, 11): 5,
                          (10, 12): 5, (11, 12): 5, (12, 12): 5,
                          (13, 10): 90, (14, 10): 90, (15, 10): 90,
                          (13, 11): 90, (14, 11): 90, (15, 11): 90,
                          (13, 12): 90, (14, 12): 90, (15, 12): 90})
        site = {"point": [13 * PLOT_PIXELS + 8, 10 * PLOT_PIXELS + 8]}
        self.assertEqual(extractor_point(grid, site),
                         [14 * PLOT_PIXELS + 8, 11 * PLOT_PIXELS + 8])

    def test_uniform_deposit_prefers_the_block_nearest_the_site(self):
        # Every 3x3 block of a 6x6 uniform deposit ties; the block nearest
        # the site point wins, keeping the choice deterministic.
        grid = plot_grid({(x, z): 10 for x in range(20, 26) for z in range(20, 26)})
        site = {"point": [20 * PLOT_PIXELS + 8, 20 * PLOT_PIXELS + 8]}
        self.assertEqual(extractor_point(grid, site),
                         [21 * PLOT_PIXELS + 8, 21 * PLOT_PIXELS + 8])

    def test_coarse_grid_keeps_the_cell_centre(self):
        # Without plot resolution the deposit position inside the cell is
        # unknowable; the cell centre must not move.
        grid = {"cell": 32, "metal": [{"x": 17, "z": 10, "amount": 892}]}
        site = {"point": [560, 336]}
        self.assertEqual(extractor_point(grid, site), [560, 336])

    def test_even_footprint_is_rejected(self):
        grid = plot_grid({(x, z): 1 for x in range(4) for z in range(4)})
        site = {"point": [24, 24]}
        self.assertEqual(extractor_point(grid, site, footprint=4), [24, 24])

    def test_missing_map_keeps_the_site_point(self):
        site = {"point": [100, 200]}
        self.assertEqual(extractor_point(None, site), [100, 200])


class MetalGridTests(unittest.IsolatedAsyncioTestCase):
    async def test_prefers_plot_resolution(self):
        calls = []

        class FakeClient:
            async def tool(self, name, arguments):
                calls.append(arguments["cell"])
                return {"cell": arguments["cell"], "metal": []}

        grid = await metal_grid(FakeClient(), {"width": 3552, "height": 1504})
        self.assertEqual(calls, [PLOT_PIXELS])
        self.assertEqual(grid["cell"], PLOT_PIXELS)

    async def test_falls_back_to_the_finest_grid_that_fits(self):
        class FakeClient:
            async def tool(self, name, arguments):
                if arguments["cell"] == PLOT_PIXELS:
                    raise MCPToolError("map.info: the map could not be read at that cell")
                return {"cell": arguments["cell"], "metal": []}

        grid = await metal_grid(FakeClient(), {"width": 8192, "height": 8704})
        # 32-px cells fit (256x272 <= 512x512) and keep more resolution for
        # the water-depth and slope checks than the old size-scaled 48.
        self.assertEqual(grid["cell"], 32)

    async def test_map_at_the_plot_resolution_limit_still_uses_plot_resolution(self):
        class FakeClient:
            async def tool(self, name, arguments):
                return {"cell": arguments["cell"], "metal": []}

        # 8192/16 = 512 exactly — the largest map that still fits plot
        # resolution, so it must not fall back (no behaviour change for it).
        grid = await metal_grid(FakeClient(), {"width": 8192, "height": 8192})
        self.assertEqual(grid["cell"], PLOT_PIXELS)

    async def test_fallback_prefers_the_finest_grid_on_large_maps(self):
        class FakeClient:
            async def tool(self, name, arguments):
                if arguments["cell"] == PLOT_PIXELS:
                    raise MCPToolError("map.info: the map could not be read at that cell")
                return {"cell": arguments["cell"], "metal": []}

        # The Barrier Reef (9696x9600) is too large for plot resolution but
        # fits 32-px cells (303x300 <= 512x512).
        grid = await metal_grid(FakeClient(), {"width": 9696, "height": 9600})
        self.assertEqual(grid["cell"], 32)

    async def test_fallback_scales_when_no_step_fits(self):
        class FakeClient:
            async def tool(self, name, arguments):
                if arguments["cell"] == PLOT_PIXELS:
                    raise MCPToolError("map.info: the map could not be read at that cell")
                return {"cell": arguments["cell"], "metal": []}

        grid = await metal_grid(FakeClient(), {"width": 40000, "height": 40000})
        self.assertEqual(grid["cell"], 160)

    async def test_revision_one_keeps_the_legacy_single_grid(self):
        # Journals recorded before siting versioning replay with revision 1:
        # the legacy single size-scaled grid (48 for the Barrier Reef), never
        # the finest-fit descent, so their recorded metal map is reproduced.
        class FakeClient:
            def __init__(self):
                self.calls = []

            async def tool(self, name, arguments):
                self.calls.append(arguments["cell"])
                if arguments["cell"] == PLOT_PIXELS:
                    raise MCPToolError("map.info: the map could not be read at that cell")
                return {"cell": arguments["cell"], "metal": []}

        client = FakeClient()
        grid = await metal_grid(client, {"width": 9696, "height": 9600}, siting_revision=1)
        self.assertEqual(grid["cell"], 48)
        self.assertEqual(client.calls, [PLOT_PIXELS, 48])

    def test_fallback_cells_order(self):
        self.assertEqual(fallback_cells({"width": 9696, "height": 9600}), [32, 48, 64])
        self.assertEqual(fallback_cells({"width": 40000, "height": 40000}), [160])
        self.assertEqual(fallback_cells({"width": 0, "height": 10}), [])


if __name__ == "__main__":
    unittest.main()

class DepositAvoidanceTests(unittest.TestCase):
    def test_deposit_cells_keep_only_rich_plots(self):
        info = plot_grid({(0, 0): 20, (1, 0): 20, (2, 0): 20,
                          (58, 207): 222, (59, 207): 222})
        self.assertEqual(deposit_cells(info), {(58, 207): 222, (59, 207): 222})

    def test_uniform_iron_map_has_no_deposits(self):
        info = plot_grid({(0, 0): 200, (1, 1): 200, (2, 2): 200})
        self.assertIsNone(deposit_cells(info))

    def test_metal_free_or_missing_map_has_no_deposits(self):
        self.assertIsNone(deposit_cells(plot_grid({})))
        self.assertIsNone(deposit_cells(None))
        self.assertIsNone(deposit_cells({"cell": 16, "metal": []}))

    def test_over_deposit_covers_block_around_point(self):
        deposits = {(58, 207): 222}
        self.assertTrue(over_deposit(deposits, PLOT_PIXELS, [928, 3312]))
        self.assertTrue(over_deposit(deposits, PLOT_PIXELS, [912, 3312]))
        self.assertFalse(over_deposit(deposits, PLOT_PIXELS, [880, 3312]))
        self.assertFalse(over_deposit(deposits, PLOT_PIXELS, [0, 0]))
        self.assertFalse(over_deposit(None, PLOT_PIXELS, [928, 3312]))
        self.assertFalse(over_deposit(deposits, 0, [928, 3312]))

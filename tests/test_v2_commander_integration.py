"""Real-OA integration test for CommanderManager move orders (C.3 fix).

Skipped unless ``AUTONOMIND_OA_INTEGRATION=1`` and ``AUTONOMIND_OA_BIN`` /
``AUTONOMIND_GAME_DIR`` point at a real Open Annihilation 0.9.8 install.
Run on the stand (.92) with:

    AUTONOMIND_OA_INTEGRATION=1 AUTONOMIND_OA_BIN=/home/denis/apps/open-annihilation-v0.9.8-linux-x86_64/open-annihilation \
    AUTONOMIND_GAME_DIR=/home/denis/TA-game-data \
    PYTHONPATH=. python3 -m unittest tests.test_v2_commander_integration -v

The test proves, against the real server (not a mock):

1. the old float-point order (``[2352.0, 8256.0]``) is REFUSED by OA with
   ``a point is two or three whole numbers`` -- the exact failure that
   rejected 152/152 CommanderManager moves in the first D.1/C.3 series;
2. the CommanderManager's normalised order (integers only, derived from a
   fractional base) is accepted through the standard serialisation
   (``ManagerOrder.to_action`` -> ``orders.issue`` + ``clock.step``), with
   a confirmed ``applied_tick``;
3. the commander actually moves in the following observations.
"""

import asyncio
import os
import unittest
from pathlib import Path

from autonomind.mcp import MCPToolError, OAClient
from autonomind.v2managers import CommanderManager, _oa_point
from autonomind.v2plan import Arbiter
from autonomind.worldmodel import WorldModel

OA_BIN = os.environ.get("AUTONOMIND_OA_BIN", "")
GAME_DIR = os.environ.get("AUTONOMIND_GAME_DIR", "")
INTEGRATION = os.environ.get("AUTONOMIND_OA_INTEGRATION") == "1" and bool(OA_BIN) and bool(GAME_DIR)


class _Executor:
    def __init__(self, base, terrain_map):
        self.base = base
        self.terrain_map = terrain_map
        self.tasks = {}


@unittest.skipUnless(INTEGRATION, "real OA integration test (AUTONOMIND_OA_INTEGRATION=1)")
class CommanderManagerOATest(unittest.IsolatedAsyncioTestCase):
    async def test_manager_move_order_is_accepted_and_commander_moves(self):
        from autonomind.__main__ import start_skirmish
        from autonomind.experiment import observe
        from tests.test_v2engine import llm_plan_raw
        from autonomind.v2plan import normalize_catalog

        async with OAClient(Path(OA_BIN), Path(GAME_DIR), 4242, timeout=60) as client:
            await start_skirmish(client, "Ice Scream", select_map=True)
            map_info = await client.tool("map.info", {"cell": 64})
            catalog = normalize_catalog(await client.tool("units.types"))
            before = await observe(client)
            player = before["player"]
            commander = next(u for u in before["units"]
                             if u.get("owner") == player and u.get("type") == "ARMCOM")
            commander_id = commander["id"]
            x, _y, z = commander["position"]
            extent = (map_info["cells_x"] * map_info["cell"],
                      map_info["cells_z"] * map_info["cell"])
            # Fractional base offset 300 toward the map centre: the manager
            # must normalise it to integers before sending.
            dx = 300.4 if x < extent[0] / 2 else -300.4
            dz = 0.6 if z < extent[1] / 2 else -0.6
            target_float = (x + dx, z + dz)
            expected = _oa_point(target_float, extent=extent)
            self.assertIsNotNone(expected)
            self.assertTrue(all(type(v) is int for v in expected))

            # 1. The OLD float point is refused by the real server.
            with self.assertRaises(MCPToolError) as refused:
                await client.tool("orders.issue", {
                    "units": [commander_id], "kind": "move",
                    "point": [float(x), float(z)], "append": False})
            self.assertIn("whole numbers", str(refused.exception))

            # 2. Manager order from a damaged-commander snapshot.
            snapshot = WorldModel("integration", catalog=catalog).update(before)
            snapshot["commander"] = {**snapshot["commander"], "health": 1200}
            manager = CommanderManager()
            orders, journal, _restrict = manager.plan_orders(
                snapshot=snapshot,
                plan=llm_plan_raw(commander={"mode": "mobile", "allow_expansion": True}),
                executor=_Executor(target_float, map_info), queues={},
                arbiter=Arbiter(), plan_id="v2p-int-0001", tick=before["tick"],
                catalog=catalog, base_zone=None, emergency=None, critical=[])
            moves = [o for o in orders if o.arguments["kind"] == "move"]
            self.assertEqual(len(moves), 1, f"no move proposed: {journal}")
            self.assertEqual(tuple(moves[0].arguments["point"]), expected)
            self.assertTrue(all(type(v) is int for v in moves[0].arguments["point"]))
            self.assertTrue(moves[0].defensive)
            action = moves[0].to_action()

            # 3. Standard serialisation: issue + step together, applied_tick.
            order_task = asyncio.create_task(client.tool("orders.issue", action.arguments))
            await asyncio.sleep(0)
            step_task = asyncio.create_task(client.tool("clock.step", {"ticks": 120}))
            order, step = await asyncio.gather(order_task, step_task)
            self.assertIsInstance(order.get("applied_tick"), int)
            self.assertTrue(before["tick"] < order["applied_tick"] <= before["tick"] + 120)
            after = await observe(client)
            self.assertEqual(after["tick"], before["tick"] + 120)
            moved = next(u for u in after["units"] if u.get("id") == commander_id)
            self.assertNotEqual(moved["position"], commander["position"],
                                "commander did not move after the accepted order")


if __name__ == "__main__":
    unittest.main()

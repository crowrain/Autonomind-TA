import asyncio
import sys
import unittest
from pathlib import Path

from autonomind.__main__ import select_skirmish_map, start_skirmish, visible_controls
from autonomind.mcp import MCPError, MCPToolError, OAClient


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_requests_are_matched_by_id(self):
        script = """
import json, sys
a = json.loads(sys.stdin.readline())
b = json.loads(sys.stdin.readline())
for x in (b, a):
 print(json.dumps({'jsonrpc':'2.0','id':x['id'],'result':x['method']}), flush=True)
"""
        client = OAClient(Path(sys.executable), Path("."), seed=1)
        client.process = await asyncio.create_subprocess_exec(
            sys.executable, "-u", "-c", script, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        client._reader = asyncio.create_task(client._read())
        try:
            a, b = await asyncio.gather(client.request("order", {}), client.request("step", {}))
            self.assertEqual((a, b), ("order", "step"))
        finally:
            await client.close()

    async def test_eof_fails_pending_request(self):
        client = OAClient(Path(sys.executable), Path("."), seed=1, timeout=1)
        client.process = await asyncio.create_subprocess_exec(
            sys.executable, "-u", "-c", "import sys; sys.stdin.readline()",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        client._reader = asyncio.create_task(client._read())
        try:
            with self.assertRaises(MCPError):
                await client.request("test", {})
        finally:
            await client.close()


class SetupTests(unittest.TestCase):
    def test_visible_controls_ignore_hidden_entries(self):
        tree = [{"children": [
            {"visible": True, "name": "MapName", "text": "Canal Crossing"},
            {"visible": False, "name": "Player2", "text": "Computer"},
        ]}]
        self.assertEqual(visible_controls(tree), {"MapName": "Canal Crossing"})


class MapSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_loaded_wrong_map_and_verifies_before_start(self):
        class Client:
            loads = 0
            async def tool(self, name, args=None):
                if name == 'ui.wait': return {'ok': True}
                if name == 'ui.click' and args.get('name') == 'LOAD': self.loads += 1
                if name == 'ui.tree':
                    values = {'MapName': 'wrong' if self.loads == 1 else 'The Pass',
                              'Player0': 'Player', 'Player1': 'Computer'}
                    return {'roots': [{'visible': True, 'name': k, 'text': v} for k, v in values.items()]}
                return {}
        client = Client()
        setup = await start_skirmish(client, 'The Pass', select_map=True)
        self.assertEqual((client.loads, setup['MapName']), (2, 'The Pass'))

    class Client:
        def __init__(self, *, stuck=False, reject=False):
            self.items = [f"Map {i}" for i in range(100)]
            self.selected = 12
            self.stuck = stuck
            self.reject = reject
            self.calls = []

        async def tool(self, name, args=None):
            self.calls.append((name, args))
            if name == "ui.tree":
                return {"roots": [{"children": [{"name": "MAPNAMES", "visible": True,
                        "items": self.items, "first_visible": max(0, self.selected - 11),
                        "selected": self.selected}]}]}
            if name == "ui.select":
                if self.reject:
                    raise MCPToolError("some unrelated failure")
                if "row" in args:
                    self.selected = args["row"]
                else:
                    target = self.items.index(args["item"])
                    if abs(target - self.selected) > 11:
                        raise MCPToolError("the row is off the page")
                    self.selected = target
                return {}
            if name == "ui.key":
                if not self.stuck:
                    self.selected += args["repeat"] * (1 if args["chord"] == "Down" else -1)
                return {}
            raise AssertionError(name)

    async def test_selects_off_page_in_bounded_key_batches(self):
        client = self.Client()
        await select_skirmish_map(client, "Map 93")
        self.assertEqual(client.selected, 93)
        keys = [args for name, args in client.calls if name == "ui.key"]
        self.assertTrue(keys)
        self.assertTrue(all(1 <= key["repeat"] <= 30 for key in keys))

    async def test_unrelated_error_is_not_swallowed(self):
        with self.assertRaisesRegex(MCPToolError, "unrelated"):
            await select_skirmish_map(self.Client(reject=True), "Map 93")

    async def test_nonmoving_list_stops_with_clear_error(self):
        with self.assertRaisesRegex(MCPError, "did not move"):
            await select_skirmish_map(self.Client(stuck=True), "Map 93")


if __name__ == "__main__":
    unittest.main()

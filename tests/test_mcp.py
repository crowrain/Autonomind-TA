import asyncio
import sys
import unittest
from pathlib import Path

from autonomind.__main__ import visible_controls
from autonomind.mcp import MCPError, OAClient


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


if __name__ == "__main__":
    unittest.main()

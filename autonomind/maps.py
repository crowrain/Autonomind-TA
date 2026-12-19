"""Read installed skirmish maps from an isolated Open Annihilation menu."""

from pathlib import Path

from .mcp import MCPError, OAClient


async def installed_maps(executable: Path, game_dir: Path) -> list[str]:
    async with OAClient(executable, game_dir, 4242) as client:
        steps = [
            ("ui.wait", {"screen": "main_menu", "timeout_ms": 20000}),
            ("ui.click", {"name": "SINGLE", "expect_screen": "main_menu"}),
            ("ui.wait", {"screen": "single_player", "timeout_ms": 20000}),
            ("ui.click", {"name": "Skirmish", "expect_screen": "single_player"}),
            ("ui.wait", {"screen": "skirmish", "timeout_ms": 20000}),
            ("ui.click", {"name": "SelectMap", "expect_screen": "skirmish"}),
            ("ui.wait", {"screen": "map_selection", "timeout_ms": 20000}),
        ]
        for name, args in steps:
            result = await client.tool(name, args)
            if name == "ui.wait" and not result.get("ok"):
                raise MCPError(f"Screen did not appear: {args['screen']}")
        tree = await client.tool("ui.tree")
        def find(nodes):
            for node in nodes:
                if node.get("name") == "MAPNAMES" and node.get("visible"):
                    return node
                found = find(node.get("children", []))
                if found is not None:
                    return found
            return None
        node = find(tree.get("roots", []))
        names = node.get("item_keys") if node else None
        if (not isinstance(names, list) or not names or len(names) > 10000
                or any(not isinstance(n, str) or not n.strip() or len(n) > 120 for n in names)
                or len(set(names)) != len(names)):
            raise MCPError("OA returned an invalid map list")
        return names

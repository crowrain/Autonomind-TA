"""Choose extractor sites from OA's metal grid."""

from __future__ import annotations

import statistics
from typing import Any


def metal_cell_size(map_info: dict[str, Any]) -> int:
    """Use a finer grid while keeping its dimensions at most 256 by 256."""
    width, height = map_info.get("width"), map_info.get("height")
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        return 64
    return max(32, ((max(width, height) + 4095) // 4096) * 16)


def metal_sites(map_info: dict[str, Any] | None, origin: tuple[int, int],
                width: int, height: int, *, limit: int = 128,
                reserved: tuple[tuple[int, int], ...] = ()) -> list[dict[str, Any]]:
    if not isinstance(map_info, dict):
        return []
    cell, spots = map_info.get("cell"), map_info.get("metal")
    if type(cell) is not int or cell <= 0 or not isinstance(spots, list):
        return []
    valid = [s for s in spots if isinstance(s, dict) and type(s.get("x")) is int
             and type(s.get("z")) is int and type(s.get("amount")) is int and s["amount"] > 0
             and 0 <= s["x"] * cell < width and 0 <= s["z"] * cell < height]
    if not valid:
        return []
    background = statistics.median(s["amount"] for s in valid)
    # On a uniformly metal-bearing map there may be no distinct rich cells.
    has_rich_cells = any(s["amount"] > 2 * background for s in valid)
    bx, bz = origin
    ranked = []
    for spot in valid:
        x, z = spot["x"] * cell + cell // 2, spot["z"] * cell + cell // 2
        if (has_rich_cells and spot["amount"] <= 2 * background
                or not (64 <= x < width - 64 and 64 <= z < height - 64)
                or any((x - rx) ** 2 + (z - rz) ** 2 < 160 ** 2 for rx, rz in reserved)):
            continue
        distance = (x - bx) ** 2 + (z - bz) ** 2
        ranked.append({"point": [x, z], "cell_metal": spot["amount"],
                       "cell_size": cell, "background_median": background, "distance_squared": distance})
    # Prefer nearby deposits, then richer cells; suppress neighbouring cells of the same deposit.
    ranked.sort(key=lambda s: (s["distance_squared"] // (800 ** 2), -s["cell_metal"],
                               s["distance_squared"], s["point"]))
    selected: list[dict[str, Any]] = []
    for candidate in ranked:
        x, z = candidate["point"]
        if all((x - other["point"][0]) ** 2 + (z - other["point"][1]) ** 2 >= 128 ** 2
               for other in selected):
            selected.append(candidate)
            if len(selected) >= limit:
                break
    return selected

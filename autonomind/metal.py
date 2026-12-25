"""Choose extractor sites from OA's metal grid."""

from __future__ import annotations

import statistics
from typing import Any, Sequence

from .mcp import MCPToolError

#: OA's map plot size in pixels (kPlotPixels in Open Annihilation). Metal
#: deposits are clusters of plots, so a grid finer than one plot per cell
#: cannot tell where inside a cell the deposit sits.
PLOT_PIXELS = 16


def metal_cell_size(map_info: dict[str, Any]) -> int:
    """Use a finer grid while keeping its dimensions at most 256 by 256."""
    width, height = map_info.get("width"), map_info.get("height")
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        return 64
    return max(32, ((max(width, height) + 4095) // 4096) * 16)


def fallback_cells(map_info: dict[str, Any]) -> list[int]:
    """Fallback grids to try when plot resolution is refused, finest first.

    OA's map.info rejects height grids above 512 by 512 cells. Every cell
    size that still fits is offered, finest first: build-site checks compare
    cell heights against OA's per-plot water-depth and slope tests, and a
    coarse grid averages away the shallow plots and steep steps that make OA
    drop a build order. The size-scaled grid (the old fallback) comes last.
    """
    width, height = map_info.get("width"), map_info.get("height")
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        return []
    cells = [cell for cell in (32, 48, 64)
             if -(-width // cell) <= 512 and -(-height // cell) <= 512]
    scaled = metal_cell_size(map_info)
    if scaled not in cells:
        cells.append(scaled)
    return cells


async def metal_grid(client: Any, map_info: dict[str, Any],
                     siting_revision: int = 2) -> dict[str, Any]:
    """Fetch the metal grid, preferring plot resolution.

    Plot-resolution cells (16 px) let extractor sites be centred on the
    deposit itself. OA's map.info refuses grids above 512 by 512 cells, so
    large maps step down through the finest grid OA accepts; deposit
    positions inside a coarse cell stay unknowable, but water-depth and
    slope checks keep as much resolution as the map allows.

    ``siting_revision`` 1 is the legacy behaviour (a single size-scaled grid)
    kept so journals recorded before siting versioning replay bit-exactly;
    revision 2 (the default) uses the finest-fit descent.
    """
    try:
        return await client.tool("map.info", {"cell": PLOT_PIXELS})
    except MCPToolError:
        if siting_revision < 2:
            return await client.tool("map.info", {"cell": metal_cell_size(map_info)})
        for cell in fallback_cells(map_info):
            try:
                return await client.tool("map.info", {"cell": cell})
            except MCPToolError:
                continue
        return await client.tool("map.info", {"cell": metal_cell_size(map_info)})


def extractor_point(map_info: dict[str, Any] | None, site: dict[str, Any],
                    footprint: int = 3) -> list[int]:
    """Build point for a footprint-by-footprint extractor over a site's deposit.

    The game centres the footprint on the ordered point, snapped to the plot
    grid, so ordering the centre of a plot places the footprint on that plot
    and its neighbours. Extraction scales with the metal under the footprint,
    and deposits straddle coarse grid cells: a cell centre can leave part of
    the deposit outside the footprint. At plot resolution the point is
    therefore the centre of the block holding the most metal, preferring
    blocks nearest the site — the same sum-under-footprint choice OA's own
    AI makes. Coarser grids cannot locate the deposit inside a cell, so the
    cell centre is returned unchanged.
    """
    point = site["point"]
    if not isinstance(map_info, dict) or footprint < 1 or footprint % 2 == 0:
        return list(point)
    cell = map_info.get("cell")
    if cell != PLOT_PIXELS:
        return list(point)
    spots = map_info.get("metal")
    if not isinstance(spots, list):
        return list(point)
    cells: dict[tuple[int, int], int] = {}
    for spot in spots:
        if (isinstance(spot, dict) and type(spot.get("x")) is int and type(spot.get("z")) is int
                and type(spot.get("amount")) is int and spot["amount"] > 0):
            cells[(spot["x"], spot["z"])] = spot["amount"]
    px, pz = point[0] // cell, point[1] // cell
    half = footprint // 2
    offsets = [(dx, dz) for dx in range(-half, half + 1) for dz in range(-half, half + 1)]
    best: tuple[tuple[int, int, int, int], list[int]] | None = None
    for dz in range(-footprint, footprint + 1):
        for dx in range(-footprint, footprint + 1):
            cx, cz = px + dx, pz + dz
            total = sum(cells.get((cx + ox, cz + oz), 0) for ox, oz in offsets)
            key = (-total, dx * dx + dz * dz, cx, cz)
            if best is None or key < best[0]:
                best = (key, [cx * cell + cell // 2, cz * cell + cell // 2])
    return best[1]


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


def deposit_cells(map_info: dict[str, Any] | None) -> dict[tuple[int, int], int] | None:
    """Plot positions of deposit metal: cells clearly richer than the map background.

    Returns None when the map holds no distinct deposits — uniformly
    iron-bearing (every plot at the same level) or metal-free — because there
    non-extractor building has no metal ground to avoid and placement checks
    are skipped entirely.
    """
    if not isinstance(map_info, dict):
        return None
    cell, spots = map_info.get("cell"), map_info.get("metal")
    if type(cell) is not int or cell <= 0 or not isinstance(spots, list):
        return None
    valid = [s for s in spots if isinstance(s, dict) and type(s.get("x")) is int
             and type(s.get("z")) is int and type(s.get("amount")) is int and s["amount"] > 0]
    if not valid:
        return None
    background = statistics.median(s["amount"] for s in valid)
    rich = {(s["x"], s["z"]): s["amount"] for s in valid if s["amount"] > 2 * background}
    return rich or None


def over_deposit(deposits: dict[tuple[int, int], int] | None, cell: int,
                 point: Sequence[int], footprint: int = 3) -> bool:
    """True when the footprint block centred on `point` covers deposit plots.

    The game snaps a footprint to the plot grid around the ordered point, so
    the block is footprint-by-footprint centred on the point's cell. Coarse
    grids make the check coarser, but it still keeps building footprints off
    rich clusters; a missing deposit map (None) never blocks a point.
    """
    if not deposits or type(cell) is not int or cell <= 0:
        return False
    half = max(1, footprint // 2)
    px, pz = point[0] // cell, point[1] // cell
    return any((px + dx, pz + dz) in deposits
               for dz in range(-half, half + 1) for dx in range(-half, half + 1))

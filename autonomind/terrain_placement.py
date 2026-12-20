"""Static terrain analysis for chokepoint-aware defense placement.

Only public static map data is used — the same ``map.info`` payload (elevation,
sea level, features, metal grid) that metal placement already reads, never
hidden or dynamic information. Ground movement and building are blocked by
water, solid map features, and steep slopes; the narrow corridors left between
those barriers are the natural approaches along which ground enemies funnel.
Defense towers are therefore sited to cover those corridors rather than at
blind fixed offsets.

The analysis is deliberately approximate and conservative:

* Water is ``height < sea`` (the Total Annihilation ``.tnt`` rule).
* A feature blocks ground only when its plots do **not** sit over a rich metal
  deposit. Deposit ground stays passable, which separates ore-bearing
  decorations (``LavaMetal``, ``RockMetal``) from solid obstacles
  (``LavaSpire``, ``LavaRock``, ``Tree``, ...) using map data instead of a
  name dictionary, so it generalises across map themes. Small passable
  decorations that happen to sit off metal (e.g. shrubs) are treated as
  barriers — a conservative error that only rarely distorts a corridor.
* A slope blocks when an edge height difference reaches :data:`SLOPE_LIMIT`.
  Per-unit slope limits differ and OA exposes no passability grid, so the
  threshold is conservative (near the lightest common unit's limit); on probed
  maps relief is gentle (99th-percentile edge difference <= 9), so it triggers
  rarely.
* No per-unit or enemy-direction information is used: corridors near the base
  are covered regardless of which side the enemy attacks from.

When elevation data is missing or malformed, or no corridor site is available,
:data:`defense_sites` returns an empty list and the caller falls back to the
proven fixed offsets — placement never degrades below the previous behaviour.
"""
from __future__ import annotations

from collections import deque
from typing import Any

from .metal import deposit_cells, over_deposit

Point = tuple[int, int]

#: Edge height difference (per map cell) at which a slope is treated as blocking
#: ground movement and building. Conservative: close to the slope limit of the
#: lightest common ground units, so only clearly steep terrain is blocked.
SLOPE_LIMIT = 16

#: Passable cells within this many cells of a barrier count as corridor wall.
CORRIDOR_TIGHTNESS = 2

#: Light laser tower range in pixels, from the Core Prime guide.
DEFENSE_RANGE = 300

#: Default search radius around the base, in pixels.
DEFAULT_RADIUS = 640

#: Half-size (px) of the clear-ground box required around a build point, so a
#: tower footprint is not rejected on terrain. Physical, not in cells, so the
#: check behaves the same on coarse fallback grids.
TOWER_CLEARANCE = 24


def barrier_grid(map_info: dict[str, Any] | None) -> list[bool] | None:
    """Per-cell ``True`` where ground movement/building is blocked, else ``None``.

    Barriers are water (``height < sea``), solid features (feature plots not
    over a rich metal deposit), and steep slopes (an edge whose height
    difference reaches :data:`SLOPE_LIMIT`, blocking both cells it joins).
    Returns ``None`` when the elevation grid is absent or malformed so callers
    fall back to fixed offsets.
    """
    if not isinstance(map_info, dict):
        return None
    cell, nx, nz, sea, heights = (map_info.get(key)
                                  for key in ("cell", "cells_x", "cells_z", "sea", "heights"))
    if (type(cell) is not int or cell <= 0
            or type(nx) is not int or type(nz) is not int or nx <= 0 or nz <= 0
            or nx * nz > 1_000_000 or type(sea) is not int
            or not isinstance(heights, list) or len(heights) != nx * nz
            or any(type(value) is not int or not 0 <= value <= 255 for value in heights)):
        return None

    barriers = [height < sea for height in heights]

    # Solid features block; deposit-ground features stay open.
    rich = deposit_cells(map_info) or {}
    for feature in map_info.get("features") or []:
        if not isinstance(feature, dict):
            continue
        fx, fz, fx0, fz0 = (feature.get("footprint_x"), feature.get("footprint_z"),
                            feature.get("x"), feature.get("z"))
        if (type(fx) is not int or type(fz) is not int or fx <= 0 or fz <= 0
                or type(fx0) is not int or type(fz0) is not int):
            continue
        covered = [(px // cell, pz // cell)
                   for px in range(fx0, fx0 + fx * cell, cell)
                   for pz in range(fz0, fz0 + fz * cell, cell)]
        if any(plot in rich for plot in covered):
            continue
        for cx, cz in covered:
            if 0 <= cx < nx and 0 <= cz < nz:
                barriers[cz * nx + cx] = True

    # Steep edges block both cells they join.
    steep: set[int] = set()
    for cz in range(nz):
        for cx in range(nx):
            height = heights[cz * nx + cx]
            index = cz * nx + cx
            if cx + 1 < nx and abs(height - heights[index + 1]) >= SLOPE_LIMIT:
                steep.add(index)
                steep.add(index + 1)
            if cz + 1 < nz and abs(height - heights[(cz + 1) * nx + cx]) >= SLOPE_LIMIT:
                steep.add(index)
                steep.add((cz + 1) * nx + cx)
    for index in steep:
        barriers[index] = True
    return barriers


def _distance_to_barriers(barriers: list[bool], nx: int, nz: int) -> list[int]:
    """BFS cell distance from each passable cell to the nearest barrier.

    Barrier cells are ``0``; unreachable cells (no barrier anywhere) stay ``-1``.
    """
    distance = [-1] * (nx * nz)
    queue: deque[int] = deque()
    for index, blocked in enumerate(barriers):
        if blocked:
            distance[index] = 0
            queue.append(index)
    while queue:
        index = queue.popleft()
        cz, cx = divmod(index, nx)
        step = distance[index] + 1
        for neighbour in ((cz * nx + cx - 1) if cx else -1,
                          (cz * nx + cx + 1) if cx + 1 < nx else -1,
                          ((cz - 1) * nx + cx) if cz else -1,
                          ((cz + 1) * nx + cx) if cz + 1 < nz else -1):
            if neighbour >= 0 and distance[neighbour] < 0:
                distance[neighbour] = step
                queue.append(neighbour)
    return distance


def _summed_area(tight: list[bool], nx: int, nz: int) -> list[list[int]]:
    """Integral image of the corridor-wall mask for O(1) window sums."""
    area = [[0] * (nx + 1) for _ in range(nz + 1)]
    for cz in range(nz):
        for cx in range(nx):
            area[cz + 1][cx + 1] = (int(tight[cz * nx + cx])
                                    + area[cz][cx + 1] + area[cz + 1][cx] - area[cz][cx])
    return area


def defense_sites(map_info: dict[str, Any] | None, base: Point, width: int, height: int, *,
                  tower_range: int = DEFENSE_RANGE, max_radius: int = DEFAULT_RADIUS,
                  limit: int = 64) -> list[Point]:
    """Candidate defense points near ``base``, best corridor coverage first.

    Each candidate is a buildable cell centre within ``max_radius`` of the base
    whose surrounding ground (a :data:`TOWER_CLEARANCE`-pixel box) is clear of
    barriers and that is not over a deposit.
    Candidates are ranked by how many corridor-wall cells (passable cells within
    :data:`CORRIDOR_TIGHTNESS` of a barrier) fall inside the tower range window,
    then by proximity to the base — so towers hug the passages near home rather
    than open ground. Returns an empty list when terrain data is unusable, so
    the caller falls back to fixed offsets.
    """
    barriers = barrier_grid(map_info)
    if barriers is None or not isinstance(base, tuple) or len(base) != 2:
        return []
    cell, nx, nz = map_info["cell"], map_info["cells_x"], map_info["cells_z"]
    deposits = deposit_cells(map_info)
    distance = _distance_to_barriers(barriers, nx, nz)
    tight = [0 < step <= CORRIDOR_TIGHTNESS for step in distance]
    area = _summed_area(tight, nx, nz)

    bx, bz = base[0] // cell, base[1] // cell
    radius = max(1, max_radius // cell)
    reach = max(1, tower_range // cell)
    scored: list[tuple[int, int, int, int, Point]] = []
    for cz in range(max(0, bz - radius), min(nz, bz + radius + 1)):
        for cx in range(max(0, bx - radius), min(nx, bx + radius + 1)):
            index = cz * nx + cx
            if barriers[index]:
                continue
            point = (cx * cell + cell // 2, cz * cell + cell // 2)
            if not (0 <= point[0] < width and 0 <= point[1] < height):
                continue
            if over_deposit(deposits, cell, point):
                continue
            # Require clear ground around the point (physical tower clearance),
            # independent of grid resolution so coarse fallback grids still work.
            x_lo = max(0, (point[0] - TOWER_CLEARANCE) // cell)
            x_hi = min(nx - 1, (point[0] + TOWER_CLEARANCE) // cell)
            z_lo = max(0, (point[1] - TOWER_CLEARANCE) // cell)
            z_hi = min(nz - 1, (point[1] + TOWER_CLEARANCE) // cell)
            if any(barriers[zz * nx + xx]
                   for zz in range(z_lo, z_hi + 1) for xx in range(x_lo, x_hi + 1)):
                continue
            r1, r2 = max(0, cz - reach), min(nz - 1, cz + reach)
            c1, c2 = max(0, cx - reach), min(nx - 1, cx + reach)
            coverage = (area[r2 + 1][c2 + 1] - area[r1][c2 + 1]
                        - area[r2 + 1][c1] + area[r1][c1])
            distance_squared = (point[0] - base[0]) ** 2 + (point[1] - base[1]) ** 2
            scored.append((-coverage, distance_squared, cx, cz, point))
    scored.sort()
    return [item[4] for item in scored[:limit]]
"""Compact static elevation grid for map display."""

from typing import Any


def terrain_from_map(info: dict[str, Any]) -> dict[str, Any]:
    keys = ('name', 'width', 'height', 'sea', 'cell', 'cells_x', 'cells_z', 'heights')
    terrain = {key: info.get(key) for key in keys}
    width, height, cell, nx, nz, sea = (terrain[k] for k in ('width', 'height', 'cell', 'cells_x', 'cells_z', 'sea'))
    heights = terrain['heights']
    if (any(type(v) is not int for v in (width, height, cell, nx, nz, sea))
            or min(width, height, cell, nx, nz) <= 0 or nx * nz > 1_000_000
            or not isinstance(heights, list) or len(heights) != nx * nz
            or any(type(v) is not int or not 0 <= v <= 255 for v in heights)):
        raise ValueError('Invalid map elevation grid')
    return terrain

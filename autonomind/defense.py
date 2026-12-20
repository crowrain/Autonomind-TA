"""Bounded commander evasion based only on the current player observation."""
from __future__ import annotations

from typing import Any


def armed_types(catalog: dict[str, Any]) -> set[str]:
    records = catalog.get('types') if isinstance(catalog, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError('Unit weapon catalogue is unavailable')
    return {r['type'].upper() for r in records if isinstance(r, dict) and isinstance(r.get('type'), str)
            and isinstance(r.get('weapons'), list)
            and any(isinstance(w, str) and w and w.upper() != 'NOWEAPON' for w in r['weapons'])}


def point(unit: dict[str, Any]) -> tuple[int, int] | None:
    p = unit.get('position')
    return (p[0], p[2]) if isinstance(p, list) and len(p) == 3 and type(p[0]) is int and type(p[2]) is int else None


class CommanderDefense:
    def __init__(self, width: int, height: int, armed: set[str], known: set[str]):
        self.width, self.height, self.armed, self.known = width, height, armed, known
        self.last_health: int | None = None
        self.active = False
        self.hold_until = 0
        self.next_move = 0
        self.last_threat: tuple[int, int] | None = None
        self.last_threat_tick = -99999
        self.reason = ''
        self.interrupted: dict[str, Any] | None = None
        self.destination: list[int] | None = None

    def is_threat(self, unit: dict[str, Any]) -> bool:
        typ = unit.get('type')
        return not isinstance(typ, str) or typ.upper() not in self.known or typ.upper() in self.armed

    def evaluate(self, tick: int, commander: dict[str, Any], enemies: list[dict[str, Any]],
                 task: dict[str, Any] | None) -> tuple[dict[str, Any] | None, str]:
        pos = point(commander)
        hp = commander.get('health')
        damaged = type(hp) is int and self.last_health is not None and self.last_health - hp >= 100
        if type(hp) is int:
            self.last_health = hp
        if pos is None:
            return None, 'none'
        threats = []
        for enemy in enemies:
            ep = point(enemy)
            typ = enemy.get('type')
            if ep is None:
                continue
            typ = typ.upper() if isinstance(typ, str) else 'UNKNOWN'
            if typ in self.known and typ not in self.armed:
                continue
            dist = (pos[0] - ep[0]) ** 2 + (pos[1] - ep[1]) ** 2
            if dist <= 600 ** 2:
                ident = enemy.get('id')
                threats.append((dist, ident if type(ident) is int else 0, ep, typ))
        threats.sort(key=lambda t: (t[0], t[1]))
        if threats:
            self.last_threat, self.last_threat_tick = threats[0][2], tick
        if threats or damaged:
            if not self.active:
                self.interrupted = dict(task) if task else None
            self.active = True
            self.reason = ('visible_threat:' + threats[0][3]) if threats else 'health_drop_unknown_source'
            self.hold_until = tick + 600
        if not self.active:
            return None, 'none'
        if (threats or damaged) and tick >= self.next_move:
            reference = self.last_threat if tick - self.last_threat_tick <= 1200 else None
            candidates = []
            for dx, dz in ((400, 0), (-400, 0), (0, 400), (0, -400),
                           (280, 280), (-280, 280), (280, -280), (-280, -280)):
                x = max(32, min(self.width - 33, pos[0] + dx))
                z = max(32, min(self.height - 33, pos[1] + dz))
                separation = (x-reference[0]) ** 2 + (z-reference[1]) ** 2 if reference else 0
                margin = min(x, z, self.width-x, self.height-z)
                candidates.append((separation, margin, -((x-pos[0]) ** 2 + (z-pos[1]) ** 2), x, z))
            _, _, _, x, z = max(candidates)
            self.destination = [x, z]
            self.next_move = tick + 600
            return {'units': [commander['id']], 'kind': 'move', 'point': self.destination, 'append': False}, 'retreat'
        if tick < self.hold_until or commander.get('order') != 'Standby':
            return None, 'waiting'
        self.active = False
        return None, 'resume'

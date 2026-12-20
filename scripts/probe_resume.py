"""Controlled OA battle probe: force construction near a real enemy once.

This injected order changes the strategy. Afterwards the standard controller
handles defense and resumption. Supply battle CLI arguments and a fresh output.
"""
from autonomind import battle

BasePolicy = battle.FirstBattlePolicy


def fixed_plan(_profile, _state):
    return ({'attack_group': 3, 'risk': True, 'energy_target': 1},
            {'latency_ms': 0, 'prompt_tokens': 0, 'completion_tokens': 0})


class ProbePolicy(BasePolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe = 'idle'
        self.probe_tick = 0
        self.probe_point = None

    def decide(self, observation):
        tick, player = observation['tick'], observation['player']
        own = [u for u in observation['units'] if u.get('owner') == player]
        commander = next((u for u in own if u.get('id') == self.commander_id), None)
        if commander is None or not isinstance(commander.get('position'), list):
            return super().decide(observation)
        pos = commander['position']
        enemies = [u for u in observation['units'] if u.get('owner') != player
                   and self.defense.is_threat(u) and isinstance(u.get('position'), list)]
        def distance(u, x, z):
            return (u['position'][0] - x) ** 2 + (u['position'][2] - z) ** 2
        nearby = any(distance(u, pos[0], pos[2]) <= 600 ** 2 for u in enemies)
        if (self.probe == 'idle' and self.index >= 3 and commander.get('order') == 'Standby'
                and nearby):
            offsets = ((160, 0), (-160, 0), (0, 160), (0, -160),
                       (240, 0), (-240, 0), (0, 240), (0, -240))
            offsets = sorted(offsets, key=lambda a: -min(distance(u, pos[0] + a[0], pos[2] + a[1]) for u in enemies))
            for dx, dz in offsets:
                x, z = pos[0] + dx, pos[2] + dz
                if not (32 <= x < self.width - 32 and 32 <= z < self.height - 32):
                    continue
                if any(u.get('id') != self.commander_id and isinstance(u.get('position'), list)
                       and distance(u, x, z) < 160 ** 2 for u in own):
                    continue
                self.probe, self.probe_tick, self.probe_point = 'staging', tick, [x, z]
                self.extra_solar_pending = {
                    'tick': tick, 'point': [x, z],
                    'completed_before': sum(u.get('type') == 'ARMSOLAR' and u.get('build') == 100 for u in own),
                }
                return 'probe_force_construction', {'units': [self.commander_id], 'kind': 'build',
                                                    'type': 'ARMSOLAR', 'point': [x, z]}, None
        if self.probe == 'staging':
            frames = [u for u in own if u.get('type') == 'ARMSOLAR' and u.get('build') != 100
                      and isinstance(u.get('position'), list)
                      and distance(u, *self.probe_point) <= 128 ** 2]
            if frames and nearby:
                self.probe = 'running'
                print('PROBE_REAL_FRAME', tick, frames[0]['id'], frames[0]['build'], flush=True)
            elif tick - self.probe_tick > 1800:
                self.probe = 'failed'
                print('PROBE_STAGING_FAILED', tick, flush=True)
            else:
                return 'probe_staging', None, None
        return super().decide(observation)


if __name__ == '__main__':
    battle.battle_plan = fixed_plan
    battle.FirstBattlePolicy = ProbePolicy
    raise SystemExit(battle.main())

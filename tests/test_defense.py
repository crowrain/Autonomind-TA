import json
import tempfile
import unittest
from pathlib import Path
from autonomind.defense import CommanderDefense, armed_types, load_weapon_ranges, unit_ranges
from autonomind.battle import FirstBattlePolicy
from autonomind.center import journal_view

CAT = {'types': [{'type': 'CORMEX', 'weapons': ['NOWEAPON']},
                 {'type': 'CORLEVLR', 'weapons': ['NOWEAPON', 'CANNON']}]}

def unit(i, typ, owner=0, **extra):
    return {'id': i, 'type': typ, 'owner': owner, 'build': 100, 'health': 3000, **extra}

class DefenseTests(unittest.TestCase):
    def test_range_data_is_bound_to_content_and_unknown_weapons_fall_back(self):
        self.assertEqual(load_weapon_ranges('other-content', 'other-engine'), {})
        data_hash = '3620a6287c33d6cf408b5d85fa25cbfb7298ea80862b09e8387e8b3e454786c8'
        engine_hash = '9a1be208f994b6b5b8896164f4f93497f645b2d5af02c4c13dcd15ebb35747dd'
        self.assertEqual(load_weapon_ranges(data_hash, 'other-engine'), {})
        self.assertEqual(load_weapon_ranges(data_hash, engine_hash)['CORVTOL_MISSILE'], 502)
        self.assertEqual(unit_ranges(CAT, {'CANNON': 320}), {'CORLEVLR': 320})
        self.assertEqual(unit_ranges(CAT, {}), {})
        commander = unit(1, 'ARMCOM', position=[1000, 1, 1000], order='Standby')
        enemy = unit(2, 'CORLEVLR', owner=1, position=[1500, 1, 1000])
        ranged = CommanderDefense(3000, 3000, armed_types(CAT), {'CORMEX', 'CORLEVLR'}, {'CORLEVLR': 320})
        fallback = CommanderDefense(3000, 3000, armed_types(CAT), {'CORMEX', 'CORLEVLR'})
        self.assertEqual(ranged.evaluate(0, commander, [enemy], None)[1], 'none')
        self.assertEqual(fallback.evaluate(0, commander, [enemy], None)[1], 'retreat')
        enemy['position'][0] = 1460
        self.assertEqual(ranged.evaluate(120, commander, [enemy], None)[1], 'retreat')
        self.assertEqual(ranged.reason_details, {'distance': 460, 'weapon_range': 320, 'trigger_radius': 470})

    def test_only_real_weapons_count_and_unknown_types_are_conservative(self):
        self.assertEqual(armed_types(CAT), {'CORLEVLR'})
        d = CommanderDefense(3000, 3000, armed_types(CAT), {'CORMEX', 'CORLEVLR'})
        commander = unit(1, 'ARMCOM', position=[1000, 1, 1000], order='Standby')
        mex = unit(2, 'CORMEX', owner=1, position=[1100, 1, 1000])
        self.assertEqual(d.evaluate(0, commander, [mex], None)[1], 'none')
        mex['type'] = 'CORLEVLR'
        self.assertEqual(d.evaluate(120, commander, [mex], None)[1], 'retreat')
        self.assertFalse(d.is_threat({'type': 'CORMEX'}))
        self.assertTrue(d.is_threat({'type': 'UNKNOWNMOD'}))

    def test_damage_triggers_without_inventing_attacker(self):
        d = CommanderDefense(3000, 3000, armed_types(CAT), {'CORMEX', 'CORLEVLR'})
        commander = unit(1, 'ARMCOM', position=[1000, 1, 1000], order='Standby')
        d.evaluate(0, commander, [], None)
        commander['health'] -= 120
        move, state = d.evaluate(120, commander, [], None)
        self.assertEqual((state, d.reason), ('retreat', 'health_drop_unknown_source'))
        self.assertEqual(move['kind'], 'move')
        self.assertEqual(d.evaluate(240, commander, [], None)[1], 'waiting')
        self.assertEqual(d.evaluate(720, commander, [], None)[1], 'resume')

    def test_interrupted_opening_repairs_the_existing_frame(self):
        commander = unit(1, 'ARMCOM', position=[1000, 1, 1000], order='Standby')
        policy = FirstBattlePolicy(commander, 3000, 3000, defense_catalog=CAT)
        def decide(tick, others):
            return policy.decide({'tick': tick, 'player': 0, 'units': [commander] + others})
        build = decide(0, [])[1]
        frame = unit(2, 'ARMSOLAR', build=40, position=[build['point'][0], 1, build['point'][1]])
        enemy = unit(3, 'CORLEVLR', owner=1, position=[1100, 1, 1000])
        self.assertEqual(decide(120, [frame, enemy])[1]['kind'], 'move')
        self.assertIsNone(decide(240, [frame])[1])
        phase, command, terminal = decide(720, [frame])
        self.assertEqual((phase, command['kind'], command['target'], terminal), ('resume_construction', 'repair', 2, None))
        self.assertIsNone(decide(840, [frame])[1])

    def test_center_reads_latest_defense_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'run.jsonl'
            records = [{'seq': 1, 'kind': 'defense', 'data': {'tick': 120, 'state': 'retreat', 'reason': 'visible_threat:CORLEVLR'}},
                       {'seq': 2, 'kind': 'defense', 'data': {'tick': 240, 'state': 'waiting', 'reason': 'visible_threat:CORLEVLR'}}]
            path.write_text(''.join(json.dumps(r) + '\n' for r in records))
            self.assertEqual(journal_view(path)['defense']['state'], 'waiting')

if __name__ == '__main__':
    unittest.main()

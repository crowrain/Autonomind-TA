import json
import tempfile
import unittest
from pathlib import Path
from autonomind.defense import CommanderDefense, armed_types
from autonomind.battle import FirstBattlePolicy
from autonomind.center import journal_view

CAT = {'types': [{'type': 'CORMEX', 'weapons': ['NOWEAPON']},
                 {'type': 'CORLEVLR', 'weapons': ['NOWEAPON', 'CANNON']}]}

def unit(i, typ, owner=0, **extra):
    return {'id': i, 'type': typ, 'owner': owner, 'build': 100, 'health': 3000, **extra}

class DefenseTests(unittest.TestCase):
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

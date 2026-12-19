import json
import tempfile
import unittest
from pathlib import Path

from autonomind.compare_llm import build_report
from autonomind.journal import JournalError


def make_journal(path, model, seed, accepted=True):
    config = {'mode': 'llm-baseline', 'seed': seed, 'ticks': 240, 'chunks': 100, 'sample_ticks': 120,
              'expected_map': 'Canal Crossing', 'oa_sha256': 'oa', 'game_data_sha256': 'data', 'policy': {'version': 1},
              'llm': {'base_url': 'http://127.0.0.1:8080/v1', 'model': model, 'timeout': 180,
                      'interval_ticks': 1800, 'valid_ticks': 3600}}
    decision = {'status': 'accepted', 'plan': {'risk': True}, 'metrics': {'latency_ms': 100,
                'prompt_tokens': 10, 'completion_tokens': 5}} if accepted else {'status': 'fallback'}
    records = [('run_started', config), ('llm_request', {'tick': 0}), ('llm_decision', decision),
               ('order_intent', {'arguments': {'kind': 'build'}}),
               ('observation', {'tick': 120, 'player': 0, 'units': [{'owner': 0, 'type': 'ARMCOM'}]}),
               ('run_finished', {'tick': 120, 'game_over': False, 'outcome': None})]
    path.write_text(''.join(json.dumps({'seq': i, 'kind': kind, 'data': data})+'\n'
                            for i, (kind, data) in enumerate(records, 1)))


class ComparisonTests(unittest.TestCase):
    def test_paired_runs_and_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory)/f'{n}.jsonl' for n in range(4)]
            for path, model, seed in zip(paths, ('a','a','b','b'), (1,2,1,2)):
                make_journal(path, model, seed)
            result = build_report(paths)
            self.assertTrue(result['matching_settings'])
            self.assertTrue(result['matching_seeds'])
            self.assertEqual(result['models']['a']['accepted_plans'], 2)
            self.assertEqual(result['models']['a']['latency_median_ms'], 100)
            self.assertEqual(result['models']['b']['orders'], {'build': 2})

    def test_rejects_non_llm_and_reports_unpaired_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory)/'a.jsonl', Path(directory)/'b.jsonl'
            make_journal(a, 'a', 1); make_journal(b, 'b', 2, accepted=False)
            self.assertFalse(build_report([a, b])['matching_seeds'])
            data = [json.loads(line) for line in a.read_text().splitlines()]
            data[0]['data']['mode'] = 'baseline'
            a.write_text(''.join(json.dumps(row)+'\n' for row in data))
            with self.assertRaises(JournalError):
                build_report([a, b])


class ContextCasesTests(unittest.TestCase):
    def test_recorded_and_synthetic_cases_do_not_mutate_source(self):
        from autonomind.compare_contexts import cases_from_records
        state = {'tick': 0, 'economy': {'metal': {'amount': 10}, 'energy': {'amount': 10}},
                 'visible_enemy_types': {}, 'radar_contacts': 0}
        records = [{'kind': 'llm_request', 'data': {'tick': 0, 'context': state}}]
        cases = cases_from_records(records, [0], True)
        self.assertEqual(len(cases), 3)
        self.assertEqual(cases[1]['state']['visible_enemy_types'], {'CORCOM': 1, 'CORAK': 3})
        self.assertEqual(cases[2]['state']['economy']['metal']['amount'], 0)
        self.assertEqual(state['economy']['metal']['amount'], 10)
        with self.assertRaises(ValueError):
            cases_from_records(records, [10], False)


if __name__ == '__main__':
    unittest.main()

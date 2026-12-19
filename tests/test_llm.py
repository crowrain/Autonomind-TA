import json
import tempfile
import uuid
from pathlib import Path
import unittest
from unittest.mock import patch

from autonomind.baseline import apply_llm_fallback
from autonomind.center import Center
from autonomind.llm import DEFAULT_PROFILE, LLMError, battle_context, context, plan, validate_battle_plan, validate_plan, validate_profile
from test_baseline import catalog, map_info, observation, unit
from autonomind.policy import BaselinePolicy


class LLMTests(unittest.TestCase):
    def test_profile_requires_private_ip_no_credentials_or_redirect_target(self):
        profile = {**DEFAULT_PROFILE, 'base_url': 'http://192.168.1.10:8080/v1'}
        self.assertEqual(validate_profile(profile), profile)
        for url in ('http://8.8.8.8:8080/v1', 'http://user:pass@192.168.1.10:8080/v1',
                    'http://169.254.169.254:80/v1', 'http://example.org:8080/v1',
                    'http://192.168.1.10:8080/v1?query=x'):
            with self.subTest(url=url), self.assertRaises(LLMError):
                validate_profile({**profile, 'base_url': url})

    def test_profile_is_frozen_per_match_and_does_not_store_secrets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / 'oa'; executable.write_text(''); executable.chmod(0o700)
            game = root / 'game'; game.mkdir(); (game / 'totala1.hpi').touch()
            center = Center(executable, game, root / 'runs')
            profile = {**DEFAULT_PROFILE, 'base_url': 'http://192.168.1.10:8080/v1'}
            saved = center.set_llm_profile(profile)
            runid = str(uuid.uuid4())
            params = {'request_id': runid, 'scenario': 'llm-baseline', 'seed': 4242,
                      'ticks': 120, 'chunks': 3}
            with patch('autonomind.center.subprocess.Popen'):
                center.start(params)
            snapshot = json.loads((root / 'runs' / (runid + '.llm.json')).read_text())
            center.set_llm_profile({**saved, 'model': 'different-model'})
            self.assertEqual(snapshot['model'], DEFAULT_PROFILE['model'])
            self.assertEqual(snapshot['version'], saved['version'])
            self.assertEqual(center.llm_profile()['model'], 'different-model')
            self.assertNotIn('key', snapshot)

    def test_strict_plan_rejects_unknown_fields_and_invalid_values(self):
        good = {'attack_group': 3, 'factory_queue': 2, 'max_builders': 2, 'risk': False}
        self.assertEqual(validate_plan(good), good)
        for invalid in ({**good, 'attack_group': 9}, {**good, 'risk': 1},
                        {**good, 'factory_queue': True}, {**good, 'command': 'attack'}):
            with self.subTest(plan=invalid), self.assertRaises(LLMError):
                validate_plan(invalid)

    def test_air_plan_bounds_energy_target(self):
        good = {'attack_group': 3, 'risk': True, 'energy_target': 2}
        self.assertEqual(validate_battle_plan(good), good)
        for invalid in ({**good, 'energy_target': 0}, {**good, 'energy_target': 4},
                        {**good, 'energy_target': True}, {'attack_group': 3, 'risk': True}):
            with self.subTest(plan=invalid), self.assertRaises(LLMError):
                validate_battle_plan(invalid)

    def test_context_contains_only_supplied_player_view(self):
        policy = BaselinePolicy(catalog(), map_info())
        own = unit(1, 'ARMCOM', (100, 100))
        enemy = unit(22, 'CORAK', (300, 300), owner=1)
        result = context(observation([own, enemy]), policy)
        self.assertEqual(result['visible_enemy_types'], {'CORAK': 1})
        self.assertNotIn('position', json.dumps(result))
        self.assertNotIn('22', json.dumps(result))

    def test_air_context_tracks_own_economy_and_available_builders(self):
        class Policy:
            phase = 'produce_aircraft'
            group_size = 3
            allow_risky_actions = True

        commander = {**unit(1, 'ARMCOM', (100, 100)), 'order': 'Standby'}
        factory = {**unit(2, 'ARMAP', (200, 200)), 'order': 'BuildingBuild'}
        enemy = {**unit(22, 'CORAK', (300, 300), owner=1), 'order': 'SECRET'}
        state = observation([commander, factory, enemy], 1800)
        state['economy'] = {'metal': {'amount': 10, 'storage': 100, 'income': 2, 'expense': 4},
                            'energy': {'amount': 200, 'storage': 1000}}
        previous = {'tick': 0, 'economy': {'metal': {'amount': 25}, 'energy': {'amount': 250}}}
        result = battle_context(state, Policy(), {'ARMCOM': ['ARMAP'], 'ARMAP': ['ARMTHUND']},
                                previous, {'kind': 'factory', 'applied_tick': 120, 'type': 'ARMTHUND'})
        self.assertEqual(result['economy_indicators']['metal'],
                         {'amount': 10, 'storage_fraction': 0.1, 'income_per_second': 2,
                          'expense_per_second': 4, 'net_per_second': -2, 'change_since_previous': -15,
                          'observed_change_per_second': -0.25, 'observation_interval_seconds': 60.0})
        self.assertEqual(result['previous_economy_tick'], 0)
        self.assertEqual(result['own_builders_and_factories']['ARMCOM']['orders'], {'Standby': 1})
        self.assertEqual(result['own_builders_and_factories']['ARMAP']['build_options'], ['ARMTHUND'])
        self.assertEqual(result['last_applied_order']['kind'], 'factory')
        self.assertNotIn('SECRET', json.dumps(result))
        self.assertNotIn('position', json.dumps(result))
        self.assertEqual(battle_context(state, Policy())['previous_economy_tick'], None)

    def test_plan_parses_validated_model_output(self):
        values = {'attack_group': 4, 'factory_queue': 2, 'max_builders': 2, 'risk': True}
        response = {'choices': [{'message': {'content': json.dumps(values)}}], 'usage': {'prompt_tokens': 10}}
        with patch('autonomind.llm.request', return_value=response):
            accepted, metrics = plan(DEFAULT_PROFILE, {'tick': 1})
        self.assertEqual(accepted, values)
        self.assertEqual(metrics['prompt_tokens'], 10)
        with patch('autonomind.llm.request', return_value={'choices': [{'message': {'content': '{}'}}]}):
            with self.assertRaises(LLMError):
                plan(DEFAULT_PROFILE, {'tick': 1})

    def test_fallback_restores_defaults_and_suppresses_scout_and_attacks(self):
        policy = BaselinePolicy(catalog(), map_info())
        own = [unit(1, 'ARMCOM', (100, 100))] + [unit(i, 'ARMPW', (300 + i, 300)) for i in range(2, 7)]
        policy.config['attack_group'] = 8
        apply_llm_fallback(policy)
        self.assertEqual(policy.config['attack_group'], 3)
        decision = policy.decide(observation(own), {})
        self.assertFalse(any(action.arguments['kind'] in ('attack', 'move') for action in decision.actions))


if __name__ == '__main__':
    unittest.main()

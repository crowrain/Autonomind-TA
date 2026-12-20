import argparse
import unittest

from autonomind.battle import (BattleError, FirstBattlePolicy, UNTIL_GAME_OVER_TICKS, battle_end_tick,
                               opening_metal_sites, observation_budget_ok, step_reports_game_over,
                               terminal_match_result, verify_catalog)
from autonomind.mcp import MCPError


def unit(ident, typ, owner=0, **extra):
    return {"id": ident, "type": typ, "owner": owner, "build": 100, "health": 1000, **extra}


def battle_metal_map():
    """Two mapped cells away from the planned ARM opening structures."""
    return {"cell": 64, "metal": [{"x": 5, "z": 23, "amount": 2500},
                                  {"x": 2, "z": 22, "amount": 2500}]}


class FirstBattleTests(unittest.TestCase):
    def setUp(self):
        self.commander = unit(1, "ARMCOM", position=[304, 86, 1744])
        self.policy = FirstBattlePolicy(self.commander, 8192, 8704, metal_map=battle_metal_map())
        self.own = [self.commander]

    def decide(self, tick, *others):
        return self.policy.decide({"tick": tick, "player": 0, "units": self.own + list(others)})

    def launch(self):
        for tick, typ in enumerate(("ARMSOLAR", "ARMMEX", "ARMAP")):
            phase, command, terminal = self.decide(tick * 100)
            self.assertEqual(command["type"], typ)
            self.assertIsNone(self.decide(tick * 100 + 1)[1])
            self.own.append(unit(10 + tick, typ))
        _, command, _ = self.decide(400)
        self.assertEqual((command["kind"], command["type"], command["count"]), ("factory", "ARMTHUND", 3))
        self.own += [unit(20, "ARMTHUND"), unit(21, "ARMTHUND"), unit(24, "ARMTHUND")]
        _, command, _ = self.decide(500)
        self.assertEqual(command["kind"], "move")

    def test_build_produce_and_only_attack_visible_enemy(self):
        self.launch()
        enemy = unit(30, "CORCOM", owner=1)
        _, command, _ = self.decide(600, enemy)
        self.assertEqual((command["kind"], command["target"]), ("attack", 30))
        self.assertIsNone(self.decide(700)[1])
        self.assertIsNone(self.decide(800, unit(31, "CORAK", owner=1))[1])
        _, command, _ = self.decide(2400, unit(31, "CORAK", owner=1))
        self.assertEqual(command["target"], 31)

    def test_commander_loss_and_timeout(self):
        self.decide(0)
        self.own.append(unit(10, "ARMSOLAR", build=20))
        self.assertEqual(self.decide(6000)[2], "construction_timeout:ARMSOLAR")
        self.own.clear()
        self.assertEqual(self.decide(6001)[2], "commander_lost")

    def test_idle_commander_retries_opening_construction_at_another_site(self):
        self.commander["order"] = "Standby"
        first = self.decide(0)[1]["point"]
        self.assertIsNone(self.decide(600)[1])
        second = self.decide(720)[1]["point"]
        self.assertNotEqual(first, second)
        self.own.append(unit(10, "ARMSOLAR", build=20))
        self.assertIsNone(self.decide(1320)[1])
        self.assertEqual(self.policy.opening_site_index["ARMSOLAR"], 1)

    def test_opening_site_retries_are_bounded(self):
        self.commander["order"] = "Standby"
        self.policy.opening_site_index["ARMSOLAR"] = len(self.policy.opening_offsets["ARMSOLAR"]) - 1
        self.decide(0)
        self.assertEqual(self.decide(600)[2], "construction_no_site:ARMSOLAR")

    def test_aircraft_loss_starts_a_new_wave(self):
        self.launch()
        self.own = [u for u in self.own if u["type"] != "ARMTHUND"]
        phase, command, terminal = self.decide(600)
        self.assertEqual(phase, "produce_aircraft")
        self.assertEqual((command["kind"], command["count"]), ("factory", 3))
        self.assertIsNone(terminal)
        self.assertEqual(self.policy.waves_ordered, 2)
        self.assertIsNone(self.decide(720)[1])
        self.own += [unit(22, "ARMTHUND"), unit(23, "ARMTHUND"), unit(25, "ARMTHUND")]
        self.assertEqual(self.decide(840)[1]["kind"], "move")

    def test_lost_factory_is_rebuilt_after_aircraft_loss(self):
        self.launch()
        self.commander['order'] = 'Standby'
        self.own = [u for u in self.own if u["type"] not in ("ARMTHUND", "ARMAP")]
        phase, command, terminal = self.decide(600)
        self.assertEqual((phase, command['kind'], command['type']), ('build_armap', 'build', 'ARMAP'))
        self.assertIsNone(terminal)

    def test_factory_rebuild_waits_for_nearby_visible_unit(self):
        self.launch()
        self.policy.defense_enabled = False
        self.commander['order'] = 'Standby'
        self.own = [u for u in self.own if u['type'] not in ('ARMTHUND', 'ARMAP')]
        enemy = unit(90, 'CORLEVLR', owner=1, position=[704, 86, 1744])
        phase, command, terminal = self.decide(600, enemy)
        self.assertEqual((phase, command, terminal), ('wait_for_factory_rebuild', None, None))
        phase, command, terminal = self.decide(720)
        self.assertEqual((phase, command['type'], terminal), ('build_armap', 'ARMAP', None))

    def test_energy_goal_builds_once_after_opening_and_respects_existing_order(self):
        self.commander['order'] = 'Standby'
        self.policy.energy_target = 2
        for tick, typ in enumerate(('ARMSOLAR', 'ARMMEX', 'ARMAP')):
            self.decide(tick * 100)
            self.own.append(unit(10 + tick, typ))
        self.commander['order'] = 'MobileBuild'
        self.assertEqual(self.decide(400)[1]['kind'], 'factory')
        self.commander['order'] = 'Standby'
        phase, command, _ = self.decide(500)
        self.assertEqual((phase, command['kind'], command['type']), ('build_extra_solar', 'build', 'ARMSOLAR'))
        self.assertIsNone(self.decide(600)[1])
        self.own.append(unit(40, 'ARMSOLAR'))
        self.decide(700)
        self.assertIsNone(self.policy.extra_solar_pending)

    def test_energy_goal_retries_timed_out_order_and_respects_enemy(self):
        self.commander['order'] = 'Standby'
        self.policy.defense_enabled = False
        self.policy.index = 3
        self.policy.energy_target = 2
        self.own += [unit(10, 'ARMSOLAR'), unit(12, 'ARMAP')]
        enemy = unit(90, 'CORAK', owner=1, position=[310, 86, 1750])
        self.assertEqual(self.decide(0, enemy)[1]['kind'], 'factory')
        first = self.decide(120)[1]
        self.assertEqual(first['type'], 'ARMSOLAR')
        retry = self.decide(6120)[1]
        self.assertEqual(retry['type'], 'ARMSOLAR')
        self.assertNotEqual(first['point'], retry['point'])
        self.assertFalse(self.policy.extra_solar_failed)
        self.assertIsNotNone(self.policy.extra_solar_pending)

    def test_game_over_step_event(self):
        self.assertTrue(step_reports_game_over({"events": ["game_over"]}))
        self.assertTrue(step_reports_game_over({"events": [{"event": "game_over"}]}))
        self.assertFalse(step_reports_game_over({"events": []}))
        self.assertFalse(step_reports_game_over({"events": None}))

    def test_map_selects_rich_nearby_cell_away_from_other_planned_structures(self):
        info = {'cell': 64, 'metal': [
            {'x': 2, 'z': 24, 'amount': 2500},   # rich and clear of every reserved point
            {'x': 7, 'z': 27, 'amount': 4000},   # rich, but on the planned solar pad
            {'x': 12, 'z': 8, 'amount': 3000},   # rich and far away
            {'x': 4, 'z': 27, 'amount': 112}, {'x': 5, 'z': 27, 'amount': 112},
            {'x': 4, 'z': 28, 'amount': 112}, {'x': 3, 'z': 26, 'amount': 112}]}
        candidates = opening_metal_sites(info, (304, 1744), 8192, 8704)
        self.assertEqual([c['point'] for c in candidates], [[160, 1568], [800, 544]])
        self.assertEqual(candidates[0]['cell_metal'], 2500)
        self.policy = FirstBattlePolicy(self.commander, 8192, 8704, coordinate_economy=True, metal_map=info)
        self.policy.index = 1
        self.assertEqual(self.decide(0)[1]['point'], [160, 1568])

    def test_metal_site_retry_is_bounded(self):
        info = {'cell': 64, 'metal': [{'x': 2, 'z': 24, 'amount': 2500},
                                      {'x': 6, 'z': 22, 'amount': 2500}]}
        self.policy = FirstBattlePolicy(self.commander, 8192, 8704, metal_map=info)
        self.policy.index = 1
        self.assertEqual(self.decide(0)[1]['point'], [160, 1568])
        self.assertIsNone(self.decide(6000)[1])
        self.assertEqual(self.decide(6120)[1]['point'], [416, 1440])
        self.assertEqual(self.decide(12120)[2], 'construction_timeout:ARMMEX')
        self.assertEqual(opening_metal_sites({'cell': 64, 'metal': []}, (304, 1744), 8192, 8704), [])

    def test_coordinated_production_waits_for_existing_aircraft_then_solar(self):
        self.commander['order'] = 'Standby'
        self.policy = FirstBattlePolicy(self.commander, 8192, 8704, coordinate_economy=True)
        self.policy.index = 3
        self.own += [unit(10, 'ARMSOLAR'), unit(12, 'ARMAP', order='Standby')]
        phase, command, _ = self.decide(0)
        self.assertEqual((phase, command['kind'], command['count']), ('produce_aircraft', 'factory', 1))
        self.policy.energy_target = 2
        self.own[-1]['order'] = 'BuildingBuild'
        self.own.append(unit(20, 'ARMTHUND', build=50))
        self.assertIsNone(self.decide(120)[1])
        self.own[-1]['build'] = 100
        self.own[-2]['order'] = 'Standby'
        phase, command, _ = self.decide(240)
        self.assertEqual((phase, command['type']), ('build_extra_solar', 'ARMSOLAR'))
        phase, command, _ = self.decide(360)
        self.assertEqual((phase, command), ('wait_for_energy_construction', None))
        self.own.append(unit(40, 'ARMSOLAR'))
        phase, command, _ = self.decide(480)
        self.assertEqual((phase, command['kind'], command['count']), ('produce_aircraft', 'factory', 1))
        self.assertEqual(self.policy.waves_ordered, 1)

    def test_critical_energy_does_not_wait_for_aircraft(self):
        self.commander['order'] = 'Standby'
        self.policy = FirstBattlePolicy(self.commander, 8192, 8704, coordinate_economy=True)
        self.policy.index = 3
        self.policy.energy_target = 2
        self.own += [unit(10, 'ARMSOLAR'), unit(12, 'ARMAP', order='BuildingBuild'),
                     unit(20, 'ARMTHUND', build=50)]
        obs = {'tick': 120, 'player': 0, 'units': self.own,
               'economy': {'energy': {'amount': 10, 'storage': 1100}}}
        phase, command, _ = self.policy.decide(obs)
        self.assertEqual((phase, command['type']), ('build_extra_solar', 'ARMSOLAR'))

    def test_catalog_validation(self):
        commander = {"types": [{"type": "ARMCOM", "builds": ["ARMSOLAR", "ARMMEX", "ARMAP"]}]}
        factory = {"types": [{"type": "ARMAP", "builds": ["ARMTHUND"]}]}
        verify_catalog(commander, factory)
        with self.assertRaises(BattleError):
            verify_catalog(commander, {"types": []})


    def test_opening_sites_avoid_deposits(self):
        info = {'cell': 16, 'metal': [
            {'x': 0, 'z': 0, 'amount': 20}, {'x': 1, 'z': 0, 'amount': 20},
            {'x': 28, 'z': 109, 'amount': 222}]}
        self.policy = FirstBattlePolicy(self.commander, 8192, 8704, metal_map=info)
        # first solar offset (150, 0) from origin (304, 1744) lands on plot (28, 109)
        phase, action, note = self.decide(0)
        self.assertEqual(action["point"], [154, 1744])


class TerminalResultTests(unittest.IsolatedAsyncioTestCase):
    async def test_result_uses_only_explicit_local_outcome(self):
        class Client:
            async def tool(self, name, args):
                return {'oldest': 1, 'next': 1, 'events': [{'seq': 1, 'event': 'match', 'change': 'ended',
                    'winner': 'Computer', 'results': [{'slot': 0, 'outcome': 'lost'}]}]}

        cursor, _, result = await terminal_match_result(Client(), 0, 0)
        self.assertEqual(cursor, 1)
        self.assertEqual(result['player_outcome'], 'lost')
        _, _, unknown = await terminal_match_result(Client(), 0, 2)
        self.assertIsNone(unknown['player_outcome'])

    async def test_result_does_not_infer_when_event_is_missing(self):
        class Client:
            async def tool(self, name, args):
                return {'oldest': 1, 'next': 1, 'events': [{'seq': 1, 'event': 'unit_destroyed'}]}

        _, _, result = await terminal_match_result(Client(), 0, 0)
        self.assertIsNone(result)

    async def test_result_rejects_lost_events(self):
        class Client:
            async def tool(self, name, args):
                return {'oldest': 2, 'next': 2, 'events': [{'seq': 2, 'event': 'match'}]}

        with self.assertRaises(MCPError):
            await terminal_match_result(Client(), 0, 0)


class UntilGameOverTests(unittest.TestCase):
    def args(self, **overrides):
        base = {"ticks": 240, "chunks": 100, "sample_ticks": 120}
        base.update(overrides)
        return argparse.Namespace(**base)

    def test_default_horizon_is_ticks_times_chunks(self):
        self.assertEqual(battle_end_tick(0, self.args()), 24_000)
        self.assertTrue(observation_budget_ok(self.args()))
        self.assertFalse(observation_budget_ok(self.args(ticks=100_000, sample_ticks=1)))

    def test_until_game_over_uses_safety_cap_and_skips_step_budget(self):
        args = self.args(until_game_over=True, ticks=100_000, sample_ticks=1)
        self.assertEqual(battle_end_tick(10, args), 10 + UNTIL_GAME_OVER_TICKS)
        self.assertTrue(observation_budget_ok(args))

    def test_missing_flag_defaults_to_bounded_run(self):
        args = argparse.Namespace(ticks=240, chunks=100, sample_ticks=120)
        self.assertEqual(battle_end_tick(0, args), 24_000)
        self.assertTrue(observation_budget_ok(args))


if __name__ == "__main__":
    unittest.main()

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import argparse

from autonomind.baseline import (CLOCK_MAX_PARTIAL_STREAK, apply_actions, baseline_chunks,
                                 execute, own_queues, terminal_outcome, validate_step)
from autonomind.battle import UNTIL_GAME_OVER_TICKS
from autonomind.journal import Journal
from autonomind.mcp import MCPError, MCPToolError
from autonomind.policy import (Action, BaselineError, BaselinePolicy, BuildTask,
                               Decision, DEFAULT_CONFIG)
from autonomind.survival import SurvivalPolicy


class ScriptedOA:
    """Fake OA client that drives baseline.execute() through scripted steps.

    Mirrors the OA 0.9.8 MCP surface the baseline loop uses: the tools the
    run calls, the partial clock.step answers the engine can give (mcp
    actions.cpp clock_result), and the event buffer.  Observations are
    scripted per observe() call; the last one repeats.
    """

    def __init__(self, observations, steps=(), event_responses=()):
        self.observations = list(observations)
        self.steps = list(steps)
        self.event_responses = list(event_responses)
        self.current_tick = observations[0]["tick"]
        self.issued = []
        self.step_calls = []
        self.pause_calls = []
        self._event_seq = 0
        # The baseline run checks the tool list and journals the server info.
        self.tools = {name: {"name": name} for name in
                      ("game.info", "game.status", "units.list", "units.orders", "units.types",
                       "orders.issue", "clock.step", "map.info", "map.visibility", "map.radar",
                       "events.read", "ui.wait", "ui.click", "ui.tree")}
        self.server = {"name": "open-annihilation", "version": "test"}

    async def tool(self, name, arguments=None):
        arguments = arguments or {}
        if name == "map.info":
            return map_info()
        if name == "units.types":
            return catalog()
        if name == "units.orders":
            return {"tick": self.current_tick, "id": arguments["id"],
                    "primary": [], "secondary": []}
        if name == "orders.issue":
            self.issued.append(arguments)
            return {"applied_tick": self.current_tick + 1}
        if name == "clock.step":
            self.step_calls.append(dict(arguments))
            response = (self.steps.pop(0) if self.steps
                        else {"ran": arguments["ticks"],
                              "tick": self.current_tick + arguments["ticks"], "events": []})
            if isinstance(response, BaseException):
                raise response
            return response
        if name == "game.pause":
            self.pause_calls.append(dict(arguments))
            return {"paused": False, "applied_tick": self.current_tick}
        if name == "events.read":
            if self.event_responses:
                return self.event_responses.pop(0)
            after = arguments.get("after", 0)
            return {"oldest": after, "next": after, "events": []}
        raise AssertionError(f"unexpected tool call: {name}")


class StubPolicy:
    """Deterministic policy stub: one scripted action list per decide() call."""

    def __init__(self, actions_per_call):
        self.actions_per_call = actions_per_call
        self.calls = 0
        self.config = dict(DEFAULT_CONFIG)
        self.allow_risky_actions = False
        self.tasks = {}
        self.blocked_points = []

    def decide(self, observation, queues):
        actions = self.actions_per_call[min(self.calls, len(self.actions_per_call) - 1)]
        self.calls += 1
        return Decision(actions, ["stub"], [])

    def defer(self, action):
        pass

    def reject(self, action, error):
        pass

    def summary(self):
        return {"stub": True, "calls": self.calls}


def recovery_args(directory, *, ticks=240, chunks=1, sample_ticks=120):
    (Path(directory) / "oa.bin").write_bytes(b"fake-oa")
    return argparse.Namespace(control_prefix=None, config=None, llm_profile=None,
                              output=Path(directory) / "run.jsonl",
                              oa_bin=Path(directory) / "oa.bin", game_dir=Path(directory),
                              seed=4242, timeout=30, survival=None, map_name=None,
                              expected_map="Canal Crossing", ticks=ticks, chunks=chunks,
                              sample_ticks=sample_ticks, until_game_over=False, pace_ms=0,
                              engine="v1", oa_stderr=None, source=None, mode="record")


class ClockStepRecoveryTests(unittest.IsolatedAsyncioTestCase):
    """OA 0.9.8 short clock steps: bounded recovery, not an aborted match.

    The six fix1-series interruptions (2026-12-28) failed an active match
    with "Clock stopped before the end of the baseline step" although OA
    answered the short step as a partial success (a simulation error or a
    match fault broke the tick grant; the fault is cleared and the match
    keeps running -- runtime.cpp run_granted_ticks/run_one_match_step,
    mcp/actions.cpp).  The run must continue from the fresh observation,
    never re-send applied orders, and stay bounded so a stalled clock is
    diagnosed instead of crawled or fought forever.
    """

    @staticmethod
    def observations(*ticks, paused=False, game_over=False):
        return [dict(observation([unit(1, "ARMCOM", (500, 500))], tick=tick),
                     game={"in_match": True, "game_over": game_over, "outcome": None,
                           "paused": paused, "speed": 10, "unit_limit": 250})
                for tick in ticks]

    async def run_with(self, client, observations, *, policy_factory=None, **kwargs):
        async def fake_observe(_client):
            index = getattr(client, "_observe_calls", 0)
            observation = observations[min(index, len(observations) - 1)]
            client._observe_calls = index + 1
            client.current_tick = observation["tick"]
            return observation

        class FakeOAClient:
            def __init__(self, *_args, **_kwargs):
                pass

            async def __aenter__(self):
                return client

            async def __aexit__(self, *_exc):
                return False

        async def fake_start_skirmish(*_args, **_kwargs):
            return {"map": "Test Map"}

        async def fake_metal_grid(*_args, **_kwargs):
            return dict(map_info())

        import unittest.mock as mock
        directory = kwargs.pop("directory")
        patches = {"observe": fake_observe, "start_skirmish": fake_start_skirmish,
                   "metal_grid": fake_metal_grid,
                   "fingerprint": lambda _path: "datahash",
                   "terrain_from_map": lambda _info: {},
                   "OAClient": lambda *_args, **_kwargs: FakeOAClient()}
        if policy_factory is not None:
            patches["BaselinePolicy"] = policy_factory
        with mock.patch.multiple("autonomind.baseline", **patches):
            await execute(recovery_args(Path(directory), **kwargs), None)
        return [json.loads(line) for line in
                (Path(directory) / "run.jsonl").read_text().splitlines()]

    async def test_partial_step_continues_the_active_match(self):
        # Regression for the six fix1-series interruptions: a short step with
        # real progress (and OA's one-tick counter discrepancy, reported_ran
        # one less) continues the run instead of aborting it.
        with tempfile.TemporaryDirectory() as directory:
            observations = self.observations(0, 54, 174, 240)
            steps = [{"ran": 53, "tick": 54, "events": []},          # partial + discrepancy
                     {"ran": 120, "tick": 174, "events": []},        # full
                     {"ran": 66, "tick": 240, "events": []}]         # full (remaining)
            client = ScriptedOA(observations, steps)
            records = await self.run_with(client, observations, directory=directory)
        kinds = [record["kind"] for record in records]
        self.assertNotIn("run_failed", kinds)
        finished = next(record for record in records if record["kind"] == "run_finished")
        self.assertEqual(finished["data"]["tick"], 240)
        partial = [record for record in records if record["kind"] == "clock_partial"]
        self.assertEqual(len(partial), 1)
        self.assertEqual(partial[0]["data"]["ran"], 54)
        self.assertEqual(partial[0]["data"]["reported_ran"], 53)
        self.assertEqual(partial[0]["data"]["step_ticks"], 120)
        self.assertEqual(partial[0]["data"]["remaining_after"], 186)
        step_results = [record for record in records if record["kind"] == "step_result"]
        self.assertEqual(len(step_results), 3)
        self.assertEqual(step_results[0]["data"], {"tick": 54, "ran": 54, "reported_ran": 53})

    async def test_repeated_partial_steps_keep_the_run_alive(self):
        # Several consecutive short steps with real progress: each is a
        # diagnosable anomaly, none is fatal while the clock keeps moving.
        # Each short answer carries OA's one-tick discrepancy (reported 20,
        # validated 21 ticks), so the budget shrinks by 21 per iteration.
        with tempfile.TemporaryDirectory() as directory:
            observations = self.observations(0, 21, 42, 63, 183, 240)
            steps = [{"ran": 20, "tick": 21, "events": []},
                     {"ran": 20, "tick": 42, "events": []},
                     {"ran": 20, "tick": 63, "events": []},
                     {"ran": 120, "tick": 183, "events": []},
                     {"ran": 57, "tick": 240, "events": []}]
            client = ScriptedOA(observations, steps)
            records = await self.run_with(client, observations, directory=directory,
                                          ticks=240, chunks=1)
        partial = [record for record in records if record["kind"] == "clock_partial"]
        self.assertEqual([record["data"]["partial_streak"] for record in partial], [1, 2, 3])
        self.assertNotIn("run_failed", [record["kind"] for record in records])
        finished = next(record for record in records if record["kind"] == "run_finished")
        self.assertEqual(finished["data"]["tick"], 240)

    async def test_recovery_never_re_sends_accepted_orders(self):
        # The orders of the partial step were applied and journaled; the
        # recovery iteration decides from the fresh observation and must not
        # re-send them (one orders.issue per decide, at distinct ticks).
        move = Action({"units": [1], "kind": "move", "point": [600, 0, 600]}, "stub move")
        stub = StubPolicy([[move]])
        with tempfile.TemporaryDirectory() as directory:
            observations = self.observations(0, 54, 120)
            steps = [{"ran": 53, "tick": 54, "events": []},
                     {"ran": 66, "tick": 120, "events": []}]
            client = ScriptedOA(observations, steps)
            records = await self.run_with(client, observations, directory=directory,
                                          ticks=120, chunks=1, sample_ticks=120,
                                          policy_factory=lambda *a, **k: stub)
        intents = [record for record in records if record["kind"] == "order_intent"]
        results = [record for record in records if record["kind"] == "order_result"]
        self.assertEqual(len(intents), 2)
        self.assertEqual([record["data"]["tick"] for record in intents], [0, 54])
        self.assertEqual(len(results), 2)
        self.assertEqual(len(client.issued), 2)
        self.assertEqual(stub.calls, 2)

    async def test_game_over_inside_a_short_step_keeps_the_outcome(self):
        # A step that ends the match (game_over event on a short answer) is
        # the terminal path: the outcome is recovered from the event buffer,
        # not treated as a clock anomaly and not invented.
        with tempfile.TemporaryDirectory() as directory:
            observations = self.observations(0)
            steps = [{"ran": 53, "tick": 54, "events": ["game_over"]}]
            event_responses = [
                {"oldest": 0, "next": 0, "events": []},
                {"oldest": 1, "next": 1, "events": [
                    {"seq": 1, "event": "match", "change": "ended", "winner": "Core",
                     "results": [{"slot": 0, "outcome": "lost"}]}]},
            ]
            client = ScriptedOA(observations, steps, event_responses)
            records = await self.run_with(client, observations, directory=directory,
                                          ticks=120, chunks=1)
        kinds = [record["kind"] for record in records]
        self.assertIn("match_result", kinds)
        self.assertIn("terminal_event", kinds)
        self.assertNotIn("clock_partial", kinds)
        self.assertNotIn("run_failed", kinds)
        match_result = next(record for record in records if record["kind"] == "match_result")
        self.assertEqual(match_result["data"]["player_outcome"], "lost")
        finished = next(record for record in records if record["kind"] == "run_finished")
        self.assertTrue(finished["data"]["game_over"])
        self.assertEqual(finished["data"]["outcome"], "lost")
        self.assertEqual(finished["data"]["tick"], 54)

    async def test_stalled_clock_is_diagnosed_not_crawled(self):
        # A clock that keeps answering short beyond the bounded streak fails
        # the run with a diagnosis; the last real tick is kept and no outcome
        # is invented (run_failed, no run_finished).
        with tempfile.TemporaryDirectory() as directory:
            ticks = [index * 21 for index in range(CLOCK_MAX_PARTIAL_STREAK + 2)]
            observations = self.observations(*ticks)
            steps = [{"ran": 20, "tick": tick, "events": []} for tick in ticks[1:]]
            client = ScriptedOA(observations, steps)
            with self.assertRaises(MCPError) as caught:
                await self.run_with(client, observations, directory=directory,
                                    ticks=100000, chunks=1, sample_ticks=120)
            self.assertIn("Clock kept stepping short", str(caught.exception))
            records = [json.loads(line) for line in
                       (Path(directory) / "run.jsonl").read_text().splitlines()]
        failed = next(record for record in records if record["kind"] == "run_failed")
        self.assertIn("Clock kept stepping short", failed["data"]["error"])
        self.assertNotIn("run_finished", [record["kind"] for record in records])
        partial = [record for record in records if record["kind"] == "clock_partial"]
        self.assertEqual(len(partial), CLOCK_MAX_PARTIAL_STREAK + 1)
        # The 26th short step is journalled, then the bound fails the run.
        self.assertEqual(partial[-1]["data"]["tick"], ticks[CLOCK_MAX_PARTIAL_STREAK + 1])

    async def test_paused_match_is_resumed_and_the_run_continues(self):
        # OA can hold the clock when a pause lands mid-grant (ClockStop
        # paused): the runner owns the session, resumes once, and continues.
        # Iteration 1: short step (reported 20, validated 21) onto a paused
        # match; iteration 2 finishes the remaining 99 ticks.
        with tempfile.TemporaryDirectory() as directory:
            observations = [self.observations(0)[0],
                            self.observations(21, paused=True)[0],
                            self.observations(21)[0],
                            self.observations(120)[0]]
            steps = [{"ran": 20, "tick": 21, "events": []},
                     {"ran": 99, "tick": 120, "events": []}]
            client = ScriptedOA(observations, steps)
            records = await self.run_with(client, observations, directory=directory,
                                          ticks=120, chunks=1)
        self.assertEqual(client.pause_calls, [{"paused": False}])
        paused = [record for record in records if record["kind"] == "clock_paused"]
        resumed = [record for record in records if record["kind"] == "clock_paused_resume"]
        self.assertEqual(len(paused), 1)
        self.assertEqual(len(resumed), 1)
        self.assertNotIn("run_failed", [record["kind"] for record in records])
        finished = next(record for record in records if record["kind"] == "run_finished")
        self.assertEqual(finished["data"]["tick"], 120)

    async def test_repeated_refusals_fail_with_a_diagnosis(self):
        # OA refusing the step (ran-0 refusal, nothing ran) is retried with a
        # bounded count; a clock that keeps refusing fails with the refusal
        # text, not with a silent abort.
        with tempfile.TemporaryDirectory() as directory:
            observations = self.observations(0, 0, 0, 0, 0)
            steps = [MCPToolError("clock.step: the match is paused")] * 6
            client = ScriptedOA(observations, steps)
            with self.assertRaises(MCPError) as caught:
                await self.run_with(client, observations, directory=directory,
                                    ticks=120, chunks=1)
            self.assertIn("Clock refused the step 4 times in a row", str(caught.exception))
            records = [json.loads(line) for line in
                       (Path(directory) / "run.jsonl").read_text().splitlines()]
        refused = [record for record in records if record["kind"] == "clock_refused"]
        self.assertEqual(len(refused), 4)
        self.assertIn("the match is paused", refused[0]["data"]["error"])
        self.assertNotIn("run_finished", [record["kind"] for record in records])

    async def test_zero_progress_is_diagnosed_and_bounded(self):
        # A ran-0 success without the game-over event is a protocol surprise
        # (OA refuses such a step): bounded retry, then a clear failure.
        with tempfile.TemporaryDirectory() as directory:
            observations = self.observations(0, 0, 0, 0, 0)
            steps = [{"ran": 0, "tick": 0, "events": []}] * 6
            client = ScriptedOA(observations, steps)
            with self.assertRaises(MCPError) as caught:
                await self.run_with(client, observations, directory=directory,
                                    ticks=120, chunks=1)
            self.assertIn("zero progress", str(caught.exception))
            records = [json.loads(line) for line in
                       (Path(directory) / "run.jsonl").read_text().splitlines()]
        zero = [record for record in records if record["kind"] == "clock_zero_progress"]
        self.assertEqual(len(zero), 4)
        self.assertNotIn("run_finished", [record["kind"] for record in records])

    async def test_zero_progress_recovers_when_the_clock_moves_again(self):
        # One ran-0 answer followed by real progress: the run continues and
        # the zero streak resets.
        with tempfile.TemporaryDirectory() as directory:
            observations = self.observations(0, 0, 120)
            steps = [{"ran": 0, "tick": 0, "events": []},
                     {"ran": 120, "tick": 120, "events": []}]
            client = ScriptedOA(observations, steps)
            records = await self.run_with(client, observations, directory=directory,
                                          ticks=120, chunks=1)
        zero = [record for record in records if record["kind"] == "clock_zero_progress"]
        self.assertEqual(len(zero), 1)
        finished = next(record for record in records if record["kind"] == "run_finished")
        self.assertEqual(finished["data"]["tick"], 120)

    async def test_diagnostic_events_are_journalled(self):
        # OA's console/ticker notes (a per-tick simulation error is posted to
        # the match log) are kept as diagnostic_event records.
        with tempfile.TemporaryDirectory() as directory:
            observations = self.observations(0, 120)
            steps = [{"ran": 120, "tick": 120, "events": []}]
            event_responses = [
                {"oldest": 0, "next": 0, "events": []},
                {"oldest": 1, "next": 1, "events": [
                    {"seq": 1, "event": "ticker", "tick": 60,
                     "frame": 0, "text": "Simulation error: match tick 60: test fault"}]},
            ]
            client = ScriptedOA(observations, steps, event_responses)
            records = await self.run_with(client, observations, directory=directory,
                                          ticks=120, chunks=1)
        diagnostics = [record for record in records if record["kind"] == "diagnostic_event"]
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0]["data"]["event"], "ticker")
        self.assertIn("Simulation error", diagnostics[0]["data"]["text"])


def unit(unit_id, unit_type, position, owner=0, build=100):
    return {"id": unit_id, "type": unit_type, "owner": owner,
            "position": [position[0], 0, position[1]], "build": build}


def catalog():
    return {"types": [
        {"type": "ARMCOM", "builds": ["ARMMEX", "ARMSOLAR", "ARMLAB"], "weapons": ["DGUN"], "speed": 1},
        {"type": "ARMMEX", "builds": [], "weapons": [], "speed": 0},
        {"type": "ARMSOLAR", "builds": [], "weapons": [], "speed": 0},
        {"type": "ARMLAB", "builds": ["ARMCK", "ARMPW", "ARMROCK"], "weapons": [], "speed": 0},
        {"type": "ARMCK", "builds": ["ARMMEX", "ARMSOLAR"], "weapons": [], "speed": 1},
        {"type": "ARMPW", "builds": [], "weapons": ["GUN"], "speed": 2},
        {"type": "ARMROCK", "builds": [], "weapons": ["ROCKET"], "speed": 1},
    ]}


def map_info():
    return {"width": 2048, "height": 2048, "cell": 64,
            "metal": [{"x": 6, "z": 6, "amount": 400}, {"x": 6, "z": 12, "amount": 400},
                      {"x": 12, "z": 6, "amount": 400}]}


def water_map_info():
    """2048x2048 map with deep water on the right (cells x >= 20, px >= 1280).

    Sea level 70 with a water floor at 0 (depth 70, past the yard's MinWaterDepth
    of 30) and land at 100, so the water region is deep enough to site a yard on.
    """
    nx = nz = 32
    sea = 70
    heights = [0 if cx >= 20 else 100 for cz in range(nz) for cx in range(nx)]
    return {"width": 2048, "height": 2048, "cell": 64,
            "cells_x": nx, "cells_z": nz, "sea": sea, "heights": heights,
            "metal": [{"x": 6, "z": 6, "amount": 400}]}


def narrow_water_map_info():
    """2048x2048 map with a 2-cell-wide deep channel; too narrow for a shipyard.

    The channel is deep (floor 0, sea 70) but only two cells wide, so no shipyard
    footprint clearance fits and OA would refuse the site.
    """
    nx = nz = 32
    sea = 70
    heights = [0 if cx in (20, 21) else 100 for cz in range(nz) for cx in range(nx)]
    return {"width": 2048, "height": 2048, "cell": 64,
            "cells_x": nx, "cells_z": nz, "sea": sea, "heights": heights,
            "metal": [{"x": 6, "z": 6, "amount": 400}]}


def shallow_water_map_info():
    """2048x2048 map with shallow water (depth 20 < MinWaterDepth 30) on the right.

    OA's building_site refuses a yard whose footprint is not submerged past its
    MinWaterDepth, so despite being water this region cannot host a shipyard.
    """
    nx = nz = 32
    sea = 70
    heights = [50 if cx >= 20 else 100 for cz in range(nz) for cx in range(nx)]
    return {"width": 2048, "height": 2048, "cell": 64,
            "cells_x": nx, "cells_z": nz, "sea": sea, "heights": heights,
            "metal": [{"x": 6, "z": 6, "amount": 400}]}


def aa_catalog():
    """Catalog with an anti-air kbot and enemy air units for AA tests."""
    return {"types": [
        {"type": "ARMCOM", "builds": ["ARMMEX", "ARMSOLAR", "ARMLAB"], "weapons": ["DGUN"], "speed": 1},
        {"type": "ARMMEX", "builds": [], "weapons": [], "speed": 0},
        {"type": "ARMSOLAR", "builds": [], "weapons": [], "speed": 0},
        {"type": "ARMLAB", "builds": ["ARMCK", "ARMPW", "ARMJETH"], "weapons": [], "speed": 0},
        {"type": "ARMCK", "builds": ["ARMMEX", "ARMSOLAR"], "weapons": [], "speed": 1},
        {"type": "ARMPW", "builds": [], "weapons": ["GUN"], "speed": 2},
        {"type": "ARMJETH", "name": "Anti-Air Kbot", "builds": [], "weapons": ["MISSILE"], "speed": 1},
        {"type": "CORVENG", "name": "Fighter", "builds": [], "weapons": ["MISSILE"], "speed": 10},
        {"type": "CORSHAD", "name": "Bomber", "builds": [], "weapons": ["BOMB"], "speed": 8},
    ]}


def naval_catalog():
    """Catalog with a shipyard, warships and an enemy scout ship for naval tests."""
    return {"types": [
        {"type": "ARMCOM", "builds": ["ARMMEX", "ARMSOLAR", "ARMLAB", "ARMSY"], "weapons": ["DGUN"], "speed": 1},
        {"type": "ARMMEX", "builds": [], "weapons": [], "speed": 0},
        {"type": "ARMSOLAR", "builds": [], "weapons": [], "speed": 0},
        {"type": "ARMLAB", "builds": ["ARMCK", "ARMPW", "ARMROCK"], "weapons": [], "speed": 0},
        {"type": "ARMCK", "builds": ["ARMMEX", "ARMSOLAR"], "weapons": [], "speed": 1},
        {"type": "ARMPW", "builds": [], "weapons": ["GUN"], "speed": 2},
        {"type": "ARMROCK", "builds": [], "weapons": ["ROCKET"], "speed": 1},
        {"type": "ARMSY", "name": "Produces Ships", "builds": ["ARMCS", "ARMROY", "ARMSUB", "ARMTSHIP"], "weapons": [], "speed": 0},
        {"type": "ARMROY", "name": "Destroyer", "builds": [], "weapons": ["TORPEDO"], "speed": 3, "sonar": 305},
        {"type": "ARMSUB", "name": "Submarine", "builds": [], "weapons": ["TORPEDO"], "speed": 2, "sonar": 405},
        # OA lists the record-0 NOWEAPON placeholder in the weapons of unarmed
        # hulls, so a construction ship and a transport carry ["NOWEAPON"], not [].
        {"type": "ARMCS", "name": "Construction Ship", "builds": [], "weapons": ["NOWEAPON"], "speed": 2},
        {"type": "ARMTSHIP", "name": "Transport Ship", "builds": [], "weapons": ["NOWEAPON"], "speed": 2},
        {"type": "CORSY", "name": "Produces Ships", "builds": ["CORPT"], "weapons": [], "speed": 0},
        {"type": "CORPT", "name": "Scout Ship", "builds": [], "weapons": ["LASER"], "speed": 4},
    ]}


def observation(units, tick=0, radar=None):
    return {"tick": tick, "player": 0, "units": units,
            "game": {"in_match": True, "game_over": False, "outcome": None},
            "economy": {}, "radar_contacts": radar or [],
            "sight": {"layer": "sight", "player": 0, "cell": 32, "w": 1, "h": 1, "rle": [[1, 1]]}}


def build_order(unit_type, point):
    return {"kind": "MobileBuild", "build": unit_type, "point": [point[0], 0, point[1]],
            "parameter_2": 1, "build_started": False}


def factory_order(unit_type, count=1):
    return {"kind": "BuildingBuild", "build": unit_type, "parameter_2": count}


class PolicyTests(unittest.TestCase):
    def policy(self, config=None):
        return BaselinePolicy(catalog(), map_info(), config)

    def test_metal_grid_cells_are_converted_to_world_coordinates(self):
        data = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 4, "z": 6, "amount": 10}]}
        policy = BaselinePolicy(catalog(), data)
        policy.decide(observation([unit(1, "ARMCOM", (100, 100))]), {})
        self.assertEqual(policy.metal, [(288, 416)])

    def test_site_slope_proxy_revision_gating(self):
        # build-002 regression: a solar was sited beside a 43-unit step; OA's
        # building-site test refuses the steep plot and the order fails
        # (missing_build_order). The revision-3 proxy keeps the largest
        # neighbouring step within +/-1 cell at or below builder_max_climb, so
        # the site is refused. Revision 2 keeps the old behaviour so journals
        # recorded with it replay unchanged.
        nx = nz = 16
        heights = [50] * (nx * nz)
        heights[7 * nx + 8] = 93  # 43-unit step at cell (8,7), beside (8,6)
        data = {"width": nx * 64, "height": nz * 64, "cell": 64, "cells_x": nx,
                "cells_z": nz, "sea": 0, "heights": heights, "metal": []}
        point = (8 * 64 + 32, 6 * 64 + 32)  # cell (8,6), next to the step
        builder = unit(1, "ARMCOM", (100, 100))
        for revision, expected in ((2, True), (3, False)):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                policy.base = (100, 100)
                self.assertEqual(policy._point_ok(point, builder, [builder], []), expected)

    def test_site_slope_proxy_accepts_cliff_outside_neighbourhood(self):
        # The proxy must not repeat the wide-window mistake: a point whose own
        # +/-1 neighbourhood is flat stays acceptable even when a steep cliff
        # sits a couple of cells away (mirrors the reachability cliff test).
        nx = nz = 8
        heights = [50] * (nx * nz)
        for cz in range(nz):
            heights[cz * nx + 4] = 90  # cliff at cell x=4
        data = {"width": nx * 16, "height": nz * 16, "cell": 16, "cells_x": nx,
                "cells_z": nz, "sea": 0, "heights": heights, "metal": []}
        policy = BaselinePolicy(catalog(), data, siting_revision=3)
        # cell (1,1): neighbourhood is cells 0..2, the cliff at x=4 is outside.
        self.assertTrue(policy._site_slope_ok((16, 16)))
        # cell (3,1) touches the cliff (x=4): step 40 -> refused.
        self.assertFalse(policy._site_slope_ok((3 * 16 + 8, 16)))

    def test_factory_site_avoids_existing_building(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        policy._ensure_roles([commander])
        from autonomind.policy import BuildTask
        task = BuildTask("factory", "factory", "ARMLAB", 0)
        occupied = unit(10, "ARMSOLAR", (250, 100))
        point = policy._choose_point(task, commander, [commander, occupied])
        self.assertIsNotNone(point)
        self.assertGreater(policy._distance(point, (250, 100)), 160 ** 2)

    def test_build_sequence_and_progress(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {})
        self.assertEqual(len(first.actions), 1)
        action = first.actions[0]
        self.assertEqual(action.arguments["type"], "ARMMEX")
        self.assertEqual(action.arguments["point"], [416, 416])
        self.assertEqual(first.tasks[0]["status"], "assigned")

        queues = {1: {"primary": [build_order("ARMMEX", (416, 416))], "secondary": []}}
        waiting = policy.decide(observation([commander], 30), queues)
        self.assertFalse(waiting.actions)
        incomplete = unit(2, "ARMMEX", (416, 416), build=40)
        progress = policy.decide(observation([commander, incomplete], 60), queues)
        self.assertEqual(progress.tasks[0]["progress"], 40)

        complete = unit(2, "ARMMEX", (416, 416))
        second = policy.decide(observation([commander, complete], 90), {})
        self.assertIn("completed ARMMEX", " ".join(second.notes))
        solar = next(action for action in second.actions if action.task_id is not None)
        self.assertEqual(solar.arguments["type"], "ARMSOLAR")

        solar_unit = unit(3, "ARMSOLAR", tuple(solar.arguments["point"]))
        third = policy.decide(observation([commander, complete, solar_unit], 120), {})
        factory = next(action for action in third.actions if action.task_id is not None)
        self.assertEqual(factory.arguments["type"], "ARMLAB")

    def test_builder_loss_returns_task_to_an_idle_builder(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {})
        point = tuple(first.actions[0].arguments["point"])
        builder = unit(3, "ARMCK", (120, 100))
        second = policy.decide(observation([commander, builder], 30), {1: {"primary": [build_order("ARMMEX", point)]}})
        energy = next(action for action in second.actions if action.arguments.get("type") == "ARMSOLAR")
        self.assertEqual(energy.arguments["units"], [3])

        mex = unit(2, "ARMMEX", point)
        recovered = policy.decide(observation([commander, mex], 60), {})
        replacement = next(action for action in recovered.actions if action.arguments.get("type") == "ARMSOLAR")
        self.assertEqual(replacement.arguments["units"], [1])
        self.assertIn("builder lost", " ".join(recovered.notes))

    def test_known_placement_refusal_uses_another_metal_site(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {}).actions[0]
        original = first.arguments["point"]
        policy.reject(first, "known placement refusal")
        second = policy.decide(observation([commander], 30), {}).actions[0]
        self.assertNotEqual(second.arguments["point"], original)
        self.assertEqual(second.task_id, first.task_id)
        self.assertIn(tuple(original), policy.blocked_points)

    def test_stalled_construction_moves_to_another_site(self):
        policy = self.policy({"build_stall_ticks": 30})
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {}).actions[0]
        original = tuple(first.arguments["point"])
        queues = {1: {"primary": [build_order("ARMMEX", original)]}}
        second = policy.decide(observation([commander], 31), queues).actions[0]
        self.assertNotEqual(tuple(second.arguments["point"]), original)
        self.assertEqual(policy.tasks[first.task_id].last_error, "no_progress")
        self.assertIn(original, policy.blocked_points)

    def test_builder_walking_to_a_distant_site_is_not_marked_no_progress(self):
        # Regression for the 07eff9f0 defect: a builder assigned to a far site
        # was failed as no_progress while it was still walking there, because
        # the stall timer only refreshed on construction progress at the site.
        policy = self.policy({"build_stall_ticks": 60})
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {}).actions[0]
        point = tuple(first.arguments["point"])
        queues = {1: {"primary": [build_order("ARMMEX", point)]}}
        start = (100, 100)

        def toward(fraction):
            return (round(start[0] + (point[0] - start[0]) * fraction),
                    round(start[1] + (point[1] - start[1]) * fraction))

        # The builder closes on the site step by step; every step beats the
        # previous best distance, so the stall timer keeps refreshing and the
        # long walk is not failed as no_progress.
        for tick, fraction in ((20, 0.25), (40, 0.5), (60, 0.75), (80, 0.9)):
            policy.decide(observation([unit(1, "ARMCOM", toward(fraction))], tick), queues)
            task = policy.tasks[first.task_id]
            self.assertIsNone(task.last_error, f"unexpected stall at tick {tick}")
            self.assertEqual(task.status, "assigned")
        # Once the builder stops making headway it is stalled again, as before.
        policy.decide(observation([unit(1, "ARMCOM", toward(0.9))], 150), queues)
        self.assertEqual(policy.tasks[first.task_id].last_error, "no_progress")

    def test_builder_jittering_in_place_is_marked_no_progress(self):
        # A builder that oscillates around its start never closes on the site,
        # so the stall timer must still fire even though the unit keeps moving.
        policy = self.policy({"build_stall_ticks": 60})
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {}).actions[0]
        point = tuple(first.arguments["point"])
        queues = {1: {"primary": [build_order("ARMMEX", point)]}}
        stalled = False
        tick = 10
        for step in range(40):
            position = (100 + (step % 2) * 4, 100)
            policy.decide(observation([unit(1, "ARMCOM", position)], tick), queues)
            if policy.tasks[first.task_id].last_error == "no_progress":
                stalled = True
                break
            tick += 10
        self.assertTrue(stalled, "jittering builder was never marked no_progress")

    def test_builder_detour_around_an_obstacle_is_not_marked_no_progress(self):
        # A legitimate detour -- the builder steps away from the site to go
        # around an obstacle -- must not be failed as no_progress as long as it
        # closes on the site again within the stall window.
        policy = self.policy({"build_stall_ticks": 60})
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {}).actions[0]
        point = tuple(first.arguments["point"])
        queues = {1: {"primary": [build_order("ARMMEX", point)]}}
        start = (100, 100)

        def toward(fraction):
            return (round(start[0] + (point[0] - start[0]) * fraction),
                    round(start[1] + (point[1] - start[1]) * fraction))

        # Close on the site, step back to dodge an obstacle, then close again
        # beyond the previous best; the stall timer must survive the detour.
        for tick, fraction in ((20, 0.4), (40, 0.6), (60, 0.45), (80, 0.8)):
            policy.decide(observation([unit(1, "ARMCOM", toward(fraction))], tick), queues)
            task = policy.tasks[first.task_id]
            self.assertIsNone(task.last_error, f"unexpected stall at tick {tick}")
            self.assertEqual(task.status, "assigned")

    def test_builder_prolonged_detour_is_not_marked_no_progress(self):
        # A real route that temporarily moves away from the site (going around
        # an obstacle) must not be failed as no_progress even when the detour
        # lasts longer than build_stall_ticks: the builder keeps reaching new
        # ground, which counts as headway. Only a builder that revisits ground
        # it has already covered without closing on the site is stalled.
        policy = self.policy({"build_stall_ticks": 60})
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {}).actions[0]
        point = tuple(first.arguments["point"])
        queues = {1: {"primary": [build_order("ARMMEX", point)]}}
        start = (100, 100)

        def toward(fraction):
            return (round(start[0] + (point[0] - start[0]) * fraction),
                    round(start[1] + (point[1] - start[1]) * fraction))

        # Walk away from the site for six reconciles -- well past the 60-tick
        # stall window -- each step new ground and farther from the site, then
        # turn back toward it.
        path = [(100 - 15 * i, 100 - 15 * i) for i in range(1, 7)]
        path += [toward(0.3), toward(0.5)]
        tick = 20
        for position in path:
            policy.decide(observation([unit(1, "ARMCOM", position)], tick), queues)
            task = policy.tasks[first.task_id]
            self.assertIsNone(task.last_error, f"unexpected stall at tick {tick} pos {position}")
            self.assertEqual(task.status, "assigned")
            tick += 20

    def test_builder_drift_without_substantial_progress_fails_on_total_ticks(self):
        # The builder keeps nudge-closer (a pixel per sighting) so the stall
        # timer never runs out, but it never really closes on the site. The
        # build_total_ticks backstop must still fail it -- this is the guard
        # against 1px drift (and long cycles) pinning the build slot forever.
        policy = self.policy({"build_stall_ticks": 60, "build_total_ticks": 300})
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {}).actions[0]
        point = tuple(first.arguments["point"])
        queues = {1: {"primary": [build_order("ARMMEX", point)]}}
        stalled_at = None
        step = 0
        tick = 10
        while stalled_at is None and tick <= 600:
            step += 1
            policy.decide(observation([unit(1, "ARMCOM", (100 + step, 100))], tick), queues)
            task = policy.tasks[first.task_id]
            if task.last_error == "no_progress":
                stalled_at = tick
            tick += 10
        self.assertIsNotNone(stalled_at, "backstop never fired on drift without substantial progress")
        self.assertGreater(stalled_at, 300)  # the total-time cap, not an early stall

    def test_builder_long_cycle_beyond_seen_window_fails_on_total_ticks(self):
        # A cycle longer than the seen window keeps finding "new" ground after
        # old positions are evicted, so revisit detection cannot fail it. Shrink
        # the window so a 4-spot loop outgrows it; the build_total_ticks
        # backstop must still catch it (the loop never closes on the site).
        from autonomind import policy as policy_module
        old_limit = policy_module._BUILDER_SEEN_LIMIT
        policy_module._BUILDER_SEEN_LIMIT = 3
        try:
            policy = self.policy({"build_stall_ticks": 60, "build_total_ticks": 200})
            commander = unit(1, "ARMCOM", (100, 100))
            first = policy.decide(observation([commander]), {}).actions[0]
            point = tuple(first.arguments["point"])
            queues = {1: {"primary": [build_order("ARMMEX", point)]}}
            loop = [(100, 100), (120, 100), (120, 120), (100, 120)]
            stalled_at = None
            tick = 10
            index = 0
            while stalled_at is None and tick <= 500:
                policy.decide(observation([unit(1, "ARMCOM", loop[index % 4])], tick), queues)
                task = policy.tasks[first.task_id]
                if task.last_error == "no_progress":
                    stalled_at = tick
                index += 1
                tick += 10
            self.assertIsNotNone(stalled_at, "backstop never fired on a cycle beyond the seen window")
            self.assertGreater(stalled_at, 200)
        finally:
            policy_module._BUILDER_SEEN_LIMIT = old_limit

    def test_long_build_with_real_progress_is_not_failed(self):
        # The builder has reached the site and is raising the structure, so its
        # distance to the site stops improving, but readiness keeps climbing. A
        # build that outlasts build_total_ticks must not be failed as
        # no_progress -- rising readiness is real progress and must reset the
        # backstop clock, otherwise a slow structure is wrongly abandoned.
        policy = self.policy({"build_stall_ticks": 600, "build_total_ticks": 100})
        commander = unit(1, "ARMCOM", (100, 100))
        first = policy.decide(observation([commander]), {}).actions[0]
        point = tuple(first.arguments["point"])
        queues = {1: {"primary": [build_order("ARMMEX", point)]}}
        stalled_at = None
        done_at = None
        tick = 10
        progress = 0
        while tick <= 1000 and stalled_at is None and done_at is None:
            structure = unit(2, "ARMMEX", point, build=progress)
            policy.decide(observation([unit(1, "ARMCOM", point), structure], tick), queues)
            task = policy.tasks[first.task_id]
            if task.last_error == "no_progress":
                stalled_at = tick
            if task.status == "done":
                done_at = tick
            if progress >= 100:
                break
            progress = min(100, progress + 5)
            tick += 10
        self.assertIsNone(stalled_at, "long build with real progress was failed as no_progress")
        self.assertIsNotNone(done_at, "build never completed despite steady progress")

    def test_factory_produces_builder_then_combat_without_duplicates(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        factory = unit(2, "ARMLAB", (300, 300))
        decision = policy.decide(observation([commander, factory]), {})
        production = next(action for action in decision.actions if action.arguments["kind"] == "factory")
        self.assertEqual(production.arguments["type"], "ARMCK")

        queues = {2: {"primary": [factory_order("ARMCK")]}}
        decision = policy.decide(observation([commander, factory], 30), queues)
        production = [action for action in decision.actions if action.arguments["kind"] == "factory"]
        self.assertFalse([action for action in production if action.arguments["type"] == "ARMCK"])
        builder = unit(3, "ARMCK", (320, 300))
        decision = policy.decide(observation([commander, factory, builder], 60), {})
        production = next(action for action in decision.actions if action.arguments["kind"] == "factory")
        self.assertIn(production.arguments["type"], ("ARMPW", "ARMROCK"))
        queues = {2: {"primary": [factory_order(production.arguments["type"], 3)]}}
        decision = policy.decide(observation([commander, factory, builder], 90), queues)
        self.assertFalse([action for action in decision.actions if action.arguments["kind"] == "factory"])

    def test_scout_and_attack_use_only_current_player_view(self):
        policy = self.policy()
        own = [unit(1, "ARMCOM", (100, 100))]
        own.extend(unit(index + 2, "ARMPW", (300 + index * 20, 300)) for index in range(4))
        quiet = policy.decide(observation(own), {})
        scout = next(action for action in quiet.actions if action.reason.startswith("scout"))
        self.assertEqual(scout.arguments["kind"], "move")
        self.assertFalse([action for action in quiet.actions if action.arguments["kind"] == "attack"])

        radar = [{"x": 1200, "z": 1300}]
        attack = policy.decide(observation(own, 30, radar), {2: {"primary": [{"kind": "Move_Ground", "point": [400, 0, 400]}]}})
        ground = [action for action in attack.actions if action.arguments["kind"] == "attack"]
        self.assertEqual(len(ground), 3)
        self.assertTrue(all(action.arguments["point"] == [1200, 1300] for action in ground))
        self.assertTrue(all("target" not in action.arguments for action in ground))

        visible = unit(50, "CORCOM", (1400, 1400), owner=1)
        seen = policy.decide(observation(own + [visible], 60), {})
        targeted = [action for action in seen.actions if action.arguments["kind"] == "attack"]
        self.assertEqual(len(targeted), 3)
        self.assertTrue(all(action.arguments["target"] == 50 for action in targeted))

    def test_commander_threat_prevents_conflicting_orders(self):
        policy = self.policy()
        own = [unit(1, "ARMCOM", (500, 500))]
        own.extend(unit(index + 2, "ARMPW", (550 + index * 20, 500)) for index in range(2))
        enemy = unit(50, "CORAK", (650, 500), owner=1)
        decision = policy.decide(observation(own + [enemy]), {})
        self.assertTrue(any(action.reason == "commander evades visible threat" for action in decision.actions))
        for unit_id in (1, 2, 3):
            actions = [action for action in decision.actions if unit_id in action.units]
            self.assertLessEqual(len(actions), 1)

    def test_invalid_catalog_and_settings_fail_closed(self):
        broken = catalog()
        broken["types"][0]["builds"].remove("ARMMEX")
        policy = BaselinePolicy(broken, map_info())
        with self.assertRaises(BaselineError):
            policy.decide(observation([unit(1, "ARMCOM", (100, 100))]), {})
        with self.assertRaises(BaselineError):
            self.policy({"unknown": 1})

    def test_two_policies_make_identical_decisions(self):
        states = [(observation([unit(1, "ARMCOM", (100, 100))]), {}),
                  (observation([unit(1, "ARMCOM", (100, 100)), unit(2, "ARMMEX", (416, 416))], 30), {})]
        decisions = []
        for _ in range(2):
            policy = self.policy()
            decisions.append([[action.arguments for action in policy.decide(state, queues).actions]
                              for state, queues in states])
        self.assertEqual(decisions[0], decisions[1])


    def test_non_metal_sites_avoid_deposits(self):
        data = {"width": 2048, "height": 2048, "cell": 16,
                "metal": [{"x": x, "z": z, "amount": 20} for x, z in ((0, 0), (1, 1), (2, 2))]
                       + [{"x": 15, "z": 6, "amount": 222}, {"x": 21, "z": 18, "amount": 222}]}
        policy = BaselinePolicy(catalog(), data)
        commander = unit(1, "ARMCOM", (100, 100))
        policy._ensure_roles([commander])
        from autonomind.policy import BuildTask
        task = BuildTask("factory", "factory", "ARMLAB", 0)
        # offsets (150, 0) -> (250, 100) and (250, 200) -> (350, 300) sit on deposits
        self.assertEqual(policy._choose_point(task, commander, [commander]), (100, 260))

    def test_uniform_map_keeps_fixed_offsets(self):
        data = {"width": 2048, "height": 2048, "cell": 16,
                "metal": [{"x": x, "z": z, "amount": 20} for x in range(3) for z in range(3)]}
        policy = BaselinePolicy(catalog(), data)
        commander = unit(1, "ARMCOM", (100, 100))
        policy._ensure_roles([commander])
        from autonomind.policy import BuildTask
        task = BuildTask("factory", "factory", "ARMLAB", 0)
        self.assertEqual(policy._choose_point(task, commander, [commander]), (250, 100))

    def test_constructor_preferred_over_commander_for_builds(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        decision = policy.decide(observation([commander, constructor]), {})
        metal = next(action for action in decision.actions if action.arguments.get("type") == "ARMMEX")
        self.assertEqual(metal.arguments["units"], [3])

    def test_commander_waits_for_constructor_when_only_distant_metal(self):
        data = {"width": 4096, "height": 4096, "cell": 64,
                "metal": [{"x": 30, "z": 30, "amount": 400}]}
        policy = BaselinePolicy(catalog(), data)
        commander = unit(1, "ARMCOM", (100, 100))
        policy.decide(observation([commander]), {})
        task = policy.tasks["build-001"]
        self.assertEqual(task.status, "pending")
        self.assertIsNone(task.builder_id)

    def test_distant_metal_goes_to_constructor_not_commander(self):
        data = {"width": 4096, "height": 4096, "cell": 64,
                "metal": [{"x": 30, "z": 30, "amount": 400}]}
        policy = BaselinePolicy(catalog(), data)
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        decision = policy.decide(observation([commander, constructor]), {})
        metal = next(action for action in decision.actions if action.arguments.get("type") == "ARMMEX")
        self.assertEqual(metal.arguments["units"], [3])
        self.assertEqual(metal.arguments["point"], [1952, 1952])

    def test_commander_builds_metal_within_build_range(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        decision = policy.decide(observation([commander]), {})
        metal = next(action for action in decision.actions if action.arguments.get("type") == "ARMMEX")
        self.assertEqual(metal.arguments["units"], [1])
        self.assertEqual(metal.arguments["point"], [416, 416])

    def test_metal_task_fails_when_map_has_no_metal(self):
        data = {"width": 2048, "height": 2048, "cell": 64, "metal": []}
        policy = BaselinePolicy(catalog(), data)
        commander = unit(1, "ARMCOM", (100, 100))
        policy.decide(observation([commander]), {})
        task = policy.tasks["build-001"]
        self.assertEqual(task.status, "failed")
        self.assertEqual(task.last_error, "no_available_site")


class ReactiveEconomyTests(unittest.TestCase):
    def policy(self, config=None):
        return BaselinePolicy(catalog(), map_info(), config)

    def economy_observation(self, units, energy, metal, tick=100):
        observed = observation(units, tick)
        observed["economy"] = {"energy": energy, "metal": metal}
        return observed

    def stocked(self):
        # The whole build sequence completed: three extractors, three collectors, one lab.
        return [unit(1, "ARMCOM", (100, 100)),
                unit(2, "ARMMEX", (1500, 1500)), unit(3, "ARMMEX", (1500, 1600)),
                unit(4, "ARMMEX", (1600, 1500)),
                unit(5, "ARMSOLAR", (1700, 1500)), unit(6, "ARMSOLAR", (1700, 1600)),
                unit(7, "ARMSOLAR", (1800, 1500)), unit(8, "ARMLAB", (1500, 1700))]

    def test_energy_crisis_adds_emergency_solar(self):
        policy = self.policy()
        observed = self.economy_observation(
            self.stocked(),
            {"amount": 90, "storage": 1000, "income": 60, "expense": 95},
            {"amount": 500, "storage": 1000, "income": 5, "expense": 2})
        decision = policy.decide(observed, {})
        solar = [action for action in decision.actions if action.arguments.get("type") == "ARMSOLAR"]
        self.assertEqual(len(solar), 1)
        self.assertEqual(policy.tasks[solar[0].task_id].role, "energy")

    def test_healthy_economy_queues_no_extra_solar(self):
        policy = self.policy()
        observed = self.economy_observation(
            self.stocked(),
            {"amount": 900, "storage": 1000, "income": 100, "expense": 10},
            {"amount": 900, "storage": 1000, "income": 5, "expense": 2})
        decision = policy.decide(observed, {})
        self.assertFalse([action for action in decision.actions
                          if action.arguments.get("type") == "ARMSOLAR"])

    def synth_policy(self):
        data = catalog()
        data["types"][0]["builds"].append("ARMMAKR")
        return BaselinePolicy(data, map_info())

    def occupied_metal(self):
        return [unit(1, "ARMCOM", (100, 100)),
                unit(2, "ARMMEX", (416, 416)), unit(3, "ARMMEX", (416, 800)),
                unit(4, "ARMMEX", (800, 416))]

    def test_synth_trades_slack_energy_for_metal_when_deposits_run_out(self):
        policy = self.synth_policy()
        observed = self.economy_observation(
            self.occupied_metal(),
            {"amount": 900, "storage": 1000, "income": 100, "expense": 20},
            {"amount": 200, "storage": 1000, "income": 5, "expense": 3})
        decision = policy.decide(observed, {})
        synth = [task for task in decision.tasks if task["role"] == "synth"]
        self.assertEqual(len(synth), 1)
        self.assertEqual(synth[0]["type"], "ARMMAKR")
        self.assertEqual(synth[0]["status"], "pending")

    def test_no_synth_without_energy_slack(self):
        policy = self.synth_policy()
        observed = self.economy_observation(
            self.occupied_metal(),
            {"amount": 900, "storage": 1000, "income": 50, "expense": 20},
            {"amount": 200, "storage": 1000, "income": 5, "expense": 3})
        decision = policy.decide(observed, {})
        self.assertFalse([task for task in decision.tasks if task["role"] == "synth"])

    def test_synth_waits_while_a_metal_site_is_free(self):
        policy = self.synth_policy()
        own = [unit(1, "ARMCOM", (100, 100))]
        observed = self.economy_observation(
            own,
            {"amount": 900, "storage": 1000, "income": 100, "expense": 20},
            {"amount": 200, "storage": 1000, "income": 5, "expense": 3})
        decision = policy.decide(observed, {})
        self.assertFalse([task for task in decision.tasks if task["role"] == "synth"])

    def test_synth_falls_back_when_only_metal_site_unreachable(self):
        # The single deposit sits in deep water (cells x >= 20), out of a
        # builder's reach. With the reachability filter the metal pool is empty,
        # so the reactive economy must fall back to the synthesizer (energy is
        # in surplus) instead of looping no_progress on the unreachable site.
        nx = nz = 32
        sea = 70
        heights = [0 if cx >= 20 else 100 for cz in range(nz) for cx in range(nx)]
        catalog_data = catalog()
        catalog_data["types"][0]["builds"].append("ARMMAKR")
        map_data = {"width": 2048, "height": 2048, "cell": 64,
                    "cells_x": nx, "cells_z": nz, "sea": sea, "heights": heights,
                    "metal": [{"x": 22, "z": 1, "amount": 400}]}
        policy = BaselinePolicy(catalog_data, map_data)
        commander = unit(1, "ARMCOM", (100, 100))
        observed = self.economy_observation(
            [commander],
            {"amount": 900, "storage": 1000, "income": 100, "expense": 20},
            {"amount": 200, "storage": 1000, "income": 5, "expense": 3})
        decision = policy.decide(observed, {})
        synth = [task for task in decision.tasks if task["role"] == "synth"]
        self.assertEqual(len(synth), 1)
        self.assertEqual(synth[0]["type"], "ARMMAKR")

    def test_visible_enemy_near_metal_site_is_skipped(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        enemy = unit(50, "CORMEX", (480, 416), owner=1)
        decision = policy.decide(observation([commander, constructor, enemy]), {})
        metal = next(action for action in decision.actions if action.arguments.get("type") == "ARMMEX")
        self.assertEqual(metal.arguments["units"], [3])
        self.assertEqual(metal.arguments["point"], [800, 416])

    def test_fully_contested_metal_keeps_task_pending(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        enemies = [unit(50, "CORMEX", (480, 416), owner=1),
                   unit(51, "CORMEX", (416, 872), owner=1),
                   unit(52, "CORMEX", (872, 416), owner=1)]
        decision = policy.decide(observation([commander] + enemies), {})
        task = policy.tasks["build-001"]
        self.assertEqual(task.status, "pending")
        self.assertFalse([action for action in decision.actions
                          if action.arguments.get("kind") == "build"])

    def test_far_metal_without_constructors_does_not_block_development(self):
        # Every deposit is beyond the commander's build range and there is no
        # constructor yet. The stranded metal task must release the single
        # build slot, or energy/factory -- and with them the factory that would
        # finally produce a constructor -- would never be built.
        data = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 20, "z": 20, "amount": 400}, {"x": 24, "z": 24, "amount": 400},
                          {"x": 28, "z": 20, "amount": 400}]}
        policy = BaselinePolicy(catalog(), data)
        commander = unit(1, "ARMCOM", (100, 100))
        roles = set()
        for tick in range(0, 600, 100):
            decision = policy.decide(observation([commander], tick), {})
            roles.update(task["role"] for task in decision.tasks)
        self.assertIn("energy", roles)

    def test_survival_defense_far_metal_does_not_block_development(self):
        # The survival executor keeps its own build plan, so the stranded-metal
        # fix must hold here too or defense dead-locks the same way. Defense
        # needs the light laser tower in the commander's build list.
        data = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 20, "z": 20, "amount": 400}, {"x": 24, "z": 24, "amount": 400},
                          {"x": 28, "z": 20, "amount": 400}]}
        types = [{"type": "ARMLLT", "builds": [], "weapons": ["LASER"], "speed": 0}]
        for record in catalog()["types"]:
            if record["type"] == "ARMCOM":
                record = dict(record, builds=record["builds"] + ["ARMLLT"])
            types.append(record)
        policy = SurvivalPolicy({"types": types}, data, "defense")
        commander = unit(1, "ARMCOM", (100, 100))
        roles = set()
        for tick in range(0, 600, 100):
            decision = policy.decide(observation([commander], tick), {})
            roles.update(task["role"] for task in decision.tasks)
        self.assertIn("energy", roles)

    def test_survival_offense_far_metal_does_not_block_development(self):
        # Offense uses the same build-plan shape; the fix must apply there too.
        data = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 20, "z": 20, "amount": 400}, {"x": 24, "z": 24, "amount": 400},
                          {"x": 28, "z": 20, "amount": 400}]}
        policy = SurvivalPolicy(catalog(), data, "offense")
        commander = unit(1, "ARMCOM", (100, 100))
        roles = set()
        for tick in range(0, 600, 100):
            decision = policy.decide(observation([commander], tick), {})
            roles.update(task["role"] for task in decision.tasks)
        self.assertIn("energy", roles)

    def test_unfinished_constructor_does_not_block_slot_release(self):
        # A constructor still under construction (build < 100) cannot build the
        # distant deposit yet, so it must not pin the build slot either; a
        # destroyed constructor is simply absent from the observation (the
        # no-constructor case above). Either way energy/factory must proceed.
        data = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 20, "z": 20, "amount": 400}, {"x": 24, "z": 24, "amount": 400}]}
        policy = BaselinePolicy(catalog(), data)
        commander = unit(1, "ARMCOM", (100, 100))
        unfinished = unit(2, "ARMCK", (110, 100), build=50)
        roles = set()
        for tick in range(0, 600, 100):
            decision = policy.decide(observation([commander, unfinished], tick), {})
            roles.update(task["role"] for task in decision.tasks)
        self.assertIn("energy", roles)

    def test_build_point_avoids_static_feature(self):
        data = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 20, "z": 20, "amount": 400}],
                "features": [{"name": "Tree4", "x": 200, "z": 60, "footprint_x": 4, "footprint_z": 4}]}
        policy = BaselinePolicy(catalog(), data, {"commander_build_range": 2048})
        commander = unit(1, "ARMCOM", (100, 100))
        policy.decide(observation([commander]), {})
        site = policy.metal[0]
        queues = {1: {"primary": [build_order("ARMMEX", site)], "secondary": []}}
        decision = policy.decide(observation([commander, unit(2, "ARMMEX", site)], 30), queues)
        solar = next(action for action in decision.actions if action.arguments.get("type") == "ARMSOLAR")
        # The tree occupies (200..264, 60..124); clearance 32 rejects the (250,100)
        # offset, so the next free offset (350,300) is used.
        self.assertEqual(solar.arguments["point"], [350, 300])

    def test_metal_point_skips_unreachable_water_site(self):
        # Deep water fills the right side (cells x >= 20). The water deposit at
        # cell (22,1) -> (1440,96) is nearer the base than the land deposit at
        # cell (1,29) -> (96,1888), but no builder can walk across the water,
        # so the extractor must site on the land deposit instead of looping
        # no_progress on an unreachable point forever.
        nx = nz = 32
        sea = 70
        heights = [0 if cx >= 20 else 100 for cz in range(nz) for cx in range(nx)]
        data = {"width": 2048, "height": 2048, "cell": 64,
                "cells_x": nx, "cells_z": nz, "sea": sea, "heights": heights,
                "metal": [{"x": 22, "z": 1, "amount": 400}, {"x": 1, "z": 29, "amount": 400}]}
        policy = BaselinePolicy(catalog(), data)
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        decision = policy.decide(observation([commander, constructor]), {})
        metal = next(action for action in decision.actions if action.arguments.get("type") == "ARMMEX")
        self.assertEqual(metal.arguments["units"], [3])
        self.assertEqual(metal.arguments["point"], [96, 1888])


class IdleBuilderTests(unittest.TestCase):
    def policy(self, feature=None):
        data = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 6, "z": 6, "amount": 400}, {"x": 6, "z": 12, "amount": 400},
                          {"x": 12, "z": 6, "amount": 400}]}
        if feature is not None:
            data["features"] = [feature]
        return BaselinePolicy(catalog(), data)

    def idle_own(self):
        # The whole build sequence is complete; the commander and one K-bot have no tasks.
        return [unit(1, "ARMCOM", (100, 100)),
                unit(2, "ARMMEX", (1500, 1500)), unit(3, "ARMMEX", (1500, 1600)),
                unit(4, "ARMMEX", (1600, 1500)),
                unit(5, "ARMSOLAR", (1700, 1500)), unit(6, "ARMSOLAR", (1700, 1600)),
                unit(7, "ARMSOLAR", (1800, 1500)), unit(8, "ARMLAB", (1500, 1700)),
                unit(9, "ARMCK", (600, 600))]

    def test_idle_builder_repairs_damaged_unit(self):
        policy = self.policy()
        own = self.idle_own()
        pw = unit(10, "ARMPW", (700, 700))
        pw["health"] = 250
        own.append(pw)
        policy.decide(observation(own, 0), {})
        pw["health"] = 200
        decision = policy.decide(observation(own, 30), {})
        repairs = [action for action in decision.actions if action.arguments.get("kind") == "repair"]
        self.assertEqual(len(repairs), 1)
        self.assertEqual(repairs[0].arguments["target"], 10)
        self.assertEqual(repairs[0].arguments["units"], [1])

    def test_idle_builder_reclaims_nearest_feature(self):
        tree = {"name": "Tree4", "x": 592, "z": 592, "footprint_x": 4, "footprint_z": 4}
        policy = self.policy(feature=tree)
        decision = policy.decide(observation(self.idle_own(), 0), {})
        reclaims = [action for action in decision.actions if action.arguments.get("kind") == "reclaim"]
        self.assertEqual(len(reclaims), 1)
        # The tree covers (592..656, 592..656); its center is (624, 624). The commander
        # at (100, 100) is beyond reclaim_radius, the nearby K-bot claims it.
        self.assertEqual(reclaims[0].arguments["point"], [624, 624])
        self.assertEqual(reclaims[0].arguments["units"], [9])

    def test_repair_precedes_reclaim(self):
        tree = {"name": "Tree4", "x": 592, "z": 592, "footprint_x": 4, "footprint_z": 4}
        policy = self.policy(feature=tree)
        own = self.idle_own()
        pw = unit(10, "ARMPW", (610, 610))
        pw["health"] = 250
        own.append(pw)
        policy.decide(observation(own, 0), {})
        pw["health"] = 200
        decision = policy.decide(observation(own, 30), {})
        repairs = [action for action in decision.actions if action.arguments.get("kind") == "repair"]
        reclaims = [action for action in decision.actions if action.arguments.get("kind") == "reclaim"]
        self.assertEqual(len(repairs), 1)   # the commander repairs the damaged unit
        self.assertEqual(len(reclaims), 1)  # the K-bot reclaims the tree instead

    def test_busy_builder_does_not_reclaim(self):
        tree = {"name": "Tree4", "x": 592, "z": 592, "footprint_x": 4, "footprint_z": 4}
        policy = self.policy(feature=tree)
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(9, "ARMCK", (600, 600))
        decision = policy.decide(observation([commander, constructor]), {})
        metal = next(action for action in decision.actions if action.arguments.get("type") == "ARMMEX")
        self.assertEqual(metal.arguments["units"], [9])
        self.assertFalse([action for action in decision.actions
                          if action.arguments.get("kind") == "reclaim"])


class PointSearchTests(unittest.TestCase):
    # Two feature bands block every fixed offset around the base (100,100):
    # the eastern one covers x 68..644, the western one x -32..80. The nearest
    # grid point that stays clear of both is (36,356).
    BLOCKING = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 6, "z": 6, "amount": 400}],
                "features": [{"name": "Tree4", "x": 100, "z": 0, "footprint_x": 32, "footprint_z": 32},
                             {"name": "RockMetal3", "x": 0, "z": 0, "footprint_x": 3, "footprint_z": 19}]}

    def policy(self):
        data = catalog()
        data["types"][0]["builds"].append("ARMMAKR")
        return BaselinePolicy(data, self.BLOCKING)

    def test_wide_search_places_synth_when_all_offsets_are_blocked(self):
        policy = self.policy()
        observed = observation([unit(1, "ARMCOM", (100, 100)), unit(2, "ARMMEX", (416, 416))], 100)
        observed["economy"] = {"energy": {"amount": 900, "storage": 1000, "income": 100, "expense": 20},
                               "metal": {"amount": 200, "storage": 1000, "income": 5, "expense": 3}}
        decision = policy.decide(observed, {})
        synth = next(task for task in decision.tasks if task["role"] == "synth")
        self.assertEqual(synth["status"], "assigned")
        self.assertEqual(synth["point"], [36, 356])

    def test_wide_search_places_crisis_solar_when_all_offsets_are_blocked(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        crisis = {"energy": {"amount": 90, "storage": 1000, "income": 60, "expense": 95},
                  "metal": {"amount": 500, "storage": 1000, "income": 5, "expense": 2}}
        first = observation([commander], 0)
        first["economy"] = crisis
        policy.decide(first, {})
        queues = {1: {"primary": [build_order("ARMMEX", (416, 416))], "secondary": []}}
        second = observation([commander, unit(2, "ARMMEX", (416, 416))], 30)
        second["economy"] = crisis
        decision = policy.decide(second, queues)
        energy = [task for task in decision.tasks if task["role"] == "energy"]
        self.assertEqual(len(energy), 1)
        self.assertEqual(energy[0]["status"], "assigned")
        self.assertEqual(energy[0]["point"], [36, 356])

    def test_task_fails_when_no_point_is_buildable(self):
        data = {"width": 2048, "height": 2048, "cell": 64,
                "metal": [{"x": 6, "z": 6, "amount": 400}],
                "features": [{"name": "Tree4", "x": 0, "z": 0, "footprint_x": 128, "footprint_z": 128}]}
        data_catalog = catalog()
        data_catalog["types"][0]["builds"].append("ARMMAKR")
        policy = BaselinePolicy(data_catalog, data)
        observed = observation([unit(1, "ARMCOM", (100, 100)), unit(2, "ARMMEX", (416, 416))], 100)
        observed["economy"] = {"energy": {"amount": 900, "storage": 1000, "income": 100, "expense": 20},
                               "metal": {"amount": 200, "storage": 1000, "income": 5, "expense": 3}}
        decision = policy.decide(observed, {})
        synth = next(task for task in decision.tasks if task["role"] == "synth")
        self.assertEqual(synth["status"], "failed")
        self.assertEqual(synth["last_error"], "no_available_site")


class AttackEfficiencyTests(unittest.TestCase):
    def policy(self):
        return BaselinePolicy(catalog(), map_info())

    def army(self):
        # Commander plus four light lasers: one scouts, three form the attack group.
        return [unit(1, "ARMCOM", (100, 100)),
                unit(2, "ARMPW", (170, 150)), unit(3, "ARMPW", (180, 150)),
                unit(4, "ARMPW", (190, 150)), unit(5, "ARMPW", (200, 150))]

    @staticmethod
    def attack_unit(target):
        return {"kind": "AttackUnit", "target": target}

    @staticmethod
    def attack_ground(point):
        return {"kind": "AttackGround", "point": [point[0], 0, point[1]]}

    def test_army_keeps_committed_target_while_visible(self):
        policy = self.policy()
        own = self.army()
        far = unit(20, "CORAK", (1500, 1500), owner=1)
        near = unit(21, "CORAK", (1400, 1400), owner=1)
        first = policy.decide(observation(own + [far, near], 0), {})
        attacks = [action for action in first.actions if action.arguments.get("kind") == "attack"]
        self.assertTrue(attacks)
        self.assertTrue(all(action.arguments.get("target") == 21 for action in attacks))
        # The previously distant enemy is now nearer; the army must keep
        # pursuing its committed target instead of turning around.
        far["position"] = [1200, 0, 1200]
        queues = {uid: {"primary": [self.attack_unit(21)], "secondary": []} for uid in (3, 4, 5)}
        second = policy.decide(observation(own + [far, near], 30), queues)
        self.assertFalse([action for action in second.actions if action.arguments.get("kind") == "attack"])

    def test_army_switches_target_when_committed_disappears(self):
        policy = self.policy()
        own = self.army()
        far = unit(20, "CORAK", (1500, 1500), owner=1)
        near = unit(21, "CORAK", (1400, 1400), owner=1)
        policy.decide(observation(own + [far, near], 0), {})
        far["position"] = [1200, 0, 1200]
        queues = {uid: {"primary": [self.attack_unit(21)], "secondary": []} for uid in (3, 4, 5)}
        second = policy.decide(observation(own + [far], 30), queues)
        attacks = [action for action in second.actions if action.arguments.get("kind") == "attack"]
        self.assertTrue(attacks)
        self.assertTrue(all(action.arguments.get("target") == 20 for action in attacks))

    def test_radar_contact_jitter_keeps_committed_point(self):
        policy = self.policy()
        own = self.army()
        first = policy.decide(observation(own, 0, radar=[{"x": 1500, "z": 1500}]), {})
        attacks = [action for action in first.actions if action.arguments.get("kind") == "attack"]
        self.assertTrue(attacks)
        self.assertTrue(all(action.arguments.get("point") == [1500, 1500] for action in attacks))
        queues = {uid: {"primary": [self.attack_ground((1500, 1500))], "secondary": []} for uid in (3, 4, 5)}
        second = policy.decide(observation(own, 30, radar=[{"x": 1510, "z": 1505}]), queues)
        self.assertFalse([action for action in second.actions if action.arguments.get("kind") == "attack"])

    def test_radar_contact_moving_beyond_hold_switches_point(self):
        policy = self.policy()
        own = self.army()
        policy.decide(observation(own, 0, radar=[{"x": 1500, "z": 1500}]), {})
        queues = {uid: {"primary": [self.attack_ground((1500, 1500))], "secondary": []} for uid in (3, 4, 5)}
        second = policy.decide(observation(own, 30, radar=[{"x": 1800, "z": 1800}]), queues)
        attacks = [action for action in second.actions if action.arguments.get("kind") == "attack"]
        self.assertTrue(attacks)
        self.assertTrue(all(action.arguments.get("point") == [1800, 1800] for action in attacks))

    def test_committed_state_clears_when_no_combat(self):
        policy = self.policy()
        own = self.army()
        near = unit(21, "CORAK", (1400, 1400), owner=1)
        policy.decide(observation(own + [near], 0), {})
        policy.decide(observation(own, 30), {})
        far = unit(20, "CORAK", (1200, 1200), owner=1)
        third = policy.decide(observation(own + [far, near], 60), {})
        attacks = [action for action in third.actions if action.arguments.get("kind") == "attack"]
        self.assertTrue(attacks)
        self.assertTrue(all(action.arguments.get("target") == 20 for action in attacks))


class SweepTests(unittest.TestCase):
    def policy(self):
        return BaselinePolicy(catalog(), map_info())

    def army(self):
        return [unit(1, "ARMCOM", (100, 100)),
                unit(2, "ARMPW", (170, 150)), unit(3, "ARMPW", (180, 150)),
                unit(4, "ARMPW", (190, 150)), unit(5, "ARMPW", (200, 150))]

    def sweep_moves(self, decision):
        return [action for action in decision.actions
                if action.arguments.get("kind") == "move" and len(action.arguments.get("units", [])) > 1]

    def test_sweep_advances_after_enemy_silence(self):
        policy = self.policy()
        own = self.army()
        enemy = unit(50, "CORAK", (1400, 1400), owner=1)
        policy.decide(observation(own + [enemy], 0), {})
        # Before the idle threshold the army holds position.
        early = policy.decide(observation(own, 2400), {})
        self.assertFalse([action for action in early.actions if action.arguments.get("kind") == "move"
                          and action.arguments.get("point") == [1400, 1400]])
        # After sweep_idle_ticks the army moves toward the last known position.
        late = policy.decide(observation(own, 4800), {})
        moves = [action for action in late.actions if action.arguments.get("kind") == "move"
                 and action.arguments.get("point") == [1400, 1400]]
        self.assertTrue(moves)
        self.assertEqual(sorted(moves[0].arguments["units"]), [3, 4, 5])

    def test_sweep_advances_to_distant_spot_after_visiting_last_known(self):
        policy = self.policy()
        enemy = unit(50, "CORAK", (1400, 1400), owner=1)
        policy.decide(observation(self.army() + [enemy], 0), {})
        near = [unit(2, "ARMPW", (1390, 1390)), unit(3, "ARMPW", (1400, 1400)),
                unit(4, "ARMPW", (1410, 1390)), unit(5, "ARMPW", (1400, 1410))]
        policy.decide(observation(near, 4800), {})
        # The last known position was visited; the next target is the metal
        # spot farthest from the base.
        late = policy.decide(observation(near, 5280), {})
        moves = self.sweep_moves(late)
        self.assertTrue(moves)
        self.assertIn(moves[0].arguments["point"], [[416, 800], [800, 416]])

    def test_no_sweep_without_enemy_sighting(self):
        policy = self.policy()
        decision = policy.decide(observation(self.army(), 9600), {})
        self.assertFalse(self.sweep_moves(decision))

    def test_sweep_defers_while_enemy_visible(self):
        policy = self.policy()
        own = self.army()
        enemy = unit(50, "CORAK", (1400, 1400), owner=1)
        decision = policy.decide(observation(own + [enemy], 4800), {})
        self.assertFalse(self.sweep_moves(decision))
        self.assertTrue([action for action in decision.actions if action.arguments.get("kind") == "attack"])

    def test_blind_sweep_without_sighting(self):
        policy = self.policy()
        own = self.army()
        # No enemy was ever sighted: after sweep_blind_ticks the army advances
        # toward the farthest unvisited metal spot instead of waiting forever.
        early = policy.decide(observation(own, 14400), {})
        self.assertFalse(self.sweep_moves(early))
        decision = policy.decide(observation(own, 19200), {})
        moves = self.sweep_moves(decision)
        self.assertTrue(moves)
        # map_info spots: (416,416), (416,800), (800,416); the farthest from
        # (100,100) are (416,800)/(800,416) — the deterministic tie-break
        # picks (416,800).
        self.assertIn(moves[0].arguments["point"], [[416, 800], [800, 416]])

    def test_stall_guard_abandons_unreachable_target(self):
        policy = self.policy()
        own = self.army()
        enemy = unit(50, "CORAK", (1400, 1400), owner=1)
        policy.decide(observation(own + [enemy], 0), {})
        first = policy.decide(observation(own, 4800), {})
        moves = self.sweep_moves(first)
        self.assertTrue(moves)
        self.assertEqual(moves[0].arguments["point"], [1400, 1400])
        # The army never arrives (static positions): after sweep_stall_ticks
        # the target is abandoned and the next one chosen.
        stalled = policy.decide(observation(own, 43200), {})
        self.assertFalse(self.sweep_moves(stalled))
        after = policy.decide(observation(own, 43680), {})
        moves = self.sweep_moves(after)
        self.assertTrue(moves)
        self.assertIn(moves[0].arguments["point"], [[416, 800], [800, 416]])


class FactoryExitGuardTests(unittest.TestCase):
    def test_near_water_detects_water_cells(self):
        policy = BaselinePolicy(catalog(), water_map_info())
        self.assertTrue(policy._near_water((1300, 500), 128))
        self.assertFalse(policy._near_water((500, 500), 128))

    def test_factory_point_avoids_water(self):
        policy = BaselinePolicy(catalog(), water_map_info())
        commander = unit(1, "ARMCOM", (1200, 100))
        policy._ensure_roles([commander])
        from autonomind.policy import BuildTask
        # The first base offset sits beside the water and must be skipped.
        self.assertTrue(policy._near_water((1350, 100), policy.config["factory_water_margin"]))
        task = BuildTask("factory", "factory", "ARMLAB", 0)
        point = policy._choose_point(task, commander, [commander])
        self.assertIsNotNone(point)
        self.assertFalse(policy._near_water(point, policy.config["factory_water_margin"]))

    def test_builder_avoids_reclaim_near_factory(self):
        info = map_info()
        info["features"] = [
            {"x": 300, "z": 300, "footprint_x": 1, "footprint_z": 1, "name": "Tree"},
            {"x": 702, "z": 302, "footprint_x": 1, "footprint_z": 1, "name": "Tree"},
        ]
        policy = BaselinePolicy(catalog(), info)
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        factory = unit(4, "ARMLAB", (320, 320))
        builder = unit(6, "ARMCK", (310, 310))
        own = [unit(1, "ARMCOM", (100, 100)), factory, builder]
        actions = []
        policy._idle_builder_work(own, {6: builder}, set(), {}, actions)
        reclaim = [action for action in actions if action.arguments.get("kind") == "reclaim"]
        # The tree beside the factory exit is skipped; the far tree is reclaimed.
        self.assertEqual(len(reclaim), 1)
        self.assertEqual(reclaim[0].arguments["point"], [710, 310])

    def test_production_stall_noted(self):
        policy = BaselinePolicy(catalog(), map_info())
        own = [unit(1, "ARMCOM", (100, 100)), unit(4, "ARMLAB", (300, 300))]
        first = policy.decide(observation(own, 0), {})
        self.assertFalse(any("spawn exit blocked" in note for note in first.notes))
        decision = policy.decide(observation(own, 9600), {})
        self.assertTrue(any("spawn exit likely blocked" in note for note in decision.notes))

    def test_idle_builder_evicted_from_factory_exit(self):
        policy = BaselinePolicy(catalog(), map_info())
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        factory = unit(4, "ARMLAB", (500, 500))
        builder = unit(6, "ARMCK", (520, 510))
        own = [unit(1, "ARMCOM", (100, 100)), factory, builder]
        actions = []
        policy._idle_builder_work(own, {6: builder}, set(), {}, actions)
        moves = [action for action in actions if action.arguments.get("kind") == "move"]
        self.assertEqual(len(moves), 1)
        tx, tz = moves[0].arguments["point"]
        # The eviction target lies outside the factory clearance zone.
        self.assertGreater(policy._distance((tx, tz), (500, 500)),
                           policy.config["factory_clear_radius"] ** 2)

    def test_builder_with_reclaim_work_not_evicted(self):
        info = map_info()
        info["features"] = [{"x": 600, "z": 600, "footprint_x": 1, "footprint_z": 1, "name": "Tree"}]
        policy = BaselinePolicy(catalog(), info)
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        factory = unit(4, "ARMLAB", (500, 500))
        builder = unit(6, "ARMCK", (520, 510))
        own = [unit(1, "ARMCOM", (100, 100)), factory, builder]
        actions = []
        policy._idle_builder_work(own, {6: builder}, set(), {}, actions)
        # The tree sits outside the factory clearance but within reclaim range:
        # the builder reclaims it (leaving the exit on its own), no eviction.
        self.assertEqual(len([a for a in actions if a.arguments.get("kind") == "reclaim"]), 1)
        self.assertEqual(len([a for a in actions if a.arguments.get("kind") == "move"]), 0)

    def test_builder_with_reclaim_work_evicted_revision_eleven(self):
        info = map_info()
        info["features"] = [{"x": 600, "z": 600, "footprint_x": 1, "footprint_z": 1, "name": "Tree"}]
        for revision in (10, 11):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), info, siting_revision=revision)
                policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
                factory = unit(4, "ARMLAB", (500, 500))
                builder = unit(6, "ARMCK", (520, 510))
                own = [unit(1, "ARMCOM", (100, 100)), factory, builder]
                actions = []
                policy._idle_builder_work(own, {6: builder}, set(), {}, actions)
                reclaims = [a for a in actions if a.arguments.get("kind") == "reclaim"]
                moves = [a for a in actions if a.arguments.get("kind") == "move"]
                if revision == 10:
                    self.assertEqual(len(reclaims), 1)
                    self.assertEqual(moves, [])
                else:
                    self.assertEqual(reclaims, [])
                    self.assertEqual(len(moves), 1)
                    tx, tz = moves[0].arguments["point"]
                    self.assertGreater(policy._distance((tx, tz), (500, 500)),
                                       policy.config["factory_clear_radius"] ** 2)

    def test_revision_eleven_evicts_repeating_reclaim_order(self):
        info = map_info()
        info["features"] = [{"x": 600, "z": 600, "footprint_x": 1, "footprint_z": 1, "name": "Tree"}]
        policy = BaselinePolicy(catalog(), info, siting_revision=11)
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        factory = unit(4, "ARMLAB", (500, 500))
        builder = unit(6, "ARMCK", (520, 510))
        own = [unit(1, "ARMCOM", (100, 100)), factory, builder]
        queues = {6: {"primary": [{"kind": "Reclaim", "point": [608, 0, 608]}], "secondary": []}}
        actions = []
        policy._idle_builder_work(own, {6: builder}, set(), queues, actions)
        self.assertEqual(len([a for a in actions if a.arguments.get("kind") == "move"]), 1)
        self.assertEqual([a for a in actions if a.arguments.get("kind") == "reclaim"], [])

    def test_builder_outside_factory_not_evicted(self):
        policy = BaselinePolicy(catalog(), map_info())
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        factory = unit(4, "ARMLAB", (500, 500))
        builder = unit(6, "ARMCK", (900, 900))
        own = [unit(1, "ARMCOM", (100, 100)), factory, builder]
        actions = []
        policy._idle_builder_work(own, {6: builder}, set(), {}, actions)
        self.assertEqual(actions, [])


class AntiAirReadinessTests(unittest.TestCase):
    def policy(self):
        return BaselinePolicy(aa_catalog(), map_info())

    def factory_setup(self):
        return [unit(1, "ARMCOM", (100, 100)), unit(4, "ARMLAB", (300, 300)),
                unit(6, "ARMCK", (320, 320))]

    def produced_types(self, decision):
        return [action.arguments.get("type") for action in decision.actions
                if action.arguments.get("kind") == "factory"]

    def test_aa_and_air_threat_types_detected(self):
        policy = self.policy()
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        self.assertEqual(policy.aa_types, ["ARMJETH"])
        self.assertEqual(policy.air_threat_types, {"CORVENG", "CORSHAD"})

    def test_catalog_without_names_is_a_noop(self):
        policy = BaselinePolicy(catalog(), map_info())
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        self.assertEqual(policy.aa_types, [])
        self.assertEqual(policy.air_threat_types, set())

    def test_air_threat_prioritizes_aa_production(self):
        policy = self.policy()
        fighter = unit(50, "CORVENG", (1000, 1000), owner=1)
        decision = policy.decide(observation(self.factory_setup() + [fighter], 0), {})
        self.assertEqual(self.produced_types(decision), ["ARMJETH"])

    def test_no_air_threat_normal_rotation(self):
        policy = self.policy()
        decision = policy.decide(observation(self.factory_setup(), 0), {})
        # Without an air threat the normal rotation produces the first
        # combat type (ARMPW), not the anti-air kbot.
        self.assertEqual(self.produced_types(decision), ["ARMPW"])

    def test_air_threat_memory_expires(self):
        policy = self.policy()
        fighter = unit(50, "CORVENG", (1000, 1000), owner=1)
        policy.decide(observation(self.factory_setup() + [fighter], 0), {})
        self.assertTrue(policy._air_threat_active())
        policy.decide(observation(self.factory_setup(),
                                  policy.config["air_threat_memory_ticks"] + 1), {})
        self.assertFalse(policy._air_threat_active())


class NavalReadinessTests(unittest.TestCase):
    def policy(self, map_info=None):
        return BaselinePolicy(naval_catalog(), map_info or water_map_info())

    def test_naval_enabled_on_water_map(self):
        policy = self.policy()
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        self.assertTrue(policy.naval_enabled)
        self.assertEqual(policy.role_types.get("shipyard"), "ARMSY")
        self.assertIn("shipyard", policy.build_sequence)
        # Warships sorted by sonar (anti-sub capability) first.
        self.assertEqual(policy.naval_warship_types, ["ARMSUB", "ARMROY"])

    def test_unarmed_noweapon_hulls_are_not_warships(self):
        # OA lists NOWEAPON (record 0) in the weapons of unarmed hulls, so a plain
        # weapons check would queue construction ships and transports for the
        # shipyard; the warship list must filter them out.
        policy = self.policy()
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        self.assertNotIn("ARMCS", policy.naval_warship_types)
        self.assertNotIn("ARMTSHIP", policy.naval_warship_types)

    def test_naval_not_enabled_on_dry_map(self):
        policy = self.policy(map_info())
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        self.assertFalse(policy.naval_enabled)
        self.assertNotIn("shipyard", policy.build_sequence)
        self.assertEqual(policy.naval_warship_types, [])

    def test_shipyard_point_is_deep_water(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (1200, 100))
        policy._ensure_roles([commander])
        point = policy._shipyard_point([commander], [])
        self.assertIsNotNone(point)
        # The shore is at cell x=20 (px 1280); OA needs the whole footprint on
        # deep water, so with a 1-cell clearance the site starts at x=21 (px 1376).
        self.assertGreaterEqual(point[0], 1376)

    def test_shipyard_point_reaches_deep_water_beyond_point_radius(self):
        # Dire Straits spawns its coast ~645px from the base, past the generic
        # point_search_radius, so the shipyard search must reach further.
        policy = self.policy()
        commander = unit(1, "ARMCOM", (600, 100))
        policy._ensure_roles([commander])
        point = policy._shipyard_point([commander], [])
        self.assertIsNotNone(point)
        self.assertGreaterEqual(point[0], 1376)

    def test_shipyard_point_reaches_beyond_commander_build_range(self):
        # A constructor walks out to the waterline to raise the yard, so the yard
        # search reaches further than the ground commander_build_range. Deep water
        # sitting just past that range (~1176px here) must still be sited.
        policy = self.policy()
        commander = unit(1, "ARMCOM", (200, 100))
        policy._ensure_roles([commander])
        point = policy._shipyard_point([commander], [])
        self.assertIsNotNone(point)
        self.assertGreaterEqual(point[0], 1376)

    def test_shipyard_point_avoids_own_unit_on_water(self):
        # Regression (build-007): a yard was sited 11 px from a dying own yard;
        # OA's building-site test blocks on a unit standing on the plot, so the
        # order failed after the builder's long walk (missing_build_order). The
        # guard keeps the first pick off water occupied by an own unit.
        policy = self.policy()
        commander = unit(1, "ARMCOM", (1200, 100))
        policy._ensure_roles([commander])
        blocker = unit(2, "ARMSY", (1376, 96))
        plain = policy._shipyard_point([commander], [])
        guarded = policy._shipyard_point([commander, blocker], [])
        self.assertLessEqual(policy._distance(plain, (1376, 96)), 160 ** 2)
        self.assertGreater(policy._distance(guarded, (1376, 96)), 160 ** 2)

    def test_shipyard_point_falls_back_when_every_site_is_occupied(self):
        # Only one deep-water 3x3 block fits and an own unit stands on it. The
        # guarded pass finds nothing, so the unguarded pass restores the old
        # behaviour instead of siteing no shipyard at all.
        heights = [0 if 20 <= cx <= 22 and 10 <= cz <= 12 else 100
                   for cz in range(32) for cx in range(32)]
        data = {"width": 2048, "height": 2048, "cell": 64, "cells_x": 32,
                "cells_z": 32, "sea": 70, "heights": heights, "metal": []}
        policy = BaselinePolicy(naval_catalog(), data)
        commander = unit(1, "ARMCOM", (1200, 100))
        policy._ensure_roles([commander])
        occupied = unit(2, "ARMSY", (1376, 736))
        self.assertEqual(policy._shipyard_point([commander, occupied], []), (1376, 736))

    def test_shipyard_point_revision_one_has_no_own_unit_guard(self):
        # Revision 1 (legacy replay) keeps the unguarded siting even when an
        # own unit stands on the best water cell, so journals recorded before
        # the guard replay bit-exactly.
        policy = self.policy()
        policy.siting_revision = 1
        commander = unit(1, "ARMCOM", (1200, 100))
        policy._ensure_roles([commander])
        blocker = unit(2, "ARMSY", (1376, 96))
        point = policy._shipyard_point([commander, blocker], [])
        self.assertLessEqual(policy._distance(point, (1376, 96)), 160 ** 2)

    def shore_clip_maps(self):
        """Ice Scream-like two-grid map for the plot-water regression.

        The 48px metal grid carries a deep channel (cells x 26-29, z 9-13);
        the recorded 64px elevation grid carries the same channel (cells
        x 20-24) plus one shore cell (19,8) sampling height 33 -- above the
        sea - MinWaterDepth threshold of 25. Mirrors the confirmed build-004
        failure: the metal grid's deep-water ring around (1320,504) samples
        all-deep cells, but the snapped 8x8 (128px) yard footprint overlaps
        the shore cell, and OA validates every footprint plot with high_height
        (the plot and its east/south/south-east neighbours), so the shore plot
        inside the window refuses the yard after the builder's walk.
        """
        sea = 55
        metal_heights = [0 if 26 <= cx <= 29 and 9 <= cz <= 13 else 100
                         for cz in range(64) for cx in range(64)]
        metal = {"width": 3072, "height": 3072, "cell": 48, "cells_x": 64,
                 "cells_z": 64, "sea": sea, "heights": metal_heights, "metal": []}
        terrain_heights = [0 if 20 <= cx <= 24 else 100 for cz in range(48) for cx in range(48)]
        terrain_heights[8 * 48 + 19] = 33  # shore notch west of the channel
        terrain = {"width": 3072, "height": 3072, "cell": 64, "cells_x": 48,
                   "cells_z": 48, "sea": sea, "heights": terrain_heights, "metal": []}
        return metal, terrain

    def test_shipyard_point_revision_four_still_sites_the_shore_plot(self):
        # Replay compatibility: revision 4 keeps the pre-fix siting, so a
        # journal recorded with it replays unchanged even though OA refuses
        # the site.
        metal, terrain = self.shore_clip_maps()
        policy = BaselinePolicy(naval_catalog(), metal, terrain=terrain, siting_revision=4)
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        self.assertEqual(policy._shipyard_point([], [], "ARMSY"), (1320, 504))

    def test_shipyard_point_revision_five_moves_off_the_shore_plot(self):
        # build-004 regression (Ice Scream af8230bd): the 48px ring sampled
        # deep centres around (4056,9240) but the snapped footprint clipped
        # the shore; OA refused the yard after the commander's walk and the
        # order vanished (missing_build_order). Revision 5 checks the
        # recorded elevation grid against the snapped footprint and sites the
        # next deep cell clear of the shore instead.
        metal, terrain = self.shore_clip_maps()
        policy = BaselinePolicy(naval_catalog(), metal, terrain=terrain, siting_revision=5)
        policy._ensure_roles([unit(1, "ARMCOM", (100, 100))])
        point = policy._shipyard_point([], [], "ARMSY")
        self.assertIsNotNone(point)
        self.assertEqual(point, (1368, 504))

    def test_shipyard_point_revision_five_keeps_open_deep_water_sites(self):
        # No false rejections on open water: with a single grid the deep-water
        # ring covers the whole snapped footprint, so revision 5 sites exactly
        # what revision 4 sites.
        data = water_map_info()
        commander = unit(1, "ARMCOM", (1200, 100))
        picked = []
        for revision in (4, 5):
            policy = BaselinePolicy(naval_catalog(), data, siting_revision=revision)
            policy._ensure_roles([commander])
            picked.append(policy._shipyard_point([commander], []))
        self.assertEqual(picked[0], picked[1])
        self.assertIsNotNone(picked[0])

    def test_yard_plot_water_ok_fails_open_without_elevation_grid(self):
        # A map without a usable elevation grid keeps the older check: the
        # helper cannot judge the plots and must not refuse the yard.
        data = {"width": 2048, "height": 2048, "cell": 64, "metal": []}
        policy = BaselinePolicy(naval_catalog(), data, siting_revision=5)
        self.assertTrue(policy._yard_plot_water_ok((1376, 736), "ARMSY"))

    def test_shipyard_point_needs_wide_water(self):
        # A shore-hugging channel leaves no room for the shipyard footprint, so
        # OA would refuse the site and the policy must not pick it.
        policy = self.policy(narrow_water_map_info())
        commander = unit(1, "ARMCOM", (1200, 100))
        policy._ensure_roles([commander])
        self.assertIsNone(policy._shipyard_point([commander], []))

    def test_shipyard_point_needs_deep_water(self):
        # Shallow water (depth below the yard's MinWaterDepth) is refused by OA
        # building_site, so the policy must not site a shipyard on it.
        policy = self.policy(shallow_water_map_info())
        commander = unit(1, "ARMCOM", (1200, 100))
        policy._ensure_roles([commander])
        self.assertIsNone(policy._shipyard_point([commander], []))

    def barrier_lake_maps(self):
        """Ice Scream-like two-basin map for the approach-distance regression.

        The base stands on a plateau (h=100). A deep channel (x 25-28, z
        6-13) lies across the plateau's east cliff (x=21, h=185): the only
        builder-reachable dry shore is the terrace (x 22-24), reached through
        a long south detour -- the lowland strip (z 16-17) connects to the
        plateau only at x 10-12. A deep lake (x 12-15, z 0-2) sits on the
        plateau's north rim with its dry shore steps from the base. The
        channel is nearer in a straight line; the lake is nearer on foot.
        Mirrors Ice Scream fb56e33a build-004, where the nearest channel site
        cost a 7064px walk for a 1894px displacement while a farther lake on
        the same water body took half the ticks (stepped-clock experiment on
        OA 0.9.8, seed 4242).
        """
        sea = 70
        nx = nz = 48
        heights = [100] * (nx * nz)

        def cut(cx0, cx1, cz0, cz1, h):
            for cx in range(cx0, cx1 + 1):
                for cz in range(cz0, cz1 + 1):
                    heights[cz * nx + cx] = h

        cut(12, 15, 0, 2, 0)      # lake on the plateau's north rim
        cut(21, 21, 5, 15, 185)   # plateau east cliff
        cut(22, 24, 5, 15, 90)    # terrace east of the cliff
        cut(25, 28, 6, 13, 0)     # channel across the cliff
        cut(10, 24, 16, 17, 90)   # lowland strip south of the plateau
        cut(13, 24, 16, 16, 185)  # the strip connects to the plateau at x 10-12 only
        return {"width": nx * 64, "height": nz * 64, "cell": 64,
                "cells_x": nx, "cells_z": nz, "sea": sea, "heights": heights,
                "metal": [{"x": 6, "z": 6, "amount": 400}]}

    def test_shipyard_point_revision_six_prefers_reachable_shore_over_nearest(self):
        # fb56e33a build-004 regression (Ice Scream): the nearest deep-water
        # block sat across the plateau cliff, and the walk to it looped 3.7x
        # the straight-line distance (~7000 ticks before the yard broke
        # ground). Revision 6 ranks candidates by the reachable-shore approach
        # distance, so the nearer-on-foot lake wins even though the channel is
        # nearer in a straight line. The ranking is a coarse-grid heuristic,
        # not a path guarantee; the stepped-clock experiment on OA 0.9.8
        # (seed 4242) confirmed the direction of the effect on the real map.
        data = self.barrier_lake_maps()
        policies = {}
        for revision in (5, 6):
            policy = BaselinePolicy(naval_catalog(), data, siting_revision=revision)
            policy._ensure_roles([unit(1, "ARMCOM", (1200, 800))])
            policies[revision] = policy
        point5 = policies[5]._shipyard_point([unit(1, "ARMCOM", (1200, 800))], [])
        point6 = policies[6]._shipyard_point([unit(1, "ARMCOM", (1200, 800))], [])
        # Revision 5 sites the channel (straight-line nearest); revision 6 the
        # lake (flood-nearest shore).
        self.assertGreaterEqual(point5[0], 25 * 64)
        self.assertLessEqual(point6[0], 16 * 64)
        # The revision-6 pick's shore is nearer on the reachable flood.
        self.assertLess(policies[6]._shore_reach_dist(point6, 128),
                        policies[5]._shore_reach_dist(point5, 128))

    def test_shipyard_point_revision_six_matches_distance_pick_on_flat_map(self):
        # No cliffs, no detours: the reachable-shore distance grows with the
        # straight-line distance, so revision 6 sites exactly what revision 5
        # sites -- the ranking change must not move yards on simple maps.
        data = water_map_info()
        picked = []
        for revision in (5, 6):
            policy = BaselinePolicy(naval_catalog(), data, siting_revision=revision)
            commander = unit(1, "ARMCOM", (1200, 100))
            policy._ensure_roles([commander])
            picked.append(policy._shipyard_point([commander], []))
        self.assertEqual(picked[0], picked[1])
        self.assertIsNotNone(picked[0])

    def test_shipyard_point_revision_six_widens_search_radius(self):
        # The quickest shore can lie past shipyard_build_range: revision 6
        # searches to _SHIPYARD_APPROACH_RANGE so a reachable lake farther out
        # is still sited instead of the search coming up empty.
        nx = nz = 64
        heights = [0 if 40 <= cx <= 43 and 10 <= cz <= 13 else 100
                   for cz in range(nz) for cx in range(nx)]
        data = {"width": nx * 64, "height": nz * 64, "cell": 64,
                "cells_x": nx, "cells_z": nz, "sea": 70, "heights": heights,
                "metal": []}
        commander = unit(1, "ARMCOM", (200, 100))
        near = BaselinePolicy(naval_catalog(), data, siting_revision=5)
        near._ensure_roles([commander])
        self.assertIsNone(near._shipyard_point([commander], []))
        far = BaselinePolicy(naval_catalog(), data, siting_revision=6)
        far._ensure_roles([commander])
        point = far._shipyard_point([commander], [])
        self.assertIsNotNone(point)
        self.assertGreaterEqual(point[0], 40 * 64)

    def test_shipyard_point_revision_six_fails_closed_without_flood(self):
        # Without a usable elevation flood there is no approach distance to
        # rank by; revision 6 keeps revision 5's outcome instead of guessing
        # (no grid -> no deep-water cells at all; base on water -> no shore).
        gridless = {"width": 2048, "height": 2048, "cell": 64, "metal": []}
        for revision in (5, 6):
            policy = BaselinePolicy(naval_catalog(), gridless, siting_revision=revision)
            commander = unit(1, "ARMCOM", (1200, 100))
            policy._ensure_roles([commander])
            self.assertIsNone(policy._shipyard_point([commander], []))
        water_base = water_map_info()
        for revision in (5, 6):
            policy = BaselinePolicy(naval_catalog(), water_base, siting_revision=revision)
            commander = unit(1, "ARMCOM", (1400, 100))  # cell 21: open water
            policy._ensure_roles([commander])
            self.assertIsNone(policy._shipyard_point([commander], []))

    def test_reachable_dist_map_matches_reachable_cells(self):
        # The revision-6 distance flood and the reachability set must stay the
        # same ground: one flood, two views.
        policy = BaselinePolicy(naval_catalog(), self.barrier_lake_maps())
        commander = unit(1, "ARMCOM", (1200, 800))
        policy._ensure_roles([commander])
        self.assertEqual(set(policy._reachable_dist_map()), policy._reachable_cells())

    def test_shipyard_produces_warships(self):
        policy = self.policy()
        shipyard = unit(2, "ARMSY", (1312, 96))
        decision = policy.decide(observation([unit(1, "ARMCOM", (1200, 100)), shipyard]), {})
        produced = [action.arguments.get("type") for action in decision.actions
                    if action.arguments.get("kind") == "factory"
                    and action.arguments.get("units") == [2]]
        self.assertEqual(produced, ["ARMSUB"])

    def test_warship_budget_cap(self):
        policy = self.policy()
        own = [unit(1, "ARMCOM", (1200, 100)), unit(2, "ARMSY", (1312, 96)),
               unit(3, "ARMSUB", (1312, 160)), unit(4, "ARMROY", (1312, 224)),
               unit(5, "ARMSUB", (1312, 288)), unit(6, "ARMROY", (1312, 352)),
               unit(7, "ARMSUB", (1312, 416)), unit(8, "ARMROY", (1312, 480))]
        decision = policy.decide(observation(own), {})
        produced = [action for action in decision.actions
                    if action.arguments.get("kind") == "factory"
                    and action.arguments.get("units") == [2]]
        self.assertEqual(produced, [])

    def test_warships_attack_enemy_naval(self):
        policy = self.policy()
        own = [unit(1, "ARMCOM", (1200, 100)), unit(2, "ARMROY", (1312, 160))]
        enemy = unit(3, "CORPT", (1400, 200), owner=1)
        decision = policy.decide(observation(own + [enemy]), {})
        attack = [action for action in decision.actions
                  if action.arguments.get("kind") == "attack"
                  and action.arguments.get("units") == [2]]
        self.assertEqual(len(attack), 1)
        self.assertEqual(attack[0].arguments["target"], 3)

    def test_survival_policy_queues_shipyard_on_water_map(self):
        # The survival executor keeps its own build plan, so the naval shipyard
        # must be added there too or it is never queued (the Dire Straits bug).
        policy = SurvivalPolicy(naval_catalog(), water_map_info(), "offense")
        commander = unit(1, "ARMCOM", (1200, 100))
        policy._ensure_roles([commander])
        self.assertTrue(policy.naval_enabled)
        own = [commander, unit(2, "ARMMEX", (900, 900)), unit(3, "ARMSOLAR", (950, 900)),
               unit(4, "ARMLAB", (1000, 950))]
        policy._ensure_tasks(10, own)
        self.assertIn("shipyard", [task.role for task in policy.tasks.values()])


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_priority_action_is_applied_before_step_budget(self):
        from autonomind.policy import Action

        class FakeClient:
            def __init__(self):
                self.issued = []

            async def tool(self, name, arguments):
                if name == "orders.issue":
                    self.issued.append(arguments)
                    return {"applied_tick": 1}
                return {"ran": arguments["ticks"], "tick": arguments["ticks"]}

        policy = BaselinePolicy(catalog(), map_info())
        actions = [Action({"units": [index], "kind": "move", "point": [index, index]}, str(index))
                   for index in range(7)]
        actions[-1] = Action(actions[-1].arguments, actions[-1].reason, priority=True)
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "run.jsonl")
            await apply_actions(client, policy, journal, actions, 0, 30)
            journal.close()
            records = [json.loads(line) for line in
                       (Path(directory) / "run.jsonl").read_text().splitlines()]
        self.assertEqual(client.issued[0]["units"], [6])
        self.assertEqual(len(client.issued), 6)
        deferred = [record for record in records if record["kind"] == "order_deferred"]
        self.assertEqual(len(deferred), 1)
        self.assertEqual(deferred[0]["data"]["arguments"]["units"], [5])

    async def test_clock_may_stop_early_at_game_over(self):
        self.assertEqual(validate_step({"ran": 7, "tick": 37}, 30, 30), 7)
        with self.assertRaises(MCPError):
            validate_step({"ran": 30, "tick": 37}, 30, 30)
        with self.assertRaises(MCPError):
            validate_step({"ran": 31, "tick": 61}, 30, 30)

    async def test_clock_zero_tick_step_accepted_only_with_game_over(self):
        # b8f47173 regression: OA answers a clock.step whose match ended
        # before the step ran with ran 0 and the game_over event (mcp
        # actions.cpp clock_result). The run must hand that step to the
        # game-over path instead of failing on step validation; a ran-0 step
        # without the event is still invalid.
        self.assertEqual(validate_step({"ran": 0, "tick": 63000,
                                        "events": ["game_over"]}, 63000, 120), 0)
        self.assertEqual(validate_step({"ran": 0, "tick": 63001,
                                        "events": [{"event": "game_over"}]},
                                       63000, 120), 0)
        with self.assertRaises(MCPError):
            validate_step({"ran": 0, "tick": 63000}, 63000, 120)
        with self.assertRaises(MCPError):
            validate_step({"ran": 0, "tick": 63000, "events": ["unit_idle"]},
                          63000, 120)
        with self.assertRaises(MCPError):
            validate_step({"ran": -1, "tick": 62999}, 63000, 120)

    async def test_revision_14_accepts_only_short_clock_counter_discrepancy(self):
        step = {"tick": 217835, "ran": 34, "events": []}
        with self.assertRaises(MCPError):
            validate_step(step, 217800, 120)
        self.assertEqual(validate_step(step, 217800, 120,
                                       allow_tick_discrepancy=True), 35)
        with self.assertRaises(MCPError):
            validate_step({"tick": 217921, "ran": 120, "events": []},
                          217800, 120, allow_tick_discrepancy=True)

    async def test_queue_reader_rejects_another_tick(self):
        class FakeClient:
            async def tool(self, name, arguments):
                return {"tick": 1, "id": arguments["id"], "primary": [], "secondary": []}

        with self.assertRaises(MCPError):
            await own_queues(FakeClient(), observation([unit(1, "ARMCOM", (100, 100))]))

    async def test_known_rejection_is_recoverable_and_logged(self):
        class FakeClient:
            async def tool(self, name, arguments):
                await asyncio.sleep(0)
                if name == "orders.issue":
                    raise MCPToolError("placement refused")
                return {"ran": arguments["ticks"], "tick": arguments["ticks"]}

        policy = BaselinePolicy(catalog(), map_info())
        commander = unit(1, "ARMCOM", (100, 100))
        action = policy.decide(observation([commander]), {}).actions[0]
        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "run.jsonl")
            step = await apply_actions(FakeClient(), policy, journal, [action], 0, 30)
            journal.close()
            self.assertEqual(step["ran"], 30)
            self.assertIn(action.arguments["point"], [list(point) for point in policy.blocked_points])
            records = [json.loads(line) for line in (Path(directory) / "run.jsonl").read_text().splitlines()]
            self.assertEqual(records[-1]["kind"], "order_rejected")

    async def test_unknown_order_outcome_is_not_retried(self):
        class FakeClient:
            async def tool(self, name, arguments):
                await asyncio.sleep(0)
                if name == "orders.issue":
                    raise MCPError("timeout; outcome unknown")
                return {"ran": arguments["ticks"], "tick": arguments["ticks"]}

        policy = BaselinePolicy(catalog(), map_info())
        commander = unit(1, "ARMCOM", (100, 100))
        action = policy.decide(observation([commander]), {}).actions[0]
        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "run.jsonl")
            with self.assertRaisesRegex(MCPError, "outcome unknown"):
                await apply_actions(FakeClient(), policy, journal, [action], 0, 30)
            journal.close()
            self.assertFalse(policy.blocked_points)
            self.assertEqual(policy.tasks[action.task_id].status, "assigned")


class TerminalOutcomeTests(unittest.IsolatedAsyncioTestCase):
    async def test_outcome_is_preserved_from_the_event_buffer(self):
        class Client:
            async def tool(self, name, arguments):
                return {"oldest": 1, "next": 1, "events": [
                    {"seq": 1, "event": "match", "change": "ended", "winner": "Computer",
                     "results": [{"slot": 0, "outcome": "lost"}]}]}

        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "run.jsonl")
            outcome = await terminal_outcome(Client(), 0, 0, journal, 5)
            journal.close()
            self.assertEqual(outcome, "lost")
            records = [json.loads(line) for line in (Path(directory) / "run.jsonl").read_text().splitlines()]
            self.assertIn("match_result", [record["kind"] for record in records])
            terminal = next(record for record in records if record["kind"] == "terminal_event")
            self.assertEqual(terminal["data"]["outcome"], "lost")

    async def test_outcome_stays_unknown_when_the_buffer_is_lost(self):
        class Client:
            async def tool(self, name, arguments):
                raise MCPError("event buffer lost")

        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "run.jsonl")
            outcome = await terminal_outcome(Client(), 0, 0, journal, 5)
            journal.close()
            self.assertIsNone(outcome)
            records = [json.loads(line) for line in (Path(directory) / "run.jsonl").read_text().splitlines()]
            self.assertIn("match_result_unavailable", [record["kind"] for record in records])
            terminal = next(record for record in records if record["kind"] == "terminal_event")
            self.assertIsNone(terminal["data"]["outcome"])

    async def test_outcome_stays_unknown_when_engine_provides_no_result(self):
        class Client:
            async def tool(self, name, arguments):
                return {"oldest": 1, "next": 1, "events": [{"seq": 1, "event": "unit_destroyed"}]}

        with tempfile.TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "run.jsonl")
            outcome = await terminal_outcome(Client(), 0, 0, journal, 5)
            journal.close()
            self.assertIsNone(outcome)
            records = [json.loads(line) for line in (Path(directory) / "run.jsonl").read_text().splitlines()]
            terminal = next(record for record in records if record["kind"] == "terminal_event")
            self.assertIsNone(terminal["data"]["outcome"])


class BaselineChunksTests(unittest.TestCase):
    def test_chunks_default_to_scenario_chunks(self):
        self.assertEqual(baseline_chunks(argparse.Namespace(ticks=120, chunks=50)), 50)

    def test_until_game_over_uses_safety_cap(self):
        args = argparse.Namespace(ticks=480, chunks=100, until_game_over=True)
        self.assertEqual(baseline_chunks(args), UNTIL_GAME_OVER_TICKS // 480 + 1)
        args = argparse.Namespace(ticks=120, chunks=50, until_game_over=True)
        self.assertEqual(baseline_chunks(args), UNTIL_GAME_OVER_TICKS // 120 + 1)


class SitingRevisionFourTests(unittest.TestCase):
    """Revision-4 siting: footprint-exact features, shipyard shore reach and
    enemy-structure metal memory. Regressions from the 2026-12-26 control runs
    (The Pass 4fbd92c0, Ice Scream bd173a82): missing_build_order vanished
    build orders and no_available_site exhausted metal/shipyard sites."""

    def enemy_metal_catalog(self):
        types = [dict(record) for record in catalog()["types"]]
        types.append({"type": "CORMEX", "builds": [], "weapons": [], "speed": 0})
        return {"types": types}

    def channel_map_info(self):
        """2048x2048 map: dry land, a shallow shelf, a deep channel, shelf, land.

        The deep channel (cells x 10..21) fits a shipyard footprint, but the
        dry shore stands 320px from any footprint that fits: the shelf between
        them is water a constructor cannot wade (ARMCK MaxWaterDepth 25
        against the shelf and channel-edge depths). Revision 4 refuses to site
        there; older revisions keep the old behaviour for replay.
        """
        nx = nz = 32
        sea = 70

        def height(cx):
            if cx < 6 or cx > 25:
                return 100    # dry land
            if cx < 10 or cx > 21:
                return 50     # shelf: depth 20 -- water, but not deep
            return 0          # deep channel: depth 70

        heights = [height(cx) for cz in range(nz) for cx in range(nx)]
        return {"width": 2048, "height": 2048, "cell": 64, "cells_x": nx,
                "cells_z": nz, "sea": sea, "heights": heights,
                "metal": [{"x": 2, "z": 2, "amount": 400}]}

    def test_footprint_feature_check_revision_gating(self):
        # The Pass build-003 regression: ARMLAB (6x6 = 96px) was sited at
        # (810,240) with Tree5 at (848,272) -- 49px from the ordered point,
        # past the legacy 32px point clearance, but inside the snapped
        # footprint OA validates. The order vanished after the builder's walk
        # (missing_build_order). Revision 4 checks the real footprint;
        # revision 3 keeps the point clearance so recorded journals replay.
        data = {"width": 1024, "height": 512, "cell": 64, "cells_x": 16,
                "cells_z": 8, "sea": 0, "heights": [1] * (16 * 8), "metal": [],
                "features": [{"x": 848, "z": 272, "footprint_x": 1,
                              "footprint_z": 1, "name": "Tree5"}]}
        builder = unit(1, "ARMCOM", (100, 100))
        for revision, expected in ((3, True), (4, False)):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                policy.base = (560, 240)
                self.assertEqual(
                    policy._point_ok((810, 240), builder, [builder], [], False, "ARMLAB"),
                    expected)
        # A site with no feature under its footprint stays acceptable at 4.
        policy = BaselinePolicy(catalog(), data, siting_revision=4)
        policy.base = (560, 240)
        self.assertTrue(policy._point_ok((560, 490), builder, [builder], [], False, "ARMLAB"))

    def test_shipyard_shore_reach_revision_gating(self):
        # Ice Scream build-004 regression: the only deep water near the base
        # was a channel whose dry shore stood 168px from the footprint; the
        # constructor could not cross the shelf and every yard order failed or
        # wandered (missing_build_order x3, then no_available_site). Revision
        # 4 requires dry reachable ground within 128px of the footprint.
        data = self.channel_map_info()
        commander = unit(1, "ARMCOM", (200, 100))
        for revision, expected in ((3, True), (4, False)):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(naval_catalog(), data, siting_revision=revision)
                policy._ensure_roles([commander])
                self.assertTrue(policy.naval_enabled)
                point = policy._shipyard_point([commander], [], "ARMSY")
                if expected:
                    self.assertIsNotNone(point)
                    self.assertGreaterEqual(point[0], 10 * 64)
                else:
                    self.assertIsNone(point)

    def test_shipyard_shore_adjacent_site_stays_buildable(self):
        # Barrier Reef calibration: the proven yard site (run 8b84bf4e) had
        # dry reachable ground 112px from the footprint; the 128px shore reach
        # keeps coastal siting working at revision 4.
        data = water_map_info()
        commander = unit(1, "ARMCOM", (1200, 100))
        policy = BaselinePolicy(naval_catalog(), data, siting_revision=4)
        policy._ensure_roles([commander])
        point = policy._shipyard_point([commander], [], "ARMSY")
        self.assertIsNotNone(point)
        self.assertGreaterEqual(point[0], 1376)

    def test_shipyard_task_fails_at_once_without_a_reachable_shore(self):
        # The user-visible fix: the shipyard task fails in one decision
        # instead of burning three builder walks and blocking three sites.
        from autonomind.policy import BuildTask
        data = self.channel_map_info()
        commander = unit(1, "ARMCOM", (200, 100))
        policy = BaselinePolicy(naval_catalog(), data, siting_revision=4)
        policy._ensure_roles([commander])
        policy.sequence_index = len(policy.build_sequence)
        policy.tasks["build-001"] = BuildTask("build-001", "shipyard", "ARMSY", 0)
        decision = policy.decide(observation([commander], 0), {})
        task = next(t for t in decision.tasks if t["task_id"] == "build-001")
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["last_error"], "no_available_site")
        self.assertEqual(len(policy.blocked_points), 0)

    def test_shipyard_task_prefers_commander_at_revision_four(self):
        # Both completed yards in the recorded runs were raised by the
        # commander (ARMCOM wades 35); constructors (ARMCK wades 25) failed
        # every water-channel attempt. Revision 4 sends shipyard tasks to the
        # commander first; older revisions keep constructors first.
        from autonomind.policy import BuildTask
        data = water_map_info()
        commander = unit(1, "ARMCOM", (1200, 100))
        constructor = unit(2, "ARMCK", (1250, 150))
        for revision, expected_units in ((2, [2]), (4, [1])):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(naval_catalog(), data, siting_revision=revision)
                policy._ensure_roles([commander, constructor])
                policy.sequence_index = len(policy.build_sequence)
                policy.tasks["build-001"] = BuildTask("build-001", "shipyard", "ARMSY", 0)
                decision = policy.decide(observation([commander, constructor], 0), {})
                yard = next(a for a in decision.actions if a.arguments.get("type") == "ARMSY")
                self.assertEqual(yard.arguments["units"], expected_units)

    def test_enemy_structure_memory_skips_metal_site(self):
        # The Pass build-006 regression: enemy CORMEX extractors took both of
        # the map's remaining metal veins while builders marched to them; the
        # visible-enemy check missed the sites between sightings and the
        # orders failed at the occupied plots. Revision 4 remembers static
        # enemy positions and skips metal sites near a hold even when the
        # structure is not visible.
        data = map_info()
        commander = unit(1, "ARMCOM", (400, 400))
        enemy = unit(2, "CORMEX", (416, 416), owner=1)
        policy = BaselinePolicy(self.enemy_metal_catalog(), data, siting_revision=4)
        policy._ensure_roles([commander])
        policy.decide(observation([commander, enemy], 0), {})
        self.assertIn((416, 416), policy._enemy_holds)
        # The held site is skipped with no enemies visible now; the next vein
        # (384px away, past the 192px contested radius) is still returned.
        point = policy._metal_point(policy.base, "ARMMEX", [commander], [], None)
        self.assertEqual(point, (416, 800))
        # Revision 2 has no memory: the nearest site is returned regardless.
        legacy = BaselinePolicy(self.enemy_metal_catalog(), data, siting_revision=2)
        legacy._ensure_roles([commander])
        self.assertEqual(legacy._metal_point(legacy.base, "ARMMEX", [commander], [], None),
                         (416, 416))
        # The hold expires after the memory window.
        policy.decide(observation([commander], 9600), {})
        self.assertNotIn((416, 416), policy._enemy_holds)
        self.assertEqual(policy._metal_point(policy.base, "ARMMEX", [commander], [], None),
                         (416, 416))

    def test_assigned_metal_task_resets_when_enemy_takes_the_site(self):
        # The Pass build-006 regression, second half: while the builder
        # marched to a vein, an enemy CORMEX was raised on the ordered plot.
        # OA cannot kick an enemy off a plot, so the order would fail after
        # the blocked wait; revision 4 resets the task as soon as the enemy
        # structure is seen on the site, saving the builder's walk.
        data = map_info()
        commander = unit(1, "ARMCOM", (400, 400))
        policy = BaselinePolicy(self.enemy_metal_catalog(), data, siting_revision=4)
        first = policy.decide(observation([commander], 0), {})
        action = next(a for a in first.actions if a.arguments.get("kind") == "build")
        point = tuple(action.arguments["point"])
        queues = {1: {"primary": [build_order("ARMMEX", point)]}}
        enemy = unit(2, "CORMEX", point, owner=1)
        second = policy.decide(observation([commander, enemy], 120), queues)
        task = next(t for t in second.tasks if t["task_id"] == action.task_id)
        self.assertEqual(task["last_error"], "site_blocked_by_enemy")
        self.assertEqual(task["status"], "pending")
        self.assertIn(point, policy.blocked_points)
        self.assertTrue(any("enemy structure" in note for note in second.notes))
        # Revision 2 keeps the old behaviour: the order stays until OA drops it.
        legacy = BaselinePolicy(self.enemy_metal_catalog(), data, siting_revision=2)
        first2 = legacy.decide(observation([commander], 0), {})
        action2 = next(a for a in first2.actions if a.arguments.get("kind") == "build")
        point2 = tuple(action2.arguments["point"])
        queues2 = {1: {"primary": [build_order("ARMMEX", point2)]}}
        enemy2 = unit(2, "CORMEX", point2, owner=1)
        second2 = legacy.decide(observation([commander, enemy2], 120), queues2)
        task2 = next(t for t in second2.tasks if t["task_id"] == action2.task_id)
        self.assertEqual(task2["status"], "assigned")


class StrategyRevisionSevenTests(unittest.TestCase):
    """Revision-7 strategy behaviour: commander idle work stays near the base,
    a drained metal reserve expands extraction, and army attack/guard orders
    are batched per group. Regressions from the Ice Scream LLM losses
    (af8230bd, fb56e33a, 420a6b12): the commander drifted into enemy territory
    on repair/reclaim chains and died (the match-ending loss condition) three
    times, the fixed 3-extractor economy left production metal-limited for the
    whole match, and single-unit attack orders trickled the army into piecemeal
    fights. Revisions 1-6 keep their recorded behaviour for replay."""

    def test_commander_repair_stays_near_base_revision_seven(self):
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(5, "ARMCK", (1500, 1500))
        far = unit(9, "ARMPW", (1400, 1400))    # ~1843px from the base
        near = unit(8, "ARMPW", (300, 140))     # ~200px from the base
        far["health"], near["health"] = 50, 250
        own = [commander, constructor, far, near]
        for revision in (6, 7):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), map_info(), siting_revision=revision)
                policy._ensure_roles(own)
                policy._prev_health = {8: 300, 9: 300}
                actions: list = []
                policy._idle_builder_work(own, {1: commander, 5: constructor}, set(), {}, actions)
                repairs = {a.arguments["units"][0]: a.arguments["target"]
                           for a in actions if a.arguments.get("kind") == "repair"}
                if revision >= 7:
                    # The commander refuses the distant most-damaged unit; the
                    # constructor takes it instead.
                    self.assertEqual(repairs.get(1), 8)
                    self.assertEqual(repairs.get(5), 9)
                else:
                    # Legacy: the commander walks out to the most damaged unit.
                    self.assertEqual(repairs.get(1), 9)
                    self.assertEqual(repairs.get(5), 8)

    def test_commander_reclaim_stays_near_base_revision_seven(self):
        data = dict(map_info())
        data["features"] = [{"x": 1400, "z": 1400, "footprint_x": 2, "footprint_z": 2,
                             "name": "Tree5"}]
        for revision in (6, 7):
            with self.subTest(revision=revision):
                # Fresh units per revision: _ensure_roles takes the base from
                # the commander's start position, before any drift.
                commander = unit(1, "ARMCOM", (100, 100))
                constructor = unit(5, "ARMCK", (1368, 1440))
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                policy._ensure_roles([commander])
                # Drifted far from the base (repair chain or an old order), the
                # feature is inside his reclaim radius but ~1840px from base.
                commander["position"] = [1368, 0, 1432]
                actions: list = []
                policy._idle_builder_work([commander, constructor],
                                          {1: commander, 5: constructor}, set(), {}, actions)
                reclaims = {a.arguments["units"][0] for a in actions
                            if a.arguments.get("kind") == "reclaim"}
                if revision >= 7:
                    self.assertNotIn(1, reclaims)
                    self.assertIn(5, reclaims)
                else:
                    self.assertIn(1, reclaims)
                    self.assertIn(5, reclaims)

    def idle_work_at_factory_exit(self, revision, centers, include_constructor=False):
        data = dict(map_info())
        # map.info records a feature's corner, rather than its center.
        data["features"] = [{"x": x - 8, "z": z - 8, "footprint_x": 1,
                             "footprint_z": 1, "name": "Tree"} for x, z in centers]
        commander = unit(1, "ARMCOM", (100, 100))
        policy = BaselinePolicy(catalog(), data, siting_revision=revision)
        policy._ensure_roles([commander])
        commander["position"] = [1100, 0, 100]
        factory = unit(4, "ARMLAB", (1140, 100))
        own = [commander, factory]
        builders = {1: commander}
        if include_constructor:
            constructor = unit(5, "ARMCK", (1100, 110))
            own.append(constructor)
            builders[5] = constructor
        actions = []
        policy._idle_builder_work(own, builders, set(), {}, actions)
        return {a.arguments["units"][0]: (a.arguments["kind"], a.arguments["point"])
                for a in actions}

    def test_out_of_home_reclaim_does_not_block_factory_exit_revision_seven(self):
        # The feature is outside the factory clearance and inside reclaim
        # range, but outside the commander's permitted home work radius.
        for revision, expected in ((6, ("reclaim", [1280, 100])),
                                   (7, ("move", [948, 100]))):
            with self.subTest(revision=revision):
                self.assertEqual(self.idle_work_at_factory_exit(revision, [(1280, 100)]),
                                 {1: expected})

    def test_commander_chooses_nearest_eligible_reclaim_revision_seven(self):
        # The nearest feature is forbidden; the second-nearest is legal.
        for revision, expected in ((6, ("reclaim", [1280, 100])),
                                   (7, ("reclaim", [900, 100]))):
            with self.subTest(revision=revision):
                self.assertEqual(self.idle_work_at_factory_exit(
                    revision, [(1280, 100), (900, 100)]), {1: expected})

    def test_commander_reclaim_filter_does_not_limit_constructor_revision_seven(self):
        actions = self.idle_work_at_factory_exit(7, [(1280, 100)], include_constructor=True)
        self.assertEqual(actions, {1: ("move", [948, 100]), 5: ("reclaim", [1280, 100])})

    def test_commander_recalls_from_repair_target_that_moved_out_revision_seven(self):
        # Review regression: the repair check guards only NEW orders; a target
        # that walks past the work radius leaves its order in OA's queue and
        # the commander keeps chasing it. Revision 7 recalls him to the base;
        # revision 6 keeps the old behaviour for replay. The unrestricted
        # constructor is never recalled.
        commander = unit(1, "ARMCOM", (200, 200))
        constructor = unit(3, "ARMCK", (260, 260))
        target = unit(14, "ARMPW", (2400, 2400))
        own = [commander, constructor, target]
        queues = {1: {"primary": [{"kind": "RepairUnit", "target": 14}], "secondary": []}}
        for revision in (6, 7):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), map_info(), siting_revision=revision)
                policy._ensure_roles([commander])
                actions: list = []
                policy._idle_builder_work(own, {1: commander, 3: constructor}, set(), queues, actions)
                moves = [a for a in actions if a.arguments.get("kind") == "move"]
                if revision >= 7:
                    self.assertEqual(len(moves), 1)
                    self.assertEqual(moves[0].arguments["units"], [1])
                    self.assertEqual(moves[0].arguments["point"], [200, 200])
                    self.assertIn("recall", moves[0].reason)
                else:
                    self.assertEqual(actions, [])

    def test_recall_never_overwrites_construction_or_defence_orders(self):
        # Review constraint: the stale-repair recall must not overwrite
        # assigned construction (a build order) or defence/active orders.
        commander = unit(1, "ARMCOM", (200, 200))
        target = unit(14, "ARMPW", (2400, 2400))
        own = [commander, target]
        repair = {"kind": "RepairUnit", "target": 14}
        cases = {
            "construction": {"kind": "MobileBuild", "build": "ARMMEX", "point": [416, 416]},
            "evasion": {"kind": "Move", "point": [300, 200]},
            "attack": {"kind": "Attack", "target": 50},
            "guard": {"kind": "Guard", "target": 1},
        }
        policy = BaselinePolicy(catalog(), map_info(), siting_revision=7)
        policy._ensure_roles([commander])
        for name, active in cases.items():
            with self.subTest(case=name):
                queues = {1: {"primary": [active, repair], "secondary": []}}
                actions: list = []
                policy._idle_builder_work(own, {1: commander}, set(), queues, actions)
                self.assertEqual([a for a in actions if a.arguments.get("kind") == "move"], [])

    def test_commander_reclaim_prefers_feature_inside_work_radius_revision_seven(self):
        # Review regression without factory-exit interference: the nearest
        # feature can sit outside the work radius while another lies inside;
        # revision 7 picks the inside one instead of skipping the work,
        # revision 6 reclaims the nearest.
        data = dict(map_info())
        data["features"] = [
            {"x": 1400, "z": 200, "footprint_x": 2, "footprint_z": 2, "name": "Tree5"},   # centre (1416,216)
            {"x": 1084, "z": 184, "footprint_x": 2, "footprint_z": 2, "name": "Rock01"},  # centre (1100,200)
        ]
        for revision in (6, 7):
            with self.subTest(revision=revision):
                commander = unit(1, "ARMCOM", (200, 200))
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                policy._ensure_roles([commander])
                commander["position"] = [1400, 0, 200]  # drifted past the radius
                actions: list = []
                policy._idle_builder_work([commander], {1: commander}, set(), {}, actions)
                reclaims = [a for a in actions if a.arguments.get("kind") == "reclaim"]
                self.assertEqual(len(reclaims), 1)
                if revision >= 7:
                    self.assertEqual(reclaims[0].arguments["point"], [1100, 200])
                else:
                    self.assertEqual(reclaims[0].arguments["point"], [1416, 216])

    def test_reactive_metal_expansion_revision_seven(self):
        data = dict(map_info())
        data["metal"] = [{"x": 6, "z": 6, "amount": 400}, {"x": 6, "z": 12, "amount": 400},
                         {"x": 12, "z": 6, "amount": 400}, {"x": 20, "z": 20, "amount": 400}]
        commander = unit(1, "ARMCOM", (100, 100))
        lab = unit(2, "ARMLAB", (300, 300))
        mexes = [unit(10 + i, "ARMMEX", (500 + 100 * i, 500)) for i in range(3)]
        own = [commander, lab] + mexes
        obs = observation(own, tick=1000)
        obs["economy"] = {"metal": {"amount": 100, "storage": 1000, "income": 5, "expense": 5},
                          "energy": {"amount": 1000, "storage": 1000, "income": 100, "expense": 50}}
        for revision in (6, 7):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                policy._ensure_roles(own)
                policy._reactive_metal(1000, own, obs, [])
                metals = [t for t in policy.tasks.values() if t.role == "metal"]
                if revision >= 7:
                    self.assertEqual(len(metals), 1)
                    self.assertEqual(metals[0].status, "pending")
                else:
                    self.assertEqual(metals, [])
        # The expansion stops at metal_target + _REACTIVE_METAL_EXTRA extractors.
        from autonomind.policy import _REACTIVE_METAL_EXTRA
        mexes6 = own + [unit(20 + i, "ARMMEX", (900 + 100 * i, 500))
                        for i in range(_REACTIVE_METAL_EXTRA)]
        policy = BaselinePolicy(catalog(), data, siting_revision=7)
        policy._ensure_roles(mexes6)
        policy._reactive_metal(1000, mexes6, obs, [])
        self.assertEqual([t for t in policy.tasks.values() if t.role == "metal"], [])
        # A healthy reserve does not trigger expansion.
        rich = observation(own, tick=1000)
        rich["economy"] = {"metal": {"amount": 900, "storage": 1000, "income": 5, "expense": 5},
                           "energy": {"amount": 1000, "storage": 1000, "income": 100, "expense": 50}}
        policy = BaselinePolicy(catalog(), data, siting_revision=7)
        policy._ensure_roles(own)
        policy._reactive_metal(1000, own, rich, [])
        self.assertEqual([t for t in policy.tasks.values() if t.role == "metal"], [])
        # Without a factory there is no army to feed.
        policy = BaselinePolicy(catalog(), data, siting_revision=7)
        own_no_lab = [commander] + mexes
        policy._ensure_roles(own_no_lab)
        policy._reactive_metal(1000, own_no_lab, obs, [])
        self.assertEqual([t for t in policy.tasks.values() if t.role == "metal"], [])

    def test_reactive_metal_fires_inside_decide_revision_seven(self):
        # Integration: once the fixed sequence is saturated on metal (three
        # extractors complete) and the reserve is drained, decide() queues the
        # reactive extractor through _reactive_economy.
        data = dict(map_info())
        data["metal"] = [{"x": 6, "z": 6, "amount": 400}, {"x": 6, "z": 12, "amount": 400},
                         {"x": 12, "z": 6, "amount": 400}, {"x": 20, "z": 20, "amount": 400}]
        commander = unit(1, "ARMCOM", (100, 100))
        lab = unit(2, "ARMLAB", (300, 300))
        ck = unit(11, "ARMCK", (200, 200))
        mexes = [unit(10 + i, "ARMMEX", (500 + 100 * i, 500)) for i in range(3)]
        own = [commander, lab, ck] + mexes
        obs = observation(own, tick=5000)
        obs["economy"] = {"metal": {"amount": 100, "storage": 1000, "income": 5, "expense": 5},
                          "energy": {"amount": 1000, "storage": 1000, "income": 100, "expense": 50}}
        for revision in (6, 7):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                decision = policy.decide(obs, {})
                metals = [t for t in decision.tasks if t["role"] == "metal"]
                if revision >= 7:
                    self.assertEqual(len(metals), 1)
                    self.assertIn(metals[0]["status"], ("pending", "assigned"))
                else:
                    self.assertEqual(metals, [])

    def test_army_attack_orders_batched_revision_seven(self):
        commander = unit(1, "ARMCOM", (100, 100))
        army = [unit(2 + i, "ARMPW", (200 + 50 * i, 200)) for i in range(5)]
        enemy = unit(50, "CORTHUD", (600, 600), owner=1)
        own = [commander] + army
        for revision in (6, 7):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), map_info(), siting_revision=revision)
                policy._ensure_roles(own)
                actions = policy._scout_and_army(own, [enemy], [], {}, set())
                attacks = [a for a in actions if a.arguments.get("kind") == "attack"]
                if revision >= 7:
                    self.assertEqual(len(attacks), 1)
                    self.assertEqual(sorted(attacks[0].arguments["units"]), [3, 4, 5, 6])
                    self.assertEqual(attacks[0].arguments["target"], 50)
                else:
                    self.assertEqual([sorted(a.arguments["units"]) for a in attacks],
                                     [[3], [4], [5], [6]])

    def test_small_army_guard_orders_batched_revision_seven(self):
        commander = unit(1, "ARMCOM", (100, 100))
        army = [unit(2 + i, "ARMPW", (200 + 50 * i, 200)) for i in range(5)]
        own = [commander] + army
        for revision in (6, 7):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), map_info(), siting_revision=revision)
                policy.config["attack_group"] = 8  # below the group size: guard
                policy._ensure_roles(own)
                actions = policy._scout_and_army(own, [], [], {}, set())
                guards = [a for a in actions if a.arguments.get("kind") == "guard"]
                if revision >= 7:
                    self.assertEqual(len(guards), 1)
                    self.assertEqual(sorted(guards[0].arguments["units"]), [3, 4, 5, 6])
                else:
                    self.assertEqual([sorted(a.arguments["units"]) for a in guards],
                                     [[3], [4], [5], [6]])


class StrategyRevisionEightTests(unittest.TestCase):
    """Revision 8: under-fire construction handling (Ice Scream 42dcf2bd
    build-018 / 8c4f74a1 build-014). The commander evade move is
    append=false, so it cancels a live build order; revision 7 charged every
    such wipe as missing_build_order -- an attempt burned and a good site
    blacklisted, twice per battle while the assault continued. Revision 8
    holds the task for a bounded pause, retries the site for free (bounded),
    walks an idle far commander home, prefers enemy-free shelf-clean shipyard
    water, and stops marking builders lost on the post-death empty
    observation. Revisions 1-7 keep their recorded behaviour."""

    def metal_policy(self, revision, commander_pos=(500, 500)):
        data = dict(map_info())
        data["metal"] = [{"x": 6, "z": 6, "amount": 400}, {"x": 12, "z": 6, "amount": 400}]
        commander = unit(1, "ARMCOM", commander_pos)
        policy = BaselinePolicy(catalog(), data, siting_revision=revision)
        policy._ensure_roles([commander])
        return policy, commander

    def assign_metal_task(self, policy, commander, point, tick, order_tick):
        task = BuildTask("build-001", "metal", "ARMMEX", 0)
        task.status, task.builder_id, task.point = "assigned", 1, point
        task.attempts, task.order_tick, task.updated_tick = 1, order_tick, tick
        policy.tasks["build-001"] = task
        return task

    def test_self_wiped_build_order_holds_then_retries_free_revision_eight(self):
        # 42dcf2bd build-018 regression through the full decide() cycle: the
        # evade move cancels the build order under fire; revision 8 holds the
        # task for the bounded pause, then retries the SAME site for free --
        # no missing_build_order, no blacklisted site, no burned attempt.
        policy, commander = self.metal_policy(8)
        site = policy.metal[0]
        task = self.assign_metal_task(policy, commander, site, 1000, 1000)
        enemy = unit(50, "CORTHUD", (560, 500), owner=1)  # inside the danger radius
        build_q = {1: {"primary": [build_order("ARMMEX", site)], "secondary": []}}
        # t=1120: the evade fires while the build order is still in the queue.
        decision = policy.decide(observation([commander, enemy], tick=1120), build_q)
        evades = [a for a in decision.actions if a.arguments.get("kind") == "move"
                  and a.arguments.get("units") == [1]]
        self.assertEqual(len(evades), 1)  # the defence move that cancels the order
        self.assertEqual(policy._defense_wipes.get(1), 1120)
        self.assertEqual(task.status, "assigned")
        # t=1240: the order is gone (the evade applied), the threat still near:
        # the task is held for the bounded pause, not failed.
        moved_commander = unit(1, "ARMCOM", (320, 500))  # the evade moved him
        evade_q = {1: {"primary": [{"kind": "Move", "point": [260, 0, 500]}], "secondary": []}}
        decision = policy.decide(observation([moved_commander, enemy], tick=1240), evade_q)
        self.assertEqual(task.status, "assigned")
        self.assertEqual(task.point, site)
        self.assertIsNone(task.last_error)
        # t=1840: the pause expired (720 > 600) and the threat is gone: the
        # free retry returns the task to the queue; the point is dropped so
        # the retry re-sites through the full validation instead of walking
        # into a possibly stale coordinate, and the attempt is given back.
        calm_q = {1: {"primary": [], "secondary": []}}
        decision = policy.decide(observation([moved_commander], tick=1840), calm_q)
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.last_error, "order_wiped_by_defense")
        self.assertIsNone(task.point)
        self.assertNotIn(site, policy.blocked_points)
        self.assertEqual(task.attempts, 0)  # the wipe did not burn an attempt
        # t=1960: the site is re-issued for free (the attempt grows only with
        # the new order, exactly as a fresh assignment would).
        decision = policy.decide(observation([moved_commander], tick=1960), calm_q)
        self.assertEqual(task.status, "assigned")
        self.assertEqual(task.point, site)  # re-sited to the same clean site
        self.assertEqual(task.builder_id, 1)
        self.assertEqual(task.attempts, 1)  # net-zero across the free cycle
        self.assertEqual(task.order_tick, 1960)
        builds = [a for a in decision.actions if a.arguments.get("kind") == "build"]
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0].arguments["point"], list(site))

    def test_self_wipe_attribution_needs_the_order_in_the_queue_at_the_evade(self):
        # An order OA already dropped is not a self-wipe: when the build order
        # is absent from the queue at the evade tick, the wipe is not recorded
        # and the normal missing_build_order accounting applies.
        policy, commander = self.metal_policy(8)
        site = policy.metal[0]
        task = self.assign_metal_task(policy, commander, site, 1000, 1000)
        enemy = unit(50, "CORTHUD", (560, 500), owner=1)
        # The queue holds no build order at the evade tick (OA dropped it).
        policy.decide(observation([commander, enemy], tick=1120),
                      {1: {"primary": [{"kind": "Standby"}], "secondary": []}})
        self.assertNotIn(1, policy._defense_wipes)
        # Threat gone, order still absent: normal missing_build_order.
        decision = policy.decide(observation([commander], tick=1240),
                                 {1: {"primary": [], "secondary": []}})
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.last_error, "missing_build_order")
        self.assertIn(site, policy.blocked_points)

    def test_self_wipe_limit_resumes_normal_accounting_revision_eight(self):
        # Past _SELF_WIPE_LIMIT free retries the pause expiry falls through to
        # the normal missing_build_order path: the site is blacklisted and the
        # task can fail -- construction never loops or halts forever.
        from autonomind.policy import _SELF_WIPE_LIMIT
        policy, commander = self.metal_policy(8)
        site = policy.metal[0]
        # updated_tick stays fresh so the stall backstop does not fire before
        # the self-wipe accounting is reached.
        task = self.assign_metal_task(policy, commander, site, 1150, 400)
        policy._defense_wipes[1] = 500
        policy._self_wipes["build-001"] = _SELF_WIPE_LIMIT
        decision = policy.decide(observation([commander], tick=1200),
                                 {1: {"primary": [], "secondary": []}})
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.last_error, "missing_build_order")
        self.assertIn(site, policy.blocked_points)

    def test_self_wipe_free_retries_not_charged_revision_eight(self):
        # Review regression: "free" retries must not exhaust max_build_attempts.
        # _issue_build charges one attempt per re-issue; the wipe branch gives
        # it back (the defer() precedent), so the charged counter stays flat
        # across free retries. Past the limit the normal accounting charges
        # again and the task fails once the budget is spent -- bounded, never
        # looping or halting forever.
        from autonomind.policy import _SELF_WIPE_LIMIT
        policy, commander = self.metal_policy(8)
        site = policy.metal[0]
        task = self.assign_metal_task(policy, commander, site, 900, 900)
        calm_q = {1: {"primary": [], "secondary": []}}
        tick = 1000
        for cycle in range(_SELF_WIPE_LIMIT):
            # A defence move wiped the order 700 ticks ago (pause expired).
            policy._defense_wipes[1] = tick - 700
            task.status, task.builder_id, task.point = "assigned", 1, site
            task.order_tick = tick - 800
            task.updated_tick = tick - 100  # stall backstop quiet
            decision = policy.decide(observation([commander], tick), calm_q)
            self.assertEqual(task.status, "pending")
            self.assertEqual(task.last_error, "order_wiped_by_defense")
            self.assertEqual(task.attempts, 0)  # charged back: 1 - 1
            self.assertIsNone(task.point)  # no stale coordinates kept
            self.assertNotIn(site, policy.blocked_points)
            self.assertEqual(policy._self_wipes["build-001"], cycle + 1)
            # The re-issue re-sites the clean site and restores the attempt
            # (net-zero across the free cycle).
            decision = policy.decide(observation([commander], tick + 120), calm_q)
            self.assertEqual(task.status, "assigned")
            self.assertEqual(task.attempts, 1)
            self.assertEqual(task.point, site)
            tick += 1000
        # Past the limit the same wipe is charged: the site is blacklisted and
        # the normal missing_build_order accounting applies.
        policy._defense_wipes[1] = tick - 700
        task.order_tick = tick - 800
        task.updated_tick = tick - 100
        decision = policy.decide(observation([commander], tick), calm_q)
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.last_error, "missing_build_order")
        self.assertIn(site, policy.blocked_points)
        self.assertEqual(task.attempts, 1)  # the wipe itself does not charge
        # With the attempt budget spent, the charged wipe fails the task.
        task.status, task.builder_id, task.point = "assigned", 1, site
        task.attempts = policy.config["max_build_attempts"]
        task.order_tick = tick - 800
        task.updated_tick = tick - 100
        policy._defense_wipes[1] = tick - 700
        decision = policy.decide(observation([commander], tick + 200), calm_q)
        self.assertEqual(task.status, "failed")
        self.assertEqual(task.last_error, "missing_build_order")

    def test_refused_or_deferred_defence_move_is_not_a_self_wipe_revision_eight(self):
        # Review regression: the wipe record is formed from the defence action,
        # but OA may refuse it or the step budget may defer it. A move that
        # never applied cannot have cancelled the build order: the record is
        # dropped (defer/reject), and the order keeps its normal attribution.
        for outcome in ("deferred", "refused"):
            with self.subTest(outcome=outcome):
                policy, commander = self.metal_policy(8)
                site = policy.metal[0]
                task = self.assign_metal_task(policy, commander, site, 900, 900)
                enemy = unit(50, "CORTHUD", (560, 500), owner=1)
                build_q = {1: {"primary": [build_order("ARMMEX", site)], "secondary": []}}
                # t=1000: the evade is formed while the order is live -> recorded.
                decision = policy.decide(observation([commander, enemy], tick=1000), build_q)
                self.assertEqual(policy._defense_wipes.get(1), 1000)
                evade = next(a for a in decision.actions
                             if a.arguments.get("kind") == "move" and a.arguments.get("units") == [1])
                # The move never applied: defer (step budget) or refuse (OA).
                if outcome == "deferred":
                    policy.defer(evade)
                else:
                    policy.reject(evade, "the order was refused")
                self.assertNotIn(1, policy._defense_wipes)
                # t=1120: the order is still in the queue (the move did not
                # cancel it); nothing to reconcile.
                policy.decide(observation([commander], tick=1120), build_q)
                self.assertEqual(task.status, "assigned")
                self.assertIsNone(task.last_error)
                # t=1240: the order vanished on its own (OA drop), no move in
                # the queue: normal missing_build_order accounting charges it.
                policy.decide(observation([commander], tick=1240),
                              {1: {"primary": [], "secondary": []}})
                self.assertEqual(task.last_error, "missing_build_order")
                self.assertIn(site, policy.blocked_points)

    def test_deferred_build_order_does_not_drop_wipe_record_revision_eight(self):
        # The cancel hook guards on the action kind: a deferred build order is
        # not a defence move and must not drop the record of a real wipe.
        from autonomind.policy import Action
        policy, commander = self.metal_policy(8)
        site = policy.metal[0]
        self.assign_metal_task(policy, commander, site, 900, 900)
        policy._defense_wipes[1] = 1000
        build_action = Action({"units": [1], "kind": "build", "type": "ARMMEX",
                               "point": [site[0], 0, site[1]], "append": False},
                              "build-001: metal", "build-001")
        policy.defer(build_action)
        self.assertEqual(policy._defense_wipes.get(1), 1000)

    def test_self_wipe_revision_seven_keeps_the_old_behaviour(self):
        # Replay compatibility: revision 7 charges the wiped order as
        # missing_build_order (attempt semantics and blacklist unchanged).
        policy, commander = self.metal_policy(7)
        site = policy.metal[0]
        task = self.assign_metal_task(policy, commander, site, 1000, 1000)
        enemy = unit(50, "CORTHUD", (560, 500), owner=1)
        policy.decide(observation([commander, enemy], tick=1120),
                      {1: {"primary": [build_order("ARMMEX", site)], "secondary": []}})
        self.assertNotIn(1, policy._defense_wipes)  # recording is revision-8 only
        decision = policy.decide(observation([commander], tick=1240),
                                 {1: {"primary": [], "secondary": []}})
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.last_error, "missing_build_order")
        self.assertIn(site, policy.blocked_points)

    def test_idle_commander_walks_home_revision_eight(self):
        # 42dcf2bd regression: the commander stood ~14500 ticks 2400px from
        # base after his shipyard task completed, then a new task pulled him
        # back through the assault. Revision 8 walks an idle far commander
        # home; revision 7 leaves him where he is.
        for revision in (7, 8):
            with self.subTest(revision=revision):
                policy, _ = self.metal_policy(revision)
                policy.base = (500, 500)
                far = unit(1, "ARMCOM", (3000, 3000))  # ~3535px from base
                actions: list = []
                policy._idle_builder_work([far], {1: far}, set(), {}, actions)
                moves = [a for a in actions if a.arguments.get("kind") == "move"]
                if revision >= 8:
                    self.assertEqual(len(moves), 1)
                    self.assertEqual(moves[0].arguments["point"], [500, 500])
                    self.assertIn("returns to base", moves[0].reason)
                else:
                    self.assertEqual(moves, [])

    def test_idle_commander_recall_is_bounded_and_prioritised_revision_eight(self):
        policy, _ = self.metal_policy(8)
        policy.base = (500, 500)
        # Inside the work radius: no recall.
        near = unit(1, "ARMCOM", (1200, 700))  # ~728px from base
        actions: list = []
        policy._idle_builder_work([near], {1: near}, set(), {}, actions)
        self.assertEqual([a for a in actions if a.arguments.get("kind") == "move"], [])
        # A move already in the queue: the recall is not re-issued (no loop).
        far = unit(1, "ARMCOM", (3000, 3000))
        actions = []
        queues = {1: {"primary": [{"kind": "Move", "point": [2900, 0, 3000]}], "secondary": []}}
        policy._idle_builder_work([far], {1: far}, set(), queues, actions)
        self.assertEqual([a for a in actions if a.arguments.get("kind") == "move"], [])
        # Assigned to construction: defence/build orders keep priority.
        actions = []
        policy._idle_builder_work([far], {1: far}, {1}, {}, actions)
        self.assertEqual(actions, [])

    def shelf_margin_maps(self):
        """Two-grid map for the shelf-margin regression (8c4f74a1 build-014).

        The 48px metal grid carries two deep-water blocks: cells (27-29,
        17-19) around P=(1368,888) and cells (35-37, 25-27) around
        P2=(1752,1272). The recorded 64px elevation grid carries two deep
        water regions -- cells (20-23, 11-16) under P and cells (25-29,
        17-22) under P2 -- so the snapped footprint windows of both sites
        sample deep (P: cells 20-22 x 13-14; P2: cells 26-28 x 19-20) and
        revision 5 accepts both. But the shelf cell (21,15)=36 sits inside
        P's expanded margin window (cells 20-22 x 12-15) and outside its
        revision-5 window: P hugs the shelf, P2 sits in open water. It
        mirrors the confirmed failure: OA validated P's plots only after the
        builder's walk and dropped the order where the commander stopped on
        the shelf (heights 36..58 against the sea-30 threshold).
        """
        sea = 55
        metal_heights = [100] * (64 * 64)
        for cz in range(17, 20):
            for cx in range(27, 30):
                metal_heights[cz * 64 + cx] = 0
        for cz in range(25, 28):
            for cx in range(35, 38):
                metal_heights[cz * 64 + cx] = 0
        metal = {"width": 3072, "height": 3072, "cell": 48, "cells_x": 64,
                 "cells_z": 64, "sea": sea, "heights": metal_heights, "metal": []}
        terrain_heights = [100] * (48 * 48)
        for cz in range(11, 17):
            for cx in range(20, 24):
                terrain_heights[cz * 48 + cx] = 0
        for cz in range(17, 23):
            for cx in range(25, 30):
                terrain_heights[cz * 48 + cx] = 0
        terrain_heights[15 * 48 + 21] = 36  # the shelf beside P, outside the rev5 window
        terrain = {"width": 3072, "height": 3072, "cell": 64, "cells_x": 48,
                   "cells_z": 48, "sea": sea, "heights": terrain_heights, "metal": []}
        return metal, terrain

    def test_shipyard_point_avoids_the_shelf_revision_eight(self):
        # Revision 8 prefers the shelf-clean site P2 over the nearer
        # shelf-hugging P; revision 7 (and revision 5) still site P, so older
        # journals replay unchanged.
        metal, terrain = self.shelf_margin_maps()
        picks = {}
        for revision in (5, 7, 8):
            policy = BaselinePolicy(naval_catalog(), metal, terrain=terrain,
                                    siting_revision=revision)
            policy.base = (1200, 900)
            picks[revision] = policy._shipyard_point([], [], "ARMSY")
        self.assertEqual(picks[5], (1368, 888))   # rev5 window is clean at P
        self.assertEqual(picks[7], (1368, 888))   # rev7 keeps the old siting
        self.assertEqual(picks[8], (1752, 1272))  # rev8 prefers the clean P2

    def test_shipyard_point_shelf_margin_falls_back_to_revision_seven(self):
        # The margin is a preference, not a hard requirement: with only the
        # shelf-hugging site available, revision 8 sites it instead of
        # refusing the yard outright.
        metal, terrain = self.shelf_margin_maps()
        # Remove the clean block from both grids so only P remains.
        for cz in range(25, 28):
            for cx in range(35, 38):
                metal["heights"][cz * 64 + cx] = 100
        for cz in range(17, 23):
            for cx in range(25, 30):
                terrain["heights"][cz * 48 + cx] = 100
        policy = BaselinePolicy(naval_catalog(), metal, terrain=terrain, siting_revision=8)
        policy.base = (1200, 900)
        self.assertEqual(policy._shipyard_point([], [], "ARMSY"), (1368, 888))

    def test_shipyard_point_prefers_enemy_free_site_revision_eight(self):
        # The metal siting's contested rule for shipyards: a visible enemy
        # near the best water cell loses to a clean cell (revision 8), while
        # revision 7 sites the contested cell as before.
        data = water_map_info()
        commander = unit(1, "ARMCOM", (1200, 100))
        enemy = unit(50, "CORSUB", (1400, 96), owner=1)  # on the nearest water cell
        picks = {}
        for revision in (7, 8):
            policy = BaselinePolicy(naval_catalog(), data, siting_revision=revision)
            policy._ensure_roles([commander])
            picks[revision] = policy._shipyard_point([commander], [], "ARMSY", [enemy])
        self.assertEqual(picks[7], (1376, 96))  # rev7 ignores the enemy
        self.assertNotEqual(picks[8], (1376, 96))
        self.assertGreater(policy._distance(picks[8], (1400, 96)), 192 ** 2)

    def test_shipyard_point_contested_fallback_keeps_the_yard_revision_eight(self):
        # When every water cell is contested, the fallback passes keep the
        # revision-7 site instead of failing the yard for want of clean water.
        heights = [0 if 20 <= cx <= 22 and 10 <= cz <= 12 else 100
                   for cz in range(32) for cx in range(32)]
        data = {"width": 2048, "height": 2048, "cell": 64, "cells_x": 32,
                "cells_z": 32, "sea": 70, "heights": heights, "metal": []}
        commander = unit(1, "ARMCOM", (1200, 100))
        enemy = unit(50, "CORSUB", (1376, 736), owner=1)  # on the only site
        policy = BaselinePolicy(naval_catalog(), data, siting_revision=8)
        policy._ensure_roles([commander])
        self.assertEqual(policy._shipyard_point([commander], [], "ARMSY", [enemy]),
                         (1376, 736))

    def test_shipyard_point_revision_eight_keeps_open_water_sites(self):
        # No false rejections on open water: revision 8 sites exactly what
        # revision 7 sites when the water is deep and enemy-free.
        data = water_map_info()
        commander = unit(1, "ARMCOM", (1200, 100))
        picked = []
        for revision in (7, 8):
            policy = BaselinePolicy(naval_catalog(), data, siting_revision=revision)
            policy._ensure_roles([commander])
            picked.append(policy._shipyard_point([commander], [], "ARMSY"))
        self.assertEqual(picked[0], picked[1])
        self.assertIsNotNone(picked[0])

    def test_empty_observation_does_not_mark_builder_lost_revision_eight(self):
        # 8c4f74a1 regression: the post-death snapshot reports units=[] while
        # game_over has not flipped yet; revision 7 marked the assigned
        # builder lost (a false error -- the builder was alive at full
        # health), revision 8 skips the reconciliation entirely.
        commander = unit(1, "ARMCOM", (100, 100))
        for revision in (7, 8):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), map_info(), siting_revision=revision)
                policy._ensure_roles([commander])
                task = BuildTask("build-014", "shipyard", "ARMSY", 0)
                task.status, task.builder_id, task.point = "assigned", 13, (5016, 6984)
                policy.tasks["build-014"] = task
                notes: list = []
                policy._reconcile(84000, [], notes)
                if revision >= 8:
                    self.assertEqual(notes, [])
                    self.assertEqual(task.status, "assigned")
                    self.assertIsNone(task.last_error)
                else:
                    self.assertEqual(task.last_error, "builder_lost")
                    self.assertEqual(task.status, "pending")

    def test_reconcile_still_marks_real_builder_lost_revision_eight(self):
        # The empty-observation skip must not hide a genuine loss: with own
        # units present and the builder gone, builder_lost still fires.
        commander = unit(1, "ARMCOM", (100, 100))
        other = unit(2, "ARMMEX", (300, 300))
        policy = BaselinePolicy(catalog(), map_info(), siting_revision=8)
        policy._ensure_roles([commander])
        task = BuildTask("build-001", "metal", "ARMMEX", 0)
        task.status, task.builder_id, task.point = "assigned", 13, (416, 416)
        policy.tasks["build-001"] = task
        notes: list = []
        policy._reconcile(1000, [commander, other], notes)
        self.assertEqual(task.last_error, "builder_lost")
        self.assertEqual(task.status, "pending")
        self.assertTrue(any("builder lost" in note for note in notes))


class StrategyRevisionNineTests(unittest.TestCase):
    """Revision 9 keeps every builder's idle work near the base."""

    def test_constructor_repairs_only_near_base_revision_nine(self):
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(5, "ARMCK", (120, 100))
        near = unit(8, "ARMPW", (300, 140))
        far = unit(9, "ARMPW", (1400, 1400))
        near["health"], far["health"] = 200, 50
        own = [commander, constructor, near, far]
        for revision in (8, 9):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), map_info(), siting_revision=revision)
                policy._ensure_roles(own)
                policy._prev_health = {8: 300, 9: 300}
                actions: list = []
                policy._idle_builder_work(own, {5: constructor}, set(), {}, actions)
                repairs = [a for a in actions if a.arguments.get("kind") == "repair"]
                # Revision 8 lets the constructor walk to the most damaged
                # distant unit; revision 9 chooses the near one instead.
                self.assertEqual([a.arguments["target"] for a in repairs],
                                 [9] if revision == 8 else [8])

    def test_constructor_reclaim_and_idle_recall_stay_home_revision_nine(self):
        data = dict(map_info())
        data["features"] = [{"x": 1400, "z": 1400, "footprint_x": 2,
                             "footprint_z": 2, "name": "Tree5"}]
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(5, "ARMCK", (1368, 1440))
        own = [commander, constructor]
        for revision in (8, 9):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                policy._ensure_roles([commander])
                actions: list = []
                policy._idle_builder_work(own, {5: constructor}, set(), {}, actions)
                reclaims = [a for a in actions if a.arguments.get("kind") == "reclaim"]
                moves = [a for a in actions if a.arguments.get("kind") == "move"]
                if revision == 8:
                    self.assertEqual([a.arguments["units"] for a in reclaims], [[5]])
                    self.assertEqual(moves, [])
                else:
                    self.assertEqual(reclaims, [])
                    self.assertEqual(len(moves), 1)
                    self.assertEqual(moves[0].arguments["point"], [100, 100])

    def test_constructor_recalls_stale_far_work_revision_nine(self):
        for kind in ("RepairUnit", "Reclaim"):
            with self.subTest(kind=kind):
                data = dict(map_info())
                data["features"] = [{"x": 1400, "z": 1400, "footprint_x": 2,
                                     "footprint_z": 2, "name": "Tree5"}]
                commander = unit(1, "ARMCOM", (100, 100))
                constructor = unit(5, "ARMCK", (1368, 1440))
                target = unit(9, "ARMPW", (1400, 1400))
                own = [commander, constructor, target]
                order = ({"kind": kind, "target": 9} if kind == "RepairUnit"
                         else {"kind": kind, "point": [1416, 0, 1416]})
                queues = {5: {"primary": [order], "secondary": []}}
                for revision in (8, 9):
                    with self.subTest(revision=revision):
                        policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                        policy._ensure_roles([commander])
                        policy._prev_health = {9: 300} if kind == "RepairUnit" else {}
                        if kind == "RepairUnit":
                            target["health"] = 50
                        actions: list = []
                        policy._idle_builder_work(own, {5: constructor}, set(), queues, actions)
                        moves = [a for a in actions if a.arguments.get("kind") == "move"]
                        if revision == 8:
                            self.assertEqual(moves, [])
                        else:
                            self.assertEqual(len(moves), 1)
                            self.assertEqual(moves[0].arguments["point"], [100, 100])


class StrategyRevisionTenTests(unittest.TestCase):
    """Revision 10 keeps dedicated constructors inside the home radius."""

    def distant_policy(self, revision):
        data = {"width": 4096, "height": 4096, "cell": 64,
                "metal": [{"x": 30, "z": 30, "amount": 400}]}
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        policy = BaselinePolicy(catalog(), data, siting_revision=revision)
        return policy, [commander, constructor], (1952, 1952)

    def test_distant_metal_is_not_assigned_to_constructor_revision_ten(self):
        for revision in (9, 10):
            with self.subTest(revision=revision):
                policy, own, point = self.distant_policy(revision)
                decision = policy.decide(observation(own), {})
                builds = [a for a in decision.actions
                          if a.arguments.get("kind") == "build"
                          and a.arguments.get("type") == "ARMMEX"]
                if revision == 9:
                    self.assertEqual(len(builds), 1)
                    self.assertEqual(builds[0].arguments["point"], list(point))
                else:
                    self.assertEqual(builds, [])
                    task = policy.tasks["build-001"]
                    self.assertEqual(task.status, "failed")
                    self.assertEqual(task.last_error, "no_available_site")
                    # The rejected distant task must not starve the next role.
                    self.assertEqual(policy.tasks["build-002"].status, "assigned")

    def test_near_metal_is_still_assigned_revision_ten(self):
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        policy = BaselinePolicy(catalog(), map_info(), siting_revision=10)
        decision = policy.decide(observation([commander, constructor]), {})
        build = next(a for a in decision.actions
                     if a.arguments.get("kind") == "build"
                     and a.arguments.get("type") == "ARMMEX")
        self.assertEqual(build.arguments["units"], [3])

    def test_distant_shipyard_is_not_assigned_to_constructor_revision_ten(self):
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        for revision in (9, 10):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(naval_catalog(), water_map_info(), siting_revision=revision)
                policy._ensure_roles([commander])
                task = BuildTask("build-004", "shipyard", "ARMSY", 0)
                point = policy._choose_point(task, constructor, [commander, constructor], [])
                if revision == 9:
                    self.assertIsNotNone(point)
                    self.assertGreater(policy._distance(policy.base, point),
                                       policy.config["commander_build_range"] ** 2)
                else:
                    self.assertIsNone(point)

    def test_home_only_filter_applies_to_generic_build_points(self):
        data = {"width": 4096, "height": 4096, "cell": 64, "metal": []}
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        point = (1952, 1952)
        for revision in (9, 10):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                policy._ensure_roles([commander])
                allowed = policy._point_ok(point, constructor, [commander, constructor], [])
                self.assertEqual(allowed, revision == 9)


class StrategyRevisionTwelveTests(unittest.TestCase):
    """Visible-threat base defence and multi-threat commander evasion."""

    def policy(self, revision=12):
        types = catalog()["types"]
        for record in types:
            if record["type"] == "ARMCOM":
                record["builds"].append("ARMLLT")
        types.extend([
            {"type": "ARMLLT", "builds": [], "weapons": ["LASER"], "speed": 0},
            {"type": "CORMEX", "builds": [], "weapons": [], "speed": 0},
            {"type": "CORTHUD", "builds": [], "weapons": ["ROCKET"], "speed": 1},
        ])
        return SurvivalPolicy({"types": types}, map_info(), "offense", siting_revision=revision)

    def test_reactive_tower_requires_visible_armed_threat_and_revision(self):
        commander = unit(1, "ARMCOM", (500, 500))
        armed = unit(50, "CORTHUD", (1100, 500), owner=1)
        unarmed = unit(51, "CORMEX", (1100, 500), owner=1)
        far = unit(52, "CORTHUD", (1800, 1800), owner=1)
        for revision, enemy, expected in ((11, armed, False), (12, armed, True),
                                          (12, unarmed, False), (12, far, False)):
            with self.subTest(revision=revision, enemy=enemy["type"]):
                policy = self.policy(revision)
                policy._ensure_roles([commander])
                policy._reactive_defense(0, [commander], [enemy])
                self.assertEqual(any(task.role == "defense" for task in policy.tasks.values()), expected)

    def test_reactive_tower_is_bounded_and_can_be_replaced(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (500, 500))
        enemy = unit(50, "CORTHUD", (1100, 500), owner=1)
        policy._ensure_roles([commander])
        policy._reactive_defense(0, [commander], [enemy])
        policy._reactive_defense(120, [commander], [enemy])
        self.assertEqual(sum(task.role == "defense" for task in policy.tasks.values()), 1)
        first = next(task for task in policy.tasks.values() if task.role == "defense")
        first.status = "done"
        tower = unit(60, "ARMLLT", (650, 500))
        policy._reactive_defense(240, [commander, tower], [enemy])
        self.assertEqual(sum(task.role == "defense" for task in policy.tasks.values()), 2)
        second = [task for task in policy.tasks.values() if task.role == "defense"][-1]
        second.status = "done"
        policy._reactive_defense(360, [commander, tower, unit(61, "ARMLLT", (750, 500))], [enemy])
        self.assertEqual(sum(task.role == "defense" for task in policy.tasks.values()), 2)
        # Losing both towers permits a bounded replacement, not an unbounded
        # stream of tasks while the same visible threat remains.
        policy._reactive_defense(480, [commander], [enemy])
        self.assertEqual(sum(task.role == "defense" for task in policy.tasks.values()), 3)

    def test_defense_task_has_priority_and_avoids_visible_enemy(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (500, 500))
        # Outside the commander's 360px evade radius but inside the 900px base
        # radius, so the commander remains available for construction.
        enemy = unit(50, "CORTHUD", (1100, 500), owner=1)
        policy._ensure_roles([commander])
        economy = policy._new_task(0, "metal")
        defense = policy._new_task(1, "defense")
        decision = policy.decide(observation([commander, enemy], tick=2), {})
        builds = [action for action in decision.actions if action.arguments.get("kind") == "build"]
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0].arguments["type"], "ARMLLT")
        self.assertEqual(builds[0].task_id, defense.task_id)
        self.assertEqual(economy.status, "pending")
        point = tuple(builds[0].arguments["point"])
        self.assertGreater(policy._distance(point, (1100, 500)), policy.config["contested_radius"] ** 2)

    def test_evade_considers_all_visible_threats(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (500, 500))
        policy._ensure_roles([commander])
        east = unit(50, "CORTHUD", (600, 500), owner=1)
        west = unit(51, "CORTHUD", (400, 500), owner=1)
        destination = policy._evade_destination(commander, [east, west])
        old_destination = (260, 500)  # the old single-target retreat, away from east
        new_clearance = min(policy._distance(destination, policy._position(enemy)) for enemy in (east, west))
        old_clearance = min(policy._distance(old_destination, policy._position(enemy)) for enemy in (east, west))
        self.assertGreater(new_clearance, old_clearance)
        self.assertNotEqual(destination, old_destination)

    def test_quiet_offense_decision_is_unchanged_from_revision_eleven(self):
        commander = unit(1, "ARMCOM", (500, 500))
        decisions = []
        for revision in (11, 12):
            policy = self.policy(revision)
            decision = policy.decide(observation([commander]), {})
            decisions.append(([(action.arguments, action.reason, action.task_id, action.priority)
                               for action in decision.actions], decision.tasks))
        self.assertEqual(decisions[0], decisions[1])


class StrategyRevisionFifteenTests(unittest.TestCase):
    """Damage-aware construction and conservative base defence (revision 15)."""

    def policy(self, revision=15):
        types = catalog()["types"]
        for record in types:
            if record["type"] == "ARMCOM":
                record["builds"].append("ARMLLT")
        types.extend([
            {"type": "ARMLLT", "builds": [], "weapons": ["LASER"], "speed": 0},
            {"type": "CORMEX", "builds": [], "weapons": [], "speed": 0},
            {"type": "CORTHUD", "builds": [], "weapons": ["ROCKET"], "speed": 1},
        ])
        return SurvivalPolicy({"types": types}, map_info(), "offense", siting_revision=revision)

    def test_completed_structure_loss_creates_bounded_hazard(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        extractor = unit(7, "ARMMEX", (416, 416))
        policy.decide(observation([commander, extractor], 0), {})
        self.assertIn((7, "ARMMEX"), policy._completed_structures)
        policy.decide(observation([commander], 120), {})
        self.assertIn((416, 416), policy._site_hazards)
        self.assertIn((416, 416), policy.blocked_points)
        self.assertTrue(policy._near_site_hazard((416, 416), 120))
        expiry = 120 + policy.config["build_stall_ticks"]
        policy.decide(observation([commander], expiry), {})
        self.assertFalse(policy._near_site_hazard((416, 416), expiry))

    def test_site_hazard_retries_without_missing_order_and_preserves_tower_siting(self):
        for revision in (14, 15):
            with self.subTest(revision=revision):
                policy = self.policy(revision)
                commander = unit(1, "ARMCOM", (100, 100))
                policy._ensure_roles([commander])
                site = policy.metal[0]
                task = BuildTask("build-001", "metal", "ARMMEX", 0, point=site,
                                 builder_id=1, status="assigned", attempts=1, updated_tick=1000,
                                 order_tick=1000)
                policy.tasks = {"build-001": task}
                policy._site_hazards[site] = 2000
                decision = policy.decide(observation([commander], 1000), {})
                if revision == 15:
                    self.assertEqual(task.status, "pending")
                    self.assertEqual(task.last_error, "site_contested")
                    self.assertNotEqual(task.last_error, "missing_build_order")
                    self.assertTrue(any("site hazard" in note for note in decision.notes))
                    self.assertFalse(policy._point_ok(site, commander, [commander], [],
                                                      unit_type="ARMMEX"))
                    self.assertTrue(policy._point_ok(site, commander, [commander], [],
                                                     unit_type="ARMLLT"))
                else:
                    # The old revision does not consume the new hazard memory.
                    self.assertEqual(task.last_error, "missing_build_order")

    def test_reactive_metal_respects_completed_builder_capacity(self):
        data = dict(map_info())
        data["metal"] = [{"x": 6, "z": 6, "amount": 400},
                         {"x": 6, "z": 12, "amount": 400},
                         {"x": 12, "z": 6, "amount": 400},
                         {"x": 20, "z": 20, "amount": 400}]
        for revision in (14, 15):
            with self.subTest(revision=revision):
                policy = SurvivalPolicy({"types": catalog()["types"]}, data, "offense",
                                        siting_revision=revision)
                commander = unit(1, "ARMCOM", (100, 100))
                lab = unit(2, "ARMLAB", (300, 300))
                own = [commander, lab]
                policy._ensure_roles(own)
                policy.tasks = {"yard": BuildTask(
                    "yard", "shipyard", "ARMSY", 0, point=(100, 260), builder_id=1,
                    status="assigned", attempts=1, updated_tick=0)}
                obs = observation(own, 1000)
                obs["economy"] = {
                    "metal": {"amount": 100, "storage": 1000, "income": 5, "expense": 5},
                    "energy": {"amount": 1000, "storage": 1000, "income": 100, "expense": 50}}
                policy._reactive_metal(1000, own, obs, [])
                metals = [task for task in policy.tasks.values() if task.role == "metal"]
                self.assertEqual(len(metals), 1 if revision == 14 else 0)
                # A second completed builder makes the same reactive work legal.
                if revision == 15:
                    own.append(unit(3, "ARMCK", (120, 100)))
                    policy._reactive_metal(1000, own, obs, [])
                    self.assertEqual(len([task for task in policy.tasks.values()
                                          if task.role == "metal"]), 1)

    def test_damage_only_defence_guards_without_inventing_target(self):
        decisions = {}
        for revision in (14, 15):
            policy = self.policy(revision)
            commander = unit(1, "ARMCOM", (500, 500))
            commander["health"] = 3000
            lab = unit(2, "ARMLAB", (600, 500))
            army = unit(3, "ARMPW", (520, 500))
            army["health"] = 250
            own = [commander, lab, army]
            policy.decide(observation(own, 0), {})
            commander["health"] = 2900
            decision = policy.decide(observation(own, 120), {})
            decisions[revision] = decision
        damage_actions = [action for action in decisions[15].actions
                          if action.reason.startswith("damage alert:")]
        self.assertTrue(any(action.arguments.get("kind") == "guard"
                            and action.arguments.get("units") == [3] for action in damage_actions))
        self.assertFalse(any(action.arguments.get("kind") == "attack" for action in damage_actions))
        self.assertTrue(any(task["role"] == "defense" for task in decisions[15].tasks))
        self.assertTrue(any("attacker not inferred" in note for note in decisions[15].notes))
        self.assertFalse(any(action.reason.startswith("damage alert:")
                             for action in decisions[14].actions))
        self.assertFalse(any(task["role"] == "defense" for task in decisions[14].tasks))

    def test_reused_unit_id_does_not_create_false_damage_alert(self):
        policy = self.policy()
        commander = unit(1, "ARMCOM", (100, 100))
        policy._ensure_roles([commander])
        policy._prev_health = {7: 170}
        policy._prev_health_types = {7: "ARMMEX"}
        # Same numeric ID and type, but no previously observed completed
        # structure: this is a new unit, not evidence of damage.
        replacement = unit(7, "ARMMEX", (416, 416))
        replacement["health"] = 10
        notes = []
        policy._note_damage(120, [commander, replacement], notes)
        self.assertIsNone(policy._last_damage_tick)
        self.assertEqual(notes, [])


class StrategyRevisionThirteenTests(unittest.TestCase):
    """Regression tests for construction lifecycle and typed base defence."""

    def typed_policy(self, revision=13, features=None):
        types = catalog()["types"]
        for record in types:
            if record["type"] == "ARMCOM":
                record["builds"].append("ARMLLT")
            if record["type"] == "ARMLAB":
                record["builds"].append("ARMJETH")
        types.extend([
            {"type": "ARMLLT", "name": "Light Laser Tower", "builds": [],
             "weapons": ["LASER"], "speed": 0},
            {"type": "ARMJETH", "name": "Anti-Air Kbot", "description": "Anti-Air Kbot",
             "builds": [], "weapons": ["AA"], "speed": 2},
            {"type": "CORVENG", "name": "Fighter", "description": "Fighter",
             "builds": [], "weapons": ["AIR_MISSILE"], "speed": 8},
            {"type": "CORFINK", "name": "Air Scout", "description": "Air Scout",
             "builds": [], "weapons": ["NOWEAPON"], "speed": 8},
            {"type": "CORTHUD", "name": "Artillery Kbot", "builds": [],
             "weapons": ["ROCKET"], "speed": 1},
            {"type": "CORMEX", "name": "Extracts Metal", "builds": [],
             "weapons": [], "speed": 0},
        ])
        data = map_info()
        data["features"] = features or []
        return SurvivalPolicy({"types": types}, data, "offense", siting_revision=revision)

    def test_reclaim_feature_is_not_reissued_after_standby(self):
        data = map_info()
        data["features"] = [{"x": 300, "z": 300, "footprint_x": 2,
                             "footprint_z": 2, "name": "Tree5"}]
        for revision, second_count in ((12, 1), (13, 0)):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), data, siting_revision=revision)
                commander = unit(1, "ARMCOM", (100, 100))
                constructor = unit(3, "ARMCK", (120, 100))
                own = [commander, constructor]
                policy._ensure_roles(own)
                builders = {3: constructor}
                first = []
                policy._idle_builder_work(own, builders, set(), {3: {"primary": []}}, first)
                self.assertEqual(len(first), 1)
                self.assertEqual(first[0].arguments["kind"], "reclaim")
                second = []
                policy._idle_builder_work(own, builders, set(), {3: {"primary": []}}, second)
                self.assertEqual(len(second), second_count)
                if revision == 13:
                    # A known refusal is not a permanent blacklist of work.
                    policy.defer(first[0])
                    third = []
                    policy._idle_builder_work(own, builders, set(), {3: {"primary": []}}, third)
                    self.assertEqual(len(third), 1)

    def shipyard_wait_policy(self, revision):
        policy = BaselinePolicy(naval_catalog(), water_map_info(), siting_revision=revision)
        commander = unit(1, "ARMCOM", (100, 100))
        constructor = unit(3, "ARMCK", (120, 100))
        own = [commander, constructor]
        policy._ensure_roles(own)
        policy.role_types["shipyard"] = "ARMSY"
        policy.build_sequence = []
        policy.sequence_index = 0
        other = BuildTask("other", "metal", "ARMMEX", 0, point=(100, 260),
                          builder_id=1, status="assigned", attempts=1, updated_tick=0)
        yard = BuildTask("yard", "shipyard", "ARMSY", 0)
        policy.tasks = {"other": other, "yard": yard}
        queues = {1: {"primary": [build_order("ARMMEX", (100, 260))], "secondary": []}}
        return policy, own, queues, other, yard

    def test_no_available_site_waits_for_commander_revision_13(self):
        for revision in (12, 13):
            with self.subTest(revision=revision):
                policy, own, queues, other, yard = self.shipyard_wait_policy(revision)
                policy.decide(observation(own), queues)
                if revision == 12:
                    self.assertEqual(yard.status, "failed")
                    self.assertEqual(yard.last_error, "no_available_site")
                    continue
                self.assertEqual(yard.status, "pending")
                self.assertEqual(yard.last_error, "no_available_site")
                self.assertEqual(len(policy.tasks), 2)  # no duplicate yard task
                # The commander finishes his previous job; the same pending
                # yard can now use his greater water depth and build range.
                other.status, other.builder_id, other.point = "done", None, None
                decision = policy.decide(observation(own, tick=120), {})
                self.assertEqual(yard.status, "assigned")
                self.assertEqual(yard.builder_id, 1)
                self.assertTrue(any(action.arguments.get("type") == "ARMSY"
                                    for action in decision.actions))

    def test_observed_frame_loss_is_distinct_from_missing_order(self):
        policy = BaselinePolicy(catalog(), map_info(), siting_revision=13)
        commander = unit(1, "ARMCOM", (100, 100))
        policy._ensure_roles([commander])
        task = BuildTask("energy", "energy", "ARMSOLAR", 0, point=(250, 100),
                         builder_id=1, status="assigned", attempts=1, updated_tick=0)
        policy.tasks["energy"] = task
        frame = unit(7, "ARMSOLAR", (250, 100), build=1)
        notes = []
        policy._reconcile(120, [commander, frame], notes)
        self.assertEqual(task.structure_id, 7)
        policy._reconcile(240, [commander], notes)
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.last_error, "structure_lost")
        self.assertEqual(task.attempts, 0)
        self.assertIsNone(task.point)
        self.assertIn((250, 100), policy.blocked_points)

    def test_blocked_site_expires_only_for_revision_13(self):
        for revision in (12, 13):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), map_info(), siting_revision=revision)
                policy._block_site((250, 100), 0, ttl=100)
                policy._expire_blocked_sites(99)
                self.assertIn((250, 100), policy.blocked_points)
                policy._expire_blocked_sites(100)
                self.assertEqual((250, 100) in policy.blocked_points, revision == 12)

    def test_no_site_wait_has_total_time_backstop(self):
        for revision in (12, 13):
            with self.subTest(revision=revision):
                policy = BaselinePolicy(catalog(), map_info(), siting_revision=revision)
                task = BuildTask("yard", "shipyard", "ARMSY", 0)
                notes = []
                self.assertEqual(policy._site_wait_active(task, 0, notes), revision == 13)
                if revision == 13:
                    self.assertTrue(policy._site_wait_active(
                        task, policy.config["build_total_ticks"] - 1, notes))
                    self.assertFalse(policy._site_wait_active(
                        task, policy.config["build_total_ticks"], notes))

    def test_air_defence_uses_aa_and_does_not_queue_ground_tower(self):
        for revision in (12, 13):
            with self.subTest(revision=revision):
                policy = self.typed_policy(revision)
                commander = unit(1, "ARMCOM", (500, 500))
                ground = unit(2, "ARMPW", (520, 500))
                aa = unit(3, "ARMJETH", (540, 500))
                enemy = unit(50, "CORVENG", (600, 500), owner=1)
                decision = policy.decide(observation([commander, ground, aa, enemy]), {})
                attacks = [action for action in decision.actions
                           if action.arguments.get("kind") == "attack"]
                if revision == 12:
                    self.assertTrue(any(task.role == "defense" for task in policy.tasks.values()))
                    self.assertEqual(set(attacks[0].arguments["units"]), {2, 3})
                else:
                    self.assertFalse(any(task.role == "defense" for task in policy.tasks.values()))
                    self.assertEqual([action.arguments["units"] for action in attacks], [[3]])
                    self.assertTrue(any(action.arguments.get("kind") == "move"
                                        and action.arguments.get("point") == [500, 500]
                                        and 2 in action.arguments["units"]
                                        for action in decision.actions))

    def test_unarmed_air_scout_does_not_trigger_attack_or_defence(self):
        policy = self.typed_policy(13)
        commander = unit(1, "ARMCOM", (500, 500))
        ground = unit(2, "ARMPW", (520, 500))
        scout = unit(50, "CORFINK", (600, 500), owner=1)
        decision = policy.decide(observation([commander, ground, scout]), {})
        self.assertFalse(any(task.role == "defense" for task in policy.tasks.values()))
        self.assertFalse([action for action in decision.actions
                          if action.arguments.get("kind") in ("attack", "guard")
                          or action.reason == "commander evades visible threat"])

    def test_quiet_decision_matches_revision_12(self):
        decisions = []
        for revision in (12, 13):
            policy = self.typed_policy(revision)
            decision = policy.decide(observation([unit(1, "ARMCOM", (500, 500))]), {})
            decisions.append(([(action.arguments, action.reason, action.task_id, action.priority)
                               for action in decision.actions], decision.tasks))
        self.assertEqual(decisions[0], decisions[1])


if __name__ == "__main__":
    unittest.main()

import asyncio
import tempfile
import unittest
import uuid
from pathlib import Path

from autonomind.center import Center, CenterError, run_parameters
from autonomind.control import StepGate, read_control, write_atomic


async def wait_phase(path, phase):
    for _ in range(100):
        state = read_control(path)
        if state and state.get("phase") == phase:
            return state
        await asyncio.sleep(0.01)
    raise AssertionError(f"Timed out waiting for {phase}")


class StepGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_pause_step_and_resume_at_completed_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            gate = StepGate(Path(directory) / "run")
            self.assertFalse(await gate.checkpoint(0))
            write_atomic(gate.command_path, {"request_id": "pause-1", "action": "pause"})
            paused_wait = asyncio.create_task(gate.checkpoint(30))
            state = await wait_phase(gate.state_path, "paused")
            self.assertEqual((state["tick"], state["ack_id"]), (30, "pause-1"))
            self.assertFalse(paused_wait.done())
            write_atomic(gate.command_path, {"request_id": "step-1", "action": "step"})
            self.assertTrue(await asyncio.wait_for(paused_wait, 2))
            self.assertEqual(read_control(gate.state_path)["phase"], "stepping")
            resume_wait = asyncio.create_task(gate.checkpoint(60))
            state = await wait_phase(gate.state_path, "paused")
            self.assertEqual(state["tick"], 60)
            self.assertFalse(resume_wait.done())
            write_atomic(gate.command_path, {"request_id": "resume-1", "action": "resume"})
            self.assertFalse(await asyncio.wait_for(resume_wait, 2))
            self.assertEqual(read_control(gate.state_path)["phase"], "running")

    async def test_invalid_transition_is_rejected_without_advancing(self):
        with tempfile.TemporaryDirectory() as directory:
            gate = StepGate(Path(directory) / "run")
            write_atomic(gate.command_path, {"request_id": "invalid", "action": "step"})
            self.assertFalse(await gate.checkpoint(0))
            state = read_control(gate.state_path)
            self.assertEqual((state["phase"], state["result"]), ("running", "rejected"))


class CenterControlTests(unittest.TestCase):
    def test_baseline_scenario_uses_observation_settings(self):
        params = run_parameters({"request_id": str(uuid.uuid4()), "scenario": "baseline",
                                 "seed": 4242, "ticks": 120, "chunks": 50,
                                 "sample_ticks": 30, "pace_ms": 0})
        self.assertEqual(params["scenario"], "baseline")
        self.assertEqual(params["sample_ticks"], 30)
        with self.assertRaises(CenterError):
            run_parameters({"request_id": str(uuid.uuid4()), "scenario": "unknown",
                            "seed": 4242, "ticks": 120, "chunks": 50})

    def test_until_game_over_is_battle_and_survival_only(self):
        for scenario in ("first-battle", "llm-air-battle", "survival-defense", "survival-offense",
                         "llm-survival-defense", "llm-survival-offense"):
            params = run_parameters({"request_id": str(uuid.uuid4()), "scenario": scenario,
                                     "seed": 4242, "ticks": 480, "chunks": 100, "until_game_over": True})
            self.assertTrue(params["until_game_over"])
        params = run_parameters({"request_id": str(uuid.uuid4()), "scenario": "llm-air-battle",
                                 "seed": 4242, "ticks": 480, "chunks": 100})
        self.assertFalse(params["until_game_over"])
        for scenario in ("baseline", "llm-baseline", "default", "commander-moves"):
            with self.assertRaises(CenterError):
                run_parameters({"request_id": str(uuid.uuid4()), "scenario": scenario,
                                "seed": 4242, "ticks": 120, "chunks": 50, "until_game_over": True})
        with self.assertRaises(CenterError):
            run_parameters({"request_id": str(uuid.uuid4()), "scenario": "first-battle",
                            "seed": 4242, "ticks": 480, "chunks": 100, "until_game_over": "yes"})

    def test_until_game_over_skips_the_observation_step_budget(self):
        params = run_parameters({"request_id": str(uuid.uuid4()), "scenario": "first-battle",
                                 "seed": 4242, "ticks": 100_000, "chunks": 100,
                                 "sample_ticks": 1, "until_game_over": True})
        self.assertTrue(params["until_game_over"])
        params = run_parameters({"request_id": str(uuid.uuid4()), "scenario": "survival-defense",
                                 "seed": 4242, "ticks": 100_000, "chunks": 100,
                                 "sample_ticks": 1, "until_game_over": True})
        self.assertTrue(params["until_game_over"])
        with self.assertRaises(CenterError):
            run_parameters({"request_id": str(uuid.uuid4()), "scenario": "first-battle",
                            "seed": 4242, "ticks": 100_000, "chunks": 100, "sample_ticks": 1})

    def test_control_is_idempotent_and_rejects_concurrent_requests(self):
        class Running:
            def poll(self):
                return None

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            center = Center(root / "oa", root / "game", root / "runs")
            run_id, request_id = str(uuid.uuid4()), str(uuid.uuid4())
            prefix = center.runs_dir / run_id
            center.current = {"request_id": run_id, "parameters": {}, "journal": prefix.with_suffix(".jsonl"),
                              "command": prefix.with_suffix(".command.json"),
                              "control_state": prefix.with_suffix(".state.json"), "control_pending": None}
            center.process = Running()
            write_atomic(center.current["control_state"], {"phase": "running", "tick": 30, "ack_id": None})
            request = {"run_id": run_id, "request_id": request_id, "action": "pause"}
            self.assertFalse(center.control(request)["duplicate"])
            self.assertTrue(center.control(request)["duplicate"])
            with self.assertRaises(CenterError):
                center.control({**request, "request_id": str(uuid.uuid4())})
            write_atomic(center.current["control_state"], {"phase": "paused", "tick": 30,
                                                          "ack_id": request_id, "result": "accepted"})
            self.assertIsNone(center.status()["run"]["control"]["pending"])
            self.assertTrue(center.control({"run_id": run_id, "request_id": str(uuid.uuid4()),
                                            "action": "step"})["accepted"])


if __name__ == "__main__":
    unittest.main()

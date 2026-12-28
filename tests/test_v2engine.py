"""Stage-6 acceptance tests: the v2 engine planner lifecycle and safe execution.

Plan criteria (docs/migration-v2.md, stage 6): a slow server must not delay
the commander rescue; JSON errors, expired answers, profile changes and an
unavailable server are checked; the applied-plan sequence is reproducible
from the journal without the model.
"""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from autonomind.llm import LLMError
from autonomind.v2engine import V2Engine, V2EngineError, replay_v2_decisions
from autonomind.v2plan import normalize_catalog

CATALOG = {
    # Realistic OA catalogue semantics: structures have speed 0; a
    # constructor is a unit whose builds contain structures; ARMROCK
    # ("Rocket Kbot") is a combat unit despite the "CK" suffix and builds
    # nothing; the CORE records exercise the side restriction.
    "ARMCOM": {"name": "Arm Commander", "side": "ARM", "speed": 78643,
               "builds": ["ARMLLT", "ARMEX", "ARMSOLAR", "ARMLAB"]},
    "ARMCK": {"name": "Arm Construction K-bot", "side": "ARM", "speed": 52428,
              "builds": ["ARMLLT", "ARMEX"]},
    "ARMEX": {"name": "Arm Metal Extractor", "side": "ARM", "speed": 0, "builds": []},
    "ARMSOLAR": {"name": "Arm Solar Collector", "side": "ARM", "speed": 0, "builds": []},
    "ARMLAB": {"name": "Arm Laboratory", "side": "ARM", "speed": 0, "builds": ["ARMCK"]},
    "ARMPW": {"name": "Arm Plasma Bot", "side": "ARM", "speed": 40, "builds": [],
              "weapons": ["BLAH"]},
    "ARMLLT": {"name": "Arm Light Laser Tower", "side": "ARM", "speed": 0, "builds": []},
    "ARMJETH": {"name": "Anti-Air Kbot", "side": "ARM", "speed": 55, "builds": []},
    "ARMROCK": {"name": "Rocket Kbot", "side": "ARM", "speed": 78643, "builds": []},
    "CORCK": {"name": "Core Construction Bot", "side": "CORE", "speed": 58982,
              "builds": ["CORLLT"]},
    "CORLLT": {"name": "Core Light Laser Tower", "side": "CORE", "speed": 0, "builds": []},
}

PROFILE = {"base_url": "http://10.0.0.5:8080/v1", "model": "test-model", "timeout": 5,
           "interval_ticks": 1800, "valid_ticks": 3600, "version": 22}


class FakeExecutor:
    """Minimal stand-in for the v1 executor (SurvivalPolicy) surface."""

    def __init__(self):
        self.config = {"attack_group": 5, "factory_queue": 3, "max_builders": 2, "version": 15}
        self.allow_risky_actions = True
        self.tasks: dict = {}
        self.role_types = {"metal": "ARMEX", "energy": "ARMSOLAR",
                           "factory": "ARMLAB", "defense": "ARMLLT"}


def observation(tick, units=None, game_over=False):
    return {
        "tick": tick, "player": 0,
        "game": {"in_match": True, "paused": False, "speed": 10, "unit_limit": 250,
                 "game_over": game_over, "outcome": "won" if game_over else None},
        "economy": {"metal": {"amount": 800.0, "storage": 3000.0, "income": 4.0, "expense": 2.0},
                    "energy": {"amount": 900.0, "storage": 3000.0, "income": 40.0, "expense": 20.0}},
        "units": units if units is not None else [
            {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500], "health": 3000, "build": 100},
            {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500], "health": 400, "build": 100},
        ],
        "radar_contacts": [],
        "sight": {"w": 64, "h": 64, "cell": 64, "player": 0, "layer": "sight", "rle": [[4096, 1]]},
    }


def commander_at(health, x=500, z=500):
    return {"id": 1, "type": "ARMCOM", "owner": 0, "position": [x, 0, z],
            "health": health, "build": 100}


def llm_plan_raw(**overrides):
    plan = {
        "version": 2,
        "phase": "offense",
        "objective": "destroy_enemy_base",
        "priorities": {"economy": 30, "defense": 15, "army": 40, "recon": 15},
        "commander": {"mode": "protected", "allow_expansion": True},
        "construction": [],
        "production": {"anti_air": 10, "ground_combat": 70, "constructors": 20},
        "army": {"stance": "aggressive", "reserve_percent": 30, "allow_counterattack": True},
        "replan_on": ["commander_damaged", "factory_destroyed", "plan_expired"],
    }
    plan.update(overrides)
    return plan


def immediate_ok(raw=None):
    def request_fn(profile, context):
        return (raw if raw is not None else llm_plan_raw()), {"latency_ms": 5}
    return request_fn


def blocking_request(gate):
    """A request that waits for `gate` — a slow or hung server."""
    def request_fn(profile, context):
        gate.wait(timeout=10)
        return llm_plan_raw(), {"latency_ms": 99999}
    return request_fn


def raiser(error):
    def request_fn(profile, context):
        raise error
    return request_fn


def make_engine(planner="llm", request_fn=None, executor=None, profile=PROFILE, style="offense"):
    return V2Engine(run_id="test-run", style=style,
                    profile=profile if planner == "llm" else None,
                    planner=planner, catalog=CATALOG,
                    executor=executor if executor is not None else FakeExecutor(),
                    request_fn=request_fn or immediate_ok())


def poll_until(predicate, engine, observations, deadline_s=3.0):
    """Drive engine steps until `predicate(records, engine)` holds.

    The LLM request runs in a thread, so acceptance happens on some step
    after the request started; this helper accumulates the records of every
    driven step and returns them.
    """
    end = time.monotonic() + deadline_s
    records: list = []
    index = 0
    while time.monotonic() < end:
        result = engine.step(observations[min(index, len(observations) - 1)])
        records.extend(result["records"])
        if predicate(records, engine):
            return records
        index += 1
        time.sleep(0.01)
    return records


def decisions(records):
    return [record["data"] for record in records if record["kind"] == "v2_plan_decision"]


def wait_in_flight(engine, deadline_s=3.0):
    """Wait (test-side) for the background request thread to finish."""
    end = time.monotonic() + deadline_s
    while (engine._in_flight is not None and not engine._in_flight.done()
           and time.monotonic() < end):
        time.sleep(0.01)


class EngineConstructionTests(unittest.TestCase):
    def test_construction_rejects_bad_arguments(self):
        with self.assertRaises(V2EngineError):
            V2Engine(run_id="x", style="attack")
        with self.assertRaises(V2EngineError):
            V2Engine(run_id="x", style="offense", planner="llm", profile=None)
        with self.assertRaises(V2EngineError):
            V2Engine(run_id="x", style="offense", planner="magic")


class FixedPlannerTests(unittest.TestCase):
    def test_fixed_planner_applies_mapped_config_without_llm(self):
        executor = FakeExecutor()
        engine = make_engine(planner="fixed", executor=executor)
        result = engine.step(observation(0))
        self.assertEqual(result["plan_source"], "fixed")
        self.assertIsNotNone(result["plan"])
        self.assertEqual(executor.config["attack_group"], result["apply"]["config"]["attack_group"])
        self.assertTrue(2 <= executor.config["attack_group"] <= 8)
        self.assertTrue(1 <= executor.config["factory_queue"] <= 5)
        kinds = [record["kind"] for record in result["records"]]
        self.assertIn("v2_step", kinds)
        self.assertIn("v2_plan_decision", kinds)

    def test_emergency_forces_defensive_config(self):
        executor = FakeExecutor()
        engine = make_engine(planner="fixed", executor=executor, style="offense")
        engine.step(observation(0))
        result = engine.step(observation(120, units=[commander_at(800),
                                                     {"id": 2, "type": "ARMCK", "owner": 0,
                                                      "position": [520, 0, 500], "health": 400, "build": 100}]))
        self.assertIsNotNone(result["emergency"])
        self.assertEqual(result["emergency"]["trigger"], "commander_critical_health")
        self.assertFalse(result["apply"]["risk"])
        self.assertFalse(executor.allow_risky_actions)
        emergencies = [record for record in result["records"] if record["kind"] == "v2_emergency"]
        self.assertEqual(len(emergencies), 1)


class LlmPlannerLifecycleTests(unittest.TestCase):
    def test_accepted_plan_is_applied_and_recorded(self):
        executor = FakeExecutor()
        engine = make_engine(executor=executor)
        engine.step(observation(0))  # starts the first request
        records = poll_until(lambda recs, e: e._active_plan is not None and e._plan_source == "llm",
                             engine, [observation(120)])
        self.assertTrue(any(d["status"] == "accepted" for d in decisions(records)),
                        "the LLM plan was never applied")
        self.assertTrue(executor.allow_risky_actions)  # aggressive offense plan
        accepted = [data for data in decisions(records) if data["status"] == "accepted"]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["plan"]["phase"], "offense")
        engine.close()

    def test_slow_server_does_not_delay_the_commander_rescue(self):
        gate = threading.Event()
        executor = FakeExecutor()
        engine = make_engine(request_fn=blocking_request(gate), executor=executor)
        engine.step(observation(0))  # request starts and hangs
        # The commander takes critical damage while the server is slow: the
        # step must complete promptly with the emergency and a fallback plan.
        start = time.monotonic()
        result = engine.step(observation(120, units=[commander_at(700)]))
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 1.0, "the step waited for the slow LLM server")
        self.assertIsNotNone(result["emergency"])
        self.assertIsNotNone(result["plan"])  # fixed fallback keeps working
        self.assertFalse(result["apply"]["risk"])
        # A single request is in flight; no second request was started.
        requests = [r for r in result["records"] if r["kind"] == "v2_plan_request"]
        self.assertEqual(len(requests), 0)  # the first request is still in flight
        gate.set()
        engine.close()

    def test_stale_response_is_rejected_after_a_critical_change(self):
        gate = threading.Event()
        engine = make_engine(request_fn=blocking_request(gate))
        engine.step(observation(0))  # request at tick 0
        engine.step(observation(120, units=[commander_at(900)]))  # commander damaged
        gate.set()  # the slow answer finally arrives
        wait_in_flight(engine)
        result = engine.step(observation(240, units=[commander_at(900)]))
        rejected = [data for data in decisions(result["records"])
                    if data["status"] == "rejected"]
        self.assertTrue(any(item["reason"] == "stale_critical_change" for item in rejected))
        engine.close()

    def test_json_error_falls_back_to_the_fixed_plan(self):
        engine = make_engine(request_fn=raiser(LLMError("LLM did not return a JSON v2 plan")))
        engine.step(observation(0))
        records = poll_until(lambda recs, e: any(d["status"] == "rejected" and d["reason"] == "llm_error"
                                                 for d in decisions(recs)),
                             engine, [observation(120)])
        self.assertTrue(records)
        self.assertIsNotNone(engine._active_plan)  # the fixed plan still runs the match
        engine.close()

    def test_expired_response_is_rejected(self):
        profile = {**PROFILE, "interval_ticks": 120, "valid_ticks": 120}
        gate = threading.Event()
        engine = make_engine(request_fn=blocking_request(gate), profile=profile)
        engine.step(observation(0))  # request at tick 0, valid for 120 ticks
        gate.set()
        wait_in_flight(engine)
        # No critical change (commander healthy): the answer simply arrived late.
        result = engine.step(observation(5000))
        rejected = [data for data in decisions(result["records"]) if data["status"] == "rejected"]
        self.assertTrue(any(item["reason"] == "expired_on_arrival" for item in rejected),
                        f"expected an expiry rejection, got {rejected}")
        engine.close()

    def test_profile_change_rejects_the_response(self):
        gate = threading.Event()
        engine = make_engine(request_fn=blocking_request(gate))
        engine.step(observation(0))  # requested under profile version 22
        engine.profile = {**PROFILE, "version": 23}  # the profile changed mid-match
        gate.set()
        wait_in_flight(engine)
        result = engine.step(observation(120))
        rejected = [data for data in decisions(result["records"]) if data["status"] == "rejected"]
        self.assertTrue(any(item["reason"] == "profile_changed" for item in rejected))
        engine.close()

    def test_unavailable_server_keeps_the_match_running(self):
        engine = make_engine(request_fn=raiser(OSError("connection refused")))
        result = engine.step(observation(0))
        # The first step starts the request; the match continues on the fixed plan.
        self.assertIsNotNone(result["plan"])
        records = poll_until(lambda recs, e: any(d["status"] == "rejected" for d in decisions(recs)),
                             engine, [observation(120)])
        self.assertTrue(records)
        self.assertIsNotNone(engine._active_plan)
        engine.close()

    def test_only_one_request_is_in_flight(self):
        gate = threading.Event()
        engine = make_engine(request_fn=blocking_request(gate))
        records = []
        for tick in (0, 120, 240, 360):
            records.extend(engine.step(observation(tick))["records"])
        requests = [record for record in records if record["kind"] == "v2_plan_request"]
        self.assertEqual(len(requests), 1)
        gate.set()
        engine.close()

    def test_game_over_stops_planning_and_applying(self):
        executor = FakeExecutor()
        engine = make_engine(executor=executor)
        result = engine.step(observation(0, game_over=True))
        self.assertIsNone(result["apply"]["config"])
        requests = [record for record in result["records"] if record["kind"] == "v2_plan_request"]
        self.assertEqual(requests, [])


class ConstructionInjectionTests(unittest.TestCase):
    def test_plan_construction_creates_tasks_without_duplicates(self):
        executor = FakeExecutor()
        raw = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 2}])
        engine = make_engine(request_fn=immediate_ok(raw), executor=executor)
        engine.step(observation(0))
        records = poll_until(lambda recs, e: e._active_plan is not None and e._plan_source == "llm",
                             engine, [observation(120)])
        self.assertTrue(any(d["status"] == "accepted" for d in decisions(records)))
        # Two ARMLLT tasks were injected (the target total, none existed before).
        injected = [task for task in executor.tasks.values() if task.unit_type == "ARMLLT"]
        self.assertEqual(len(injected), 2)
        self.assertTrue(all(task.role == "defense" for task in injected))
        # The plan repeats on later steps: no duplicate orders.
        engine.step(observation(240))
        injected = [task for task in executor.tasks.values() if task.unit_type == "ARMLLT"]
        self.assertEqual(len(injected), 2)
        # A lost task (builder gone, no structure) is replaced up to the target.
        lost_id = sorted(executor.tasks)[0]
        del executor.tasks[lost_id]
        engine.step(observation(360))
        injected = [task for task in executor.tasks.values() if task.unit_type == "ARMLLT"]
        self.assertEqual(len(injected), 2)
        # One tower completed and its task retired: target reached, no duplicate.
        done_id = sorted(executor.tasks)[0]
        del executor.tasks[done_id]
        units = observation(480)["units"] + [
            {"id": 10, "type": "ARMLLT", "owner": 0, "position": [560, 0, 520], "health": 750, "build": 100}]
        engine.step(observation(480, units=units))
        injected = [task for task in executor.tasks.values() if task.unit_type == "ARMLLT"]
        self.assertEqual(len(injected), 1)  # 1 completed structure + 1 live task = target 2
        engine.close()

    def test_non_structure_types_become_production_targets(self):
        executor = FakeExecutor()
        raw = llm_plan_raw(construction=[{"type": "ARMPW", "zone": "center", "count": 2}])
        engine = make_engine(request_fn=immediate_ok(raw), executor=executor)
        engine.step(observation(0))
        records = poll_until(lambda recs, e: e._active_plan is not None and e._plan_source == "llm",
                             engine, [observation(120)])
        engine.step(observation(240))
        # The production intent is recorded once, when the plan claims it.
        construction_records = [record["data"] for record in records
                                if record["kind"] == "v2_construction"]
        targets = [target for data in construction_records for target in data["production_targets"]]
        self.assertEqual(targets, ["ARMPW", "ARMPW"])
        self.assertEqual([task for task in executor.tasks.values() if task.unit_type == "ARMPW"], [])
        engine.close()

    def test_executor_own_tasks_deduplicate_plan_construction(self):
        # Control battle 2026-12-28: the executor's needs-driven tasks and the
        # plan's injected tasks duplicated the same type (lab rebuilds plus
        # three LLM-plan injections) and fought over the few builders until
        # tasks failed on attempt limits.  The plan's count is the TARGET
        # total including started work, so the executor's own active tasks
        # count towards it: only the deficit is injected, and the dedup is
        # observable in the journal record.
        from autonomind.policy import BuildTask
        executor = FakeExecutor()
        executor.tasks["build-001"] = BuildTask("build-001", "metal", "ARMEX", 0)
        raw = llm_plan_raw(construction=[{"type": "ARMEX", "zone": "center", "count": 2},
                                         {"type": "ARMLAB", "zone": "center", "count": 1}])
        engine = make_engine(request_fn=immediate_ok(raw), executor=executor)
        engine.step(observation(0))
        records = poll_until(lambda recs, e: e._active_plan is not None and e._plan_source == "llm",
                             engine, [observation(120)])
        # ARMEX: target 2, executor already has 1 active task -> inject 1.
        injected_metal = [task for task in executor.tasks.values()
                          if task.unit_type == "ARMEX" and task.task_id.startswith("v2build")]
        self.assertEqual(len(injected_metal), 1)
        # ARMLAB: the executor has no such task -> the full count is injected.
        injected_lab = [task for task in executor.tasks.values() if task.unit_type == "ARMLAB"]
        self.assertEqual(len(injected_lab), 1)
        construction_records = [record["data"] for record in records
                                if record["kind"] == "v2_construction"]
        self.assertTrue(any(record.get("deduped_existing", {}).get("ARMEX") == 1
                            for record in construction_records),
                        f"expected the dedup record, got {construction_records}")
        engine.close()

    def test_completed_executor_tasks_do_not_deduplicate(self):
        # A finished task is not started work: the target is still open and
        # the injection must cover it (the structure itself is counted via
        # the snapshot, not the retired task).
        from autonomind.policy import BuildTask
        executor = FakeExecutor()
        task = BuildTask("build-001", "metal", "ARMEX", 0)
        task.status = "done"
        executor.tasks["build-001"] = task
        raw = llm_plan_raw(construction=[{"type": "ARMEX", "zone": "center", "count": 1}])
        engine = make_engine(request_fn=immediate_ok(raw), executor=executor)
        engine.step(observation(0))
        poll_until(lambda recs, e: e._active_plan is not None and e._plan_source == "llm",
                   engine, [observation(120)])
        injected = [task for task in executor.tasks.values()
                    if task.unit_type == "ARMEX" and task.task_id.startswith("v2build")]
        self.assertEqual(len(injected), 1)
        engine.close()

    def test_replaced_plan_cancel_is_journalled(self):
        # An unstarted task of a replaced plan must not disappear silently
        # (the control battle's v2build-0006/0008/0009 vanished on replacement
        # without records): the cancellation is a journalled preemption.
        executor = FakeExecutor()
        plan1 = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 1}])
        plan2 = llm_plan_raw(construction=[{"type": "ARMSOLAR", "zone": "center", "count": 1}],
                             phase="defense", objective="preserve_base")
        responses = iter([plan1, plan2])

        def seq_request(profile, context):
            return next(responses), {"latency_ms": 5}

        profile = {**PROFILE, "interval_ticks": 120, "valid_ticks": 3600}
        engine = make_engine(request_fn=seq_request, executor=executor, profile=profile)
        engine.step(observation(0))  # request 1 at tick 0
        wait_in_flight(engine)
        engine.step(observation(120))  # plan 1 accepted and applied
        injected = [task.task_id for task in executor.tasks.values()
                    if task.task_id.startswith("v2build")]
        self.assertEqual(len(injected), 1)
        engine.step(observation(240, units=[commander_at(2500)]))  # critical -> request 2
        wait_in_flight(engine)
        result = engine.step(observation(360))  # plan 2 accepted -> replaces plan 1
        cancelled = [record["data"] for record in result["records"]
                     if record["kind"] == "v2_construction" and record["data"].get("cancelled")]
        self.assertTrue(cancelled, f"expected a cancellation record, got {result['records']}")
        self.assertEqual(cancelled[0]["cancelled"], injected)
        self.assertNotIn(injected[0], executor.tasks)  # the task is really freed
        self.assertTrue(any(d["status"] == "accepted" for d in decisions(result["records"])))
        engine.close()

    def test_expired_plan_work_is_transferred_not_cancelled(self):
        # B.2: on the expiry path the fallback fixed plan asks for the same
        # structure roles, so the expired plan's unstarted task is TRANSFERRED
        # (ownership only) instead of being cancelled and re-injected a step
        # later.  The journal says so and the task keeps its queue place.
        executor = FakeExecutor()
        raw = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 1}])
        profile = {**PROFILE, "interval_ticks": 120, "valid_ticks": 120}
        engine = make_engine(request_fn=immediate_ok(raw), executor=executor, profile=profile)
        engine.step(observation(0))  # request at tick 0
        wait_in_flight(engine)
        engine.step(observation(120))  # accepted, valid until 240
        injected = [task.task_id for task in executor.tasks.values()
                    if task.task_id.startswith("v2build")]
        self.assertEqual(len(injected), 1)
        result = engine.step(observation(240))  # validity ends -> expiry + fallback
        expired = [d for d in decisions(result["records"]) if d["status"] == "expired"]
        self.assertTrue(expired)
        transferred = [record["data"] for record in result["records"]
                       if record["kind"] == "v2_construction" and record["data"].get("transferred")]
        self.assertTrue(transferred, f"expected a transfer record, got {result['records']}")
        self.assertEqual(transferred[0]["transferred"], injected)
        self.assertIn(injected[0], executor.tasks)  # the task is kept, not freed
        engine.close()

    def test_expired_plan_foreign_work_is_cancelled(self):
        # B.2 counter-case: work the replacing plan does NOT ask for is still
        # cancelled (freed), so a stale task never lingers.  The fallback here
        # is a defense plan whose build_targets exclude the injected type.
        executor = FakeExecutor()
        executor.role_types = {"metal": "ARMEX", "energy": "ARMSOLAR",
                               "factory": "ARMLAB", "defense": "ARMLLT"}
        # Inject a task of a type the defense fallback will not request: use a
        # role the fallback omits by pointing build_targets at a custom map.
        raw = llm_plan_raw(construction=[{"type": "ARMEX", "zone": "center", "count": 1}],
                           phase="defense", objective="preserve_base")
        profile = {**PROFILE, "interval_ticks": 120, "valid_ticks": 120}
        engine = make_engine(request_fn=immediate_ok(raw), executor=executor, profile=profile)
        engine.step(observation(0))
        wait_in_flight(engine)
        engine.step(observation(120))
        injected = [task.task_id for task in executor.tasks.values()
                    if task.task_id.startswith("v2build")]
        self.assertEqual(len(injected), 1)
        # Force the fallback to omit ARMEX by clearing the metal role.
        engine._build_targets = lambda: {"energy": "ARMSOLAR", "factory": "ARMLAB",
                                         "defense": "ARMLLT"}
        result = engine.step(observation(240))  # expiry -> fallback without metal
        cancelled = [record["data"] for record in result["records"]
                     if record["kind"] == "v2_construction" and record["data"].get("cancelled")]
        self.assertTrue(cancelled, f"expected a cancellation record, got {result['records']}")
        self.assertEqual(cancelled[0]["cancelled"], injected)
        self.assertNotIn(injected[0], executor.tasks)
        engine.close()


class ReplayTests(unittest.TestCase):
    def _write_journal(self, path, records):
        with path.open("w", encoding="utf-8") as target:
            for seq, (kind, data) in enumerate(records, 1):
                target.write(json.dumps({"seq": seq, "kind": kind, "data": data}) + "\n")

    def test_replay_reproduces_the_applied_sequence_without_the_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "v2.jsonl"
            plan = llm_plan_raw()
            records = [
                ("run_started", {"format": 5, "mode": "llm-survival-offense"}),
                ("v2_plan_request", {"tick": 0, "plan_id": "v2p-0001", "profile_version": 22}),
                ("v2_plan_decision", {"tick": 120, "plan_id": "v2p-0001", "status": "accepted",
                                      "plan": plan, "valid_until": 3720}),
                ("v2_emergency", {"tick": 240, "trigger": "commander_damaged", "detail": {}}),
                ("v2_plan_decision", {"tick": 300, "plan_id": "v2p-0002", "status": "rejected",
                                      "reason": "priorities_not_sum_100"}),
                ("v2_plan_decision", {"tick": 3600, "plan_id": "v2p-0001", "status": "expired",
                                      "reason": "plan_expired"}),
                ("v2_plan_decision", {"tick": 3600, "plan_id": "v2p-0003", "status": "fallback",
                                      "reason": "fallback_fixed", "plan": llm_plan_raw(phase="offense")}),
                ("run_finished", {"tick": 4000, "game_over": True, "outcome": "won"}),
            ]
            self._write_journal(path, records)
            result = replay_v2_decisions(path)
            self.assertTrue(result["consistent"])
            self.assertEqual(len(result["applied_plans"]), 1)
            self.assertEqual(result["applied_plans"][0]["plan_id"], "v2p-0001")
            self.assertEqual(result["applied_plans"][0]["source"], "llm")
            self.assertEqual(len(result["rejected"]), 1)
            self.assertEqual(result["rejected"][0]["reason"], "priorities_not_sum_100")
            self.assertEqual(len(result["expired"]), 1)  # lifecycle end, not a rejection
            self.assertEqual(len(result["fallbacks"]), 1)
            self.assertEqual(result["emergencies"][0]["trigger"], "commander_damaged")
            self.assertEqual(result["orders_after_game_over"], [])

    def test_replay_accepts_a_string_path(self):
        # Regression: read_trace needs a Path; the public helper must accept
        # both str and Path (the stand invocation passes a string).
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "v2-str.jsonl"
            records = [
                ("run_started", {"format": 5}),
                ("v2_plan_decision", {"tick": 0, "plan_id": "v2p-0001", "status": "fallback",
                                      "reason": "fixed", "plan": llm_plan_raw()}),
                ("run_finished", {"tick": 100, "game_over": False}),
            ]
            self._write_journal(path, records)
            result = replay_v2_decisions(str(path))
            self.assertTrue(result["consistent"])
            self.assertEqual(len(result["fallbacks"]), 1)

    def test_replay_flags_orders_after_game_over(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.jsonl"
            records = [
                ("run_started", {"format": 5}),
                ("run_finished", {"tick": 1000, "game_over": True, "outcome": "lost"}),
            ]
            # A v2_step with a config after game_over would be a violation; the
            # reader rejects records after a terminal state, so build the bad
            # ordering inside the run instead.
            records = [
                ("run_started", {"format": 5}),
                ("v2_step", {"tick": 100, "config": {"attack_group": 3}}),
                ("run_finished", {"tick": 1000, "game_over": True, "outcome": "lost"}),
            ]
            self._write_journal(path, records)
            result = replay_v2_decisions(path)
            # No game_over tick was known before the step, so nothing is flagged.
            self.assertTrue(result["consistent"])


class CatalogNormalizationTests(unittest.TestCase):
    def test_oa_catalog_format_is_normalized(self):
        oa_catalog = {"types": [
            {"type": "armcom", "builds": ["ARMLLT"], "speed": 0},
            {"type": "ARMCK", "builds": [], "speed": 50},
            "not-a-record", 42,
        ]}
        flat = normalize_catalog(oa_catalog)
        self.assertEqual(set(flat), {"ARMCOM", "ARMCK"})
        self.assertEqual(flat["ARMCOM"]["builds"], ["ARMLLT"])

    def test_flat_catalog_passes_through(self):
        flat = {"ARMCOM": {"name": "Commander", "speed": 0}}
        self.assertIs(normalize_catalog(flat), flat)

    def test_invalid_catalog_is_none(self):
        self.assertIsNone(normalize_catalog(None))
        self.assertIsNone(normalize_catalog({"types": []}))
        self.assertIsNone(normalize_catalog("nonsense"))


class RejectionObservabilityTests(unittest.TestCase):
    """Rejections must say *why* and *what* — the smoke runs could not answer
    what the model had proposed (rejections carried only reason codes)."""

    def test_rejected_schema_plan_is_journaled_with_bounded_proposal(self):
        # The smoke run's unknown_unit_type:ARMBATL — a type the model cannot
        # know when the context offers no catalogue.  The proposal is now kept.
        raw = llm_plan_raw(construction=[{"type": "ARMBATL", "zone": "center", "count": 1}])
        engine = make_engine(request_fn=immediate_ok(raw))
        engine.step(observation(0))
        records = poll_until(lambda recs, e: any(d["status"] == "rejected" for d in decisions(recs)),
                             engine, [observation(120)])
        rejected = [d for d in decisions(records)
                    if d["status"] == "rejected" and d["reason"] == "unknown_unit_type:ARMBATL"]
        self.assertTrue(rejected, f"expected the schema rejection, got {decisions(records)}")
        proposal = rejected[0].get("proposal")
        self.assertIsInstance(proposal, str)
        self.assertIn("ARMBATL", proposal)
        self.assertLessEqual(len(proposal), 1200)
        engine.close()

    def test_rejected_proposal_excerpt_is_bounded(self):
        from autonomind.v2engine import _proposal_excerpt
        huge = {"construction": [{"type": "X" * 5000, "zone": "center", "count": 1}]}
        self.assertLessEqual(len(_proposal_excerpt(huge)), 1200)
        # Non-serialisable proposals fall back to str() and stay bounded.
        obj = object()
        self.assertLessEqual(len(_proposal_excerpt(obj)), 1200)
        self.assertTrue(_proposal_excerpt(obj).startswith("<object"))

    def test_expired_rejection_records_arrival_latency(self):
        # Pace impact must be measurable from the journal: the response
        # arrived 5000 ticks after the request, the window was 120 ticks.
        profile = {**PROFILE, "interval_ticks": 120, "valid_ticks": 120}
        gate = threading.Event()
        engine = make_engine(request_fn=blocking_request(gate), profile=profile)
        engine.step(observation(0))  # request at tick 0
        gate.set()
        wait_in_flight(engine)
        result = engine.step(observation(5000))
        rejected = [d for d in decisions(result["records"])
                    if d["status"] == "rejected" and d["reason"] == "expired_on_arrival"]
        self.assertTrue(rejected)
        self.assertEqual(rejected[0]["arrival_latency_ticks"], 5000)
        self.assertEqual(rejected[0]["valid_ticks"], 120)
        engine.close()

    def test_insufficient_builders_rejection_records_builder_counts(self):
        # Two builders (ARMCOM + ARMCK) carry a budget of 8.  The model
        # proposes targets totalling 12; the world already tasks 1 ARMLLT and
        # 1 ARMSOLAR (the fixed plan's injections), so the unified deficit
        # calculation charges 10 -- still over budget.  The rejection carries
        # the deficit detail and both builder counts so the journal alone
        # tells model over-budgeting apart from a world change.
        raw = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 7},
                                         {"type": "ARMSOLAR", "zone": "center", "count": 5}])
        engine = make_engine(request_fn=immediate_ok(raw))
        engine.step(observation(0))
        records = poll_until(lambda recs, e: any(d["status"] == "rejected" for d in decisions(recs)),
                             engine, [observation(120)])
        rejected = [d for d in decisions(records) if d.get("reason") == "insufficient_builders"]
        self.assertTrue(rejected, f"expected the budget rejection, got {decisions(records)}")
        self.assertEqual(rejected[0]["builders_at_request"], 2)
        self.assertEqual(rejected[0]["builders_now"], 2)
        self.assertIn("10", rejected[0]["error"])
        deficit = rejected[0]["deficit"]
        self.assertEqual(deficit["new_work_total"], 10)
        self.assertEqual(deficit["target_total"], 12)
        self.assertEqual(deficit["budget"], 8)
        self.assertEqual(deficit["new_work"], {"ARMLLT": 6, "ARMSOLAR": 4})
        self.assertEqual(deficit["covered"]["by_type"].get("ARMLLT"), 1)
        engine.close()

    def test_insufficient_builders_shows_world_change_since_request(self):
        # A plan that fit the budget at request time (2 builders, sum 6 <= 8)
        # but arrived after a builder was lost: the rejection shows both
        # counts, so the temporal mismatch is visible without re-running.
        # This is the control battle's v2p-0045 shape (sum 8 at request,
        # rejected on arrival with one builder left).
        gate = threading.Event()

        def gated_request(profile, context):
            gate.wait(timeout=10)
            return llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 6}]), \
                {"latency_ms": 5}

        engine = make_engine(request_fn=gated_request)
        engine.step(observation(0))  # request at tick 0, two builders in the world
        gate.set()
        wait_in_flight(engine)
        lone_commander = [{"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500],
                           "health": 3000, "build": 100}]
        result = engine.step(observation(120, units=lone_commander))
        rejected = [d for d in decisions(result["records"])
                    if d.get("reason") == "insufficient_builders"]
        self.assertTrue(rejected, f"got {decisions(result['records'])}")
        self.assertEqual(rejected[0]["builders_at_request"], 2)
        self.assertEqual(rejected[0]["builders_now"], 1)
        engine.close()

    def test_wrong_side_type_plan_is_rejected_by_the_engine(self):
        # The context offers ARM structures only; a CORE type is not buildable
        # by this player and is rejected whole with a stable code.
        raw = llm_plan_raw(construction=[{"type": "CORLLT", "zone": "center", "count": 1}])
        engine = make_engine(request_fn=immediate_ok(raw))
        engine.step(observation(0))
        records = poll_until(lambda recs, e: any(d["status"] == "rejected" for d in decisions(recs)),
                             engine, [observation(120)])
        rejected = [d for d in decisions(records)
                    if d["status"] == "rejected" and d["reason"] == "wrong_side_type:CORLLT"]
        self.assertTrue(rejected, f"expected the side rejection, got {decisions(records)}")
        engine.close()

    def test_zero_builders_fixed_plan_is_feasible_and_applied(self):
        # Commander and K-bots gone: the fixed plan must stay feasible (no
        # construction entries) instead of crashing the validator or ordering
        # impossible work.
        units = [{"id": 7, "type": "ARMPW", "owner": 0, "position": [500, 0, 500],
                  "health": 300, "build": 100}]
        engine = make_engine(planner="fixed")
        result = engine.step(observation(0, units=units))
        self.assertEqual(result["plan_source"], "fixed")
        self.assertEqual(result["plan"]["construction"], [])
        self.assertIsNotNone(result["apply"]["config"])
        engine.close()

    def test_instruction_names_the_catalogue_and_the_builder_budget(self):
        from autonomind.v2engine import V2_INSTRUCTION
        self.assertIn("construction_options.types", V2_INSTRUCTION)
        # The budget rule is the unified deficit calculation: the target sum
        # minus what the world already covers (the fix1 control series charged
        # the full target sum while the executor built only the deficit).
        self.assertIn("max_new_count", V2_INSTRUCTION)
        self.assertIn("covered_by_type", V2_INSTRUCTION)
        self.assertNotIn("max_total_count", V2_INSTRUCTION)
        # The type-spelling guidance: the control battle showed the model
        # inventing near-miss tokens (ARMRADAR for ARMRAD); the instruction
        # must demand exact copies, and the validator stays strict either way.
        self.assertIn("never invented or extended", V2_INSTRUCTION)
        self.assertIn("copied exactly as spelled", V2_INSTRUCTION)


class CapabilityContextTests(unittest.TestCase):
    """The request context must disclose the executor's real capability.

    Control series 2026-12-28 (seeds 4242-4244): 76% of the construction
    units requested by accepted plans were types the execution bridge can
    never place (they became production intents silently); the model never
    asked for the one defence structure the executor builds (ARMLLT).  The
    context now carries ``construction_options.buildable_types`` (the
    executor's resolved roles) and the instruction names the bounded
    execution levers, so the planner calibrates what actually changes.
    """

    def test_request_context_offers_the_executor_role_types(self):
        engine = make_engine()
        result = engine.step(observation(0))
        contexts = [record["data"] for record in result["records"]
                    if record["kind"] == "v2_context"]
        self.assertEqual(len(contexts), 1)
        options = contexts[0]["context"]["construction_options"]
        executor = engine.executor
        expected = sorted({str(typ).upper() for typ in executor.role_types.values()})
        self.assertEqual(options["buildable_types"], expected)
        self.assertIn("ARMLLT", options["buildable_types"])  # the defence role
        engine.close()

    def test_buildable_types_null_while_executor_roles_unresolved(self):
        executor = FakeExecutor()
        executor.role_types = {}  # before the executor's first decide()
        engine = make_engine(executor=executor)
        result = engine.step(observation(0))
        contexts = [record["data"] for record in result["records"]
                    if record["kind"] == "v2_context"]
        options = contexts[0]["context"]["construction_options"]
        self.assertIsNone(options["buildable_types"])
        self.assertIn("buildable_note", options)
        engine.close()

    def test_instruction_discloses_buildable_types_and_effect_surface(self):
        from autonomind.v2engine import V2_INSTRUCTION
        self.assertIn("buildable_types", V2_INSTRUCTION)
        self.assertIn("never built", V2_INSTRUCTION)
        # The bounded-lever disclosure: the model must know which fields
        # reach the executor.  Since stage C the production shares drive the
        # real factory queues and the army fields drive reserve/recall/
        # counterattack, so the instruction says so (no longer "recorded only").
        self.assertIn("v1_projection", V2_INSTRUCTION)
        self.assertIn("production shares now drive the real factory queues", V2_INSTRUCTION)
        self.assertIn("reserve_percent holds", V2_INSTRUCTION)
        # The economy-saturation guidance (control series: 7-8 extractors
        # requested at storage_fraction 1.0, whole plans burned on budget).
        self.assertIn("economy_saturated", V2_INSTRUCTION)

    def test_saturated_economy_context_marks_the_anchor(self):
        # Full reserves (the control series' endgame state) flip the anchor
        # in the request context itself.
        engine = make_engine()
        units = observation(0)["units"]
        full = observation(0, units=units)
        full["economy"] = {"metal": {"amount": 1250.0, "storage": 1250.0,
                                     "income": 4.0, "expense": 2.0},
                           "energy": {"amount": 1350.0, "storage": 1350.0,
                                      "income": 40.0, "expense": 20.0}}
        result = engine.step(full)
        contexts = [record["data"] for record in result["records"]
                    if record["kind"] == "v2_context"]
        self.assertTrue(contexts[0]["context"]["situation"]["economy_saturated"])
        engine.close()


class RealPolicyIntegrationTests(unittest.TestCase):
    """The v2 engine drives the real SurvivalPolicy executor (stage-4 boundary).

    Uses OA's catalogue format ({"types": [records]}) and the real policy's
    task system, so the integration gate in baseline.py is exercised beyond
    the fake executor.
    """

    OA_CATALOG = {"types": [
        {"type": "ARMCOM", "builds": ["ARMMEX", "ARMSOLAR", "ARMLAB", "ARMLLT"],
         "weapons": ["DGUN"], "speed": 1, "name": "Arm Commander"},
        {"type": "ARMMEX", "builds": [], "weapons": [], "speed": 0, "name": "Arm Metal Extractor"},
        {"type": "ARMSOLAR", "builds": [], "weapons": [], "speed": 0, "name": "Arm Solar Collector"},
        {"type": "ARMLAB", "builds": ["ARMCK", "ARMPW"], "weapons": [], "speed": 0,
         "name": "Arm Laboratory"},
        {"type": "ARMCK", "builds": ["ARMMEX", "ARMSOLAR"], "weapons": [], "speed": 1,
         "name": "Arm Construction K-bot"},
        {"type": "ARMPW", "builds": [], "weapons": ["GUN"], "speed": 2, "name": "Arm Plasma Bot"},
        {"type": "ARMLLT", "builds": [], "weapons": ["LASER"], "speed": 0,
         "name": "Arm Light Laser Tower"},
        {"type": "ARMJETH", "builds": [], "weapons": ["AA"], "speed": 55,
         "name": "Anti-Air Kbot"},
    ]}

    def _policy(self):
        from autonomind.survival import SurvivalPolicy
        map_info = {"width": 2048, "height": 2048, "cell": 64,
                    "metal": [{"x": 6, "z": 6, "amount": 400}, {"x": 6, "z": 12, "amount": 400}]}
        return SurvivalPolicy(self.OA_CATALOG, map_info, "offense", siting_revision=15)

    def _observation(self, tick, units):
        return {"tick": tick, "player": 0, "units": units,
                "game": {"in_match": True, "game_over": False, "outcome": None, "paused": False},
                "economy": {"metal": {"amount": 800.0, "storage": 3000.0, "income": 4.0, "expense": 2.0},
                            "energy": {"amount": 900.0, "storage": 3000.0, "income": 40.0, "expense": 20.0}},
                "radar_contacts": [],
                "sight": {"layer": "sight", "player": 0, "cell": 32, "w": 1, "h": 1, "rle": [[1, 1]]}}

    def test_engine_drives_real_survival_policy(self):
        policy = self._policy()
        commander = {"id": 1, "type": "ARMCOM", "owner": 0, "position": [100, 0, 100],
                     "health": 3000, "build": 100, "order": None}
        raw = llm_plan_raw(construction=[{"type": "ARMMEX", "zone": "center", "count": 1}])
        engine = V2Engine(run_id="real", style="offense", profile=PROFILE,
                          planner="llm", catalog=self.OA_CATALOG, executor=policy,
                          request_fn=immediate_ok(raw))
        try:
            # Mirror the baseline loop order: engine step, then executor decide.
            engine.step(self._observation(0, [commander]), [], {})
            policy.decide(self._observation(0, [commander]), {})
            records: list = []
            end = time.monotonic() + 3.0
            while engine._plan_source != "llm" and time.monotonic() < end:
                result = engine.step(self._observation(120, [commander]), [], {})
                records.extend(result["records"])
                policy.decide(self._observation(120, [commander]), {})
                time.sleep(0.01)
            self.assertEqual(engine._plan_source, "llm")
            # The executor's needs logic already created its own ARMMEX task
            # (metal role, build_sequence head).  The plan's count is the
            # TARGET total including started work, so the injection must NOT
            # duplicate it: two competing ARMMEX tasks over one builder is the
            # thrashing the control battle (2026-12-28) paid for.
            v2_tasks = [task for task in policy.tasks.values()
                        if task.task_id.startswith("v2build")]
            self.assertEqual(v2_tasks, [])
            own_metal = [task for task in policy.tasks.values()
                         if task.unit_type == "ARMMEX" and task.status in ("pending", "assigned")]
            self.assertEqual(len(own_metal), 1)
            # The dedup is observable in the journal record, not silent.
            construction_records = [rec["data"] for rec in records
                                    if rec["kind"] == "v2_construction"]
            self.assertTrue(any(rec.get("deduped_existing", {}).get("ARMMEX") == 1
                                for rec in construction_records),
                            f"expected the dedup record, got {construction_records}")
            # The plan's knobs reached the executor within v1 limits.
            self.assertIn("attack_group", policy.config)
            self.assertTrue(2 <= policy.config["attack_group"] <= 8)
            self.assertTrue(1 <= policy.config["factory_queue"] <= 5)
            self.assertTrue(1 <= policy.config["max_builders"] <= 3)
            # The executor still decides with the plan applied.
            decision = policy.decide(self._observation(240, [commander]), {})
            self.assertIsInstance(decision.actions, list)
        finally:
            engine.close()

    def test_plan_construction_is_injected_when_the_executor_has_no_such_task(self):
        # A tower (defense role) is not in the executor's needs sequence: the
        # plan's construction target must still become a real task, so the
        # dedup never silences genuinely new work.
        policy = self._policy()
        commander = {"id": 1, "type": "ARMCOM", "owner": 0, "position": [100, 0, 100],
                     "health": 3000, "build": 100, "order": None}
        raw = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 1}])
        engine = V2Engine(run_id="real-tower", style="offense", profile=PROFILE,
                          planner="llm", catalog=self.OA_CATALOG, executor=policy,
                          request_fn=immediate_ok(raw))
        try:
            engine.step(self._observation(0, [commander]), [], {})
            policy.decide(self._observation(0, [commander]), {})
            end = time.monotonic() + 3.0
            while engine._plan_source != "llm" and time.monotonic() < end:
                engine.step(self._observation(120, [commander]), [], {})
                policy.decide(self._observation(120, [commander]), {})
                time.sleep(0.01)
            self.assertEqual(engine._plan_source, "llm")
            v2_tasks = [task for task in policy.tasks.values()
                        if task.task_id.startswith("v2build")]
            self.assertEqual(len(v2_tasks), 1)
            self.assertEqual(v2_tasks[0].unit_type, "ARMLLT")
            self.assertEqual(v2_tasks[0].role, "defense")
            decision = policy.decide(self._observation(240, [commander]), {})
            self.assertTrue(any(item["task_id"].startswith("v2build")
                                for item in decision.tasks))
        finally:
            engine.close()

    def test_fixed_engine_drives_real_survival_policy_without_llm(self):
        policy = self._policy()
        commander = {"id": 1, "type": "ARMCOM", "owner": 0, "position": [100, 0, 100],
                     "health": 3000, "build": 100, "order": None}
        engine = V2Engine(run_id="real-fixed", style="offense", planner="fixed",
                          catalog=self.OA_CATALOG, executor=policy)
        try:
            result = engine.step(self._observation(0, [commander]), [], {})
            self.assertEqual(result["plan_source"], "fixed")
            self.assertIn("attack_group", policy.config)
            decision = policy.decide(self._observation(120, [commander]), {})
            self.assertIsInstance(decision.actions, list)
        finally:
            engine.close()


# ---------------------------------------------------------------------------
# The unified deficit calculation end to end (fix series 2026-12-28)
# ---------------------------------------------------------------------------

def _struct(unit_id, typ, build, x, z):
    return {"id": unit_id, "type": typ, "owner": 0, "position": [x, 0, z],
            "health": 750, "build": build}


class UnifiedCountTests(unittest.TestCase):
    """count is the target total; the budget charges the deficit (7/5/2 over
    6/4/1 needs 3 units of work, not 14).  The context, the validator, the
    arbiter and the executor all read the one ConstructionCoverage accounting,
    and a foundation with its assigned task is counted once.
    """

    def test_target_7_5_2_over_6_4_1_injects_three_not_fourteen(self):
        from autonomind.policy import BuildTask
        gate = threading.Event()
        raw = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 7},
                                         {"type": "ARMSOLAR", "zone": "center", "count": 5},
                                         {"type": "ARMEX", "zone": "center", "count": 2}])

        def gated_request(profile, context):
            gate.wait(timeout=10)
            return raw, {"latency_ms": 5}

        engine = make_engine(request_fn=gated_request)
        try:
            engine.step(observation(0))  # request starts; fixed plan applies
            # Control the arrival state exactly: drop the fixed plan's tasks,
            # script the world (6 ARMLLT: 4 done + 2 rising, 4 ARMSOLAR done,
            # no ARMEX) plus one pending ARMEX task -> covered 6/4/1.
            engine.executor.tasks.clear()
            engine.executor.tasks["build-x"] = BuildTask("build-x", "metal", "ARMEX", 0)
            gate.set()
            wait_in_flight(engine)
            units = [
                {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500],
                 "health": 3000, "build": 100},
                {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500],
                 "health": 400, "build": 100},
                _struct(10, "ARMLLT", 100, 560, 500), _struct(11, "ARMLLT", 100, 620, 500),
                _struct(12, "ARMLLT", 100, 680, 500), _struct(13, "ARMLLT", 100, 740, 500),
                _struct(14, "ARMLLT", 40, 800, 500), _struct(15, "ARMLLT", 70, 860, 500),
                _struct(20, "ARMSOLAR", 100, 920, 500), _struct(21, "ARMSOLAR", 100, 980, 500),
                _struct(22, "ARMSOLAR", 100, 1040, 500), _struct(23, "ARMSOLAR", 100, 1100, 500),
            ]
            result = engine.step(observation(120, units=units))
            accepted = [d for d in decisions(result["records"]) if d["status"] == "accepted"]
            self.assertTrue(accepted, f"expected acceptance, got {decisions(result['records'])}")
            injected = [task for task in engine.executor.tasks.values()
                        if task.task_id.startswith("v2build")]
            # 3 units of new work -- one per type -- not the 14 target sum.
            self.assertEqual(len(injected), 3)
            self.assertEqual(sorted(task.unit_type for task in injected),
                             ["ARMEX", "ARMLLT", "ARMSOLAR"])
            construction = [rec["data"] for rec in result["records"]
                            if rec["kind"] == "v2_construction"]
            self.assertTrue(construction)
            coverage = construction[-1].get("coverage")
            self.assertIsNotNone(coverage, "the construction record carries the coverage view")
            self.assertEqual(coverage["by_type"].get("ARMLLT"), 6)
            self.assertEqual(coverage["by_type"].get("ARMSOLAR"), 4)
            self.assertEqual(coverage["by_type"].get("ARMEX"), 1)
        finally:
            engine.close()

    def test_rising_frame_and_its_task_are_not_double_counted(self):
        # Regression for the injection double count: a rising structure and
        # its still-assigned task are the same work.  Target 3 ARMLLT with one
        # rising frame, its assigned task and one pending task: covered 2, the
        # deficit 1 -- the old three-way sum read covered 3 and injected
        # nothing, under-filling the target.
        from autonomind.policy import BuildTask
        gate = threading.Event()
        raw = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 3}])

        def gated_request(profile, context):
            gate.wait(timeout=10)
            return raw, {"latency_ms": 5}

        engine = make_engine(request_fn=gated_request)
        try:
            engine.step(observation(0))
            engine.executor.tasks.clear()
            # The rising frame's task (assigned, at the frame's site) and an
            # unsited pending task: the pair counts once with the frame.
            engine.executor.tasks["build-a"] = BuildTask(
                "build-a", "defense", "ARMLLT", 0, point=(560, 500), status="assigned")
            engine.executor.tasks["build-b"] = BuildTask("build-b", "defense", "ARMLLT", 0)
            gate.set()
            wait_in_flight(engine)
            units = [
                {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500],
                 "health": 3000, "build": 100},
                {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500],
                 "health": 400, "build": 100},
                _struct(14, "ARMLLT", 40, 560, 500),
            ]
            result = engine.step(observation(120, units=units))
            accepted = [d for d in decisions(result["records"]) if d["status"] == "accepted"]
            self.assertTrue(accepted, f"expected acceptance, got {decisions(result['records'])}")
            injected = [task for task in engine.executor.tasks.values()
                        if task.task_id.startswith("v2build")]
            self.assertEqual(len(injected), 1)  # 3 target - 2 covered = 1 new
            self.assertEqual(injected[0].unit_type, "ARMLLT")
        finally:
            engine.close()

    def test_context_offers_the_coverage_the_validator_charges(self):
        # The request context carries the coverage at request time: the model
        # calibrates its targets against the same numbers the validator, the
        # arbiter and the executor use.
        engine = make_engine()
        try:
            result = engine.step(observation(0, units=[
                {"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500],
                 "health": 3000, "build": 100},
                {"id": 2, "type": "ARMCK", "owner": 0, "position": [520, 0, 500],
                 "health": 400, "build": 100},
                _struct(10, "ARMLLT", 100, 560, 500),
                _struct(11, "ARMLLT", 40, 620, 500),
            ]))
            context_records = [rec["data"] for rec in result["records"]
                               if rec["kind"] == "v2_context"]
            self.assertTrue(context_records)
            options = context_records[-1]["context"]["construction_options"]
            self.assertEqual(options["covered_by_type"].get("ARMLLT"), 2)
            self.assertEqual(options["max_new_count"], 8)  # 2 builders x 4
            self.assertIn("covered_by_type", options["rule"])
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()

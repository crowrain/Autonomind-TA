"""D.1 acceptance tests: predictive replanning, adaptive arrival window,
rejection feedback / backoff, plan retention, sectional construction salvage.

The fix5 control series lost LLM coverage (24-37% of steps) to two
mechanisms: a ~6 s wall-clock answer advanced 5-7.4k game ticks while
``valid_ticks`` was 3600 (``expired_on_arrival``), and a valid fixed plan
suppressed LLM requests for its whole validity.  These tests pin the
tick-based fixes: requests start before expiry, the arrival window adapts
to measured tick latency (never beyond 3x validity), rejections keep the
still-valid plan and feed the next context, and only construction-only
failures may salvage their independent sections after full re-validation.
"""

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from test_v2engine import (CATALOG, PROFILE, FakeExecutor, decisions,
                           llm_plan_raw, make_engine, observation,
                           poll_until, wait_in_flight)


def request_sequence(responses):
    """request_fn returning each response in turn (last one repeats)."""
    calls = []
    contexts = []

    def request_fn(profile, context):
        calls.append(1)
        contexts.append(context)
        return responses[min(len(calls) - 1, len(responses) - 1)], {"latency_ms": 5}

    request_fn.calls = calls
    request_fn.contexts = contexts
    return request_fn


def gated_sequence(plans):
    """Each request blocks on its own gate, in order."""
    gates = [threading.Event() for _ in plans]

    def request_fn(profile, context):
        index = min(request_fn.calls, len(plans) - 1)
        request_fn.calls += 1
        gates[index].wait(timeout=10)
        return plans[index], {"latency_ms": 5}

    request_fn.calls = 0
    request_fn.gates = gates
    return request_fn


class PredictiveReplanTests(unittest.TestCase):
    def test_request_starts_before_current_plan_expires(self):
        engine = make_engine(request_fn=request_sequence([llm_plan_raw()]))
        engine.step(observation(0))
        poll_until(lambda recs, e: e._plan_source == "llm", engine, [observation(120)])
        self.assertEqual(engine._plan_source, "llm")
        valid_until = engine._valid_until_tick
        # No fallback was registered between acceptance and the next request:
        # the predictive start fires while the LLM plan is still valid.
        result = engine.step(observation(valid_until - 120))
        self.assertEqual(result["plan_source"], "llm")
        requests = [r for r in result["records"] if r["kind"] == "v2_plan_request"]
        self.assertTrue(requests, "predictive replan did not start before expiry")
        engine.close()

    def test_arrival_window_adapts_to_measured_tick_latency(self):
        # First answer arrives 3400 ticks late (within valid 3600) and is
        # accepted; the measured latency widens the window to ~4490, so a
        # second answer 4000 ticks late is applicable -- while a first
        # request with no history stays strict (see test_v2engine).
        engine = make_engine(request_fn=gated_sequence([llm_plan_raw(), llm_plan_raw()]))
        engine.step(observation(0))
        engine._in_flight  # noqa - request started
        request_fn = engine.request_fn
        request_fn.gates[0].set()
        wait_in_flight(engine)
        result = engine.step(observation(3400))
        self.assertEqual(result["plan_source"], "llm")
        # Predictive lead now exceeds the fresh validity: a second request
        # must already be in flight.
        self.assertIsNotNone(engine._in_flight)
        request_fn.gates[1].set()
        wait_in_flight(engine)
        result = engine.step(observation(7400))
        accepted = [d for d in decisions(result["records"]) if d["status"] == "accepted"]
        self.assertTrue(accepted, f"adapted window rejected a 4000-tick arrival: {decisions(result['records'])}")
        self.assertEqual(accepted[0]["arrival_latency_ticks"], 4000)
        engine.close()

    def test_rejection_keeps_valid_plan_and_backs_off(self):
        over_budget = llm_plan_raw(construction=[
            {"type": "ARMLLT", "zone": "center", "count": 7},
            {"type": "ARMSOLAR", "zone": "center", "count": 5}])
        request_fn = request_sequence([over_budget, llm_plan_raw()])
        engine = make_engine(request_fn=request_fn)
        engine.step(observation(0))
        records = poll_until(
            lambda recs, e: any(d["status"] == "rejected" for d in decisions(recs)),
            engine, [observation(120)])
        rejected = [d for d in decisions(records) if d["status"] == "rejected"]
        self.assertTrue(rejected)
        self.assertEqual(rejected[0]["kept_plan_id"], engine._active_plan_id)
        self.assertGreater(rejected[0]["kept_valid_until"], 120)
        self.assertGreater(rejected[0]["retry_at_tick"], 120)
        # The fixed plan is still the executing plan; no new request yet.
        self.assertEqual(engine._plan_source, "fixed")
        self.assertEqual(len(request_fn.calls), 1)
        # After the backoff the retry runs and the good plan is accepted.
        poll_until(lambda recs, e: e._plan_source == "llm",
                   engine, [observation(rejected[0]["retry_at_tick"])])
        self.assertEqual(engine._plan_source, "llm")
        # The retry's context carried the rejection feedback.
        self.assertIn("planner_feedback", request_fn.contexts[1])
        self.assertEqual(request_fn.contexts[1]["planner_feedback"]["reason"],
                         "insufficient_builders")
        engine.close()


class SectionalSalvageTests(unittest.TestCase):
    def _accept_first(self, engine, first_plan):
        engine.step(observation(0))
        poll_until(lambda recs, e: e._plan_source == "llm", engine, [observation(120)])
        self.assertEqual(engine._plan_source, "llm")

    def test_construction_only_failure_salvages_independent_sections(self):
        first = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 2}])
        second = llm_plan_raw(
            construction=[{"type": "ARMLLT", "zone": "center", "count": 9},
                          {"type": "ARMSOLAR", "zone": "center", "count": 9}],
            production={"anti_air": 30, "ground_combat": 50, "constructors": 20})
        engine = make_engine(request_fn=request_sequence([first, second]))
        self._accept_first(engine, first)
        # Predictive replan fires before the first plan expires; the
        # collection lands on a following step at the same tick.
        engine.step(observation(engine._valid_until_tick - 60))
        records = poll_until(
            lambda recs, e: any(d.get("salvaged_construction") for d in decisions(recs)),
            engine, [observation(engine._valid_until_tick - 60)])
        salvaged = [d for d in decisions(records) if d.get("salvaged_construction")]
        self.assertTrue(salvaged, f"no salvage: {decisions(records)}")
        plan = salvaged[0]["plan"]
        self.assertEqual(plan["construction"], first["construction"])
        self.assertEqual(plan["production"], second["production"])
        self.assertEqual(salvaged[0]["salvage_reason"], "insufficient_builders")
        self.assertEqual(salvaged[0]["construction_source"], "previous_llm_plan")
        engine.close()

    def test_schema_failure_is_never_salvaged(self):
        first = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 2}])
        bad = llm_plan_raw(phase="not_a_phase")
        engine = make_engine(request_fn=request_sequence([first, bad]))
        self._accept_first(engine, first)
        records = poll_until(
            lambda recs, e: any(d["status"] == "rejected" for d in decisions(recs)),
            engine, [observation(engine._valid_until_tick - 60),
                     observation(engine._valid_until_tick)])
        rejected = [d for d in decisions(records) if d["status"] == "rejected"]
        self.assertTrue(rejected)
        self.assertEqual(rejected[0]["reason"], "bad_phase")
        self.assertFalse(any(d.get("salvaged_construction") for d in decisions(records)))
        engine.close()

    def test_salvage_fails_when_donor_is_also_infeasible_now(self):
        first = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 8}])
        second = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 9}])
        request_fn = gated_sequence([first, second])
        engine = make_engine(request_fn=request_fn)
        engine.step(observation(0))
        request_fn.gates[0].set()
        wait_in_flight(engine)
        self.assertEqual(engine.step(observation(120))["plan_source"], "llm")
        # Second request in flight (predictive); a builder is lost before
        # arrival, so both the proposal and the donor exceed the new budget.
        request_fn.gates[1].set()
        wait_in_flight(engine)
        lone = [{"id": 1, "type": "ARMCOM", "owner": 0, "position": [500, 0, 500],
                 "health": 3000, "build": 100}]
        # The donor plan's injected tasks have completed/been lost: with no
        # coverage left, the donor target (8) exceeds the 1-builder budget.
        engine.executor.tasks = {}
        engine.step(observation(3600, units=lone))
        records = poll_until(
            lambda recs, e: any(d["status"] == "rejected" for d in decisions(recs)),
            engine, [observation(3600, units=lone)])
        rejected = [d for d in decisions(records) if d["status"] == "rejected"]
        self.assertTrue(rejected, f"got {decisions(records)}")
        self.assertEqual(rejected[0]["reason"], "insufficient_builders")
        self.assertFalse(any(d.get("salvaged_construction") for d in decisions(records)))
        engine.close()


class PlanClassTests(unittest.TestCase):
    def test_fresh_llm_then_extension(self):
        engine = make_engine(request_fn=request_sequence([llm_plan_raw()]))
        engine.step(observation(0))
        records = poll_until(lambda recs, e: e._plan_source == "llm",
                             engine, [observation(120)])
        fresh = [r["data"] for r in records if r["kind"] == "v2_step"
                 and r["data"].get("plan_class") == "fresh_llm"]
        self.assertTrue(fresh)
        nxt = engine.step(observation(240))
        step = [r for r in nxt["records"] if r["kind"] == "v2_step"][0]["data"]
        self.assertEqual(step["plan_class"], "llm_extension")
        self.assertGreater(step["plan_age_ticks"], 0)
        engine.close()


if __name__ == "__main__":
    unittest.main()

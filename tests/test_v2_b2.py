"""B.2 acceptance tests: construction failure memory, suppression, ownership
transfer, zone availability and real-coordinate task journalling.

The fix2 control series (2026-12-28) showed the same types re-injected into the
same contested areas while the executor kept burning attempts there (36
missing_build_order, 18 site_contested, 9 order_wiped_by_defense transitions;
five failed tasks).  B.2 fixes the confirmed v2-layer causes:

- a build-failure memory suppresses re-injection of a type whose work keeps
  losing orders/sites (bounded by a TTL, never a permanent block; the failure
  detail is journalled and shown in the context);
- pending work the replacing plan asks for too is transferred (ownership only)
  instead of being cancelled and re-injected under a new id;
- the planner is told explicitly where construction cannot be realised
  (zone_facts / unavailable_zones) and why a type produces nothing
  (recent_build_failures);
- every injected task's real coordinates and lifecycle (sited / evicted /
  resited / completed / failed) are journalled, so «фактическое размещение»
  and eviction recovery are verifiable per battle.

These tests drive the engine's observation/apply logic directly (deterministic)
plus the end-to-end wiring through step().
"""

import unittest

from autonomind.policy import BuildTask
from autonomind.v2engine import FAILURE_MEMORY_TICKS

from tests.test_v2engine import (CATALOG, PROFILE, FakeExecutor, commander_at,
                                 immediate_ok, llm_plan_raw, make_engine, observation,
                                 wait_in_flight)


class _FactsExecutor(FakeExecutor):
    """FakeExecutor with a read-only site_facts view for the zone tests."""

    def __init__(self, facts=None):
        super().__init__()
        self._facts = facts if facts is not None else {
            "blocked_points": [], "hazard_points": [], "enemy_holds": [], "metal_sites": []}

    def site_facts(self, limit=256):
        return self._facts


def _engine(executor=None, plan=None, style="offense"):
    return make_engine(request_fn=immediate_ok(plan or llm_plan_raw()),
                       executor=executor or FakeExecutor(), style=style)


def _events(records, kind="v2_task_event"):
    return [record["data"] for record in records if record["kind"] == kind]


class BuildFailureObservationTests(unittest.TestCase):
    """_observe_build_tasks records failure transitions with reason/zone/tick."""

    def _observe(self, engine, tick):
        return engine._observe_build_tasks({"tick": tick})

    def test_failure_transition_is_recorded_once_per_reason(self):
        engine = _engine()
        engine.world.update(observation(0))
        task = BuildTask("v2build-0001", "defense", "ARMLLT", 0)
        engine.executor.tasks["v2build-0001"] = task
        engine._injected["v2p-0001"] = {"v2build-0001": "ARMLLT@center"}
        self._observe(engine, 100)  # first sight: pending, no error
        task.status = "pending"
        task.last_error = "missing_build_order"
        self._observe(engine, 200)  # transition -> failure recorded
        self.assertEqual(len(engine._build_failures.get("ARMLLT", [])), 1)
        self.assertEqual(engine._build_failures["ARMLLT"][0]["reason"], "missing_build_order")
        # the same reason again is not a new failure
        self._observe(engine, 300)
        self.assertEqual(len(engine._build_failures["ARMLLT"]), 1)
        # a different reason is
        task.last_error = "site_contested"
        self._observe(engine, 400)
        self.assertEqual(len(engine._build_failures["ARMLLT"]), 2)

    def test_failure_zone_comes_from_the_previous_point(self):
        engine = _engine()
        engine.world.update(observation(0))
        task = BuildTask("v2build-0001", "defense", "ARMLLT", 0)
        task.status = "assigned"
        task.point = (600, 600)
        engine.executor.tasks["v2build-0001"] = task
        engine._injected["v2p-0001"] = {"v2build-0001": "ARMLLT@center"}
        self._observe(engine, 100)  # sited at (600, 600)
        # the order is lost and the point is cleared in the same call
        task.status = "pending"
        task.point = None
        task.last_error = "missing_build_order"
        self._observe(engine, 200)
        failure = engine._build_failures["ARMLLT"][0]
        self.assertIsNotNone(failure["zone"])  # attributed to the site's zone
        self.assertEqual(failure["reason"], "missing_build_order")


class SuppressionTests(unittest.TestCase):
    """A type with fresh failures is not re-injected until the memory expires."""

    def _arm(self, failures):
        executor = FakeExecutor()
        plan = llm_plan_raw(construction=[{"type": "ARMLLT", "zone": "center", "count": 2}])
        engine = _engine(executor, plan)
        engine._build_failures["ARMLLT"] = failures
        return engine

    def test_three_fresh_failures_suppress_injection(self):
        now = 5000
        failures = [{"reason": r, "zone": None, "tick": now - 10, "task_id": f"t{i}"}
                    for i, r in enumerate(("missing_build_order", "site_contested", "structure_lost"))]
        engine = self._arm(failures)
        engine.step(observation(0))
        wait_in_flight(engine)
        result = engine.step(observation(120))  # plan accepted, apply runs
        created = [r["data"] for r in result["records"]
                   if r["kind"] == "v2_construction" and r["data"].get("created")]
        # no ARMLLT task may be created while suppressed
        for record in created:
            self.assertNotIn("ARMLLT", [t.unit_type for t in engine.executor.tasks.values()
                                        if t.task_id in record["created"]] or [])
        construction = [r["data"] for r in result["records"] if r["kind"] == "v2_construction"]
        self.assertTrue(any("ARMLLT" in (d.get("suppressed") or {}) for d in construction),
                        f"expected a suppression record, got {construction}")
        engine.close()

    def test_fewer_failures_do_not_suppress(self):
        now = 5000
        failures = [{"reason": "missing_build_order", "zone": None, "tick": now - 10, "task_id": "t0"},
                    {"reason": "site_contested", "zone": None, "tick": now - 10, "task_id": "t1"}]
        engine = self._arm(failures)
        engine.step(observation(0))
        wait_in_flight(engine)
        result = engine.step(observation(120))
        construction = [r["data"] for r in result["records"] if r["kind"] == "v2_construction"]
        self.assertFalse(any("ARMLLT" in (d.get("suppressed") or {}) for d in construction))
        # the task is injected (deficit 2, no suppression)
        self.assertTrue(any(t.unit_type == "ARMLLT" for t in engine.executor.tasks.values()))
        engine.close()

    def test_suppression_expires_with_the_memory(self):
        stale_tick = 5000 - FAILURE_MEMORY_TICKS - 1  # older than the window
        failures = [{"reason": r, "zone": None, "tick": stale_tick, "task_id": f"t{i}"}
                    for i, r in enumerate(("missing_build_order", "site_contested", "structure_lost"))]
        engine = self._arm(failures)
        engine.step(observation(0))
        wait_in_flight(engine)
        engine.step(observation(5000))  # apply at tick 5000: failures are stale
        self.assertFalse(engine._failure_suppressed("ARMLLT", 5000))
        self.assertTrue(any(t.unit_type == "ARMLLT" for t in engine.executor.tasks.values()))
        engine.close()


class TaskEventJournalTests(unittest.TestCase):
    """Injected-task lifecycle is journalled with real coordinates."""

    def _drive(self):
        engine = _engine()
        engine.world.update(observation(0))
        task = BuildTask("v2build-0001", "defense", "ARMLLT", 0)
        engine.executor.tasks["v2build-0001"] = task
        engine._injected["v2p-0001"] = {"v2build-0001": "ARMLLT@center"}
        return engine, task

    def test_sited_evicted_resited_completed(self):
        engine, task = self._drive()
        engine._observe_build_tasks({"tick": 100})  # first sight (pending)
        task.status = "assigned"
        task.point = (600, 600)
        records = engine._observe_build_tasks({"tick": 200})
        sited = [d for d in _events(records) if d["event"] == "sited"]
        self.assertEqual(len(sited), 1)
        self.assertEqual(sited[0]["point"], [600, 600])
        self.assertIsNotNone(sited[0]["zone"])
        # eviction: order lost, point cleared, reason recorded
        task.status = "pending"
        task.point = None
        task.last_error = "site_contested"
        records = engine._observe_build_tasks({"tick": 300})
        evicted = [d for d in _events(records) if d["event"] == "evicted"]
        self.assertEqual(len(evicted), 1)
        self.assertEqual(evicted[0]["reason"], "site_contested")
        self.assertEqual(evicted[0]["point"], [600, 600])  # the site it lost
        # recovery: a new site
        task.status = "assigned"
        task.point = (700, 700)
        task.last_error = None
        records = engine._observe_build_tasks({"tick": 400})
        resited = [d for d in _events(records) if d["event"] == "resited"]
        self.assertEqual(len(resited), 1)
        self.assertEqual(resited[0]["point"], [700, 700])
        # completion
        task.status = "done"
        records = engine._observe_build_tasks({"tick": 500})
        completed = [d for d in _events(records) if d["event"] == "completed"]
        self.assertEqual(len(completed), 1)
        engine.close()

    def test_failed_event_carries_the_reason(self):
        engine, task = self._drive()
        engine._observe_build_tasks({"tick": 100})
        task.status = "failed"
        task.last_error = "attempt_limit"
        task.attempts = 4
        records = engine._observe_build_tasks({"tick": 200})
        failed = [d for d in _events(records) if d["event"] == "failed"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["reason"], "attempt_limit")
        self.assertEqual(failed[0]["attempts"], 4)
        engine.close()

    def test_completed_and_failed_fire_once_on_the_transition(self):
        # A task observed "done"/"failed" across several steps is ONE
        # completion/failure, not one event per observation (the first
        # control run journalled 1250 "completed" events for 21 tasks).
        engine, task = self._drive()
        engine._observe_build_tasks({"tick": 100})  # pending
        task.status = "done"
        n_completed = 0
        for tick in (200, 300, 400, 500):
            records = engine._observe_build_tasks({"tick": tick})
            n_completed += sum(1 for d in _events(records) if d["event"] == "completed")
        self.assertEqual(n_completed, 1)  # one completion across four observations
        engine.close()

        engine, task = self._drive()
        engine._observe_build_tasks({"tick": 100})
        task.status = "failed"
        task.last_error = "attempt_limit"
        n_failed = 0
        for tick in (200, 300, 400):
            records = engine._observe_build_tasks({"tick": tick})
            n_failed += sum(1 for d in _events(records) if d["event"] == "failed")
        self.assertEqual(n_failed, 1)
        engine.close()


class ZoneAvailabilityTests(unittest.TestCase):
    """_site_facts_by_zone gives an evidence-based availability verdict."""

    def _zones(self, facts, own=()):
        executor = _FactsExecutor(facts)
        engine = _engine(executor)
        snap = engine.world.update(observation(0, units=list(own)))
        return engine._site_facts_by_zone(snap)

    def test_zone_without_metal_and_nothing_built_is_unavailable(self):
        # base structure far away (center), no metal anywhere -> the far zones
        # with no deposits and no realized structure are unavailable.
        own = [{"id": 9, "type": "ARMLLT", "owner": 0, "position": [2048, 0, 2048],
                "health": 100, "build": 100}]
        zones = self._zones({"blocked_points": [], "hazard_points": [], "enemy_holds": [],
                             "metal_sites": []}, own=own)
        unavailable = {z for z, f in zones.items() if not f["available"]}
        self.assertTrue(unavailable, "expected at least one unavailable zone")
        # the center zone holds the realized structure -> available
        self.assertTrue(zones["center"]["available"])

    def test_zone_with_all_metal_contested_is_unavailable(self):
        # one metal deposit, fully surrounded by an enemy hold, nothing built there
        facts = {"blocked_points": [], "hazard_points": [],
                 "enemy_holds": [[3000, 3100]], "metal_sites": [[3000, 3000]]}
        zones = self._zones(facts)
        metal_zone = next((z for z, f in zones.items() if f["metal_sites"] > 0), None)
        self.assertIsNotNone(metal_zone)
        self.assertFalse(zones[metal_zone]["available"])
        self.assertIn("contested", str(zones[metal_zone]["note"]))

    def test_zone_with_realized_structure_is_available(self):
        own = [{"id": 9, "type": "ARMSOLAR", "owner": 0, "position": [3000, 0, 3000],
                "health": 100, "build": 100}]
        zones = self._zones({"blocked_points": [], "hazard_points": [], "enemy_holds": [],
                             "metal_sites": []}, own=own)
        built_zone = next((z for z, f in zones.items() if f["realized"] > 0), None)
        self.assertIsNotNone(built_zone)
        self.assertTrue(zones[built_zone]["available"])

    def test_context_exposes_zone_facts_and_unavailable_zones(self):
        from autonomind.v2context import build_context
        executor = _FactsExecutor({"blocked_points": [], "hazard_points": [], "enemy_holds": [],
                                   "metal_sites": []})
        engine = _engine(executor)
        snap = engine.world.update(observation(0))
        site_facts = engine._site_facts_by_zone(snap)
        context = build_context(snap, style="offense", catalog=CATALOG, side="ARM",
                                site_facts=site_facts,
                                build_failures={"ARMLLT": {"failures": 3, "reasons": ["x"]}})
        options = context["construction_options"]
        self.assertIn("zone_facts", options)
        self.assertIn("unavailable_zones", options)
        self.assertIn("recent_build_failures", options)
        self.assertTrue(options["unavailable_zones"])
        self.assertIn("unavailable_zones", options["rule"])


class SiteFactsReadOnlyTests(unittest.TestCase):
    """policy.site_facts is a read-only diagnostic: it changes nothing."""

    def test_site_facts_does_not_mutate_state(self):
        from autonomind.policy import BaselinePolicy
        # A bare policy has the attributes site_facts reads; build a minimal one.
        policy = BaselinePolicy.__new__(BaselinePolicy)
        policy.blocked_points = {(10, 20)}
        policy._site_hazards = {(30, 40): 100}
        policy._enemy_holds = {(50, 60): 100}
        policy.metal = [(70, 80)]
        facts = policy.site_facts()
        self.assertEqual(facts["blocked_points"], [[10, 20]])
        self.assertEqual(facts["hazard_points"], [[30, 40]])
        self.assertEqual(facts["enemy_holds"], [[50, 60]])
        self.assertEqual(facts["metal_sites"], [[70, 80]])
        # nothing mutated
        self.assertEqual(policy.blocked_points, {(10, 20)})
        self.assertEqual(policy._site_hazards, {(30, 40): 100})
        self.assertEqual(policy._enemy_holds, {(50, 60): 100})
        self.assertEqual(policy.metal, [(70, 80)])


class ZoneOutcomeJournalTests(unittest.TestCase):
    """Every accepted construction entry carries its real placement outcome."""

    def _apply(self, engine, entries, coverage, tick=120):
        plan = llm_plan_raw(construction=entries)
        snapshot = {"tick": tick}
        accepted_keys = {f"{e['type']}@{e['zone']}" for e in entries}
        return engine._apply_construction(plan, snapshot, accepted_keys, "v2p-0001",
                                          coverage=coverage)

    def test_zone_outcome_records_coverage_and_injection(self):
        engine = _engine()
        engine.world.update(observation(0))
        from autonomind.v2plan import ConstructionCoverage
        _created, _prod, _dedup, outcomes, suppressed = self._apply(
            engine, [{"type": "ARMLLT", "zone": "center", "count": 2}],
            coverage=ConstructionCoverage([], []))
        self.assertEqual(len(outcomes), 1)
        entry = outcomes[0]
        self.assertEqual(entry["type"], "ARMLLT")
        self.assertEqual(entry["zone"], "center")
        self.assertEqual(entry["target"], 2)
        self.assertEqual(entry["new_work"], 2)  # nothing covered yet
        self.assertEqual(entry["injected"], 2)
        self.assertEqual(entry["covered_in_zone"], 0)
        self.assertEqual(entry["covered_elsewhere"], 0)
        self.assertIsNone(entry["suppressed"])
        self.assertEqual(suppressed, {})
        engine.close()

    def test_zone_outcome_attributes_coverage_to_its_zone(self):
        # One ARMLLT already stands in "center": the entry's new work is the
        # deficit and the coverage is attributed to the requested zone.
        from autonomind.v2plan import ConstructionCoverage
        engine = _engine()
        engine.world.update(observation(0))
        coverage = ConstructionCoverage(
            [{"type": "ARMLLT", "status": "active", "build": 100, "position": [510, 510]}],
            [], zone_of=lambda pos: "center", is_structure=lambda typ: typ != "ARMCOM")
        _created, _prod, _dedup, outcomes, _suppressed = self._apply(
            engine, [{"type": "ARMLLT", "zone": "center", "count": 3}], coverage=coverage)
        entry = outcomes[0]
        self.assertEqual(entry["target"], 3)
        self.assertEqual(entry["covered_in_zone"], 1)
        self.assertEqual(entry["new_work"], 2)
        self.assertEqual(entry["injected"], 2)
        engine.close()

    def test_zone_outcome_suppressed_entry_has_no_injection(self):
        engine = _engine()
        engine.world.update(observation(0))
        engine._build_failures["ARMLLT"] = [
            {"reason": "missing_build_order", "zone": None, "tick": 110, "task_id": "a"},
            {"reason": "site_contested", "zone": None, "tick": 115, "task_id": "b"},
            {"reason": "structure_lost", "zone": None, "tick": 119, "task_id": "c"}]
        from autonomind.v2plan import ConstructionCoverage
        created, _prod, _dedup, outcomes, suppressed = self._apply(
            engine, [{"type": "ARMLLT", "zone": "center", "count": 2}],
            coverage=ConstructionCoverage([], []))
        self.assertEqual(created, [])  # suppressed: nothing injected
        self.assertEqual(outcomes[0]["injected"], 0)
        self.assertIsNotNone(outcomes[0]["suppressed"])
        self.assertIn("ARMLLT", suppressed)
        engine.close()


class ContextEndToEndTests(unittest.TestCase):
    """The engine passes zone facts and failure memory into the real context."""

    def test_request_context_carries_zone_facts_and_failures(self):
        captured = {}

        def request_fn(profile, context):
            captured["context"] = context
            return llm_plan_raw(), {"latency_ms": 5}

        executor = _FactsExecutor({"blocked_points": [[2100, 2100]], "hazard_points": [],
                                   "enemy_holds": [], "metal_sites": [[2200, 2200]]})
        engine = make_engine(request_fn=request_fn, executor=executor, style="offense")
        engine._build_failures["ARMLLT"] = [{"reason": "missing_build_order", "zone": "w",
                                             "tick": 0, "task_id": "t"}] * 3
        engine.step(observation(0))
        wait_in_flight(engine)
        engine.step(observation(120))
        context = captured.get("context") or {}
        options = context.get("construction_options") or {}
        self.assertIn("zone_facts", options)
        self.assertIn("recent_build_failures", options)
        self.assertIn("ARMLLT", options["recent_build_failures"])
        engine.close()


if __name__ == "__main__":
    unittest.main()

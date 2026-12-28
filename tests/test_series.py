"""Tests for the series manifest and the sequential crash-resilient runner."""

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path

from autonomind.journal import Journal
from autonomind.series import SeriesRunner, build_pairs


def http_error(message):
    error = urllib.error.HTTPError("https://center/api/v1/runs", 400, "Bad Request", {}, None)
    error.read = lambda: message.encode("utf-8")  # type: ignore[method-assign]
    return error


class FakeClient:
    """Scriptable stand-in for the command center API."""

    def __init__(self, maps=None, llm_available=True, outcome="won", final_tick=1000):
        self.available_maps = maps if maps is not None else ["Ice Scream", "The Barrier Reef", "The Pass"]
        self.llm_available = llm_available
        self.outcome = outcome
        self.final_tick = final_tick
        self.started = []
        self.stop_calls = 0
        self.status_calls = 0
        self.state = {"state": "completed", "run": None}
        self.foreign = None
        self.refuse_first_start = False
        self.journals_dir = None
        self.running_id = None
        self.polls_until_done = 2

    # -- API surface used by the runner
    def status(self):
        self.status_calls += 1
        if self.foreign is not None:
            return {"state": "running", "run": {"request_id": self.foreign}}
        if self.running_id is None:
            return self.state
        if self.polls_until_done <= 0:
            self.running_id = None
            self.state = {"state": "completed", "run": {"request_id": self.last_started}}
            return self.state
        self.polls_until_done -= 1
        return {"state": "running", "run": {"request_id": self.running_id}}

    def maps(self):
        return list(self.available_maps)

    def llm_profile(self):
        if not self.llm_available:
            raise OSError("LLM server unreachable")
        return {"base_url": "http://10.0.0.1:9292/v1", "model": "test", "timeout": 60,
                "interval_ticks": 1800, "valid_ticks": 3600, "version": 22}

    def probe_llm(self):
        return self.llm_profile() and {"plan": {}, "metrics": {"latency_ms": 42}}

    def start(self, parameters):
        self.started.append(parameters)
        if self.refuse_first_start and len(self.started) == 1:
            self.refuse_first_start = False
            raise http_error("A match is already running")
        self.last_started = parameters["request_id"]
        self.running_id = parameters["request_id"]
        self.polls_until_done = self.polls_until_done_default
        self.state = {"state": "running", "run": {"request_id": parameters["request_id"]}}
        return {"accepted": True, "duplicate": False, "request_id": parameters["request_id"]}

    def stop(self):
        self.stop_calls += 1
        self.running_id = None
        self.state = {"state": "completed", "run": None}
        return {"stopped": True}

    polls_until_done_default = 2

    def write_journal(self, run_id, outcome="won", final_tick=1000, complete=True):
        path = self.journals_dir / f"{run_id}.jsonl"
        journal = Journal(path)
        try:
            journal.append("run_started", {"format": 4, "mode": "llm-survival-offense",
                                           "seed": 4243, "expected_map": "Ice Scream",
                                           "ticks": 15000, "chunks": 1, "sample_ticks": 120,
                                           "until_game_over": True, "siting_revision": 15,
                                           "policy": {}, "oa_sha256": "o" * 64,
                                           "game_data_sha256": "d" * 64})
            if complete:
                journal.append("match_result", {"player_outcome": outcome,
                                                "winner": "Player" if outcome == "won" else "Core"})
                journal.append("run_finished", {"tick": final_tick, "game_over": True,
                                                "outcome": outcome,
                                                "baseline": {"survival_style": "offense"},
                                                "survival": {"style": "offense",
                                                             "commander_alive": outcome == "won",
                                                             "time_limit_reached": False}})
        finally:
            journal.close()
        return path

    def write_failed_journal(self, run_id, error="Clock stopped", final_tick=1000):
        path = self.journals_dir / f"{run_id}.jsonl"
        journal = Journal(path)
        try:
            journal.append("run_started", {"format": 4, "mode": "survival-offense",
                                           "seed": 4243, "expected_map": "Ice Scream",
                                           "ticks": 15000, "chunks": 1, "sample_ticks": 120,
                                           "until_game_over": True, "siting_revision": 15,
                                           "policy": {}, "oa_sha256": "o" * 64,
                                           "game_data_sha256": "d" * 64})
            journal.append("run_failed", {"error": error})
        finally:
            journal.close()
        return path


def make_runner(directory, client, **kwargs):
    state_dir = Path(directory) / "state"
    state_dir.mkdir(exist_ok=True)
    journals_dir = Path(directory) / "runs"
    journals_dir.mkdir(exist_ok=True)
    client.journals_dir = journals_dir
    runner = SeriesRunner(state_dir, client, journals_dir,
                          maps=kwargs.pop("maps", ["Ice Scream"]),
                          seeds=kwargs.pop("seeds", [4243, 4244]),
                          modes=kwargs.pop("modes", ["fixed", "llm"]),
                          max_attempts=kwargs.pop("max_attempts", 3),
                          match_timeout_minutes=kwargs.pop("match_timeout_minutes", 120),
                          poll_seconds=kwargs.pop("poll_seconds", 0),
                          sleep=lambda _seconds: None,
                          logger=lambda _message: None,
                          **kwargs)
    return runner


class PairTests(unittest.TestCase):
    def test_pair_order_and_alternation(self):
        pairs = build_pairs(["Ice Scream", "The Pass"], [1, 2], ["fixed", "llm"])
        self.assertEqual([p["pair_id"] for p in pairs], ["P001", "P002", "P003", "P004"])
        self.assertEqual(pairs[0]["modes"], ["fixed", "llm"])
        self.assertEqual(pairs[1]["modes"], ["llm", "fixed"])
        self.assertEqual(pairs[2]["modes"], ["fixed", "llm"])
        self.assertEqual(pairs[3]["modes"], ["llm", "fixed"])

    def test_frozen_settings_in_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client)
            runner._load()
            protocol = runner.manifest["protocol"]
            self.assertTrue(protocol["frozen_settings"]["until_game_over"])
            self.assertEqual(protocol["frozen_settings"]["sample_ticks"], 120)
            self.assertEqual(protocol["limits"]["max_attempts_per_run"], 3)
            self.assertIn("generation_parameters", protocol)


class RunnerTests(unittest.TestCase):
    def test_manifest_persisted_before_start(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client)
            seen = {}
            original_start = client.start

            def start_spy(parameters):
                if "manifest" not in seen:
                    seen["manifest"] = json.loads((Path(directory) / "state" / "manifest.json")
                                                  .read_text(encoding="utf-8"))
                return original_start(parameters)

            client.start = start_spy
            runner.run()
            manifest = seen["manifest"]
            running = [run for run in manifest["runs"] if run["status"] == "running"]
            self.assertEqual(len(running), 1)
            self.assertEqual(running[0]["attempts"][0]["status"], "started")
            self.assertEqual(manifest["active_request_id"], running[0]["attempts"][0]["run_id"])

    def test_sequential_complete_run_records_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client)
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                client.write_journal(parameters["request_id"], outcome="won", final_tick=1234)
                return response

            client.start = start_and_write
            runner.run()
            self.assertEqual(len(client.started), 4)  # 2 seeds × 2 modes
            ids = [parameters["request_id"] for parameters in client.started]
            self.assertEqual(len(set(ids)), 4)
            for run in runner.manifest["runs"]:
                self.assertEqual(run["status"], "complete")
                self.assertEqual(run["outcome"], "won")
                self.assertEqual(run["final_tick"], 1234)
                self.assertTrue(Path(run["journal"]).is_file())
                self.assertEqual(len(run["journal_sha256"]), 64)
            csv_text = (Path(directory) / "state" / "runs.csv").read_text(encoding="utf-8")
            self.assertIn("pair_id,map,seed", csv_text)
            summary_text = (Path(directory) / "state" / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Полных пар: 2", summary_text)

    def test_each_retry_gets_new_run_id_and_failed_attempts_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], max_attempts=3)
            state = {"attempts": 0}
            original_start = client.start

            def start_and_maybe_write(parameters):
                response = original_start(parameters)
                state["attempts"] += 1
                if state["attempts"] >= 3:
                    client.write_journal(parameters["request_id"], outcome="lost", final_tick=500)
                return response

            client.start = start_and_maybe_write
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(len(run["attempts"]), 3)
            self.assertEqual(run["attempts"][0]["status"], "failed")
            self.assertEqual(run["attempts"][1]["status"], "failed")
            self.assertEqual(run["attempts"][2]["status"], "completed")
            self.assertEqual(run["outcome"], "lost")
            ids = [attempt["run_id"] for attempt in run["attempts"]]
            self.assertEqual(len(set(ids)), 3)
            log_lines = (Path(directory) / "state" / "attempts.jsonl").read_text(encoding="utf-8")
            self.assertEqual(log_lines.count("attempt_started"), 3)
            self.assertEqual(log_lines.count("attempt_finished"), 3)

    def test_attempt_failure_exhausts_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], max_attempts=2)
            original_start = client.start

            def never_writes(parameters):
                return original_start(parameters)

            client.start = never_writes
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["status"], "failed")
            self.assertEqual(len(run["attempts"]), 2)

    def test_interrupted_attempt_is_retried_with_new_run_id(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], max_attempts=2)
            state = {"attempts": 0}
            original_start = client.start

            def start_write_journal(parameters):
                response = original_start(parameters)
                state["attempts"] += 1
                if state["attempts"] == 1:
                    client.write_failed_journal(parameters["request_id"])
                else:
                    client.write_journal(parameters["request_id"], outcome="won", final_tick=2000)
                return response

            client.start = start_write_journal
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["status"], "complete")
            self.assertEqual(run["outcome"], "won")
            self.assertEqual(len(run["attempts"]), 2)
            self.assertEqual(run["attempts"][0]["status"], "completed")
            self.assertEqual(run["attempts"][0]["outcome"], "interrupted")
            self.assertEqual(run["attempts"][1]["outcome"], "won")
            self.assertNotEqual(run["attempts"][0]["run_id"], run["attempts"][1]["run_id"])

    def test_interrupted_persists_when_retries_exhausted(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], max_attempts=2)
            original_start = client.start

            def start_write_failed(parameters):
                response = original_start(parameters)
                client.write_failed_journal(parameters["request_id"])
                return response

            client.start = start_write_failed
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["status"], "failed")
            self.assertEqual(run["outcome"], "interrupted")
            self.assertEqual(len(run["attempts"]), 2)
            self.assertTrue(all(a["outcome"] == "interrupted" for a in run["attempts"]))

    def test_foreign_run_is_waited_not_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"])
            client.foreign = "foreign-request-id"
            # Release the foreign match after a few polls.
            calls = {"n": 0}
            original_status = client.status

            def status_spy():
                calls["n"] += 1
                if calls["n"] > 3:
                    client.foreign = None
                return original_status()

            client.status = status_spy
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                client.write_journal(parameters["request_id"])
                return response

            client.start = start_and_write
            runner.run()
            self.assertEqual(client.stop_calls, 0)
            self.assertEqual(runner.manifest["runs"][0]["status"], "complete")

    def test_timeout_stops_only_own_run(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], match_timeout_minutes=0, max_attempts=1)
            # The match never finishes: polls_until_done stays high.
            client.polls_until_done_default = 10**6
            original_start = client.start

            def never_completes(parameters):
                response = original_start(parameters)
                # Keep our run marked as running forever.
                def status_spy():
                    return {"state": "running", "run": {"request_id": parameters["request_id"]}}
                client.status = status_spy
                return response

            client.start = never_completes
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["attempts"][0]["status"], "timed_out")
            self.assertEqual(run["attempts"][0]["outcome"], "limit")
            self.assertEqual(run["outcome"], "limit")
            self.assertEqual(client.stop_calls, 1)

    def test_unavailable_map_marked_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient(maps=["Ice Scream"])
            runner = make_runner(directory, client, maps=["Ice Scream", "The Pass"],
                                 seeds=[4243], modes=["fixed"])
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                client.write_journal(parameters["request_id"])
                return response

            client.start = start_and_write
            runner.run()
            by_key = {run["run_key"]: run for run in runner.manifest["runs"]}
            self.assertEqual(by_key["P001-fixed"]["status"], "complete")
            self.assertEqual(by_key["P002-fixed"]["status"], "unavailable")
            summary_text = (Path(directory) / "state" / "summary.md").read_text(encoding="utf-8")
            self.assertIn("НЕДОСТУПНА", summary_text)
            self.assertEqual(len(client.started), 1)

    def test_unavailable_llm_marks_only_llm_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient(llm_available=False)
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243])
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                client.write_journal(parameters["request_id"])
                return response

            client.start = start_and_write
            runner.run()
            by_key = {run["run_key"]: run for run in runner.manifest["runs"]}
            self.assertEqual(by_key["P001-fixed"]["status"], "complete")
            self.assertEqual(by_key["P001-llm"]["status"], "unavailable")
            self.assertEqual(len(client.started), 1)

    def test_transient_center_outage_does_not_fail_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"])
            original_status = client.status
            failures = {"n": 3}

            def flaky_status():
                if failures["n"] > 0:
                    failures["n"] -= 1
                    raise OSError("connection reset")
                return original_status()

            client.status = flaky_status
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                client.write_journal(parameters["request_id"], outcome="won")
                return response

            client.start = start_and_write
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["status"], "complete")
            self.assertEqual(run["outcome"], "won")
            self.assertEqual(len(run["attempts"]), 1)

    def test_start_conflict_is_retried_not_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"])
            client.refuse_first_start = True
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                client.write_journal(parameters["request_id"])
                return response

            client.start = start_and_write
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["status"], "complete")
            self.assertEqual(len(run["attempts"]), 1)


class TechnicalFailureTests(unittest.TestCase):
    """Center outages before the match starts must not burn the retry budget."""

    def test_technical_failure_does_not_consume_attempt_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], max_attempts=1)
            original_start = client.start
            calls = {"n": 0}

            def outage_then_work(parameters):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError("connection timed out")
                response = original_start(parameters)
                client.write_journal(parameters["request_id"], outcome="won", final_tick=100)
                return response

            client.start = outage_then_work
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["status"], "complete")
            self.assertEqual(run["outcome"], "won")
            self.assertEqual(len(run["attempts"]), 2)
            self.assertTrue(run["attempts"][0]["technical_failure"])
            self.assertNotIn("technical_failure", run["attempts"][1])
            self.assertNotEqual(run["attempts"][0]["run_id"], run["attempts"][1]["run_id"])

    def test_consecutive_technical_failures_stop_the_series(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed", "llm"], max_attempts=3,
                                 max_technical_failures=3)

            def always_outage(parameters):
                raise OSError("connection timed out")

            client.start = always_outage
            runner.run()
            manifest = runner.manifest
            incidents = manifest.get("incidents") or []
            self.assertTrue(any("технических сбоев" in (item.get("note") or "")
                                for item in incidents))
            self.assertEqual(client.stop_calls, 0)
            by_key = {run["run_key"]: run for run in manifest["runs"]}
            # The interrupted run keeps its record and stays resumable.
            self.assertEqual(by_key["P001-fixed"]["status"], "retry")
            self.assertEqual(len(by_key["P001-fixed"]["attempts"]), 3)
            self.assertTrue(all(a.get("technical_failure")
                                for a in by_key["P001-fixed"]["attempts"]))
            # The remaining runs were not consumed.
            self.assertEqual(by_key["P001-llm"]["status"], "pending")
            log_text = (Path(directory) / "state" / "attempts.jsonl").read_text(encoding="utf-8")
            self.assertEqual(log_text.count('"technical_failure": true'), 3)

    def test_wait_for_idle_stops_abandoned_own_match_after_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], match_timeout_minutes=0)
            runner._load()
            run = runner.manifest["runs"][0]
            run["attempts"].append({"attempt": 1, "run_id": "abandoned-own-id",
                                    "status": "failed", "started_at": "t",
                                    "finished_at": "t", "outcome": None,
                                    "final_tick": None, "journal": None,
                                    "journal_sha256": None, "error": "x"})
            runner._write_manifest()
            client.running_id = "abandoned-own-id"
            client.polls_until_done = 10 ** 6  # the stuck match never ends on its own
            runner._wait_for_idle()
            self.assertEqual(client.stop_calls, 1)
            incidents = runner.manifest.get("incidents") or []
            self.assertTrue(any("abandoned-own-id" in (item.get("note") or "")
                                for item in incidents))

    def test_wait_for_idle_waits_own_match_under_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], match_timeout_minutes=120)
            runner._load()
            run = runner.manifest["runs"][0]
            run["attempts"].append({"attempt": 1, "run_id": "abandoned-own-id",
                                    "status": "failed", "started_at": "t",
                                    "finished_at": "t", "outcome": None,
                                    "final_tick": None, "journal": None,
                                    "journal_sha256": None, "error": "x"})
            runner._write_manifest()
            states = [{"state": "running", "run": {"request_id": "abandoned-own-id"}},
                      {"state": "running", "run": {"request_id": "abandoned-own-id"}},
                      {"state": "completed", "run": None}]

            def scripted_status():
                return states.pop(0) if states else {"state": "completed", "run": None}

            client.status = scripted_status
            runner._wait_for_idle()
            self.assertEqual(client.stop_calls, 0)

    def test_failure_after_acceptance_is_decisive_not_technical(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"], max_attempts=1)
            calls = {"n": 0}

            def scripted_status():
                calls["n"] += 1
                n = calls["n"]
                if n == 1:
                    return {"state": "completed", "run": None}  # _wait_for_idle
                if n == 2:
                    # The match was accepted and is visible as running.
                    return {"state": "running", "run": {"request_id": client.last_started}}
                if n == 3:
                    # A transient outage while the runner polls its own match.
                    raise OSError("connection reset")
                return {"state": "completed", "run": None}

            client.status = scripted_status
            runner.run()
            run = runner.manifest["runs"][0]
            # The match ran (accepted), so the attempt is decisive even though
            # the journal is missing: it consumes the budget, is not marked
            # technical, and the pair stays undecided.
            self.assertEqual(run["status"], "failed")
            self.assertEqual(len(run["attempts"]), 1)
            self.assertNotIn("technical_failure", run["attempts"][0])
            self.assertIsNone(run["attempts"][0]["outcome"])
            self.assertEqual(run["attempts"][0]["error"], "журнал отсутствует или неполный")


class ResumeTests(unittest.TestCase):
    def test_resume_adopts_complete_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"])
            runner._load()
            run = runner.manifest["runs"][0]
            run_id = "11111111-2222-3333-4444-555555555555"
            run["attempts"].append({"attempt": 1, "run_id": run_id, "status": "started",
                                    "started_at": "now", "finished_at": None,
                                    "outcome": None, "final_tick": None, "journal": None,
                                    "journal_sha256": None, "error": None})
            run["status"] = "running"
            runner.manifest["active_request_id"] = run_id
            runner._write_manifest()
            client.write_journal(run_id, outcome="lost", final_tick=777)
            runner.resume_pending()
            self.assertEqual(run["status"], "complete")
            self.assertEqual(run["attempts"][0]["status"], "completed")
            self.assertEqual(run["outcome"], "lost")
            self.assertNotIn("active_request_id", runner.manifest)

    def test_resume_marks_interrupted_when_journal_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"])
            runner._load()
            run = runner.manifest["runs"][0]
            run_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
            run["attempts"].append({"attempt": 1, "run_id": run_id, "status": "started",
                                    "started_at": "now", "finished_at": None,
                                    "outcome": None, "final_tick": None, "journal": None,
                                    "journal_sha256": None, "error": None})
            run["status"] = "running"
            runner.manifest["active_request_id"] = run_id
            runner._write_manifest()
            runner.resume_pending()
            self.assertEqual(run["attempts"][0]["status"], "interrupted")
            self.assertEqual(run["status"], "retry")
            # A later run() retries with a fresh run id.
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                client.write_journal(parameters["request_id"], outcome="won")
                return response

            client.start = start_and_write
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["status"], "complete")
            self.assertEqual(len(run["attempts"]), 2)
            self.assertNotEqual(run["attempts"][0]["run_id"], run["attempts"][1]["run_id"])


class FreezeCheckTests(unittest.TestCase):
    def test_profile_mismatch_is_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["llm"])
            runner._load()
            runner.manifest["availability"]["llm"] = {
                "available": True,
                "profile": {"version": 22, "model": "test"},
            }
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                # The journal records a different profile version (drift).
                path = client.write_journal(parameters["request_id"], outcome="won")
                data = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
                data["data"]["llm"] = {"base_url": "http://192.168.1.10:8080/v1",
                                       "model": "test", "timeout": 60,
                                       "interval_ticks": 1800, "valid_ticks": 3600,
                                       "version": 23}
                lines = path.read_text(encoding="utf-8").splitlines()
                lines[0] = json.dumps(data, ensure_ascii=False, sort_keys=True)
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                return response

            client.start = start_and_write
            runner.run()
            run = runner.manifest["runs"][0]
            self.assertEqual(run["status"], "complete")
            self.assertEqual(run["attempts"][0].get("profile_mismatch", {}).get("expected_version"), 22)

    def test_engine_drift_is_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243],
                                 modes=["fixed"])
            runner._load()
            runner.manifest["engine_code_version_at_start"] = "oldversion"
            runner._engine_code_version = "newversion"
            run = runner.manifest["runs"][0]
            attempt = {}
            runner._check_frozen(run, attempt, {"metadata": {"llm_profile": None}})
            self.assertEqual(attempt.get("engine_drift", {}).get("series_start"), "oldversion")
            self.assertEqual(attempt.get("engine_drift", {}).get("attempt"), "newversion")


class SummaryTests(unittest.TestCase):
    def test_wilson_interval_bounds(self):
        low, high = SeriesRunner._wilson(3, 10)
        self.assertLess(low, 0.3)
        self.assertGreater(high, 0.3)
        self.assertIsNone(SeriesRunner._wilson(0, 0))

    def test_pair_stats_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            client = FakeClient()
            runner = make_runner(directory, client, maps=["Ice Scream"], seeds=[4243])
            original_start = client.start

            def start_and_write(parameters):
                response = original_start(parameters)
                outcome = "lost" if parameters["scenario"].startswith("llm-") else "won"
                client.write_journal(parameters["request_id"], outcome=outcome)
                return response

            client.start = start_and_write
            runner.run()
            stats = runner._pair_stats()
            self.assertEqual(len(stats["complete_pairs"]), 1)
            self.assertEqual(stats["different_winners"], ["P001"])


if __name__ == "__main__":
    unittest.main()

"""Tests for the offline survival journal analyzer (migration plan, stage 1)."""

import json
import tempfile
import unittest
from pathlib import Path

from autonomind.analyze import analyze_journal, load_sidecar
from autonomind.journal import Journal


def run_started(**overrides):
    data = {"format": 4, "mode": "llm-survival-offense", "seed": 4243,
            "expected_map": "Ice Scream", "ticks": 15000, "chunks": 1,
            "sample_ticks": 120, "until_game_over": True,
            "oa_sha256": "o" * 64, "game_data_sha256": "d" * 64,
            "siting_revision": 15,
            "policy": {"metal_target": 3},
            "llm": {"base_url": "http://192.168.1.10:8080/v1",
                    "model": "test-model", "timeout": 60, "interval_ticks": 1800,
                    "valid_ticks": 3600, "version": 22}}
    data.update(overrides)
    if not str(data["mode"]).startswith("llm-"):
        data.pop("llm", None)
    return data


def match_started():
    return {"setup": {"MapName": "Ice Scream", "Side0": "Arm", "Side1": "Core",
                      "Player0": "Player", "Player1": "Computer",
                      "StartLocation": "Fixed", "Difficulty": "Medium"},
            "server": {"name": "open-annihilation", "version": "0.9.8"}}


def observation(tick, units=None, outcome=None, game_over=False):
    return {"tick": tick, "player": 0,
            "economy": {"metal": {"amount": 100, "storage": 1000, "income": 1.0, "expense": 0.0},
                        "energy": {"amount": 100, "storage": 1000, "income": 1.0, "expense": 0.0}},
            "game": {"game_over": game_over, "outcome": outcome, "paused": False,
                     "speed": 10, "unit_limit": 250},
            "units": units or [], "radar_contacts": [], "sight": None}


def commander(unit_id=1, position=(100, 200), build=100):
    return {"id": unit_id, "type": "ARMCOM", "owner": 0,
            "position": [position[0], 0, position[1]], "build": build, "health": 100}


def task(task_id, role, status, attempts=1, last_error=None, tick=0, point=(1, 2)):
    return {"task_id": task_id, "role": role, "type": "ARMMEX", "status": status,
            "attempts": attempts, "last_error": last_error, "point": list(point),
            "progress": 100 if status == "done" else -1, "builder": None, "updated_tick": tick}


def build_journal(path: Path, records: list[tuple[str, dict]]) -> None:
    journal = Journal(path)
    try:
        for kind, data in records:
            journal.append(kind, data)
    finally:
        journal.close()


def survival_journal(path: Path, *, outcome="won", final_tick=42300, game_over=True,
                     finished=True, failed=None, extra_records=None, mode="llm-survival-offense"):
    records = [("run_started", run_started(mode=mode)), ("match_started", match_started()),
               ("observation", observation(0, units=[commander()]))]
    if extra_records:
        records.extend(extra_records)
    if outcome == "won":
        records.append(("match_result", {"player_outcome": "won", "winner": "Player"}))
    elif outcome == "lost":
        records.append(("match_result", {"player_outcome": "lost", "winner": "Core"}))
    if game_over:
        records.append(("terminal_event", {"event": "game_over", "outcome": outcome if outcome != "limit" else None,
                                           "tick": final_tick}))
    if finished:
        records.append(("run_finished", {"tick": final_tick, "game_over": game_over,
                                         "outcome": outcome if outcome in ("won", "lost") else None,
                                         "baseline": {"survival_style": "offense", "tasks": {}},
                                         "survival": {"style": "offense", "commander_alive": outcome == "won",
                                                      "time_limit_reached": not game_over}}))
    elif failed is not None:
        records.append(("run_failed", {"error": failed}))
    build_journal(path, records)
    return path


class OutcomeTests(unittest.TestCase):
    def test_win(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "win.jsonl")
            result = analyze_journal(path)
            self.assertEqual(result["outcome"], "won")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["result"]["final_tick"], 42300)
            self.assertEqual(result["result"]["win_duration_ticks"], 42300)

    def test_loss_reports_survival_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "loss.jsonl", outcome="lost", final_tick=70440,
                                    extra_records=[("event", {"event": "unit_destroyed", "owner": 0,
                                                              "unit": 1, "tick": 70270})])
            result = analyze_journal(path)
            self.assertEqual(result["outcome"], "lost")
            self.assertIsNone(result["result"]["win_duration_ticks"])
            self.assertEqual(result["result"]["loss_survival_ticks"], 70270)
            self.assertEqual(result["metrics"]["commander_death_tick"], 70270)

    def test_limit_is_not_win_or_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "limit.jsonl", outcome="limit",
                                    final_tick=10000000, game_over=False)
            result = analyze_journal(path)
            self.assertEqual(result["outcome"], "limit")

    def test_failed_run_is_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "failed.jsonl", finished=False,
                                    failed="connection lost")
            result = analyze_journal(path)
            self.assertEqual(result["outcome"], "interrupted")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["result"]["failure_error"], "connection lost")

    def test_incomplete_journal_is_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "partial.jsonl", finished=False)
            result = analyze_journal(path)
            self.assertEqual(result["outcome"], "interrupted")
            self.assertEqual(result["status"], "interrupted")

    def test_empty_file_is_interruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.jsonl"
            path.write_text("", encoding="utf-8")
            result = analyze_journal(path)
            self.assertEqual(result["outcome"], "interrupted")
            self.assertIsNone(result["metadata"]["seed"])


class TaskErrorTests(unittest.TestCase):
    def journal_with_decisions(self, directory, decisions, name="tasks.jsonl"):
        path = Path(directory) / name
        extra = [("decision", {"tick": tick, "notes": [], "tasks": tasks})
                 for tick, tasks in decisions]
        survival_journal(path, outcome="won", extra_records=extra)
        return path

    def test_repeated_error_snapshots_count_once(self):
        with tempfile.TemporaryDirectory() as directory:
            decisions = [
                (6000, [task("build-001", "metal", "pending", attempts=1, last_error="missing_build_order")]),
                (6120, [task("build-001", "metal", "pending", attempts=1, last_error="missing_build_order")]),
                (6240, [task("build-001", "metal", "pending", attempts=1, last_error="missing_build_order")]),
            ]
            path = self.journal_with_decisions(directory, decisions)
            result = analyze_journal(path)
            errors = result["task_errors"]
            self.assertEqual(errors["entries"].get("missing_build_order"), 1)
            self.assertEqual(len(errors["entries_detail"]), 1)

    def test_state_change_counts_new_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            decisions = [
                (6000, [task("build-001", "metal", "pending", attempts=1, last_error="missing_build_order")]),
                (6120, [task("build-001", "metal", "assigned", attempts=2, last_error="missing_build_order")]),
                (6240, [task("build-001", "metal", "assigned", attempts=2, last_error="no_available_site")]),
            ]
            path = self.journal_with_decisions(directory, decisions)
            errors = analyze_journal(path)["task_errors"]
            self.assertEqual(errors["entries"].get("missing_build_order"), 1)
            self.assertEqual(errors["entries"].get("no_available_site"), 1)
            self.assertEqual(errors["retries"].get("missing_build_order"), 1)

    def test_retry_and_delay_and_completion_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            decisions = [
                (61800, [task("build-013", "metal", "pending", attempts=1, last_error="missing_build_order")]),
                (61920, [task("build-013", "metal", "assigned", attempts=2, last_error="missing_build_order")]),
                (62280, [task("build-013", "metal", "done", attempts=2, last_error="missing_build_order")]),
            ]
            path = self.journal_with_decisions(directory, decisions)
            errors = analyze_journal(path)["task_errors"]
            self.assertEqual(errors["entries"]["missing_build_order"], 1)
            self.assertEqual(errors["retries"]["missing_build_order"], 1)
            self.assertEqual(errors["recoveries_completed"]["missing_build_order"], 1)
            delay = errors["delay_ticks"]["missing_build_order"]
            self.assertEqual(delay["samples"], [480])
            self.assertEqual(errors["recovered_task_fraction"], 1.0)

    def test_unresolved_error_delay_uses_final_tick(self):
        with tempfile.TemporaryDirectory() as directory:
            decisions = [
                (6000, [task("build-001", "metal", "failed", attempts=1, last_error="missing_build_order")]),
            ]
            path = self.journal_with_decisions(directory, decisions)
            result = analyze_journal(path)
            errors = result["task_errors"]
            delay = errors["delay_ticks"]["missing_build_order"]
            self.assertEqual(delay["samples"], [42300 - 6000])
            self.assertEqual(errors["recovered_task_fraction"], 0.0)

    def test_errors_per_100_unique_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            decisions = [
                (6000, [task("build-001", "metal", "pending", last_error="missing_build_order"),
                        task("build-002", "energy", "done"),
                        task("build-003", "factory", "done")]),
            ]
            path = self.journal_with_decisions(directory, decisions)
            errors = analyze_journal(path)["task_errors"]
            self.assertEqual(errors["unique_tasks"], 3)
            self.assertEqual(errors["errors_per_100_unique_tasks"], round(1 / 3 * 100, 2))


class MetadataTests(unittest.TestCase):
    def test_metadata_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "meta.jsonl", extra_records=[
                ("llm_request", {"tick": 0, "profile_version": 22,
                                 "context": {"knowledge": {"enabled": True,
                                                           "version": "coreprime-ta-base-6",
                                                           "rules": []}}}),
            ])
            result = analyze_journal(path, code_version="abc123", run_id="run-1")
            metadata = result["metadata"]
            self.assertEqual(metadata["run_id"], "run-1")
            self.assertEqual(metadata["code_version"], "abc123")
            self.assertEqual(metadata["map"], "Ice Scream")
            self.assertEqual(metadata["seed"], 4243)
            self.assertEqual(metadata["side"], "Arm")
            self.assertEqual(metadata["opponent"], {"player": "Computer", "side": "Core"})
            self.assertEqual(metadata["scenario"], "offense")
            self.assertEqual(metadata["mode"], "llm-survival-offense")
            self.assertEqual(metadata["time_settings"]["sample_ticks"], 120)
            self.assertTrue(metadata["time_settings"]["until_game_over"])
            self.assertEqual(metadata["knowledge_version"], "coreprime-ta-base-6")
            self.assertEqual(metadata["llm_profile"]["model"], "test-model")
            self.assertEqual(metadata["siting_revision"], 15)
            self.assertEqual(metadata["oa_sha256"], "o" * 64)
            self.assertEqual(metadata["start_positions"]["commander_first_observation"], [100, 0, 200])

    def test_profile_contains_no_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "profile.jsonl")
            result = analyze_journal(path)
            profile = result["metadata"]["llm_profile"] or {}
            self.assertEqual(set(profile), {"base_url", "model", "timeout", "interval_ticks",
                                            "valid_ticks", "version"})

    def test_fixed_mode_has_no_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "fixed.jsonl", mode="survival-offense")
            result = analyze_journal(path)
            self.assertIsNone(result["metadata"]["llm_profile"])
            self.assertIsNone(result["metadata"]["knowledge_version"])
            self.assertIsNone(result["metrics"]["fallback_fraction"])

    def test_sidecar_is_used(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "sidecar.jsonl")
            meta = path.with_suffix(".meta.json")
            meta.write_text(json.dumps({"code_version": "deadbeef", "run_id": "rid"}), encoding="utf-8")
            self.assertEqual(load_sidecar(path)["code_version"], "deadbeef")
            result = analyze_journal(path, sidecar=load_sidecar(path))
            self.assertEqual(result["metadata"]["code_version"], "deadbeef")
            self.assertEqual(result["metadata"]["run_id"], "rid")


class MetricTests(unittest.TestCase):
    def test_first_factory_tick(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "factory.jsonl", extra_records=[
                ("observation", observation(1200, units=[commander(),
                                                         {"id": 4, "type": "ARMLAB", "owner": 0,
                                                          "position": [0, 0, 0], "build": 0}])),
                ("observation", observation(1920, units=[commander(),
                                                         {"id": 4, "type": "ARMLAB", "owner": 0,
                                                          "position": [0, 0, 0], "build": 100}])),
            ])
            result = analyze_journal(path)
            self.assertEqual(result["metrics"]["first_factory_tick"], 1920)

    def test_losses_by_type(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "losses.jsonl", outcome="lost", extra_records=[
                ("observation", observation(1200, units=[commander(),
                                                         {"id": 2, "type": "ARMCK", "owner": 0,
                                                          "position": [0, 0, 0], "build": 100}])),
                ("event", {"event": "unit_destroyed", "owner": 0, "unit": 2, "tick": 2000}),
                ("event", {"event": "unit_damaged", "owner": 0, "unit": 1, "tick": 3000}),
                ("order_intent", {"tick": 3500, "reason": "damage alert: guard commander",
                                  "arguments": {}}),
            ])
            result = analyze_journal(path)
            self.assertEqual(result["metrics"]["losses"]["total"], 1)
            self.assertEqual(result["metrics"]["losses"]["by_type"], {"ARMCK": 1})
            self.assertEqual(result["metrics"]["damage_reaction_ticks"], 500)

    def test_fallback_fraction_from_plan_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "fallback.jsonl", final_tick=10000, extra_records=[
                ("llm_decision", {"tick": 0, "status": "accepted", "plan": {}, "valid_until": 3600,
                                  "metrics": {"latency_ms": 100, "prompt_tokens": 10,
                                              "completion_tokens": 5}}),
                ("llm_decision", {"tick": 5000, "status": "fallback", "error": "plan_expired",
                                  "valid_until": -1, "metrics": {"latency_ms": 5}}),
            ])
            result = analyze_journal(path)
            metrics = result["metrics"]
            # covered [0, 3600); fallback 3600..10000 = 6400 of 10000
            self.assertEqual(metrics["fallback_ticks"], 6400)
            self.assertEqual(metrics["fallback_fraction"], 0.64)
            self.assertEqual(metrics["llm_tokens"]["total"], 15)
            self.assertEqual(metrics["llm_decision_statuses"], {"accepted": 1, "fallback": 1})

    def test_latency_percentiles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "latency.jsonl", extra_records=[
                ("llm_decision", {"tick": tick, "status": "accepted", "plan": {},
                                  "valid_until": 100000,
                                  "metrics": {"latency_ms": value}})
                for tick, value in ((0, 100), (1000, 200), (2000, 300), (3000, 400))])
            result = analyze_journal(path)
            latency = result["metrics"]["llm_latency_ms"]
            self.assertEqual(latency["samples"], 4)
            self.assertIn(latency["p50"], (200.0, 250.0))
            self.assertEqual(latency["max"], 400)

    def test_missing_data_is_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            path = survival_journal(Path(directory) / "plain.jsonl")
            result = analyze_journal(path)
            self.assertIsNone(result["metrics"]["first_factory_tick"])
            self.assertIsNone(result["metrics"]["damage_reaction_ticks"])
            self.assertIsNone(result["metrics"]["llm_latency_ms"]["p50"])
            self.assertIsNone(result["task_errors"]["errors_per_100_unique_tasks"])


class CliTests(unittest.TestCase):
    def test_output_not_overwritten(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = survival_journal(root / "run.jsonl")
            output = root / "summary.json"
            output.write_text("existing", encoding="utf-8")
            environment = dict(__import__("os").environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
            completed = subprocess.run(
                [sys.executable, "-m", "autonomind.analyze", str(journal), "--output", str(output)],
                capture_output=True, text=True, env=environment, cwd=str(Path(__file__).resolve().parents[1]))
            self.assertEqual(completed.returncode, 1)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing")

    def test_cli_prints_summary(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = survival_journal(root / "run.jsonl")
            environment = dict(__import__("os").environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
            completed = subprocess.run(
                [sys.executable, "-m", "autonomind.analyze", str(journal)],
                capture_output=True, text=True, env=environment, cwd=str(Path(__file__).resolve().parents[1]))
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(completed.stdout)
            self.assertEqual(payload["outcome"], "won")


if __name__ == "__main__":
    unittest.main()
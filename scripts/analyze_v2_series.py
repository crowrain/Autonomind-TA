#!/usr/bin/env python3
"""Reproducible analysis of v2 control-series journals (JSONL only).

Usage:
    python3 scripts/analyze_v2_series.py JOURNAL [JOURNAL ...] [--out FILE]

The calculation is deliberately strict about three distinctions that the
earlier hand-written .status post-analysis mixed up:

* FINAL STATE comes from ``run_finished`` (``baseline.tasks``), never from
  the last ``decision`` snapshot.  Decision snapshots are *observations*: a
  task deleted by plan replacement simply disappears from later decisions,
  so a "last seen" dict overcounts ``pending`` by exactly the number of
  mid-match cancellations.  Here vanished task ids are dropped from the
  last-seen map, and the result is cross-checked against ``run_finished``.
* TRANSITIONS (plan decisions, construction created/cancelled, task-event
  lifecycle, clock diagnostics) are counted per journal record, once each.
  Snapshots (``decision`` task lists, ``v2_step``) are counted per step.
* ORDERS are attributed by the most recent ``v2_step`` before the
  ``order_intent`` (the plan actually applied on that iteration) and an
  intent counts as *confirmed* only when a matching ``order_result`` follows
  it (paired in journal order by reason).  ``order_intent`` alone is a
  request, not a fact; factory orders from the production manager are
  separated from v1 ``factory`` intents by the ``v2_manager`` journal.

Guard/move repetition is measured per unit: an intent expanded to one
assignment per unit in ``units``; a repeat is a consecutive assignment for
the same unit with the same kind and target/point within 120 ticks of the
previous assignment for that unit.  Production is reported both as manager
``ordered`` records and as confirmed factory ``order_result`` intents, by
product, role (manager only) and plan source.

Output is JSON (one object per journal, plus a ``totals`` object) so the
report tables can be regenerated verbatim from the primary journals.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def _target_key(arguments):
    kind = str(arguments.get("kind", "")).lower()
    if kind in ("guard", "attack", "suppress", "repair"):
        return ("target", arguments.get("target"))
    if kind in ("move", "patrol"):
        point = arguments.get("point") or []
        if len(point) >= 3:
            return ("point", point[0], point[2])
        return ("point", tuple(point))
    return ("other", json.dumps(arguments.get("target", arguments.get("point")), sort_keys=True))


def analyze(path: Path) -> dict:
    out = {
        "journal": str(path),
        "run_started": {},
        "run_finished": {},
        "terminal": {},
        "match_result": {},
        "plan_decisions": Counter(),
        "rejection_reasons": Counter(),
        "accepted_plans": [],          # {tick, plan_id, source, phase, objective}
        "fallback_plans": [],
        "v2_steps": 0,
        "steps_by_source": Counter(),
        "steps_by_plan_class": Counter(),  # fresh_llm | llm_extension | fixed | fallback
        "tick_intervals_by_source": Counter(),  # real ticks elapsed, by source of the step that started the interval
        "step_ticks": [],
        "orders": {
            "intents": 0, "confirmed": 0, "rejected": 0, "deferred": 0,
            "by_kind": Counter(), "confirmed_by_kind": Counter(),
            "by_source": Counter(), "confirmed_by_source": Counter(),
            "factory_intents_by_type": Counter(),
            "factory_confirmed_by_type": Counter(),
            "factory_intents_by_source": defaultdict(Counter),
        },
        "guard_move": {
            "assignments": 0, "repeats_within_120": 0,
            "by_kind": Counter(), "repeats_by_kind": Counter(),
            "by_reason_prefix": Counter(), "repeats_by_reason_prefix": Counter(),
        },
        "production_manager": {
            "records": 0, "ordered": Counter(), "ordered_by_role": Counter(),
            "ordered_by_source": defaultdict(Counter), "idle": 0, "skipped": 0,
            "deviations": Counter(),
        },
        "army_manager": {"records": 0, "events": Counter()},
        "construction_transitions": {"created": 0, "cancelled": 0, "transferred": 0,
                                     "suppressed_records": 0, "deduped": 0,
                                     "production_targets": 0, "zone_outcomes": 0,
                                     "zone_outcomes_injected": 0,
                                     "zone_outcomes_suppressed": 0},
        "requested_zones": Counter(),
        "sited_zones": Counter(),
        "task_events": Counter(),
        "failed_by_last_error": Counter(),
        "tasks_last_seen": {},
        "tasks_last_seen_counts": Counter(),
        "clock_diagnostics": Counter(),
        "emergencies": 0,
        "last_observation": {},
        "last_observation_tick": None,
    }
    pending_intents = []  # unmatched order_intents in journal order
    last_step = None      # (tick, plan_id, plan_source)
    last_seen_tasks = {}  # task_id -> task dict from latest decision snapshot
    previous_step_tick = None

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind, data = record.get("kind"), record.get("data") or {}
            if kind == "run_started":
                out["run_started"] = data
            elif kind == "run_finished":
                out["run_finished"] = data
            elif kind == "terminal_event":
                out["terminal"] = data
            elif kind == "match_result":
                out["match_result"] = data
            elif kind == "v2_step":
                out["v2_steps"] += 1
                source = data.get("plan_source") or "unknown"
                out["steps_by_source"][source] += 1
                out["steps_by_plan_class"][data.get("plan_class") or "unknown"] += 1
                tick = data.get("tick")
                if type(tick) is int:
                    if previous_step_tick is not None and type(previous_step_tick) is int:
                        out["tick_intervals_by_source"][last_step[2] if last_step else "unknown"] += tick - previous_step_tick
                    previous_step_tick = tick
                    out["step_ticks"].append(tick)
                last_step = (tick, data.get("plan_id"), source)
            elif kind == "v2_plan_decision":
                status = data.get("status")
                out["plan_decisions"][status] += 1
                if status == "rejected":
                    out["rejection_reasons"][data.get("reason")] += 1
                elif status == "accepted":
                    plan = data.get("plan") or {}
                    out["accepted_plans"].append({"tick": data.get("tick"),
                                                  "plan_id": data.get("plan_id"),
                                                  "source": "llm",
                                                  "phase": plan.get("phase"),
                                                  "objective": plan.get("objective")})
                elif status == "fallback":
                    plan = data.get("plan") or {}
                    out["fallback_plans"].append({"tick": data.get("tick"),
                                                  "plan_id": data.get("plan_id"),
                                                  "source": data.get("reason"),
                                                  "phase": plan.get("phase")})
            elif kind == "v2_manager":
                direction = data.get("direction")
                if direction == "production":
                    out["production_manager"]["records"] += 1
                    if data.get("result") == "ordered":
                        out["production_manager"]["ordered"][data.get("product")] += 1
                        out["production_manager"]["ordered_by_role"][data.get("role")] += 1
                        out["production_manager"]["ordered_by_source"][data.get("plan_source") or "unknown"][data.get("product")] += 1
                        if data.get("deviation_reason"):
                            out["production_manager"]["deviations"][data.get("deviation_reason")] += 1
                    elif data.get("result") == "idle":
                        out["production_manager"]["idle"] += 1
                    elif data.get("result") == "skipped":
                        out["production_manager"]["skipped"] += 1
                elif direction == "army":
                    out["army_manager"]["records"] += 1
                    out["army_manager"]["events"][data.get("event")] += 1
            elif kind == "v2_construction":
                out["construction_transitions"]["created"] += len(data.get("created") or [])
                out["construction_transitions"]["cancelled"] += len(data.get("cancelled") or [])
                out["construction_transitions"]["transferred"] += len(data.get("transferred") or [])
                if data.get("suppressed"):
                    out["construction_transitions"]["suppressed_records"] += 1
                out["construction_transitions"]["deduped"] += sum((data.get("deduped_existing") or {}).values())
                out["construction_transitions"]["production_targets"] += len(data.get("production_targets") or [])
                for outcome in data.get("zone_outcome") or []:
                    out["construction_transitions"]["zone_outcomes"] += 1
                    out["construction_transitions"]["zone_outcomes_injected"] += int(outcome.get("injected") or 0)
                    if outcome.get("suppressed"):
                        out["construction_transitions"]["zone_outcomes_suppressed"] += 1
                    out["requested_zones"][outcome.get("zone")] += 1
            elif kind == "v2_task_event":
                out["task_events"][data.get("event")] += 1
                if data.get("event") == "sited":
                    out["sited_zones"][data.get("zone")] += 1
            elif kind == "v2_emergency":
                out["emergencies"] += 1
            elif kind == "observation":
                # Last full player-view census: the only live-composition
                # evidence in the journal (orders are requests, manager
                # records are intents -- neither is a live unit count).
                units = data.get("units") or []
                player = data.get("player")
                live = Counter()
                own_total = 0
                for unit in units:
                    if unit.get("owner") != player:
                        continue
                    own_total += 1
                    if unit.get("build") == 100:
                        live[str(unit.get("type", "")).upper()] += 1
                # The terminal observation is empty (OA tears the match
                # down before game_over); keep the last non-empty census.
                if own_total:
                    out["last_observation"] = {"tick": data.get("tick"),
                                               "own_units_total": own_total,
                                               "completed_by_type": dict(sorted(live.items()))}
                    out["last_observation_tick"] = data.get("tick")
            elif kind == "decision":
                seen = {}
                for task in data.get("tasks") or []:
                    if isinstance(task, dict) and task.get("task_id"):
                        seen[task["task_id"]] = task
                # Tasks that vanished were deleted (plan replacement): they
                # must not linger as "pending" forever in a last-seen map.
                for task_id in [tid for tid in last_seen_tasks if tid not in seen]:
                    del last_seen_tasks[task_id]
                last_seen_tasks.update(seen)
            elif kind == "order_intent":
                arguments = data.get("arguments") or {}
                entry = {"tick": data.get("tick"), "reason": data.get("reason"),
                         "arguments": arguments,
                         "plan_id": last_step[1] if last_step else None,
                         "plan_source": last_step[2] if last_step else "unknown"}
                pending_intents.append(entry)
                out["orders"]["intents"] += 1
                out["orders"]["by_kind"][arguments.get("kind")] += 1
                out["orders"]["by_source"][entry["plan_source"]] += 1
                if arguments.get("kind") == "factory":
                    out["orders"]["factory_intents_by_type"][arguments.get("type")] += 1
                    out["orders"]["factory_intents_by_source"][entry["plan_source"]][arguments.get("type")] += 1
                if arguments.get("kind") in ("guard", "move"):
                    key = _target_key(arguments)
                    for unit_id in arguments.get("units") or []:
                        out["guard_move"]["assignments"] += 1
                        out["guard_move"]["by_kind"][arguments.get("kind")] += 1
                        prefix = str(data.get("reason") or "").split(":")[0].split()[0] if data.get("reason") else "?"
                        out["guard_move"]["by_reason_prefix"][prefix] += 1
                        # Repeat = previous assignment for this unit with the
                        # same kind+target within 120 ticks.
                        prev = out["guard_move"].setdefault("_prev", {}).get((unit_id, arguments.get("kind"), key))
                        if prev is not None and type(data.get("tick")) is int and type(prev) is int \
                                and 0 < data["tick"] - prev <= 120:
                            out["guard_move"]["repeats_within_120"] += 1
                            out["guard_move"]["repeats_by_kind"][arguments.get("kind")] += 1
                            out["guard_move"]["repeats_by_reason_prefix"][prefix] += 1
                        out["guard_move"].setdefault("_prev", {})[(unit_id, arguments.get("kind"), key)] = data.get("tick")
            elif kind == "order_result":
                out["orders"]["confirmed"] += 1
                matched = None
                for index, entry in enumerate(pending_intents):
                    if entry["reason"] == data.get("reason"):
                        matched = pending_intents.pop(index)
                        break
                if matched is not None:
                    out["orders"]["confirmed_by_kind"][matched["arguments"].get("kind")] += 1
                    out["orders"]["confirmed_by_source"][matched["plan_source"]] += 1
                    if matched["arguments"].get("kind") == "factory":
                        out["orders"]["factory_confirmed_by_type"][matched["arguments"].get("type")] += 1
            elif kind == "order_rejected":
                out["orders"]["rejected"] += 1
                for index, entry in enumerate(pending_intents):
                    if entry["reason"] == data.get("reason"):
                        pending_intents.pop(index)
                        break
            elif kind == "order_deferred":
                out["orders"]["deferred"] += 1
            elif kind in ("clock_partial", "clock_refused", "clock_zero_progress",
                          "clock_paused", "clock_paused_resume", "diagnostic_event"):
                out["clock_diagnostics"][kind] += 1

    out["guard_move"].pop("_prev", None)
    out["tasks_last_seen_counts"] = Counter(t.get("status") for t in last_seen_tasks.values())
    for task in last_seen_tasks.values():
        if task.get("status") == "failed":
            out["failed_by_last_error"][task.get("last_error")] += 1
    # Final authoritative state.
    finished_tasks = ((out["run_finished"].get("baseline") or {}).get("tasks") or {})
    out["final_tasks_run_finished"] = finished_tasks
    out["final_tasks_consistent"] = dict(out["tasks_last_seen_counts"]) == dict(finished_tasks)
    # JSON-serialisable counters.
    def convert(value):
        if isinstance(value, Counter):
            return dict(value)
        if isinstance(value, defaultdict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value
    return convert(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journals", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    results = [analyze(path) for path in args.journals]
    payload = {"journals": results}
    if len(results) > 1:
        totals = {
            "guard_move_assignments": sum(r["guard_move"]["assignments"] for r in results),
            "guard_move_repeats_within_120": sum(r["guard_move"]["repeats_within_120"] for r in results),
            "production_manager_ordered": sum(sum(r["production_manager"]["ordered"].values()) for r in results),
            "final_failed": sum((r.get("final_tasks_run_finished") or {}).get("failed", 0) for r in results),
            "wins": sum(1 for r in results if (r.get("match_result") or {}).get("player_outcome") == "won"),
            "losses": sum(1 for r in results if (r.get("match_result") or {}).get("player_outcome") == "lost"),
        }
        payload["totals"] = totals
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

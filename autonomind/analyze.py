"""Offline analyzer for one survival/baseline JSONL journal.

The analyzer reads a single journal without OA, without the LLM and without
the game, so a report stays reproducible from JSONL alone (migration plan,
stage 1).  It classifies the outcome as win, loss, time limit or interruption
and counts task error entries: a task enters an error state once per state
change, while repeated snapshots of the same ``last_error`` are not
independent failures.  Retries, recoveries and delay durations are counted
separately.  Missing data is reported as ``None`` (unknown), never guessed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .journal import JournalError
from .report import read_trace

# Defensive orders that count as a reaction to damage (reason prefixes used
# by the controller; see policy.py order reasons).
REACTION_REASON_MARKERS = ("damage alert", "defend base", "evades visible threat")


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, min(len(ordered), round(fraction * len(ordered))))
    return ordered[rank - 1]


def _type_at(history: dict[int, list[tuple[int, str]]], unit_id: int, tick: int) -> str | None:
    """Resolve a unit type at the event tick; OA may reuse ids after death."""
    entries = history.get(unit_id) or []
    index = bisect_right([item[0] for item in entries], tick) - 1
    if index >= 0:
        return entries[index][1]
    return entries[0][1] if entries else None


def analyze_journal(path: Path, *, code_version: str | None = None,
                    run_id: str | None = None,
                    sidecar: dict[str, Any] | None = None) -> dict[str, Any]:
    """Analyze one journal file and return the structured summary."""
    sidecar = sidecar or {}
    records = read_trace(path)
    started = next((r["data"] for r in records if r["kind"] == "run_started"), {})
    finished = next((r["data"] for r in records if r["kind"] == "run_finished"), None)
    failed = next((r["data"] for r in records if r["kind"] == "run_failed"), None)
    match_result = next((r["data"] for r in records if r["kind"] == "match_result"), None)
    terminal = next((r["data"] for r in records if r["kind"] == "terminal_event"), None)
    match_started = next((r["data"] for r in records if r["kind"] == "match_started"), {})
    observations = [r["data"] for r in records if r["kind"] == "observation"]
    decisions = [r["data"] for r in records if r["kind"] == "decision"]
    events = [r["data"] for r in records if r["kind"] == "event"]
    order_intents = [r["data"] for r in records if r["kind"] == "order_intent"]
    llm_decisions = [r["data"] for r in records if r["kind"] == "llm_decision"]
    llm_requests = [r["data"] for r in records if r["kind"] == "llm_request"]

    setup = match_started.get("setup") or {}
    server = match_started.get("server") or {}
    mode = started.get("mode")
    survival = (finished or {}).get("survival") or {}
    baseline_summary = (finished or {}).get("baseline") or {}

    # ---------------------------------------------------------------- outcome
    outcome = "unknown"
    if failed is not None:
        outcome = "interrupted"
    elif finished is None:
        outcome = "interrupted"
    else:
        player_outcome = (match_result or {}).get("player_outcome") or (finished.get("outcome"))
        if player_outcome == "won":
            outcome = "won"
        elif player_outcome == "lost":
            outcome = "lost"
        elif finished.get("game_over") and player_outcome is None:
            outcome = "unknown"
        elif survival.get("time_limit_reached") or not finished.get("game_over"):
            outcome = "limit"
    final_tick = finished.get("tick") if finished else None
    if final_tick is None and observations:
        final_tick = observations[-1].get("tick")

    # ------------------------------------------------------------- metadata
    knowledge_version = None
    for request in llm_requests:
        knowledge = (request.get("context") or {}).get("knowledge")
        if isinstance(knowledge, dict) and knowledge.get("version"):
            knowledge_version = knowledge["version"]
            break
    commander_start = None
    if observations:
        first = observations[0]
        player = first.get("player", 0)
        for unit in first.get("units") or []:
            if unit.get("owner") == player and str(unit.get("type", "")).upper().endswith("COM"):
                commander_start = unit.get("position")
                break
    side = setup.get("Side0")
    side_prefix = side.upper() if side in ("Arm", "Core") else None
    profile = started.get("llm")
    metadata = {
        "run_id": run_id or sidecar.get("run_id") or (path.stem if _looks_like_uuid(path.stem) else None),
        "journal": str(path),
        "journal_sha256": _sha256(path),
        "code_version": code_version or sidecar.get("code_version"),
        "engine_code_version": sidecar.get("engine_code_version"),
        "journal_format": started.get("format"),
        "siting_revision": started.get("siting_revision"),
        "oa_version": server.get("version"),
        "oa_sha256": started.get("oa_sha256"),
        "game_data_sha256": started.get("game_data_sha256"),
        "map": started.get("expected_map") or setup.get("MapName"),
        "seed": started.get("seed"),
        "start_positions": {
            "start_location": setup.get("StartLocation"),
            "commander_first_observation": commander_start,
            "enemy": "скрыто до наблюдения; в журнале отсутствует",
        },
        "side": side,
        "opponent": {"player": setup.get("Player1"), "side": setup.get("Side1")},
        "scenario": survival.get("style") or (mode or "").removeprefix("llm-").removeprefix("survival-") or None,
        "mode": mode,
        "time_settings": {"ticks": started.get("ticks"), "chunks": started.get("chunks"),
                          "sample_ticks": started.get("sample_ticks"),
                          "until_game_over": started.get("until_game_over", False)},
        "llm_profile": profile,
        "llm_profile_note": "профиль без ключей; ключи задаются окружением сервера",
        "generation_parameters": None,
        "generation_parameters_note": "параметры генерации фиксируются кодом (llm.plan) и раннером серии, в журнале не записаны",
        "knowledge_version": knowledge_version,
    }

    # ------------------------------------------------- task error accounting
    previous_error: dict[str, Any] = {}
    previous_attempts: dict[str, int] = {}
    errored_tasks: dict[str, set[str]] = defaultdict(set)
    entries_detail: list[dict[str, Any]] = []
    entries = Counter()
    retries = Counter()
    recoveries = Counter()
    entry_open: dict[tuple[str, str], dict[str, Any]] = {}
    done_ticks: dict[str, int] = {}
    for decision in decisions:
        tick = decision.get("tick")
        for task in decision.get("tasks") or []:
            task_id = task.get("task_id")
            error = task.get("last_error")
            attempts = task.get("attempts")
            status = task.get("status")
            if task_id not in previous_error:
                previous_error[task_id] = None
                previous_attempts[task_id] = attempts if type(attempts) is int else 0
            if type(attempts) is int and attempts > previous_attempts[task_id]:
                retries[previous_error[task_id] or "no_error"] += attempts - previous_attempts[task_id]
                previous_attempts[task_id] = attempts
            if error is not None and error != previous_error[task_id]:
                entries[error] += 1
                errored_tasks[task_id].add(error)
                record = {"task_id": task_id, "error": error, "tick": tick,
                          "role": task.get("role"), "type": task.get("type"),
                          "attempts": attempts, "point": task.get("point")}
                entries_detail.append(record)
                key = (task_id, error)
                if key not in entry_open:
                    entry_open[key] = {"entry": record, "resolved_tick": None, "recovered": False}
            if error is None and previous_error[task_id] is not None:
                recoveries[previous_error[task_id]] += 1
                for key, item in entry_open.items():
                    if key[0] == task_id and item["resolved_tick"] is None:
                        item["resolved_tick"] = tick
            previous_error[task_id] = error
            if status == "done" and type(tick) is int:
                done_ticks.setdefault(task_id, tick)
    # Resolve delays: an error entry ends when the task is done, cleared or
    # the journal ends; unresolved entries keep the delay unknown.
    delay_samples: dict[str, list[int]] = defaultdict(list)
    for (task_id, error), item in entry_open.items():
        end = item["resolved_tick"]
        if end is None:
            end = done_ticks.get(task_id)
        if end is None and type(final_tick) is int:
            end = final_tick
            item["unresolved_at_end"] = True
        if type(end) is int and type(item["entry"]["tick"]) is int and end >= item["entry"]["tick"]:
            delay_samples[error].append(end - item["entry"]["tick"])
            item["delay_ticks"] = end - item["entry"]["tick"]
        if task_id in done_ticks and done_ticks[task_id] >= item["entry"]["tick"]:
            item["recovered"] = True
    # Recovery through completion: a task that errored and later finished.
    completed_recoveries = Counter()
    for task_id, errors in errored_tasks.items():
        if task_id in done_ticks:
            for error in errors:
                completed_recoveries[error] += 1
    task_errors = {
        "entries": dict(entries),
        "entries_detail": entries_detail,
        "retries": dict(retries),
        "recoveries_cleared": dict(recoveries),
        "recoveries_completed": dict(completed_recoveries),
        "delay_ticks": {
            error: {"samples": samples, "total": sum(samples),
                    "max": max(samples),
                    "p50": _percentile([float(s) for s in samples], 0.5),
                    "p95": _percentile([float(s) for s in samples], 0.95)}
            for error, samples in sorted(delay_samples.items())},
        "unique_tasks": len(previous_error),
        "errors_per_100_unique_tasks": (round(sum(entries.values()) / len(previous_error) * 100, 2)
                                        if previous_error else None),
        "recovered_task_fraction": (round(sum(1 for t in errored_tasks if t in done_ticks) / len(errored_tasks), 4)
                                    if errored_tasks else None),
    }

    # ---------------------------------------------------------- unit history
    unit_history: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for obs in observations:
        tick = obs.get("tick")
        for unit in obs.get("units") or []:
            if type(unit.get("id")) is int and isinstance(unit.get("type"), str):
                unit_history[unit["id"]].append((tick, unit["type"].upper()))
    for entries_list in unit_history.values():
        entries_list.sort(key=lambda item: item[0])
    commander_type = (side_prefix + "COM") if side_prefix else None
    builder_types = {commander_type, side_prefix + "CK"} if commander_type else set()
    factory_type = (side_prefix + "LAB") if side_prefix else None

    destroyed = Counter()
    created = Counter()
    commander_death_tick = None
    first_damage_tick = None
    player_id = observations[0].get("player", 0) if observations else 0
    for event in events:
        kind = event.get("event")
        typ = _type_at(unit_history, event.get("unit"), event.get("tick"))
        if kind == "unit_destroyed" and event.get("owner") == player_id:
            destroyed[typ or "UNKNOWN"] += 1
            if typ == commander_type:
                commander_death_tick = event.get("tick")
        elif kind == "unit_created" and event.get("owner") == player_id:
            created[typ or "UNKNOWN"] += 1
        elif kind == "unit_damaged" and event.get("owner") == player_id:
            if first_damage_tick is None:
                first_damage_tick = event.get("tick")

    # ------------------------------------------------------ derived metrics
    first_factory_tick = None
    if factory_type:
        for obs in observations:
            player = obs.get("player", 0)
            if any(u.get("owner") == player and str(u.get("type", "")).upper() == factory_type
                   and u.get("build") == 100 for u in obs.get("units") or []):
                first_factory_tick = obs.get("tick")
                break

    reaction_tick = None
    if first_damage_tick is not None:
        for order in order_intents:
            tick = order.get("tick")
            reason = str(order.get("reason", "")).lower()
            if type(tick) is int and tick >= first_damage_tick and any(
                    marker in reason for marker in REACTION_REASON_MARKERS):
                reaction_tick = tick
                break
    damage_reaction_ticks = (reaction_tick - first_damage_tick
                             if reaction_tick is not None and first_damage_tick is not None else None)

    # Construction idle: completed builders without an assigned/pending task.
    # Approximation from decision/observation samples; repair and reclaim work
    # outside build tasks is not visible in the journal.
    observation_by_tick = {obs.get("tick"): obs for obs in observations}
    decision_ticks = [d.get("tick") for d in decisions if type(d.get("tick")) is int]
    idle_builder_ticks = 0
    ticks_with_idle_builders = 0
    for index in range(len(decision_ticks) - 1):
        tick = decision_ticks[index]
        span = decision_ticks[index + 1] - tick
        if span <= 0:
            continue
        obs = observation_by_tick.get(tick)
        if not obs or not builder_types:
            continue
        player = obs.get("player", 0)
        builders = {u.get("id") for u in obs.get("units") or []
                    if u.get("owner") == player and u.get("build") == 100
                    and str(u.get("type", "")).upper() in builder_types}
        assigned = {t.get("builder") for t in decisions[index].get("tasks") or []
                    if t.get("status") in ("pending", "assigned") and t.get("builder") is not None}
        idle = builders - assigned
        if idle:
            idle_builder_ticks += len(idle) * span
            ticks_with_idle_builders += span

    # Fallback share: ticks without an accepted valid plan (LLM modes only).
    # An accepted plan covers [decision tick, valid_until); overlapping covers
    # are merged, so double counting is impossible.
    fallback_ticks = None
    fallback_fraction = None
    if mode and mode.startswith("llm-"):
        match_ticks = final_tick or 0
        intervals: list[tuple[int, int]] = []
        for decision in sorted(llm_decisions, key=lambda d: d.get("tick") or 0):
            tick = decision.get("tick")
            if (decision.get("status") == "accepted" and type(tick) is int
                    and type(decision.get("valid_until")) is int):
                intervals.append((tick, decision["valid_until"]))
        merged: list[tuple[int, int]] = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        covered = sum(min(end, match_ticks) - start for start, end in merged
                      if match_ticks > start)
        if match_ticks > 0:
            fallback_ticks = max(0, match_ticks - max(0, covered))
            fallback_fraction = round(fallback_ticks / match_ticks, 4)

    latencies = [d["metrics"]["latency_ms"] for d in llm_decisions
                 if isinstance(d.get("metrics"), dict) and type(d["metrics"].get("latency_ms")) in (int, float)]
    prompt_tokens = [d["metrics"].get("prompt_tokens") for d in llm_decisions
                     if isinstance(d.get("metrics"), dict)]
    completion_tokens = [d["metrics"].get("completion_tokens") for d in llm_decisions
                         if isinstance(d.get("metrics"), dict)]
    tokens = {
        "prompt": sum(t for t in prompt_tokens if type(t) is int) if any(type(t) is int for t in prompt_tokens) else None,
        "completion": sum(t for t in completion_tokens if type(t) is int) if any(type(t) is int for t in completion_tokens) else None,
    }
    tokens["total"] = (tokens["prompt"] + tokens["completion"]
                       if tokens["prompt"] is not None and tokens["completion"] is not None else None)

    metrics = {
        "first_factory_tick": first_factory_tick,
        "losses": {"total": sum(destroyed.values()), "by_type": dict(sorted(destroyed.items()))},
        "created": {"total": sum(created.values()), "by_type": dict(sorted(created.items()))},
        "commander_death_tick": commander_death_tick,
        "damage_reaction_ticks": damage_reaction_ticks,
        "first_damage_tick": first_damage_tick,
        "construction_idle_ticks": idle_builder_ticks if decisions else None,
        "ticks_with_idle_builders": ticks_with_idle_builders if decisions else None,
        "construction_idle_note": "оценка по сэмлам решений; ремонт/утилизация вне задач стройки не видны",
        "fallback_ticks": fallback_ticks,
        "fallback_fraction": fallback_fraction,
        "llm_latency_ms": {"p50": _percentile([float(v) for v in latencies], 0.5),
                           "p95": _percentile([float(v) for v in latencies], 0.95),
                           "max": max(latencies) if latencies else None,
                           "samples": len(latencies)},
        "llm_tokens": tokens,
        "llm_decision_statuses": dict(Counter(d.get("status") for d in llm_decisions)),
    }

    result_detail = {
        "outcome": outcome,
        "game_over": bool((finished or {}).get("game_over")),
        "time_limit_reached": survival.get("time_limit_reached"),
        "commander_alive_at_end": survival.get("commander_alive"),
        "final_tick": final_tick,
        "win_duration_ticks": final_tick if outcome == "won" else None,
        "loss_survival_ticks": (commander_death_tick if commander_death_tick is not None else final_tick)
                               if outcome == "lost" else None,
        "failure_error": (failed or {}).get("error"),
    }

    return {
        "metadata": metadata,
        "status": "complete" if finished is not None else ("failed" if failed is not None else "interrupted"),
        "outcome": outcome,
        "result": result_detail,
        "task_errors": task_errors,
        "metrics": metrics,
        "record_kinds": dict(sorted(Counter(r["kind"] for r in records).items())),
        "records": len(records),
    }


def _looks_like_uuid(value: str) -> bool:
    try:
        import uuid
        uuid.UUID(value)
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def load_sidecar(journal: Path) -> dict[str, Any]:
    """Read optional run metadata stored next to the journal by the runner."""
    for candidate in (journal.with_suffix(".meta.json"), journal.with_name(journal.stem + ".meta.json")):
        if candidate.is_file() and candidate.stat().st_size <= 65536:
            try:
                value = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    return value
            except (json.JSONDecodeError, OSError):
                pass
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path, help="One survival/baseline JSONL journal")
    parser.add_argument("--output", type=Path, help="Write the summary here; never overwritten")
    parser.add_argument("--code-version", help="Code version to attribute when the journal has none")
    parser.add_argument("--run-id", help="Run id to attribute when the journal has none")
    args = parser.parse_args()
    try:
        sidecar = load_sidecar(args.journal)
        result = analyze_journal(args.journal, code_version=args.code_version,
                                 run_id=args.run_id, sidecar=sidecar)
    except (JournalError, OSError) as error:
        print(f"analyze: failed: {error}", file=sys.stderr)
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.output is not None:
        try:
            with args.output.open("x", encoding="utf-8") as target:
                target.write(text + "\n")
        except FileExistsError:
            print(f"analyze: output exists: {args.output}", file=sys.stderr)
            return 1
        except OSError as error:
            print(f"analyze: failed: {error}", file=sys.stderr)
            return 1
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
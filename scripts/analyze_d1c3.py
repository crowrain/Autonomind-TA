#!/usr/bin/env python3
"""Post-analysis for the D.1/C.3 control series (JSONL only).

Usage:
    python3 scripts/analyze_d1c3.py JOURNAL [JOURNAL ...] [--out FILE]

Extends scripts/analyze_v2_series.py with the D.1/C.3 questions the
control series was run to answer:

* LLM coverage in game ticks (not steps): tick intervals attributed to
  the plan_class of the step that started the interval -- fresh_llm,
  llm_extension, fixed, fallback -- plus acceptance rate and rejection
  reasons.  D.1 target: LLM classes >= 80% of ticks, accepted >= 85%,
  expired_on_arrival < 5% of decisions.
* CommanderManager effect: mode transitions, escort/repair/move events,
  remote-build restrictions (construction outcomes), commander health
  trajectory (first damage tick, minimum health, last observed health).
* The rest is delegated to analyze_v2_series.analyze (outcomes, orders,
  production, army, construction, clock diagnostics).

Output is JSON, one object per journal.  Journals from older code
without plan_class / commander events degrade to "unknown" / zero
counts -- never invented values.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_v2_series import analyze  # noqa: E402


def d1c3_metrics(path: Path) -> dict:
    tick_intervals_by_class: Counter = Counter()
    tick_intervals_by_source: Counter = Counter()
    mode_changes: list[dict] = []
    commander_events: Counter = Counter()
    remote_restricted = 0
    remote_injected = 0
    commander_health: list[tuple[int, float]] = []
    first_damage_tick = None
    last_health = None
    plan_decisions = Counter()
    accepted = rejected = 0
    previous_step = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind, data = record.get("kind"), record.get("data") or {}
            if kind == "v2_step" and type(data.get("tick")) is int:
                if previous_step is not None:
                    tick_intervals_by_class[previous_step[1]] += data["tick"] - previous_step[0]
                    tick_intervals_by_source[previous_step[2]] += data["tick"] - previous_step[0]
                previous_step = (data["tick"], data.get("plan_class") or "unknown",
                                 data.get("plan_source") or "unknown")
            elif kind == "v2_plan_decision":
                status = data.get("status")
                plan_decisions[status] += 1
                if status == "accepted":
                    accepted += 1
                elif status == "rejected":
                    rejected += 1
            elif kind == "v2_manager" and data.get("direction") == "commander":
                commander_events[data.get("event")] += 1
                if data.get("event") == "mode_change":
                    mode_changes.append({"tick": data.get("tick"),
                                         "from": data.get("from_mode"),
                                         "to": data.get("mode"),
                                         "reason": data.get("reason"),
                                         "health": data.get("health"),
                                         "restrict_remote": data.get("restrict_remote")})
            elif kind == "v2_construction":
                for outcome in data.get("zone_outcome") or []:
                    if outcome.get("blocked_reason") == "remote_build_limited_by_commander":
                        remote_restricted += 1
                    if outcome.get("injected"):
                        remote_injected += 1
            elif kind == "observation":
                for unit in data.get("units") or []:
                    if unit.get("type") == "ARMCOM" and unit.get("owner") == data.get("player"):
                        health = unit.get("health")
                        if type(health) in (int, float):
                            commander_health.append((data["tick"], health))
                            last_health = health
                            if first_damage_tick is None and health < 3000:
                                first_damage_tick = data["tick"]
    total_ticks = sum(tick_intervals_by_class.values())
    if "unknown" in tick_intervals_by_class and len(tick_intervals_by_class) == 1:
        # Pre-D.1 journals have no plan_class: fall back to plan_source.
        tick_intervals_by_class = dict(tick_intervals_by_source)
    llm_ticks = sum(v for k, v in tick_intervals_by_class.items()
                    if k in ("fresh_llm", "llm_extension", "llm"))
    decisions_total = accepted + rejected
    return {
        "tick_intervals_by_plan_class": dict(tick_intervals_by_class),
        "llm_tick_share": round(llm_ticks / total_ticks, 4) if total_ticks else None,
        "accepted_rate": round(accepted / decisions_total, 4) if decisions_total else None,
        "expired_on_arrival_share": round(
            plan_decisions.get("expired_on_arrival", 0) / decisions_total, 4)
        if decisions_total else None,
        "plan_decisions": dict(plan_decisions),
        "commander_mode_changes": mode_changes,
        "commander_events": dict(commander_events),
        "remote_build_restricted_outcomes": remote_restricted,
        "remote_build_injected_outcomes": remote_injected,
        "commander_first_damage_tick": first_damage_tick,
        "commander_min_health": min((h for _, h in commander_health), default=None),
        "commander_last_health": last_health,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journals", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    results = []
    for journal in args.journals:
        combined = analyze(journal)
        combined.update(d1c3_metrics(journal))
        results.append(combined)
    payload = {"journals": results}
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

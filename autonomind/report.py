"""Summarize experiment journals and compare their records by sequence."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .journal import JournalError


def read_trace(path: Path) -> list[dict[str, Any]]:
    """Read complete, failed or interrupted journals with intact JSON records."""
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise JournalError(f"Invalid JSON at line {line_number}") from error
            if (not isinstance(record, dict) or type(record.get("seq")) is not int
                    or record["seq"] != line_number or not isinstance(record.get("kind"), str)
                    or not isinstance(record.get("data"), dict)):
                raise JournalError(f"Invalid record or sequence at line {line_number}")
            if records and records[-1]["kind"] in ("run_finished", "run_failed"):
                raise JournalError(f"Record after terminal state at line {line_number}")
            if record["kind"] == "run_started" and records:
                raise JournalError(f"Unexpected run_started at line {line_number}")
            records.append(record)
    if records and records[0]["kind"] not in ("run_started", "run_failed"):
        raise JournalError("Journal does not start with run_started or run_failed")
    return records


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    kinds = Counter(record["kind"] for record in records)
    observations = [record["data"] for record in records if record["kind"] == "observation"]
    ticks = [item.get("tick") for item in observations if type(item.get("tick")) is int]
    last_kind = records[-1]["kind"] if records else None
    status = {"run_finished": "complete", "run_failed": "failed"}.get(last_kind, "incomplete")
    return {
        "status": status,
        "records": len(records),
        "records_by_kind": dict(sorted(kinds.items())),
        "observations": len(observations),
        "first_observed_tick": ticks[0] if ticks else None,
        "last_observed_tick": ticks[-1] if ticks else None,
        "first_record": records[0]["kind"] if records else None,
        "last_record": last_kind,
    }


def first_difference(left: Any, right: Any, path: str = "$") -> str | None:
    """Identify a differing field without copying journal contents into the report."""
    if type(left) is not type(right):
        return path
    if isinstance(left, dict):
        for key in sorted(left.keys() | right.keys()):
            child = f"{path}[{json.dumps(key, ensure_ascii=False)}]"
            if key not in left or key not in right:
                return child
            found = first_difference(left[key], right[key], child)
            if found is not None:
                return found
        return None
    if isinstance(left, list):
        for index, (a, b) in enumerate(zip(left, right)):
            found = first_difference(a, b, f"{path}[{index}]")
            if found is not None:
                return found
        return f"{path}.length" if len(left) != len(right) else None
    return path if left != right else None


def compare(left: list[dict[str, Any]], right: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    differences: list[dict[str, Any]] = []
    count = 0
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        path = first_difference(a, b)
        if path is not None:
            count += 1
            if len(differences) < limit:
                differences.append({
                    "seq": index + 1,
                    "left_kind": a["kind"] if a is not None else None,
                    "right_kind": b["kind"] if b is not None else None,
                    "left_tick": record_tick(a),
                    "right_tick": record_tick(b),
                    "first_differing_path": path,
                })
    return {"identical": count == 0, "different_records": count,
            "reported_differences": differences, "omitted_differences": count - len(differences)}


def record_tick(record: dict[str, Any] | None) -> int | None:
    if record is None:
        return None
    data = record["data"]
    for key in ("tick", "from_tick", "applied_tick"):
        if type(data.get(key)) is int:
            return data[key]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="First JSONL journal")
    parser.add_argument("right", type=Path, nargs="?", help="Optional second JSONL journal")
    parser.add_argument("--limit", type=int, default=20, help="Maximum differing records to list")
    parser.add_argument("--output", type=Path, help="New JSON report file; never overwritten")
    args = parser.parse_args()
    if not 0 <= args.limit <= 1000:
        parser.error("--limit must be between 0 and 1000")
    try:
        left = read_trace(args.left)
        result: dict[str, Any] = {"format": 1, "left": summarize(left)}
        if args.right is not None:
            right = read_trace(args.right)
            result["right"] = summarize(right)
            result["comparison"] = compare(left, right, args.limit)
        payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output is None:
            sys.stdout.write(payload)
        else:
            with args.output.open("x", encoding="utf-8") as destination:
                destination.write(payload)
        return 2 if args.right is not None and not result["comparison"]["identical"] else 0
    except (OSError, UnicodeError, JournalError, RecursionError) as error:
        print(f"report: failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

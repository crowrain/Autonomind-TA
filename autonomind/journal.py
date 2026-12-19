"""Append-only experiment journal with explicit completion and failure records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TextIO


class JournalError(ValueError):
    pass


class Journal:
    def __init__(self, path: Path, expected: list[dict[str, Any]] | None = None):
        self.file: TextIO = path.open("x", encoding="utf-8")
        self.sequence = 0
        self.expected = expected

    def append(self, kind: str, data: dict[str, Any], *, verify: bool = True) -> None:
        sequence = self.sequence + 1
        record = {"seq": sequence, "kind": kind, "data": data}
        if verify and self.expected is not None:
            if (sequence > len(self.expected) or self.expected[sequence - 1] != record
                    or (kind == "run_finished" and sequence != len(self.expected))):
                raise JournalError(f"Replay diverged at record {sequence}")
        self.file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        self.file.flush()
        self.sequence = sequence

    def close(self) -> None:
        self.file.close()


def load_journal(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise JournalError("Invalid journal JSON") from error
            if (not isinstance(record, dict) or type(record.get("seq")) is not int
                    or record["seq"] != len(records) + 1 or not isinstance(record.get("kind"), str)
                    or not isinstance(record.get("data"), dict)):
                raise JournalError("Invalid journal record or sequence")
            records.append(record)
    if not records or records[0]["kind"] != "run_started" or records[-1]["kind"] != "run_finished":
        raise JournalError("Only a complete journal can be replayed")
    if any(record["kind"] in ("run_started", "run_finished", "run_failed") for record in records[1:-1]):
        raise JournalError("Invalid journal lifecycle")
    return records

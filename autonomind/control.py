"""Cooperative controls applied only between completed OA observation steps."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def write_atomic(path: Path, data: dict[str, Any]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            json.dump(data, target, ensure_ascii=False)
            target.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_control(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_symlink() or path.stat().st_size > 4096:
            raise ValueError("Invalid control file")
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError("Invalid control state")
    return value


class StepGate:
    def __init__(self, prefix: Path):
        self.command_path = prefix.with_suffix(".command.json")
        self.state_path = prefix.with_suffix(".state.json")
        self.state: dict[str, Any] = {"phase": "starting", "tick": None, "ack_id": None,
                                      "action": None, "result": None}
        self.last_id: str | None = None
        self._write()

    def _write(self) -> None:
        write_atomic(self.state_path, self.state)

    async def checkpoint(self, tick: int) -> bool:
        """Wait at a safe boundary; return True when one manual step is permitted."""
        self.state["tick"] = tick
        if self.state["phase"] == "starting":
            self.state["phase"] = "running"
        elif self.state["phase"] == "stepping":
            self.state["phase"] = "paused"
        self._write()
        while True:
            command = read_control(self.command_path)
            if command is not None and command.get("request_id") != self.last_id:
                request_id, action = command.get("request_id"), command.get("action")
                if not isinstance(request_id, str) or not request_id:
                    raise ValueError("Invalid control request")
                self.last_id = request_id
                phase = self.state["phase"]
                accepted = ((action == "pause" and phase == "running") or
                            (action in ("resume", "step") and phase == "paused"))
                if accepted:
                    self.state["phase"] = {"pause": "paused", "resume": "running", "step": "stepping"}[action]
                self.state.update(ack_id=request_id, action=action,
                                  result="accepted" if accepted else "rejected")
                self._write()
                if accepted and action == "step":
                    return True
            if self.state["phase"] == "running":
                return False
            await asyncio.sleep(0.1)

    def finish(self, success: bool) -> None:
        self.state["phase"] = "finished" if success else "failed"
        self._write()

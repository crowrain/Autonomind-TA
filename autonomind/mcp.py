"""A small asynchronous client for Open Annihilation's stdio MCP transport."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# OA's MCP responses are single-line JSON; large or feature-heavy maps can
# produce lines bigger than the old 8 MiB subprocess stream limit.
_MCP_STREAM_LIMIT = 128 * 1024 * 1024


class MCPError(RuntimeError):
    """The process or MCP server failed to complete a request."""


class MCPToolError(MCPError):
    """The server explicitly refused a tool call; its result is known."""


class OAClient:
    def __init__(self, executable: Path, game_dir: Path, seed: int, timeout: float = 30,
                 stderr_path: Path | None = None):
        self.executable = executable.resolve()
        self.game_dir = game_dir.resolve()
        self.seed = seed
        self.timeout = timeout
        # OA reports per-tick simulation errors on its stderr (runtime.cpp
        # report_match_tick_error).  Callers that need the engine-side
        # diagnostics of a short clock step pass a file; the default keeps
        # the historical behaviour (stderr discarded).
        self._stderr_path = Path(stderr_path) if stderr_path is not None else None
        self._stderr_file: Any = None
        self._scratch: tempfile.TemporaryDirectory[str] | None = None
        self.process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 0
        self.tools: dict[str, dict[str, Any]] = {}
        self.server: dict[str, Any] = {}

    async def __aenter__(self) -> OAClient:
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise MCPError(f"OA executable not found or not executable: {self.executable}")
        if not (self.game_dir / "totala1.hpi").is_file():
            raise MCPError(f"totala1.hpi not found in {self.game_dir}")
        self._scratch = tempfile.TemporaryDirectory(prefix="autonomind-oa-")
        scratch = Path(self._scratch.name)
        env = os.environ.copy()
        display = env.pop("AUTONOMIND_LIVE_DISPLAY", None)
        env.update(SDL_VIDEO_DRIVER="x11" if display else "dummy", SDL_AUDIO_DRIVER="dummy")
        if display:
            env["DISPLAY"] = display
        stderr_target: Any = asyncio.subprocess.DEVNULL
        if self._stderr_path is not None:
            self._stderr_file = self._stderr_path.open("ab")
            stderr_target = self._stderr_file
        try:
            self.process = await asyncio.create_subprocess_exec(
                str(self.executable), "--game-dir", str(self.game_dir), "--mcp",
                "--mcp-clock", "stepped", "--skip-intro", "--mute", "--seed", str(self.seed),
                "--preferences-file", str(scratch / "preferences.conf"),
                "--data-dir", str(scratch / "data"), "--user-folder", str(scratch / "user"),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=stderr_target, env=env, limit=_MCP_STREAM_LIMIT,
            )
            self._reader = asyncio.create_task(self._read())
            info = await self.request("initialize", {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "autonomind-ta", "version": "0.1"},
            })
            self.server = info.get("serverInfo", {})
            if self.server.get("name") != "open-annihilation":
                raise MCPError(f"Unexpected MCP server: {self.server}")
            await self.notify("notifications/initialized")
            result = await self.request("tools/list", {})
            self.tools = {tool["name"]: tool for tool in result.get("tools", [])}
            return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def _read(self) -> None:
        assert self.process and self.process.stdout
        try:
            while line := await self.process.stdout.readline():
                try:
                    message = json.loads(line)
                except (ValueError, UnicodeDecodeError) as error:
                    raise MCPError("Invalid JSON from OA") from error
                request_id = message.get("id")
                future = self._pending.pop(request_id, None)
                if future is None or future.done():
                    continue  # notifications and replies to timed-out requests
                if "error" in message:
                    future.set_exception(MCPError(str(message["error"])))
                else:
                    future.set_result(message.get("result"))
            raise MCPError("OA closed its MCP output")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(error)
            self._pending.clear()

    async def _send(self, message: dict[str, Any]) -> None:
        if not self.process or not self.process.stdin or self.process.returncode is not None:
            raise MCPError("OA is not running")
        self.process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode())
        await self.process.stdin.drain()

    async def notify(self, method: str) -> None:
        await self._send({"jsonrpc": "2.0", "method": method})

    async def request(self, method: str, params: dict[str, Any]) -> Any:
        self._next_id += 1
        request_id = self._next_id
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            return await asyncio.wait_for(future, self.timeout)
        except asyncio.TimeoutError as error:
            raise MCPError(f"Timed out waiting for {method}; outcome may be unknown") from error
        finally:
            self._pending.pop(request_id, None)

    async def tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        result = await self.request("tools/call", {"name": name, "arguments": arguments or {}})
        if result.get("isError"):
            raise MCPToolError(f"{name}: {result.get('content')}")
        blocks = result.get("content", [])
        if not blocks or blocks[0].get("type") != "text":
            raise MCPError(f"{name}: expected a text result")
        try:
            return json.loads(blocks[0]["text"])
        except (ValueError, KeyError) as error:
            raise MCPError(f"{name}: expected a JSON text result") from error

    async def close(self) -> None:
        if self.process:
            if self.process.stdin:
                self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except asyncio.TimeoutError:
                self.process.terminate()
                try:
                    await asyncio.wait_for(self.process.wait(), 3)
                except asyncio.TimeoutError:
                    self.process.kill()
                    await self.process.wait()
        if self._reader:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except OSError:
                pass
            self._stderr_file = None
        if self._scratch:
            self._scratch.cleanup()
            self._scratch = None

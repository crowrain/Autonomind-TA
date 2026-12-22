"""Local-only API for running and observing one OA experiment at a time."""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import secrets
import signal
import ssl
import stat
import subprocess
import sys
import threading
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .control import read_control, write_atomic
from .maps import installed_maps
from .mcp import MCPError, OAClient
from .llm import DEFAULT_PROFILE, models as llm_models, plan as llm_plan, validate_profile
from .live import LiveDisplay, LiveError
from .terrain import terrain_from_map
from .__main__ import start_skirmish


ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"
MAX_JOURNAL_BYTES = 64 * 1024 * 1024


class CenterError(ValueError):
    pass


def run_parameters(data: Any) -> dict[str, Any]:
    required = {"request_id", "seed", "ticks", "chunks", "scenario"}
    if not isinstance(data, dict) or not required <= set(data) or set(data) - required - {"sample_ticks", "pace_ms", "map_name", "knowledge_mode", "live_view", "smooth_playback", "until_game_over"}:
        raise CenterError("Expected request_id, seed, ticks, chunks, scenario and optional observation settings")
    try:
        request_id = str(uuid.UUID(data["request_id"]))
    except (ValueError, TypeError, AttributeError) as error:
        raise CenterError("request_id must be a UUID") from error
    seed, ticks, chunks = data["seed"], data["ticks"], data["chunks"]
    if (any(type(value) is not int for value in (seed, ticks, chunks))
            or not 0 <= seed <= 2_147_483_647 or not 30 <= ticks <= 100_000
            or not 1 <= chunks <= 100):
        raise CenterError("Invalid seed, ticks or chunks")
    if data["scenario"] not in ("default", "commander-moves", "baseline", "first-battle", "llm-baseline", "llm-air-battle", "survival-defense", "survival-offense", "llm-survival-defense", "llm-survival-offense"):
        raise CenterError("Unknown scenario")
    if data["scenario"] == "commander-moves" and chunks < 3:
        raise CenterError("commander-moves requires at least three chunks")
    until_game_over = data.get("until_game_over", False)
    if type(until_game_over) is not bool:
        raise CenterError("until_game_over must be a boolean")
    if until_game_over and data["scenario"] not in ("first-battle", "llm-air-battle", "survival-defense", "survival-offense", "llm-survival-defense", "llm-survival-offense"):
        raise CenterError("until_game_over is supported only for air battle and survival scenarios")
    knowledge_mode = data.get("knowledge_mode", "on")
    if knowledge_mode not in ("on", "off"):
        raise CenterError("knowledge_mode must be 'on' or 'off'")
    if data["scenario"] != "llm-air-battle" and knowledge_mode != "on":
        raise CenterError("knowledge_mode can be set to 'off' only for llm-air-battle")
    map_name = data.get("map_name")
    if map_name is not None and (not isinstance(map_name, str) or not map_name.strip() or len(map_name) > 120):
        raise CenterError("map_name must be a non-empty map name of at most 120 characters")
    sample_ticks, pace_ms = data.get("sample_ticks"), data.get("pace_ms", 0)
    if sample_ticks is not None and (type(sample_ticks) is not int or not 1 <= sample_ticks <= 100_000
                                     or (not until_game_over
                                         and chunks * ((ticks + sample_ticks - 1) // sample_ticks) > 5000)):
        raise CenterError("Invalid sampling interval or more than 5000 observation steps")
    if type(pace_ms) is not int or not 0 <= pace_ms <= 10_000:
        raise CenterError("Invalid observation delay")
    live_view = data.get('live_view', False)
    if type(live_view) is not bool:
        raise CenterError('live_view must be a boolean')
    smooth_playback = data.get('smooth_playback', False)
    if type(smooth_playback) is not bool or (smooth_playback and (not live_view or data['scenario'] not in ('first-battle', 'llm-air-battle'))):
        raise CenterError('Smooth playback requires a live air battle')
    if smooth_playback and sample_ticks is not None and sample_ticks > 120:
        raise CenterError('Smooth playback requires snapshots at least every 120 ticks')
    return {"request_id": request_id, "seed": seed, "ticks": ticks,
            "chunks": chunks, "scenario": data["scenario"],
            "sample_ticks": sample_ticks, "pace_ms": pace_ms, "map_name": map_name,
            "knowledge_mode": knowledge_mode, "live_view": live_view, "smooth_playback": smooth_playback,
            "until_game_over": until_game_over}


def history_page(path: Path, after: int, limit: int = 25) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise CenterError("Journal not found")
    if path.stat().st_size > MAX_JOURNAL_BYTES:
        raise CenterError("Journal exceeds the history size limit")
    observations: list[dict[str, Any]] = []
    next_after = after
    previous = 0
    has_more = False
    terrain = None
    selected_map = None
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.endswith("\n"):
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise CenterError("Invalid journal record") from error
            if (not isinstance(record, dict) or type(record.get("seq")) is not int
                    or record["seq"] != previous + 1 or not isinstance(record.get("data"), dict)):
                raise CenterError("Invalid journal sequence")
            previous = record["seq"]
            if record.get("kind") == "match_started":
                terrain = record["data"].get("terrain")
                setup = record["data"].get("setup")
                selected_map = setup.get("MapName") if isinstance(setup, dict) else None
            if record.get("kind") != "observation" or previous <= after:
                continue
            if len(observations) == limit:
                has_more = True
                break
            observations.append({"seq": previous, "observation": record["data"]})
            next_after = previous
    return {"observations": observations, "next_after": next_after, "has_more": has_more, "terrain": terrain, "map_name": selected_map}


def journal_view(path: Path) -> dict[str, Any]:
    view: dict[str, Any] = {"last_sequence": 0, "observation": None, "events": [],
                            "terminal": None, "failure": None, "battle_decision": None, "terminal_data": None, "llm_decision": None, "economy_task": None, "defense": None}
    if not path.exists():
        return view
    if path.stat().st_size > MAX_JOURNAL_BYTES:
        raise CenterError("Journal exceeds the live view size limit")
    events: deque[dict[str, Any]] = deque(maxlen=50)
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.endswith("\n"):
                break  # A writer may be in the middle of a record.
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise CenterError("Invalid journal record") from error
            if (not isinstance(record, dict) or type(record.get("seq")) is not int
                    or record["seq"] != view["last_sequence"] + 1
                    or not isinstance(record.get("data"), dict)):
                raise CenterError("Invalid journal sequence")
            view["last_sequence"] = record["seq"]
            kind, data = record.get("kind"), record["data"]
            if kind == "observation":
                view["observation"] = data
            elif kind == "event":
                events.append(data)
            elif kind == "battle_decision":
                view["battle_decision"] = data
            elif kind == "llm_decision":
                view["llm_decision"] = data
            elif kind == "economy_task":
                view["economy_task"] = data
            elif kind == "defense":
                view["defense"] = data
            elif kind in ("run_finished", "run_failed"):
                view["terminal_data"] = data
                view["terminal"] = kind
                if kind == "run_failed":
                    view["failure"] = data.get("error")
    view["events"] = list(events)
    return view


class Center:
    def __init__(self, executable: Path, game_dir: Path, runs_dir: Path):
        self.executable = executable.resolve()
        self.game_dir = game_dir.resolve()
        self.runs_dir = runs_dir.resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.process: subprocess.Popen[bytes] | None = None
        self.current: dict[str, Any] | None = None
        self.requests: dict[str, dict[str, Any]] = {}
        self.control_requests: dict[str, tuple[str, str]] = {}
        self.stopped = False
        self.live_display: LiveDisplay | None = None
        self.maps_lock = threading.Lock()
        self.maps_cache: list[str] | None = None
        self.terrain_cache: dict[str, dict[str, Any]] = {}
        self.terrain_lock = threading.Lock()
        self.oa_reserved = False

    def maps(self, refresh: bool = False) -> dict[str, Any]:
        with self.maps_lock:
            if self.maps_cache is None or refresh:
                try:
                    self.maps_cache = asyncio.run(installed_maps(self.executable, self.game_dir))
                except MCPError as error:
                    raise CenterError(f"Cannot load maps: {error}") from error
            return {"maps": list(self.maps_cache)}

    def map_terrain(self, name: Any) -> dict[str, Any]:
        """Terrain preview for one map, loaded on demand and cached by name.

        OA only exposes a map's elevation through map.info, which needs a
        running match, so this briefly starts a skirmish on the map to read it.
        Guarded so it never overlaps a match or another preview, and the shared
        center lock is not held across the slow OA round-trip.
        """
        if not isinstance(name, str) or not name.strip() or len(name) > 120:
            raise CenterError("Invalid map name")
        name = name.strip()
        with self.terrain_lock:
            cached = self.terrain_cache.get(name)
            if cached is not None:
                return dict(cached)
            with self.lock:
                if self.process is not None and self.process.poll() is None:
                    raise CenterError("A match is running; terrain preview unavailable")
                if self.oa_reserved:
                    raise CenterError("Terrain preview is already loading")
                self.oa_reserved = True
            try:
                terrain = asyncio.run(self._fetch_map_terrain(name))
            except MCPError as error:
                raise CenterError(f"Cannot read map terrain: {error}") from error
            finally:
                with self.lock:
                    self.oa_reserved = False
            self.terrain_cache[name] = terrain
            return dict(terrain)

    async def _fetch_map_terrain(self, name: str) -> dict[str, Any]:
        async with OAClient(self.executable, self.game_dir, 4242) as client:
            await start_skirmish(client, name, select_map=True)
            return terrain_from_map(await client.tool("map.info", {"cell": 64}))

    def llm_profile(self) -> dict[str, Any]:
        path = self.runs_dir / "llm-profile.json"
        if not path.exists():
            return dict(DEFAULT_PROFILE)
        if path.is_symlink() or path.stat().st_size > 4096:
            raise CenterError("Invalid LLM profile file")
        return validate_profile(json.loads(path.read_text(encoding="utf-8")))

    def set_llm_profile(self, data: Any) -> dict[str, Any]:
        with self.lock:
            previous = self.llm_profile()
            if not isinstance(data, dict):
                raise CenterError("Expected LLM profile")
            candidate = validate_profile({**data, "version": previous["version"] + 1})
            write_atomic(self.runs_dir / "llm-profile.json", candidate)
            return candidate

    def start(self, data: Any) -> dict[str, Any]:
        params = run_parameters(data)
        with self.lock:
            previous = self.requests.get(params["request_id"])
            if previous is not None:
                if previous != params:
                    raise CenterError("request_id was already used with different parameters")
                return {"accepted": True, "duplicate": True, "request_id": params["request_id"]}
            if self.process is not None and self.process.poll() is None:
                raise CenterError("A match is already running")
            if self.oa_reserved:
                raise CenterError("A terrain preview is loading; try again shortly")
            if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
                raise CenterError("OA executable is missing or not executable")
            if not (self.game_dir / "totala1.hpi").is_file():
                raise CenterError("Game data is missing totala1.hpi")
            journal = self.runs_dir / f"{params['request_id']}.jsonl"
            log = self.runs_dir / f"{params['request_id']}.log"
            prefix = self.runs_dir / params["request_id"]
            command_path = prefix.with_suffix(".command.json")
            state_path = prefix.with_suffix(".state.json")
            llm_snapshot = prefix.with_suffix(".llm.json")
            if any(path.exists() or path.is_symlink() for path in (journal, log, command_path, state_path, llm_snapshot)):
                raise CenterError("A run with this request_id already exists on disk")
            module = (["autonomind.battle"] if params["scenario"] in ("first-battle", "llm-air-battle") else
                      ["autonomind.baseline", "record"] if params["scenario"] in ("baseline", "llm-baseline", "survival-defense", "survival-offense", "llm-survival-defense", "llm-survival-offense") else
                      ["autonomind.experiment", "record"])
            command = [sys.executable, "-m", *module,
                       "--oa-bin", str(self.executable), "--game-dir", str(self.game_dir),
                       "--output", str(journal), "--seed", str(params["seed"]),
                       "--ticks", str(params["ticks"]), "--chunks", str(params["chunks"]),
                       "--control-prefix", str(prefix)]
            if params["sample_ticks"] is not None:
                command.extend(("--sample-ticks", str(params["sample_ticks"])))
            if params["pace_ms"]:
                command.extend(("--pace-ms", str(params["pace_ms"])))
            if params["map_name"] is not None:
                command.extend(("--map", params["map_name"]))
            if params["scenario"] == "llm-air-battle":
                command.extend(("--knowledge-mode", params["knowledge_mode"]))
            if params['smooth_playback']:
                command.append('--smooth-playback')
            if params["until_game_over"]:
                command.append("--until-game-over")
            if params["scenario"] in ("survival-defense", "survival-offense", "llm-survival-defense", "llm-survival-offense"):
                command.extend(("--survival", params["scenario"].rsplit("-", 1)[1]))
            if params["scenario"] in ("llm-baseline", "llm-air-battle", "llm-survival-defense", "llm-survival-offense"):
                profile = self.llm_profile()
                descriptor = os.open(llm_snapshot, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(descriptor, "w", encoding="utf-8") as target:
                    json.dump(profile, target)
                command.extend(("--llm-profile", str(llm_snapshot)))
            if params["scenario"] == "commander-moves":
                command.extend(("--scenario", str(ROOT / "examples" / "commander-moves.json")))
            display = LiveDisplay() if params['live_view'] else None
            env = os.environ.copy()
            if display:
                env.update(display.environment())
            try:
                with log.open("xb") as output:
                    self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                                    stdout=output, stderr=subprocess.STDOUT,
                                                    start_new_session=True, env=env)
            except BaseException:
                if display:
                    display.close()
                raise
            self.live_display = display
            if display:
                process = self.process
                def release_display() -> None:
                    process.wait()
                    with self.lock:
                        if self.live_display is display:
                            self.live_display = None
                    display.close()
                threading.Thread(target=release_display, daemon=True).start()
            self.current = {"request_id": params["request_id"], "parameters": params,
                            "journal": journal, "log": log, "command": command_path,
                            "control_state": state_path, "control_pending": None, "match_started": False}
            self.requests[params["request_id"]] = params
            self.stopped = False
            return {"accepted": True, "duplicate": False, "request_id": params["request_id"]}

    def status(self) -> dict[str, Any]:
        with self.lock:
            if self.current is None or self.process is None:
                return {"state": "idle", "run": None}
            returncode = self.process.poll()
            try:
                view = journal_view(self.current["journal"])
                view_error = None
                if (view.get('observation') or {}).get('game', {}).get('in_match'):
                    self.current['match_started'] = True
            except (OSError, UnicodeError, CenterError) as error:
                view = {"last_sequence": 0, "observation": None, "events": [],
                        "terminal": None, "failure": None, "battle_decision": None, "terminal_data": None, "llm_decision": None, "economy_task": None}
                view_error = str(error)
            try:
                control = self._control_status()
                control_error = None
            except (OSError, UnicodeError, ValueError) as error:
                control = None
                control_error = str(error)
            if returncode is None:
                state = "running"
            elif self.stopped:
                state = "stopped"
            elif returncode == 0 and view["terminal"] == "run_finished":
                state = "completed"
            else:
                state = "failed"
            return {"state": state, "run": {"request_id": self.current["request_id"],
                    "parameters": self.current["parameters"], "exit_code": returncode,
                    "journal": self.current["journal"].name, "view_error": view_error,
                    "control": control, "control_error": control_error, **view}}

    def _control_status(self) -> dict[str, Any]:
        assert self.current is not None
        state = read_control(self.current["control_state"])
        if state is None:
            state = {"phase": "starting", "tick": None, "ack_id": None,
                     "action": None, "result": None}
        if state.get("phase") not in ("starting", "running", "paused", "stepping", "finished", "failed"):
            raise CenterError("Invalid control phase")
        pending = self.current["control_pending"]
        if pending and state.get("ack_id") == pending["request_id"]:
            pending = None
            self.current["control_pending"] = None
        return {**state, "pending": pending}

    def control(self, data: Any) -> dict[str, Any]:
        if not isinstance(data, dict) or set(data) != {"run_id", "request_id", "action"}:
            raise CenterError("Expected run_id, request_id and action")
        try:
            run_id, request_id = str(uuid.UUID(data["run_id"])), str(uuid.UUID(data["request_id"]))
        except (ValueError, TypeError, AttributeError) as error:
            raise CenterError("Control IDs must be UUIDs") from error
        action = data["action"]
        if action not in ("pause", "resume", "step"):
            raise CenterError("Unknown control action")
        with self.lock:
            previous = self.control_requests.get(request_id)
            if previous is not None:
                if previous != (run_id, action):
                    raise CenterError("request_id was already used for a different control")
                return {"accepted": True, "duplicate": True, "request_id": request_id}
            if self.current is None or self.process is None or self.process.poll() is not None:
                raise CenterError("No active match")
            if self.current["request_id"] != run_id:
                raise CenterError("Control request refers to a different match")
            state = self._control_status()
            if state["pending"]:
                raise CenterError("Another control request is pending")
            phase = state["phase"]
            if not ((action == "pause" and phase == "running") or
                    (action in ("resume", "step") and phase == "paused")):
                raise CenterError("Control is unavailable in the current phase")
            command = {"request_id": request_id, "action": action}
            write_atomic(self.current["command"], command)
            self.current["control_pending"] = command
            self.control_requests[request_id] = (run_id, action)
            return {"accepted": True, "duplicate": False, "request_id": request_id}

    def list_runs(self) -> list[dict[str, Any]]:
        runs = []
        for path in self.runs_dir.glob("*.jsonl"):
            try:
                run_id = str(uuid.UUID(path.stem))
                if path.stem != run_id or path.is_symlink() or not path.is_file():
                    continue
                runs.append({"request_id": run_id, "modified": path.stat().st_mtime})
            except (ValueError, OSError):
                continue
        return sorted(runs, key=lambda item: item["modified"], reverse=True)[:100]

    def history(self, run_id: str, after: int) -> dict[str, Any]:
        try:
            run_id = str(uuid.UUID(run_id))
        except (ValueError, TypeError, AttributeError) as error:
            raise CenterError("Invalid run ID") from error
        if after < 0:
            raise CenterError("Invalid sequence")
        return {"request_id": run_id, **history_page(self.runs_dir / f"{run_id}.jsonl", after)}

    def stop(self) -> bool:
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                return False
            self.stopped = True
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return False
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait()
            return True

    def live_frame(self) -> bytes:
        with self.lock:
            display = self.live_display
            active = self.process is not None and self.process.poll() is None
        if not display or not active:
            raise LiveError('No live video for the current run')
        return display.frame()

    def move_camera(self, data: Any) -> dict[str, bool]:
        if not isinstance(data, dict):
            raise CenterError('Invalid camera gesture')
        if set(data) == {'direction'} and data['direction'] in ('left', 'right', 'up', 'down', 'zoom-in', 'zoom-out'):
            gesture = [data['direction']]
        elif (set(data) == {'dx', 'dy'} and all(type(data[k]) is int and -300 <= data[k] <= 300 for k in ('dx', 'dy'))
              and (data['dx'] or data['dy'])):
            gesture = ['pan', str(data['dx']), str(data['dy'])]
        else:
            raise CenterError('Invalid camera gesture')
        with self.lock:
            display = self.live_display
            if not display or not self.process or self.process.poll() is not None or not self.current:
                raise CenterError('No live match')
            if not self.current.get('match_started'):
                raise CenterError('The match has not started')
        env = os.environ.copy()
        env.update(display.environment())
        env['DISPLAY'] = display.display
        with display.camera_lock:
            if not display.process or display.process.poll() is not None:
                raise CenterError('Live display is not running')
            try:
                result = subprocess.run([sys.executable, '-m', 'autonomind.camera', *gesture],
                                        cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
            except subprocess.TimeoutExpired as error:
                raise CenterError('Camera control timed out') from error
        if result.returncode:
            raise CenterError('Camera control is unavailable')
        return {'accepted': True}


class Handler(BaseHTTPRequestHandler):
    server: CenterServer

    def send_json(self, status: int, data: dict[str, Any]) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def valid_host_and_origin(self) -> bool:
        host = self.headers.get("Host", "")
        if host not in self.server.allowed_hosts:
            self.send_json(400, {"error": "Invalid Host"})
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin not in self.server.allowed_origins:
            self.send_json(403, {"error": "Invalid Origin"})
            return False
        return True

    def authorized(self) -> bool:
        if not self.valid_host_and_origin():
            return False
        if not secrets.compare_digest(self.headers.get("X-Autonomind-Token", ""), self.server.token):
            self.send_json(401, {"error": "Invalid token"})
            return False
        return True

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        assets = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/center.css": ("center.css", "text/css; charset=utf-8"),
                  "/center.js": ("center.js", "text/javascript; charset=utf-8"),
                  "/unit-names.json": ("unit-names.json", "application/json; charset=utf-8")}
        if self.path in assets:
            if not self.valid_host_and_origin():
                return
            filename, content_type = assets[self.path]
            try:
                payload = (WEB / filename).read_bytes()
            except OSError:
                self.send_json(500, {"error": "UI asset unavailable"})
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(payload)
            return
        if not self.authorized():
            return
        try:
            if self.path == '/api/v1/live-frame':
                frame = self.server.center.live_frame()
                self.send_response(200)
                self.send_header('Content-Type', 'image/png')
                self.send_header('Content-Length', str(len(frame)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                self.wfile.write(frame)
                return
            if self.path == "/api/v1/status":
                result = self.server.center.status()
            elif self.path in ("/api/v1/maps", "/api/v1/maps?refresh=1"):
                result = self.server.center.maps(refresh=parsed.query == "refresh=1")
            elif parsed.path == "/api/v1/maps/terrain":
                query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
                if set(query) != {"name"} or len(query.get("name", [])) != 1:
                    raise CenterError("Expected a map name")
                result = self.server.center.map_terrain(query["name"][0])
            elif self.path == "/api/v1/runs":
                result = {"runs": self.server.center.list_runs()}
            elif self.path == "/api/v1/llm/profile":
                result = self.server.center.llm_profile()
            elif parsed.path == "/api/v1/history":
                query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
                if set(query) != {"run_id", "after"} or any(len(value) != 1 for value in query.values()):
                    raise CenterError("Expected run_id and after")
                result = self.server.center.history(query["run_id"][0], int(query["after"][0]))
            else:
                self.send_json(404, {"error": "Not found"})
                return
            self.send_json(200, result)
        except (OSError, UnicodeError, ValueError) as error:
            self.send_json(500, {"error": str(error)})

    def do_POST(self) -> None:
        if not self.authorized():
            return
        if self.path not in ("/api/v1/runs", "/api/v1/stop", "/api/v1/control", "/api/v1/llm/profile", "/api/v1/llm/models", "/api/v1/llm/probe", "/api/v1/camera"):
            self.send_json(404, {"error": "Not found"})
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise CenterError("Content-Type must be application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 4096:
                raise CenterError("Invalid request body size")
            data = json.loads(self.rfile.read(length))
            if self.path == "/api/v1/runs":
                result = self.server.center.start(data)
            elif self.path == '/api/v1/camera':
                result = self.server.center.move_camera(data)
            elif self.path == "/api/v1/control":
                result = self.server.center.control(data)
            elif self.path == "/api/v1/llm/profile":
                result = self.server.center.set_llm_profile(data)
            elif self.path == "/api/v1/llm/models":
                result = {"models": llm_models(validate_profile(data))}
            elif self.path == "/api/v1/llm/probe":
                profile = validate_profile(data)
                result_plan, metrics = llm_plan(profile, {"tick": 0, "economy": {}, "own_types": {"ARMCOM": 1},
                                                         "visible_enemy_types": {}, "radar_contacts": 0,
                                                         "tasks": {}, "current": {"attack_group": 3, "factory_queue": 3, "max_builders": 2}})
                result = {"plan": result_plan, "metrics": metrics}
            else:
                if data != {}:
                    raise CenterError("Stop takes an empty JSON object")
                result = {"stopped": self.server.center.stop()}
            self.send_json(200, result)
        except (OSError, ValueError, UnicodeError) as error:
            self.send_json(400, {"error": str(error)})


class CenterServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, host: str, port: int, center: Center, token: str,
                 tls_cert: Path | None, tls_key: Path | None):
        super().__init__((host, port), Handler)
        self.center = center
        self.token = token
        self.scheme = "https" if tls_cert is not None else "http"
        self.allowed_hosts = {f"{host}:{port}"}
        if host == "127.0.0.1":
            self.allowed_hosts.add(f"localhost:{port}")
        self.allowed_origins = {f"{self.scheme}://{name}" for name in self.allowed_hosts}
        if tls_cert is not None and tls_key is not None:
            try:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                context.load_cert_chain(str(tls_cert), str(tls_key))
                self.socket = context.wrap_socket(self.socket, server_side=True)
            except BaseException:
                self.server_close()
                raise


def load_token(path: Path) -> str:
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise CenterError("Token file permissions must disallow group and other access")
    token = path.read_text(encoding="ascii").strip()
    if not 32 <= len(token) <= 256 or any(not (c.isalnum() or c in "-_") for c in token):
        raise CenterError("Token must contain 32–256 ASCII letters, digits, hyphens or underscores")
    return token


def terminate_server(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oa-bin", type=Path, required=True)
    parser.add_argument("--game-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/center"))
    parser.add_argument("--host", default="127.0.0.1", help="IPv4 bind address; non-loopback requires HTTPS and a token file")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tls-cert", type=Path)
    parser.add_argument("--tls-key", type=Path)
    parser.add_argument("--token-file", type=Path, help="Private file containing the API token")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        host = ipaddress.IPv4Address(args.host)
    except ipaddress.AddressValueError:
        parser.error("--host must be a specific IPv4 address")
    if host.is_unspecified or host.is_multicast:
        parser.error("--host must be a specific unicast IPv4 address")
    if (args.tls_cert is None) != (args.tls_key is None):
        parser.error("--tls-cert and --tls-key must be supplied together")
    if not host.is_loopback and (not args.tls_cert or not args.token_file):
        parser.error("A non-loopback host requires HTTPS and --token-file")
    try:
        center = Center(args.oa_bin, args.game_dir, args.runs_dir)
        token = load_token(args.token_file) if args.token_file else secrets.token_urlsafe(32)
        server = CenterServer(str(host), args.port, center, token, args.tls_cert, args.tls_key)
        print(f"Command center: {server.scheme}://{host}:{server.server_address[1]}/", flush=True)
        if args.token_file is None:
            print(f"X-Autonomind-Token: {server.token}", flush=True)
        previous_sigterm = signal.signal(signal.SIGTERM, terminate_server)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            center.stop()
            signal.signal(signal.SIGTERM, previous_sigterm)
        return 0
    except (OSError, UnicodeError, CenterError) as error:
        print(f"center: failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

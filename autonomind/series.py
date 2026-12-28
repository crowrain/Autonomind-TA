"""Series manifest and the sequential, crash-resilient paired-match runner.

The runner implements the migration plan stage 1 queue: one active match at
a time, the manifest persisted before every start, resume after a crash, a
fresh ``run_id`` for every retry and failed attempts kept for the record.
It never stops a foreign match and never starts a second match while another
is active; when the command center shows a foreign run, the runner waits.

A match whose ``request_id`` appears in this series' attempt history is the
series' own match even if the attempt that started it already ended (for
example because a center outage lost track of it): the runner waits for it
under the match timeout and stops it at the limit, so a stuck match cannot
block the queue forever.  A failure that happens before the center accepted
the start is a technical failure of the queue (center outage, rejection): it
is kept for the record but does not consume the attempt budget, and a run of
consecutive technical failures stops the series with a note instead of
spinning.  Time-limit outcomes stay ``limit`` and are never counted as wins
or losses.

Outputs live in the state directory: ``manifest.json`` (series manifest,
written before each start), ``attempts.jsonl`` (append-only attempt log),
``runs.csv`` and ``summary.md`` (regenerated after every attempt).  Source
journals stay in the stand storage; the manifest references them by path and
SHA-256.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .analyze import analyze_journal
from .journal import JournalError

# Frozen settings of the v1 baseline series, matching the historical control
# runs (Ice Scream rev14/15): until game_over with the OA emergency fuse,
# 120-tick samples, no pace delay, knowledge base on.
FROZEN_SETTINGS = {
    "ticks": 15000,
    "chunks": 1,
    "sample_ticks": 120,
    "pace_ms": 0,
    "until_game_over": True,
    "knowledge_mode": "on",
    "enemy": "Computer (Core)",
    "sim_speed": "OA default; фактическая скорость фиксируется в журнале (observation.game.speed)",
}

# Generation parameters are constants of autonomind/llm.py plan(); they are
# recorded here because journals do not contain them.
GENERATION_PARAMETERS = {
    "temperature": 0,
    "max_tokens": 1024,
    "response_format": "json_object",
    "source": "константы autonomind/llm.py plan() на текущую версию кода",
}

DEFAULT_MAPS = ["Ice Scream", "The Barrier Reef", "The Pass"]
DEFAULT_SEEDS = [4242, 4243, 4244, 4245, 4246]
DEFAULT_MODES = ["fixed", "llm"]
DECIDED_OUTCOMES = ("won", "lost")
# Consecutive queue-level failures (center unreachable, start rejected) after
# which the series stops instead of retrying: the center is most likely down
# and no match can make progress.  The state stays resumable.
MAX_CONSECUTIVE_TECHNICAL_FAILURES = 6


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_pairs(maps: list[str], seeds: list[int], modes: list[str]) -> list[dict[str, Any]]:
    """Pairs ordered map-major, seed-minor; mode order alternates per pair."""
    pairs = []
    index = 0
    for map_name in maps:
        for seed in seeds:
            order = modes if index % 2 == 0 else list(reversed(modes))
            pairs.append({"pair_id": f"P{index + 1:03d}", "map": map_name, "seed": seed,
                          "modes": order})
            index += 1
    return pairs


def git_version(repo: Path) -> str | None:
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                                  capture_output=True, text=True, timeout=10)
        if revision.returncode != 0:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                               capture_output=True, text=True, timeout=10)
        suffix = "-dirty" if dirty.returncode == 0 and dirty.stdout.strip() else ""
        return revision.stdout.strip()[:12] + suffix
    except (OSError, subprocess.SubprocessError):
        return None


class CenterClient:
    """Minimal HTTP client for the command center API (self-signed TLS)."""

    def __init__(self, base_url: str, token: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.context = ssl.create_default_context()
        self.context.check_hostname = False
        self.context.verify_mode = ssl.CERT_NONE

    def call(self, method: str, path: str, data: dict[str, Any] | None = None) -> Any:
        request = urllib.request.Request(self.base_url + path, method=method,
                                         headers={"X-Autonomind-Token": self.token})
        if data is not None:
            request.add_header("Content-Type", "application/json")
            request.data = json.dumps(data).encode("utf-8")
        with urllib.request.urlopen(request, context=self.context,
                                    timeout=self.timeout) as response:
            return json.loads(response.read())

    def status(self) -> dict[str, Any]:
        return self.call("GET", "/api/v1/status")

    def maps(self) -> list[str]:
        return self.call("GET", "/api/v1/maps").get("maps") or []

    def llm_profile(self) -> dict[str, Any]:
        return self.call("GET", "/api/v1/llm/profile")

    def probe_llm(self) -> dict[str, Any]:
        return self.call("POST", "/api/v1/llm/probe", self.llm_profile())

    def start(self, parameters: dict[str, Any]) -> dict[str, Any]:
        return self.call("POST", "/api/v1/runs", parameters)

    def stop(self) -> dict[str, Any]:
        return self.call("POST", "/api/v1/stop", {})


class SeriesRunner:
    """Sequential queue over the pair list with persistent state."""

    def __init__(self, state_dir: Path, client: CenterClient, runs_dir: Path, *,
                 scenario: str = "offense", maps: list[str] | None = None,
                 seeds: list[int] | None = None, modes: list[str] | None = None,
                 max_attempts: int = 3, match_timeout_minutes: int = 120,
                 poll_seconds: int = 30, engine_repo: Path | None = None,
                 max_technical_failures: int = MAX_CONSECUTIVE_TECHNICAL_FAILURES,
                 sleep: Callable[[float], None] = time.sleep,
                 logger: Callable[[str], None] = print):
        if scenario not in ("offense", "defense"):
            raise ValueError("scenario must be offense or defense")
        self.state_dir = state_dir
        self.client = client
        self.runs_dir = runs_dir
        self.scenario = scenario
        self.maps = maps or list(DEFAULT_MAPS)
        self.seeds = seeds or list(DEFAULT_SEEDS)
        self.modes = modes or list(DEFAULT_MODES)
        self.max_attempts = max(1, max_attempts)
        self.match_timeout = match_timeout_minutes * 60
        self.poll_seconds = max(1, poll_seconds)
        self.max_technical_failures = max(1, max_technical_failures)
        self.engine_repo = engine_repo
        self.sleep = sleep
        self.log = logger
        self.manifest_path = state_dir / "manifest.json"
        self.attempts_path = state_dir / "attempts.jsonl"
        self.pause_path = state_dir / "PAUSE"

    # ------------------------------------------------------------ persistence
    def _write_manifest(self) -> None:
        self.manifest["updated_at"] = utc_now()
        temporary = self.manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
        temporary.replace(self.manifest_path)

    def _append_attempt_log(self, record: dict[str, Any]) -> None:
        with self.attempts_path.open("a", encoding="utf-8") as target:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _load(self) -> None:
        self._code_version = git_version(Path(__file__).resolve().parents[1])
        self._engine_code_version = (git_version(self.engine_repo) if self.engine_repo
                                     else self._code_version)
        if self.manifest_path.is_file():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        else:
            self.manifest = None
        if self.manifest is None:
            self._create_manifest()
        self._write_manifest()

    def _create_manifest(self) -> None:
        pairs = build_pairs(self.maps, self.seeds, self.modes)
        runs = []
        for pair in pairs:
            for order, mode in enumerate(pair["modes"]):
                runs.append({"run_key": f"{pair['pair_id']}-{mode}", "pair_id": pair["pair_id"],
                             "map": pair["map"], "seed": pair["seed"], "mode": mode,
                             "mode_order": order, "scenario": self.scenario,
                             "status": "pending", "attempts": [],
                             "outcome": None, "final_tick": None,
                             "journal": None, "journal_sha256": None})
        self.manifest = {
            "series_id": self.state_dir.name,
            "kind": "pilot",
            "version": "v1",
            "scenario": self.scenario,
            "created_at": utc_now(),
            "updated_at": None,
            "engine_code_version_at_start": self._engine_code_version,
            "protocol": {
                "maps": self.maps, "seeds": self.seeds, "modes": self.modes,
                "pair_order": "map-major, seed-minor; порядок режимов внутри пары чередуется",
                "frozen_settings": dict(FROZEN_SETTINGS),
                "generation_parameters": dict(GENERATION_PARAMETERS),
                "limits": {"match_timeout_minutes": self.match_timeout // 60,
                           "max_attempts_per_run": self.max_attempts,
                           "emergency_tick_fuse": 10_000_000,
                           "note": "обрыв или лимит не считаются победой или поражением"},
            },
            "availability": {"checked_at": None, "maps": {}, "llm": None,
                             "arm": {"status": "не проверено до первого матча; "
                                      "SIDE0 ARM подтверждается журналом первого матча"},
                             "notes": []},
            "runs": runs,
            "summary": None,
        }

    # ------------------------------------------------------------- availability
    def check_availability(self) -> None:
        availability = self.manifest["availability"]
        availability["checked_at"] = utc_now()
        available_maps = set()
        try:
            available_maps = set(self.client.maps())
        except (OSError, urllib.error.URLError, ValueError) as error:
            availability["notes"].append(f"список карт недоступен: {error}")
        for map_name in self.maps:
            availability["maps"][map_name] = map_name in available_maps
        try:
            profile = self.client.llm_profile()
            probe = self.client.probe_llm()
            availability["llm"] = {"available": True, "profile": profile,
                                   "probe_latency_ms": (probe.get("metrics") or {}).get("latency_ms")}
        except (OSError, urllib.error.URLError, ValueError) as error:
            availability["llm"] = {"available": False, "error": str(error)}
        self._write_manifest()

    # ------------------------------------------------------------------ waiting
    def _status_safe(self, grace_seconds: float = 900.0) -> dict[str, Any]:
        """Center status tolerant of brief outages (for example a restart).

        A connection error must not fail an attempt; the runner waits while
        the center comes back and only gives up after a long grace period.
        """
        deadline = time.monotonic() + grace_seconds
        last_error: Exception | None = None
        while True:
            try:
                return self.client.status()
            except (OSError, urllib.error.URLError, ValueError) as error:
                last_error = error
                if time.monotonic() > deadline:
                    raise
                self.log(f"центр временно недоступен ({error}); повтор через {self.poll_seconds} с")
                self.sleep(self.poll_seconds)

    def _wait_for_idle(self) -> None:
        """Wait while the center runs any match.

        Before its own POST no run of this runner can be active, so a running
        match is either foreign or one this series started earlier and lost
        track of (a center outage, a failed attempt).  A foreign match is
        never stopped; the runner waits (protocol).  An own match (its id is
        in the attempt history) is waited under the match timeout and stopped
        at the limit with ownership verified by the request id, so a stuck
        match cannot block the queue forever.
        """
        own_ids = self._own_run_ids()
        waited_since = None
        while True:
            status = self._status_safe()
            if status.get("state") != "running":
                return
            request_id = (status.get("run") or {}).get("request_id")
            if request_id in own_ids:
                now = time.monotonic()
                if waited_since is None:
                    waited_since = now
                    self.log(f"центр занят своим забытым матчем {request_id}; "
                             f"ожидание с лимитом {self.match_timeout // 60} мин")
                elif now - waited_since > self.match_timeout:
                    self.log(f"свой забытый матч {request_id} ждал дольше лимита "
                             f"{self.match_timeout // 60} мин; останавливаю "
                             "(владение подтверждено request_id)")
                    self._stop_own_run(request_id)
                    self.manifest.setdefault("incidents", []).append({
                        "at": utc_now(),
                        "note": f"остановлен свой забытый матч {request_id} "
                                f"по лимиту ожидания ({self.match_timeout // 60} мин)"})
                    self._write_manifest()
            else:
                waited_since = None
                self.log(f"центр занят чужим матчем {request_id}; "
                         "ожидание (не вмешиваемся)")
            self.sleep(self.poll_seconds)

    def _own_run_ids(self) -> set[str]:
        """Run ids this series started at some point (attempt history).

        A UUID collision between a series attempt and a foreign match is not
        a realistic scenario; the attempt history is the ownership record.
        """
        ids: set[str] = set()
        for run in self.manifest.get("runs") or []:
            for attempt in run.get("attempts") or []:
                run_id = attempt.get("run_id")
                if run_id:
                    ids.add(run_id)
        return ids

    @staticmethod
    def _decisive_attempts(run: dict[str, Any]) -> int:
        """Attempts that actually reached a match (technical failures excluded).

        A technical failure never started a match (the center was unreachable
        or rejected the start); it is kept for the record but must not
        consume the retry budget of the pair.
        """
        return sum(1 for item in run.get("attempts") or []
                   if not item.get("technical_failure"))

    def _wait_for_pause(self) -> None:
        while self.pause_path.exists():
            self.log(f"пауза: {self.pause_path} существует; ожидание перед следующим матчем")
            self.sleep(self.poll_seconds)

    # ------------------------------------------------------------------- attempt
    def _journal_path(self, run_id: str) -> Path:
        return self.runs_dir / f"{run_id}.jsonl"

    def _journal_complete(self, path: Path) -> bool:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        kinds = []
        try:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        kinds.append(json.loads(line).get("kind"))
        except (json.JSONDecodeError, OSError):
            return False
        return bool(kinds) and kinds[-1] in ("run_finished", "run_failed")

    def _adopt_journal(self, run_id: str) -> dict[str, Any] | None:
        """Analyze the journal of an attempt if it is complete on disk."""
        path = self._journal_path(run_id)
        if not self._journal_complete(path):
            return None
        sidecar = {"run_id": run_id,
                   "code_version": self._code_version,
                   "engine_code_version": self._engine_code_version}
        try:
            result = analyze_journal(path, sidecar=sidecar)
        except (JournalError, OSError):
            return None
        return {"analysis": result,
                "journal": str(path),
                "journal_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def _run_attempt(self, run: dict[str, Any], attempt_number: int) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        attempt = {"attempt": attempt_number, "run_id": run_id,
                   "started_at": utc_now(), "finished_at": None,
                   "status": "started", "outcome": None, "final_tick": None,
                   "journal": None, "journal_sha256": None, "error": None}
        # The manifest is persisted before the match starts (plan requirement).
        run["attempts"].append(attempt)
        run["status"] = "running"
        self.manifest["active_request_id"] = run_id
        self._write_manifest()
        self._append_attempt_log({"event": "attempt_started", "run_key": run["run_key"],
                                  **attempt})
        scenario = f"{'llm-' if run['mode'] == 'llm' else ''}survival-{self.scenario}"
        parameters = {"request_id": run_id, "seed": run["seed"],
                      "ticks": FROZEN_SETTINGS["ticks"], "chunks": FROZEN_SETTINGS["chunks"],
                      "scenario": scenario, "map_name": run["map"],
                      "until_game_over": FROZEN_SETTINGS["until_game_over"],
                      "sample_ticks": FROZEN_SETTINGS["sample_ticks"],
                      "pace_ms": FROZEN_SETTINGS["pace_ms"],
                      "knowledge_mode": FROZEN_SETTINGS["knowledge_mode"]}
        started = time.monotonic()
        match_accepted = False
        # Recompute the engine version per attempt to detect mid-series drift.
        self._engine_code_version = (git_version(self.engine_repo) if self.engine_repo
                                     else self._code_version)
        try:
            self._wait_for_idle()
            self._wait_for_pause()
            response = self._start_with_wait(parameters, run_id)
            if not response.get("accepted"):
                raise RuntimeError(f"центр не принял запуск: {response}")
            match_accepted = True
            self.manifest["active_request_id"] = run_id
            self._write_manifest()
            self.log(f"матч запущен: {run['run_key']} run_id={run_id}")
            # Wait until our run becomes visible as active in the center status.
            grace_deadline = time.monotonic() + 180
            while True:
                status = self._status_safe()
                current = status.get("run") or {}
                if current.get("request_id") == run_id and status.get("state") == "running":
                    break
                if time.monotonic() > grace_deadline:
                    raise RuntimeError("матч не появился в статусе центра в течение 180 с")
                self.sleep(self.poll_seconds)
            # Poll until our run leaves the running state.
            while True:
                status = self._status_safe()
                current = status.get("run") or {}
                if current.get("request_id") == run_id and status.get("state") == "running":
                    if time.monotonic() - started > self.match_timeout:
                        self._stop_own_run(run_id)
                        attempt["status"] = "timed_out"
                        attempt["error"] = (f" превышен лимит {self.match_timeout // 60} мин; "
                                            "свой матч остановлен")
                        break
                    self.sleep(self.poll_seconds)
                    continue
                if current.get("request_id") != run_id and status.get("state") == "running":
                    # A foreign match started after ours ended or instead of it.
                    self.log(f"центр перешёл на чужой матч {current.get('request_id')}; "
                             "завершаю попытку по журналу")
                break
            adopted = self._adopt_journal(run_id)
            if adopted is not None:
                analysis = adopted["analysis"]
                attempt["status"] = "completed"
                attempt["outcome"] = analysis["outcome"]
                attempt["final_tick"] = analysis["result"]["final_tick"]
                attempt["journal"] = adopted["journal"]
                attempt["journal_sha256"] = adopted["journal_sha256"]
                attempt["analysis"] = analysis
                run["outcome"] = analysis["outcome"]
                run["final_tick"] = analysis["result"]["final_tick"]
                run["journal"] = adopted["journal"]
                run["journal_sha256"] = adopted["journal_sha256"]
                self._check_frozen(run, attempt, analysis)
                if analysis["outcome"] == "interrupted":
                    # An engine interruption is kept for the record; the queue
                    # resumes with a fresh run_id while attempts remain.  The
                    # pair stays undecided until a retry decides it.
                    run["status"] = ("retry"
                                     if self._decisive_attempts(run) < self.max_attempts
                                     else "failed")
                    self.log(f"обрыв в {run['run_key']} (попытка {attempt_number}); "
                             + ("повтор с новым run_id" if run["status"] == "retry"
                                else "попытки исчерпаны"))
                else:
                    run["status"] = "complete"
            elif attempt["status"] == "timed_out":
                # The watchdog stopped our own run at the emergency limit.
                # A time limit is not a win and not a loss; the attempt keeps
                # its record and the pair stays undecided.
                attempt["outcome"] = "limit"
                run["outcome"] = "limit"
                path = self._journal_path(run_id)
                if path.is_file():
                    attempt["journal"] = str(path)
                    attempt["journal_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                run["status"] = ("retry"
                                 if self._decisive_attempts(run) < self.max_attempts
                                 else "failed")
            else:
                attempt["status"] = "failed"
                attempt["error"] = "журнал отсутствует или неполный"
                path = self._journal_path(run_id)
                if path.is_file():
                    attempt["journal"] = str(path)
                    attempt["journal_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                run["status"] = ("retry"
                                 if self._decisive_attempts(run) < self.max_attempts
                                 else "failed")
        except (OSError, urllib.error.URLError, RuntimeError, ValueError) as error:
            attempt["status"] = "failed"
            attempt["error"] = str(error)[:500]
            if not match_accepted:
                # The match never reached the center: a technical failure of
                # the queue (center outage, rejection), not a match attempt.
                # Kept for the record; the attempt budget is untouched.
                attempt["technical_failure"] = True
                run["status"] = "retry"
                self.log(f"технический сбой до старта матча {run['run_key']}: {error}")
            else:
                run["status"] = ("retry"
                                 if self._decisive_attempts(run) < self.max_attempts
                                 else "failed")
                self.log(f"сбой попытки {run['run_key']}: {error}")
        attempt["finished_at"] = utc_now()
        attempt["duration_s"] = round(time.monotonic() - started, 1)
        self.manifest.pop("active_request_id", None)
        self._write_manifest()
        self._append_attempt_log({"event": "attempt_finished", "run_key": run["run_key"],
                                  **{key: value for key, value in attempt.items()
                                     if key != "analysis"}})
        return attempt

    def _check_frozen(self, run: dict[str, Any], attempt: dict[str, Any],
                      analysis: dict[str, Any]) -> None:
        """Flag drift from the frozen environment (protocol: freeze settings).

        A drifted pair must be repeated; the flag records the drift instead of
        silently mixing environments inside one series.
        """
        metadata = analysis.get("metadata") or {}
        profile = metadata.get("llm_profile") or {}
        frozen = ((self.manifest.get("availability") or {}).get("llm") or {}).get("profile") or {}
        if run["mode"] == "llm" and frozen and profile.get("version") != frozen.get("version"):
            attempt["profile_mismatch"] = {"expected_version": frozen.get("version"),
                                           "actual_version": profile.get("version")}
            self.log(f"внимание: профиль LLM изменился в {run['run_key']}: "
                     f"{frozen.get('version')} -> {profile.get('version')}; пару нужно повторить")
        start_version = self.manifest.get("engine_code_version_at_start")
        if start_version and self._engine_code_version != start_version:
            attempt["engine_drift"] = {"series_start": start_version,
                                       "attempt": self._engine_code_version}
            self.log(f"внимание: версия кода движка изменилась в {run['run_key']}: "
                     f"{start_version} -> {self._engine_code_version}; пару нужно повторить")

    def _start_with_wait(self, parameters: dict[str, Any], run_id: str) -> dict[str, Any]:
        """POST the run; if a foreign match grabbed the center first, wait and retry."""
        for _ in range(60):
            try:
                return self.client.start(parameters)
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:300]
                if "already running" in detail:
                    self.log(f"центр занят; повторная попытка запуска {run_id}")
                    self._wait_for_idle()
                    self.sleep(self.poll_seconds)
                    continue
                raise RuntimeError(f"центр отклонил запуск: {detail}") from error
        raise RuntimeError(f"центр не освободился для запуска {run_id}")

    def _stop_own_run(self, run_id: str) -> None:
        """Stop only the run we started; verify ownership first."""
        try:
            status = self.client.status()
            current = status.get("run") or {}
            if current.get("request_id") == run_id:
                self.client.stop()
                self.log(f"остановлен свой матч по тайм-ауту: {run_id}")
        except (OSError, urllib.error.URLError, ValueError) as error:
            self.log(f"не удалось остановить свой матч {run_id}: {error}")

    # --------------------------------------------------------------------- main
    def run(self, limit: int | None = None) -> None:
        self._load()
        self.resume_pending()
        self.check_availability()
        availability = self.manifest["availability"]
        started_count = 0
        consecutive_technical = 0
        series_stopped = False
        for run in self.manifest["runs"]:
            if limit is not None and started_count >= limit:
                break
            if run["status"] in ("complete", "failed", "unavailable"):
                continue
            map_ok = availability["maps"].get(run["map"], False)
            if not map_ok:
                run["status"] = "unavailable"
                run["outcome"] = None
                self.manifest["availability"]["notes"].append(
                    f"карта недоступна: {run['map']} ({run['run_key']})")
                self._write_manifest()
                self.log(f"пропуск {run['run_key']}: карта {run['map']} недоступна")
                continue
            if run["mode"] == "llm" and not (availability["llm"] or {}).get("available"):
                run["status"] = "unavailable"
                self.manifest["availability"]["notes"].append(
                    f"LLM недоступен: {run['run_key']} помечен явно")
                self._write_manifest()
                self.log(f"пропуск {run['run_key']}: LLM недоступен")
                continue
            attempt_number = len(run["attempts"]) + 1
            while (run["status"] not in ("complete", "failed")
                   and self._decisive_attempts(run) < self.max_attempts):
                self._run_attempt(run, attempt_number)
                attempt_number = len(run["attempts"]) + 1
                self._regenerate_outputs()
                last_attempt = run["attempts"][-1]
                if last_attempt.get("technical_failure"):
                    consecutive_technical += 1
                    if consecutive_technical >= self.max_technical_failures:
                        note = (f"серия приостановлена: {consecutive_technical} "
                                "технических сбоев подряд (центр, вероятно, "
                                "недоступен); попытки сохранены, повторный "
                                "запуск продолжит с этого места")
                        self.manifest.setdefault("incidents", []).append(
                            {"at": utc_now(), "note": note})
                        self._write_manifest()
                        self.log(note)
                        series_stopped = True
                        break
                else:
                    consecutive_technical = 0
            if series_stopped:
                break
            if run["status"] == "retry":
                run["status"] = "failed"
            started_count += 1
        self._regenerate_outputs()
        if series_stopped:
            self.log("серия остановлена (центр недоступен); итог — в summary.md")
        else:
            self.log("серия обработана; итог — в summary.md")

    def resume_pending(self) -> None:
        """Adopt or fail an attempt that was running when the process died."""
        active = self.manifest.get("active_request_id")
        if not active:
            return
        run = next((item for item in self.manifest["runs"]
                    if any(attempt["run_id"] == active for attempt in item["attempts"])), None)
        if run is None:
            self.manifest.pop("active_request_id", None)
            self._write_manifest()
            return
        attempt = next(item for item in run["attempts"] if item["run_id"] == active)
        adopted = self._adopt_journal(active)
        if adopted is not None:
            analysis = adopted["analysis"]
            attempt.update({"status": "completed", "outcome": analysis["outcome"],
                            "final_tick": analysis["result"]["final_tick"],
                            "journal": adopted["journal"],
                            "journal_sha256": adopted["journal_sha256"],
                            "finished_at": attempt.get("finished_at") or utc_now()})
            run.update({"outcome": analysis["outcome"], "final_tick": analysis["result"]["final_tick"],
                        "journal": adopted["journal"], "journal_sha256": adopted["journal_sha256"],
                        "status": "complete"})
        else:
            attempt.update({"status": "interrupted", "finished_at": attempt.get("finished_at") or utc_now(),
                            "error": "процесс раннера прерван; журнал неполный"})
            run["status"] = "retry"
        self.manifest.pop("active_request_id", None)
        self._write_manifest()
        self._append_attempt_log({"event": "attempt_resumed", "run_key": run["run_key"], **attempt})

    # ----------------------------------------------------------------- outputs
    def _regenerate_outputs(self) -> None:
        self._write_runs_csv()
        self._write_summary()
        self._write_manifest()

    def _write_runs_csv(self) -> None:
        columns = ["pair_id", "map", "seed", "scenario", "mode", "mode_order", "attempt",
                   "run_id", "attempt_status", "outcome", "final_tick", "mbo_entries",
                   "error_entries_total", "started_at", "finished_at", "duration_s",
                   "journal", "journal_sha256", "code_version", "engine_code_version", "error"]
        path = self.state_dir / "runs.csv"
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=columns)
            writer.writeheader()
            for run in self.manifest["runs"]:
                for attempt in run["attempts"]:
                    analysis = attempt.get("analysis") or {}
                    task_errors = analysis.get("task_errors") or {}
                    writer.writerow({
                        "pair_id": run["pair_id"], "map": run["map"], "seed": run["seed"],
                        "scenario": run["scenario"], "mode": run["mode"],
                        "mode_order": run["mode_order"], "attempt": attempt["attempt"],
                        "run_id": attempt["run_id"], "attempt_status": attempt["status"],
                        "outcome": attempt.get("outcome") or "",
                        "final_tick": attempt.get("final_tick") if attempt.get("final_tick") is not None else "",
                        "mbo_entries": ((task_errors.get("entries") or {}).get("missing_build_order", 0)
                                        if attempt.get("outcome") else ""),
                        "error_entries_total": (sum((task_errors.get("entries") or {}).values())
                                                if attempt.get("outcome") else ""),
                        "started_at": attempt.get("started_at") or "",
                        "finished_at": attempt.get("finished_at") or "",
                        "duration_s": attempt.get("duration_s", ""),
                        "journal": attempt.get("journal") or "",
                        "journal_sha256": attempt.get("journal_sha256") or "",
                        "code_version": self._code_version or "",
                        "engine_code_version": self._engine_code_version or "",
                        "error": attempt.get("error") or "",
                    })

    def _pair_stats(self) -> dict[str, Any]:
        runs = self.manifest["runs"]
        by_pair: dict[str, dict[str, dict[str, Any]]] = {}
        for run in runs:
            by_pair.setdefault(run["pair_id"], {})[run["mode"]] = run
        complete_pairs = []
        incomplete_pairs = []
        different_winners = []
        for pair_id, modes in sorted(by_pair.items()):
            decided = all(modes.get(mode, {}).get("outcome") in DECIDED_OUTCOMES
                          for mode in self.modes)
            both_present = all(mode in modes for mode in self.modes)
            if decided and both_present:
                complete_pairs.append(pair_id)
                if len(self.modes) == 2:
                    outcomes = {mode: modes[mode]["outcome"] for mode in self.modes}
                    winners = {mode: outcome == "won" for mode, outcome in outcomes.items()}
                    if len(set(winners.values())) > 1:
                        different_winners.append(pair_id)
            elif both_present:
                incomplete_pairs.append(pair_id)
        return {"complete_pairs": complete_pairs, "incomplete_pairs": incomplete_pairs,
                "different_winners": different_winners}

    @staticmethod
    def _wilson(wins: int, total: int) -> tuple[float, float] | None:
        if total == 0:
            return None
        import math
        z = 1.96
        proportion = wins / total
        denominator = 1 + z * z / total
        centre = (proportion + z * z / (2 * total)) / denominator
        spread = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
        return (round(max(0.0, centre - spread), 4), round(min(1.0, centre + spread), 4))

    def _write_summary(self) -> None:
        runs = self.manifest["runs"]
        stats = self._pair_stats()
        summary = {
            "series_id": self.manifest["series_id"],
            "scenario": self.scenario,
            "generated_at": utc_now(),
            "planned_runs": len(runs),
            "by_status": {},
            "by_outcome": {},
            "mode_stats": {},
            "map_stats": {},
            "pairs": stats,
        }
        for run in runs:
            summary["by_status"][run["status"]] = summary["by_status"].get(run["status"], 0) + 1
            outcome = run.get("outcome") or "не завершён"
            summary["by_outcome"][outcome] = summary["by_outcome"].get(outcome, 0) + 1
        for mode in self.modes:
            decided = [run for run in runs if run["mode"] == mode
                       and run.get("outcome") in DECIDED_OUTCOMES]
            wins = sum(1 for run in decided if run["outcome"] == "won")
            summary["mode_stats"][mode] = {
                "decided": len(decided), "wins": wins,
                "win_rate": round(wins / len(decided), 4) if decided else None,
                "wilson95": self._wilson(wins, len(decided)),
            }
        for map_name in self.maps:
            decided = [run for run in runs if run["map"] == map_name
                       and run.get("outcome") in DECIDED_OUTCOMES]
            wins = sum(1 for run in decided if run["outcome"] == "won")
            summary["map_stats"][map_name] = {
                "decided_runs": len(decided), "wins": wins,
                "win_rate": round(wins / len(decided), 4) if decided else None,
            }
        self.manifest["summary"] = summary
        lines = [
            f"# Серия {self.manifest['series_id']} ({self.scenario}, пилотная)",
            "",
            f"Версия: {self.manifest['version']} · сгенерировано: {summary['generated_at']}",
            f"Код раннера: {self._code_version or 'неизвестно'} · "
            f"код движка: {self._engine_code_version or 'неизвестно'}",
            "",
            "## Протокол",
            "",
            f"- Карты: {', '.join(self.maps)}; seeds: {', '.join(map(str, self.seeds))}; "
            f"режимы: {', '.join(self.modes)} (порядок внутри пары чередуется).",
            f"- Настройки заморожены: until_game_over=true, sample_ticks={FROZEN_SETTINGS['sample_ticks']}, "
            f"ticks={FROZEN_SETTINGS['ticks']}, chunks={FROZEN_SETTINGS['chunks']}, "
            f"pace_ms={FROZEN_SETTINGS['pace_ms']}, knowledge_mode={FROZEN_SETTINGS['knowledge_mode']}.",
            f"- Аварийный лимит: {self.match_timeout // 60} мин на попытку, предохранитель OA — 10 000 000 тиков.",
            "- Обрыв или лимит не считаются победой или поражением.",
            "",
            "## Доступность",
            "",
        ]
        availability = self.manifest["availability"]
        for map_name, ok in availability["maps"].items():
            lines.append(f"- Карта {map_name}: {'доступна' if ok else 'НЕДОСТУПНА'}.")
        llm = availability["llm"] or {}
        lines.append(f"- LLM: {'доступен' if llm.get('available') else 'НЕДОСТУПЕН'}"
                     + (f" ({llm.get('profile', {}).get('model')})" if llm.get("profile") else "")
                     + (f" — {llm.get('error')}" if llm.get("error") else "") + ".")
        lines.append(f"- ARM: {availability['arm']['status']}.")
        for note in availability["notes"]:
            lines.append(f"- {note}")
        lines += ["", "## Итоги", ""]
        lines.append(f"- Запланировано матчей: {summary['planned_runs']}.")
        for status, count in sorted(summary["by_status"].items()):
            lines.append(f"- Статус {status}: {count}.")
        for outcome, count in sorted(summary["by_outcome"].items()):
            lines.append(f"- Исход «{outcome}»: {count}.")
        lines.append(f"- Полных пар: {len(stats['complete_pairs'])}; "
                     f"неполных пар: {len(stats['incomplete_pairs'])}; "
                     f"пар с разными победителями: {len(stats['different_winners'])}.")
        lines.append("")
        lines.append("| Режим | Решено | Побед ARM | Доля побед | Wilson 95% |")
        lines.append("|---|---:|---:|---:|---|")
        for mode, item in summary["mode_stats"].items():
            wilson = (f"[{item['wilson95'][0]}, {item['wilson95'][1]}]"
                      if item["wilson95"] else "—")
            lines.append(f"| {mode} | {item['decided']} | {item['wins']} | "
                         f"{item['win_rate'] if item['win_rate'] is not None else '—'} | {wilson} |")
        lines.append("")
        lines.append("| Карта | Решено | Побед ARM | Доля побед |")
        lines.append("|---|---:|---:|---:|")
        for map_name, item in summary["map_stats"].items():
            lines.append(f"| {map_name} | {item['decided_runs']} | {item['wins']} | "
                         f"{item['win_rate'] if item['win_rate'] is not None else '—'} |")
        lines += ["", "## Ссылки на журналы", ""]
        for run in runs:
            if run.get("journal"):
                lines.append(f"- {run['run_key']} ({run['map']}, seed {run['seed']}, {run['mode']}): "
                             f"`{run['journal']}` sha256 `{run['journal_sha256']}` "
                             f"— исход {run.get('outcome')}, тик {run.get('final_tick')}.")
        lines += ["", "## Ограничения", "",
                  "- Первая серия пилотная; до подтверждающей серии число повторов и новые seeds не зафиксированы.",
                  "- Одинаковый seed не гарантирует одинаковых ответов модели.",
                  "- Неполные и недоступные запуски помечены явно и не подменены результатами.",
                  ""]
        (self.state_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run_parser = subcommands.add_parser("run", help="execute the queued series")
    run_parser.add_argument("--state-dir", type=Path, required=True)
    run_parser.add_argument("--center-url", required=True)
    run_parser.add_argument("--token-file", type=Path, required=True)
    run_parser.add_argument("--runs-dir", type=Path, required=True,
                            help="каталог журналов стенда (хранилище исходных журналов)")
    run_parser.add_argument("--scenario", choices=("offense", "defense"), default="offense")
    run_parser.add_argument("--maps", nargs="+", default=None)
    run_parser.add_argument("--seeds", nargs="+", type=int, default=None)
    run_parser.add_argument("--modes", nargs="+", choices=("fixed", "llm"), default=None)
    run_parser.add_argument("--max-attempts", type=int, default=3)
    run_parser.add_argument("--match-timeout-min", type=int, default=120)
    run_parser.add_argument("--poll-seconds", type=int, default=30)
    run_parser.add_argument("--engine-repo", type=Path, default=None,
                            help="репозиторий кода движка (центра) для записи версии")
    run_parser.add_argument("--limit", type=int, default=None, help="обработать не больше N матчей")
    summarize_parser = subcommands.add_parser("summarize", help="regenerate runs.csv and summary.md")
    summarize_parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        runner = SeriesRunner(args.state_dir, client=None, runs_dir=None)  # type: ignore[arg-type]
        runner._load()
        runner._regenerate_outputs()
        print(f"summarize: OK; {args.state_dir}/summary.md")
        return 0
    token = args.token_file.read_text(encoding="utf-8").strip()
    client = CenterClient(args.center_url, token)
    runner = SeriesRunner(args.state_dir, client, args.runs_dir,
                          scenario=args.scenario, maps=args.maps, seeds=args.seeds,
                          modes=args.modes, max_attempts=args.max_attempts,
                          match_timeout_minutes=args.match_timeout_min,
                          poll_seconds=args.poll_seconds, engine_repo=args.engine_repo,
                          logger=lambda message: print(message, flush=True))
    runner.run(limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

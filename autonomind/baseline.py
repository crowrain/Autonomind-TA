"""Run the deterministic baseline, optionally with a bounded LLM planner."""

from __future__ import annotations

import argparse
import asyncio
import time
import hashlib
import json
import sys
from collections import deque
from pathlib import Path
from typing import Any

from .__main__ import fingerprint, start_skirmish
from .control import StepGate
from .battle import UNTIL_GAME_OVER_TICKS, step_reports_game_over, terminal_match_result
from .llm import LLMError, context as llm_context, plan as llm_plan, validate_profile
from .experiment import observe, read_events, read_events_with_diagnostics
from .journal import Journal, JournalError, load_journal
from .mcp import MCPError, MCPToolError, OAClient
from .metal import metal_grid
from .policy import Action, BaselineError, BaselinePolicy, DEFAULT_CONFIG
from .survival import SurvivalPolicy
from .terrain import terrain_from_map
from .visibility import VisibilityError


REQUIRED = {"game.info", "game.status", "units.list", "units.orders", "units.types",
            "orders.issue", "clock.step", "map.info", "map.visibility", "map.radar",
            "events.read", "ui.wait", "ui.click", "ui.tree"}


#: OA 0.9.8 can answer clock.step with fewer ticks than asked while the match
#: keeps running.  The engine source (runtime.cpp run_granted_ticks /
#: run_one_match_step, runtime_play_host.cpp run_ticks, mcp/actions.cpp) shows
#: why: the grant breaks when a tick throws a simulation error or notes a
#: match fault; OA clears the fault and the match keeps running, and the MCP
#: slot answers the held partial result (a ran-0 stop is refused instead).
#: The six fix1-series interruptions (2026-12-28) aborted a healthy active
#: match on such a step -- the client never tried to continue, so the
#: "OA unstable under load" reading was never tested.  Recovery is therefore
#: bounded by attempts and time: a short step with real progress continues
#: the run from the fresh observation; a stalled clock is diagnosed and fails
#: the run without inventing an outcome.
CLOCK_MAX_PARTIAL_STREAK = 25
CLOCK_PARTIAL_STREAK_SECONDS = 300.0
CLOCK_MAX_ZERO_STREAK = 3


class ClockRecovery:
    """Bounded recovery state for OA's short clock steps (see execute())."""

    def __init__(self) -> None:
        self.partial_streak = 0
        self.partial_streak_start: float | None = None
        self.zero_streak = 0
        self.partial_total = 0
        self.partial_ticks_total = 0
        self.recent: deque[dict[str, Any]] = deque(maxlen=6)


async def resume_if_paused(client: OAClient, journal: Journal,
                           observation: dict[str, Any]) -> dict[str, Any]:
    """Resume a match OA holds paused and re-observe; a step cannot run paused.

    A pause landing mid-grant is OA's ClockStop::paused condition and answers
    the held slot with a short success.  The runner owns the match session
    (architecture: the MCP adapter is its sole owner) and nothing in a
    headless run pauses on purpose, so resume once and journal it.  A match
    that stays paused is a diagnosed failure, never silently fought.
    """
    if not (observation.get("game") or {}).get("paused"):
        return observation
    journal.append("clock_paused", {"tick": observation.get("tick"), "paused": True})
    try:
        result = await client.tool("game.pause", {"paused": False})
        journal.append("clock_paused_resume", {"tick": observation.get("tick"), "result": result})
    except MCPError as error:
        journal.append("clock_paused_resume", {"tick": observation.get("tick"),
                                               "error": str(error)[:300]})
    observation = await observe(client)
    journal.append("observation", observation)
    if (observation.get("game") or {}).get("paused"):
        raise MCPError("The match stayed paused after the resume attempt")
    return observation


async def refresh_observation(client: OAClient, journal: Journal, cursor: int,
                              player: int, *, diagnostics_journaled: bool,
                              speech_journaled: bool) -> tuple[dict[str, Any], int]:
    """Re-observe after a clock anomaly; journal the events and fresh state.

    Returns (observation, cursor).  Used by the short-step, refusal and
    zero-progress paths, which must look at the real match state before
    deciding to continue or to fail.
    """
    observation = await observe(client)
    cursor, events, speech, diagnostics = await read_events_with_diagnostics(
        client, cursor, player)
    for event in events:
        journal.append("event", event)
    if diagnostics_journaled:
        for note in diagnostics:
            journal.append("diagnostic_event", note)
    if speech_journaled:
        for note in speech:
            journal.append("speech", note)
    journal.append("observation", observation)
    return observation, cursor


def load_settings(path: Path | None) -> dict[str, int] | None:
    if path is None:
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or any(type(item) is not int for item in value.values()):
        raise ValueError("Baseline settings must be a JSON object of integers")
    return value


def validate_step(step: dict[str, Any], before: int, requested: int, *,
                  allow_tick_discrepancy: bool = False) -> int:
    """Validate a clock step and return the number of ticks advanced.

    A short step is accepted as a possible game-over; the caller verifies the outcome.

    A zero-tick step is accepted only when it carries the game-over event.
    OA answers a clock.step whose match ended before the step ran with ran 0
    and the game_over event (mcp actions.cpp clock_result: a ran-0 reply
    without game_over is refused as "the clock did not step"), and rejecting
    that here loses the outcome: the run fails with "Clock returned an
    invalid baseline step" instead of recording the win or loss (Ice Scream
    b8f47173: the match ended at tick ~63000 -- the last enemy unit died --
    and the run failed that way instead of finishing). The caller then takes
    the usual game-over path and recovers the outcome from the event buffer.
    The rejected payload is included in the error so a recurring failure is
    diagnosable from the journal alone.  Revision 14 can additionally accept
    OA's one-tick counter discrepancy on a short step: run_granted_ticks may
    omit ran when run_one_match_step returns false after advancing the game
    tick.  The return value is the actual elapsed tick count in that case.
    """
    ran = step.get("ran")
    if type(ran) is not int or not 0 <= ran <= requested:
        raise MCPError(f"Clock returned an invalid baseline step: {step} before={before}")
    if ran == 0:
        if step_reports_game_over(step):
            return 0
        raise MCPError(f"Clock returned an invalid baseline step: {step} before={before}")
    tick = step.get("tick")
    if tick == before + ran:
        return ran
    if (allow_tick_discrepancy and ran < requested
            and tick == before + ran + 1):
        return ran + 1
    raise MCPError(f"Clock returned an invalid baseline step: {step} before={before}")


async def own_queues(client: OAClient, observation: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Read queues only for current local units, at one stable stepped tick."""
    result: dict[int, dict[str, Any]] = {}
    player = observation["player"]
    own = sorted((unit for unit in observation["units"] if unit.get("owner") == player),
                 key=lambda unit: unit["id"])
    for unit in own:
        orders = await client.tool("units.orders", {"id": unit["id"], "awareness": "player"})
        if orders.get("tick") != observation["tick"] or orders.get("id") != unit["id"]:
            raise MCPError("Unit queue does not match the observation")
        result[unit["id"]] = orders
    return result


async def apply_actions(client: OAClient, policy: BaselinePolicy, journal: Journal,
                        actions: list[Action], tick: int, ticks: int) -> dict[str, Any]:
    """Apply orders and advance the clock, separating refusals from unknown outcomes."""
    # OA 0.9.8 accepts at most eight held calls, including clock.step.
    # Leave one extra slot available and reconsider unsent actions next observation.
    actions = sorted(actions, key=lambda action: not action.priority)
    actions, deferred = actions[:6], actions[6:]
    for action in deferred:
        policy.defer(action)
        journal.append("order_deferred", {"tick": tick, "reason": action.reason,
                                          "arguments": action.arguments})
    for action in actions:
        journal.append("order_intent", {"tick": tick, "reason": action.reason,
                                       "arguments": action.arguments})
    if not actions:
        return await client.tool("clock.step", {"ticks": ticks})
    tasks = [asyncio.create_task(client.tool("orders.issue", action.arguments)) for action in actions]
    await asyncio.sleep(0)
    step_task = asyncio.create_task(client.tool("clock.step", {"ticks": ticks}))
    results = await asyncio.gather(*tasks, step_task, return_exceptions=True)
    step = results[-1]
    if isinstance(step, BaseException):
        # The step failed: journal the orders' known outcomes first -- an
        # order OA applied is a fact, and a refused clock step must not lose
        # them -- then propagate the step error.
        _journal_order_results(actions, results, policy, journal, tick, ticks, strict=False)
        raise step
    _journal_order_results(actions, results, policy, journal, tick, ticks, strict=True)
    return step


def _journal_order_results(actions: list[Action], results: list[Any], policy: BaselinePolicy,
                           journal: Journal, tick: int, ticks: int, *, strict: bool) -> None:
    """Journal known order outcomes of one apply_actions round.

    ``strict`` is the normal path: a refusal is journaled and the action
    released, an unknown outcome or an unapplied order raises (the order may
    have landed -- retrying it is not safe).  ``strict=False`` runs when the
    clock step already failed: unknown outcomes are skipped (the step error
    dominates the failure) and only the known results are journaled.
    """
    for action, result in zip(actions, results):
        if isinstance(result, MCPToolError):
            policy.reject(action, str(result))
            journal.append("order_rejected", {"tick": tick, "reason": action.reason,
                                              "error": str(result)})
            continue
        if isinstance(result, BaseException):
            if strict:
                raise result
            continue
        applied = result.get("applied_tick") if isinstance(result, dict) else None
        if type(applied) is not int or not tick < applied <= tick + ticks:
            if strict:
                raise MCPError("Order was not applied during the requested step")
            continue
        journal.append("order_result", {"reason": action.reason, "applied_tick": applied})


def apply_llm_fallback(policy: BaselinePolicy) -> None:
    for key in ("attack_group", "factory_queue", "max_builders"):
        policy.config[key] = getattr(policy, "fallback_config", DEFAULT_CONFIG)[key]
    policy.allow_risky_actions = False


def baseline_chunks(args: argparse.Namespace) -> int:
    """Number of scenario chunks; until-victory runs use a generous safety cap."""
    if getattr(args, "until_game_over", False):
        return UNTIL_GAME_OVER_TICKS // args.ticks + 1
    return args.chunks


async def terminal_outcome(client: OAClient, cursor: int, player: int,
                           journal: Journal, final_tick: int) -> Any:
    """Recover the match outcome after game_over so it is not lost.

    OA tears down the match status and units once game_over fires, but keeps the
    public match-ended result in its event buffer. Returns the player outcome
    ('won', 'lost' or 'draw'), or None when the engine provides no known result
    (missing event, unreadable buffer, or an unrecognised outcome). The trailing
    events, the match result when available, and the terminal_event record are
    appended to the journal.
    """
    outcome = None
    try:
        _, final_events, result = await terminal_match_result(client, cursor, player)
        for event in final_events:
            journal.append("event", event)
        if result is not None:
            outcome = result["player_outcome"]
            journal.append("match_result", result)
    except MCPError as error:
        journal.append("match_result_unavailable", {"error": str(error)})
    journal.append("terminal_event", {"tick": final_tick, "event": "game_over",
                                        "outcome": outcome})
    return outcome


async def execute(args: argparse.Namespace, expected: list[dict[str, Any]] | None) -> None:
    journal = Journal(args.output, expected)
    gate: StepGate | None = None
    engine_v2 = None
    try:
        if args.control_prefix is not None:
            gate = StepGate(args.control_prefix)
        supplied = load_settings(args.config)
        profile = validate_profile(json.loads(args.llm_profile.read_text(encoding="utf-8"))) if args.llm_profile else None
        if profile and expected is not None:
            raise JournalError("LLM runs cannot be replayed as deterministic baselines")
        recorded = expected[0]["data"] if expected is not None else None
        # Siting behaviour version: journals recorded before siting versioning
        # carry no siting_revision and must replay with the legacy grid and
        # unguarded shipyard siting; revision 2 adds the finest-fit grid and
        # shipyard guard; revision 3 adds the build-site slope proxy;
        # revision 4 adds the footprint-exact feature check, the shipyard
        # shore-reach check and enemy-structure metal memory; revision 5 adds
        # the shipyard plot-water check against the recorded elevation grid;
        # revision 6 ranks shipyard siting by reachable-shore approach distance
        # over a widened search radius; revision 7 adds the
        # strategy behaviour on top: commander idle work kept within
        # commander_build_range of the base, reactive metal expansion while a
        # drained reserve shows demand, and batched army attack/guard orders.
        # Revision 8 adds the under-fire construction handling: a build order
        # wiped by the controller's own defence move is retried without
        # burning an attempt or blacklisting the site (bounded free retries
        # and a bounded pause), an idle commander beyond the work radius walks
        # home, shipyard siting prefers enemy-free shelf-clean water, and the
        # post-death empty observation no longer marks builders lost.
        # Revision 9 keeps dedicated constructors' idle repair/reclaim work
        # within the same home radius as the commander, preventing them from
        # walking into enemy territory to repair a distant army unit.
        # Revision 10 also keeps their build tasks inside that home radius.
        # Revision 11 evicts idle or reclaiming builders from the factory
        # clearance zone before assigning new work, preventing spawn blockage.
        # Revision 12 adds visible-threat-driven base towers, defence-task
        # priority and safer tower siting to the offensive survival strategy.
        # Revision 13 makes reclaim work one-shot, waits for busy builders,
        # expires blocked plots, distinguishes lost frames, and separates air
        # and ground defence in offensive survival.
        # Revision 14 tolerates only the observed short-step OA clock counter
        # discrepancy; older revisions retain the strict validator.
        # Revision 15 adds bounded damage/loss site hazards, reactive-metal
        # builder-capacity gating, and conservative damage-only base defence.
        # Each older revision keeps its own behaviour so replay stays exact.
        siting_revision = recorded.get("siting_revision", 1) if recorded is not None else 15
        # Journals recorded before speech diagnostics have no speech records;
        # replaying them must not append records they never contained.
        speech_journaled = (expected is None
                            or any(record.get("kind") == "speech" for record in expected))
        # The same gate for OA's diagnostic notes (console/ticker/alert): a
        # journal recorded before them must replay without new records.
        diagnostics_journaled = (expected is None
                                 or any(record.get("kind") == "diagnostic_event"
                                        for record in expected))
        if recorded is not None and (recorded.get("format") != 4
                or recorded.get("mode") not in ("baseline", "survival-defense", "survival-offense")):
            raise JournalError("Unsupported baseline journal format")
        if recorded is not None:
            recorded_settings = recorded.get("policy")
            if not isinstance(recorded_settings, dict):
                raise JournalError("The recording has no baseline settings")
            if recorded.get("format") == 5:
                raise JournalError("v2 journal: record-level replay is not supported yet; "
                                   "use autonomind.v2engine.replay_v2_decisions for the "
                                   "offline applied-plan check")
            if supplied is not None and supplied != recorded_settings:
                raise JournalError("Baseline settings differ from the original recording")
            supplied = recorded_settings
        exe_hash = hashlib.sha256(args.oa_bin.read_bytes()).hexdigest()
        data_hash = fingerprint(args.game_dir.resolve())
        scenario = getattr(args, "survival", None)
        until_game_over = getattr(args, "until_game_over", False)
        if (not until_game_over and args.sample_ticks is not None
                and args.chunks * ((args.ticks + args.sample_ticks - 1) // args.sample_ticks) > 5000):
            raise ValueError("Baseline exceeds the limit of 5000 decision steps")
        config = {"format": 4, "mode": ("llm-" if profile else "") + "survival-" + scenario if scenario else "llm-baseline" if profile else "baseline", "seed": args.seed,
                  "expected_map": args.map_name or args.expected_map, "ticks": args.ticks, "chunks": args.chunks,
                  "sample_ticks": args.sample_ticks,
                  "oa_sha256": exe_hash, "game_data_sha256": data_hash}
        if until_game_over:
            config["until_game_over"] = True
        async with OAClient(args.oa_bin, args.game_dir, args.seed, args.timeout,
                            stderr_path=getattr(args, "oa_stderr", None)) as client:
            missing = REQUIRED - client.tools.keys()
            if missing:
                raise MCPError(f"OA lacks required MCP tools: {', '.join(sorted(missing))}")
            setup = await start_skirmish(client, args.map_name or args.expected_map, select_map=bool(args.map_name))
            map_info = await client.tool("map.info", {"cell": 64})
            metal_map = await metal_grid(client, map_info, siting_revision)
            catalog = await client.tool("units.types")
            policy = (SurvivalPolicy(catalog, metal_map, scenario, terrain=map_info,
                                     siting_revision=siting_revision) if scenario
                      else BaselinePolicy(catalog, metal_map, supplied, terrain=map_info,
                                          siting_revision=siting_revision))
            config["policy"] = dict(policy.config)
            if siting_revision != 1:
                config["siting_revision"] = siting_revision
            if profile:
                config["llm"] = profile
                apply_llm_fallback(policy)
            # Engine selection (migration plan: engine=v1|v2, planner=fixed|llm).
            # v1 stays the default and its code path below is unchanged; the v2
            # engine wraps the same executor through the stage-4 adapter and is
            # only active with --engine v2 (reversible: v1 journals and runs).
            engine_name = getattr(args, "engine", "v1")
            if engine_name == "v2":
                if not scenario:
                    raise BaselineError("engine v2 requires a survival scenario")
                from .v2engine import V2_JOURNAL_FORMAT, V2Engine
                engine_v2 = V2Engine(run_id=args.output.stem, style=scenario, profile=profile,
                                     planner=("llm" if profile else "fixed"),
                                     catalog=catalog, executor=policy)
                config["engine"] = "v2"
                config["planner"] = "llm" if profile else "fixed"
                config["v2_schema"] = V2_JOURNAL_FORMAT
            if expected is not None and recorded != config:
                raise JournalError("Replay settings, policy, engine or game-data fingerprint differ")
            journal.append("run_started", config)
            match_data = {"setup": setup, "server": client.server}
            if expected is None or "terrain" in expected[journal.sequence]["data"]:
                match_data["terrain"] = terrain_from_map(map_info)
            if expected is None or "features" in expected[journal.sequence]["data"]:
                match_data["features"] = [
                    [feature.get("x"), feature.get("z"), feature.get("footprint_x"),
                     feature.get("footprint_z"), feature.get("name")]
                    for feature in metal_map.get("features") or [] if isinstance(feature, dict)]
            journal.append("match_started", match_data)
            observation = await observe(client)
            player = observation["player"]
            cursor, events, speech, diagnostics = await read_events_with_diagnostics(client, 0, player)
            journal.append("observation", observation)
            for event in events:
                journal.append("event", event)
            if speech_journaled:
                for note in speech:
                    journal.append("speech", note)
            if diagnostics_journaled:
                for note in diagnostics:
                    journal.append("diagnostic_event", note)

            finished = False
            final_tick = observation["tick"]
            terminal_event = False
            final_outcome = None
            next_plan_tick = observation["tick"]
            plan_valid_until = -1
            recovery = ClockRecovery()
            for _ in range(baseline_chunks(args)):
                remaining = args.ticks
                while remaining:
                    step_ticks = min(remaining, args.sample_ticks or args.ticks)
                    if gate:
                        manual = await gate.checkpoint(observation["tick"])
                        if args.pace_ms and not manual:
                            await asyncio.sleep(args.pace_ms / 1000)
                            await gate.checkpoint(observation["tick"])
                    elif args.pace_ms:
                        await asyncio.sleep(args.pace_ms / 1000)
                    if engine_v2 is None and profile and observation["tick"] >= next_plan_tick:
                        tick = observation["tick"]
                        state = llm_context(observation, policy)
                        journal.append("llm_request", {"tick": tick, "profile_version": profile["version"], "context": state})
                        next_plan_tick = tick + profile["interval_ticks"]
                        try:
                            proposed, metrics = await asyncio.to_thread(llm_plan, profile, state)
                            for key in ("attack_group", "factory_queue", "max_builders"):
                                policy.config[key] = proposed[key]
                            policy.allow_risky_actions = proposed["risk"]
                            plan_valid_until = tick + profile["valid_ticks"]
                            journal.append("llm_decision", {"tick": tick, "status": "accepted", "plan": proposed,
                                                             "valid_until": plan_valid_until, "metrics": metrics})
                        except LLMError as error:
                            status = "retained" if tick < plan_valid_until else "fallback"
                            if status == "fallback":
                                apply_llm_fallback(policy)
                            journal.append("llm_decision", {"tick": tick, "status": status, "error": str(error),
                                                             "valid_until": plan_valid_until})
                            if status == "fallback":
                                plan_valid_until = -1
                    if (engine_v2 is None and profile and plan_valid_until >= 0
                            and observation["tick"] >= plan_valid_until):
                        apply_llm_fallback(policy)
                        plan_valid_until = -1
                        journal.append("llm_decision", {"tick": observation["tick"], "status": "fallback", "error": "plan_expired"})
                    queues = await own_queues(client, observation)
                    if engine_v2 is not None:
                        # v2 pipeline: world model -> context -> planner -> validator
                        # -> arbiter -> executor adapter. The v1 executor keeps its
                        # rules; the plan reaches it through the bounded knobs and
                        # plan-directed construction tasks. The step never waits for
                        # the LLM network response.
                        engine_v2.note_v1_state(policy.config, policy.allow_risky_actions)
                        v2_result = engine_v2.step(observation, events, queues)
                        for record in v2_result["records"]:
                            journal.append(record["kind"], record["data"])
                    decision = policy.decide(observation, queues)
                    journal.append("decision", {"tick": observation["tick"], "notes": decision.notes,
                                                "tasks": decision.tasks})
                    actions = decision.actions
                    if engine_v2 is not None:
                        # C.1/C.2: merge the plan-driven managers' orders with
                        # the v1 executor's actions under one-owner-per-unit
                        # arbitration (a defensive recall preempts an offensive
                        # attack with a recorded reason; the production manager
                        # owns the factory queues while it is active).
                        manager_orders = v2_result.get("manager_orders") or []
                        if manager_orders:
                            actions, merge_records = engine_v2.merge_manager_orders(
                                decision.actions, manager_orders,
                                tick=observation["tick"])
                            for record in merge_records:
                                journal.append("v2_manager", {
                                    "plan_id": v2_result.get("plan_id"),
                                    "plan_source": v2_result.get("plan_source"),
                                    **record})
                    step_error = None
                    try:
                        step = await apply_actions(client, policy, journal, actions,
                                                   observation["tick"], step_ticks)
                    except MCPToolError as error:
                        # OA refused the clock step (mcp/actions.cpp answers a
                        # ran-0 refusal without running the grant: "the clock
                        # did not step", "the match is paused", "the match has
                        # finished").  Nothing ran, so the match is still here:
                        # diagnose, resume a pause if one holds the clock, and
                        # retry with a bounded count instead of failing an
                        # active match.  Order refusals are journalled inside
                        # apply_actions; only the step's refusal reaches here.
                        step_error = str(error)
                        step = None
                    if step is None:
                        recovery.zero_streak += 1
                        journal.append("clock_refused",
                                       {"tick": observation["tick"],
                                        "error": step_error[:300],
                                        "zero_streak": recovery.zero_streak,
                                        "paused": bool(observation["game"].get("paused"))})
                        if recovery.zero_streak > CLOCK_MAX_ZERO_STREAK:
                            raise MCPError(f"Clock refused the step {recovery.zero_streak} "
                                           f"times in a row: {step_error}")
                        observation, cursor = await refresh_observation(
                            client, journal, cursor, player,
                            diagnostics_journaled=diagnostics_journaled,
                            speech_journaled=speech_journaled)
                        if observation["game"].get("paused"):
                            observation = await resume_if_paused(client, journal, observation)
                        if observation["game"].get("game_over"):
                            final_tick = observation["tick"]
                            final_outcome = await terminal_outcome(client, cursor, player,
                                                                   journal, final_tick)
                            terminal_event = True
                            finished = True
                            break
                        continue
                    reported_ran = step.get("ran")
                    if reported_ran == 0 and not step_reports_game_over(step):
                        # A ran-0 success without the game-over event: OA
                        # refuses such a step (mcp/actions.cpp clock_result),
                        # so this is a protocol surprise.  Treat it as zero
                        # progress -- diagnose, bounded retry, then fail
                        # without inventing a result.
                        recovery.zero_streak += 1
                        journal.append("clock_zero_progress",
                                       {"tick": step.get("tick"),
                                        "before": observation["tick"],
                                        "zero_streak": recovery.zero_streak,
                                        "step": step})
                        if recovery.zero_streak > CLOCK_MAX_ZERO_STREAK:
                            raise MCPError(f"Clock made zero progress "
                                           f"{recovery.zero_streak} times in a row: {step}")
                        observation, cursor = await refresh_observation(
                            client, journal, cursor, player,
                            diagnostics_journaled=diagnostics_journaled,
                            speech_journaled=speech_journaled)
                        if observation["game"].get("paused"):
                            observation = await resume_if_paused(client, journal, observation)
                        if observation["game"].get("game_over"):
                            final_tick = observation["tick"]
                            final_outcome = await terminal_outcome(client, cursor, player,
                                                                   journal, final_tick)
                            terminal_event = True
                            finished = True
                            break
                        continue
                    ran = validate_step(step, observation["tick"], step_ticks,
                                        allow_tick_discrepancy=siting_revision >= 14)
                    step_result = {"tick": step["tick"], "ran": ran}
                    if reported_ran != ran:
                        step_result["reported_ran"] = reported_ran
                    journal.append("step_result", step_result)
                    final_tick = step["tick"]
                    if step_reports_game_over(step):
                        # game_over tears down the match status, but OA keeps the
                        # public result in its event buffer; read it so the outcome
                        # is preserved (unknown/None only when the engine gives none).
                        final_outcome = await terminal_outcome(client, cursor, player, journal, final_tick)
                        terminal_event = True
                        finished = True
                        break
                    observation = await observe(client)
                    if observation["tick"] != step["tick"]:
                        raise MCPError("Observation does not match the baseline step")
                    cursor, events, speech, diagnostics = await read_events_with_diagnostics(
                        client, cursor, player)
                    for event in events:
                        journal.append("event", event)
                    if speech_journaled:
                        for note in speech:
                            journal.append("speech", note)
                    if diagnostics_journaled:
                        for note in diagnostics:
                            journal.append("diagnostic_event", note)
                    journal.append("observation", observation)
                    if ran < step_ticks and not observation["game"].get("game_over"):
                        # OA answered a short step as a partial success: the
                        # simulation grant stopped early on a tick -- a
                        # tick-level simulation error or a match fault broke
                        # the grant (runtime.cpp run_granted_ticks); OA cleared
                        # the fault and the match is still running (the six
                        # fix1-series interruptions aborted a healthy active
                        # match here without ever trying to continue).  The
                        # step made real progress -- ran is the validated tick
                        # count, the counter discrepancy included -- so the run
                        # continues from the fresh observation with the
                        # remaining budget.  Orders of this step were applied
                        # and journaled above; the next iteration decides from
                        # the new state and never re-sends them.  Recovery is
                        # bounded by attempts and time, so a stalled clock is
                        # diagnosed instead of crawled or fought forever.
                        recovery.partial_streak += 1
                        recovery.partial_total += 1
                        recovery.partial_ticks_total += ran
                        recovery.recent.append({"tick": step["tick"], "ran": ran,
                                                "reported_ran": reported_ran,
                                                "step_ticks": step_ticks})
                        now = time.monotonic()
                        if recovery.partial_streak_start is None:
                            recovery.partial_streak_start = now
                        streak_seconds = now - recovery.partial_streak_start
                        observation = await resume_if_paused(client, journal, observation)
                        journal.append("clock_partial",
                                       {"tick": step["tick"], "ran": ran,
                                        "reported_ran": reported_ran,
                                        "step_ticks": step_ticks,
                                        "remaining_after": remaining - ran,
                                        "partial_streak": recovery.partial_streak,
                                        "partial_total": recovery.partial_total,
                                        "partial_ticks_total": recovery.partial_ticks_total,
                                        "streak_seconds": round(streak_seconds, 1),
                                        "paused": bool(observation["game"].get("paused"))})
                        if (recovery.partial_streak > CLOCK_MAX_PARTIAL_STREAK
                                or streak_seconds > CLOCK_PARTIAL_STREAK_SECONDS):
                            raise MCPError(
                                f"Clock kept stepping short: {recovery.partial_streak} "
                                f"consecutive partial steps, {streak_seconds:.0f}s streak, "
                                f"{recovery.partial_ticks_total} ticks total; "
                                f"recent={json.dumps(list(recovery.recent))}")
                    else:
                        recovery.partial_streak = 0
                        recovery.partial_streak_start = None
                        recovery.zero_streak = 0
                    remaining -= ran
                    if observation["game"].get("game_over"):
                        finished = True
                        break
                if finished:
                    break
            journal.append("run_finished", {"tick": final_tick,
                "game_over": terminal_event or bool(observation["game"].get("game_over")),
                "outcome": final_outcome if terminal_event else observation["game"].get("outcome"), "baseline": policy.summary(),
                **({"survival": {"style": scenario, "commander_alive": any(u.get("owner") == observation["player"] and u.get("type") == "ARMCOM" for u in observation["units"]),
                                   "time_limit_reached": not finished}} if scenario and not terminal_event else {}),
                **({"v2": engine_v2.state()} if engine_v2 is not None else {})})
        journal.close()
        if engine_v2 is not None:
            engine_v2.close()
        if gate:
            try:
                gate.finish(True)
            except OSError:
                pass
    except BaseException as error:
        if engine_v2 is not None:
            engine_v2.close()
        if not journal.file.closed:
            try:
                journal.append("run_failed", {"error": str(error)}, verify=False)
            finally:
                journal.close()
        if gate:
            try:
                gate.finish(False)
            except OSError:
                pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "replay"))
    parser.add_argument("--oa-bin", type=Path, required=True)
    parser.add_argument("--game-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file; never overwritten")
    parser.add_argument("--source", type=Path, help="Complete baseline JSONL journal to replay")
    parser.add_argument("--config", type=Path, help="JSON overrides for deterministic baseline settings")
    parser.add_argument("--survival", choices=("defense", "offense"), help="ARM survival strategy")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--expected-map", default="Canal Crossing")
    parser.add_argument("--map", dest="map_name", help="Select a map from OA’s skirmish map list")
    parser.add_argument("--ticks", type=int, default=120, choices=range(30, 100001), metavar="30..100000")
    parser.add_argument("--chunks", type=int, default=50, choices=range(1, 101), metavar="1..100")
    parser.add_argument("--until-game-over", action="store_true",
                        help="Ignore the tick limit and run until OA decides the match (annihilation or commander death); requires --survival")
    parser.add_argument("--sample-ticks", type=int, choices=range(1, 100001), metavar="1..100000",
                        help="Maximum ticks between baseline decisions")
    parser.add_argument("--pace-ms", type=int, default=0, choices=range(0, 10001), metavar="0..10000")
    parser.add_argument("--engine", choices=("v1", "v2"), default="v1",
                        help="engine version: v1 (default, unchanged) or v2 (world model, "
                             "strategic plan contract, validator, arbiter, LLM/fixed planner; "
                             "record mode only, requires --survival)")
    parser.add_argument("--llm-profile", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--control-prefix", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--oa-stderr", type=Path, default=None,
                        help="Append OA's own stderr (per-tick simulation errors it reports) "
                             "to this file; diagnostics for short clock steps")
    args = parser.parse_args()
    if args.timeout <= 0 or (args.mode == "replay") != (args.source is not None) or (args.llm_profile and args.mode != "record") or (args.survival and args.config):
        parser.error("--timeout must be positive; --source is required only for replay")
    if args.until_game_over and not args.survival:
        parser.error("--until-game-over is only supported for survival scenarios")
    if args.engine == "v2" and args.mode == "replay":
        parser.error("--engine v2 is record-only for now; v2 journals use the offline "
                     "applied-plan check (autonomind.v2engine.replay_v2_decisions)")
    if args.engine == "v2" and not args.survival:
        parser.error("--engine v2 requires --survival (defense or offense)")
    try:
        expected = load_journal(args.source) if args.source else None
        asyncio.run(execute(args, expected))
        print(f"baseline {args.mode}: OK; journal: {args.output}")
        return 0
    except (MCPError, VisibilityError, BaselineError, JournalError, OSError, ValueError, KeyError) as error:
        print(f"baseline {args.mode}: failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

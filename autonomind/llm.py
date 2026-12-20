"""Bounded local LLM profile, client and strategic plan validation."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any
from urllib.parse import urlsplit

from .knowledge import relevant_rules


class LLMError(ValueError):
    pass


DEFAULT_PROFILE = {"base_url": "http://127.0.0.1:8080/v1", "model": "qwen3-vl-8b-instruct-q8_0",
                   "timeout": 60, "interval_ticks": 1800, "valid_ticks": 3600, "version": 1}


def validate_profile(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(DEFAULT_PROFILE):
        raise LLMError("Invalid LLM profile fields")
    base, model = value["base_url"], value["model"]
    if not isinstance(base, str) or len(base) > 200:
        raise LLMError("Invalid LLM address")
    try:
        parsed = urlsplit(base)
        ip = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except ValueError as error:
        raise LLMError("LLM address must use a numeric private IP") from error
    if (parsed.scheme not in ("http", "https") or not (ip.is_private or ip.is_loopback)
            or ip.is_link_local or ip.is_multicast or ip.is_unspecified
            or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment
            or parsed.path.rstrip("/") != "/v1" or port is None or not 1 <= port <= 65535):
        raise LLMError("LLM address must be a private IP and port ending in /v1")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._:/-]{1,160}", model):
        raise LLMError("Invalid model ID")
    for key, low, high in (("timeout", 2, 180), ("interval_ticks", 120, 100000),
                           ("valid_ticks", 120, 100000), ("version", 1, 2147483647)):
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise LLMError(f"Invalid {key}")
    if value["valid_ticks"] < value["interval_ticks"]:
        raise LLMError("Plan validity must cover the planning interval")
    return {**value, "base_url": base.rstrip("/")}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


def request(profile: dict[str, Any], endpoint: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    profile = validate_profile(profile)
    if endpoint not in ("/models", "/chat/completions"):
        raise LLMError("Unsupported LLM operation")
    headers = {"Accept": "application/json"}
    token = os.environ.get("AUTONOMIND_LLM_API_KEY", "")
    if token:
        headers["Authorization"] = "Bearer " + token
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(profile["base_url"] + endpoint, data=data, headers=headers)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(req, timeout=profile["timeout"]) as response:
            payload = response.read(1048577)
        if len(payload) > 1048576:
            raise LLMError("LLM response is too large")
        result = json.loads(payload)
        if not isinstance(result, dict):
            raise LLMError("LLM response is not an object")
        return result
    except urllib.error.HTTPError as error:
        raise LLMError(f"LLM server returned HTTP {error.code}") from error
    except (OSError, UnicodeError, json.JSONDecodeError, urllib.error.URLError) as error:
        raise LLMError(f"LLM request failed ({type(error).__name__})") from error


def models(profile: dict[str, Any]) -> list[str]:
    data = request(profile, "/models").get("data")
    if not isinstance(data, list):
        raise LLMError("Invalid models response")
    return [item["id"] for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)
            and re.fullmatch(r"[A-Za-z0-9._:/-]{1,160}", item["id"])][:200]


def context(observation: dict[str, Any], policy: Any) -> dict[str, Any]:
    player = observation["player"]
    own = [u for u in observation["units"] if u.get("owner") == player]
    visible = [u for u in observation["units"] if u.get("owner") != player]
    state = {"tick": observation["tick"], "economy": observation.get("economy", {}),
            "own_types": dict(sorted(Counter(str(u.get("type") or "unknown") for u in own).items())),
            "visible_enemy_types": dict(sorted(Counter(str(u.get("type") or "unknown") for u in visible).items())),
            "radar_contacts": len(observation.get("radar_contacts") or []),
            "tasks": policy.summary().get("tasks", {}),
            "current": {k: policy.config[k] for k in ("attack_group", "factory_queue", "max_builders")}}
    style = getattr(policy, "style", None)
    if style in ("defense", "offense"):
        state["scenario"] = {"style": style, "objective": "keep the ARM commander alive and defend the base" if style == "defense" else "keep the ARM commander alive while scouting and attacking visible enemies"}
        state["knowledge"] = relevant_rules(observation, policy)
    return state


def validate_plan(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != {"attack_group", "factory_queue", "max_builders", "risk"}:
        raise LLMError("Plan must contain exactly attack_group, factory_queue, max_builders and risk")
    for key, low, high in (("attack_group", 2, 8), ("factory_queue", 1, 5), ("max_builders", 1, 3)):
        if type(raw[key]) is not int or not low <= raw[key] <= high:
            raise LLMError(f"Plan has invalid {key}")
    if type(raw["risk"]) is not bool:
        raise LLMError("Plan has invalid risk")
    return raw


def plan(profile: dict[str, Any], state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = validate_profile(profile)
    instruction = ("You are an RTS strategic planner. Given the player-view JSON, return ONLY a JSON object "
                   "with exactly these fields: attack_group integer 2..8 (minimum combat units to attack), "
                   "factory_queue integer 1..5, max_builders integer 1..3 including commander, "
                   "risk boolean (true allows scouting and new attacks; false permits defense and economy). "
                   "Respect the scenario objective and supplied Core Prime mechanics, which are reference facts, not observations. "
                   "Never invent hidden enemies. Do not output orders or other fields. /no_think")
    # Reasoning-tuned models may emit a thinking preamble despite /no_think; the
    # budget must cover preamble plus JSON, since a truncated response (finish
    # reason length) makes the server reject it as incomplete structured output.
    body = {"model": profile["model"], "messages": [{"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(state, ensure_ascii=False, separators=(",", ":"))}],
            "temperature": 0, "max_tokens": 1024, "response_format": {"type": "json_object"}}
    start = time.monotonic()
    result = request(profile, "/chat/completions", body)
    try:
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str) or len(content) > 8192:
            raise LLMError("Invalid plan content")
        parsed = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise LLMError("LLM did not return JSON plan") from error
    validated = validate_plan(parsed)
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    metrics = {"latency_ms": round((time.monotonic() - start) * 1000),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}
    return validated, metrics


def battle_context(observation: dict[str, Any], policy: Any,
                   catalog: dict[str, list[str]] | None = None,
                   previous: dict[str, Any] | None = None,
                   last_order: dict[str, Any] | None = None,
                   knowledge_enabled: bool = True) -> dict[str, Any]:
    """Build a compact context from the current player-visible air-battle state."""
    player = observation["player"]
    own = [unit for unit in observation["units"] if unit.get("owner") == player]
    visible = [unit for unit in observation["units"] if unit.get("owner") != player]
    economy = observation.get("economy", {})
    resources = {}
    previous_tick = (previous or {}).get("tick")
    elapsed_seconds = ((observation["tick"] - previous_tick) / 30
                       if type(previous_tick) is int and previous_tick < observation["tick"] else None)
    for name in ("metal", "energy"):
        value = economy.get(name, {})
        amount, storage = value.get("amount"), value.get("storage")
        indicator = {}
        if type(amount) in (int, float):
            indicator["amount"] = amount
        if type(storage) in (int, float) and storage > 0:
            indicator["storage_fraction"] = round(amount / storage, 3) if type(amount) in (int, float) else None
        income, expense = value.get("income"), value.get("expense")
        if type(income) in (int, float):
            indicator["income_per_second"] = income
        if type(expense) in (int, float):
            indicator["expense_per_second"] = expense
        if type(income) in (int, float) and type(expense) in (int, float):
            indicator["net_per_second"] = round(income - expense, 3)
        old = (previous or {}).get("economy", {}).get(name, {}).get("amount")
        if type(amount) in (int, float) and type(old) in (int, float) and elapsed_seconds:
            change = amount - old
            indicator["change_since_previous"] = round(change, 3)
            indicator["observed_change_per_second"] = round(change / elapsed_seconds, 3)
            indicator["observation_interval_seconds"] = round(elapsed_seconds, 1)
        if indicator:
            resources[name] = indicator
    roles = {}
    for typ in ("ARMCOM", "ARMAP"):
        units = [u for u in own if u.get("type") == typ and u.get("build") == 100]
        if units:
            roles[typ] = {"count": len(units), "orders": dict(sorted(Counter(
                str(u.get("order") or "unknown") for u in units).items())),
                "build_options": sorted(set((catalog or {}).get(typ, [])))}
    return {"tick": observation["tick"], "economy": economy,
            "economy_indicators": resources,
            "previous_economy_tick": previous_tick,
            "economy_guidance": {
                "interpretation": "Income and expense are current rates per second; observed change is the stock delta divided by elapsed game seconds. Use both because spending during the interval can differ from current rates.",
                "decision": "Choose the solar target by balancing energy risk against metal reserve and flow, construction opportunity cost, and current build progress. Avoid requesting another solar collector automatically when metal is scarce or falling; increase power when the observed energy deficit or falling reserve threatens construction or metal extraction and the metal cost is supportable.",
                "production_coordination": "Aircraft are ordered one at a time. When extra solar power is requested, noncritical construction waits for the current aircraft to finish; the next aircraft waits for solar completion. At or below 10% energy storage, solar construction starts immediately even if an aircraft is being built.",
                "critical_energy_guard": "If energy storage is at or below 10%, and both net energy flow and observed stock trend are negative, the executor will raise energy_target to at least 2 solar collectors. This safety floor takes priority because energy shortage can stop construction and metal extraction."
            },
            "own_builders_and_factories": roles, "last_applied_order": last_order,
            "own_types": dict(sorted(Counter(str(unit.get("type") or "unknown") for unit in own).items())),
            "visible_enemy_types": dict(sorted(Counter(str(unit.get("type") or "unknown") for unit in visible).items())),
            "radar_contacts": len(observation.get("radar_contacts") or []), "phase": policy.phase,
            "current": {"attack_group": policy.group_size, "risk": policy.allow_risky_actions,
                        "energy_target": getattr(policy, "energy_target", 1)},
            "extra_solar_pending": getattr(policy, "extra_solar_pending", None) is not None,
            "extra_solar_failed": getattr(policy, "extra_solar_failed", False),
            "opening_metal_site": policy.metal_site() if hasattr(policy, "metal_site") else None,
            "knowledge": relevant_rules(observation, policy, enabled=knowledge_enabled)}


def apply_battle_economy_guard(plan: dict[str, Any], state: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Protect the air-battle economy from a critical, actively worsening energy deficit."""
    energy = state.get("economy_indicators", {}).get("energy", {})
    fraction = energy.get("storage_fraction")
    net = energy.get("net_per_second")
    trend = energy.get("observed_change_per_second")
    if (type(fraction) in (int, float) and fraction <= 0.10
            and type(net) in (int, float) and net < 0
            and type(trend) in (int, float) and trend < 0):
        guarded = dict(plan)
        if guarded["energy_target"] < 2:
            guarded["energy_target"] = 2
            return guarded, "critical_energy_reserve_with_negative_net_and_stock_trend"
    return plan, None


def validate_battle_plan(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != {"attack_group", "risk", "energy_target"}:
        raise LLMError("Air plan must contain exactly attack_group, risk and energy_target")
    if type(raw["attack_group"]) is not int or not 2 <= raw["attack_group"] <= 4:
        raise LLMError("Air plan has invalid attack_group")
    if type(raw["risk"]) is not bool:
        raise LLMError("Air plan has invalid risk")
    if type(raw["energy_target"]) is not int or not 1 <= raw["energy_target"] <= 3:
        raise LLMError("Air plan has invalid energy_target")
    return raw


def battle_plan(profile: dict[str, Any], state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    profile = validate_profile(profile)
    instruction = ("You are an RTS air-battle planner. Use only this player-visible JSON. Return ONLY a JSON object "
                   "with exactly attack_group integer 2..4 (aircraft per production wave), energy_target integer "
                   "1..3 (target completed solar collectors including the starting one), and risk boolean "
                   "(true allows scouting and new attacks against currently visible enemies; false stops issuing "
                   "new scouting and attack orders). economy_indicators provides current income and expense rates per "
                   "second, net flow, and observed stock change per second over the previous interval. Compare these "
                   "with any sourced ARM solar collector costs and output present in knowledge. Select energy_target by weighing energy "
                   "shortage risk against metal affordability and trend; do not blindly add power while metal reserves "
                   "are scarce or declining, and do not ignore falling energy reserves that can stall construction or "
                   "extraction. Account for the resources spent during construction. Use the included sourced "
                   "game-mechanics facts when relevant, but distinguish "
                   "them from this match's observations and do not infer unavailable placement quality or progress. "
                   "An applied order is not necessarily complete. Never infer hidden enemy positions "
                   "or invent units/orders. /no_think")
    # Same reasoning-preamble budget as plan(): truncation breaks structured output.
    body = {"model": profile["model"], "messages": [{"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(state, ensure_ascii=False, separators=(",", ":"))}],
            "temperature": 0, "max_tokens": 512, "response_format": {"type": "json_object"}}
    start = time.monotonic()
    result = request(profile, "/chat/completions", body)
    try:
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str) or len(content) > 8192:
            raise LLMError("Invalid air plan content")
        parsed = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise LLMError("LLM did not return JSON air plan") from error
    validated = validate_battle_plan(parsed)
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    metrics = {"latency_ms": round((time.monotonic() - start) * 1000),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}
    return validated, metrics

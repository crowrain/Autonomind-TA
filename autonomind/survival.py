"""ARM survival strategies using the baseline's deterministic executor."""
from __future__ import annotations

from typing import Any

from .policy import Action, BaselineError, BaselinePolicy, BuildTask


class SurvivalPolicy(BaselinePolicy):
    def __init__(self, catalog: dict[str, Any], map_info: dict[str, Any], style: str,
                 terrain: dict[str, Any] | None = None, siting_revision: int = 2):
        if style not in ("defense", "offense"):
            raise BaselineError("Unknown survival strategy")
        super().__init__(catalog, map_info, terrain=terrain, siting_revision=siting_revision)
        self.style = style
        self.config.update({"attack_group": 5 if style == "defense" else 2,
                            "factory_queue": 3 if style == "defense" else 5,
                            "max_builders": 2})
        # Defense towers prefer map corridors (chokepoints) over fixed offsets;
        # the baseline fixed-offset placement remains the fallback.
        if style == "defense" or self.siting_revision >= 12:
            self.terrain_defense = True
        self.fallback_config = {key: self.config[key] for key in
                                ("attack_group", "factory_queue", "max_builders")}

    def _ensure_roles(self, own: list[dict[str, Any]]) -> None:
        initialized = self.commander_type is not None
        super()._ensure_roles(own)
        if initialized:
            return
        if self.commander_type != "ARMCOM":
            raise BaselineError("Survival scenarios require the ARM commander")
        if self.style == "defense":
            self.role_types["defense"] = self._required(self.types["ARMCOM"]["builds"], "ARMLLT", "light laser tower")
        elif self.siting_revision >= 12:
            # Offense previously had no static defence at all.  Make the
            # tower optional here so catalogues without ARMLLT keep working;
            # the reactive task is created only when the role is available.
            tower = "ARMLLT"
            if tower in self.types["ARMCOM"]["builds"] and tower in self.types:
                self.role_types["defense"] = tower

    def _ensure_tasks(self, tick: int, own: list[dict[str, Any]]) -> None:
        builders = [u for u in own if u.get("build") == 100
                    and str(u.get("type", "")).upper() in (self.commander_type, self.builder_type)]
        capacity = max(1, len(builders))
        # A second extractor and solar collector precede the extra tower or factory.
        desired = (["metal", "energy", "defense", "factory", "metal", "energy", "defense", "energy"]
                   if self.style == "defense" else
                   ["metal", "energy", "factory", "metal", "energy", "metal", "energy"])
        if self.naval_enabled:
            # Water maps: the coastal shipyard follows the ground factory so the
            # naval fleet is fielded alongside the army (the Dire Straits lesson).
            desired.insert(desired.index("factory") + 1, "shipyard")
        while self._build_slot_users(own) < capacity:
            role = None
            seen: dict[str, int] = {}
            for candidate in desired:
                seen[candidate] = seen.get(candidate, 0) + 1
                have = len(self._completed(own, self.role_types[candidate])) + sum(
                    t.role == candidate and t.status in ("pending", "assigned") for t in self.tasks.values())
                failures = sum(t.role == candidate and t.status == "failed" for t in self.tasks.values())
                if have < seen[candidate] and failures < 3:
                    role = candidate
                    break
            if role is None:
                break
            self.task_sequence += 1
            task_id = f"build-{self.task_sequence:03d}"
            self.tasks[task_id] = BuildTask(task_id, role, self.role_types[role], tick, updated_tick=tick)

    def _scout_and_army(self, own: list[dict[str, Any]], enemies: list[dict[str, Any]],
                        radar: list[dict[str, Any]], queues: dict[int, dict[str, Any]],
                        used: set[int]) -> list[Action]:
        if self.style == "offense":
            return super()._scout_and_army(own, enemies, radar, queues, used)
        # Hold near the commander; the normal defense controller intercepts visible threats.
        commanders = self._completed(own, "ARMCOM")
        if not commanders:
            return []
        commander = commanders[0]["id"]
        ids = [u["id"] for u in own if u.get("build") == 100 and u.get("id") not in used
               and str(u.get("type", "")).upper() in self.combat_types
               and not self._has_target(self._queue(queues, u["id"]), commander, ("guard",))]
        return [Action({"units": ids[start:start + 64], "kind": "guard", "target": commander,
                        "append": False}, "defensive reserve guards commander")
                for start in range(0, len(ids), 64)]

    def summary(self) -> dict[str, Any]:
        return {**super().summary(), "survival_style": self.style}

"""Deterministic stage-2 strategy operating only on player-view observations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .metal import deposit_cells, extractor_point, metal_sites, over_deposit
from .terrain_placement import defense_sites


Point = tuple[int, int]

# Stall detection for an assigned builder (see _reconcile). A position within
# this radius of one already seen counts as a revisit, which filters in-place
# jitter; the seen window is bounded so long routes stay cheap.
_BUILDER_REVISIT_RADIUS_SQ = 16 ** 2
_BUILDER_SEEN_LIMIT = 160
# Real-distance improvement (px) toward the site that counts as substantial
# progress; backs the build_total_ticks total-time limit in _reconcile. Kept in
# real px (not squared px) so the bar does not shrink as the builder nears.
_BUILDER_PROGRESS_DELTA = 128
# OA's 16px build-plot size; map.info features are listed in these tiles.
_PLOT_PIXELS = 16
# Building footprints in OA build plots, from the game data's units/*.FBI
# FootprintX/Z. OA validates the whole footprint against features and heights
# (Match::building_site), not just the ordered point, so the legacy siting --
# a fixed point clearance -- sited plots a tree overlapped just past the
# point but inside the footprint; OA refused them only after the builder's
# walk and the order vanished (missing_build_order; The Pass build-003: a
# 6x6 ARMLAB at (810,240) with Tree5 at (848,272), 49px from the point,
# inside the snapped 96px footprint). Facing east/west swaps the footprint's
# width and depth, so the check uses the square bound of each footprint.
_BUILDING_FOOTPRINTS: dict[str, tuple[int, int]] = {
    "ARMMEX": (3, 3), "CORMMEX": (3, 3),
    "ARMSOLAR": (5, 5), "CORSOLAR": (5, 5),
    "ARMLAB": (6, 6), "CORLAB": (6, 6),
    "ARMMAKR": (3, 3), "CORMAKR": (4, 3),
    "ARMSY": (8, 8), "CORSY": (8, 8),
    "ARMLLT": (2, 2), "CORLLT": (2, 2),
}
# An enemy structure standing on a build plot holds it: OA's build-site
# kickout moves only the placer's own units, so the site stays blocked until
# the order fails after the builder's blocked wait (The Pass build-006: enemy
# CORMEX extractors took both of the map's remaining metal veins while the
# builders marched to them, 300+ ticks of blocked retries each). Enemy static
# positions are remembered this long -- visibility flickers and builders walk
# for thousands of ticks -- and metal sites within the contested radius of a
# remembered hold are skipped like visible enemies.
_ENEMY_SITE_MEMORY_TICKS = 9600
# A visible static enemy within this radius of an assigned site blocks the
# plot, so the task is reset early instead of burning the builder's walk and
# OA's blocked-retry loop.
_ENEMY_BLOCK_RADIUS_SQ = 96 ** 2
# A shipyard site needs dry, builder-reachable ground near its footprint.
# Constructors cannot wade deep water (ARMCK MaxWaterDepth 25 against the
# commander's 35), and a builder that cannot reach the shore never completes
# the approach -- the order wanders or fails (Ice Scream build-004: three
# channel sites with the dry shore 168px+ from the footprint, ARMCK circling
# 14000+ ticks without closing, the commander -- the only unit that wades
# deep enough -- the one that could build). The nearest dry reachable cell
# must lie within this many pixels of the footprint: 128 keeps the proven
# Barrier Reef shore (dry ground 112px from the yard, built to completion)
# while refusing Ice Scream's channel, so the task fails at once instead of
# stranding builders and burning sites.
_SHIPYARD_SHORE_REACH_SQ = 128 ** 2
# Revision 6 widens the shipyard search and ranks candidates by the
# reachable-shore approach distance (the builder flood's cell distance to the
# nearest dry cell within the shore reach) instead of the straight line: the
# nearest deep-water block is not the quickest to reach. On Ice Scream the
# closest channel site sits across the plateau cliff whose only walkable
# approach loops south and west (fb56e33a build-004: a 7064px walk for a
# 1894px displacement, ~7000 ticks before the yard broke ground), while a
# lake 2674px away with a gentle plateau approach took ~3000 ticks (stepped-
# clock experiment on OA 0.9.8, seed 4242). 3200px reaches the alternative
# water bodies around an Ice Scream-like base without searching the whole
# map. Kept a module constant rather than a config key: the policy config is
# part of the replay fingerprint, and a new key would break replaying
# journals recorded before this revision.
_SHIPYARD_APPROACH_RANGE = 3200
# Revision 7 constants (strategy behaviour, not siting). Kept as module
# constants for the same replay reason as _SHIPYARD_APPROACH_RANGE: a new
# config key would change the policy fingerprint of new recordings against
# old journals. _REACTIVE_METAL_EXTRA caps the extractors built beyond
# metal_target while a drained reserve shows the factory spending every unit
# of income; _METAL_EXPANSION_PERCENT is the reserve fraction at or below
# which that expansion queues one more extractor (the mirror of the
# energy-crisis reactive solar, which uses the energy_crisis_percent config).
_REACTIVE_METAL_EXTRA = 3
_METAL_EXPANSION_PERCENT = 25
# Revision 8 constants (strategy behaviour, not siting). Kept as module
# constants for the same replay reason as the revision-7 ones: a new config
# key would change the policy fingerprint of new recordings against old
# journals, and user settings files must keep loading unchanged.
# _SELF_WIPE_LIMIT caps how many times one build task may be retried for
# free after the controller's own defence order wiped its build order. The
# commander evade move is append=false, so it replaces the queue and cancels
# a live build order (Ice Scream 42dcf2bd build-018 and 8c4f74a1 build-014:
# the evade fired twice per battle under fire, each time burning an attempt
# and blacklisting a good site while the assault continued). _SELF_WIPE_
# COOLDOWN is the bounded pause between the wipe and the retry: the threat
# that caused the wipe gets time to move on instead of meeting the builder
# again immediately. Both bounds keep construction from halting or looping
# forever -- after the limit the normal missing_build_order accounting
# resumes, and the stall/total-time backstops still apply to assigned tasks.
_SELF_WIPE_LIMIT = 3
_SELF_WIPE_COOLDOWN = 600
# Revision 8 widens the shipyard plot-water check. OA validates the yard's
# real per-plot heights when the builder arrives, and the coarse recorded
# grids alias the shallow shelf beside a deep-water cell (Ice Scream
# 8c4f74a1 build-014 attempt 2: the 48px cell (3240,5688) sampled deep and
# the snapped 128px footprint window sampled deep (0..15), but the shelf
# cells 32px south -- heights 36..58 against the sea-30 threshold -- are
# exactly where the commander stopped 32px from the plot and OA dropped the
# order). Requiring every terrain cell overlapping the footprint expanded
# by this margin to sample deep enough refuses shelf-hugging sites while
# keeping open-water ones (the completed (5016,7032) yard passes with room
# to spare). The check is a preference, not a hard requirement: when no
# clean site exists the revision-7 siting still applies, so a yard is never
# refused for want of a margin.
_SHIPYARD_WATER_MARGIN = 32
# Revision 12 adds a bounded reactive ground-defence response to the
# offensive survival strategy.  It is driven only by enemies in the current
# player view; radar contacts remain unidentified and are never promoted to
# unit facts.  The cap limits spending while still allowing a destroyed tower
# to be replaced.
_REACTIVE_DEFENSE_CAP = 2

# Revision 13 keeps failed-site memory bounded.  A blocked plot can become
# usable again after a wreck is gone or a route opens; a permanent set caused
# later tasks to fail with no_available_site even while builders were busy.
# The timeout reuses the existing build_total_ticks setting, so no new user
# configuration key or replay fingerprint field is needed.
_SITE_BLOCK_TTL_FALLBACK = 9600

# Revision 15 uses damage as evidence of danger, not as evidence of an
# attacker's identity or position. The alert is deliberately short; site
# hazards use the existing build_stall_ticks/contested_radius settings and
# expire, so a single hit cannot disable construction for the rest of a match.
_DAMAGE_ALERT_TICKS = 1200
_SITE_HAZARD_LIMIT = 64


class BaselineError(ValueError):
    """The loaded game cannot support the fixed baseline."""


# Plan zones (docs/architecture.md): a 3x3 grid over the map extent, the same
# sectors worldmodel.sector_of issues to the planner.  Only v2-injected tasks
# carry a zone; v1-native tasks keep zone=None and site exactly as before.
_ZONE_COORDS: dict[str, tuple[int, int]] = {
    "nw": (0, 0), "n": (1, 0), "ne": (2, 0),
    "w": (0, 1), "center": (1, 1), "e": (2, 1),
    "sw": (0, 2), "s": (1, 2), "se": (2, 2),
}


@dataclass
class BuildTask:
    task_id: str
    role: str
    unit_type: str
    created_tick: int
    point: Point | None = None
    zone: str | None = None
    builder_id: int | None = None
    builder_best_dist: int | None = None
    builder_seen: list[Point] = field(default_factory=list)
    builder_progress_dist: int | None = None
    builder_progress_tick: int = -1
    status: str = "pending"
    attempts: int = 0
    updated_tick: int = 0
    progress: int = -1
    last_error: str | None = None
    # Tick the current build order was issued (revision 8: the self-wipe
    # check compares defence-move ticks against it; internal, not in view()).
    order_tick: int = -1
    # Revision 13: the last observed incomplete frame and the first tick a
    # pending task could not be sited.  These are internal bookkeeping, not
    # new journal fields or configuration.
    structure_id: int | None = None
    no_site_since: int | None = None

    def view(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "role": self.role, "type": self.unit_type,
            "point": list(self.point) if self.point is not None else None,
            "zone": self.zone,
            "builder": self.builder_id, "status": self.status,
            "attempts": self.attempts, "updated_tick": self.updated_tick,
            "progress": self.progress, "last_error": self.last_error,
        }


@dataclass(frozen=True)
class Action:
    arguments: dict[str, Any]
    reason: str
    task_id: str | None = None
    priority: bool = False

    @property
    def units(self) -> tuple[int, ...]:
        return tuple(self.arguments["units"])


@dataclass
class Decision:
    actions: list[Action]
    notes: list[str]
    tasks: list[dict[str, Any]]


DEFAULT_CONFIG: dict[str, int] = {
    "version": 1,
    "metal_target": 3,
    "energy_target": 3,
    "max_builders": 2,
    "factory_queue": 3,
    "factory_water_margin": 128,
    "factory_clear_radius": 128,
    "factory_stall_ticks": 9600,
    "air_threat_memory_ticks": 9600,
    "attack_group": 3,
    "attack_point_hold": 128,
    "build_stall_ticks": 600,
    "build_total_ticks": 9600,
    "max_build_attempts": 4,
    "commander_danger_radius": 360,
    "commander_build_range": 1024,
    "base_defense_radius": 900,
    "scout_arrival_radius": 96,
    "sweep_idle_ticks": 4800,
    "sweep_blind_ticks": 19200,
    "sweep_stall_ticks": 38400,
    "sweep_radius": 256,
    "contested_radius": 192,
    "feature_clearance": 32,
    "energy_crisis_percent": 15,
    "reactive_energy_cap": 2,
    "synth_max": 1,
    "synth_energy_net_min": 70,
    "synth_metal_net_max": 3,
    "synth_metal_fraction_max": 30,
    "reclaim_radius": 640,
    "point_search_radius": 640,
    "naval_water_ratio": 15,
    # A 4-ship fleet was picked off piecemeal by enemy navy raids; a larger
    # all-combat fleet holds the water better.
    "naval_max_ships": 6,
    # Water block radius (px) around a shipyard site; must cover the 8x8
    # (128px) yard footprint so the whole base sits in water.
    "shipyard_water_clearance": 64,
    # ARMSY MinWaterDepth: OA building_site refuses a yard whose footprint is
    # not this deep, so shipyard siting targets water at least this deep.
    "shipyard_min_water_depth": 30,
    # The constructor walks out to the waterline to raise the yard, so the
    # shipyard search reaches further from the base than the ground build range.
    "shipyard_build_range": 2048,
    # Max height step (map height units) a builder can climb between neighbouring
    # cells. OA drops a route across a plot steeper than the unit's max_slope
    # (runtime_net.cpp) and rejects a build site whose plot slope is too steep
    # (runtime_build_site_check.cpp), so siting must keep to ground the builder
    # can actually reach. Kept modest so a base sitting in a bowl keeps its flat
    # floor reachable while the surrounding cliffs stay cut off.
    "builder_max_climb": 20,
}


class BaselinePolicy:
    """A small fixed strategy with explicit build tasks and failure recovery."""

    def __init__(self, catalog: dict[str, Any], map_info: dict[str, Any],
                 config: dict[str, int] | None = None, terrain: dict[str, Any] | None = None,
                 siting_revision: int = 2):
        self.config = dict(DEFAULT_CONFIG)
        # Siting behaviour generation, kept out of the config fingerprint so
        # journals recorded before versioning still match: 1 = legacy grid and
        # unguarded shipyard siting, 2 = finest-fit grid + own-unit guard,
        # 3 = build-site slope proxy, 4 = footprint-exact feature check,
        # shipyard shore reach and enemy-structure metal memory, 5 = shipyard
        # plot-water check against the recorded elevation grid, 6 = shipyard
        # siting ranked by reachable-shore approach distance over a widened
        # search radius, 7 = strategy behaviour on top of revision 6: the
        # commander keeps his idle repair/reclaim work within
        # commander_build_range of the base (the reclaim/repair chains dragged
        # him across the map into enemy territory -- Ice Scream losses), a
        # drained metal reserve queues another extractor while unclaimed sites
        # remain (the fixed metal_target cap left the army metal-limited for
        # the whole match), and army attack/guard orders are batched per group
        # instead of one order per unit (the six-order step budget trickled
        # single-unit attacks). Journals recorded with revisions 1-6 replay
        # with their recorded behaviour; revision 8 adds the
        # under-fire construction handling: self-wiped build orders are
        # retried bounded and free, an idle commander beyond the work radius
        # walks home, shipyard siting prefers enemy-free shelf-clean water,
        # and the post-death empty observation stops marking builders lost.
        # Revision 9 (new recordings) extends the home-work boundary to
        # dedicated constructors: their repair/reclaim orders otherwise drag
        # them into enemy territory.
        # Revision 10 keeps dedicated constructors' build tasks inside the
        # same home radius, eliminating solo trips to distant enemy territory.
        # Revision 11 clears idle or reclaiming builders from the factory
        # clearance zone before they can block production.
        # Revision 12 adds reactive base defence to the offensive survival
        # strategy: a visible threat can queue a light laser tower, defence
        # work gets priority, and its site avoids visible enemies.  The LLM
        # plan and all configuration keys remain unchanged.
        # Revision 13 adds one-shot reclaim work, bounded site memory and
        # no-site waiting, observed-frame loss attribution, observed-threat
        # siting for every building, and catalog-driven air/AA defence.
        # Revision 15 adds bounded damage/loss site hazards, builder-capacity
        # gating for reactive metal, and a conservative damage-only defence
        # response that never invents an attacker or target.
        self.siting_revision = siting_revision
        self.allow_risky_actions = True
        supplied = config or {}
        if set(supplied) - set(DEFAULT_CONFIG):
            raise BaselineError("Unknown baseline settings")
        self.config.update(supplied)
        for name, value in self.config.items():
            if type(value) is not int or value < 1:
                raise BaselineError(f"Invalid baseline setting: {name}")
        if self.config["version"] != 1:
            raise BaselineError("Unsupported baseline version")

        types = catalog.get("types")
        if not isinstance(types, list) or not types:
            raise BaselineError("The unit catalogue is empty")
        self.types: dict[str, dict[str, Any]] = {}
        for record in types:
            if not isinstance(record, dict) or not isinstance(record.get("type"), str):
                raise BaselineError("Invalid unit catalogue entry")
            name = record["type"].upper()
            self.types[name] = {**record, "type": name,
                                "builds": [str(item).upper() for item in record.get("builds") or []],
                                "weapons": list(record.get("weapons") or [])}

        self.width, self.height = map_info.get("width"), map_info.get("height")
        if any(type(value) is not int or value <= 0 for value in (self.width, self.height)):
            raise BaselineError("Invalid map dimensions")
        self.metal_map = map_info
        # Reachability floods over a coarser elevation grid than the metal map.
        # The metal grid is fetched at plot resolution for deposit centring, but
        # a plot-resolution sample can alias a narrow cliff into flat ground, so
        # build siting uses the cell=64 elevation grid (the one the journal
        # records) when the caller supplies it, falling back to the metal map.
        self.terrain_map = terrain if isinstance(terrain, dict) else map_info
        self.metal: list[Point] = []
        self.deposits = deposit_cells(map_info)

        self.tasks: dict[str, BuildTask] = {}
        self.blocked_points: set[Point] = set()
        self.rejected_production: set[tuple[int, str]] = set()
        self.base: Point | None = None
        self.commander_type: str | None = None
        self.builder_type: str | None = None
        self.role_types: dict[str, str] = {}
        self.combat_types: list[str] = []
        # Anti-air readiness (catalog-driven): the factory's own anti-air
        # units and the enemy air units that raid the base.
        self.aa_types: list[str] = []
        self.air_threat_types: set[str] = set()
        self._last_air_threat: int | None = None
        # Naval readiness (water maps): a coastal shipyard and a small warship
        # fleet, because ground units cannot fight enemy navies.
        self.naval_enabled = False
        self.naval_warship_types: list[str] = []
        self.naval_types: set[str] = set()
        self.naval_production_sequence = 0
        self.build_sequence: list[str] = []
        self.sequence_index = 0
        self.task_sequence = 0
        self.production_sequence = 0
        self.scout_sequence = 0
        self.scout_targets: list[Point] = []
        self.last_tick = 0
        # Committed combat target with hysteresis: the army keeps pursuing the
        # same enemy while it stays visible instead of re-targeting every
        # decision and turning around mid-march.
        self._combat_target_id: int | None = None
        self._combat_point: Point | None = None
        # Enemy sighting memory and sweep state: a silent enemy hides in its
        # base, so the army advances toward the last known position instead of
        # waiting at home forever.
        self._last_enemy_seen: tuple[int, Point] | None = None
        self._sweep_target: Point | None = None
        self._sweep_target_since: int | None = None
        self._sweep_visited: list[Point] = []
        # Factory exit guard: water-aware siting, builder clearance around the
        # spawn exit, and production-drought detection (a blocked exit
        # head-blocks the whole factory queue).
        self._water_cache: set[tuple[int, int]] | None = None
        self._deep_water_cache: set[tuple[int, int]] | None = None
        self._reachable_cache: set[tuple[int, int]] | None = None
        self._reachable_dist_cache: dict[tuple[int, int], int] | None = None
        self._prev_combat_count: int | None = None
        self._combat_output_tick: int = 0
        self._factory_stall_notified = False
        # Defense placement may prefer map corridors (chokepoints) over fixed
        # offsets; enabled by survival defense, off for the plain baseline.
        self.terrain_defense = False
        self._terrain_sites: list[Point] | None = None
        # Optional metal synthesizer (side+"MAKR"); None when the side cannot build one.
        self.synth_type: str | None = None
        self._feature_cache: list[tuple[int, int, int, int]] | None = None
        # Health of own units as of the previous decision, for damage detection.
        self._prev_health: dict[int, int] = {}
        self._feature_centers: list[tuple[int, int, str]] | None = None
        # Positions of static enemy structures, with the tick their hold
        # expires (_remember_enemy_holds); metal siting skips sites near them.
        self._enemy_holds: dict[Point, int] = {}
        # Revision 8: builder id -> tick of the last defence move the
        # controller issued to it while its build order was still in the
        # queue (the move cancels the order -- append=false replaces it),
        # and the per-task count of free self-wipe retries.
        self._defense_wipes: dict[int, int] = {}
        self._self_wipes: dict[str, int] = {}
        # Revision 13: expired blocked plots and one-shot reclaim work.  The
        # latter is keyed by builder so another constructor can still try a
        # feature if the first order was explicitly refused or deferred.
        self._blocked_point_expiry: dict[Point, int] = {}
        self._reclaim_attempted: set[tuple[int, Point]] = set()
        # Revision 15: health/type history detects damage without confusing
        # OA's reused unit IDs with a newly damaged unit. Completed structures
        # are tracked separately because a destroyed completed building is no
        # longer an active BuildTask and would otherwise be forgotten.
        self._prev_health_types: dict[int, str] = {}
        self._last_damage_tick: int | None = None
        self._commander_damage_tick: int | None = None
        self._completed_structures: dict[tuple[int, str], Point] = {}
        self._site_hazards: dict[Point, int] = {}

    def _ensure_roles(self, own: list[dict[str, Any]]) -> None:
        if self.commander_type is not None:
            return
        commanders = [unit for unit in own if str(unit.get("type", "")).upper().endswith("COM")
                      and unit.get("build") == 100]
        if len(commanders) != 1:
            raise BaselineError("Expected one completed local commander at baseline start")
        commander = commanders[0]
        self.commander_type = str(commander["type"]).upper()
        side = "ARM" if self.commander_type == "ARMCOM" else "CORE" if self.commander_type == "CORCOM" else None
        if side is None:
            raise BaselineError(f"Unsupported commander type: {self.commander_type}")
        builds = self.types[self.commander_type]["builds"]
        self.role_types = {
            "metal": self._required(builds, side + "MEX", "metal extractor"),
            "energy": self._required(builds, side + "SOLAR", "solar collector"),
            "factory": self._required(builds, side + "LAB", "ground factory"),
        }
        # The synthesizer is optional: the reactive economy uses it only when
        # the side can actually build one.
        makr = side + "MAKR"
        self.synth_type = makr if makr in builds else None
        if self.synth_type is not None:
            self.role_types["synth"] = self.synth_type
        factory_builds = self.types[self.role_types["factory"]]["builds"]
        self.builder_type = self._required(factory_builds, side + "CK", "construction unit")
        preferred = [side + "PW", side + "AK", side + "ROCK", side + "STORM",
                     side + "HAM", side + "THUD"]
        candidates = [name for name in factory_builds if name in self.types
                      and self.types[name].get("weapons") and self.types[name].get("speed", 0) > 0
                      and name != self.builder_type]
        self.combat_types = [name for name in preferred if name in candidates]
        self.combat_types.extend(sorted(name for name in candidates if name not in self.combat_types))
        if not self.combat_types:
            raise BaselineError("The ground factory has no mobile combat unit")
        # Anti-air readiness, driven by the catalog: the factory's own
        # anti-air units (named "Anti-Air", e.g. ARMJETH "Anti-Air Kbot")
        # and the enemy air units that raid the base (Fighters, Bombers,
        # Gunships). Names come from the installed game data, so this
        # follows whatever the catalog provides.
        self.aa_types = [name for name in self.combat_types
                         if "anti-air" in (str(self.types[name].get("name", "")) + " "
                                           + str(self.types[name].get("description", ""))).lower()
                         and self.types[name].get("speed", 0) > 0]
        self.air_threat_types = {name for name, record in self.types.items()
                                 if any(word in (str(record.get("name", "")) + " "
                                                 + str(record.get("description", ""))).lower()
                                        for word in ("fighter", "bomber", "gunship"))}
        # Naval readiness: water-heavy maps get a shipyard and warships, since
        # ground units cannot reach enemy navies (the Dire Straits lesson).
        naval_builds: set[str] = set()
        for name, record in self.types.items():
            if "produces ships" in (str(record.get("name", "")) + " "
                                    + str(record.get("description", ""))).lower():
                naval_builds |= set(record.get("builds") or [])
        self.naval_types = {name for name in naval_builds
                            if name in self.types and self.types[name].get("speed", 0) > 0}
        shipyard = side + "SY"
        water = self._water_cells()
        cells_x, cells_z = self.metal_map.get("cells_x"), self.metal_map.get("cells_z")
        if (shipyard in builds and type(cells_x) is int and type(cells_z) is int
                and cells_x > 0 and cells_z > 0 and water
                and len(water) * 100 > cells_x * cells_z * self.config["naval_water_ratio"]):
            self.naval_enabled = True
            self.role_types["shipyard"] = shipyard
            # OA's catalogue lists the record-0 NOWEAPON placeholder in the
            # weapons of every unarmed unit (construction ships, transports),
            # so a truthy weapons check lets them into the warship list. Require
            # at least one weapon beyond that placeholder.
            warships = [name for name in self.types[shipyard]["builds"]
                        if name in self.types and self.types[name].get("speed", 0) > 0
                        and any(str(w).upper() != "NOWEAPON"
                                for w in (self.types[name].get("weapons") or []))]
            warships.sort(key=lambda name: (-(self.types[name].get("sonar") or 0), name))
            self.naval_warship_types = warships
        x, _, z = commander["position"]
        self.base = (x, z)
        self.metal = [tuple(extractor_point(self.metal_map, site)) for site in
                      metal_sites(self.metal_map, self.base, self.width, self.height)]
        self.scout_targets = sorted(self.metal, key=lambda point: (self._distance(self.base, point), point))
        self.scout_targets.extend(point for point in [(self.width // 2, self.height // 2),
                                  (0, 0), (self.width - 1, 0), (0, self.height - 1),
                                  (self.width - 1, self.height - 1)] if point not in self.scout_targets)
        self.build_sequence = ["metal", "energy", "factory"]
        if self.naval_enabled:
            self.build_sequence.append("shipyard")
        while (self.build_sequence.count("metal") < self.config["metal_target"]
               or self.build_sequence.count("energy") < self.config["energy_target"]):
            if self.build_sequence.count("metal") < self.config["metal_target"]:
                self.build_sequence.append("metal")
            if self.build_sequence.count("energy") < self.config["energy_target"]:
                self.build_sequence.append("energy")

    @staticmethod
    def _required(builds: Iterable[str], name: str, description: str) -> str:
        if name not in builds:
            raise BaselineError(f"The baseline cannot find its {description}: {name}")
        return name

    @staticmethod
    def _distance(left: Point, right: Point) -> int:
        return (left[0] - right[0]) ** 2 + (left[1] - right[1]) ** 2

    def _block_site(self, point: Point, tick: int, ttl: int | None = None) -> None:
        """Remember a refused plot, expiring it only for new recordings."""
        self.blocked_points.add(point)
        if self.siting_revision >= 13:
            self._blocked_point_expiry[point] = tick + (
                ttl or self.config.get("build_total_ticks", _SITE_BLOCK_TTL_FALLBACK))

    def _expire_blocked_sites(self, tick: int) -> None:
        if self.siting_revision < 13:
            return
        for point, expiry in list(self._blocked_point_expiry.items()):
            if expiry <= tick:
                self.blocked_points.discard(point)
                del self._blocked_point_expiry[point]

    def _expire_site_hazards(self, tick: int) -> None:
        if self.siting_revision < 15:
            return
        for point, expiry in list(self._site_hazards.items()):
            if expiry <= tick:
                del self._site_hazards[point]

    def _near_site_hazard(self, point: Point, tick: int | None = None) -> bool:
        """Whether recent own damage/loss makes this plot unwise to use.

        This is a conservative construction heuristic, not a claim about an
        invisible enemy. It is bounded and uses the existing contested radius
        rather than adding a user-facing configuration key.
        """
        if self.siting_revision < 15:
            return False
        if tick is None:
            tick = self.last_tick
        radius = self.config["contested_radius"] ** 2
        return any(self._distance(point, hazard) <= radius
                   for hazard, expiry in self._site_hazards.items() if expiry > tick)

    def _mark_site_hazard(self, point: Point, tick: int) -> None:
        """Add a bounded, insertion-ordered hazard memory."""
        self._site_hazards[point] = tick + self.config["build_stall_ticks"]
        while len(self._site_hazards) > _SITE_HAZARD_LIMIT:
            del self._site_hazards[next(iter(self._site_hazards))]

    def _damage_alert_active(self, tick: int) -> bool:
        return (self.siting_revision >= 15 and self._last_damage_tick is not None
                and tick - self._last_damage_tick <= _DAMAGE_ALERT_TICKS)

    def _damage_only_active(self, tick: int, own: list[dict[str, Any]],
                            enemies: list[dict[str, Any]]) -> bool:
        """Damage is present but no visible potential threat is near.

        In this state the controller may guard/recall and build a bounded tower,
        but must not turn a radar contact or unknown damage source into a
        fabricated unit target.
        """
        return (self._damage_alert_active(tick)
                and not self._visible_defense_threats(own, enemies))

    def _is_base_asset(self, unit: dict[str, Any], own: list[dict[str, Any]]) -> bool:
        """Limit damage alerts to the commander and known completed structures.

        Mobile units and newly appearing frames are excluded: OA can reuse an
        ID, and a health decrease alone cannot establish a new unit's history.
        """
        unit_type = str(unit.get("type", "")).upper()
        if unit_type == self.commander_type:
            return True
        if (unit.get("build") != 100 or self.types.get(unit_type, {}).get("speed", 0) != 0
                or (unit.get("id"), unit_type) not in self._completed_structures):
            return False
        position = self._position(unit)
        if (self.base is not None
                and self._distance(position, self.base) <= self.config["base_defense_radius"] ** 2):
            return True
        commanders = self._completed(own, self.commander_type) if self.commander_type else []
        return any(self._distance(position, self._position(commander))
                   <= self.config["commander_danger_radius"] ** 2 for commander in commanders)

    def _note_damage(self, tick: int, own: list[dict[str, Any]], notes: list[str]) -> None:
        """Record own health decreases without inferring the attacker.

        OA can reuse an ID after destruction. Type changes and units that were
        not previously observed as completed structures reset the comparison
        instead of producing a false damage alert.
        """
        if self.siting_revision < 15:
            return
        was_active = self._damage_alert_active(tick)
        current_types: dict[int, str] = {}
        damaged = False
        for unit in own:
            unit_id, unit_type = unit.get("id"), str(unit.get("type", "")).upper()
            if type(unit_id) is not int or not unit_type:
                continue
            current_types[unit_id] = unit_type
            health, previous = unit.get("health"), self._prev_health.get(unit_id)
            if (self._prev_health_types.get(unit_id) == unit_type
                    and type(health) in (int, float) and type(previous) in (int, float)
                    and health < previous and self._is_base_asset(unit, own)):
                self._last_damage_tick = tick
                if unit_type == self.commander_type:
                    self._commander_damage_tick = tick
                self._mark_site_hazard(self._position(unit), tick)
                damaged = True
        self._prev_health_types = current_types
        if damaged and not was_active:
            notes.append("damage alert: own base assets took damage; attacker not inferred")

    def _track_structure_losses(self, tick: int, own: list[dict[str, Any]]) -> None:
        """Remember completed own structures that disappear between observations.

        Own units are present in player-view even without LOS. The empty
        terminal snapshot is skipped just as in revision 8; otherwise a normal
        loss creates a short-lived hazard and prevents an immediate rebuild on
        the same plot. Incomplete frames remain the responsibility of the
        existing BuildTask/structure_lost reconciliation.
        """
        if self.siting_revision < 15 or not own:
            return
        current: dict[tuple[int, str], Point] = {}
        for unit in own:
            unit_id = unit.get("id")
            unit_type = str(unit.get("type", "")).upper()
            if (type(unit_id) is not int or not unit_type or unit.get("build") != 100
                    or self.types.get(unit_type, {}).get("speed", 0) != 0):
                continue
            current[(unit_id, unit_type)] = self._position(unit)
        for (unit_id, unit_type), point in self._completed_structures.items():
            if (unit_id, unit_type) not in current:
                self._mark_site_hazard(point, tick)
                self._block_site(point, tick, self.config["build_stall_ticks"])
        self._completed_structures = current

    def _reactive_builder_available(self, own: list[dict[str, Any]]) -> bool:
        """Revision 15: do not add reactive work beyond completed builder capacity."""
        if self.siting_revision < 15:
            return True
        builders = [unit for unit in own if unit.get("build") == 100
                    and str(unit.get("type", "")).upper() in (self.commander_type, self.builder_type)]
        return bool(builders) and self._build_slot_users(own) < len(builders)

    def _site_wait_active(self, task: BuildTask, tick: int, notes: list[str]) -> bool:
        """Keep a pending task bounded while a builder is free but no site exists.

        Callers only reach this when a builder is available and the site
        search failed, so the bound measures site absence, never builder
        starvation (the fix3 ``no_available_site`` failure mode).
        """
        if self.siting_revision < 13:
            return False
        if task.no_site_since is None:
            task.no_site_since = tick
            task.last_error = "no_available_site"
            task.updated_tick = tick
            notes.append(f"{task.task_id}: no available construction site; waiting")
        return tick - task.no_site_since < self.config["build_total_ticks"]

    def _forget_reclaim(self, action: Action) -> None:
        """Allow an explicitly refused/deferred reclaim to be tried again."""
        if self.siting_revision < 13 or action.arguments.get("kind") != "reclaim":
            return
        point = action.arguments.get("point")
        if not isinstance(point, list) or len(point) not in (2, 3):
            return
        center = (point[0], point[1] if len(point) == 2 else point[2])
        for unit_id in action.arguments.get("units", []):
            self._reclaim_attempted.discard((unit_id, center))

    def _is_air_unit(self, unit: dict[str, Any]) -> bool:
        """Catalog-driven air classification used by typed defence (rev 13)."""
        name = str(unit.get("type", "")).upper()
        if name in self.air_threat_types:
            return True
        if self.siting_revision < 13:
            return False
        record = self.types.get(name, {})
        text = (str(record.get("name", "")) + " " + str(record.get("description", ""))).lower()
        return any(word in text for word in ("air scout", "radar plane"))

    @staticmethod
    def _position(unit: dict[str, Any]) -> Point:
        position = unit.get("position")
        if not isinstance(position, list) or len(position) != 3:
            raise BaselineError("A local unit has no valid position")
        x, z = position[0], position[2]
        if type(x) is not int or type(z) is not int:
            raise BaselineError("A local unit has no valid position")
        return x, z

    def _zone_rect(self, zone: str | None) -> tuple[int, int, int, int] | None:
        """Map rectangle (x0, z0, x1, z1) of a plan zone, or None.

        Mirrors the world model's 3x3 sector grid so a v2-injected task's
        requested sector and the point the executor actually sites agree by
        construction.  Unknown zones return None (treated as unconstrained
        by the caller, which the validator already prevents for plans).
        """
        if not zone or zone not in _ZONE_COORDS:
            return None
        sx, sz = _ZONE_COORDS[zone]
        return (sx * self.width // 3, sz * self.height // 3,
                (sx + 1) * self.width // 3, (sz + 1) * self.height // 3)

    @staticmethod
    def _in_rect(point: Point, rect: tuple[int, int, int, int] | None) -> bool:
        if rect is None:
            return True
        return rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]

    @staticmethod
    def _queue(queues: dict[int, dict[str, Any]], unit_id: int) -> list[dict[str, Any]]:
        value = queues.get(unit_id) or {}
        return [order for order in (value.get("primary") or []) + (value.get("secondary") or [])
                if isinstance(order, dict)]

    @staticmethod
    def _has_build(orders: list[dict[str, Any]], unit_type: str) -> bool:
        return any(str(order.get("build", "")).upper() == unit_type for order in orders)

    @staticmethod
    def _has_point(orders: list[dict[str, Any]], point: Point, kinds: tuple[str, ...]) -> bool:
        for order in orders:
            name = str(order.get("kind", "")).lower()
            target = order.get("point")
            if (any(piece in name for piece in kinds) and isinstance(target, list) and len(target) == 3
                    and (target[0], target[2]) == point):
                return True
        return False

    @staticmethod
    def _has_target(orders: list[dict[str, Any]], target: int, kinds: tuple[str, ...]) -> bool:
        return any(order.get("target") == target
                   and any(piece in str(order.get("kind", "")).lower() for piece in kinds)
                   for order in orders)

    def _completed(self, own: list[dict[str, Any]], unit_type: str) -> list[dict[str, Any]]:
        return [unit for unit in own if str(unit.get("type", "")).upper() == unit_type
                and unit.get("build") == 100]

    def _feature_rects(self) -> list[tuple[int, int, int, int]]:
        """Static map feature footprints in map pixels, from map.info."""
        if self._feature_cache is None:
            rects: list[tuple[int, int, int, int]] = []
            for feature in self.metal_map.get("features") or []:
                if (isinstance(feature, dict) and type(feature.get("x")) is int
                        and type(feature.get("z")) is int
                        and type(feature.get("footprint_x")) is int
                        and type(feature.get("footprint_z")) is int):
                    rects.append((feature["x"], feature["z"],
                                  feature["x"] + feature["footprint_x"] * 16,
                                  feature["z"] + feature["footprint_z"] * 16))
            self._feature_cache = rects
        return self._feature_cache

    def _on_feature(self, point: Point, clearance: int) -> bool:
        """True when `point` falls inside a static feature footprint plus clearance.

        OA refuses construction that overlaps trees or rocks, and the refusal
        only shows up later as a stalled frame; map.info lists the features
        from the first tick, so build points can avoid them upfront.
        """
        x, z = point
        return any(x >= x0 - clearance and x <= x1 + clearance
                   and z >= z0 - clearance and z <= z1 + clearance
                   for x0, z0, x1, z1 in self._feature_rects())

    def _site_feature_ok(self, point: Point, unit_type: str | None) -> bool:
        """True when no static feature overlaps the building's snapped footprint.

        OA validates the whole footprint (Match::building_site), so a feature
        past the ordered point's clearance but inside the footprint refuses
        the site only after the builder's walk -- the order then vanishes
        (missing_build_order). Revision 4 snaps the ordered point to OA's
        16px build grid the way the build mission does and checks the real
        footprint; older revisions keep the legacy point clearance so
        recorded journals replay unchanged. Types outside the footprint table
        keep the point check.
        """
        if self.siting_revision < 4:
            return not self._on_feature(point, self.config["feature_clearance"])
        footprint = _BUILDING_FOOTPRINTS.get(str(unit_type or "").upper())
        if footprint is None:
            return not self._on_feature(point, self.config["feature_clearance"])
        size = max(footprint) * _PLOT_PIXELS
        half = size // 2
        # The build mission snaps the footprint origin onto the plot grid:
        # origin = (point - half + half_plot) >> 4 (tick_missions_build.cpp).
        x0 = ((point[0] - half + _PLOT_PIXELS // 2) // _PLOT_PIXELS) * _PLOT_PIXELS
        z0 = ((point[1] - half + _PLOT_PIXELS // 2) // _PLOT_PIXELS) * _PLOT_PIXELS
        x1, z1 = x0 + size, z0 + size
        return not any(fx0 < x1 and fx1 > x0 and fz0 < z1 and fz1 > z0
                       for fx0, fz0, fx1, fz1 in self._feature_rects())

    def _centers(self) -> list[tuple[int, int, str]]:
        """Center of every static map feature, in map pixels, from map.info."""
        if self._feature_centers is None:
            centers: list[tuple[int, int, str]] = []
            for feature in self.metal_map.get("features") or []:
                if (isinstance(feature, dict) and type(feature.get("x")) is int
                        and type(feature.get("z")) is int
                        and type(feature.get("footprint_x")) is int
                        and type(feature.get("footprint_z")) is int):
                    centers.append((feature["x"] + feature["footprint_x"] * 8,
                                    feature["z"] + feature["footprint_z"] * 8,
                                    str(feature.get("name", ""))))
            self._feature_centers = centers
        return self._feature_centers

    def _water_cells(self) -> set[tuple[int, int]]:
        """Water cells (height < sea, the Total Annihilation .tnt rule) from
        map.info, used to keep factory spawn exits off the water.
        """
        if self._water_cache is None:
            cells: set[tuple[int, int]] = set()
            info = self.metal_map
            heights = info.get("heights")
            nx, nz, sea, cell = (info.get(key) for key in ("cells_x", "cells_z", "sea", "cell"))
            if (isinstance(heights, list) and type(nx) is int and type(nz) is int
                    and type(sea) is int and type(cell) is int and len(heights) == nx * nz):
                for cz in range(nz):
                    for cx in range(nx):
                        if heights[cz * nx + cx] < sea:
                            cells.add((cx, cz))
            self._water_cache = cells
        return self._water_cache

    def _deep_water_cells(self) -> set[tuple[int, int]]:
        """Water cells deep enough to site a shipyard on.

        OA's Match::building_site rejects a yard whose footprint is not
        submerged past the yard's MinWaterDepth, so shallow coastal water is
        refused too. Shipyard placement therefore needs water at least
        ``shipyard_min_water_depth`` below sea level, not merely any water.
        """
        if self._deep_water_cache is None:
            cells: set[tuple[int, int]] = set()
            info = self.metal_map
            heights = info.get("heights")
            nx, nz, sea, cell = (info.get(key) for key in ("cells_x", "cells_z", "sea", "cell"))
            min_depth = self.config["shipyard_min_water_depth"]
            if (isinstance(heights, list) and type(nx) is int and type(nz) is int
                    and type(sea) is int and type(cell) is int and len(heights) == nx * nz):
                threshold = sea - min_depth
                for cz in range(nz):
                    for cx in range(nx):
                        if heights[cz * nx + cx] <= threshold:
                            cells.add((cx, cz))
            self._deep_water_cache = cells
        return self._deep_water_cache

    def _reachable_cells(self) -> set[tuple[int, int]]:
        """Cells the commander can walk to from the base.

        OA refuses to route a builder across blocked ground -- runtime_net.cpp
        drops a route when a plot holds water or a slope steeper than the unit's
        max_slope. map.info reports one representative height per cell, so a
        cliff shows up as a large step between neighbouring cells; flooding from
        the base and only stepping to a neighbour within ``builder_max_climb``
        keeps build siting on the builder's side of those steps instead of
        stranding orders past a cliff no builder can climb. Unlike the defense
        corridor grid this does not block a flat cell merely because it borders
        a steep one, so a base in a bowl still has room to build.
        """
        if self._reachable_cache is not None:
            return self._reachable_cache
        cells: set[tuple[int, int]] = set()
        self._reachable_cache = cells
        info = self.terrain_map
        heights = info.get("heights")
        nx, nz, sea, cell = (info.get(key) for key in ("cells_x", "cells_z", "sea", "cell"))
        if (not isinstance(heights, list) or type(nx) is not int or type(nz) is not int
                or type(sea) is not int or type(cell) is not int or cell <= 0
                or len(heights) != nx * nz or self.base is None):
            return cells
        max_climb = self.config["builder_max_climb"]
        start = (self.base[0] // cell, self.base[1] // cell)
        if not (0 <= start[0] < nx and 0 <= start[1] < nz) or heights[start[1] * nx + start[0]] < sea:
            return cells
        queue = [start]
        cells.add(start)
        head = 0
        while head < len(queue):
            cx, cz = queue[head]
            head += 1
            height = heights[cz * nx + cx]
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx2, nz2 = cx + dx, cz + dz
                if not (0 <= nx2 < nx and 0 <= nz2 < nz) or (nx2, nz2) in cells:
                    continue
                other = heights[nz2 * nx + nx2]
                if other < sea or abs(other - height) > max_climb:
                    continue
                cells.add((nx2, nz2))
                queue.append((nx2, nz2))
        return cells

    def _reachable_dist_map(self) -> dict[tuple[int, int], int]:
        """Flood distance in 4-neighbour cells from the base over the same dry,
        builder-reachable ground as ``_reachable_cells``.

        Revision 6 ranks shipyard candidates by this: the walk a builder makes
        to a shore follows reachable ground, not the straight line, and the
        nearest deep-water block can sit across a cliff whose only reachable
        approach is a long detour (Ice Scream build-004). Same flood, same
        parameters as ``_reachable_cells`` -- only the distance is kept.
        """
        if self._reachable_dist_cache is not None:
            return self._reachable_dist_cache
        dist: dict[tuple[int, int], int] = {}
        self._reachable_dist_cache = dist
        info = self.terrain_map
        heights = info.get("heights")
        nx, nz, sea, cell = (info.get(key) for key in ("cells_x", "cells_z", "sea", "cell"))
        if (not isinstance(heights, list) or type(nx) is not int or type(nz) is not int
                or type(sea) is not int or type(cell) is not int or cell <= 0
                or len(heights) != nx * nz or self.base is None):
            return dist
        max_climb = self.config["builder_max_climb"]
        start = (self.base[0] // cell, self.base[1] // cell)
        if not (0 <= start[0] < nx and 0 <= start[1] < nz) or heights[start[1] * nx + start[0]] < sea:
            return dist
        dist[start] = 0
        queue = [start]
        head = 0
        while head < len(queue):
            cx, cz = queue[head]
            head += 1
            height = heights[cz * nx + cx]
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx2, nz2 = cx + dx, cz + dz
                if not (0 <= nx2 < nx and 0 <= nz2 < nz) or (nx2, nz2) in dist:
                    continue
                other = heights[nz2 * nx + nx2]
                if other < sea or abs(other - height) > max_climb:
                    continue
                dist[(nx2, nz2)] = dist[(cx, cz)] + 1
                queue.append((nx2, nz2))
        return dist

    def _near_water(self, point: Point, margin: int) -> bool:
        """True when a water cell centre lies within `margin` pixels of `point`."""
        cell = self.metal_map.get("cell")
        if type(cell) is not int or cell <= 0:
            return False
        water = self._water_cells()
        if not water:
            return False
        px, pz = point
        reach = margin * margin
        for cz in range((pz - margin) // cell, (pz + margin) // cell + 1):
            for cx in range((px - margin) // cell, (px + margin) // cell + 1):
                centre = (cx * cell + cell // 2, cz * cell + cell // 2)
                if (cx, cz) in water and self._distance(point, centre) <= reach:
                    return True
        return False

    def _ensure_tasks(self, tick: int, own: list[dict[str, Any]]) -> None:
        builders = [unit for unit in own if unit.get("build") == 100
                    and (str(unit.get("type", "")).upper() == self.commander_type
                         or str(unit.get("type", "")).upper() == self.builder_type)]
        capacity = max(1, len(builders))
        while self._build_slot_users(own) < capacity:
            if self.sequence_index >= len(self.build_sequence):
                break
            role = self.build_sequence[self.sequence_index]
            self.sequence_index += 1
            completed = len(self._completed(own, self.role_types[role]))
            active = sum(task.status in ("pending", "assigned") and task.role == role
                         for task in self.tasks.values())
            target = 1 if role in ("factory", "shipyard") else self.config[role + "_target"]
            if completed + active >= target:
                continue
            self.task_sequence += 1
            task_id = f"build-{self.task_sequence:03d}"
            self.tasks[task_id] = BuildTask(task_id, role, self.role_types[role], tick, updated_tick=tick)

    def _reconcile(self, tick: int, own: list[dict[str, Any]], notes: list[str]) -> None:
        # Revision 8: an observation with no own units is the post-death
        # terminal snapshot -- OA reports units=[] before game_over flips
        # (Ice Scream 8c4f74a1: build-014 got builder_lost at t=84000 while
        # its builder, a constructor at full health, was still alive; the
        # game ended at 84060). Marking every assigned builder lost there is
        # noise, not information, so the reconciliation is skipped entirely.
        if self.siting_revision >= 8 and not own:
            return
        ids = {unit.get("id") for unit in own}
        for task in self.tasks.values():
            if task.status not in ("pending", "assigned"):
                continue
            if task.point is not None:
                matching = [unit for unit in own if str(unit.get("type", "")).upper() == task.unit_type
                            and self._distance(self._position(unit), task.point) <= 96 ** 2]
                # Revision 13: a frame that was actually observed and then
                # disappeared is a lost structure, not proof that the ordered
                # point was invalid.  OA own-unit visibility makes an empty
                # matching set factual here; a newly appearing frame is still
                # accepted as the current frame instead of being misreported.
                if (self.siting_revision >= 13 and task.structure_id is not None
                        and not matching):
                    lost_point = task.point
                    task.structure_id = None
                    task.point = None
                    task.builder_id = None
                    task.status = "pending"
                    task.progress = -1
                    task.last_error = "structure_lost"
                    task.updated_tick = tick
                    # The first attempt did create a frame; rebuilding after
                    # its destruction must not consume an order-attempt slot.
                    task.attempts = max(0, task.attempts - 1)
                    self._block_site(lost_point, tick, self.config["build_stall_ticks"])
                    notes.append(f"{task.task_id}: observed {task.unit_type} frame was lost; retrying")
                    continue
                complete = [unit for unit in matching if unit.get("build") == 100]
                if complete:
                    task.status, task.builder_id, task.progress = "done", None, 100
                    if self.siting_revision >= 13:
                        task.structure_id = None
                    task.updated_tick = tick
                    notes.append(f"{task.task_id}: completed {task.unit_type}")
                    continue
                if matching:
                    if self.siting_revision >= 13:
                        current = max(matching, key=lambda unit: int(unit.get("build") or 0))
                        task.structure_id = current.get("id")
                    progress = max(int(unit.get("build") or 0) for unit in matching)
                    if progress != task.progress:
                        task.progress, task.updated_tick = progress, tick
                        # Rising readiness is real progress too: a builder that
                        # has reached the site stops improving its distance, so
                        # reset the build_total_ticks backstop clock on every
                        # progress step or a long build is failed as no_progress
                        # even though the structure is visibly going up.
                        task.builder_progress_tick = tick
            if task.builder_id is not None and task.builder_id not in ids:
                task.builder_id = None
                task.status = "pending"
                task.updated_tick = tick
                task.last_error = "builder_lost"
                notes.append(f"{task.task_id}: builder lost; task returned to the queue")
            # A builder assigned to a distant site is only stalled once it stops
            # making headway toward it. Refresh the stall timer when the builder
            # either closes on the site beyond its previous best distance or
            # reaches ground it has not stood on yet, so a long walk or a
            # legitimate detour that temporarily moves away from the site is not
            # failed as no_progress. A builder that circles, jitters in place, or
            # stops short keeps revisiting ground it has already covered without
            # ever improving its best distance, so the timer still runs out.
            if (task.status == "assigned" and task.builder_id is not None
                    and task.point is not None):
                builder = next((unit for unit in own if unit.get("id") == task.builder_id), None)
                if builder is not None:
                    position = self._position(builder)
                    dist = self._distance(position, task.point)
                    seen = task.builder_seen
                    first = task.builder_best_dist is None
                    closer = not first and dist < task.builder_best_dist
                    novel = (not first and all(self._distance(position, old) > _BUILDER_REVISIT_RADIUS_SQ
                                               for old in seen))
                    if first:
                        task.builder_best_dist = dist
                        task.builder_progress_dist = dist
                        task.builder_progress_tick = tick
                    elif closer or novel:
                        if closer:
                            task.builder_best_dist = dist
                        task.updated_tick = tick
                    if first or closer or novel:
                        seen.append(position)
                        if len(seen) > _BUILDER_SEEN_LIMIT:
                            del seen[0]
                    if (task.builder_progress_dist is not None
                            and task.builder_best_dist is not None
                            and math.sqrt(task.builder_best_dist) + _BUILDER_PROGRESS_DELTA
                            < math.sqrt(task.builder_progress_dist)):
                        task.builder_progress_dist = task.builder_best_dist
                        task.builder_progress_tick = tick
            if task.status == "assigned" and task.builder_id is not None:
                stalled = tick - task.updated_tick > self.config["build_stall_ticks"]
                # Total-time backstop: a builder that keeps reaching new ground
                # (a cycle longer than the seen window) or nudge-closer drift
                # holds the stall timer open without ever closing on the site,
                # so also fail once the best distance stops improving
                # substantially for build_total_ticks.
                if (not stalled and task.builder_progress_dist is not None
                        and tick - task.builder_progress_tick > self.config["build_total_ticks"]):
                    stalled = True
                if stalled:
                    if task.point is not None:
                        self._block_site(task.point, tick)
                    if self.siting_revision >= 13:
                        task.structure_id = None
                    task.last_error = "no_progress"
                    notes.append(f"{task.task_id}: no construction progress at {task.point}")
                    task.point = None
                    task.builder_id = None
                    task.updated_tick = tick
                    task.status = "failed" if task.attempts >= self.config["max_build_attempts"] else "pending"

    def _point_ok(self, point: Point, builder: dict[str, Any], own: list[dict[str, Any]],
                  reserved: list[Point], avoid_water: bool = False,
                  unit_type: str | None = None,
                  zone_rect: tuple[int, int, int, int] | None = None) -> bool:
        """Shared validity check for a non-metal building point."""
        if not self._in_rect(point, zone_rect):
            return False
        if (self._home_only_constructor(builder)
                and self._distance(self.base, point) > self.config["commander_build_range"] ** 2):
            return False
        if not (0 <= point[0] < self.width and 0 <= point[1] < self.height):
            return False
        if over_deposit(self.deposits, self.metal_map.get("cell"), point):
            return False
        if not self._site_feature_ok(point, unit_type):
            return False
        if self.siting_revision >= 3 and not self._site_slope_ok(point):
            return False
        # Revision 15 exempts ARMLLT/CORLLT from the hazard check, which
        # re-sites a tower onto the same dangerous point after a
        # site_contested reset (the documented rev-15 loop).  Zoned
        # (v2-injected) tasks do not inherit the exemption: a plan-directed
        # tower must avoid a hazard just like any other zoned build.
        if (self.siting_revision >= 15 and zone_rect is not None
                and self._near_site_hazard(point)):
            return False
        if (self.siting_revision >= 15 and unit_type not in ("ARMLLT", "CORLLT")
                and self._near_site_hazard(point)):
            return False
        if avoid_water and self._near_water(point, self.config["factory_water_margin"]):
            return False
        if point in self.blocked_points:
            return False
        if any(self._distance(point, other) <= 160 ** 2 for other in reserved):
            return False
        if any(unit.get("id") != builder.get("id") and self._distance(point, self._position(unit)) <= 160 ** 2
               for unit in own):
            return False
        cell = self.terrain_map.get("cell")
        reachable = self._reachable_cells()
        if (reachable and type(cell) is int and cell > 0
                and (point[0] // cell, point[1] // cell) not in reachable):
            return False
        return True

    def _site_slope_ok(self, point: Point) -> bool:
        """True when no height step near `point` is steeper than a builder climbs.

        OA's building_site_clear refuses a build plot whose slope exceeds the
        building's max_slope, so a site on broken ground fails only after the
        builder's walk (build-002: a solar sited 11px from a 43-unit step).
        map.info reports one representative height per cell and refuses grids
        above 512 by 512 cells, so the exact per-plot check is unavailable on
        large maps; this proxy keeps the largest step between neighbouring
        cells inside the point's +/-1 cell neighbourhood at or below
        ``builder_max_climb`` -- the same limit the reachability flood uses.
        It rejects the 43-unit step beside the failed site while leaving flat
        ground and a cliff whose steep cell falls outside the neighbourhood
        (test_point_ok_rejects_a_site_across_a_cliff) acceptable. Missing
        elevation data never blocks a point.
        """
        info = self.terrain_map
        heights = info.get("heights")
        nx, nz, cell = (info.get(key) for key in ("cells_x", "cells_z", "cell"))
        if (not isinstance(heights, list) or type(nx) is not int or type(nz) is not int
                or type(cell) is not int or cell <= 0 or len(heights) != nx * nz):
            return True
        limit = self.config["builder_max_climb"]
        cx = min(max(point[0] // cell, 0), nx - 1)
        cz = min(max(point[1] // cell, 0), nz - 1)
        x0, x1 = max(0, cx - 1), min(nx, cx + 2)
        z0, z1 = max(0, cz - 1), min(nz, cz + 2)
        max_step = 0
        for z in range(z0, z1):
            for x in range(x0, x1):
                h = heights[z * nx + x]
                if x + 1 < x1:
                    max_step = max(max_step, abs(h - heights[z * nx + x + 1]))
                if z + 1 < z1:
                    max_step = max(max_step, abs(h - heights[(z + 1) * nx + x]))
        return max_step <= limit

    def _choose_point(self, task: BuildTask, builder: dict[str, Any], own: list[dict[str, Any]],
                      enemies: list[dict[str, Any]] | None = None) -> Point | None:
        origin = self._position(builder)
        reserved = [item.point for item in self.tasks.values()
                    if item.task_id != task.task_id and item.point is not None
                    and item.status in ("pending", "assigned")]
        # A zoned (v2-injected) task sites only inside its requested sector;
        # finding nothing there waits/fails honestly instead of silently
        # substituting another sector.  Unzoned v1-native tasks are unchanged.
        zone_rect = self._zone_rect(task.zone)
        if task.role == "metal":
            # The commander and revision-10 constructors stay near base.
            limit = None
            if (self.base is not None
                    and (str(builder.get("type", "")).upper() == self.commander_type
                         or self._home_only_constructor(builder))):
                limit = self.config["commander_build_range"] ** 2
            return self._metal_point(origin, task.unit_type, own, reserved, limit, enemies,
                                     zone_rect=zone_rect)
        if task.role == "shipyard":
            max_distance_sq = (self.config["commander_build_range"] ** 2
                               if self._home_only_constructor(builder) else None)
            return self._shipyard_point(own, reserved, task.unit_type, enemies, max_distance_sq,
                                        zone_rect=zone_rect)
        assert self.base is not None
        # Revision 13 applies the same observed-threat siting preference to
        # every building, not only towers: a frame under a visible raid is
        # more likely to be lost than one sited away from it.  Older
        # revisions retain their exact siting inputs for replay.
        siting_enemies = (enemies or []) if (self.siting_revision >= 13
                                              or (task.role == "defense"
                                                  and self._reactive_defense_enabled())) else None
        if task.role == "defense" and self.terrain_defense:
            if self._terrain_sites is None:
                self._terrain_sites = defense_sites(self.metal_map, self.base, self.width, self.height)
            for point in self._terrain_sites:
                if (self._point_ok(point, builder, own, reserved, unit_type=task.unit_type,
                                   zone_rect=zone_rect)
                        and (siting_enemies is None or self._defense_site_safe(point, siting_enemies))):
                    return point
        if task.role == "factory":
            point = self._base_area_point(builder, own, reserved, avoid_water=True,
                                          unit_type=task.unit_type, enemies=siting_enemies,
                                          zone_rect=zone_rect)
            if point is not None:
                return point
        return self._base_area_point(builder, own, reserved, avoid_water=False,
                                     unit_type=task.unit_type, enemies=siting_enemies,
                                     zone_rect=zone_rect)

    def _home_only_constructor(self, builder: dict[str, Any]) -> bool:
        """Revision 10: dedicated constructors never take distant build tasks."""
        return (self.siting_revision >= 10 and self.base is not None
                and str(builder.get("type", "")).upper() == self.builder_type)

    def _base_area_point(self, builder: dict[str, Any], own: list[dict[str, Any]],
                         reserved: list[Point], avoid_water: bool,
                         unit_type: str | None = None,
                         enemies: list[dict[str, Any]] | None = None,
                         zone_rect: tuple[int, int, int, int] | None = None) -> Point | None:
        """First buildable point among the fixed base offsets, then the wide
        grid search. Factories try water-free sites first: a spawn exit facing
        water head-blocks production, so water-adjacent spots are only used as
        a last resort when nothing else is placeable.
        """
        assert self.base is not None
        offsets = [(150, 0), (250, 200), (0, 160), (250, 0), (0, 250), (96, 0), (0, 96), (-96, 0), (0, -96), (96, 96), (-96, 96),
                   (96, -96), (-96, -96), (192, 0), (0, 192), (-192, 0), (0, -192),
                   (192, 96), (96, 192), (-192, 96), (-96, 192), (192, -96),
                   (96, -192), (-192, -96), (-96, -192)]
        for dx, dz in offsets:
            point = (self.base[0] + dx, self.base[1] + dz)
            if (self._point_ok(point, builder, own, reserved, avoid_water, unit_type,
                               zone_rect=zone_rect)
                    and (enemies is None or self._defense_site_safe(point, enemies))):
                return point
        return self._search_point(builder, own, reserved, avoid_water, unit_type, enemies,
                                  zone_rect=zone_rect)

    def _search_point(self, builder: dict[str, Any], own: list[dict[str, Any]],
                      reserved: list[Point], avoid_water: bool = False,
                      unit_type: str | None = None,
                      enemies: list[dict[str, Any]] | None = None,
                      zone_rect: tuple[int, int, int, int] | None = None) -> Point | None:
        """Deterministic wide search for any buildable point around the base.

        Fixed offsets can all be blocked on feature-dense maps or by a crowded
        base; the grid search keeps economy buildings placeable instead of
        failing the task outright. Points are checked nearest-first, and the
        (distance, point) order keeps repeated runs identical.

        With ``zone_rect`` (a zoned v2 task) the grid covers the requested
        sector itself -- including sectors beyond the base radius -- sorted
        by distance from the builder, so the sector is really searched
        instead of reporting "no site" because the base neighbourhood was
        crowded.  The full ``_point_ok`` gate (reachability, slope, features,
        hazards, reservations) still applies, so a sector with no reachable
        ground honestly returns None.
        """
        assert self.base is not None
        grid: list[tuple[int, Point]] = []
        if zone_rect is None:
            radius = self.config["point_search_radius"]
            for dx in range(-radius, radius + 1, 64):
                for dz in range(-radius, radius + 1, 64):
                    distance = dx * dx + dz * dz
                    if distance == 0 or distance > radius * radius:
                        continue
                    grid.append((distance, (self.base[0] + dx, self.base[1] + dz)))
        else:
            origin = self._position(builder)
            x0, z0, x1, z1 = zone_rect
            for x in range(x0 + 32, x1, 64):
                for z in range(z0 + 32, z1, 64):
                    if 0 <= x < self.width and 0 <= z < self.height:
                        grid.append((self._distance(origin, (x, z)), (x, z)))
        grid.sort()
        for _, point in grid:
            if (self._point_ok(point, builder, own, reserved, avoid_water, unit_type,
                               zone_rect=zone_rect)
                    and (enemies is None or self._defense_site_safe(point, enemies))):
                return point
        return None

    def _defense_site_safe(self, point: Point, enemies: list[dict[str, Any]]) -> bool:
        """Revision 12: prefer no visible enemy on or beside a tower plot.

        This is a placement preference, not a claim about enemies outside the
        current player view.  The caller supplies only observed enemies.
        """
        contested = self.config["contested_radius"] ** 2
        return not any(self._distance(point, self._position(enemy)) <= contested
                       for enemy in enemies)

    def _shipyard_point(self, own: list[dict[str, Any]], reserved: list[Point],
                        unit_type: str | None = None,
                        enemies: list[dict[str, Any]] | None = None,
                        max_distance_sq: int | None = None,
                        zone_rect: tuple[int, int, int, int] | None = None) -> Point | None:
        """A deep-water cell near the base for the shipyard.

        Ships need water, so the shipyard is sited ON the water. OA validates
        the whole footprint (Match::building_site): every footprint plot must
        lie in water deep enough for the yard (MinWaterDepth), so shallow
        coastal water and shore-clipping footprints are both refused. Require a
        block of deep water around the site wide enough for the 8x8 footprint,
        nearest first. Revision 6 instead ranks the surviving sites by the
        reachable-shore approach distance: the nearest deep-water block is not
        always the quickest to reach, and a site across a cliff can cost the
        builder a walk several times the straight-line distance (Ice Scream
        build-004).

        Revision 8 adds a preferred first pass: sites free of visible enemies
        within the contested radius (the metal siting's rule -- a builder at a
        contested frame stalls under fire, Ice Scream 8c4f74a1: the yard
        rebuild walked the commander back into the water where CORROY/CORSUB
        were hunting him) and clear of the shallow shelf beside the deep water
        (_SHIPYARD_WATER_MARGIN). Both are preferences: the revision-7 passes
        follow, so a yard is never refused for want of a clean site and older
        revisions replay unchanged.
        """
        if self.base is None:
            return None
        cell = self.metal_map.get("cell")
        water = self._deep_water_cells()
        if type(cell) is not int or cell <= 0 or not water:
            return None
        # The coast can lie well past the ground build range: the constructor
        # walks to the waterline and builds from the shore, so search with the
        # wider shipyard reach; the nearest deep-water block still wins.
        # Revision 6 searches further still and lets the approach distance
        # decide, because the quickest shore may lie past the nearest block.
        radius = (self.config["shipyard_build_range"] if self.siting_revision < 6
                  else _SHIPYARD_APPROACH_RANGE)
        clearance = max(1, self.config["shipyard_water_clearance"] // cell)
        footprint = _BUILDING_FOOTPRINTS.get(str(unit_type or "").upper())
        size = max(footprint) * _PLOT_PIXELS if footprint else 8 * _PLOT_PIXELS
        # Mirror _point_ok's rule: never site a yard within 160 px of an own
        # unit. A structure standing or dying on the cell blocks OA's
        # building-site test (the plot holds a unit), and the order then fails
        # after the builder's long walk to the water. When every deep-water
        # cell near the base is that close to own units, the unguarded pass
        # restores the old behaviour instead of siteing nothing.
        # Revision 1 (legacy replay) keeps the single unguarded pass.
        # Each pass is (own-unit guard, enemy-free required, shelf margin
        # required): revision 8 tries the clean combination first and falls
        # back through the revision-7 passes; revisions 2-7 and 1 keep exactly
        # their recorded pass structure.
        if self.siting_revision >= 8:
            passes: tuple[tuple[bool, bool, bool], ...] = (
                (True, True, True), (True, False, False), (False, False, False))
        elif self.siting_revision >= 2:
            passes = ((True, False, False), (False, False, False))
        else:
            passes = ((False, False, False),)
        contested_sq = self.config["contested_radius"] ** 2
        for own_guard, enemy_free, margin_required in passes:
            # Revision <6 ranks by (distance, point); revision 6 by
            # (approach, distance, point). Both are ordered tuples.
            best: tuple[Any, ...] | None = None
            for cx, cz in water:
                point = (cx * cell + cell // 2, cz * cell + cell // 2)
                px, pz = point
                if not (0 <= px < self.width and 0 <= pz < self.height):
                    continue
                if not self._in_rect(point, zone_rect):
                    continue
                distance = self._distance(point, self.base)
                if distance == 0 or distance > radius ** 2:
                    continue
                if max_distance_sq is not None and distance > max_distance_sq:
                    continue
                if point in self.blocked_points:
                    continue
                if self._near_site_hazard(point):
                    continue
                if any(self._distance(point, other) <= 160 ** 2 for other in reserved):
                    continue
                if own_guard and any(self._distance(point, self._position(unit)) <= 160 ** 2
                                     for unit in own):
                    continue
                # Revision 8: a visible enemy near the site stalls the frame
                # under fire (the metal siting skips such sites for the same
                # reason). Only the preferred pass requires it; the fallback
                # passes keep the revision-7 behaviour so a raid never costs
                # the yard outright.
                if (enemy_free and enemies
                        and any(self._distance(self._position(enemy), point) <= contested_sq
                                for enemy in enemies)):
                    continue
                if not all((cx + dx, cz + dz) in water
                           for dx in range(-clearance, clearance + 1)
                           for dz in range(-clearance, clearance + 1)):
                    continue
                # Revision 4: the builder must be able to stand on dry,
                # reachable ground near the footprint. A constructor cannot
                # wade deep water, so a site whose shore lies beyond the
                # builder's reach strands it in the water and the order fails
                # (Ice Scream build-004). Checked last: it is the priciest
                # filter and only deep-water blocks survive the cheap ones.
                if self.siting_revision >= 4 and not self._shore_reachable(point, size):
                    continue
                # Revision 5: OA validates every footprint plot against the
                # yard's MinWaterDepth with the plot's high_height (the plot
                # and its east/south/south-east neighbours), while map.info
                # reports one representative height per cell. A shore-clipping
                # footprint passes the cell-centre checks above and is still
                # refused by OA after the builder's walk (Ice Scream
                # build-004). Reject a yard whose snapped footprint overlaps
                # any recorded elevation cell sampling shallower water.
                if self.siting_revision >= 5 and not self._yard_plot_water_ok(point, unit_type):
                    continue
                # Revision 8: refuse a site whose snapped footprint plus a
                # small margin overlaps shallower recorded water -- the shelf
                # beside the deep cell is where OA's per-plot validation stops
                # the builder (Ice Scream 8c4f74a1 build-014 attempt 2). A
                # preference of the first pass only: the fallback passes keep
                # the revision-5 window so no yard is refused outright.
                if margin_required and not self._yard_shelf_margin_ok(point, unit_type):
                    continue
                # Revision 6: rank by the reachable-shore approach distance --
                # the builder flood's cell distance to the nearest dry cell
                # within the shore reach -- instead of the straight line. The
                # revision-4 shore check above already refuses candidates with
                # no reachable shore, so the None guard only re-checks what the
                # gate filtered. Ties fall back to the straight-line distance,
                # then the point, keeping the choice deterministic. This is a
                # heuristic proxy for OA's route search (a coarse 64px flood
                # over representative heights), not a guarantee of the walk;
                # it was validated on Ice Scream seed 4242 against stepped-
                # clock walks on OA 0.9.8.
                if self.siting_revision >= 6:
                    approach = self._shore_reach_dist(point, size)
                    if approach is None:
                        continue
                    rank = (approach, distance, point)
                else:
                    rank = (distance, point)
                if best is None or rank < best:
                    best = rank
            if best is not None:
                # The point is the last element of every rank tuple:
                # (distance, point) below revision 6, (approach, distance,
                # point) from revision 6 on.
                return best[-1]
        return None

    def _shore_reach_dist(self, point: Point, size: int) -> int | None:
        """Flood distance of the nearest builder-reachable dry cell within the
        shore reach of the footprint centred on `point`, or None when no such
        cell exists.

        The distance form of ``_shore_reachable``: revision 6 ranks shipyard
        candidates by it, so the walk the builder actually makes -- over
        reachable ground, around cliffs -- decides the siting instead of the
        straight-line distance to the water.
        """
        reachable = self._reachable_dist_map()
        if not reachable:
            return None
        info = self.terrain_map
        cell = info.get("cell")
        if type(cell) is not int or cell <= 0:
            return None
        half = size // 2
        x0, x1 = point[0] - half, point[0] + half
        z0, z1 = point[1] - half, point[1] + half
        margin = int(math.sqrt(_SHIPYARD_SHORE_REACH_SQ))
        cx0 = max(0, (x0 - margin) // cell)
        cx1 = min(info.get("cells_x", 0) - 1, (x1 + margin) // cell)
        cz0 = max(0, (z0 - margin) // cell)
        cz1 = min(info.get("cells_z", 0) - 1, (z1 + margin) // cell)
        best = None
        for cz in range(cz0, cz1 + 1):
            for cx in range(cx0, cx1 + 1):
                distance = reachable.get((cx, cz))
                if distance is None:
                    continue
                px, pz = cx * cell + cell // 2, cz * cell + cell // 2
                dx = max(x0 - px, 0, px - x1)
                dz = max(z0 - pz, 0, pz - z1)
                if dx * dx + dz * dz <= _SHIPYARD_SHORE_REACH_SQ:
                    if best is None or distance < best:
                        best = distance
        return best

    def _shore_reachable(self, point: Point, size: int) -> bool:
        """True when dry, builder-reachable ground lies within the shore reach
        of the footprint centred on `point`.

        The reachability flood keeps the check on ground a builder can walk to
        from the base; water cells never enter it, so the nearest candidate is
        dry shore. A site failing this check cannot be built by a constructor
        that cannot wade to it, and siting it wastes the builder's walk and
        the site (blocked_points) for an order OA will refuse.
        """
        return self._shore_reach_dist(point, size) is not None

    def _yard_plot_water_ok(self, point: Point, unit_type: str | None) -> bool:
        """True when no coarse terrain cell overlapping the yard's snapped
        footprint samples water shallower than the yard's MinWaterDepth.

        OA refuses a yard plot whose high_height -- the max of the plot and
        its east, south and south-east neighbours (map_runtime prepare()) --
        rises above sea - MinWaterDepth (Match::site_clear_for), so a
        footprint hugging the shore fails even when every sampled cell centre
        is deep enough (Ice Scream build-004: the 48px ring sampled deep
        centres around (4056,9240), but the 64px cell (3968,9280) samples the
        shallow shore plot (250,582)=33 that sits inside the window of
        footprint plot (250,581); OA refused the yard after the commander's
        walk and the order vanished). map.info reports one representative
        height per cell -- the centre plot -- so the recorded cell=64
        elevation grid is the closest proxy for the failing plot: a cell
        sampling above the depth threshold marks shore ground inside or just
        past the footprint. The check snaps the ordered point onto OA's 16px
        build grid the way the build mission does and rejects the yard when
        any cell overlapping the snapped footprint samples too shallow. Types
        outside the footprint table and maps without a usable elevation grid
        keep the older revision's checks.
        """
        footprint = _BUILDING_FOOTPRINTS.get(str(unit_type or "").upper())
        if footprint is None:
            return True
        info = self.terrain_map
        heights = info.get("heights")
        nx, nz, sea, cell = (info.get(key) for key in ("cells_x", "cells_z", "sea", "cell"))
        if (not isinstance(heights, list) or type(nx) is not int or type(nz) is not int
                or type(sea) is not int or type(cell) is not int or cell <= 0
                or len(heights) != nx * nz):
            return True
        size = max(footprint) * _PLOT_PIXELS
        half = size // 2
        # The build mission snaps the footprint origin onto the plot grid:
        # origin = (point - half + half_plot) >> 4 (tick_missions_build.cpp).
        x0 = ((point[0] - half + _PLOT_PIXELS // 2) // _PLOT_PIXELS) * _PLOT_PIXELS
        z0 = ((point[1] - half + _PLOT_PIXELS // 2) // _PLOT_PIXELS) * _PLOT_PIXELS
        x1, z1 = x0 + size - 1, z0 + size - 1
        threshold = sea - self.config["shipyard_min_water_depth"]
        for cz in range(z0 // cell, z1 // cell + 1):
            if not 0 <= cz < nz:
                continue
            for cx in range(x0 // cell, x1 // cell + 1):
                if 0 <= cx < nx and heights[cz * nx + cx] > threshold:
                    return False
        return True

    def _yard_shelf_margin_ok(self, point: Point, unit_type: str | None) -> bool:
        """True when no terrain cell near the yard's snapped footprint samples
        shallower water than the yard's MinWaterDepth.

        Revision 8 widens the revision-5 window by ``_SHIPYARD_WATER_MARGIN``
        on every side. OA validates the yard's real per-plot heights when the
        builder arrives, and the coarse recorded grids alias the shelf beside
        a deep-water cell: on Ice Scream the 48px cell (3240,5688) sampled
        deep and the snapped 128px footprint window sampled deep (0..15), but
        the shelf cells 32px south (heights 36..58 against the sea-30
        threshold) are exactly where the commander stopped 32px from the plot
        and OA dropped the order (8c4f74a1 build-014 attempt 2). The expanded
        window refuses such shelf-hugging sites while keeping open-water ones
        (the completed (5016,7032) yard passes with room to spare). It is a
        preference of the first siting pass, not a hard requirement, and maps
        without a usable elevation grid keep the older check.
        """
        footprint = _BUILDING_FOOTPRINTS.get(str(unit_type or "").upper())
        if footprint is None:
            return True
        info = self.terrain_map
        heights = info.get("heights")
        nx, nz, sea, cell = (info.get(key) for key in ("cells_x", "cells_z", "sea", "cell"))
        if (not isinstance(heights, list) or type(nx) is not int or type(nz) is not int
                or type(sea) is not int or type(cell) is not int or cell <= 0
                or len(heights) != nx * nz):
            return True
        size = max(footprint) * _PLOT_PIXELS
        half = size // 2
        # Same snap as the build mission (tick_missions_build.cpp), expanded
        # by the margin on every side.
        origin_x = ((point[0] - half + _PLOT_PIXELS // 2) // _PLOT_PIXELS) * _PLOT_PIXELS
        origin_z = ((point[1] - half + _PLOT_PIXELS // 2) // _PLOT_PIXELS) * _PLOT_PIXELS
        x0 = origin_x - _SHIPYARD_WATER_MARGIN
        z0 = origin_z - _SHIPYARD_WATER_MARGIN
        x1 = origin_x + size - 1 + _SHIPYARD_WATER_MARGIN
        z1 = origin_z + size - 1 + _SHIPYARD_WATER_MARGIN
        threshold = sea - self.config["shipyard_min_water_depth"]
        for cz in range(z0 // cell, z1 // cell + 1):
            if not 0 <= cz < nz:
                continue
            for cx in range(x0 // cell, x1 // cell + 1):
                if 0 <= cx < nx and heights[cz * nx + cx] > threshold:
                    return False
        return True

    def _metal_point(self, origin: Point, unit_type: str, own: list[dict[str, Any]],
                     reserved: list[Point], limit: int | None,
                     enemies: list[dict[str, Any]] | None = None,
                     zone_rect: tuple[int, int, int, int] | None = None) -> Point | None:
        """Nearest unclaimed metal site; `limit` caps its squared distance from base.

        Sites with a visible enemy within `contested_radius` are skipped: a
        frame there stalls under fire, and the site rejoins the pool once the
        threat leaves, so the task waits instead of burning attempts.
        Sites a builder cannot walk to -- open water, or ground beyond a cliff it
        cannot climb -- are skipped too: an extractor ordered there never gets
        built and the task would loop no_progress forever.  With ``zone_rect``
        only deposits inside the requested sector are considered.
        """
        contested = self.config["contested_radius"] ** 2
        cell = self.terrain_map.get("cell")
        reachable = self._reachable_cells()
        walkable = bool(reachable) and type(cell) is int and cell > 0
        for point in sorted(self.metal, key=lambda item: (self._distance(origin, item), item)):
            if not self._in_rect(point, zone_rect):
                continue
            if point in self.blocked_points or any(self._distance(point, other) < 128 ** 2 for other in reserved):
                continue
            if self._near_site_hazard(point):
                continue
            # Revision 4: a remembered enemy structure holds the site even
            # while the structure is not visible -- builders march for
            # thousands of ticks and visibility flickers, and an enemy unit
            # on the plot cannot be kicked off (The Pass build-006).
            if (self.siting_revision >= 4 and self._enemy_holds
                    and any(self._distance(point, held) <= contested
                            for held in self._enemy_holds)):
                continue
            if any(str(unit.get("type", "")).upper() == unit_type
                   and self._distance(self._position(unit), point) < 128 ** 2 for unit in own):
                continue
            if enemies and any(self._distance(self._position(enemy), point) <= contested
                               for enemy in enemies):
                continue
            if limit is not None and self.base is not None and self._distance(self.base, point) > limit:
                continue
            if walkable and (point[0] // cell, point[1] // cell) not in reachable:
                continue
            return point
        return None

    def _has_unclaimed_metal(self, task: BuildTask, own: list[dict[str, Any]],
                             home_only: bool = False) -> bool:
        """True while some metal site is still unclaimed, free or contested.

        Contested sites deliberately count: the task must stay queued until a
        constructor can claim the site once the visible threat leaves.
        """
        reserved = [item.point for item in self.tasks.values()
                    if item.task_id != task.task_id and item.point is not None
                    and item.status in ("pending", "assigned")]
        limit = self.config["commander_build_range"] ** 2 if home_only and self.base is not None else None
        return self._metal_point(self.base or (0, 0), task.unit_type, own, reserved, limit) is not None

    def _metal_stranded(self, task: BuildTask, own: list[dict[str, Any]]) -> bool:
        """True when a metal task has no way to progress: no *completed*
        constructor exists to claim a distant deposit and the nearest reachable
        site is already beyond the commander's build range. Queuing the task in
        that state holds the only build slot and starves energy/factory -- with
        them the factory that would finally produce a constructor -- so the
        sequence has to move on instead of dead-locking. An unfinished or
        destroyed constructor cannot build yet, so it never pins the slot.
        A contested site within the commander's reach is NOT stranded: the task
        must still wait for the threat to leave, so `_metal_point` is queried
        without enemies here.
        """
        if self.base is None:
            return False
        if any(str(unit.get("type", "")).upper() == self.builder_type and unit.get("build") == 100
               for unit in own):
            return False
        reserved = [item.point for item in self.tasks.values()
                    if item.task_id != task.task_id and item.point is not None
                    and item.status in ("pending", "assigned")]
        nearest = self._metal_point(self.base, task.unit_type, own, reserved, None)
        if nearest is None:
            return False
        return self._distance(self.base, nearest) > self.config["commander_build_range"] ** 2

    def _build_slot_users(self, own: list[dict[str, Any]]) -> int:
        """Active tasks that genuinely tie up a builder.

        A metal task stranded beyond the commander's reach while no constructor
        exists is parked, not working: counting it would let one unreachable
        deposit consume the only build slot and starve energy/factory -- and
        with them the factory that would finally produce a constructor. Such a
        task stays queued (a constructor may still claim it) but is excluded
        here so the build sequence can move on.
        """
        used = 0
        for task in self.tasks.values():
            if task.status not in ("pending", "assigned"):
                continue
            if task.role == "metal" and self._metal_stranded(task, own):
                continue
            used += 1
        return used

    def _remember_enemy_holds(self, tick: int, enemies: list[dict[str, Any]]) -> None:
        """Remember where static enemy structures stand; forget stale holds.

        OA's build-site kickout moves only the placer's own units, so an
        enemy structure on a plot blocks construction until the order fails
        after the builder's blocked wait. The hold outlives the sighting for
        ``_ENEMY_SITE_MEMORY_TICKS``: enemy extractors and plants do not move,
        and a builder re-walking to a taken vein wastes thousands of ticks.
        """
        expiry = tick + _ENEMY_SITE_MEMORY_TICKS
        for unit in enemies:
            if unit.get("build") != 100:
                continue
            record = self.types.get(str(unit.get("type", "")).upper())
            if record is None or record.get("speed", 0) != 0:
                continue
            position = unit.get("position")
            if (not isinstance(position, list) or len(position) != 3
                    or type(position[0]) is not int or type(position[2]) is not int):
                continue
            self._enemy_holds[(position[0], position[2])] = expiry
        if self._enemy_holds:
            stale = [held for held, until in self._enemy_holds.items() if until <= tick]
            for held in stale:
                del self._enemy_holds[held]

    def _enemy_holds_site(self, point: Point, enemies: list[dict[str, Any]]) -> bool:
        """True when a visible static enemy stands within blocking range of
        `point`, so its plot cannot be built on any more."""
        for unit in enemies:
            if unit.get("build") != 100:
                continue
            record = self.types.get(str(unit.get("type", "")).upper())
            if record is None or record.get("speed", 0) != 0:
                continue
            position = unit.get("position")
            if (not isinstance(position, list) or len(position) != 3
                    or type(position[0]) is not int or type(position[2]) is not int):
                continue
            if self._distance(point, (position[0], position[2])) <= _ENEMY_BLOCK_RADIUS_SQ:
                return True
        return False

    def _new_task(self, tick: int, role: str) -> BuildTask:
        self.task_sequence += 1
        task_id = f"build-{self.task_sequence:03d}"
        task = BuildTask(task_id, role, self.role_types[role], tick, updated_tick=tick)
        self.tasks[task_id] = task
        return task

    def _reactive_defense_enabled(self) -> bool:
        """Whether the revision-12 offensive defence controller is active."""
        return self.siting_revision >= 12 and getattr(self, "style", None) == "offense"

    def _enemy_is_potential_threat(self, enemy: dict[str, Any]) -> bool:
        """Classify a *visible* unit without inventing hidden capabilities.

        Unknown visible types remain conservative threats.  Known unarmed
        structures do not by themselves justify spending metal on a tower.
        """
        record = self.types.get(str(enemy.get("type", "")).upper())
        if record is None:
            return True
        return any(isinstance(weapon, str) and weapon and weapon.upper() != "NOWEAPON"
                   for weapon in (record.get("weapons") or []))

    def _visible_defense_threats(self, own: list[dict[str, Any]],
                                 enemies: list[dict[str, Any]], ground_only: bool = False) -> list[dict[str, Any]]:
        """Visible potential threats near the base or the living commander."""
        if not self._reactive_defense_enabled() or self.base is None:
            return []
        commanders = self._completed(own, self.commander_type) if self.commander_type else []
        anchor = self._position(commanders[0]) if commanders else self.base
        threats = []
        for enemy in enemies:
            if not self._enemy_is_potential_threat(enemy):
                continue
            if ground_only and self._is_air_unit(enemy):
                continue
            position = self._position(enemy)
            if (self._distance(position, self.base) <= self.config["base_defense_radius"] ** 2
                    or (commanders and self._distance(position, anchor)
                        <= self.config["commander_danger_radius"] ** 2)):
                threats.append(enemy)
        return threats

    def _reactive_defense(self, tick: int, own: list[dict[str, Any]],
                          enemies: list[dict[str, Any]]) -> None:
        """Queue a bounded tower response to a visible threat or damage alert."""
        if not self._reactive_defense_enabled() or "defense" not in self.role_types:
            return
        ground_threats = self._visible_defense_threats(
            own, enemies, ground_only=self.siting_revision >= 13)
        damage_only = self._damage_only_active(tick, own, enemies)
        if not ground_threats and not damage_only:
            return
        tower = self.role_types["defense"]
        active = sum(task.status in ("pending", "assigned") and task.role == "defense"
                     for task in self.tasks.values())
        in_progress = any(str(unit.get("type", "")).upper() == tower and unit.get("build") != 100
                          for unit in own)
        completed = len(self._completed(own, tower))
        failures = sum(task.status == "failed" and task.role == "defense"
                       for task in self.tasks.values())
        if (not active and not in_progress and failures < 3
                and completed < _REACTIVE_DEFENSE_CAP):
            self._new_task(tick, "defense")

    def _reactive_economy(self, tick: int, own: list[dict[str, Any]],
                          observation: dict[str, Any], enemies: list[dict[str, Any]]) -> None:
        """Queue the builds the fixed sequence never planned.

        Energy is coupled to metal: an unpaid second stops extractors and
        builders alike, so a draining reserve buys an emergency solar
        collector even after the sequence is exhausted. Once every deposit is
        claimed or contested, a metal synthesizer trades surplus energy for
        metal while the metal flow is the bottleneck.
        """
        economy = observation.get("economy")
        if not isinstance(economy, dict):
            return
        energy = economy.get("energy") if isinstance(economy.get("energy"), dict) else {}
        metal = economy.get("metal") if isinstance(economy.get("metal"), dict) else {}
        e_amount, e_storage = energy.get("amount"), energy.get("storage")
        e_income, e_expense = energy.get("income"), energy.get("expense")
        if not all(type(value) in (int, float) for value in (e_amount, e_storage, e_income, e_expense)):
            return
        if (e_storage > 0
                and e_amount / e_storage * 100 <= self.config["energy_crisis_percent"]
                and e_income - e_expense < 0):
            active = sum(task.status in ("pending", "assigned") and task.role == "energy"
                         for task in self.tasks.values())
            completed = len(self._completed(own, self.role_types["energy"]))
            failures = sum(task.status == "failed" and task.role == "energy"
                           for task in self.tasks.values())
            if (active == 0 and failures < 3
                    and completed < self.config["energy_target"] + self.config["reactive_energy_cap"]):
                self._new_task(tick, "energy")
        self._reactive_metal(tick, own, observation, enemies)
        if self.synth_type is None:
            return
        m_amount, m_storage = metal.get("amount"), metal.get("storage")
        m_income, m_expense = metal.get("income"), metal.get("expense")
        if not all(type(value) in (int, float) for value in (m_amount, m_storage, m_income, m_expense)):
            return
        reserved = [item.point for item in self.tasks.values()
                    if item.status in ("pending", "assigned") and item.point is not None]
        if self._metal_point(self.base or (0, 0), self.role_types["metal"], own, reserved,
                             None, enemies) is not None:
            return
        metal_pressure = (m_income - m_expense <= self.config["synth_metal_net_max"]
                          or (m_storage > 0
                              and m_amount / m_storage * 100 <= self.config["synth_metal_fraction_max"]))
        slack = e_income - e_expense >= self.config["synth_energy_net_min"]
        active = sum(task.status in ("pending", "assigned") and task.role == "synth"
                     for task in self.tasks.values())
        completed = len(self._completed(own, self.synth_type))
        failures = sum(task.status == "failed" and task.role == "synth"
                       for task in self.tasks.values())
        if (slack and metal_pressure and active == 0 and failures < 3
                and completed < self.config["synth_max"]):
            self._new_task(tick, "synth")

    def _reactive_metal(self, tick: int, own: list[dict[str, Any]],
                        observation: dict[str, Any], enemies: list[dict[str, Any]]) -> None:
        """Queue another extractor while a drained reserve shows demand and
        unclaimed sites remain.

        Revision 7. The fixed sequence stops at metal_target extractors, but a
        long offensive match keeps the factory spending every unit of income:
        the metal reserve sat near zero for most of the Ice Scream losses
        (420a6b12: 3 extractors, ~5 metal/s, reserve 0 from t14400, storage at
        the cap by t78000 while the army died; 80 units lost against 79
        produced) while the Core AI fielded 5+ visible extractors. Production
        is metal-limited, so the cap converts directly into a smaller army.
        This mirrors the reactive energy logic: trigger on a drained reserve
        with a factory standing and an unclaimed, uncontested site, one task
        at a time, failures counted, and a hard cap above the sequence target.
        When the sites run out this stops and the synthesizer path takes over.
        """
        if self.siting_revision < 7 or self.base is None:
            return
        factory_type = self.role_types.get("factory")
        if not factory_type or not self._completed(own, factory_type):
            return
        if not self._reactive_builder_available(own):
            return
        economy = observation.get("economy")
        if not isinstance(economy, dict):
            return
        metal = economy.get("metal") if isinstance(economy.get("metal"), dict) else {}
        m_amount, m_storage = metal.get("amount"), metal.get("storage")
        if not (type(m_amount) in (int, float) and type(m_storage) in (int, float) and m_storage > 0):
            return
        if m_amount / m_storage * 100 > _METAL_EXPANSION_PERCENT:
            return
        reserved = [item.point for item in self.tasks.values()
                    if item.status in ("pending", "assigned") and item.point is not None]
        if self._metal_point(self.base, self.role_types["metal"], own, reserved,
                             None, enemies) is None:
            return
        active = sum(task.status in ("pending", "assigned") and task.role == "metal"
                     for task in self.tasks.values())
        completed = len(self._completed(own, self.role_types["metal"]))
        failures = sum(task.status == "failed" and task.role == "metal"
                       for task in self.tasks.values())
        if (active == 0 and failures < 3
                and completed < self.config["metal_target"] + _REACTIVE_METAL_EXTRA):
            self._new_task(tick, "metal")

    def _idle_builder_work(self, own: list[dict[str, Any]], builders: dict[Any, dict[str, Any]],
                           assigned: set[int], queues: dict[int, dict[str, Any]],
                           actions: list[Action]) -> None:
        """Put unassigned builders to work: repair damaged units first, then
        reclaim nearby static features. OA exposes both orders; an idle
        constructor is pure waste, while a reclaimed tree feeds the energy
        grid and a repaired unit stays in the fight.
        """
        repaired: set[int] = set()
        radius = self.config["reclaim_radius"] ** 2
        centers = self._centers()
        # Keep builders off the factory spawn exit: reclaiming a feature right
        # next to the lab parks a constructor on the exit and head-blocks
        # production, so those centers are skipped while a factory stands.
        factory_type = self.role_types.get("factory")
        factory_positions = ([self._position(factory) for factory in self._completed(own, factory_type)]
                             if factory_type else [])
        clearance = self.config["factory_clear_radius"] ** 2
        if centers and factory_positions:
            centers = [center for center in centers
                       if not any(self._distance((center[0], center[1]), factory) < clearance
                                  for factory in factory_positions)]
        for unit_id in sorted(builders):
            if unit_id in assigned:
                continue
            builder = builders[unit_id]
            position = self._position(builder)
            orders = self._queue(queues, unit_id)
            if self.siting_revision >= 11 and factory_positions:
                near = [fpos for fpos in factory_positions
                        if self._distance(position, fpos) < clearance]
                if near:
                    kinds = [str(order.get("kind", "")).lower() for order in orders]
                    busy = any(
                        order.get("build") or any(
                            piece in str(order.get("kind", "")).lower()
                            for piece in ("build", "attack", "guard", "patrol", "repair"))
                        for order in orders)
                    if any("move" in kind for kind in kinds) or busy:
                        continue
                    # Revision 11: a reclaim target outside the clearance can
                    # still leave a builder stuck on the spawn exit. Evict
                    # idle/reclaiming builders before selecting new work.
                    target = self._evict_point(position, near[0])
                    if target is not None:
                        if not self._has_point(orders, target, ("move",)):
                            actions.append(Action({"units": [unit_id], "kind": "move",
                                                   "point": [target[0], target[1]], "append": False},
                                                  f"builder {unit_id} clears factory exit",
                                                  priority=True))
                        continue
            # Revision 7: the commander keeps his idle work near the base. The
            # repair order carries no distance limit, so a damaged army unit
            # away from home pulled him out, and the reclaim chains then held
            # him there feature by feature (Ice Scream fb56e33a: a repair at
            # t22440 followed by ~30 reclaim orders at a point 2500px from the
            # base; he died there at t33420. 420a6b12: the same drift over 458
            # reclaim orders ended with his death at t90120; af8230bd likewise
            # at t66090). Losing the commander ends the match, so he only
            # repairs or reclaims within commander_build_range of the base --
            # the same range that keeps his metal builds home. Revisions 7-8
            # apply this only to the commander for replay compatibility;
            # revision 9 extends the boundary to dedicated constructors too.
            is_commander = str(builder.get("type", "")).upper() == self.commander_type
            work_limit_sq = None
            if (self.base is not None
                    and (self.siting_revision >= 9
                         or (self.siting_revision >= 7 and is_commander))):
                work_limit_sq = self.config["commander_build_range"] ** 2
            damaged = sorted(
                (unit for unit in own if unit.get("build") == 100
                 and unit["id"] != unit_id and unit["id"] not in repaired
                 and type(unit.get("health")) in (int, float)
                 and unit["id"] in self._prev_health
                 and unit["health"] < self._prev_health[unit["id"]]),
                key=lambda unit: (unit["health"] - self._prev_health[unit["id"]], unit["id"]))
            if work_limit_sq is not None:
                damaged = [unit for unit in damaged
                           if self._distance(self.base, self._position(unit)) <= work_limit_sq]
            if damaged:
                target = int(damaged[0]["id"])
                if not self._has_target(orders, target, ("repair",)):
                    repaired.add(target)
                    actions.append(Action({"units": [unit_id], "kind": "repair", "target": target,
                                           "append": False},
                                          f"builder {unit_id} repairs damaged unit {target}"))
                continue
            # The exit check and reclaim selection must agree on which work
            # this builder can do. Keep the shared centers intact for the
            # unrestricted constructors and legacy revisions.
            eligible_centers = centers
            if work_limit_sq is not None:
                eligible_centers = [center for center in centers
                                    if self._distance(self.base, (center[0], center[1])) <= work_limit_sq]
            if self.siting_revision >= 13:
                eligible_centers = [center for center in eligible_centers
                                    if (unit_id, (center[0], center[1])) not in self._reclaim_attempted]
            # Evict idle builders from the factory spawn exit: a constructor
            # parked on the exit head-blocks production. Builders that have
            # reclaim work leave the zone on their own; only those with nothing
            # to do inside the clearance are pushed out.
            issued = False
            if factory_positions:
                near = [fpos for fpos in factory_positions
                        if self._distance(position, fpos) < clearance]
                if near:
                    has_work = bool(eligible_centers) and \
                        min(self._distance(position, (c[0], c[1])) for c in eligible_centers) <= radius
                    if not has_work:
                        target = self._evict_point(position, near[0])
                        if target is not None and not self._has_point(orders, target, ("move",)):
                            actions.append(Action({"units": [unit_id], "kind": "move",
                                                   "point": [target[0], target[1]], "append": False},
                                                  f"builder {unit_id} clears factory exit"))
                            issued = True
            if not issued and eligible_centers:
                nearest = min(eligible_centers, key=lambda item: (self._distance(position, item), item))
                point = (nearest[0], nearest[1])
                if (self._distance(position, point) <= radius
                        and not self._has_point(orders, point, ("reclaim",))):
                    if self.siting_revision >= 13:
                        # Static features do not respawn.  Do not recreate the
                        # same reclaim after OA returns the builder to Standby;
                        # known refusals are forgotten by reject()/defer().
                        self._reclaim_attempted.add((unit_id, point))
                    actions.append(Action({"units": [unit_id], "kind": "reclaim",
                                           "point": [point[0], point[1]], "append": False},
                                          f"builder {unit_id} reclaims feature at ({point[0]}, {point[1]})"))
                    issued = True
            if (not issued and work_limit_sq is not None
                    and self._stale_repair(orders, own, work_limit_sq)):
                # Revision 7 (review): the repair check above guards only NEW
                # orders. A repair target that walks past the work radius
                # leaves its order in OA's queue, and the commander keeps
                # chasing it; recall him to the base when that stale repair is
                # the only work left. Construction and defence orders keep
                # priority and are never overwritten (_stale_repair).
                point = self.base
                if not self._has_point(orders, point, ("move",)):
                    actions.append(Action({"units": [unit_id], "kind": "move",
                                           "point": [point[0], point[1]], "append": False},
                                          (f"commander {unit_id} recalls from a repair target outside the work radius"
                                           if is_commander else
                                           f"builder {unit_id} recalls from work outside the home radius")))
            if (not issued and work_limit_sq is not None
                    and self.siting_revision >= 8 and self.base is not None
                    and self._distance(self.base, position) > work_limit_sq
                    and not orders):
                # Revision 8: an idle commander beyond the work radius walks
                # home. Revision 7 keeps his idle work near the base but left
                # him wherever a finished task or an evade drop (Ice Scream
                # 42dcf2bd: ~14500 ticks Standby 2400px from base after the
                # shipyard completed, then pulled back through the assault by
                # a new metal task). The recall is a single move order: it is
                # not re-issued while the walk sits in the queue, and it stops
                # applying inside the radius, so it cannot loop; defence and
                # construction orders keep priority (this builder is unassigned
                # and unordered, and the stale-repair recall above covers the
                # queue-with-stale-repair case).
                point = self.base
                actions.append(Action({"units": [unit_id], "kind": "move",
                                       "point": [point[0], point[1]], "append": False},
                                      (f"commander {unit_id} returns to base from beyond the work radius"
                                       if is_commander else
                                       f"builder {unit_id} returns to base from beyond the home radius")))

    def _stale_repair(self, orders: list[dict[str, Any]], own: list[dict[str, Any]],
                      work_limit_sq: int) -> bool:
        """True when the queue's remaining work is a repair order whose target
        has moved past the commander's work radius, with nothing else to
        preserve.

        Revision 7 (review): the repair-issuing check only guards NEW orders,
        so a target that walks past the radius leaves its order in the queue
        and the commander chasing it; the queue is re-checked every tick.
        Orders belonging to assigned construction (a build order) or to
        defence and other active work (move/attack/guard/patrol) make the
        queue busy: the recall never overwrites them.
        """
        if self.base is None:
            return False
        stale = False
        for order in orders:
            kind = str(order.get("kind", "")).lower()
            if "repair" in kind:
                target = next((unit for unit in own if unit.get("id") == order.get("target")), None)
                if (target is not None
                        and self._distance(self.base, self._position(target)) > work_limit_sq):
                    stale = True
            elif self.siting_revision >= 9 and "reclaim" in kind:
                # Revision 9 also recalls a constructor whose existing
                # reclaim order points outside the home work radius.
                point = order.get("point")
                if (isinstance(point, list) and len(point) == 3
                        and type(point[0]) is int and type(point[2]) is int
                        and self._distance(self.base, (point[0], point[2])) > work_limit_sq):
                    stale = True
            elif (order.get("build") or "build" in kind
                  or any(piece in kind for piece in ("move", "attack", "guard", "patrol"))):
                return False
        return stale

    def _evict_point(self, position: Point, factory: Point) -> Point | None:
        """Point just outside the factory clearance zone, away from the factory."""
        reach = self.config["factory_clear_radius"] + 64
        dx = position[0] - factory[0]
        dz = position[1] - factory[1]
        dist_sq = dx * dx + dz * dz
        if dist_sq == 0:
            dx, dz = 1, 0
            dist_sq = 1
        scale = reach / (dist_sq ** 0.5)
        tx = int(factory[0] + dx * scale)
        tz = int(factory[1] + dz * scale)
        if not (0 <= tx < self.width and 0 <= tz < self.height):
            return None
        return (tx, tz)

    def _issue_build(self, task: BuildTask, builder_id: int, tick: int) -> Action | None:
        if task.point is None:
            return None
        if task.attempts >= self.config["max_build_attempts"]:
            task.status = "failed"
            task.builder_id = None
            task.last_error = "attempt_limit"
            return None
        task.builder_id, task.status, task.updated_tick = builder_id, "assigned", tick
        task.attempts += 1
        task.order_tick = tick
        task.builder_best_dist = None
        task.builder_seen.clear()
        task.builder_progress_dist = None
        task.builder_progress_tick = -1
        if self.siting_revision >= 13:
            task.structure_id = None
            task.no_site_since = None
            task.progress = -1
        return Action({"units": [builder_id], "kind": "build", "type": task.unit_type,
                       "point": list(task.point), "facing": (self.task_sequence + task.attempts) % 4,
                       "append": False}, f"{task.task_id}: {task.role}", task.task_id)

    def reject(self, action: Action, reason: str) -> None:
        """Apply a known OA refusal; transport-unknown outcomes never call this."""
        self._forget_reclaim(action)
        self._cancel_defence_wipe(action)
        if action.task_id is not None:
            task = self.tasks[action.task_id]
            if task.point is not None:
                self._block_site(task.point, self.last_tick)
            task.point = None
            task.builder_id = None
            if self.siting_revision >= 13:
                task.structure_id = None
                task.no_site_since = None
            task.updated_tick = self.last_tick
            task.last_error = reason
            task.status = "failed" if task.attempts >= self.config["max_build_attempts"] else "pending"
            return
        units, arguments = action.arguments["units"], action.arguments
        if arguments.get("kind") == "factory" and len(units) == 1:
            self.rejected_production.add((units[0], str(arguments.get("type", "")).upper()))

    def _cancel_defence_wipe(self, action: Action) -> None:
        """Revision 8: drop a pending self-wipe record for a move that never
        applied. A defence move OA refused (reject) or the step budget
        deferred (defer) was never issued, so it cannot have cancelled a
        build order; without this the order would be attributed to a move
        that never happened. Only recorded builders (assigned tasks whose
        build order was live when the move was formed) can match."""
        if not self._defense_wipes:
            return
        if action.arguments.get("kind") != "move":
            return
        for unit_id in action.arguments.get("units", []):
            self._defense_wipes.pop(unit_id, None)

    def defer(self, action: Action) -> None:
        """Undo the local reservation for a build order that was not sent."""
        self._forget_reclaim(action)
        self._cancel_defence_wipe(action)
        if action.task_id is None:
            return
        task = self.tasks[action.task_id]
        task.builder_id = None
        task.status = "pending"
        task.attempts = max(0, task.attempts - 1)

    def _sweep(self, remaining: list[dict[str, Any]]) -> list[Action]:
        """Advance the army toward the last known enemy position, then toward
        distant metal spots, while the enemy stays silent. A turtling enemy
        otherwise stalls the match forever: no visible target, no radar
        contact, and the army waits at home.

        A map where the enemy never comes into view gets a blind sweep toward
        the farthest unvisited spot after `sweep_blind_ticks` ticks; a target
        unvisited for `sweep_stall_ticks` is abandoned so an army stuck on
        terrain does not chase it forever. One batched move order per 64
        units keeps the step budget free for everything else.
        """
        if self.base is None:
            return []
        seen = self._last_enemy_seen
        seen_tick = seen[0] if seen is not None else 0
        seen_point = seen[1] if seen is not None else None
        idle_ticks = self.config["sweep_idle_ticks"] if seen is not None else self.config["sweep_blind_ticks"]
        if self.last_tick - seen_tick < idle_ticks:
            return []
        target = self._sweep_target
        if target is None:
            if seen_point is not None and seen_point not in self._sweep_visited:
                target = seen_point
            else:
                candidates = [point for point in sorted(self.metal, key=lambda p: (-self._distance(self.base, p), p))
                              if point not in self._sweep_visited]
                target = candidates[0] if candidates else None
            if target is None:
                return []
            self._sweep_target = target
            self._sweep_target_since = self.last_tick
        elif self.last_tick - (self._sweep_target_since or self.last_tick) >= self.config["sweep_stall_ticks"]:
            self._sweep_visited.append(target)
            self._sweep_target = None
            self._sweep_target_since = None
            return []
        radius = self.config["sweep_radius"] ** 2
        positions = [self._position(unit) for unit in remaining]
        if all(self._distance(pos, target) <= radius for pos in positions):
            self._sweep_visited.append(target)
            self._sweep_target = None
            self._sweep_target_since = None
            return []
        moving = [unit["id"] for unit in remaining if self._distance(self._position(unit), target) > radius]
        actions: list[Action] = []
        for start in range(0, len(moving), 64):
            batch = moving[start:start + 64]
            if batch:
                actions.append(Action({"units": batch, "kind": "move", "point": list(target),
                                       "append": False},
                                      f"army sweeps toward {target} after enemy silence"))
        return actions

    def _air_threat_active(self) -> bool:
        """True while an enemy air unit was seen recently: the factory should
        pour out its anti-air units instead of the normal rotation."""
        return (self._last_air_threat is not None
                and self.last_tick - self._last_air_threat < self.config["air_threat_memory_ticks"])

    def _factory_orders(self, own: list[dict[str, Any]], queues: dict[int, dict[str, Any]]) -> list[Action]:
        actions: list[Action] = []
        if not self.builder_type:
            return actions
        factories = self._completed(own, self.role_types["factory"])
        all_queues = [order for unit in own for order in self._queue(queues, unit["id"])]
        completed_builders = len(self._completed(own, self.builder_type))
        builder_queued = any(str(order.get("build", "")).upper() == self.builder_type for order in all_queues)
        for factory in sorted(factories, key=lambda unit: unit["id"]):
            factory_id = factory["id"]
            orders = self._queue(queues, factory_id)
            queued = sum(max(1, int(order.get("parameter_2") or 1)) for order in orders
                         if str(order.get("build", "")).upper() in self.types[self.role_types["factory"]]["builds"])
            if queued >= self.config["factory_queue"]:
                continue
            choices: list[str]
            if completed_builders + (1 if builder_queued else 0) < self.config["max_builders"] - 1:
                choices = [self.builder_type]
            else:
                start = self.production_sequence % len(self.combat_types)
                choices = self.combat_types[start:] + self.combat_types[:start]
                if self._air_threat_active():
                    anti_air = [name for name in choices if name in self.aa_types]
                    if anti_air:
                        choices = anti_air + [name for name in choices if name not in self.aa_types]
            product = next((name for name in choices if (factory_id, name) not in self.rejected_production), None)
            if product is None:
                continue
            if choices == [self.builder_type]:
                builder_queued = True
            else:
                self.production_sequence += 1
            actions.append(Action({"units": [factory_id], "kind": "factory", "type": product,
                                   "count": 1, "append": True}, f"factory {factory_id}: {product}"))
        return actions

    def _shipyard_orders(self, own: list[dict[str, Any]], queues: dict[int, dict[str, Any]]) -> list[Action]:
        """Build a small warship fleet while the budget allows.

        Only on water maps (naval_enabled) and only up to naval_max_ships:
        destroyers and submarines that ground units cannot replace, to fight
        enemy navies.
        """
        actions: list[Action] = []
        shipyard_type = self.role_types.get("shipyard")
        if not self.naval_enabled or not shipyard_type or not self.naval_warship_types:
            return actions
        shipyards = self._completed(own, shipyard_type)
        if not shipyards:
            return actions
        existing = sum(1 for unit in own if unit.get("build") == 100
                       and str(unit.get("type", "")).upper() in self.naval_warship_types)
        queued = sum(1 for unit in own for order in self._queue(queues, unit["id"])
                     if str(order.get("build", "")).upper() in self.naval_warship_types)
        budget = self.config["naval_max_ships"] - existing - queued
        if budget <= 0:
            return actions
        for shipyard in sorted(shipyards, key=lambda unit: unit["id"]):
            if budget <= 0:
                break
            if len(self._queue(queues, shipyard["id"])) >= 1:
                continue
            choices = self.naval_warship_types
            start = self.naval_production_sequence % len(choices)
            rotated = choices[start:] + choices[:start]
            product = next((name for name in rotated
                            if (shipyard["id"], name) not in self.rejected_production), None)
            if product is None:
                continue
            self.naval_production_sequence += 1
            actions.append(Action({"units": [shipyard["id"]], "kind": "factory", "type": product,
                                   "count": 1, "append": True}, f"shipyard {shipyard['id']}: {product}"))
            budget -= 1
        return actions

    def _naval_orders(self, own: list[dict[str, Any]], enemies: list[dict[str, Any]],
                      queues: dict[int, dict[str, Any]], used: set[int]) -> list[Action]:
        """Point the warships at enemy warships.

        Ground units cannot fight submerged submarines or ships in deep
        water, so when an enemy navy is spotted the fleet engages it instead
        of idling at home.
        """
        actions: list[Action] = []
        if (not self.naval_enabled or not self.naval_warship_types or not self.naval_types
                or self.base is None):
            return actions
        ships = [unit for unit in own if unit.get("build") == 100
                 and str(unit.get("type", "")).upper() in self.naval_warship_types
                 and unit["id"] not in used]
        if not ships:
            return actions
        enemy_naval = [enemy for enemy in enemies
                       if str(enemy.get("type", "")).upper() in self.naval_types]
        if not enemy_naval:
            return actions
        assert self.base is not None
        target = min(enemy_naval,
                     key=lambda unit: (self._distance(self.base, self._position(unit)), unit["id"]))
        target_point = self._position(target)
        for ship in ships:
            orders = self._queue(queues, ship["id"])
            if self._has_target(orders, target["id"], ("attack", "suppress")):
                continue
            if self._has_point(orders, target_point, ("attack",)):
                continue
            actions.append(Action({"units": [ship["id"]], "kind": "attack", "target": target["id"],
                                   "append": False}, f"warship attacks enemy ship {target['id']}"))
            used.add(ship["id"])
        return actions

    def _note_production_stall(self, tick: int, own: list[dict[str, Any]],
                               enemies: list[dict[str, Any]], notes: list[str]) -> None:
        """Flag a production drought: with a factory standing and no enemy
        around to explain losses, the factory should keep turning out combat
        units. A long drought means the spawn exit is blocked and head-blocking
        the queue, so it is reported once per episode.
        """
        factory_type = self.role_types.get("factory")
        has_factory = bool(factory_type) and bool(self._completed(own, factory_type))
        combat_count = sum(1 for unit in own if unit.get("build") == 100
                           and str(unit.get("type", "")).upper() in self.combat_types)
        if self._prev_combat_count is not None and combat_count > self._prev_combat_count:
            self._combat_output_tick = tick
            self._factory_stall_notified = False
        self._prev_combat_count = combat_count
        if enemies:
            self._factory_stall_notified = False
            return
        if (has_factory and not self._factory_stall_notified
                and tick - self._combat_output_tick >= self.config["factory_stall_ticks"]):
            notes.append(f"no combat output for {tick - self._combat_output_tick} ticks with a factory "
                         f"and no enemies; spawn exit likely blocked")
            self._factory_stall_notified = True

    def _evade_destination(self, commander: dict[str, Any],
                           threats: list[dict[str, Any]]) -> Point:
        """Choose a revision-12 retreat using all currently visible threats.

        A single nearest target can make the commander walk towards a second
        attacker.  Score every candidate by its distance to the closest
        threat, cap that score at the danger radius, then prefer home and a
        shorter move.  No off-screen position or weapon range is assumed.
        """
        x, z = self._position(commander)
        danger = self.config["commander_danger_radius"] ** 2
        candidates: list[tuple[int, int, int, int, int]] = []
        for dx, dz in ((400, 0), (-400, 0), (0, 400), (0, -400),
                       (280, 280), (-280, 280), (280, -280), (-280, -280)):
            px = max(32, min(self.width - 33, x + dx))
            pz = max(32, min(self.height - 33, z + dz))
            separation = min((self._distance((px, pz), self._position(enemy))
                              for enemy in threats), default=0)
            home = self._distance((px, pz), self.base) if self.base is not None else 0
            movement = (px - x) ** 2 + (pz - z) ** 2
            candidates.append((min(separation, danger), -home, -movement, px, pz))
        return max(candidates)[-2:]

    def _reserve_for_air(self, units: list[dict[str, Any]], commander: dict[str, Any] | None,
                         queues: dict[int, dict[str, Any]], actions: list[Action]) -> None:
        """Keep non-AA reserves at home instead of ordering them into air."""
        if not units:
            return
        if self.base is not None:
            for start in range(0, len(units), 64):
                ids = [unit["id"] for unit in units[start:start + 64]
                       if not self._has_point(self._queue(queues, unit["id"]), self.base, ("move",))]
                if ids:
                    actions.append(Action({"units": ids, "kind": "move", "point": list(self.base),
                                           "append": False}, "air defense reserve returns to base"))
        elif commander is not None:
            target = commander["id"]
            for start in range(0, len(units), 64):
                ids = [unit["id"] for unit in units[start:start + 64]
                       if not self._has_target(self._queue(queues, unit["id"]), target, ("guard",))]
                if ids:
                    actions.append(Action({"units": ids, "kind": "guard", "target": target,
                                           "append": False}, "air defense reserve guards commander"))

    def _defense_typed(self, own: list[dict[str, Any]], threatened: list[dict[str, Any]],
                       near_commander: list[dict[str, Any]], commander: dict[str, Any] | None,
                       queues: dict[int, dict[str, Any]]) -> tuple[list[Action], set[int]]:
        """Revision 13: separate air targets from the ground-defence response.

        This is a controller policy, not a claim that a particular weapon can
        or cannot hit a target.  The installed catalogue already identifies
        AA units and air unit descriptions; use those facts instead of sending
        every combat unit at every visible aircraft.  Unknown types remain
        conservative threats through _enemy_is_potential_threat.
        """
        anchor = self._position(commander) if commander is not None else self.base
        assert anchor is not None
        combat = [unit for unit in own if unit.get("build") == 100
                  and str(unit.get("type", "")).upper() in self.combat_types]
        candidates: list[tuple[int, int, dict[str, Any], list[dict[str, Any]], bool]] = []
        for enemy in threatened:
            air = self._is_air_unit(enemy)
            eligible = [unit for unit in combat
                        if not air or str(unit.get("type", "")).upper() in self.aa_types]
            if eligible:
                candidates.append((self._distance(anchor, self._position(enemy)), enemy["id"],
                                   enemy, eligible, air))
        if candidates:
            _, _, target, eligible, target_air = min(candidates, key=lambda item: (item[0], item[1]))
        else:
            target = min(threatened, key=lambda unit: (self._distance(anchor, self._position(unit)), unit["id"]))
            target_air = self._is_air_unit(target)
            eligible = []
        actions: list[Action] = []
        used = {unit["id"] for unit in combat}
        ids = [unit["id"] for unit in eligible
               if not self._has_target(self._queue(queues, unit["id"]), target["id"], ("attack", "suppress"))]
        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]
            if batch:
                actions.append(Action({"units": batch, "kind": "attack", "target": target["id"],
                                       "append": False}, f"defend base from visible {target['id']}"))
        if target_air or not eligible:
            # Non-AA units hold the commander/base while AA engages aircraft.
            # With no eligible attacker, the whole combat group holds instead
            # of making ineffective attack orders.
            reserve = ([unit for unit in combat
                        if str(unit.get("type", "")).upper() not in self.aa_types]
                       if target_air else combat)
            self._reserve_for_air(reserve, commander, queues, actions)
        evade_threats = [unit for unit in near_commander
                         if self._enemy_is_potential_threat(unit)]
        if commander is not None and evade_threats:
            point = self._evade_destination(commander, evade_threats)
            if not self._has_point(self._queue(queues, commander["id"]), point, ("move",)):
                actions.append(Action({"units": [commander["id"]], "kind": "move",
                                       "point": list(point), "append": False}, "commander evades visible threat"))
            used.add(commander["id"])
        return actions, used

    def _damage_defense(self, own: list[dict[str, Any]],
                        queues: dict[int, dict[str, Any]]) -> tuple[list[Action], set[int]]:
        """Conservative response when damage is known but the attacker is not.

        Only idle combat units are told to guard the commander; active attacks,
        movement, construction and repair queues are not overwritten. The
        commander returns home only when idle and not assigned to a build task.
        No target ID, radar contact, or off-screen position is fabricated.
        """
        actions: list[Action] = []
        used: set[int] = set()
        commanders = self._completed(own, self.commander_type)
        commander = commanders[0] if commanders else None
        if commander is None or self.base is None:
            return actions, used
        combat = [unit for unit in own if unit.get("build") == 100
                  and str(unit.get("type", "")).upper() in self.combat_types]
        idle = []
        for unit in combat:
            orders = self._queue(queues, unit["id"])
            if any(str(order.get("kind", "")).lower() not in ("standby", "idle")
                   for order in orders):
                continue
            if not self._has_target(orders, commander["id"], ("guard",)):
                idle.append(unit)
        ids = [unit["id"] for unit in idle]
        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]
            if batch:
                actions.append(Action({"units": batch, "kind": "guard", "target": commander["id"],
                                       "append": False},
                                      "damage alert: guard commander/base; attacker unknown"))
                used.update(batch)
        commander_busy = any(task.status == "assigned" and task.builder_id == commander["id"]
                             for task in self.tasks.values())
        if (self._commander_damage_tick is not None
                and self.last_tick - self._commander_damage_tick <= _DAMAGE_ALERT_TICKS
                and not commander_busy and not self._queue(queues, commander["id"])
                and self._distance(self._position(commander), self.base) > 64 ** 2):
            actions.append(Action({"units": [commander["id"]], "kind": "move", "point": list(self.base),
                                   "append": False},
                                  "damage alert: commander returns to base; attacker unknown"))
            used.add(commander["id"])
        return actions, used

    def _defense(self, own: list[dict[str, Any]], enemies: list[dict[str, Any]],
                 queues: dict[int, dict[str, Any]]) -> tuple[list[Action], set[int]]:
        if self.base is None or self.commander_type is None:
            return [], set()
        if self._damage_only_active(self.last_tick, own, enemies):
            return self._damage_defense(own, queues)
        if not enemies:
            return [], set()
        commanders = self._completed(own, self.commander_type)
        commander = commanders[0] if commanders else None
        anchor = self._position(commander) if commander is not None else self.base
        near_base = [unit for unit in enemies if self._distance(self._position(unit), self.base)
                     <= self.config["base_defense_radius"] ** 2]
        near_commander = [unit for unit in enemies if self._distance(self._position(unit), anchor)
                          <= self.config["commander_danger_radius"] ** 2] if commander is not None else []
        revision12_offense = self._reactive_defense_enabled()
        if revision12_offense:
            # A base threat must not hide a closer threat to the commander.
            threatened = list(near_base)
            threatened.extend(unit for unit in near_commander
                              if unit["id"] not in {item["id"] for item in threatened})
        else:
            threatened = near_base if near_base else near_commander
        if self.siting_revision >= 13 and revision12_offense:
            threatened = [unit for unit in threatened if self._enemy_is_potential_threat(unit)]
            if not threatened:
                return [], set()
            return self._defense_typed(own, threatened, near_commander, commander, queues)
        if not threatened:
            return [], set()
        target = min(threatened, key=lambda unit: (self._distance(anchor, self._position(unit)), unit["id"]))
        combat = [unit for unit in own if unit.get("build") == 100
                  and str(unit.get("type", "")).upper() in self.combat_types]
        actions: list[Action] = []
        used: set[int] = {unit["id"] for unit in combat}
        ids = [unit["id"] for unit in combat
               if not self._has_target(self._queue(queues, unit["id"]), target["id"], ("attack", "suppress"))]
        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]
            if batch:
                actions.append(Action({"units": batch, "kind": "attack", "target": target["id"],
                                       "append": False}, f"defend base from visible {target['id']}"))
                used.update(batch)
        if commander is not None and near_commander:
            if revision12_offense:
                point = self._evade_destination(commander, near_commander)
            else:
                x, z = anchor
                ex, ez = self._position(target)
                dx, dz = x - ex, z - ez
                if dx == 0 and dz == 0:
                    dx = 1
                scale = max(abs(dx), abs(dz), 1)
                point = (max(0, min(self.width - 1, x + 240 * dx // scale)),
                         max(0, min(self.height - 1, z + 240 * dz // scale)))
            if not self._has_point(self._queue(queues, commander["id"]), point, ("move",)):
                actions.append(Action({"units": [commander["id"]], "kind": "move",
                                       "point": list(point), "append": False}, "commander evades visible threat"))
            used.add(commander["id"])
        return actions, used

    def _scout_and_army(self, own: list[dict[str, Any]], enemies: list[dict[str, Any]],
                        radar: list[dict[str, Any]], queues: dict[int, dict[str, Any]],
                        used: set[int]) -> list[Action]:
        actions: list[Action] = []
        combat = [unit for unit in own if unit.get("build") == 100
                  and str(unit.get("type", "")).upper() in self.combat_types and unit["id"] not in used]
        if not combat or self.base is None:
            return actions
        scout = min(combat, key=lambda unit: (-int(self.types[str(unit["type"]).upper()].get("speed") or 0), unit["id"]))
        remaining = [unit for unit in combat if unit["id"] != scout["id"]]
        if self.scout_targets:
            target_point = self.scout_targets[self.scout_sequence % len(self.scout_targets)]
            if self._distance(self._position(scout), target_point) <= self.config["scout_arrival_radius"] ** 2:
                self.scout_sequence += 1
                target_point = self.scout_targets[self.scout_sequence % len(self.scout_targets)]
            if not self._has_point(self._queue(queues, scout["id"]), target_point, ("move", "patrol")):
                actions.append(Action({"units": [scout["id"]], "kind": "move", "point": list(target_point),
                                       "append": False}, "scout known terrain without hidden unit data"))
        if len(remaining) >= self.config["attack_group"]:
            target: dict[str, Any] | None = None
            target_point: Point | None = None
            if enemies:
                # Keep pursuing the committed enemy while it is still visible;
                # re-targeting every decision turns the army around whenever
                # the nearest enemy flickers between decisions.
                target = next((enemy for enemy in enemies if enemy["id"] == self._combat_target_id), None)
                if target is None:
                    target = min(enemies, key=lambda unit: (self._distance(self.base, self._position(unit)), unit["id"]))
                self._combat_target_id = target["id"]
                self._combat_point = None
                self._sweep_target = None
            elif radar:
                contacts = [(contact["x"], contact["z"]) for contact in radar
                            if type(contact.get("x")) is int and type(contact.get("z")) is int]
                if contacts:
                    # A jittering radar contact must not drag the army back and
                    # forth; hold the committed point while contacts stay near it.
                    hold = self.config["attack_point_hold"] ** 2
                    if (self._combat_point is not None
                            and any(self._distance(point, self._combat_point) <= hold for point in contacts)):
                        target_point = self._combat_point
                    else:
                        target_point = min(contacts, key=lambda point: (self._distance(self.base, point), point))
                        self._combat_point = target_point
                    self._combat_target_id = None
            else:
                self._combat_target_id = None
                self._combat_point = None
            if target is None and target_point is None:
                actions.extend(self._sweep(remaining))
            elif self.siting_revision >= 7:
                # Revision 7: one batched order per group of 64 instead of one
                # order per unit. A step applies at most six orders and defers
                # the rest, so per-unit attack orders trickled the army onto
                # the target a few units per step while the first units were
                # already dying (Ice Scream 420a6b12: 625 single-unit attack
                # orders, 104 of them deferred; 420a6b12/fb56e33a/af8230bd
                # all lost the commander and the army to piecemeal fights).
                # A batched order commits the whole group at once -- the
                # concentrated-fire behaviour the knowledge base
                # (cp-ta-concentrated-fire) gives the planner -- and frees the
                # step budget for the other controllers. Semantics are
                # unchanged: every listed unit attacks the same target; the
                # per-unit path below stays for replaying revisions 1-6.
                ids: list[int] = []
                for unit in remaining:
                    orders = self._queue(queues, unit["id"])
                    if target is not None and self._has_target(orders, target["id"], ("attack", "suppress")):
                        continue
                    if target_point is not None and self._has_point(orders, target_point, ("attack",)):
                        continue
                    ids.append(unit["id"])
                if target is not None:
                    reason = f"army attacks visible unit {target['id']}"
                else:
                    reason = "army attacks ground at an unidentified radar contact"
                for start in range(0, len(ids), 64):
                    batch = ids[start:start + 64]
                    arguments: dict[str, Any] = {"units": batch, "kind": "attack", "append": False}
                    if target is not None:
                        arguments["target"] = target["id"]
                    else:
                        arguments["point"] = list(target_point)
                    actions.append(Action(arguments, reason))
            else:
                for unit in remaining:
                    orders = self._queue(queues, unit["id"])
                    if target is not None and self._has_target(orders, target["id"], ("attack", "suppress")):
                        continue
                    if target_point is not None and self._has_point(orders, target_point, ("attack",)):
                        continue
                    arguments: dict[str, Any] = {"units": [unit["id"]], "kind": "attack", "append": False}
                    if target is not None:
                        arguments["target"] = target["id"]
                        reason = f"army attacks visible unit {target['id']}"
                    elif target_point is not None:
                        arguments["point"] = list(target_point)
                        reason = "army attacks ground at an unidentified radar contact"
                    else:
                        continue
                    actions.append(Action(arguments, reason))
        else:
            self._combat_target_id = None
            self._combat_point = None
            commanders = self._completed(own, self.commander_type) if self.commander_type else []
            guard = commanders[0]["id"] if commanders else None
            if guard is not None:
                guard_ids = [unit["id"] for unit in remaining
                             if unit["id"] != guard
                             and not self._has_target(self._queue(queues, unit["id"]), guard, ("guard",))]
                step = 64 if self.siting_revision >= 7 else 1
                for start in range(0, len(guard_ids), step):
                    actions.append(Action({"units": guard_ids[start:start + step], "kind": "guard",
                                           "target": guard, "append": False},
                                          "small army guards the commander"))
        return actions

    def decide(self, observation: dict[str, Any], queues: dict[int, dict[str, Any]]) -> Decision:
        tick = observation.get("tick")
        player = observation.get("player")
        if type(tick) is not int or type(player) is not int:
            raise BaselineError("Invalid player observation")
        self.last_tick = tick
        self._expire_blocked_sites(tick)
        self._expire_site_hazards(tick)
        units = observation.get("units")
        if not isinstance(units, list):
            raise BaselineError("Observation has no units")
        own = [unit for unit in units if unit.get("owner") == player]
        enemies = [unit for unit in units if unit.get("owner") != player]
        self._ensure_roles(own)
        if enemies and self.base is not None:
            seen = min(enemies, key=lambda unit: (self._distance(self.base, self._position(unit)), unit["id"]))
            self._last_enemy_seen = (tick, self._position(seen))
        if enemies and any(str(unit.get("type", "")).upper() in self.air_threat_types for unit in enemies):
            self._last_air_threat = tick
        if self.siting_revision >= 4:
            self._remember_enemy_holds(tick, enemies)
        notes: list[str] = []
        self._note_damage(tick, own, notes)
        self._track_structure_losses(tick, own)
        self._reconcile(tick, own, notes)
        self._ensure_tasks(tick, own)
        self._reactive_economy(tick, own, observation, enemies)
        self._reactive_defense(tick, own, enemies)
        defense, used = self._defense(own, enemies, queues)
        actions = list(defense)
        if self.siting_revision >= 8:
            # Revision 8: remember defence moves that cancel a live build
            # order (append=false replaces the queue). The queue checked here
            # is the OA state before the move applies, so a build order still
            # in it is exactly the order the move wipes; an order OA already
            # dropped is not recorded and keeps its normal attribution.
            for action in defense:
                arguments = action.arguments
                if arguments.get("kind") != "move":
                    continue
                for unit_id in arguments.get("units", []):
                    task = next((item for item in self.tasks.values()
                                 if item.status == "assigned" and item.builder_id == unit_id
                                 and item.point is not None), None)
                    if (task is not None
                            and self._has_build(self._queue(queues, unit_id), task.unit_type)):
                        self._defense_wipes[unit_id] = tick

        builders = {unit["id"]: unit for unit in own if unit.get("build") == 100
                    and str(unit.get("type", "")).upper() in (self.commander_type, self.builder_type)
                    and unit["id"] not in used}
        assigned_builders = {task.builder_id for task in self.tasks.values()
                             if task.status == "assigned" and task.builder_id is not None}
        defense_first = (self._reactive_defense_enabled() and any(
            task.role == "defense" and task.status in ("pending", "assigned")
            for task in self.tasks.values()))
        for task in sorted(self.tasks.values(), key=lambda item: (
                0 if defense_first and item.role == "defense" else 1,
                item.created_tick, item.task_id)):
            if (self.siting_revision >= 15 and task.status == "assigned"
                    and task.builder_id is not None and task.point is not None
                    and self._near_site_hazard(task.point, tick)):
                matching = [unit for unit in own
                            if str(unit.get("type", "")).upper() == task.unit_type
                            and self._distance(self._position(unit), task.point) <= 96 ** 2]
                if not matching:
                    blocked_builder = task.builder_id
                    task.point, task.builder_id = None, None
                    task.structure_id = None
                    task.no_site_since = None
                    task.status = "pending"
                    task.last_error = "site_contested"
                    task.updated_tick = tick
                    assigned_builders.discard(blocked_builder)
                    notes.append(f"{task.task_id}: site hazard; retry another site")
                    continue
            if (task.status == "assigned" and task.builder_id is not None
                    and self.siting_revision >= 4 and task.point is not None
                    and self._enemy_holds_site(task.point, enemies)):
                # An enemy structure now stands on the plot. OA cannot kick
                # it off, so the order would fail after the builder's
                # blocked wait; reset now and let the builder turn around
                # instead of marching into a blocked site. Checked before the
                # builders filter: an enemy near a site also pulls the
                # commander into defence, which would hide the task here.
                blocked_builder = task.builder_id
                self._block_site(task.point, tick)
                task.point, task.builder_id = None, None
                if self.siting_revision >= 13:
                    task.structure_id = None
                    task.no_site_since = None
                task.status = ("failed"
                               if task.attempts >= self.config["max_build_attempts"]
                               else "pending")
                task.last_error = "site_blocked_by_enemy"
                task.updated_tick = tick
                assigned_builders.discard(blocked_builder)
                notes.append(f"{task.task_id}: site blocked by an enemy structure; retry another site")
                continue
            # Revision 8: the controller's own defence move can cancel a live
            # build order (append=false replaces the queue). When that
            # happened after this order was issued, hold the task for a
            # bounded pause while the defence move is fresh -- the builder is
            # evading and cannot build anyway -- then retry for free: the site
            # was never bad, so it is not blacklisted, the attempt is given
            # back, and the point is dropped so the retry re-sites through the
            # full validation (Ice Scream 42dcf2bd build-018 / 8c4f74a1
            # build-014: the evade fired twice per battle under fire, and each
            # missing_build_order wasted an attempt and a good site while the
            # assault continued). A defence move OA refused or the step budget
            # deferred never applied, so _cancel_defence_wipe drops its record
            # and the order keeps its normal attribution. Past _SELF_WIPE_LIMIT
            # free retries the normal missing_build_order accounting resumes,
            # so a task under sustained fire still fails bounded instead of
            # halting forever.
            if (task.status == "assigned" and task.builder_id is not None and task.point is not None
                    and self.siting_revision >= 8):
                builder_id = task.builder_id
                wiped_at = self._defense_wipes.get(builder_id, -1)
                if (wiped_at >= 0 and wiped_at >= task.order_tick
                        and not self._has_build(self._queue(queues, builder_id), task.unit_type)):
                    if tick - wiped_at <= _SELF_WIPE_COOLDOWN:
                        continue
                    if self._self_wipes.get(task.task_id, 0) < _SELF_WIPE_LIMIT:
                        self._self_wipes[task.task_id] = self._self_wipes.get(task.task_id, 0) + 1
                        # The retry is genuinely free: _issue_build charges one
                        # attempt per re-issue, so give it back here (the
                        # defer() precedent) -- otherwise the "free" retries
                        # would still exhaust max_build_attempts. The point is
                        # dropped rather than kept: a pending task re-sites
                        # through the full validation (a remembered enemy hold
                        # or a new contested frame near the old point is
                        # refused instead of walked into as a stale
                        # coordinate), and the site stays out of the blacklist
                        # because it was never bad.
                        task.attempts = max(0, task.attempts - 1)
                        task.status = "pending"
                        task.builder_id = None
                        task.point = None
                        task.last_error = "order_wiped_by_defense"
                        task.updated_tick = tick
                        assigned_builders.discard(builder_id)
                        notes.append(f"{task.task_id}: build order wiped by a defence move; "
                                     "retrying the site")
                        continue
                    # Free retries exhausted: fall through to the normal
                    # missing_build_order accounting below (when the builder
                    # is free), which blocks the site and burns an attempt.
            if task.status == "assigned" and task.builder_id in builders:
                builder_id = task.builder_id
                assert builder_id is not None
                if not self._has_build(self._queue(queues, builder_id), task.unit_type):
                    if task.point is not None:
                        self._block_site(task.point, tick)
                    task.point, task.builder_id = None, None
                    if self.siting_revision >= 13:
                        task.structure_id = None
                        task.no_site_since = None
                    task.status = "failed" if task.attempts >= self.config["max_build_attempts"] else "pending"
                    task.last_error = "missing_build_order"
                    task.updated_tick = tick
                    assigned_builders.discard(builder_id)
                    notes.append(f"{task.task_id}: missing build order; retry another site")
            elif task.status == "pending":
                available = [unit for unit in builders.values() if unit["id"] not in assigned_builders]
                if not available:
                    # No builder is free: this is builder starvation, not a
                    # missing site.  The no_available_site timer must not run
                    # while every builder is assigned -- in fix3 it failed
                    # 37 tasks after 9600 ticks of *other* builders' work
                    # even though a site existed.  The task simply waits for
                    # a builder; zoned tasks are additionally bounded by
                    # plan replacement (the engine cancels them) and
                    # unzoned ones by the builder-capacity creation limit.
                    continue
                if self.siting_revision >= 4 and task.role == "shipyard":
                    # Shipyards go to the commander first. The commander wades
                    # deeper than a constructor (ARMCOM MaxWaterDepth 35 vs
                    # ARMCK 25) and raised every completed yard in the recorded
                    # runs, while constructors failed each water-channel attempt
                    # (Ice Scream build-004: ARMCK circling the channel while the
                    # commander stood at the site). The commander is still the
                    # last resort for every other role and stays near base.
                    available.sort(key=lambda unit: (
                        0 if str(unit.get("type", "")).upper() == self.commander_type else 1,
                        unit["id"]))
                else:
                    # Dedicated constructors take construction work first; the commander is
                    # the last resort, so it stays near base instead of marching across the
                    # map to a far deposit.
                    available.sort(key=lambda unit: (
                        1 if str(unit.get("type", "")).upper() == self.commander_type else 0,
                        unit["id"]))
                chosen = None
                for candidate in available:
                    point = task.point
                    if point is None:
                        point = self._choose_point(task, candidate, own, enemies)
                    elif (self.base is not None
                            and self._distance(self.base, point) > self.config["commander_build_range"] ** 2
                            and ((task.role == "metal"
                                  and str(candidate.get("type", "")).upper() == self.commander_type)
                                 or self._home_only_constructor(candidate))):
                        point = None  # a stale far site this builder must not travel to
                    if point is not None:
                        chosen = (candidate, point)
                        break
                if chosen is None:
                    # Only a range-limited commander was free. Keep the task queued while
                    # metal remains for a constructor to claim; otherwise it has no site.
                    home_only = (self.base is not None and self.siting_revision >= 10 and any(
                        str(unit.get("type", "")).upper() == self.builder_type for unit in available))
                    if task.role == "metal" and self._has_unclaimed_metal(task, own, home_only):
                        continue
                    if self._site_wait_active(task, tick, notes):
                        continue
                    task.status = "failed"
                    task.last_error = "no_available_site"
                    notes.append(f"{task.task_id}: no available construction site")
                    continue
                builder, point = chosen
                task.point = point
                action = self._issue_build(task, builder["id"], tick)
                if action is not None:
                    actions.append(action)
                    assigned_builders.add(builder["id"])

        actions.extend(self._factory_orders(own, queues))
        actions.extend(self._shipyard_orders(own, queues))
        actions.extend(self._naval_orders(own, enemies, queues, used))
        radar = observation.get("radar_contacts") or []
        damage_only = self._damage_only_active(tick, own, enemies)
        if self.allow_risky_actions and not damage_only:
            army_enemies = enemies
            if self.siting_revision >= 13 and self._reactive_defense_enabled():
                army_enemies = [unit for unit in enemies if self._enemy_is_potential_threat(unit)]
            actions.extend(self._scout_and_army(own, army_enemies, radar, queues, used))
        self._idle_builder_work(own, builders, assigned_builders, queues, actions)
        self._note_production_stall(tick, own, enemies, notes)
        self._prev_health = {int(unit["id"]): int(unit["health"]) for unit in own
                             if "id" in unit and type(unit.get("health")) in (int, float)}
        return Decision(actions, notes, [task.view() for task in self.tasks.values()])

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for task in self.tasks.values():
            counts[task.status] = counts.get(task.status, 0) + 1
        return {"version": self.config["version"], "last_tick": self.last_tick,
                "tasks": counts, "blocked_sites": len(self.blocked_points),
                "production_rejections": len(self.rejected_production)}

    def site_facts(self, limit: int = 256) -> dict[str, Any]:
        """Read-only view of the executor's siting state for the v2 layer.

        B.2 (zone availability and explicit unavailable-zone reporting): the
        v2 engine maps these points to zones and tells the planner where the
        executor can actually place.  The method changes nothing: no state is
        mutated, no order is issued, no journal field is added -- v1 behaviour
        and replays are untouched.  Points are bounded (``limit`` per
        category, sorted for determinism).
        """
        return {
            "blocked_points": [list(point) for point in sorted(self.blocked_points)[:limit]],
            "hazard_points": [list(point) for point in sorted(self._site_hazards)[:limit]],
            "enemy_holds": [list(point) for point in sorted(self._enemy_holds)[:limit]],
            "metal_sites": [list(point) for point in sorted(self.metal)[:limit]],
        }

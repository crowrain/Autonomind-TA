"""Conservative player-view projection of OA's diagnostic data.

Unknown fields and events are deliberately excluded. This is a starting
policy, not a proof that every engine/version combination is free of leaks.
"""

from __future__ import annotations

from typing import Any


class VisibilityError(ValueError):
    """The observation cannot safely be projected to a player view."""


def fields(source: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {name: source[name] for name in names if name in source}


def visible_cells(grid: dict[str, Any], player: int) -> set[int]:
    """Decode the local player's sight grid, rejecting ambiguous data."""
    if grid.get("player") != player or grid.get("layer") != "sight":
        raise VisibilityError("Sight grid belongs to another player or layer")
    width, height, cell = grid.get("w"), grid.get("h"), grid.get("cell")
    if any(type(x) is not int or x <= 0 for x in (width, height, cell)):
        raise VisibilityError("Invalid sight grid dimensions")
    if width * height > 16_000_000:
        raise VisibilityError("Sight grid is too large")
    rle = grid.get("rle")
    if not isinstance(rle, list):
        raise VisibilityError("Missing sight grid runs")
    cells: set[int] = set()
    offset = 0
    for run in rle:
        if (not isinstance(run, list) or len(run) != 2 or
                type(run[0]) is not int or run[0] <= 0 or
                type(run[1]) is not int or run[1] not in (0, 1)):
            raise VisibilityError("Invalid sight grid run")
        end = offset + run[0]
        if end > width * height:
            raise VisibilityError("Sight grid run exceeds dimensions")
        if run[1] == 1:
            cells.update(range(offset, end))
        offset = end
    if offset != width * height:
        raise VisibilityError("Incomplete sight grid")
    return cells


def player_observation(status: dict[str, Any], units: dict[str, Any],
                       sight: dict[str, Any], radar: dict[str, Any]) -> dict[str, Any]:
    tick = status.get("tick")
    player = status.get("local_player")
    if type(tick) is not int or type(player) is not int:
        raise VisibilityError("Missing local player or tick")
    if any(part.get("tick") != tick for part in (units, sight, radar)):
        raise VisibilityError("Observation components have different ticks")
    if radar.get("player") != player:
        raise VisibilityError("Radar belongs to another player")
    players = status.get("players")
    if not isinstance(players, list):
        raise VisibilityError("Missing players")
    own = [p for p in players if isinstance(p, dict) and p.get("slot") == player and p.get("local") is True]
    if len(own) != 1:
        raise VisibilityError("Cannot identify local player")
    visible = visible_cells(sight, player)
    width, height, cell = sight["w"], sight["h"], sight["cell"]
    projected_units = []
    if not isinstance(units.get("units"), list):
        raise VisibilityError("Missing units")
    for unit in units["units"]:
        if not isinstance(unit, dict) or type(unit.get("owner")) is not int:
            raise VisibilityError("Invalid unit")
        if unit["owner"] != player:
            pos = unit.get("position")
            if (unit.get("shown") is not True or not isinstance(pos, list) or len(pos) != 3
                    or type(pos[0]) is not int or type(pos[2]) is not int):
                continue
            x, z = pos[0] // cell, pos[2] // cell
            if not (0 <= x < width and 0 <= z < height and z * width + x in visible):
                continue
        names = ("id", "type", "name", "side", "owner", "position", "health", "build")
        if unit["owner"] == player:
            names += ("order",)
        projected_units.append(fields(unit, names))
    contacts = radar.get("contacts")
    if not isinstance(contacts, list):
        raise VisibilityError("Missing radar contacts")
    projected_contacts = [fields(contact, ("x", "y", "z", "radar", "sonar"))
                          for contact in contacts if isinstance(contact, dict)]
    economy = own[0].get("economy")
    if not isinstance(economy, dict):
        raise VisibilityError("Missing local economy")
    resources = {}
    for name in ("metal", "energy"):
        if not isinstance(economy.get(name), dict):
            raise VisibilityError(f"Missing local {name}")
        resources[name] = fields(economy[name], ("amount", "storage", "income", "expense"))
    return {
        "tick": tick, "player": player,
        "game": fields(status, ("in_match", "paused", "speed", "unit_limit", "game_over", "outcome")),
        "economy": resources, "units": projected_units, "radar_contacts": projected_contacts,
        "sight": fields(sight, ("layer", "player", "cell", "w", "h", "rle")),
    }


def player_events(events: list[dict[str, Any]], player: int) -> list[dict[str, Any]]:
    allowed = {"order_done", "unit_idle", "unit_created", "unit_destroyed", "unit_damaged", "build_done"}
    # OA sequence gaps could reveal hidden events; use the journal's own sequence.
    return [fields(event, ("tick", "event", "unit", "owner", "order"))
            for event in events if isinstance(event, dict)
            and event.get("event") in allowed and event.get("owner") == player]


#: Note kinds that carry OA's spoken or chat text. They explain order outcomes
#: (OA speaks build-site refusals aloud: "Target area was blocked", "I can't
#: reach the construction site") and carry no owner, so player_events drops them.
SPEECH_KINDS = frozenset({"announce", "said"})


def speech_events(events: list[Any]) -> list[dict[str, Any]]:
    """Keep the spoken/chat notes of OA's event buffer for diagnostics.

    A note is {event, tick, frame, text}; only tick, event and text are kept.
    """
    return [fields(event, ("tick", "event", "text"))
            for event in events if isinstance(event, dict)
            and event.get("event") in SPEECH_KINDS]


#: Diagnostic note kinds: OA's own status lines (a per-tick simulation error
#: is posted to the match log and kept as a note), console/ticker/alert and
#: session/page notes. They carry no owner, so player_events drops them; the
#: baseline client journals them separately to explain engine-side conditions
#: (short clock steps, paused holds) the player view cannot show.
DIAGNOSTIC_KINDS = frozenset({"console", "ticker", "alert", "session", "page"})


def diagnostic_events(events: list[Any]) -> list[dict[str, Any]]:
    """Keep OA's diagnostic notes (tick, kind, text) for the journal.

    A note is {event, tick, frame, text}; only tick, event and text are kept.
    """
    return [fields(event, ("tick", "event", "text"))
            for event in events if isinstance(event, dict)
            and event.get("event") in DIAGNOSTIC_KINDS]

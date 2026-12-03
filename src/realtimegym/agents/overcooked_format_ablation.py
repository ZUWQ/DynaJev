"""Overcooked semantics for the shared token-simulated format experiment."""

from __future__ import annotations

import re
from typing import Any, Optional

from .format_ablation import SnakeFormatAgent


HANDOFF_SCHEMA = """FAST_HANDOFF
SAFE: U->(x,y)[result]; I->(x,y)[result]; S->(x,y)[stay]; ...
TARGET: (x,y), task=short next kitchen task
ROUTE: comma-separated actions
RISKS: one short warning or none
END_FAST_HANDOFF
"""

OVERCOOKED_RULES = """Control player 0 (Alice); player 1 (Bob) is a script teammate.
Use U,D,L,R,I,S. U addresses y+1, D y-1, L x-1, R x+1.
A direction can change orientation even when movement is blocked. I interacts
with the adjacent tile in the current orientation; S waits. For SAFE, coordinates
mean the addressed tile for movement or interaction, and the current position
for S, NOT a guaranteed resulting player position. Both players act together;
teammate motion may block a move, so preserve uncertainty about joint movement.
Check held objects, facing, station type, pot ingredients and cooking readiness.
A blocked move may be a useful turn before I. Planned cooking waits are valid.
Do not confuse plate pickup or soup pickup rewards with a scored soup delivery.
TARGET is a station in the current layout (O,T,D,P,S,X) plus the next task;
use uncertain if no supported target exists. ROUTE has at most five action
letters separated by commas, or uncertain. Do not invent teammate actions,
unseen future events, ingredient expiry, or a different game's objects.
"""

PROMPT_HANDOFF_INSTRUCTION = (
    "## Mandatory early communication format\n"
    "Begin immediately with this compact block before any preamble or reasoning:\n"
    + HANDOFF_SCHEMA + OVERCOOKED_RULES
    + "List only actions supported by the current state, or SAFE: uncertain.\n"
    "After END_FAST_HANDOFF continue deeper reasoning and obey the original "
    "final-answer format.\n\n"
)

JEV_FORMATTER_SYSTEM_PROMPT = (
    "Convert the visible Overcooked plan into a compact decision handoff. "
    "The supplied current state is the factual source; recheck the visible plan "
    "against it. Do not explain your work. Begin immediately with:\n"
    + HANDOFF_SCHEMA + OVERCOOKED_RULES
    + "Read players and objects from state.state, stations from state.layout, "
    "and recipes from state.all_orders. No precomputed action results are supplied. "
    "Infer supported actions and interaction results from these facts; use uncertain "
    "when unsupported. Emit END_FAST_HANDOFF within the token budget.\n"
)

FORMATTER_SYSTEM_PROMPT = (
    "Convert the visible Overcooked plan into a compact handoff using the state "
    "and action_context as factual sources. Begin immediately with:\n"
    + HANDOFF_SCHEMA + OVERCOOKED_RULES
    + "Copy every action in action_context.selectable_actions and its exact result. "
    "Copy its target coordinate; S uses player 0's current position. "
    "Use the visible plan for strategic guidance. Emit END_FAST_HANDOFF "
    "within the token budget.\n"
)


class OvercookedFormatAgent(SnakeFormatAgent):
    """Reuse planning/budget scheduling with six Overcooked actions."""

    GAME = "overcooked"
    EARLY_HANDOFF_INSTRUCTION = PROMPT_HANDOFF_INSTRUCTION
    JEV_FORMATTER_PROMPT = JEV_FORMATTER_SYSTEM_PROMPT
    QWEN_FORMATTER_PROMPT = FORMATTER_SYSTEM_PROMPT

    @staticmethod
    def _handoff_fields(text: str) -> tuple[Optional[int], dict[str, str], bool]:
        marker = re.search(r"\bFAST_HANDOFF\b", text)
        if marker is None:
            return None, {}, False
        body = text[marker.end():]
        boundary = re.search(
            r"\b(?:END_FAST_HANDOFF|FAST_HANDOFF)\b"
            r"|^## Original visible slow-plan prefix[ \t]*$", body, re.M,
        )
        closed = boundary is not None and boundary[0] == "END_FAST_HANDOFF"
        if boundary is not None:
            body = body[:boundary.start()]
        fields: dict[str, str] = {}
        for name, value in re.findall(
            r"^[ \t]*(SAFE|TARGET|ROUTE|RISKS)[ \t]*:[ \t]*([^\r\n]*)", body, re.I | re.M,
        ):
            name = name.upper()
            fields[name] = "" if name in fields else value.strip()
        return marker.start(), fields, closed

    @staticmethod
    def _format_metrics(text: str) -> dict[str, Any]:
        marker, fields, closed = OvercookedFormatAgent._handoff_fields(text)
        return {
            "fast_handoff_present": marker is not None,
            "fast_handoff_at_start": marker is not None and marker < 24,
            "safe_field_present": "SAFE" in fields,
            "route_field_present": "ROUTE" in fields,
            "complete_handoff": closed and all(fields.get(key) for key in ("SAFE", "TARGET", "ROUTE", "RISKS")),
            "handoff_char_offset": marker,
        }

    @staticmethod
    def _grounding_metrics(
        text: str, state: dict[str, Any], action_context: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        """Audit addressed coordinates; joint-action outcomes need a reference."""
        _, fields, _ = OvercookedFormatAgent._handoff_fields(text)
        player = state["state"]["players"][0]
        x, y = player["position"]
        dx, dy = player["orientation"]
        targets = {"U": (x, y + 1), "D": (x, y - 1), "L": (x - 1, y),
                   "R": (x + 1, y), "I": (x + dx, y + dy), "S": (x, y)}
        safe = fields.get("SAFE", "")
        parts = safe.split(";") if safe and safe.lower() != "uncertain" else []
        matches = [re.fullmatch(
            r"\s*([A-Z])\s*->\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*\[([^\]]+)\]\s*",
            part, re.I,
        ) for part in parts]
        entries = [match.groups() for match in matches if match is not None]
        actions = [action.upper() for action, *_ in entries]
        count = len(parts)
        all_parsed = bool(parts) and len(entries) == count
        valid_actions = all_parsed and len(actions) == len(set(actions)) and all(a in targets for a in actions)
        correct_coordinates = sum(
            targets.get(action.upper()) == (int(tx), int(ty)) for action, tx, ty, _ in entries
        )
        target = re.fullmatch(
            r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)(?:\s*,\s*task=.+)?", fields.get("TARGET", ""),
        )
        coordinate = [int(target[1]), int(target[2])] if target else None
        stations = {tuple(pos) for tile, positions in state["layout"].items()
                    if tile in {"O", "T", "D", "P", "S", "X"} for pos in positions}
        route = fields.get("ROUTE", "")
        route_actions = [a.strip().upper() for a in route.split(",")] if route else []
        metrics = {
            "safe_entry_count": count,
            "handoff_actions_valid": valid_actions,
            "safe_coordinate_accuracy": correct_coordinates / count if count else None,
            "safe_coordinates_accurate": all_parsed and correct_coordinates == count,
            "safe_action_precision": None, "safe_result_accuracy": None,
            "safe_actions_exact": None, "safe_results_accurate": None,
            "target_coordinate": coordinate,
            "target_is_station": coordinate is not None and tuple(coordinate) in stations,
            "route_actions_valid": bool(route_actions) and len(route_actions) <= 5 and all(a in targets for a in route_actions),
            "grounded_handoff": None,
        }
        if action_context is not None:
            reference = action_context.get("actions", {})
            selectable = set(action_context.get("selectable_actions", []))
            correct_results = sum(action.upper() in reference and result == reference[action.upper()].get("result")
                                  for action, _, _, result in entries)
            metrics.update({
                "safe_action_precision": sum(a in selectable for a in actions) / count if count else None,
                "safe_result_accuracy": correct_results / count if count else None,
                "safe_actions_exact": valid_actions and set(actions) == selectable,
                "safe_results_accurate": all_parsed and correct_results == count,
            })
            metrics["grounded_handoff"] = bool(
                OvercookedFormatAgent._format_metrics(text)["complete_handoff"]
                and metrics["safe_actions_exact"] and metrics["safe_coordinates_accurate"]
                and metrics["safe_results_accurate"] and metrics["target_is_station"]
                and (metrics["route_actions_valid"] or route.lower() == "uncertain")
            )
        return metrics

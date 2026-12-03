"""Freeway adapter for the shared token-simulated format experiment."""

from __future__ import annotations

import re
from typing import Any, Optional

from .format_ablation import SnakeFormatAgent


PROMPT_HANDOFF_INSTRUCTION = """## Mandatory early communication format
Your generated text, including the reasoning stream, MUST begin immediately
with FAST_HANDOFF and this compact block before any preamble:
FAST_HANDOFF
SAFE: U->(0,y)[result]; D->(0,y)[result]; S->(0,y)[result]
TARGET: (0,9)
ROUTE: comma-separated actions
RISKS: one short warning or none
END_FAST_HANDOFF
List only actions supported as safe by the current Freeway state, or write
SAFE: uncertain. U increases the player lane by one, D decreases it, and S
stays; clip the lane to 0..9. Check cars at the next turn after player movement.
The goal is (0,9). Use only U, D, and S in a route of at most five actions, or
write uncertain. After END_FAST_HANDOFF continue deeper reasoning and obey
the original final-answer format. Do not introduce unrelated game objects.

"""

JEV_FORMATTER_SYSTEM_PROMPT = """Convert the supplied visible Freeway plan
into a compact decision handoff. The current state is the factual source;
use visible_slow_plan as strategic guidance and recheck it against that state.
Do not explain your work. Begin immediately with FAST_HANDOFF and use:
FAST_HANDOFF
SAFE: U->(0,y)[move]; S->(0,y)[stay]; ...
TARGET: (0,9)
ROUTE: comma-separated actions
RISKS: one short warning or none
END_FAST_HANDOFF
state.player_states is the player's current y, from 0 to 8; the goal is y=9.
U moves to min(9,y+1), D to max(0,y-1), S stays at y. state.car_states entries
are [lane,head,direction,speed,length]. A left-moving car occupies
[head,head+length]; a right-moving car occupies [head-length,head]. Advance
cars to the next turn before testing whether x=0 is occupied in the target
lane. Reaching y=9 ends the game before car updates. A collision returns the
player to y=0. Treat vehicle wraparound and uncertain timing cautiously.
For SAFE, list only supported collision-free actions with their target
coordinates and result (move, stay, or boundary_noop); use uncertain when
there is insufficient evidence. No precomputed action results are supplied.
TARGET is always (0,9). Derive ROUTE from the visible plan, at most five
letters from U,D,S separated by commas; use uncertain if unsupported.
RISKS has at most three words. Emit END_FAST_HANDOFF within the token budget.
"""

FORMATTER_SYSTEM_PROMPT = """Convert the supplied visible Freeway plan into
a compact handoff, using the state and action_context as factual sources.
Begin immediately with FAST_HANDOFF and emit:
FAST_HANDOFF
SAFE: U->(0,y)[result]; ...
TARGET: (0,9)
ROUTE: comma-separated actions
RISKS: one short warning or none
END_FAST_HANDOFF
Copy every action in action_context.selectable_actions, using
action_context.actions[action].target_progress for y and its exact result.
The goal is (0,9). ROUTE uses at most five U,D,S actions supported by the
visible plan, or uncertain. Do not explain your work or invent missing facts.
"""


class FreewayFormatAgent(SnakeFormatAgent):
    """Share the Snake experiment's scheduler with Freeway-specific semantics."""

    GAME = "freeway"
    EARLY_HANDOFF_INSTRUCTION = PROMPT_HANDOFF_INSTRUCTION
    JEV_FORMATTER_PROMPT = JEV_FORMATTER_SYSTEM_PROMPT
    QWEN_FORMATTER_PROMPT = FORMATTER_SYSTEM_PROMPT

    @staticmethod
    def _handoff_fields(text: str) -> tuple[Optional[int], dict[str, str], bool]:
        """Read one block; never fill its gaps from appended planner text."""
        marker = re.search(r"\bFAST_HANDOFF\b", text)
        if marker is None:
            return None, {}, False
        body = text[marker.end():]
        boundary = re.search(
            r"\b(?:END_FAST_HANDOFF|FAST_HANDOFF)\b"
            r"|^## Original visible slow-plan prefix[ \t]*$",
            body, re.M,
        )
        closed = boundary is not None and boundary[0] == "END_FAST_HANDOFF"
        if boundary is not None:
            body = body[:boundary.start()]
        fields: dict[str, str] = {}
        for name, value in re.findall(
            r"^[ \t]*(SAFE|TARGET|ROUTE|RISKS)[ \t]*:[ \t]*([^\r\n]*)",
            body, re.I | re.M,
        ):
            name = name.upper()
            # Duplicate fields are ambiguous, even if one copy is valid.
            fields[name] = "" if name in fields else value.strip()
        return marker.start(), fields, closed

    @staticmethod
    def _format_metrics(text: str) -> dict[str, Any]:
        marker, fields, closed = FreewayFormatAgent._handoff_fields(text)
        return {
            "fast_handoff_present": marker is not None,
            "fast_handoff_at_start": marker is not None and marker < 24,
            "safe_field_present": "SAFE" in fields,
            "route_field_present": "ROUTE" in fields,
            "complete_handoff": closed and all(
                fields.get(name) for name in ("SAFE", "TARGET", "ROUTE", "RISKS")
            ),
            "handoff_char_offset": marker,
        }

    @staticmethod
    def _grounding_metrics(
        text: str,
        state: dict[str, Any],
        action_context: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        """Check coordinates/goal; safety is unassessed without a reference."""
        _, fields, _ = FreewayFormatAgent._handoff_fields(text)
        safe = fields.get("SAFE", "")
        parts = safe.split(";") if safe and safe.lower() != "uncertain" else []
        parsed = [re.fullmatch(
            r"\s*([A-Z])\s*->\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)"
            r"\s*\[([^\]]+)\]\s*", part, re.I,
        ) for part in parts]
        entries = [match.groups() for match in parsed if match is not None]
        entry_count = len(parts)
        all_parsed = bool(parts) and len(entries) == entry_count
        y = int(state["player_states"])
        targets = {"U": min(9, y + 1), "D": max(0, y - 1), "S": y}
        actions = [action.upper() for action, *_ in entries]
        valid_actions = all_parsed and len(actions) == len(set(actions)) and all(
            action in targets for action in actions
        )
        correct_coordinates = sum(
            action.upper() in targets and int(x) == 0 and int(next_y) == targets[action.upper()]
            for action, x, next_y, _ in entries
        )
        target = re.fullmatch(
            r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", fields.get("TARGET", ""),
        )
        target_coordinate = [int(target[1]), int(target[2])] if target else None
        route = fields.get("ROUTE", "")
        route_actions = [part.strip().upper() for part in route.split(",")] if route else []
        metrics = {
            "safe_entry_count": entry_count,
            "handoff_actions_valid": valid_actions,
            "safe_coordinate_accuracy": correct_coordinates / entry_count if entry_count else None,
            "safe_coordinates_accurate": all_parsed and correct_coordinates == entry_count,
            "safe_action_precision": None,
            "safe_result_accuracy": None,
            "safe_actions_exact": None,
            "safe_results_accurate": None,
            "target_coordinate": target_coordinate,
            "target_is_goal": target_coordinate == [0, 9],
            "route_actions_valid": bool(route_actions) and len(route_actions) <= 5 and all(
                action in targets for action in route_actions
            ),
            "grounded_handoff": None,
        }
        if action_context is not None:
            reference = action_context.get("actions", {})
            selectable = set(action_context.get("selectable_actions", []))
            matches = sum(
                action.upper() in reference and result == reference[action.upper()].get("result")
                for action, _, _, result in entries
            )
            metrics.update({
                "safe_action_precision": sum(action in selectable for action in actions) / entry_count if entry_count else None,
                "safe_result_accuracy": matches / entry_count if entry_count else None,
                "safe_actions_exact": valid_actions and set(actions) == selectable,
                "safe_results_accurate": all_parsed and matches == entry_count,
            })
            metrics["grounded_handoff"] = bool(
                FreewayFormatAgent._format_metrics(text)["complete_handoff"]
                and metrics["safe_actions_exact"] and metrics["safe_coordinates_accurate"]
                and metrics["safe_results_accurate"] and metrics["target_is_goal"]
                and (metrics["route_actions_valid"] or route.lower() == "uncertain")
            )
        return metrics

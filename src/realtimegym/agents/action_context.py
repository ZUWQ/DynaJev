"""Policy-neutral action grounding and short-term memory for all agents."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from copy import deepcopy
from typing import Any, Optional


_DIRECTIONS = {
    "U": (0, 1),
    "D": (0, -1),
    "L": (-1, 0),
    "R": (1, 0),
}
_OPPOSITE = {"U": "D", "D": "U", "L": "R", "R": "L"}


class ActionContextBuilder:
    """Build the exact same memory and action affordances for every policy.

    The builder contains deterministic game mechanics only. It does not choose
    a strategy, target, or action. Qwen and Jev consume the same returned dict.
    """

    VERSION = "action-context-v1"

    def __init__(self, game: str, max_history: int = 5) -> None:
        if game not in {"freeway", "snake", "overcooked"}:
            raise ValueError(f"Unsupported action-context game {game!r}")
        if max_history <= 0:
            raise ValueError("max_history must be positive")
        self.game = game
        self.max_history = max_history
        self.history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self.state_visits: Counter[str] = Counter()
        self.state_action_visits: Counter[tuple[str, str]] = Counter()
        self.last_reward: Optional[float] = None
        self.last_context: Optional[dict[str, Any]] = None
        self.last_state_signature: Optional[str] = None

    def build(self, observation: dict[str, Any]) -> dict[str, Any]:
        state = observation["state"]
        signature = self._state_signature(state)
        self.state_visits[signature] += 1
        actions = getattr(self, f"_{self.game}_actions")(state)
        selectable = [
            action
            for action, detail in actions.items()
            if detail.get("selectable", False)
        ]
        if not selectable:
            # Never leave a policy without a defined output. This fallback is
            # visible to both policies and retained in the audit context.
            selectable = list(actions)
            for detail in actions.values():
                detail["selectable"] = True
                detail["forced_fallback"] = True

        recent_actions = [item["action"] for item in self.history]
        streak = 0
        if recent_actions:
            final_action = recent_actions[-1]
            for action in reversed(recent_actions):
                if action != final_action:
                    break
                streak += 1
        context = {
            "version": self.VERSION,
            "game": self.game,
            "game_turn": observation["game_turn"],
            "memory": {
                "recent_transitions": list(self.history),
                "current_state_visit_count": self.state_visits[signature],
                "repeated_state": self.state_visits[signature] > 1,
                "recent_action_streak": streak,
                "recent_reset_count": sum(
                    bool(item["reset"]) for item in self.history
                ),
            },
            "selectable_actions": selectable,
            "actions": actions,
        }
        self.last_context = context
        self.last_state_signature = signature
        return deepcopy(context)

    def record_transition(
        self,
        observation: dict[str, Any],
        action: str,
        reward: float,
        reset: bool,
    ) -> None:
        signature = self.last_state_signature or self._state_signature(
            observation["state"]
        )
        self.state_action_visits[(signature, action)] += 1
        predicted = None
        if self.last_context is not None:
            predicted = self.last_context["actions"].get(action)
        reward_value = float(reward)
        reward_delta = (
            None if self.last_reward is None else reward_value - self.last_reward
        )
        self.history.append(
            {
                "turn": observation["game_turn"],
                "action": action,
                "reward": reward_value,
                "reward_delta": reward_delta,
                "reset": bool(reset),
                "same_state_action_count": self.state_action_visits[
                    (signature, action)
                ],
                "predicted_result": (
                    predicted.get("result")
                    if isinstance(predicted, dict)
                    else None
                ),
            }
        )
        self.last_reward = reward_value

    @staticmethod
    def prompt_suffix(context: dict[str, Any]) -> str:
        return (
            "\n\n## Shared Action Context\n"
            "The following context is computed deterministically from the game "
            "state and is identical for every reactive policy in this comparison. "
            "Choose exactly one character from selectable_actions. Do not choose "
            "an action marked selectable=false.\n"
            + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        )

    @staticmethod
    def digest(context: dict[str, Any]) -> str:
        """Stable identifier used to audit cross-policy context equality."""
        encoded = json.dumps(
            context,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def enforce_action(
        action: str, context: dict[str, Any], default_action: str
    ) -> tuple[str, Optional[str]]:
        selectable = context["selectable_actions"]
        if action in selectable:
            return action, None
        if default_action in selectable:
            return default_action, "shared_context_rejected_action"
        return selectable[0], "shared_context_rejected_action"

    def _state_signature(self, state: dict[str, Any]) -> str:
        canonical = deepcopy(state)
        canonical.pop("game_turn", None)
        if self.game == "overcooked":
            canonical.pop("history", None)
            nested = canonical.get("state")
            if isinstance(nested, dict):
                nested.pop("timestep", None)
        encoded = json.dumps(
            canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    @staticmethod
    def _freeway_car_hits_center_next(car: Any) -> bool:  # noqa: ANN401
        _, head, direction, speed, length = car
        if head is None or direction not in {"left", "right"}:
            return False
        if head < -48:
            next_head = 48
        elif head > 48:
            next_head = -48
        else:
            next_head = head - speed if direction == "left" else head + speed
        next_tail = (
            next_head + length if direction == "left" else next_head - length
        )
        return min(next_head, next_tail) <= 0 <= max(next_head, next_tail)

    def _freeway_actions(self, state: dict[str, Any]) -> dict[str, Any]:
        current = int(state["player_states"])
        definitions = {
            "U": (min(9, current + 1), "move_up"),
            "D": (max(0, current - 1), "move_down"),
            "S": (current, "stay"),
        }
        actions = {}
        for action, (target, name) in definitions.items():
            lane_cars = [
                list(car)
                for car in state["car_states"]
                if car[0] == target and car[1] is not None
            ]
            collision = target not in {0, 9} and any(
                self._freeway_car_hits_center_next(car) for car in lane_cars
            )
            boundary_noop = action != "S" and target == current
            result = (
                "immediate_collision"
                if collision
                else "boundary_noop"
                if boundary_noop
                else "stay"
                if action == "S"
                else "move"
            )
            actions[action] = {
                "name": name,
                "target_progress": target,
                "progress_delta": target - current,
                "cars_in_target_lane": lane_cars,
                "immediate_collision": collision,
                "result": result,
                "selectable": not collision and not boundary_noop,
            }
        return actions

    def _snake_actions(self, state: dict[str, Any]) -> dict[str, Any]:
        head = tuple(state["snake"][0])
        body = [tuple(cell) for cell in state["snake"]]
        tail = body[-1]
        foods = {
            (int(x), int(y)): {"lifespan": int(life), "value": int(value)}
            for x, y, life, value in state["foods"]
        }
        obstacles = {tuple(cell) for cell in state["internal_obstacles"]}
        size = int(state["size"])
        reverse = _OPPOSITE[state["snake_dir"]]
        actions = {}
        for action, (dx, dy) in _DIRECTIONS.items():
            target = (head[0] + dx, head[1] + dy)
            reason = None
            if action == reverse:
                reason = "immediate_reverse"
            elif target[0] in {0, size - 1} or target[1] in {0, size - 1}:
                reason = "border_collision"
            elif target in obstacles:
                reason = "obstacle_collision"
            elif target in body[1:-1]:
                reason = "body_collision"
            elif (
                target == tail
                and target in foods
                and foods[target]["value"] > 0
            ):
                reason = "growing_tail_collision"
            food = foods.get(target)
            actions[action] = {
                "name": {
                    "U": "move_up",
                    "D": "move_down",
                    "L": "move_left",
                    "R": "move_right",
                }[action],
                "target": list(target),
                "food": food,
                "fatal_reason": reason,
                "result": reason or ("eat_food" if food else "move"),
                "selectable": reason is None,
            }
        return actions

    @staticmethod
    def _tile_index(layout: dict[str, Any]) -> dict[tuple[int, int], str]:
        return {
            tuple(position): tile
            for tile, positions in layout.items()
            for position in positions
        }

    @staticmethod
    def _overcooked_interaction(
        *,
        target: tuple[int, int],
        tile: Optional[str],
        held_name: Optional[str],
        objects: dict[tuple[int, int], dict[str, Any]],
    ) -> str:
        target_object = objects.get(target)
        if tile in {"O", "T", "D"}:
            return "pick_up_from_dispenser" if held_name is None else "no_effect"
        if tile == "P":
            if held_name in {"onion", "tomato"}:
                if target_object is None:
                    return "add_ingredient_to_empty_pot"
                ingredients = target_object.get("_ingredients", [])
                if (
                    target_object.get("name") == "soup"
                    and len(ingredients) < 3
                    and not target_object.get("is_cooking")
                    and not target_object.get("is_ready")
                ):
                    return "add_ingredient_to_pot"
            if (
                held_name == "dish"
                and target_object is not None
                and target_object.get("is_ready")
            ):
                return "collect_ready_soup"
            return "no_effect"
        if tile == "S":
            return "deliver_soup" if held_name == "soup" else "no_effect"
        if tile == "X":
            if held_name is None and target_object is not None:
                return "pick_up_from_counter"
            if held_name is not None and target_object is None:
                return "place_on_counter"
            return "no_effect"
        return "no_effect"

    def _overcooked_actions(self, state: dict[str, Any]) -> dict[str, Any]:
        nested = state["state"]
        player = nested["players"][0]
        other = nested["players"][1]
        position = tuple(player["position"])
        orientation = tuple(player["orientation"])
        other_position = tuple(other["position"])
        held = player.get("held_object")
        held_name = held.get("name") if isinstance(held, dict) else None
        tiles = self._tile_index(state["layout"])
        objects = {
            tuple(obj["position"]): obj for obj in nested.get("objects", [])
        }
        actions = {}
        for action, direction in _DIRECTIONS.items():
            target = (position[0] + direction[0], position[1] + direction[1])
            can_move = tiles.get(target) == " " and target != other_position
            changes_orientation = orientation != direction
            result = (
                "move"
                if can_move
                else "turn_only"
                if changes_orientation
                else "no_effect"
            )
            actions[action] = {
                "name": {
                    "U": "move_up",
                    "D": "move_down",
                    "L": "move_left",
                    "R": "move_right",
                }[action],
                "target": list(target),
                "target_tile": tiles.get(target),
                "blocked_by_teammate": target == other_position,
                "result": result,
                "selectable": result != "no_effect",
            }
        interact_target = (
            position[0] + orientation[0], position[1] + orientation[1]
        )
        interact_result = self._overcooked_interaction(
            target=interact_target,
            tile=tiles.get(interact_target),
            held_name=held_name,
            objects=objects,
        )
        actions["I"] = {
            "name": "interact",
            "target": list(interact_target),
            "target_tile": tiles.get(interact_target),
            "held_object": held_name,
            "result": interact_result,
            "selectable": interact_result != "no_effect",
        }
        actions["S"] = {
            "name": "stay",
            "result": "stay",
            "selectable": True,
        }
        return actions

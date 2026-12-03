"""Qwen context mechanics and independent Jev prompt inputs."""

from copy import deepcopy

import pytest

import realtimegym
from realtimegym.agents.action_context import ActionContextBuilder
from realtimegym.agents.agile import AgileThinker
from realtimegym.agents.agile_jev import AgileJev
from realtimegym.agents.base import BaseAgent
from realtimegym.agents.jev import JevAgent, JevConfig, JevPolicy


class CapturingJevClient:
    def __init__(self, selected=None) -> None:
        self.config = JevConfig(
            api_key="test-secret", base_url="https://example.test/v1"
        )
        self.selected = selected
        self.last_request = None
        self.last_response = None

    def choose(self, *, state, instructions, criteria, question_id="action"):
        selected = self.selected or next(iter(criteria))
        self.last_request = {
            "state": state,
            "questions": {
                question_id: {
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }
        self.last_response = {
            "answers": {
                question_id: {
                    "type": "choice",
                    "choice": selected,
                    "confidence": 1.0,
                    "probabilities": {key: 1 / len(criteria) for key in criteria},
                }
            }
        }
        return selected


def test_freeway_collision_predictions_match_environment() -> None:
    env, _, _ = realtimegym.make("Freeway-v0", seed=0, render=False)
    observation, done = env.reset()
    builder = ActionContextBuilder("freeway")
    for _ in range(20):
        context = builder.build(observation)
        for action, detail in context["actions"].items():
            simulated = deepcopy(env)
            _, _, _, reset = simulated.step(action)
            assert reset is detail["immediate_collision"]
        previous = observation
        observation, done, reward, reset = env.step("S")
        builder.record_transition(previous, "S", reward, reset)
        if done:
            break


def test_snake_fatal_predictions_match_environment() -> None:
    env, _, _ = realtimegym.make("Snake-v0", seed=0, render=False)
    observation, _ = env.reset()
    context = ActionContextBuilder("snake").build(observation)
    for action, detail in context["actions"].items():
        if detail["fatal_reason"] == "immediate_reverse":
            continue
        simulated = deepcopy(env)
        reward_before = simulated.reward
        _, done, reward, _ = simulated.step(action)
        died = done and reward < reward_before
        assert died is (detail["fatal_reason"] is not None)
    assert context["actions"]["R"]["fatal_reason"] == "immediate_reverse"
    assert "R" not in context["selectable_actions"]


def test_overcooked_filters_a_repeated_blocked_move() -> None:
    env, _, _ = realtimegym.make("Overcooked-v0", seed=0, render=False)
    observation, _ = env.reset()
    builder = ActionContextBuilder("overcooked")
    first = builder.build(observation)
    assert first["actions"]["U"]["result"] == "turn_only"
    assert "U" in first["selectable_actions"]

    previous = observation
    observation, _, reward, reset = env.step("U")
    builder.record_transition(previous, "U", reward, reset)
    second = builder.build(observation)
    assert second["actions"]["U"]["result"] == "no_effect"
    assert "U" not in second["selectable_actions"]


def test_short_memory_marks_revisited_state() -> None:
    env, _, _ = realtimegym.make("Freeway-v0", seed=0, render=False)
    observation, _ = env.reset()
    builder = ActionContextBuilder("freeway")
    builder.build(observation)
    builder.record_transition(observation, "S", 99, False)
    context = builder.build(observation)
    assert context["memory"]["repeated_state"] is True
    assert context["memory"]["recent_action_streak"] == 1
    assert context["memory"]["recent_transitions"][0]["action"] == "S"


@pytest.mark.parametrize("game", ["freeway", "snake", "overcooked"])
def test_jev_policy_uses_only_the_supplied_prompt_and_full_action_set(game: str) -> None:
    env, _, _ = realtimegym.make(f"{game.capitalize()}-v0", seed=0, render=False)
    observation, _ = env.reset()
    prompts = __import__(f"realtimegym.prompts.{game}", fromlist=["unused"])
    prompt = prompts.state_to_description(
        observation["state"], mode="reactive"
    )
    client = CapturingJevClient()
    policy = JevPolicy(client, game)
    action = policy.decide(
        observation=observation,
        reactive_prompt=prompt,
    )

    request = client.last_request
    assert "action_context" not in policy.last_call
    assert request["state"] == {"game": game, "turn": observation["game_turn"]}
    assert (
        request["questions"]["action"]["instructions"]["reactive_prompt"]
        == prompt
    )
    choices = request["questions"]["action"]["criteria"]
    assert {option["action"] for option in choices.values()} == set(prompts.ALL_ACTIONS)
    assert all(set(option) == {"action", "meaning"} for option in choices.values())
    assert action in prompts.ALL_ACTIONS


def test_jev_does_not_apply_context_action_corrections(tmp_path) -> None:
    game = "freeway"
    prompts = __import__(f"realtimegym.prompts.{game}", fromlist=["unused"])
    env, _, _ = realtimegym.make("Freeway-v0", seed=0, render=False)
    observation, _ = env.reset()
    agent = JevAgent(
        prompts=prompts,
        file=str(tmp_path / "jev.csv"),
        game=game,
        model_config="unused.yaml",
        client=CapturingJevClient(selected="move_down"),
    )
    agent.observe(observation)
    agent.think()
    assert agent.last_action_context is None
    assert agent.act() == "D"
    assert agent.last_call["raw_action"] == "D"
    assert agent.last_call["action"] == "D"
    assert agent.last_reactive_fallback is None

    agent.client.selected = "move_up"
    agent.observe(observation)
    agent.think()
    assert agent.act() == "U"
    assert agent.last_reactive_fallback is None
    assert agent.last_call["reactive_fallback"] is None


def test_agile_jev_keeps_the_base_prompt_and_plan_without_qwen_context(
    monkeypatch, tmp_path
) -> None:
    def fake_config_model1(self, model_config, internal_budget):
        del model_config
        self.model1_config = {}
        self.model1 = "fake-reactive"
        self.internal_budget = internal_budget

    def fake_config_model2(self, model_config):
        del model_config
        self.model2_config = {}
        self.model2 = "fake-planner"

    monkeypatch.setattr(BaseAgent, "config_model1", fake_config_model1)
    monkeypatch.setattr(BaseAgent, "config_model2", fake_config_model2)

    game = "freeway"
    prompts = __import__(f"realtimegym.prompts.{game}", fromlist=["unused"])
    env, _, _ = realtimegym.make("Freeway-v0", seed=0, render=False)
    observation, _ = env.reset()
    client = CapturingJevClient()
    qwen = AgileThinker(
        prompts=prompts,
        file=str(tmp_path / "qwen.csv"),
        time_unit="seconds",
        model1_config="unused-reactive.yaml",
        model2_config="unused-planning.yaml",
        internal_budget=1,
        action_context_builder=ActionContextBuilder(game),
    )
    jev = AgileJev(
        prompts=prompts,
        file=str(tmp_path / "jev.csv"),
        time_unit="seconds",
        model2_config="unused-planning.yaml",
        jev_model_config="unused-jev.yaml",
        internal_budget=1,
        game=game,
        client=client,
    )
    planning_result = ("fixed slow-plan prefix", 17, 0)
    qwen.planning_inference = lambda messages, budget, turn: planning_result
    jev.planning_inference = lambda messages, budget, turn: planning_result
    captured = {}

    def fake_reactive(messages, budget):
        captured["prompt"] = messages[-1]["content"]
        captured["budget"] = budget
        return "\\boxed{S}", 1

    qwen.reactive_inference = fake_reactive
    qwen.observe(observation)
    jev.observe(observation)
    jev.last_reactive_fallback = "stale_fallback"
    qwen.think(timeout=4)
    jev.think(timeout=4)

    jev_prompt = client.last_request["questions"]["action"]["instructions"][
        "reactive_prompt"
    ]
    assert captured["prompt"] == (
        jev_prompt + ActionContextBuilder.prompt_suffix(qwen.last_action_context)
    )
    assert "fixed slow-plan prefix" in jev_prompt
    assert captured["budget"] == qwen.internal_budget == jev.internal_budget
    assert qwen.last_action_context is not None
    assert jev.last_action_context is None
    assert client.last_request["state"] == {"game": game, "turn": 0}
    assert jev.last_reactive_fallback is None

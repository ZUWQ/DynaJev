import json
import importlib.util
import csv
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
import httpx
from openai import APIConnectionError, OpenAI

import realtimegym
from realtimegym.agents.action_context import ActionContextBuilder
from realtimegym.agents.base import BaseAgent
from realtimegym.agents.format_ablation import (
    FORMAT_MODES,
    FORMATTER_SYSTEM_PROMPT,
    JEV_FORMATTER_SYSTEM_PROMPT,
    PROMPT_HANDOFF_INSTRUCTION,
    SnakeFormatAgent,
)
from realtimegym.agents.jev import JevConfig
from realtimegym.model_profiles import load_model_profile


DYNAMIC_VARIANTS = [
    ("dynamic", "replan_check_prompt"),
]


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(char) for char in text]

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)


class FakeJevClient:
    def __init__(self, selected="move_up", replan_flags=()):
        self.config = JevConfig(
            api_key="test-secret",
            base_url="https://example.test/v1",
        )
        self.selected = selected
        self.last_request = None
        self.last_response = None
        self.requests = []
        self.replan_flags = iter(replan_flags)

    def choose(self, *, state, instructions, criteria, question_id="action"):
        selected = next(self.replan_flags, "CONTINUE") if question_id == "replan" else self.selected
        assert selected in criteria
        self.last_request = {
            "state": state,
            "instructions": instructions,
            "criteria": criteria,
            "question_id": question_id,
        }
        self.requests.append(deepcopy(self.last_request))
        self.last_response = {
            "answers": {
                question_id: {
                    "type": "choice",
                    "choice": selected,
                    "confidence": 0.75,
                    "probabilities": {
                        key: 1 / len(criteria) for key in criteria
                    },
                }
            },
            "usage": {"input_tokens": 123},
        }
        return selected


def _patch_configs(monkeypatch):
    def fake_model1(self, path, internal_budget):
        del path
        self.model1 = "decision"
        self.model1_config = {"inference_parameters": {}}
        self.internal_budget = internal_budget

    def fake_model2(self, path):
        del path
        self.model2 = "planner"
        self.model2_config = {"inference_parameters": {}}
        self.tokenizer = CharTokenizer()

    def fake_formatter(self, path):
        del path
        self.formatter_model = "formatter"
        self.formatter_model_config = {"inference_parameters": {}}
        self.llm_formatter = object()

    monkeypatch.setattr(BaseAgent, "config_model1", fake_model1)
    monkeypatch.setattr(BaseAgent, "config_model2", fake_model2)
    monkeypatch.setattr(SnakeFormatAgent, "_config_formatter", fake_formatter)


def _agent(monkeypatch, tmp_path, mode):
    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    return SnakeFormatAgent(
        prompts=prompts,
        file=str(tmp_path / f"{mode}.csv"),
        mode=mode,
        planning_model_config="planning.yaml",
        decision_model_config="decision.yaml",
        formatter_model_config=(
            "formatter.yaml" if mode not in {"raw", "prompt_handoff"} else None
        ),
        total_output_budget=320,
        decision_budget=64,
        formatter_budget=64,
        decision_observation_tokens=12,
    )


def test_fixed_total_budget_allocation(monkeypatch, tmp_path) -> None:
    raw = _agent(monkeypatch, tmp_path, "raw")
    reformatted = _agent(monkeypatch, tmp_path, "fast_handoff")
    assert (raw.planner_budget, raw.formatter_budget, raw.decision_budget) == (
        256,
        0,
        64,
    )
    assert (
        reformatted.planner_budget
        + reformatted.formatter_budget
        + reformatted.decision_budget
        == 320
    )
    assert reformatted.planner_budget == 192


def test_prompt_handoff_instruction_is_prepended(monkeypatch, tmp_path) -> None:
    agent = _agent(monkeypatch, tmp_path, "prompt_handoff")
    prompt = agent._planning_prompt("ORIGINAL")
    assert prompt.startswith("## Mandatory early communication format")
    assert "FAST_HANDOFF" in prompt
    assert prompt.endswith("ORIGINAL")
    assert PROMPT_HANDOFF_INSTRUCTION in prompt


def test_custom_planning_instruction_is_opt_in_and_prepended(
    monkeypatch, tmp_path
) -> None:
    default = _agent(monkeypatch, tmp_path, "fast_handoff")
    assert default._planning_prompt("ORIGINAL") == "ORIGINAL"
    assert default.planning_prompt_label == "base"

    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    custom = SnakeFormatAgent(
        prompts=prompts,
        file=str(tmp_path / "custom-planning.csv"),
        mode="fast_handoff",
        planning_model_config="planning.yaml",
        decision_model_config="decision.yaml",
        formatter_model_config="formatter.yaml",
        total_output_budget=320,
        decision_budget=64,
        formatter_budget=64,
        decision_observation_tokens=256,
        planning_instruction="Verify the route before committing.",
        planning_prompt_label="prompt:test",
    )
    prompt = custom._planning_prompt("ORIGINAL")
    assert prompt.startswith("## Optimized planning-process instruction")
    assert "Verify the route before committing." in prompt
    assert prompt.endswith("## Base Snake planning task\nORIGINAL")
    assert custom.planning_prompt_label == "prompt:test"


def test_custom_planning_instruction_can_follow_current_state(
    monkeypatch, tmp_path
) -> None:
    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    custom = SnakeFormatAgent(
        prompts=prompts,
        file=str(tmp_path / "after-state.csv"),
        mode="fast_handoff",
        planning_model_config="planning.yaml",
        decision_model_config="decision.yaml",
        formatter_model_config="formatter.yaml",
        total_output_budget=320,
        decision_budget=64,
        formatter_budget=64,
        decision_observation_tokens=256,
        planning_instruction="Start by comparing legal first moves.",
        planning_instruction_position="after_state",
    )
    prompt = custom._planning_prompt("BASE WITH CURRENT STATE")
    assert prompt.startswith("BASE WITH CURRENT STATE")
    assert prompt.endswith("Start by comparing legal first moves.")
    assert prompt.index("BASE WITH CURRENT STATE") < prompt.index(
        "## Required planning-process instruction"
    )


def test_information_channels_and_common_observation_cap(
    monkeypatch, tmp_path
) -> None:
    raw = _agent(monkeypatch, tmp_path, "raw")
    handoff = _agent(monkeypatch, tmp_path, "fast_handoff")
    combined = _agent(monkeypatch, tmp_path, "fast_handoff_raw")
    assert raw._plan_information("RAW", "FORMATTED") == "RAW"
    assert handoff._plan_information("RAW", "FORMATTED") == "FORMATTED"
    assert combined._plan_information("RAW", "FORMATTED").startswith(
        "FORMATTED"
    )
    visible, token_num, truncated = raw._truncate_information("abcdefghijklmnop")
    assert visible == "abcdefghijkl"
    assert token_num == 12
    assert truncated is True


def test_custom_formatter_contract_is_opt_in_and_can_append_raw(
    monkeypatch, tmp_path
) -> None:
    default = _agent(monkeypatch, tmp_path, "fast_handoff")
    assert default.formatter_system_prompt == FORMATTER_SYSTEM_PROMPT
    assert default.append_raw_plan is False
    assert default._plan_information("RAW", "FORMATTED") == "FORMATTED"

    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    custom = SnakeFormatAgent(
        prompts=prompts,
        file=str(tmp_path / "custom.csv"),
        mode="fast_handoff",
        planning_model_config="planning.yaml",
        decision_model_config="decision.yaml",
        formatter_model_config="formatter.yaml",
        total_output_budget=320,
        decision_budget=64,
        formatter_budget=64,
        decision_observation_tokens=256,
        formatter_system_prompt="CUSTOM FORMAT CONTRACT",
        append_raw_plan=True,
        format_label="candidate:test",
    )
    assert custom.formatter_system_prompt == "CUSTOM FORMAT CONTRACT"
    assert custom.format_label == "candidate:test"
    assert custom._plan_information("RAW", "FORMATTED") == (
        "FORMATTED\n\n## Original visible slow-plan prefix\nRAW"
    )


def test_formatter_overrides_are_rejected_for_raw_mode(
    monkeypatch, tmp_path
) -> None:
    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    with pytest.raises(ValueError, match="only valid for reformat modes"):
        SnakeFormatAgent(
            prompts=prompts,
            file=str(tmp_path / "raw-custom.csv"),
            mode="raw",
            planning_model_config="planning.yaml",
            decision_model_config="decision.yaml",
            total_output_budget=320,
            decision_budget=64,
            formatter_budget=64,
            decision_observation_tokens=256,
            formatter_system_prompt="CUSTOM",
        )


def test_format_metrics_require_complete_handoff() -> None:
    complete = (
        "FAST_HANDOFF\nSAFE: U->(3,4)[move]\nTARGET: (4,4), 8\n"
        "ROUTE: U,R\nRISKS: none\nEND_FAST_HANDOFF"
    )
    assert SnakeFormatAgent._format_metrics(complete) == {
        "fast_handoff_present": True,
        "fast_handoff_at_start": True,
        "safe_field_present": True,
        "route_field_present": True,
        "complete_handoff": True,
        "handoff_char_offset": 0,
    }
    assert SnakeFormatAgent._format_metrics("<think>long narrative")[
        "complete_handoff"
    ] is False


def test_grounding_metrics_accept_exact_snake_facts() -> None:
    text = (
        "FAST_HANDOFF\nSAFE: U->(3,4)[move]; L->(2,3)[move]\n"
        "TARGET: (4,5), lifespan=10\nROUTE: U,L\nRISKS: none\n"
        "END_FAST_HANDOFF"
    )
    state = {
        "foods": [[4, 5, 10, 1], [2, 6, 7, 1]],
    }
    context = {
        "selectable_actions": ["U", "L"],
        "actions": {
            "U": {"target": [3, 4], "result": "move"},
            "L": {"target": [2, 3], "result": "move"},
        },
    }
    metrics = SnakeFormatAgent._grounding_metrics(text, state, context)
    assert metrics["safe_action_precision"] == 1.0
    assert metrics["safe_coordinate_accuracy"] == 1.0
    assert metrics["safe_result_accuracy"] == 1.0
    assert metrics["target_is_positive_food"] is True
    assert metrics["target_lifespan_accurate"] is True
    assert metrics["grounded_handoff"] is True


def test_hybrid_choice_handoff_is_complete_and_grounded() -> None:
    text = (
        "FAST_HANDOFF\nTARGET: (4,5), lifespan=10\n"
        "CHOICE: best=U;backup=L\nROUTE: U,L\n"
        "RISKS: uncertain->L\nEND_FAST_HANDOFF"
    )
    state = {"foods": [[4, 5, 10, 1]]}
    context = {
        "selectable_actions": ["U", "L"],
        "actions": {
            "U": {"target": [3, 4], "result": "move"},
            "L": {"target": [2, 3], "result": "move"},
        },
    }
    assert SnakeFormatAgent._format_metrics(text)["complete_handoff"] is True
    assert SnakeFormatAgent._grounding_metrics(text, state, context)[
        "grounded_handoff"
    ] is True


def test_grounding_metrics_reject_hallucinated_target_and_missing_results() -> None:
    text = (
        "FAST_HANDOFF\nSAFE: U->[3,4]; L->[2,3]\n"
        "TARGET: [3,3], 8\nROUTE: U,L\nRISKS: obstacle\nEND_FAST_HANDOFF"
    )
    state = {"foods": [[4, 5, 10, 1]]}
    context = {
        "selectable_actions": ["U", "L"],
        "actions": {
            "U": {"target": [3, 4], "result": "move"},
            "L": {"target": [2, 3], "result": "move"},
        },
    }
    metrics = SnakeFormatAgent._grounding_metrics(text, state, context)
    assert metrics["safe_actions_exact"] is True
    assert metrics["safe_coordinates_accurate"] is True
    assert metrics["safe_results_accurate"] is False
    assert metrics["target_is_positive_food"] is False
    assert metrics["grounded_handoff"] is False


def test_without_context_safe_metrics_are_unavailable_but_food_is_checked():
    text = (
        "FAST_HANDOFF\nSAFE: U->(3,4)[move]\n"
        "TARGET: (4,5), lifespan=10\nROUTE: U\nRISKS: none\nEND_FAST_HANDOFF"
    )
    metrics = SnakeFormatAgent._grounding_metrics(
        text, {"foods": [[4, 5, 10, 1]]}, None
    )
    for key in (
        "safe_action_precision", "safe_coordinate_accuracy", "safe_result_accuracy",
        "safe_actions_exact", "safe_coordinates_accurate", "safe_results_accurate",
        "grounded_handoff",
    ):
        assert metrics[key] is None
    assert metrics["target_is_positive_food"] is True
    assert metrics["target_lifespan_accurate"] is True


def test_jev_decision_receives_bounded_information_and_is_audited(
    monkeypatch, tmp_path
) -> None:
    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    client = FakeJevClient("move_up")
    trajectory = tmp_path / "jev-format.csv"
    agent = SnakeFormatAgent(
        prompts=prompts,
        file=str(trajectory),
        mode="raw",
        planning_model_config="planning.yaml",
        decision_model_config=None,
        total_output_budget=320,
        decision_budget=64,
        formatter_budget=64,
        decision_observation_tokens=256,
        decision_provider="jev",
        jev_client=client,
    )
    agent.llm2 = OpenAI(api_key="test", base_url="http://localhost:1/v1")
    agent._generate_capped = lambda *args, **kwargs: ("RAW SLOW PLAN", 13)
    env, _, _ = realtimegym.make("Snake-v2", seed=0, render=False)
    observation, _ = env.reset()
    agent.observe(observation)
    agent.think()

    reactive_prompt = client.last_request["instructions"]["reactive_prompt"]
    assert "## Planning information channel" in reactive_prompt
    assert "RAW SLOW PLAN" in reactive_prompt
    assert agent.act() == "U"
    assert agent.logs["model1_token_num"][-1] == 0
    assert agent.logs["actual_total_output_tokens"][-1] == 13
    assert agent.logs["jev_api_called"][-1] is True
    assert agent.logs["jev_confidence"][-1] == 0.75
    audit = (tmp_path / "jev-format.requests.jsonl").read_text()
    assert '"provider": "jev"' in audit
    assert '"format_mode": "raw"' in audit
    assert "test-secret" not in audit
    assert "Authorization" not in audit
    assert json.loads(agent.logs["jev_usage"][-1]) == {"input_tokens": 123}


def test_jev_decision_requires_config_or_injected_client(
    monkeypatch, tmp_path
) -> None:
    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    with pytest.raises(ValueError, match="Jev decision provider requires"):
        SnakeFormatAgent(
            prompts=prompts,
            file=str(tmp_path / "missing.csv"),
            mode="raw",
            planning_model_config="planning.yaml",
            decision_model_config=None,
            total_output_budget=320,
            decision_budget=64,
            formatter_budget=64,
            decision_observation_tokens=256,
            decision_provider="jev",
        )


def _scheduled_observation(turn):
    state = {
        "game_turn": turn,
        "size": 12,
        "internal_obstacles": [],
        "snake": [[3, 3], [2, 3]],
        "snake_dir": "R",
        "foods": [[5, 5, 20 - turn, 1]],
    }
    return {"game_turn": turn, "state": state, "state_string": f"turn {turn}"}


def _stub_generations(agent, plans):
    responses = iter(plans)
    calls = []
    agent.llm2 = OpenAI(api_key="test", base_url="http://localhost:1/v1")
    agent.llm1 = agent.llm2

    def generate(llm, model, config, messages, cap):
        del llm, config
        calls.append({"model": model, "messages": deepcopy(messages), "cap": cap})
        if model == "planner":
            text = next(responses)[:cap]
        elif model == "formatter":
            text = "FAST_HANDOFF\nROUTE: U\nRISKS: none\nEND_FAST_HANDOFF"
        else:
            text = r"\boxed{U}"
        return text, len(text)

    agent._generate_capped = generate
    return calls


def _scheduled_agent(monkeypatch, tmp_path, mode="raw", policy="persistent", plans=(), flags=(), provider="jev"):
    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    client = FakeJevClient(replan_flags=flags)
    agent = SnakeFormatAgent(
        prompts=prompts,
        file=str(tmp_path / f"{mode}-{policy}.csv"),
        mode=mode,
        planning_model_config="planning.yaml",
        decision_model_config="decision.yaml" if provider == "qwen" else None,
        formatter_model_config="formatter.yaml" if "handoff" in mode and mode != "prompt_handoff" else None,
        total_output_budget=1280,
        decision_budget=256,
        formatter_budget=256,
        decision_observation_tokens=4608,
        action_context_builder=(ActionContextBuilder("snake") if provider == "qwen" else None),
        decision_provider=provider,
        jev_client=client if provider == "jev" else None,
        planning_policy=policy,
        planner_max_tokens=4096,
    )
    calls = _stub_generations(agent, plans)
    return agent, client, calls


def _scheduled_turn(agent, turn, **transition):
    agent.observe(_scheduled_observation(turn))
    agent.think()
    agent.after_step(_scheduled_observation(turn + 1), action=agent.act(), **transition)
    return deepcopy(agent.last_planning)


@pytest.mark.parametrize("mode,ends", [
    ("raw", [1024, 2048, 3072, 4096]),
    ("prompt_handoff", [1024, 2048, 3072, 4096]),
    ("fast_handoff", [768, 1536, 2304, 3072, 3840, 4096]),
    ("fast_handoff_raw", [768, 1536, 2304, 3072, 3840, 4096]),
    ("slow_handoff", [768, 1536, 2304, 3072, 3840, 4096]),
])
def test_persistent_full_plan_spans_four_or_six_steps(monkeypatch, tmp_path, mode, ends):
    agent, client, calls = _scheduled_agent(
        monkeypatch, tmp_path, mode=mode, plans=["A" * 6000, "B" * 2000]
    )
    records = [_scheduled_turn(agent, turn) for turn in range(len(ends) + 1)]
    assert [r["planner_visible_tokens"] for r in records[:-1]] == ends
    assert [r["plan_id"] for r in records] == [1] * len(ends) + [2]
    assert agent.logs["model2_response"][:-1] == ["A" * end for end in ends]
    assert agent.logs["model2_response"][-1] == "B" * ends[0]
    assert agent.logs["model2_token_num"] == [4096] + [0] * (len(ends) - 1) + [2000]
    assert [c["cap"] for c in calls if c["model"] == "planner"] == [4096, 4096]
    assert all(r["simulated_step_tokens"] <= 1280 for r in records)
    assert agent.logs["actual_total_output_tokens"][0] > 1280
    formatter_calls = [c for c in calls if c["model"] == "formatter"]
    if mode not in {"raw", "prompt_handoff"}:
        assert len(formatter_calls) == len(records)
        for turn, call in enumerate(formatter_calls):
            payload = json.loads(call["messages"][-1]["content"])
            assert payload["turn"] == turn
            assert payload["visible_slow_plan"] == agent.logs["model2_response"][turn]
            assert call["cap"] == 256
    if mode in {"raw", "prompt_handoff", "fast_handoff_raw"}:
        assert "A" * 4096 in agent.logs["plan_information"][len(ends) - 1]
        assert not any(agent.logs["plan_information_truncated"])
    assert not any(r["question_id"] == "replan" for r in client.requests)


@pytest.mark.parametrize("mode,length,ends", [
    ("raw", 700, [700]), ("raw", 1024, [1024]),
    ("raw", 1800, [1024, 1800]),
    ("fast_handoff", 700, [700]), ("fast_handoff", 768, [768]),
    ("fast_handoff", 900, [768, 900]),
    ("fast_handoff", 2000, [768, 1536, 2000]),
])
def test_short_plans_restart_after_the_last_partial_prefix(monkeypatch, tmp_path, mode, length, ends):
    agent, _, _ = _scheduled_agent(monkeypatch, tmp_path, mode=mode, plans=["A" * length, "B" * 4096])
    records = [_scheduled_turn(agent, turn) for turn in range(len(ends) + 1)]
    assert [r["planner_visible_tokens"] for r in records[:-1]] == ends
    assert records[-1]["planner_started"] is True
    assert records[-1]["plan_origin_turn"] == len(ends)
    assert records[-1]["planner_restart_reason"] == "planner_exhausted"
    assert all(r["planner_discarded_tokens"] == 0 for r in records)


@pytest.mark.parametrize("mode,cap", [("raw", 1024), ("prompt_handoff", 1024), ("fast_handoff", 768), ("fast_handoff_raw", 768), ("slow_handoff", 768)])
def test_fresh_requests_a_new_bounded_plan_each_step(monkeypatch, tmp_path, mode, cap):
    agent, _, calls = _scheduled_agent(
        monkeypatch, tmp_path, mode=mode, policy="fresh", plans=["A" * 4096, "B" * 4096]
    )
    for turn in range(2):
        record = _scheduled_turn(agent, turn)
        assert record["plan_origin_turn"] == turn
        assert record["planner_visible_tokens"] == cap
    assert agent.logs["model2_response"] == ["A" * cap, "B" * cap]
    assert [c["cap"] for c in calls if c["model"] == "planner"] == [cap, cap]


@pytest.mark.parametrize("mode,progress", [("raw", 1024), ("fast_handoff_raw", 768)])
@pytest.mark.parametrize("policy,prompt_key", DYNAMIC_VARIANTS)
def test_dynamic_uses_post_action_state_and_only_visible_plan(monkeypatch, tmp_path, mode, progress, policy, prompt_key):
    agent, client, calls = _scheduled_agent(
        monkeypatch, tmp_path, mode=mode, policy=policy,
        plans=["A" * (2 * progress) + "UNREVEALED_SECRET" * 200, "B" * 4096],
        flags=["CONTINUE", "REPLAN"],
    )
    first = _scheduled_turn(agent, 0)
    second = _scheduled_turn(agent, 1)
    assert first["replan_flag"] == "CONTINUE"
    assert second["replan_flag"] == "REPLAN"
    assert second["planner_visible_tokens"] == 2 * progress
    assert second["planner_discarded_tokens"] == 4096 - 2 * progress
    judgement = [r for r in client.requests if r["question_id"] == "replan"]
    assert [r["state"]["current_state"]["game_turn"] for r in judgement] == [1, 2]
    assert all(r["state"]["original_state"]["game_turn"] == 0 for r in judgement)
    assert len(judgement[-1]["state"]["executed_actions"]) == 2
    assert "UNREVEALED_SECRET" not in json.dumps(client.requests)
    assert "UNREVEALED_SECRET" not in json.dumps([c for c in calls if c["model"] == "formatter"])
    assert judgement[0]["instructions"] == getattr(agent.prompts, prompt_key.upper())
    assert agent.replan_check_prompt_key == prompt_key
    assert judgement[0]["instructions"].isascii()
    third = _scheduled_turn(agent, 2, has_next_step=False)
    assert third["plan_id"] == 2
    assert third["planner_restart_reason"] == "jev_replan"
    assert agent.logs["model2_response"][-1] == "B" * progress
    assert [r["planner_api_output_tokens"] for r in (first, second, third)] == [4096, 0, 4096]
    assert third["jev_replan_api_called"] is False
    assert len([r for r in client.requests if r["question_id"] == "replan"]) == 2
    rows = [json.loads(line) for line in Path(agent.file).with_suffix(".requests.jsonl").read_text().splitlines()]
    assert [row["stage"] for row in rows] == ["reactive", "replan", "reactive", "replan", "reactive"]
    assert all(
        row["planning_policy"] == policy and row["replan_check_prompt_key"] == prompt_key
        for row in rows if row["stage"] == "replan"
    )
    assert "test-secret" not in json.dumps(rows)
    assert json.loads(agent.logs["planning_trace"][1])["replan_flag"] == "REPLAN"


@pytest.mark.parametrize("policy,prompt_key", DYNAMIC_VARIANTS)
def test_dynamic_continue_cannot_extend_an_exhausted_plan(monkeypatch, tmp_path, policy, prompt_key):
    agent, _, _ = _scheduled_agent(monkeypatch, tmp_path, policy=policy, plans=["A" * 700, "B" * 4096])
    first = _scheduled_turn(agent, 0)
    assert first["replan_flag"] == "CONTINUE"
    assert first["next_plan_reason"] == "planner_exhausted"
    second = _scheduled_turn(agent, 1)
    assert second["plan_id"] == 2
    assert second["plan_origin_turn"] == 1


@pytest.mark.parametrize("transition,reason", [
    ({"reset": True}, "environment_reset"),
    ({"done": True}, "environment_done"),
    ({"has_next_step": False}, "max_steps"),
])
@pytest.mark.parametrize("policy,prompt_key", DYNAMIC_VARIANTS)
def test_transition_boundaries_clear_cache_without_jev_judgement(monkeypatch, tmp_path, transition, reason, policy, prompt_key):
    agent, client, _ = _scheduled_agent(monkeypatch, tmp_path, policy=policy, plans=["A" * 4096, "B" * 4096])
    first = _scheduled_turn(agent, 0, **transition)
    assert first["next_plan_reason"] == reason
    assert first["planner_discarded_tokens"] == 3072
    assert not any(r["question_id"] == "replan" for r in client.requests)
    second = _scheduled_turn(agent, 1, has_next_step=False)
    assert second["plan_id"] == 2
    assert second["planner_restart_reason"] == reason


@pytest.mark.parametrize("policy,prompt_key", DYNAMIC_VARIANTS)
def test_dynamic_request_failure_is_not_a_replan_flag(monkeypatch, tmp_path, policy, prompt_key):
    agent, client, _ = _scheduled_agent(monkeypatch, tmp_path, policy=policy, plans=["A" * 4096])
    agent.observe(_scheduled_observation(0))
    agent.think()

    def fail(**kwargs):
        client.last_request = kwargs
        client.last_response = None
        raise RuntimeError("network failed")

    monkeypatch.setattr(client, "choose", fail)
    with pytest.raises(RuntimeError, match="network failed"):
        agent.after_step(_scheduled_observation(1), action="U")
    assert agent.last_planning["replan_flag"] is None
    assert agent.last_replan_call["error"] == "network failed"
    assert json.loads(agent.logs["planning_trace"][-1])["jev_replan_error"] == "network failed"


@pytest.mark.parametrize("mode", sorted(FORMAT_MODES - {"only_jev"}))
def test_dynamic_uses_final_checker_for_each_format(monkeypatch, tmp_path, mode):
    import hashlib
    agent, client, calls = _scheduled_agent(
        monkeypatch, tmp_path, mode=mode, policy="dynamic",
        plans=["A" * 4096, "B" * 4096], flags=["CONTINUE", "REPLAN"],
    )
    records = [_scheduled_turn(agent, turn, has_next_step=turn < 2) for turn in range(3)]
    requests = [r for r in client.requests if r["question_id"] == "replan"]
    expected = agent.prompts.REPLAN_CHECK_PROMPT
    assert len(requests) == 2
    assert all(r["instructions"] == expected for r in requests)
    assert hashlib.sha256(expected.encode()).hexdigest() == (
        "051a28391524893d350200bd2bf4da4b74d6e0f3bcba72f891dfa888ddf6da79"
    )
    assert [r["plan_id"] for r in records] == [1, 1, 2]
    assert records[0]["replan_flag"] == "CONTINUE"
    assert records[1]["replan_flag"] == "REPLAN"
    assert records[2]["planner_restart_reason"] == "jev_replan"


def test_scheduled_qwen_decision_keeps_its_generation_budget(monkeypatch, tmp_path):
    agent, _, calls = _scheduled_agent(monkeypatch, tmp_path, mode="fast_handoff", provider="qwen", plans=["A" * 4096])
    for turn in range(2):
        _scheduled_turn(agent, turn)
    assert [c["cap"] for c in calls if c["model"] == "decision"] == [256, 256]
    assert agent.logs["model2_token_num"] == [4096, 0]
    assert agent.logs["model1_token_num"] == [len(r"\boxed{U}")] * 2
    assert agent.formatter_system_prompt == FORMATTER_SYSTEM_PROMPT
    assert agent.last_action_context is not None
    payload = json.loads(agent.logs["formatter_prompt"][-1])
    assert payload["action_context"] == agent.last_action_context


def _load_format_runner():
    path = Path(__file__).resolve().parents[1] / "scripts/run_snake_format_ablation.py"
    spec = importlib.util.spec_from_file_location("format_runner_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode", sorted(FORMAT_MODES - {"only_jev"}))
def test_all_jev_modes_run_without_context_or_action_filtering(monkeypatch, tmp_path, mode):
    from realtimegym.agents import format_ablation

    runner = _load_format_runner()
    _patch_configs(monkeypatch)
    client = FakeJevClient(selected="move_right")
    monkeypatch.setattr(format_ablation, "JevClient", lambda config: client)
    monkeypatch.setattr(JevConfig, "from_yaml", lambda path: client.config)

    def forbidden(*args, **kwargs):
        pytest.fail("Jev must not construct or use an action context")

    monkeypatch.setattr(runner, "ActionContextBuilder", forbidden)
    for method in ("augment_reactive_prompt", "forced_shared_action", "enforce_shared_action"):
        monkeypatch.setattr(BaseAgent, method, forbidden)
    original_factory = runner._make_agent
    agents = []
    calls = []
    base_prompts = []

    def make_agent(mode, trajectory_file, args):
        agent = original_factory(mode, trajectory_file, args)
        calls.append(_stub_generations(agent, ["RAW_PLAN_SOURCE"] * args.max_steps))
        original_observe = agent.observe

        def observe(observation):
            base_prompts.append(
                agent.prompts.state_to_description(observation["state"], mode="agile")["reactive"]
            )
            original_observe(observation)

        agent.observe = observe
        agents.append(agent)
        return agent

    monkeypatch.setattr(runner, "_make_agent", make_agent)
    args = Namespace(
        decision_provider="jev", jev_model_config="unused.yaml",
        total_output_budget=320, decision_budget=64, formatter_budget=64,
        decision_observation_tokens=1024, difficulty="E", max_steps=3,
    )
    result = runner._run_case(mode, 0, tmp_path, args)
    agent = agents[0]
    assert agent.action_context_builder is None
    assert agent.last_action_context is None
    assert result["steps"] > 0
    assert result["jev_api_calls"] == result["steps"] == len(client.requests)
    assert result["action_trace"] == "R" * result["steps"]
    assert result["reactive_fallback_steps"] == 0
    assert result["grounded_handoff_steps"] is None
    assert "shared_context_rejected_action_steps" not in result

    rows = [json.loads(line) for line in (tmp_path / f"{mode}_seed0" / "steps.jsonl").read_text().splitlines()]
    for row, request, base in zip(rows, client.requests, base_prompts, strict=True):
        assert "action_context" not in row
        assert request["state"] == {"game": "snake", "turn": row["turn"]}
        assert {v["action"] for v in request["criteria"].values()} == set("UDLR")
        assert all(set(v) == {"action", "meaning"} for v in request["criteria"].values())
        prompt = request["instructions"]["reactive_prompt"]
        assert prompt.startswith(base)
        assert "action_context" not in json.dumps(request)
        assert "## Planning information channel" in prompt
        assert ("RAW_PLAN_SOURCE" in prompt) is (mode in {"raw", "prompt_handoff", "fast_handoff_raw"})
        if mode in {"fast_handoff", "fast_handoff_raw", "slow_handoff"}:
            assert "FAST_HANDOFF" in prompt

    formatter_calls = [call for call in calls[0] if call["model"] == "formatter"]
    expected_formatter_calls = 0 if mode in {"raw", "prompt_handoff"} else result["steps"]
    assert len(formatter_calls) == expected_formatter_calls
    for call in formatter_calls:
        assert call["messages"][0]["content"] == JEV_FORMATTER_SYSTEM_PROMPT
        payload = json.loads(call["messages"][-1]["content"])
        assert set(payload) == {"turn", "state", "visible_slow_plan"}
        assert payload["visible_slow_plan"] == "RAW_PLAN_SOURCE"
        assert "action_context" not in json.dumps(call)
    planner_prompt = calls[0][0]["messages"][-1]["content"]
    assert (PROMPT_HANDOFF_INSTRUCTION in planner_prompt) is (mode == "prompt_handoff")
    audit = (tmp_path / f"{mode}_seed0" / "trajectory.requests.jsonl").read_text()
    assert "action_context" not in audit
    assert "action_context" not in (tmp_path / f"{mode}_seed0" / "trajectory.csv").read_text()


@pytest.mark.parametrize("overrides", [
    {"action_context_builder": object()},
    {"formatter_system_prompt": FORMATTER_SYSTEM_PROMPT},
])
def test_jev_rejects_old_context_dependencies(tmp_path, overrides):
    with pytest.raises(ValueError, match="omit action_context_builder|precomputed action table"):
        SnakeFormatAgent(
            prompts=None, file=str(tmp_path / "unused.csv"), mode="fast_handoff",
            planning_model_config="unused.yaml", decision_model_config=None,
            formatter_model_config="unused.yaml", total_output_budget=320,
            decision_budget=64, formatter_budget=64, decision_observation_tokens=256,
            decision_provider="jev", jev_client=FakeJevClient(), **overrides,
        )


@pytest.mark.parametrize("policy", [None, "fresh", "persistent", "dynamic"])
@pytest.mark.parametrize("profile_name", ["qwen3_14b", "glm5_3_flash", "glm5_3"])
def test_runner_protocol_defaults_and_post_step_judgement(monkeypatch, tmp_path, policy, profile_name):
    runner = _load_format_runner()
    _patch_configs(monkeypatch)
    created = []

    class Environment:
        def reset(self):
            self.turn = 0
            return _scheduled_observation(0), False

        def step(self, action):
            assert action in "LRUD"
            self.turn += 1
            return _scheduled_observation(self.turn), False, float(self.turn), False

    def make_agent(mode, trajectory_file, args):
        assert args.planning_policy == policy
        agent, _, _ = _scheduled_agent(
            monkeypatch, tmp_path, mode=mode, policy=policy,
            plans=["A" * 4096, "B" * 4096, "C" * 4096], flags=["CONTINUE", "REPLAN"],
        )
        agent.file = str(trajectory_file)
        agent.decision_observation_tokens = args.decision_observation_tokens
        created.append(agent)
        return agent

    monkeypatch.setattr(runner, "_make_agent", make_agent)
    monkeypatch.setattr(runner.realtimegym, "make", lambda *a, **k: (Environment(), 0, None))
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-secret")
    monkeypatch.setenv("RTR_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("ZHIPU_API_KEY", "offline-glm-secret")
    monkeypatch.setenv("ZHIPU_BASE_URL", "https://glm.example.test/v4")
    output = tmp_path / "run"
    argv = ["runner", "--decision-provider", "jev", "--skip-jev-preflight", "--seeds", "0", "--max-steps", "3", "--modes", "raw", "fast_handoff_raw", "--output", str(output)]
    argv.extend(["--model-profile", profile_name])
    if policy:
        argv.extend(["--planning-policy", policy])
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["manifest"]["protocol"].endswith("-v2")
    assert summary["manifest"]["decision_input"] == "prompt_state_and_all_actions"
    assert summary["manifest"]["model_profile"] == profile_name
    expected_model = {"qwen3_14b": "qwen3-14b-local", "glm5_3_flash": "glm-5.3-flash", "glm5_3": "glm-5.3"}[profile_name]
    assert summary["manifest"]["model"]["model"] == expected_model
    assert "inference_parameters" in summary["manifest"]["fast_formatter"]
    assert summary["manifest"]["fresh_plan_each_timestep"] is (policy in {None, "fresh"})
    assert json.loads((output / "manifest.json").read_text()) == summary["manifest"]
    prompt_key = dict(DYNAMIC_VARIANTS).get(policy)
    if prompt_key:
        expected_prompt = getattr(created[0].prompts, prompt_key.upper())
        assert summary["manifest"]["replan_check_prompt_key"] == prompt_key
        assert summary["manifest"]["replan_check_prompt"] == expected_prompt
        assert summary["manifest"]["protocol"] == f"snake-token-simulated-format-{policy}-jev-v2"
    assert [a.decision_observation_tokens for a in created] == [4608 if policy else 1024] * 2
    for result in summary["results"]:
        assert result["model_profile"] == profile_name
        assert result["models"]["planner"]["model"] == expected_model
        assert result["grounded_handoff_steps"] is None
        aggregate = summary["aggregate"]["by_mode"][result["mode"]]
        assert aggregate["grounded_handoff_step_rate"] is None
        assert aggregate["grounded_given_complete_rate"] is None
        rows = [json.loads(line) for line in (output / f"{result['mode']}_seed0" / "steps.jsonl").read_text().splitlines()]
        assert len(rows) == 3
        assert all(row["model_profile"] == profile_name for row in rows)
        assert all("measured_model_output_tokens" in row and "measured_qwen_output_tokens" not in row for row in rows)
        assert result["token_cap_violations"] == 0
        if prompt_key:
            config = json.loads((output / f"{result['mode']}_seed0" / "config.json").read_text())
            assert config["replan_check_prompt_key"] == prompt_key
            assert config["replan_check_prompt"] == expected_prompt
            assert result["replan_check_prompt_key"] == prompt_key
            assert all(r["replan_check_prompt_key"] == prompt_key for r in rows)
            assert result["planner_requests"] == 2
            assert result["jev_replan_api_calls"] == 2
            assert result["jev_api_calls"] == 5
            assert [r["plan_id"] for r in rows] == [1, 1, 2]
            assert [r["planner_api_output_tokens"] for r in rows] == [4096, 0, 4096]
            assert rows[-1]["jev_replan_api_called"] is False
        elif policy == "persistent":
            assert result["planner_requests"] == 1
            assert result["planner_reused_steps"] == 2
        elif policy == "fresh":
            assert result["planner_requests"] == 3
        else:
            assert "planning_policy" not in result
    assert "test-secret" not in (output / "summary.json").read_text()
    assert "offline-glm-secret" not in (output / "summary.json").read_text()


@pytest.mark.parametrize("policy,prompt_key", DYNAMIC_VARIANTS)
def test_dynamic_cli_rejects_qwen_before_creating_output(monkeypatch, tmp_path, policy, prompt_key):
    runner = _load_format_runner()
    output = tmp_path / "invalid"
    monkeypatch.setattr(sys, "argv", ["runner", "--planning-policy", policy, "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert not output.exists()


def _mock_jev_batch(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    source = Path(__file__).resolve().parents[1] / "scripts/run_snake_format_ablation_jev.sh"
    wrapper = scripts / source.name
    shutil.copy2(source, wrapper)
    # Test scenarios control their own selections, independently of user comments.
    for name, values in (
        ("model_profiles", ["glm5_3_flash"]),
        ("planning_policies", ["persistent", "fresh", "dynamic"]),
        ("format_modes", ["raw", "prompt_handoff", "fast_handoff", "fast_handoff_raw", "slow_handoff", "only_jev"]),
        ("difficulties", ["E", "M", "H"]),
    ):
        prefix, tail = wrapper.read_text().split(f"\n{name}=(", 1)
        _, suffix = tail.split("\n)", 1)
        wrapper.write_text(prefix + f"\n{name}=(\n  " + "\n  ".join(values) + "\n)" + suffix)
    # Keep test matrices independent of the user's current batch selections.
    text = re.sub(r"^default_seeds=.*$", "default_seeds=(" + " ".join(map(str, range(12))) + ")", wrapper.read_text(), flags=re.M)
    # This scheduler fake does not implement skill rounds; those have separate tests.
    text = re.sub(r"^use_skills=.*$", "use_skills=false", text, flags=re.M)
    wrapper.write_text(re.sub(r"^max_steps=.*$", "max_steps=15", text, flags=re.M))
    (tmp_path / "model").mkdir()
    (scripts / "local_env.sh").write_text(
        'RTR_REPO_DIR="$script_dir/.."\n'
        'RTR_WORKSPACE="$RTR_REPO_DIR"\n'
        'DYNAJEV_NEW_RUNS_ROOT="$RTR_REPO_DIR/data/runs"\n'
        'DYNAJEV_RESOURCES_ROOT="$RTR_REPO_DIR/resources"\n'
        'RTR_MODEL_DIR="$RTR_REPO_DIR/model"\n'
    )
    fake_python = tmp_path / "fake_python"
    fake_python.write_text(
        f"#!{sys.executable}\n" + textwrap.dedent(r'''
        import json, os, signal, subprocess, sys, time
        from pathlib import Path

        args = sys.argv[1:]
        # Other games still use the original read-only profile checker.
        if args[:2] == ['-m', 'realtimegym.model_profiles']:
            Path(os.environ['JEV_BATCH_CHECK_LOG']).write_text(json.dumps(args))
            sys.exit(2 if os.environ.get('JEV_BATCH_FAIL_CHECK') else 0)
        if args[:2] == ['-m', 'realtimegym.batch_config']:
            private = Path(args[args.index('--snapshot-dir') + 1])
            Path(os.environ['JEV_BATCH_SNAPSHOT_LOG']).write_text(str(private))
            if '--only-jev' not in args:
                Path(os.environ['JEV_BATCH_CHECK_LOG']).write_text(json.dumps(args))
                if os.environ.get('JEV_BATCH_FAIL_CHECK'):
                    (private / 'partial.yaml').write_text('partial snapshot')
                    sys.exit(2)
            if os.environ.get('JEV_BATCH_REAL_SNAPSHOT'):
                import runpy
                sys.path.insert(0, os.environ['JEV_BATCH_SOURCE'])
                sys.argv = ['realtimegym.batch_config', *args[2:]]
                runpy.run_module('realtimegym.batch_config', run_name='__main__')
            else:
                for name in ['model-registry.yaml', 'jev.yaml', 'config_snapshot.json']:
                    (private / name).write_text('{}')
            sys.exit(0)
        difficulty = args[args.index('--difficulty') + 1]
        policy = args[args.index('--planning-policy') + 1]
        profile = args[args.index('--model-profile') + 1]
        output = Path(args[args.index('--output') + 1])
        output.mkdir()

        def append_json(path, value):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, (json.dumps(value) + '\n').encode())
            finally:
                os.close(fd)

        def event(kind, **extra):
            append_json(os.environ['JEV_BATCH_EVENT_LOG'], {
                'event': kind, 'profile': profile, 'policy': policy, 'difficulty': difficulty,
                'pid': os.getpid(), 'pgid': os.getpgrp(),
                'time': time.monotonic(), **extra,
            })

        child = None
        def stop(signum, frame):
            if '--batch-config-manifest' in args:
                assert Path(args[args.index('--model-registry') + 1]).exists()
                assert Path(args[args.index('--jev-model-config') + 1]).exists()
            if child is not None:
                child.terminate()
                child.wait(timeout=2)
            event('stopped', signal=signum)
            sys.exit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        if os.environ.get('JEV_BATCH_IGNORE_TERM') == policy:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if os.environ.get('JEV_BATCH_SPAWN_CHILDREN'):
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
            event('child', child_pid=child.pid)
        append_json(os.environ['JEV_BATCH_CALL_LOG'], args)
        event('started')
        def check_snapshot(phase):
            if not os.environ.get('JEV_BATCH_REAL_SNAPSHOT'):
                return
            import yaml
            registry = Path(args[args.index('--model-registry') + 1])
            jev = Path(args[args.index('--jev-model-config') + 1])
            metadata = json.loads(Path(args[args.index('--batch-config-manifest') + 1]).read_text())
            expected = json.loads(os.environ['JEV_BATCH_EXPECTED_KEYS'])
            if '--modes' in args and args[args.index('--modes') + 1] != 'only_jev':
                roles = yaml.safe_load(registry.read_text())['model_profiles'][profile]
                for role, location in roles.items():
                    assert yaml.safe_load((registry.parent / location).read_text())['api_key'] == expected[role]
            assert yaml.safe_load(jev.read_text())['api_key'] == expected['jev']
            event('config_checked', phase=phase, config_id=metadata['batch_config_id'], snapshot=str(registry.parent))

        check_snapshot('first_episode')
        print(f'{profile}/{policy}/{difficulty} stdout', flush=True)
        print(f'{profile}/{policy}/{difficulty} stderr', file=sys.stderr, flush=True)
        assert os.environ.get('PYTHONUNBUFFERED') == '1'
        (output / 'partial_results.json').write_text('[]')

        # A barrier makes the test fail if policies are accidentally serialized.
        ready = Path(os.environ['JEV_BATCH_READY_DIR']) / profile / difficulty
        ready.mkdir(parents=True, exist_ok=True)
        (ready / policy).write_text(str(os.getpid()))
        barrier = int(os.environ.get('JEV_BATCH_BARRIER', '0'))
        deadline = time.monotonic() + 4
        while len(list(ready.iterdir())) < barrier:
            if time.monotonic() > deadline:
                event('barrier_timeout')
                sys.exit(9)
            time.sleep(0.01)

        hold = os.environ.get('JEV_BATCH_HOLD_FILE')
        deadline = time.monotonic() + 30
        while hold and Path(hold).exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        check_snapshot('next_episode')

        delays = json.loads(os.environ.get('JEV_BATCH_DELAYS', '{}'))
        time.sleep(delays.get(profile + '/' + difficulty + '/' + policy, delays.get(profile + '/' + policy, delays.get(policy, 0))))
        if (policy == os.environ.get('JEV_BATCH_FAIL_POLICY')
                and profile == os.environ.get('JEV_BATCH_FAIL_PROFILE', profile)
                and difficulty == os.environ.get('JEV_BATCH_FAIL_DIFFICULTY', difficulty)):
            event('failed')
            sys.exit(7)
        if child is not None:
            child.terminate()
            child.wait(timeout=2)
        (output / 'summary.json').write_text(json.dumps({'policy': policy, 'profile': profile, 'difficulty': difficulty}))
        event('finished')
        ''')
    )
    fake_python.chmod(0o700)
    log = tmp_path / "batch_calls.jsonl"
    monkeypatch.setenv("RTR_GYM_PYTHON", str(fake_python))
    monkeypatch.setenv("TYPESAFE_API_KEY", "offline-test-key")
    monkeypatch.setenv("JEV_BATCH_CALL_LOG", str(log))
    monkeypatch.setenv("JEV_BATCH_CHECK_LOG", str(tmp_path / "batch_check.json"))
    monkeypatch.setenv("JEV_BATCH_EVENT_LOG", str(tmp_path / "batch_events.jsonl"))
    monkeypatch.setenv("JEV_BATCH_READY_DIR", str(tmp_path / "ready"))
    monkeypatch.setenv("JEV_BATCH_SNAPSHOT_LOG", str(tmp_path / "snapshot_dir.txt"))
    monkeypatch.setenv("JEV_BATCH_SOURCE", str(source.parents[1] / "src"))
    monkeypatch.delenv("JEV_BATCH_FAIL_POLICY", raising=False)
    monkeypatch.delenv("JEV_BATCH_FAIL_PROFILE", raising=False)
    monkeypatch.delenv("JEV_BATCH_FAIL_DIFFICULTY", raising=False)
    monkeypatch.delenv("JEV_BATCH_FAIL_CHECK", raising=False)
    for name in ("BARRIER", "DELAYS", "IGNORE_TERM", "SPAWN_CHILDREN", "REAL_SNAPSHOT", "EXPECTED_KEYS", "HOLD_FILE"):
        monkeypatch.delenv("JEV_BATCH_" + name, raising=False)
    return wrapper, log


def _batch_events(tmp_path):
    path = tmp_path / "batch_events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _batch_status(output):
    with (output / "processes.tsv").open() as source:
        return list(csv.DictReader(source, delimiter="\t"))


def _assert_batch_processes_stopped(tmp_path):
    for row in _batch_events(tmp_path):
        pid = row.get("child_pid", row["pid"])
        path = Path(f"/proc/{pid}/stat")
        # An orphan already killed by its process-group signal may await init's reap.
        try:
            state = path.read_text().split(")", 1)[1].split()[0]
        except FileNotFoundError:
            continue
        assert state == "Z", f"Experiment process {pid} is still running ({state})"
    snapshot_log = tmp_path / "snapshot_dir.txt"
    if snapshot_log.exists():
        assert not Path(snapshot_log.read_text()).exists(), "Private config was not cleaned up"


def _cleanup_mock_batch(process, tmp_path):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
    # A failed test must not leave its isolated fake workers running.
    for row in _batch_events(tmp_path):
        try:
            os.killpg(row["pgid"], signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_jev_batch_runs_three_difficulties_with_twelve_seeds_and_fifteen_steps(monkeypatch, tmp_path):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_BARRIER", "3")
    output = tmp_path / "batch"
    run = subprocess.run(
        ["bash", str(wrapper), "--model-profile", "qwen3_14b", "--output", str(output)],
        capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 0, run.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    expected = ["persistent", "fresh", "dynamic"]
    assert len(calls) == 9
    assert "本批共 648 局" in run.stdout
    assert {args[args.index("--planning-policy") + 1] for args in calls} == set(expected)
    events = _batch_events(tmp_path)
    starts = [row for row in events if row["event"] == "started"]
    ends = [row for row in events if row["event"] == "finished"]
    assert len(starts) == len(ends) == 9
    for difficulty in ("E", "M", "H"):
        group_starts = [row for row in starts if row["difficulty"] == difficulty]
        group_ends = [row for row in ends if row["difficulty"] == difficulty]
        assert len(group_starts) == len(group_ends) == 3
        assert max(row["time"] for row in group_starts) < min(row["time"] for row in group_ends)
    for previous, following in (("E", "M"), ("M", "H")):
        assert max(row["time"] for row in ends if row["difficulty"] == previous) < min(
            row["time"] for row in starts if row["difficulty"] == following
        )
    assert len({row["pgid"] for row in starts}) == 9
    assert all(row["pid"] == row["pgid"] for row in starts)
    for args in calls:
        policy = args[args.index("--planning-policy") + 1]
        difficulty = args[args.index("--difficulty") + 1]
        assert args.count("--difficulty") == 1 and args.count("--max-steps") == 1
        seed_start = args.index("--seeds") + 1
        assert args[seed_start:seed_start + 12] == [str(seed) for seed in range(12)]
        mode_start = args.index("--modes") + 1
        assert args[mode_start:mode_start + 6] == [
            "raw", "prompt_handoff", "fast_handoff", "fast_handoff_raw", "slow_handoff", "only_jev",
        ]
        assert args[args.index("--max-steps") + 1] == "15"
        assert args[args.index("--decision-provider") + 1] == "jev"
        assert args[args.index("--model-profile") + 1] == "qwen3_14b"
        summary = json.loads((output / "qwen3_14b" / policy / difficulty / "summary.json").read_text())
        assert summary["policy"] == policy and summary["difficulty"] == difficulty
        assert (output / "qwen3_14b" / policy / f"{difficulty}.log").read_text().splitlines() == [
            f"qwen3_14b/{policy}/{difficulty} stdout", f"qwen3_14b/{policy}/{difficulty} stderr",
        ]
    statuses = _batch_status(output)
    assert len(statuses) == 18
    assert {row["difficulty"] for row in statuses} == {"E", "M", "H"}
    labels = {row["pid"]: row["difficulty"] for row in starts}
    assert all(labels[int(row["pid"])] == row["difficulty"] for row in statuses)
    assert {int(row["pid"]) for row in statuses} == {row["pid"] for row in starts}
    assert {row["planning_policy"] for row in statuses if row["exit_code"] == "0"} == set(expected)
    assert all(row["time"] and int(row["elapsed_seconds"]) >= 0 for row in statuses)
    assert int((output / "batch.pid").read_text()) > 0
    _assert_batch_processes_stopped(tmp_path)


@pytest.mark.parametrize("policy", ["dynamic"])
@pytest.mark.parametrize("equals", [False, True])
def test_jev_batch_can_select_each_new_policy_and_override_seeds(monkeypatch, tmp_path, policy, equals):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    output = tmp_path / "single"
    selection = [f"--planning-policy={policy}"] if equals else ["--planning-policy", policy]
    selection += ["--difficulty=H", "--max-steps=2"] if equals else ["--difficulty", "H", "--max-steps", "2"]
    run = subprocess.run(
        ["bash", str(wrapper), "--model-profile", "qwen3_14b", *selection, "--seeds", "12", "--output", str(output)],
        capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 0, run.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 1
    args = calls[0]
    assert args[args.index("--planning-policy") + 1] == policy
    assert args[args.index("--difficulty") + 1] == "H"
    assert args[args.index("--max-steps") + 1] == "2"
    seed_positions = [i for i, value in enumerate(args) if value == "--seeds"]
    assert args[seed_positions[-1] + 1] == "12"
    assert {p.name for p in (output / "qwen3_14b").iterdir()} == {policy}
    assert {p.name for p in (output / "qwen3_14b" / policy).iterdir()} == {"H", "H.log"}


@pytest.mark.parametrize("selection", [["--difficulties", "H", "E"], ["--difficulties=H", "E"]])
def test_jev_batch_respects_custom_difficulty_order(monkeypatch, tmp_path, selection):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    output = tmp_path / "custom-difficulties"
    run = subprocess.run([
        "bash", str(wrapper), *selection, "--planning-policy", "persistent",
        "--modes", "only_jev", "--seeds", "12", "31",
        "--decision-observation-tokens", "2048", "--output", str(output),
    ], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stdout + run.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [args[args.index("--difficulty") + 1] for args in calls] == ["H", "E"]
    assert "本批共 4 局" in run.stdout
    for args in calls:
        assert args[args.index("--max-steps") + 1] == "15"
        assert args[args.index("--seeds") + 1:args.index("--seeds") + 3] == ["12", "31"]
        assert args.count("--difficulty") == 1 and args.count("--seeds") == 1
        assert args[args.index("--decision-observation-tokens") + 1] == "2048"
    assert not list(output.glob("*/*/M"))


@pytest.mark.parametrize("selection", [
    ["--difficulties"], ["--difficulties="], ["--difficulty"], ["--difficulty="],
    ["--difficulties", "E", "E"], ["--difficulty", "X"],
    ["--difficulty", "E", "--difficulties", "M"],
    ["--difficulties", "M", "--difficulty", "E"],
    ["--seeds", "32"], ["--seeds", "0", "0"], ["--seeds"], ["--max-steps", "0"],
    # argparse accepts abbreviations; the shell must reject them before forwarding.
    ["--diff", "H"], ["--diffic=H"], ["--difficulti", "H"],
    ["--seed", "31"], ["--seed=31"], ["--max-step", "100"], ["--max-step=100"],
])
def test_jev_batch_rejects_invalid_difficulty_matrix_before_launch(monkeypatch, tmp_path, selection):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.delenv("TYPESAFE_API_KEY")
    output = tmp_path / "invalid-matrix"
    run = subprocess.run(["bash", str(wrapper), *selection, "--output", str(output)],
                         capture_output=True, text=True, timeout=5)
    assert run.returncode == 2
    assert not output.exists() and not log.exists() and not (tmp_path / "batch_check.json").exists()
    assert "TYPESAFE_API_KEY" not in run.stderr


@pytest.mark.parametrize("failed_difficulty", ["E", "M"])
def test_jev_batch_stops_on_new_policy_failure_and_keeps_completed_results(monkeypatch, tmp_path, failed_difficulty):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_BARRIER", "3")
    monkeypatch.setenv("JEV_BATCH_FAIL_POLICY", "dynamic")
    monkeypatch.setenv("JEV_BATCH_FAIL_DIFFICULTY", failed_difficulty)
    monkeypatch.setenv("JEV_BATCH_DELAYS", json.dumps({
        f"qwen3_14b/{failed_difficulty}/{policy}": delay for policy, delay in {
            "persistent": 0, "fresh": 30, "dynamic": 0.3,
        }.items()
    }))
    output = tmp_path / "failed"
    run = subprocess.run(
        ["bash", str(wrapper), "--model-profile", "qwen3_14b", "--output", str(output)],
        capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 7
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == (3 if failed_difficulty == "E" else 6)
    assert (output / "qwen3_14b" / "persistent" / failed_difficulty / "summary.json").is_file()
    for policy in ("fresh", "dynamic"):
        assert (output / "qwen3_14b" / policy / failed_difficulty / "partial_results.json").is_file()
        assert not (output / "qwen3_14b" / policy / failed_difficulty / "summary.json").exists()
    assert not list(output.glob("qwen3_14b/*/H"))
    if failed_difficulty == "M":
        assert len(list(output.glob("qwen3_14b/*/E/summary.json"))) == 3
    endings = {row["planning_policy"]: row for row in _batch_status(output)
               if row["event"] != "started" and row["difficulty"] == failed_difficulty}
    assert len(endings) == 3
    assert endings["persistent"]["exit_code"] == "0"
    assert endings["dynamic"]["exit_code"] == "7"
    assert endings["fresh"]["event"] == "stopped"
    _assert_batch_processes_stopped(tmp_path)


@pytest.mark.parametrize("stop_signal,ignore_term", [
    (signal.SIGTERM, False), (signal.SIGINT, False), (signal.SIGTERM, True),
])
def test_jev_batch_interrupt_cleans_workers_and_descendants(monkeypatch, tmp_path, stop_signal, ignore_term):
    wrapper, _ = _mock_jev_batch(tmp_path, monkeypatch)
    policies = ["persistent", "fresh", "dynamic"]
    monkeypatch.setenv("JEV_BATCH_BARRIER", "3")
    monkeypatch.setenv("JEV_BATCH_SPAWN_CHILDREN", "1")
    monkeypatch.setenv("JEV_BATCH_DELAYS", json.dumps(dict.fromkeys(policies, 30)))
    if ignore_term:
        monkeypatch.setenv("JEV_BATCH_IGNORE_TERM", "fresh")
    output = tmp_path / "interrupted"
    # The separate unrelated process must survive batch cleanup.
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    process = subprocess.Popen([
        "bash", str(wrapper), "--model-profile", "qwen3_14b", "--output", str(output),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while len(list((tmp_path / "ready" / "qwen3_14b" / "E").glob("*"))) < 3:
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert int((output / "batch.pid").read_text()) == process.pid
        process.send_signal(stop_signal)
        stdout, stderr = process.communicate(timeout=7)
        assert process.returncode == 128 + stop_signal, stdout + stderr
        assert "收到停止信号" in stderr
        assert unrelated.poll() is None
        endings = [r for r in _batch_status(output) if r["event"] != "started"]
        assert len(endings) == 3
        assert {row["difficulty"] for row in _batch_status(output)} == {"E"}
        assert all(row["event"] == "stopped" for row in endings)
        if ignore_term:
            assert next(r["exit_code"] for r in endings if r["planning_policy"] == "fresh") == "137"
        _assert_batch_processes_stopped(tmp_path)
    finally:
        _cleanup_mock_batch(process, tmp_path)
        unrelated.terminate()
        unrelated.wait(timeout=2)


def test_jev_batch_failure_cleans_descendants_of_already_exited_worker(monkeypatch, tmp_path):
    wrapper, _ = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_BARRIER", "3")
    monkeypatch.setenv("JEV_BATCH_SPAWN_CHILDREN", "1")
    monkeypatch.setenv("JEV_BATCH_FAIL_POLICY", "dynamic")
    monkeypatch.setenv("JEV_BATCH_DELAYS", json.dumps({
        "persistent": 30, "fresh": 30, "dynamic": 0.1,
    }))
    output = tmp_path / "failed-with-child"
    process = subprocess.Popen([
        "bash", str(wrapper), "--output", str(output),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=8)
        assert process.returncode == 7, stdout + stderr
        assert len([row for row in _batch_events(tmp_path) if row["event"] == "child"]) == 3
        endings = [r for r in _batch_status(output) if r["event"] != "started"]
        assert len(endings) == 3
        assert next(r["exit_code"] for r in endings if r["planning_policy"] == "dynamic") == "7"
        _assert_batch_processes_stopped(tmp_path)
    finally:
        _cleanup_mock_batch(process, tmp_path)


def test_jev_batch_help_and_unknown_policy_do_not_launch_models(monkeypatch, tmp_path):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.delenv("TYPESAFE_API_KEY")
    run = subprocess.run(["bash", str(wrapper), "--help"], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0
    assert all(policy in run.stdout for policy in ("persistent", "fresh", "dynamic"))
    assert "54 局" in run.stdout and "only_jev" in run.stdout
    assert "--use-skills" in run.stdout and "--resume" in run.stdout and "--dry-run" in run.stdout
    assert "--difficulties E M H" in run.stdout and "30 步" in run.stdout
    run = subprocess.run(
        ["bash", str(wrapper), "--planning-policy", "unknown-policy"],
        capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 2
    assert not log.exists()


@pytest.mark.parametrize("profile_name,model", [
    ("qwen3_14b", "qwen3-14b-local"),
    ("glm5_3_flash", "glm-5.3-flash"),
    ("glm5_3", "glm-5.3"),
])
@pytest.mark.parametrize("mode", sorted(FORMAT_MODES - {"only_jev"}))
def test_model_profiles_bind_actual_configs_to_all_five_formats(monkeypatch, tmp_path, profile_name, model, mode):
    from realtimegym.agents import base

    runner = _load_format_runner()
    monkeypatch.setenv("RTR_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("TYPESAFE_API_KEY", "offline-jev-key")
    monkeypatch.setenv("ZHIPU_API_KEY", "offline-glm-key")
    monkeypatch.setenv("ZHIPU_BASE_URL", "https://glm.example.test/v4")
    tokenizer_calls = []

    def tokenizer(name, **kwargs):
        tokenizer_calls.append((name, kwargs))
        return CharTokenizer()

    monkeypatch.setattr(base.AutoTokenizer, "from_pretrained", tokenizer)
    profile = load_model_profile(name=profile_name)
    args = Namespace(
        selected_model_profile=profile, decision_provider="jev",
        jev_model_config=runner.ROOT / "configs/jev.yaml",
        total_output_budget=1280, decision_budget=256, formatter_budget=256,
        decision_observation_tokens=4608, planning_policy="persistent", planner_max_tokens=4096,
    )
    agent = runner._make_agent(mode, tmp_path / "trace.csv", args)
    assert agent.model2 == model
    assert agent._retry_settings(agent.model2_config) == (20, 30.0, 30.0)
    assert agent.llm2.max_retries == 0 and agent.llm2.timeout == 600
    for settings in profile.public_dict()["models"].values():
        assert {key: settings[key] for key in (
            "request_timeout", "max_retries", "retry_base_delay", "retry_max_delay",
        )} == {
            "request_timeout": 600, "max_retries": 20,
            "retry_base_delay": 30, "retry_max_delay": 30,
        }
    assert tokenizer_calls == [(profile.models["planner"]["tokenizer"], {
        "local_files_only": profile.models["planner"]["tokenizer_local_files_only"],
    })]
    assert str(agent.llm2.base_url).rstrip("/") == profile.models["planner"]["url"]
    if mode in {"raw", "prompt_handoff"}:
        assert agent.llm_formatter is None
        assert agent.planner_budget == 1024
        assert runner._formatter_config(mode, profile) is None
    else:
        role = "slow_formatter" if mode == "slow_handoff" else "fast_formatter"
        assert agent.formatter_model == model
        assert agent._retry_settings(agent.formatter_model_config) == (20, 30.0, 30.0)
        assert agent.llm_formatter.max_retries == 0 and agent.llm_formatter.timeout == 600
        assert agent.planner_budget == 768
        assert agent.formatter_budget == 256
        assert runner._formatter_config(mode, profile) == str(profile.config_paths[role])
        params = agent.formatter_model_config["inference_parameters"]
        if profile_name == "qwen3_14b":
            assert params["extra_body"]["chat_template_kwargs"]["enable_thinking"] is (mode == "slow_handoff")
        else:
            assert params["extra_body"]["thinking"]["type"] == "enabled"
            assert params["extra_body"]["reasoning_effort"] == ("max" if mode == "slow_handoff" else "low")
        assert agent._params_with_cap(agent.formatter_model_config, 256)["max_tokens"] == 256
        agent.llm_formatter.close()
    agent.llm2.close()


@pytest.mark.parametrize("policy", ["persistent", "fresh", "dynamic"])
@pytest.mark.parametrize("mode", ["fast_handoff", "slow_handoff"])
@pytest.mark.parametrize("exhaust_formatter", [False, True])
def test_model_retries_preserve_planner_prefix_and_block_decision_until_success(
    monkeypatch, tmp_path, policy, mode, exhaust_formatter,
):
    from realtimegym.agents import base

    _patch_configs(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    decision = FakeJevClient()
    agent = SnakeFormatAgent(
        prompts=prompts, file=str(tmp_path / "trace.csv"), mode=mode,
        planning_model_config="unused", decision_model_config=None,
        formatter_model_config="unused", decision_provider="jev", jev_client=decision,
        total_output_budget=1280, decision_budget=256, formatter_budget=256,
        decision_observation_tokens=4608, planning_policy=policy, planner_max_tokens=4096,
    )
    calls = {"planner": [], "formatter": []}
    waits = []

    def handler(request):
        params = json.loads(request.content)
        stage = params["model"]
        calls[stage].append(request.content)
        if stage == "planner":
            assert agent._plan_id == 0 and agent._plan_visible == 0
            fail = len(calls[stage]) == 1
            text = "P" * min(1800, params["max_tokens"])
        else:
            assert agent._plan_id == 1 and agent._plan_step == 1
            assert agent._plan_visible == 768
            fail = exhaust_formatter or len(calls[stage]) <= 2
            text = "FAST_HANDOFF\nROUTE: U\nRISKS: none\nEND_FAST_HANDOFF"
        assert not decision.requests
        if fail:
            raise httpx.ConnectError("offline connection failure", request=request)
        return httpx.Response(200, json={
            "id": "offline", "created": 0, "model": stage, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": text,
            }}],
            "usage": {"prompt_tokens": 10, "completion_tokens": len(text), "total_tokens": 10 + len(text)},
        })

    def client():
        return OpenAI(
            api_key="offline", base_url="https://offline.invalid/v1", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    agent.llm2, agent.llm_formatter = client(), client()
    agent.model2_config.update(max_retries=2, retry_base_delay=5, retry_max_delay=5)
    agent.formatter_model_config.update(max_retries=2, retry_base_delay=7, retry_max_delay=7)
    observation = _scheduled_observation(0)
    before = deepcopy(observation)
    agent.observe(observation)
    monkeypatch.setattr(base.time, "sleep", waits.append)
    try:
        if exhaust_formatter:
            with pytest.raises(APIConnectionError):
                agent.think()
            assert decision.requests == []
        else:
            agent.think()
            assert len(decision.requests) == 1
        assert observation == before
        assert agent._plan_visible == 768 and agent._plan_step == 1 and agent._plan_id == 1
        assert len(calls["planner"]) == 2 and len(calls["formatter"]) == 3
        assert len(set(calls["planner"])) == len(set(calls["formatter"])) == 1
        assert waits == [5, 7, 7]
    finally:
        agent.llm2.close()
        agent.llm_formatter.close()


def _custom_model_registry(tmp_path):
    configs = tmp_path / "registry" / "models"
    configs.mkdir(parents=True)
    config = {
        "model": "offline-test-model", "url": "${PROFILE_TEST_URL}",
        "api_key": "${PROFILE_TEST_KEY}", "tokenizer": "test/remote-tokenizer",
        "tokenizer_local_files_only": False,
        "inference_parameters": {
            "temperature": 0.3, "max_tokens": 8192,
            "extra_headers": {"Authorization": "private-header", "x-api-key": "private-key"},
            "extra_body": {"thinking": {"type": "enabled"}},
        },
    }
    (configs / "planner.yaml").write_text(yaml.safe_dump(config))
    registry = configs.parent / "registry.yaml"
    roles = {role: "models/planner.yaml" for role in ("planner", "fast_formatter", "slow_formatter")}
    registry.write_text(yaml.safe_dump({
        "active_profile": "custom_default", "model_profiles": {
            "custom_default": roles, "custom_override": roles,
        },
    }))
    return registry


def test_registry_paths_default_override_and_public_snapshot(monkeypatch, tmp_path):
    registry = _custom_model_registry(tmp_path)
    monkeypatch.setenv("PROFILE_TEST_URL", "https://example.test/v1")
    monkeypatch.setenv("PROFILE_TEST_KEY", "private-token")
    monkeypatch.setenv("RTR_MODEL_DIR", str(tmp_path / "missing-qwen"))
    monkeypatch.chdir(tmp_path.parent)
    profile = load_model_profile(registry)
    assert profile.name == "custom_default"
    assert profile.config_paths["planner"] == registry.parent / "models/planner.yaml"
    assert load_model_profile(registry, "custom_override").name == "custom_override"
    public = profile.public_dict()
    assert public["models"]["planner"]["url"] == "https://example.test/v1"
    assert public["models"]["planner"]["tokenizer"] == "test/remote-tokenizer"
    text = json.dumps(public)
    assert all(secret not in text for secret in ("private-token", "private-header", "private-key"))
    assert "api_key" not in text.lower()
    with pytest.raises(ValueError, match="Unknown model profile"):
        load_model_profile(registry, "missing_profile")
    document = yaml.safe_load(registry.read_text())
    del document["model_profiles"]["custom_override"]["fast_formatter"]
    registry.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="fast_formatter"):
        load_model_profile(registry, "custom_override")
    monkeypatch.delenv("PROFILE_TEST_KEY")
    with pytest.raises(ValueError, match="PROFILE_TEST_KEY"):
        load_model_profile(registry)


def test_registry_checks_local_tokenizer_only_for_local_profiles(monkeypatch, tmp_path):
    registry = _custom_model_registry(tmp_path)
    monkeypatch.setenv("PROFILE_TEST_URL", "https://example.test/v1")
    monkeypatch.setenv("PROFILE_TEST_KEY", "private-token")
    path = registry.parent / "models/planner.yaml"
    config = yaml.safe_load(path.read_text())
    config["tokenizer"] = str(tmp_path / "not-downloaded")
    config["tokenizer_local_files_only"] = True
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Local planner tokenizer directory"):
        load_model_profile(registry)
    config["tokenizer"] = "provider/remote-tokenizer"
    config["tokenizer_local_files_only"] = False
    path.write_text(yaml.safe_dump(config))
    assert load_model_profile(registry).name == "custom_default"


def test_jev_batch_runs_models_then_policies_without_qwen_directory(monkeypatch, tmp_path):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_BARRIER", "3")
    (tmp_path / "model").rmdir()
    output = tmp_path / "multi-model"
    profiles = ["glm5_3_flash", "glm5_3"]
    registry = tmp_path / "custom-registry.yaml"
    run = subprocess.run([
        "bash", str(wrapper), "--model-profiles", *profiles,
        "--model-registry", str(registry), "--output", str(output),
    ], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stderr
    checks = json.loads((tmp_path / "batch_check.json").read_text())
    assert checks[checks.index("--model-profiles") + 1:] == profiles
    assert checks[checks.index("--model-registry") + 1] == str(registry)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    policies = ["persistent", "fresh", "dynamic"]
    assert len(calls) == 18
    for index, profile in enumerate(profiles):
        group = calls[index * 9:(index + 1) * 9]
        assert {args[args.index("--model-profile") + 1] for args in group} == {profile}
        assert {args[args.index("--planning-policy") + 1] for args in group} == set(policies)
        assert {args[args.index("--difficulty") + 1] for args in group} == {"E", "M", "H"}
    events = _batch_events(tmp_path)
    first_ends = [r["time"] for r in events if r["profile"] == profiles[0] and r["event"] == "finished"]
    next_starts = [r["time"] for r in events if r["profile"] == profiles[1] and r["event"] == "started"]
    assert max(first_ends) < min(next_starts)
    for profile in profiles:
        for policy in policies:
            for difficulty in ("E", "M", "H"):
                assert (output / profile / policy / difficulty / "summary.json").is_file()
    assert "模型 glm5_3_flash" in run.stdout and "耗时" in run.stdout


@pytest.mark.parametrize("equals", [False, True])
def test_jev_batch_single_model_cli_overrides_default(monkeypatch, tmp_path, equals):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    output = tmp_path / "single-model"
    selection = ["--model-profile=glm5_3"] if equals else ["--model-profile", "glm5_3"]
    run = subprocess.run([
        "bash", str(wrapper), *selection, "--planning-policy", "fresh", "--output", str(output),
    ], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 3
    assert calls[0][calls[0].index("--model-profile") + 1] == "glm5_3"
    for difficulty in ("E", "M", "H"):
        assert (output / "glm5_3" / "fresh" / difficulty / "summary.json").is_file()


def test_jev_batch_model_failure_stops_later_models(monkeypatch, tmp_path):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_BARRIER", "3")
    monkeypatch.setenv("JEV_BATCH_FAIL_PROFILE", "glm5_3_flash")
    monkeypatch.setenv("JEV_BATCH_FAIL_POLICY", "fresh")
    monkeypatch.setenv("JEV_BATCH_DELAYS", json.dumps({"glm5_3_flash/fresh": 0.2}))
    output = tmp_path / "failed-model"
    run = subprocess.run([
        "bash", str(wrapper), "--model-profiles", "qwen3_14b", "glm5_3_flash", "glm5_3",
        "--output", str(output),
    ], capture_output=True, text=True, timeout=10)
    assert run.returncode == 7
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 12
    assert (output / "qwen3_14b" / "dynamic" / "H" / "summary.json").is_file()
    assert (output / "glm5_3_flash" / "persistent" / "E" / "summary.json").is_file()
    assert not list(output.glob("glm5_3_flash/*/M"))
    assert not (output / "glm5_3").exists()
    _assert_batch_processes_stopped(tmp_path)


@pytest.mark.parametrize("selection", [
    ["--model-profiles"], ["--model-profiles", "qwen3_14b", "qwen3_14b"],
    ["--model-profile", "../bad"],
])
def test_jev_batch_rejects_invalid_model_list_before_launch(monkeypatch, tmp_path, selection):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    run = subprocess.run(["bash", str(wrapper), *selection], capture_output=True, text=True, timeout=10)
    assert run.returncode == 2
    assert not log.exists()
    assert not (tmp_path / "batch_check.json").exists()


def test_jev_batch_preflight_failure_creates_no_results(monkeypatch, tmp_path):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_FAIL_CHECK", "1")
    output = tmp_path / "invalid-config"
    run = subprocess.run(["bash", str(wrapper), "--output", str(output)], capture_output=True, text=True, timeout=10)
    assert run.returncode == 2
    assert not output.exists()
    assert not log.exists()
    assert not Path((tmp_path / "snapshot_dir.txt").read_text()).exists()


def _only_jev_offline_runner(monkeypatch):
    """Fail immediately if a pure Jev run touches any planning dependency."""
    from realtimegym.agents import format_ablation

    runner = _load_format_runner()
    clients = []

    def forbidden(*args, **kwargs):
        pytest.fail("only_jev must not load, tokenize, plan, format, or check replanning")

    def client_factory(config):
        client = FakeJevClient(selected="move_right")
        clients.append(client)
        return client

    monkeypatch.setattr(runner, "load_model_profile", forbidden)
    monkeypatch.setattr(format_ablation, "replan_prompt_for_policy", forbidden)
    for name in ("config_model1", "config_model2", "generate"):
        monkeypatch.setattr(BaseAgent, name, forbidden)
    for name in ("_config_formatter", "_generate_capped", "_scheduled_plan",
                 "_planning_prompt", "_formatter_prompt", "_truncate_information", "_jev_replan"):
        monkeypatch.setattr(SnakeFormatAgent, name, forbidden)
    monkeypatch.setattr(format_ablation, "JevClient", client_factory)
    monkeypatch.setattr(JevConfig, "from_yaml", lambda path: FakeJevClient().config)
    return runner, clients


@pytest.mark.parametrize("policy", [None, "persistent", "fresh", "dynamic"])
def test_only_jev_runs_twelve_seeds_without_any_planning_dependency(monkeypatch, tmp_path, policy):
    runner, clients = _only_jev_offline_runner(monkeypatch)
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    describe = prompts.state_to_description
    reactive_inputs = []

    def describe_reactive(state, mode):
        assert mode == "reactive"
        prompt = describe(state, mode=mode)
        # Keep the original text: JSON logging converts coordinate tuples to lists.
        reactive_inputs.append((json.loads(json.dumps(state)), prompt))
        return prompt

    monkeypatch.setattr(prompts, "state_to_description", describe_reactive)
    monkeypatch.setenv("RTR_MODEL_DIR", str(tmp_path / "missing-model"))
    output = tmp_path / (policy or "legacy")
    argv = [
        "runner", "--decision-provider", "jev", "--skip-jev-preflight",
        "--modes", "only_jev", "--seeds", *map(str, range(12)),
        "--max-steps", "2", "--model-registry", str(tmp_path / "missing.yaml"),
        "--model-profile", "unused_model", "--output", str(output),
    ]
    if policy:
        argv += ["--planning-policy", policy]
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    summary = json.loads((output / "summary.json").read_text())
    manifest = summary["manifest"]
    assert manifest["planning_enabled"] is False
    assert manifest["planning_execution"] == "disabled"
    assert manifest["model"] is manifest["fast_formatter"] is manifest["slow_formatter"] is None
    assert manifest["budgets"]["total_output"] == 0
    assert manifest["fresh_plan_each_timestep"] is False
    assert manifest.get("replan_check_prompt_key") is None
    assert set(summary["aggregate"]["by_mode"]) == {"only_jev"}
    assert summary["aggregate"]["paired_vs_raw"] == []
    assert len(summary["results"]) == len(clients) == 12
    assert {r["input_seed"] for r in summary["results"]} == set(range(12))
    aggregate = summary["aggregate"]["by_mode"]["only_jev"]
    assert aggregate["episodes"] == 12
    for key in ("total_planner_requests", "total_planner_reused_steps", "total_planner_discarded_tokens",
                "total_formatter_requests", "total_jev_replan_api_calls", "total_jev_replan_flags"):
        assert aggregate[key] == 0
    assert aggregate["total_jev_api_calls"] == sum(r["steps"] for r in summary["results"])
    assert len(reactive_inputs) == aggregate["total_jev_api_calls"]
    expected_inputs = iter(reactive_inputs)
    for result, client in zip(summary["results"], clients, strict=True):
        assert result["planning_policy"] == policy
        assert result["planning_enabled"] is False
        assert result["models"] == {"planner": None, "formatter": None}
        assert result["steps"] == result["jev_decision_api_calls"] == len(client.requests)
        assert result["mean_actual_output_tokens"] == result["mean_simulated_step_tokens"] == 0
        case = output / f"only_jev_seed{result['input_seed']}"
        config = json.loads((case / "config.json").read_text())
        assert config["replan_check_prompt_key"] is config["replan_check_prompt"] is None
        assert config["planner_budget"] == config["formatter_budget"] == config["decision_budget"] == 0
        assert config["decision_observation_tokens"] == 0
        rows = [json.loads(line) for line in (case / "steps.jsonl").read_text().splitlines()]
        audit = [json.loads(line) for line in (case / "trajectory.requests.jsonl").read_text().splitlines()]
        assert len(rows) == len(audit) == result["steps"]
        assert all(call["stage"] == "reactive" and call["format_mode"] == "only_jev" for call in audit)
        for row, request in zip(rows, client.requests, strict=True):
            assert request["question_id"] == "action"
            assert {c["action"] for c in request["criteria"].values()} == set("UDLR")
            prompt = request["instructions"]["reactive_prompt"]
            expected_state, expected_prompt = next(expected_inputs)
            assert row["state_before"] == expected_state
            assert prompt == expected_prompt
            assert "Planning information channel" not in prompt
            assert "FAST_HANDOFF" not in prompt
            assert row["planning_enabled"] is False
            assert row["raw_plan"] == row["formatter_response"] == row["decision_information"] == ""
            assert row["planner_output_tokens"] == row["formatter_output_tokens"] == row["decision_information_tokens"] == 0
            assert row["jev_replan_api_called"] is False
            assert row["jev_usage"] == {"input_tokens": 123}
        with (case / "trajectory.csv").open() as handle:
            assert len(list(csv.DictReader(handle))) == result["steps"]


def test_only_jev_keeps_jev_failures_visible(monkeypatch, tmp_path):
    runner, clients = _only_jev_offline_runner(monkeypatch)
    args = Namespace(
        decision_provider="jev", jev_model_config="unused.yaml",
        total_output_budget=1280, decision_budget=256, formatter_budget=256,
        decision_observation_tokens=4608, planning_policy="dynamic",
    )
    agent = runner._make_agent("only_jev", tmp_path / "trajectory.csv", args)
    assert agent.tokenizer is agent.llm1 is agent.llm2 is agent.llm_formatter is None
    assert agent.model1 is agent.model2 is agent.formatter_model is None

    def fail(**kwargs):
        raise RuntimeError("Jev retries exhausted")

    monkeypatch.setattr(clients[0], "choose", fail)
    agent.observe(_scheduled_observation(0))
    with pytest.raises(RuntimeError, match="Jev retries exhausted"):
        agent.think()
    assert agent.logs["model1_response"] == []
    audit = (tmp_path / "trajectory.requests.jsonl").read_text()
    assert "Jev retries exhausted" in audit


def test_only_jev_rejects_qwen_before_loading_models(monkeypatch, tmp_path):
    runner, _ = _only_jev_offline_runner(monkeypatch)
    output = tmp_path / "invalid"
    monkeypatch.setattr(sys, "argv", ["runner", "--modes", "only_jev", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert not output.exists()
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    with pytest.raises(ValueError, match="only_jev requires"):
        SnakeFormatAgent(
            prompts=prompts, file=str(tmp_path / "unused.csv"), mode="only_jev",
            planning_model_config=None, decision_model_config=None,
            total_output_budget=1280, decision_budget=256, formatter_budget=256,
            decision_observation_tokens=4608, decision_provider="qwen",
        )


@pytest.mark.parametrize("provider,policy", [
    ("qwen", "persistent"),
    *[("jev", p) for p in ("persistent", "fresh", "dynamic")],
])
def test_default_formats_include_only_jev_for_jev_provider(monkeypatch, tmp_path, provider, policy):
    from realtimegym.agents import format_ablation

    runner = _load_format_runner()
    _patch_configs(monkeypatch)
    monkeypatch.setenv("RTR_MODEL_DIR", str(tmp_path))
    client = FakeJevClient(selected="move_right")
    monkeypatch.setattr(format_ablation, "JevClient", lambda config: client)
    monkeypatch.setattr(JevConfig, "from_yaml", lambda path: client.config)
    original_factory = runner._make_agent

    def factory(mode, trajectory_file, args):
        agent = original_factory(mode, trajectory_file, args)
        if mode != "only_jev":
            _stub_generations(agent, ["A" * 4096])
        return agent

    monkeypatch.setattr(runner, "_make_agent", factory)
    output = tmp_path / provider
    monkeypatch.setattr(sys, "argv", [
        "runner", "--decision-provider", provider, "--skip-jev-preflight",
        "--planning-policy", policy, "--model-profile", "qwen3_14b",
        "--seeds", "0", "--max-steps", "1", "--output", str(output),
    ])
    runner.main()
    summary = json.loads((output / "summary.json").read_text())
    expected = runner.DEFAULT_MODES + (["only_jev"] if provider == "jev" else [])
    assert summary["manifest"]["modes"] == expected
    assert set(summary["aggregate"]["by_mode"]) == set(expected)
    assert len(summary["results"]) == len(expected)
    assert len(summary["aggregate"]["paired_vs_raw"]) == len(expected) - 1
    if provider == "jev":
        result = next(r for r in summary["results"] if r["mode"] == "only_jev")
        assert result["models"]["planner"] is None
        assert result["planning_enabled"] is False
        assert summary["manifest"]["budgets"]["planner_progress_by_mode"]["only_jev"] == 0


@pytest.mark.parametrize("equals", [False, True])
def test_jev_batch_only_jev_skips_model_checks_and_repeats_all_policies(monkeypatch, tmp_path, equals):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_FAIL_CHECK", "1")
    monkeypatch.setenv("JEV_BATCH_BARRIER", "3")
    (tmp_path / "model").rmdir()
    output = tmp_path / "only-jev-batch"
    selection = ["--modes=only_jev"] if equals else ["--modes", "only_jev"]
    run = subprocess.run([
        "bash", str(wrapper), *selection, "--model-profile", "qwen3_14b",
        "--model-registry", str(tmp_path / "missing.yaml"), "--output", str(output),
    ], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stderr
    assert not (tmp_path / "batch_check.json").exists()
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 9
    assert {args[args.index("--planning-policy") + 1] for args in calls} == {
        "persistent", "fresh", "dynamic",
    }
    for args in calls:
        assert args[args.index("--modes") + 1:args.index("--modes") + 3] == ["only_jev", "--model-registry"]
        seed_start = args.index("--seeds") + 1
        assert args[seed_start:seed_start + 12] == list(map(str, range(12)))
    starts = [e for e in _batch_events(tmp_path) if e["event"] == "started"]
    assert len({e["pid"] for e in starts}) == 9
    assert {e["difficulty"] for e in starts} == {"E", "M", "H"}


def test_only_jev_metadata_ignores_shared_formatter_overrides(monkeypatch, tmp_path):
    runner, clients = _only_jev_offline_runner(monkeypatch)
    args = Namespace(
        decision_provider="jev", jev_model_config="unused.yaml",
        total_output_budget=1280, decision_budget=256, formatter_budget=256,
        decision_observation_tokens=4608, planning_policy="dynamic",
        difficulty="H", max_steps=2,
        formatter_system_prompt="Custom formatter instructions for the handoff modes.",
        formatter_append_raw=True, planning_instruction="Custom planner instruction.",
        planning_prompt_label="custom-planner",
    )
    result = runner._run_case("only_jev", 0, tmp_path, args)
    config = json.loads((tmp_path / "only_jev_seed0/config.json").read_text())
    assert config["custom_formatter_prompt"] is False
    assert config["append_raw_plan"] is False
    assert config["planning_instruction"] == ""
    assert config["planning_prompt_label"] is None
    assert result["formatter_requests"] == result["planner_requests"] == 0
    assert result["jev_api_calls"] == len(clients[0].requests) == result["steps"]


@pytest.mark.parametrize("selected", [
    ["only_jev"], ["fast_handoff_raw"], ["fast_handoff", "fast_handoff_raw"],
    ["raw", "only_jev"], ["raw", "fast_handoff", "only_jev"], [],
])
def test_jev_batch_respects_commented_format_lines(monkeypatch, tmp_path, selected):
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    text = wrapper.read_text()
    prefix, tail = text.split("\nformat_modes=(", 1)
    body, suffix = tail.split("\n)", 1)
    lines = [
        f"  {'' if mode in selected else '# '}{mode}  # 用户选择的格式"
        for mode in body.split()
    ]
    wrapper.write_text(prefix + "\nformat_modes=(\n" + "\n".join(lines) + "\n)" + suffix)
    output = tmp_path / "commented-modes"
    if selected == ["only_jev"]:
        monkeypatch.setenv("JEV_BATCH_FAIL_CHECK", "1")
    run = subprocess.run([
        "bash", str(wrapper), "--output", str(output),
    ], capture_output=True, text=True, timeout=10)
    if not selected:
        assert run.returncode == 2
        assert "format_modes 至少需要一种格式" in run.stderr
        assert not log.exists() and not output.exists()
        return
    assert run.returncode == 0, run.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 9
    for args in calls:
        start = args.index("--modes") + 1
        stop = next(i for i in range(start, len(args)) if args[i].startswith("--"))
        assert args[start:stop] == selected
    assert (tmp_path / "batch_check.json").exists() is (selected != ["only_jev"])


def test_only_jev_real_batch_saves_three_difficulties_with_fifteen_step_cap(monkeypatch, tmp_path):
    """Exercise shell -> real runner -> real Jev client using a local fake API."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    wrapper, _ = _mock_jev_batch(tmp_path, monkeypatch)
    root = Path(__file__).resolve().parents[1]
    shutil.copy2(root / "scripts/run_snake_format_ablation.py", tmp_path / "scripts")
    (tmp_path / "src").symlink_to(root / "src", target_is_directory=True)
    (tmp_path / "model").rmdir()
    prefix, tail = wrapper.read_text().split("\nformat_modes=(", 1)
    _, suffix = tail.split("\n)", 1)
    wrapper.write_text(prefix + "\nformat_modes=(\n  # raw\n  only_jev\n)" + suffix)
    monkeypatch.setenv("RTR_GYM_PYTHON", sys.executable)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    requests, preflights = [], []
    lock = threading.Lock()
    # Seed 0 survives these 16 moves in E, M and H; the runner must stop at 15.
    safe_route = "UUURDRRDLURDLURU"
    action_names = {"L": "move_left", "R": "move_right", "U": "move_up", "D": "move_down"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, value):
            data = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/v1/models":
                self.send_error(404)
                return
            preflights.append(self.path)
            self.reply({"models": [{"name": "offline-jev"}]})

        def do_POST(self):
            if self.path != "/v1/systemone":
                self.send_error(404)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                requests.append(payload)
                request_id = len(requests)
            turn = payload["state"]["turn"]
            selected = action_names[safe_route[turn] if turn < len(safe_route) else "U"]
            self.reply({
                "request_id": request_id,
                "answers": {"action": {
                    "type": "choice", "choice": selected, "confidence": 1.0,
                    "probabilities": {name: float(name == selected) for name in action_names.values()},
                }},
                "usage": {"input_tokens": 123, "output_tokens": 54},
            })

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = tmp_path / "offline-jev.yaml"
    config.write_text(yaml.safe_dump({
        "api_key": "offline-test-key", "model": "offline-jev",
        "url": f"http://127.0.0.1:{server.server_port}/v1",
        "request_timeout": 5, "max_retries": 0,
    }))
    output = tmp_path / "real-batch"
    process = subprocess.Popen([
        "bash", str(wrapper), "--model-profile", "unused_model",
        "--jev-model-config", str(config), "--output", str(output),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = process.communicate(timeout=45)
        assert process.returncode == 0, stdout + stderr
    finally:
        _cleanup_mock_batch(process, tmp_path)
        if (output / "processes.tsv").exists():
            for row in _batch_status(output):
                if row["event"] == "started":
                    try:
                        os.killpg(int(row["pid"]), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    snapshot = json.loads((output / "config_snapshot.json").read_text())
    assert not Path(snapshot["runtime_registry"]).parent.exists()
    assert "offline-test-key" not in (output / "config_snapshot.json").read_text()
    policies = ["persistent", "fresh", "dynamic"]
    assert len(preflights) == 9
    assert all(set(payload["questions"]) == {"action"} for payload in requests)
    request_ids = []
    for difficulty, seed_offset in (("E", 1000), ("M", 5000), ("H", 8000)):
        first_requests = []
        for policy in policies:
            folder = output / "unused_model" / policy / difficulty
            summary = json.loads((folder / "summary.json").read_text())
            assert summary["manifest"]["batch_config_id"] == snapshot["batch_config_id"]
            assert summary["manifest"]["planning_policy"] == policy
            assert summary["manifest"]["difficulty"] == difficulty
            assert summary["manifest"]["max_steps"] == 15
            assert summary["aggregate"]["by_mode"]["only_jev"]["episodes"] == 12
            assert {r["input_seed"] for r in summary["results"]} == set(range(12))
            for result in summary["results"]:
                assert result["batch_config_id"] == snapshot["batch_config_id"]
                assert result["difficulty"] == difficulty and result["actual_seed"] == seed_offset + result["input_seed"]
                assert result["steps"] <= 15
                assert result["planner_requests"] == result["formatter_requests"] == result["jev_replan_api_calls"] == 0
                case = folder / f"only_jev_seed{result['input_seed']}"
                config_record = json.loads((case / "config.json").read_text())
                assert config_record["max_steps"] == 15
                assert config_record["batch_config_id"] == snapshot["batch_config_id"]
                audit = [json.loads(line) for line in (case / "trajectory.requests.jsonl").read_text().splitlines()]
                assert len(audit) == result["steps"] == result["jev_api_calls"]
                request_ids.extend(r["response"]["request_id"] for r in audit)
                assert all(r["stage"] == "reactive" for r in audit)
                if result["input_seed"] == 0:
                    assert result["steps"] == 15
                    assert result["survival_success"] is True
                    assert result["termination"] == "max_steps_truncation"
                    assert result["action_trace"] == safe_route[:15]
                    rows = [json.loads(line) for line in (case / "steps.jsonl").read_text().splitlines()]
                    assert [row["turn"] for row in rows] == list(range(15))
                    assert all(row["done"] is False for row in rows)
                    first_requests.append(audit[0]["request"])
        assert all(r == first_requests[0] for r in first_requests)
    assert len(list(output.glob("unused_model/*/*/only_jev_seed*/result.json"))) == 108
    assert len(request_ids) == len(set(request_ids)) == len(requests)
    assert len(_batch_status(output)) == 18
    assert all(row["exit_code"] == "0" for row in _batch_status(output) if row["event"] == "finished")

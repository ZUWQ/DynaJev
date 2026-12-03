"""Offline checks for Freeway formats, terminal semantics and batch scheduling."""

import importlib.util
import json
import re
import signal
import socket
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import pytest
from openai import OpenAI

import realtimegym
from realtimegym.agents.base import BaseAgent
from realtimegym.agents.format_ablation import FORMAT_MODES, PLANNING_POLICIES
from realtimegym.agents.freeway_format_ablation import FreewayFormatAgent
from realtimegym.model_profiles import ModelProfile
from realtimegym.prompts import freeway
from tests.test_format_ablation import (
    CharTokenizer, FakeJevClient, _assert_batch_processes_stopped,
    _batch_events, _batch_status, _cleanup_mock_batch, _mock_jev_batch,
)


ROOT = Path(__file__).resolve().parents[1]
SHELL = ROOT / "scripts/run_freeway_format_ablation_jev.sh"
HANDOFF = "FAST_HANDOFF\nSAFE: S->(0,0)[stay]\nTARGET: (0,9)\nROUTE: S,S\nRISKS: none\nEND_FAST_HANDOFF"


def load_runner():
    spec = importlib.util.spec_from_file_location("freeway_runner", ROOT / "scripts/run_freeway_format_ablation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def prohibit_online_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline Freeway tests must not connect to model services")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(BaseAgent, "generate", forbidden)


@pytest.fixture
def offline(monkeypatch, tmp_path):
    runner = load_runner()
    clients, generations = [], []
    llm = OpenAI(api_key="offline", base_url="https://example.test/v1")

    def model2(self, path):
        self.llm2 = llm
        self.model2 = "offline-planner"
        self.model2_config = {"inference_parameters": {}}
        self.tokenizer = CharTokenizer()

    def formatter(self, path):
        self.llm_formatter = llm
        self.formatter_model = "offline-formatter"
        self.formatter_model_config = {"inference_parameters": {}}

    def generate(self, client, model, config, messages, cap):
        generations.append({"agent": self, "model": model, "messages": deepcopy(messages), "cap": cap})
        text = (HANDOFF + "\n" + "p" * cap)[:cap] if model == "offline-planner" else HANDOFF[:cap]
        return text, len(text)

    def jev(config):
        client = FakeJevClient(selected="stay")
        clients.append(client)
        return client

    def profile(registry, name=None, **kwargs):
        return ModelProfile(
            name=name or "glm5_3_flash", registry=Path(registry),
            config_paths={role: tmp_path / f"{role}.yaml" for role in ("planner", "fast_formatter", "slow_formatter")},
            models={role: {"model": f"offline-{role}"} for role in ("planner", "fast_formatter", "slow_formatter")},
        )

    from realtimegym.agents import format_ablation
    monkeypatch.setattr(BaseAgent, "config_model2", model2)
    monkeypatch.setattr(FreewayFormatAgent, "_config_formatter", formatter)
    monkeypatch.setattr(FreewayFormatAgent, "_generate_capped", generate)
    monkeypatch.setattr(format_ablation, "JevClient", jev)
    monkeypatch.setattr(runner, "load_model_profile", profile)
    monkeypatch.setenv("TYPESAFE_API_KEY", "offline-test-key")
    yield runner, clients, generations
    llm.close()


def arguments(runner, *extra):
    return runner._parse_args([
        "--decision-provider", "jev", "--skip-jev-preflight", "--seeds", "0",
        "--model-profile", "glm5_3_flash", "--planning-policy", "persistent",
        "--planner-max-tokens", "4096", "--max-steps", "3", *extra,
    ])


@pytest.mark.parametrize("policy", ["dynamic"])
@pytest.mark.parametrize("mode", ["raw", "fast_handoff_raw", "only_jev"])
def test_streaming_native_case(offline, monkeypatch, tmp_path, policy, mode):
    from .test_planning_stream import check_native_stream_case
    check_native_stream_case(offline, arguments, monkeypatch, tmp_path, policy, mode)


@pytest.mark.parametrize("difficulty", ["E", "H"])
@pytest.mark.parametrize("policy", sorted(PLANNING_POLICIES))
@pytest.mark.parametrize("mode", sorted(FORMAT_MODES))
def test_every_format_and_policy_uses_freeway_and_budget(offline, tmp_path, difficulty, policy, mode):
    runner, clients, generations = offline
    modes = ["only_jev"] if mode == "only_jev" else list(dict.fromkeys(["raw", mode]))
    args = arguments(runner, "--difficulty", difficulty, "--planning-policy", policy, "--modes", *modes)
    result = runner._run_case(mode, 0, tmp_path, args)
    assert result["game"] == "freeway" and result["difficulty"] == difficulty
    assert result["action_trace"] == "SSS"
    assert result["reward"] == 97 and result["collision_count"] == 0
    assert not result["crossing_success"] and result["termination"] == "max_steps_truncation"
    assert result["token_cap_violations"] == 0
    rows = [json.loads(line) for line in (tmp_path / f"{mode}_seed0/steps.jsonl").read_text().splitlines()]
    assert [row["reward_delta"] for row in rows] == [-1, -1, -1]
    assert not list(tmp_path.rglob("*.gif"))
    choices = [item for item in clients[0].requests if item["question_id"] == "action"]
    assert len(choices) == 3
    assert all(set(item["criteria"]) == {"move_up", "move_down", "stay"} for item in choices)
    assert all(item["state"]["game"] == "freeway" for item in clients[0].requests)
    assert all("action_context" not in json.dumps(item) for item in clients[0].requests)
    if mode == "only_jev":
        assert not generations and result["planner_requests"] == 0
        assert result["jev_replan_api_calls"] == 0
    else:
        assert result["planner_requests"] == (3 if policy == "fresh" else 1)
        assert result["formatter_requests"] == (3 if "handoff" in mode and mode != "prompt_handoff" else 0)
        assert result["jev_replan_api_calls"] == (2 if policy.startswith("dynamic") else 0)
        for item in generations:
            content = json.dumps(item["messages"])
            assert "Snake" not in content and "state.foods" not in content
            expected = 256 if item["model"] == "offline-formatter" else (
                (768 if mode in {"fast_handoff", "fast_handoff_raw", "slow_handoff"} else 1024)
                if policy == "fresh" else 4096
            )
            assert item["cap"] == expected
        if mode == "prompt_handoff":
            assert generations[0]["messages"][0]["content"].startswith(freeway_prefix())
    if policy.startswith("dynamic") and mode != "only_jev":
        replans = [item for item in clients[0].requests if item["question_id"] == "replan"]
        key = {"dynamic": "REPLAN_CHECK_PROMPT"}[policy]
        assert [item["state"]["turn"] for item in replans] == [1, 2]
        assert all(item["instructions"] == getattr(freeway, key) for item in replans)
        assert rows[-1]["jev_replan_api_called"] is False
    if mode == "fast_handoff":
        assert rows[0]["decision_information"] == HANDOFF
    elif mode == "fast_handoff_raw":
        assert "Original visible slow-plan prefix" in rows[0]["decision_information"]


def freeway_prefix():
    return FreewayFormatAgent.EARLY_HANDOFF_INSTRUCTION


@pytest.mark.parametrize("case,position,turn,action,expected", [
    ("goal", 1, 8, "move_up", "goal_reached"),
    ("goal_at_100", 1, 99, "move_up", "goal_reached"),
    ("timeout", 9, 99, "stay", "environment_timeout"),
    ("collision", 8, 0, "stay", "max_steps_truncation"),
])
def test_real_environment_terminal_and_reset_semantics(offline, monkeypatch, tmp_path, case, position, turn, action, expected):
    runner, clients, generations = offline
    original_make = realtimegym.make
    def make(*args, **kwargs):
        env, seed, renderer = original_make(*args, **kwargs)
        reset = env.reset
        first = True
        def start():
            nonlocal first
            obs, done = reset()
            if first:
                first = False
                env.pos, env.game_turn, env.reward = position, turn, 100 - turn
                if case == "collision":
                    env.cars = [[4, 8, 99, 100, 1]]
                obs = env.observe()
            return obs, done
        env.reset = start
        return env, seed, renderer
    monkeypatch.setattr(realtimegym, "make", make)
    factory = runner._make_agent
    def agent(*args, **kwargs):
        value = factory(*args, **kwargs)
        clients[-1].selected = action
        return value
    monkeypatch.setattr(runner, "_make_agent", agent)
    args = arguments(runner, "--modes", "raw", "--planning-policy", "dynamic")
    result = runner._run_case("raw", 0, tmp_path, args)
    assert result["termination"] == expected
    assert result["crossing_success"] == case.startswith("goal")
    rows = [json.loads(line) for line in (tmp_path / "raw_seed0/steps.jsonl").read_text().splitlines()]
    if case == "collision":
        assert result["collision_count"] == 1 and result["planner_requests"] == 2
        assert rows[0]["reset"] is True and rows[0]["next_plan_reason"] == "environment_reset"
        assert rows[0]["jev_replan_api_called"] is False
    else:
        assert result["steps"] == 1 and rows[0]["jev_replan_api_called"] is False
        assert result["truncated"] is False
    if case in {"goal_at_100", "timeout"}:
        assert result["reward"] == 0


def test_freeway_handoff_accepts_stay_and_rejects_other_game_fields():
    state = {"player_states": 0}
    metrics = FreewayFormatAgent._grounding_metrics(HANDOFF, state, None)
    assert metrics["target_is_goal"] and metrics["safe_coordinates_accurate"]
    assert metrics["handoff_actions_valid"] and metrics["route_actions_valid"]
    assert metrics["grounded_handoff"] is None
    bad = HANDOFF.replace("S->(0,0)", "L->(-1,0)").replace("TARGET: (0,9)", "TARGET: (3,4), lifespan=5").replace("ROUTE: S,S", "ROUTE: L,R")
    metrics = FreewayFormatAgent._grounding_metrics(bad, state, None)
    assert not metrics["target_is_goal"] and not metrics["handoff_actions_valid"] and not metrics["route_actions_valid"]


@pytest.mark.parametrize("field", ["SAFE", "TARGET", "ROUTE", "RISKS"])
def test_handoff_requires_each_field_inside_one_block(field):
    line = next(line for line in HANDOFF.splitlines() if line.startswith(field + ":"))
    incomplete = HANDOFF.replace(line + "\n", "")
    for text in (incomplete, incomplete + "\n" + line, incomplete + "\n" + HANDOFF):
        assert not FreewayFormatAgent._format_metrics(text)["complete_handoff"]
    empty = HANDOFF.replace(line, field + ":")
    duplicate = HANDOFF.replace(line, line + "\n" + line)
    assert not FreewayFormatAgent._format_metrics(empty)["complete_handoff"]
    assert not FreewayFormatAgent._format_metrics(duplicate)["complete_handoff"]


def test_handoff_markers_do_not_merge_formatter_with_appended_raw_plan():
    end_only = HANDOFF.removeprefix("FAST_HANDOFF\n")
    assert not FreewayFormatAgent._format_metrics(end_only)["fast_handoff_present"]
    truncated = HANDOFF.split("TARGET:")[0]
    for boundary in ("\n", "\n## Original visible slow-plan prefix\n"):
        text = truncated + boundary + HANDOFF
        assert not FreewayFormatAgent._format_metrics(text)["complete_handoff"]
        assert not FreewayFormatAgent._grounding_metrics(text, {"player_states": 0}, None)["target_is_goal"]
    # BaseAgent reconstructs reasoning_content with this exact prefix.
    for text in (HANDOFF, "<think>" + HANDOFF + "\n</think>\n"):
        metrics = FreewayFormatAgent._format_metrics(text)
        assert metrics["complete_handoff"] and metrics["fast_handoff_at_start"]


@pytest.mark.parametrize("safe", [
    "S->(0,0)[stay]; R->broken", "S->(0,0)[stay] extra",
    "S->(0,0)[stay]; S->(0,0)[stay]", "S->(0,0)", "S->(0,0)[stay];",
])
def test_handoff_does_not_ignore_malformed_safe_entries(safe):
    text = HANDOFF.replace("S->(0,0)[stay]", safe)
    context = {"actions": {"S": {"result": "stay"}}, "selectable_actions": ["S"]}
    metrics = FreewayFormatAgent._grounding_metrics(text, {"player_states": 0}, context)
    assert not metrics["handoff_actions_valid"]
    assert not metrics["safe_actions_exact"] and not metrics["grounded_handoff"]


def test_grounded_handoff_checks_route_and_allows_explicit_uncertainty():
    context = {"actions": {"S": {"result": "stay"}}, "selectable_actions": ["S"]}
    for route, expected in (("S,S", True), ("uncertain", True), ("L,R", False), ("S,S,S,S,S,S", False)):
        text = HANDOFF.replace("ROUTE: S,S", "ROUTE: " + route)
        assert FreewayFormatAgent._grounding_metrics(text, {"player_states": 0}, context)["grounded_handoff"] is expected


@pytest.mark.parametrize("policy", ["dynamic"])
@pytest.mark.parametrize("mode,progress", [("raw", 1024), ("fast_handoff_raw", 768)])
def test_replan_restarts_from_real_post_action_state(offline, monkeypatch, tmp_path, policy, mode, progress):
    runner, clients, _ = offline
    factory = runner._make_agent
    def agent(*args, **kwargs):
        value = factory(*args, **kwargs)
        clients[-1].replan_flags = iter(["REPLAN", "CONTINUE"])
        return value
    monkeypatch.setattr(runner, "_make_agent", agent)
    args = arguments(runner, "--difficulty", "H", "--planning-policy", policy,
                     "--modes", *list(dict.fromkeys(["raw", mode])))
    result = runner._run_case(mode, 0, tmp_path, args)
    rows = [json.loads(line) for line in (tmp_path / f"{mode}_seed0/steps.jsonl").read_text().splitlines()]
    assert [row["plan_id"] for row in rows] == [1, 2, 2]
    assert [row["planner_restart_reason"] for row in rows] == ["initial", "jev_replan", None]
    assert [row["planner_api_output_tokens"] for row in rows] == [4096, 4096, 0]
    assert rows[0]["planner_discarded_tokens"] == 4096 - progress
    assert rows[-1]["next_plan_reason"] == "max_steps"
    assert result["planner_requests"] == 2 and result["jev_replan_flags"] == 1
    assert result["jev_api_calls"] == 5 and result["jev_replan_api_calls"] == 2
    replans = [request["state"] for request in clients[0].requests if request["question_id"] == "replan"]
    assert [state["original_state"]["game_turn"] for state in replans] == [0, 1]
    assert [state["current_state"]["game_turn"] for state in replans] == [1, 2]
    assert [state["executed_actions"] for state in replans] == [[{"turn": 0, "action": "S"}], [{"turn": 1, "action": "S"}]]
    assert all(len(state["visible_slow_plan"]) == progress for state in replans)


def test_runner_defaults_and_advanced_options(tmp_path):
    runner = load_runner()
    default = runner._parse_args([])
    assert default.max_steps == 100 and default.seeds == list(range(8))
    assert default.save_trajectory_gifs is False
    formatter, instruction = tmp_path / "formatter.txt", tmp_path / "instruction.txt"
    formatter.write_text("Return Freeway handoff.")
    instruction.write_text("Compute the next-turn car positions.")
    args = arguments(runner,
        "--difficulty", "M", "--decision-observation-tokens", "4321",
        "--formatter-system-prompt-file", str(formatter), "--formatter-append-raw",
        "--format-label", "custom", "--planning-instruction-file", str(instruction),
        "--planning-prompt-label", "custom-planner", "--planning-instruction-position", "after_state",
        "--decision-model-config", str(tmp_path / "unused.yaml"), "--save-trajectory-gifs",
        "--modes", "raw", "fast_handoff")
    assert args.formatter_system_prompt == formatter.read_text()
    assert args.planning_instruction == instruction.read_text() and args.planning_instruction_position == "after_state"
    assert args.formatter_append_raw and args.format_label == "custom"
    assert args.decision_observation_tokens == 4321 and args.save_trajectory_gifs
    assert args.planning_prompt_label == "custom-planner" and args.difficulty == "M"


@pytest.mark.parametrize("extra", [
    ["--seeds", "8"], ["--seeds", "0", "0"], ["--max-steps", "0"],
    ["--modes", "fast_handoff"], ["--modes", "raw", "raw"],
    ["--planning-policy", "dynamic", "--decision-provider", "qwen"],
])
def test_invalid_runner_arguments_fail_without_models(extra):
    with pytest.raises(SystemExit):
        arguments(load_runner(), *extra)


def test_only_jev_main_saves_all_eight_seeds_without_planning(offline, monkeypatch, tmp_path):
    runner, clients, generations = offline
    def forbidden(*args, **kwargs):
        raise AssertionError("only_jev must not load a model profile or planner")
    monkeypatch.setattr(runner, "load_model_profile", forbidden)
    output = tmp_path / "only"
    monkeypatch.setattr(sys, "argv", ["runner", "--decision-provider", "jev", "--skip-jev-preflight",
        "--modes", "only_jev", "--planning-policy", "dynamic", "--max-steps", "1", "--output", str(output)])
    runner.main()
    summary = json.loads((output / "summary.json").read_text())
    assert len(summary["results"]) == 8 and not generations
    assert summary["manifest"]["game"] == "freeway"
    assert summary["manifest"]["planning_execution"] == "disabled"
    assert summary["manifest"]["budgets"]["simulated_step_cap"] == 0
    assert summary["aggregate"]["paired_vs_raw"] == []
    assert summary["aggregate"]["by_mode"]["only_jev"]["total_jev_api_calls"] == 8


@pytest.mark.parametrize("policy", sorted(PLANNING_POLICIES))
def test_main_saves_mixed_formats_and_planning_manifest(offline, monkeypatch, tmp_path, policy):
    runner, _, _ = offline
    output = tmp_path / "mixed"
    args = arguments(runner, "--modes", *sorted(FORMAT_MODES), "--difficulty", "H",
                     "--seeds", "0", "7", "--planning-policy", policy, "--output", str(output))
    monkeypatch.setattr(runner, "_parse_args", lambda: args)
    runner.main()
    summary = json.loads((output / "summary.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest == summary["manifest"]
    assert manifest["environment_horizon"] == 100 and manifest["difficulty"] == "H"
    assert manifest["budgets"]["planner_progress_by_mode"] == {
        "raw": 1024, "prompt_handoff": 1024, "fast_handoff": 768,
        "fast_handoff_raw": 768, "slow_handoff": 768, "only_jev": 0,
    }
    assert manifest["planning_policy"] == policy
    assert manifest.get("replan_check_prompt") == (
        getattr(freeway, {"dynamic": "REPLAN_CHECK_PROMPT"}[policy])
        if policy.startswith("dynamic") else None
    )
    assert len(summary["results"]) == 12 and len(summary["aggregate"]["paired_vs_raw"]) == 10
    assert all(result["difficulty"] == "H" and result["planning_policy"] == policy for result in summary["results"])
    assert len(list(output.glob("*/result.json"))) == 12
    assert json.loads((output / "partial_results.json").read_text()) == summary["results"]
    assert manifest["game"] == "freeway" and manifest["protocol"].startswith("freeway-")


@pytest.mark.parametrize("difficulty,seed", [("E", 0), ("E", 7), ("H", 0), ("H", 7)])
def test_real_environment_stops_at_100_even_with_larger_cli_cap(offline, tmp_path, difficulty, seed):
    runner, clients, _ = offline
    args = arguments(runner, "--modes", "only_jev", "--difficulty", difficulty, "--max-steps", "200")
    result = runner._run_case("only_jev", seed, tmp_path, args)
    assert result["steps"] == 100 and result["action_trace"] == "S" * 100
    assert result["reward"] == 0 and result["termination"] == "environment_timeout"
    assert not result["crossing_success"] and not result["truncated"]
    assert result["collision_count"] == result["max_progress"] == 0
    assert len(clients[0].requests) == 100 and result["jev_api_calls"] == 100


def test_summary_pairs_only_same_difficulty_and_optional_gif(offline, tmp_path):
    runner, _, _ = offline
    args = arguments(runner, "--modes", "raw", "fast_handoff", "--max-steps", "1", "--save-trajectory-gifs")
    results = [runner._run_case(mode, 0, tmp_path, args) for mode in args.modes]
    summary = runner._aggregate(args.modes, results)
    assert summary["paired_vs_raw"][0]["difficulty"] == "E"
    assert summary["paired_vs_raw"][0]["crossing_success_delta_vs_raw"] == 0
    from PIL import Image
    with Image.open(tmp_path / "raw_seed0/trajectory.gif") as gif:
        assert gif.n_frames >= 2
    results[1]["difficulty"] = "H"
    with pytest.raises(ValueError, match="difficulty"):
        runner._aggregate(args.modes, results)


def test_summary_weights_token_usage_by_steps_when_episode_lengths_differ(offline, tmp_path):
    runner, _, _ = offline
    short = arguments(runner, "--modes", "raw", "--max-steps", "1")
    longer = arguments(runner, "--modes", "raw", "--max-steps", "3")
    results = [runner._run_case("raw", 0, tmp_path, short), runner._run_case("raw", 1, tmp_path, longer)]
    aggregate = runner._aggregate(["raw"], results)["by_mode"]["raw"]
    # Each episode generates 4096 tokens once; 8192 tokens / 4 environment steps.
    assert aggregate["mean_actual_output_tokens"] == 2048
    assert aggregate["mean_actual_output_tokens"] == sum(
        aggregate[field] for field in ("mean_planner_output_tokens", "mean_formatter_output_tokens", "mean_decision_output_tokens")
    )


@pytest.mark.parametrize("crossed", [True, False])
def test_terminal_frame_labels_turn_100_success_without_mutating_env(monkeypatch, crossed):
    import pygame
    from types import SimpleNamespace

    messages = []
    original_font = pygame.font.Font
    def font(*args, **kwargs):
        value = original_font(*args, **kwargs)
        def render(text, *args, **kwargs):
            messages.append(text)
            return value.render(text, *args, **kwargs)
        return SimpleNamespace(render=render)
    monkeypatch.setattr(pygame.font, "Font", font)
    env, _, renderer = realtimegym.make("Freeway-v0", seed=0, render=True)
    env.reset()
    env.game_turn, env.reward, env.pos = 99, 1, 1 if crossed else 9
    _, done, reward, _ = env.step("U" if crossed else "S")
    assert done and reward == 0 and env.pos == 9
    snapshot = deepcopy(env.cars)
    frame = load_runner()._capture_frame(renderer, env, crossed=crossed)
    assert frame.size == (540, 600)
    assert messages[-1] == ("SUCCESS in 100 turns!" if crossed else "GAME OVER")
    assert env.game_turn == 100 and env.pos == 9 and env.cars == snapshot


def mock_batch(tmp_path, monkeypatch):
    # Both game entrypoints share the process-group harness and difficulty barriers.
    wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    # Tests own their matrix; user selections in the actual script stay intact.
    source = SHELL.read_text()
    for name, values in (
        ("model_profiles", ["glm5_3_flash"]),
        ("planning_policies", ["persistent", "fresh", "dynamic"]),
        ("difficulties", ["E", "M", "H"]),
        ("format_modes", ["raw", "fast_handoff", "fast_handoff_raw"]),
    ):
        prefix, tail = source.split(f"\n{name}=(", 1)
        _, suffix = tail.split("\n)", 1)
        source = prefix + f"\n{name}=(\n  " + "\n  ".join(values) + "\n)" + suffix
    for name, value in (("default_seeds", "(0)"), ("max_steps", "100"), ("planner_max_tokens", "32768")):
        source = re.sub(rf"^{name}=.*$", f"{name}={value}", source, flags=re.M)
    wrapper.write_text(source)
    return wrapper, log


def test_batch_matrix_and_default_difficulty_order(tmp_path, monkeypatch):
    wrapper, log = mock_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_BARRIER", "3")
    output = tmp_path / "out"
    run = subprocess.run(["bash", str(wrapper), "--output", str(output),
                          "--seeds", *map(str, range(8)), "--step-tokens", "8192"],
                         capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "本批共 216 局" in run.stdout
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 9
    runner = load_runner()
    for call in calls:
        assert call[0] == "scripts/run_freeway_format_ablation.py"
        args = runner._parse_args(call[1:])
        assert args.batch_config_manifest == output / "config_snapshot.json"
        assert args.model_registry.parent == args.jev_model_config.parent
        assert not args.model_registry.parent.exists()
        assert args.model_profile == "glm5_3_flash" and args.max_steps == 100
        assert args.seeds == list(range(8)) and args.modes == ["raw", "fast_handoff", "fast_handoff_raw"]
        assert args.total_output_budget == 8448 and args.formatter_budget == 2048 and args.decision_budget == 256
        assert args.planner_max_tokens == 32768 and not args.save_trajectory_gifs
        assert args.output == output / args.model_profile / args.planning_policy / args.difficulty
        assert args.output.with_suffix(".log").is_file()
    events = _batch_events(tmp_path)
    for previous, following in (("E", "M"), ("M", "H")):
        previous_end = max(e["time"] for e in events if e["event"] == "finished" and e["difficulty"] == previous)
        following_start = min(e["time"] for e in events if e["event"] == "started" and e["difficulty"] == following)
        assert previous_end <= following_start
    status = _batch_status(output)
    assert len(status) == 18 and {row["difficulty"] for row in status} == {"E", "M", "H"}
    _assert_batch_processes_stopped(tmp_path)


@pytest.mark.parametrize("budget", [1024, 2048, 4096, 8192, 16384])
def test_batch_budget_tiers_and_single_difficulty_override(tmp_path, monkeypatch, budget):
    wrapper, log = mock_batch(tmp_path, monkeypatch)
    output = tmp_path / "out"
    extra = ["--output", str(output), "--difficulty=M", "--seeds", "2", "7", "--planning-policy", "dynamic",
             "--step-tokens", str(budget), "--total-output-budget", str(budget + 256),
             "--formatter-budget", str(budget // 4), "--decision-budget", "256", "--planner-max-tokens", "1234",
             "--max-steps", "17", "--save-trajectory-gifs", "--skip-jev-preflight", "--decision-observation-tokens", "2048"]
    run = subprocess.run(["bash", str(wrapper), *extra], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stdout + run.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 1
    args = load_runner()._parse_args(calls[0][1:])
    assert args.difficulty == "M" and args.seeds == [2, 7] and args.max_steps == 17
    assert args.save_trajectory_gifs and args.skip_jev_preflight and args.decision_observation_tokens == 2048
    assert args.total_output_budget == budget + 256 and args.formatter_budget == budget // 4
    assert args.planner_max_tokens == 1234


def test_only_jev_batch_skips_model_check_and_serializes_models(tmp_path, monkeypatch):
    wrapper, log = mock_batch(tmp_path, monkeypatch)
    output = tmp_path / "out"
    run = subprocess.run(["bash", str(wrapper), "--output", str(output), "--model-profiles", "first", "second",
                          "--modes", "only_jev", "--planning-policy", "persistent"], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not (tmp_path / "batch_check.json").exists()
    calls = [load_runner()._parse_args(json.loads(line)[1:]) for line in log.read_text().splitlines()]
    assert [(a.model_profile, a.difficulty) for a in calls] == [
        (profile, difficulty) for profile in ("first", "second") for difficulty in ("E", "M", "H")
    ]


@pytest.mark.parametrize("options", [
    ["--difficulties", "E", "E"], ["--difficulties"], ["--difficulty", "X"],
    ["--difficulty", "E", "--difficulties", "H"], ["--difficulties", "H", "--difficulty", "E"],
    ["--seeds", "8"], ["--seeds", "0", "0"], ["--max-steps", "0"],
    ["--step-tokens", "123"], ["--formatter-budget", "12"], ["--decision-provider", "qwen"],
    ["--jev-model-config"], ["--jev-model-config="], ["--jev-model-conf", "original.yaml"],
    ["--batch-config-manifest", "other.json"], ["--batch-config-manifest=other.json"],
    ["--batch-config=other.json"], ["--model-reg", "original.yaml"],
])
def test_invalid_batch_inputs_fail_before_launch(tmp_path, monkeypatch, options):
    wrapper, log = mock_batch(tmp_path, monkeypatch)
    output = tmp_path / "out"
    run = subprocess.run(["bash", str(wrapper), "--output", str(output), *options], capture_output=True, text=True, timeout=5)
    assert run.returncode == 2 and not log.exists() and not output.exists()


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("ignore_term", [False, True])
def test_batch_interrupt_cleans_all_workers_and_descendants(tmp_path, monkeypatch, stop_signal, ignore_term):
    wrapper, _ = mock_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_DELAYS", json.dumps({p: 30 for p in PLANNING_POLICIES}))
    monkeypatch.setenv("JEV_BATCH_SPAWN_CHILDREN", "1")
    if ignore_term:
        monkeypatch.setenv("JEV_BATCH_IGNORE_TERM", "persistent")
    output = tmp_path / "out"
    process = subprocess.Popen(["bash", str(wrapper), "--output", str(output)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 8
        while len([row for row in _batch_events(tmp_path) if row["event"] == "started"]) < 3:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        process.send_signal(stop_signal)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 128 + stop_signal, stdout + stderr
        assert {row["difficulty"] for row in _batch_events(tmp_path)} == {"E"}
        _assert_batch_processes_stopped(tmp_path)
    finally:
        _cleanup_mock_batch(process, tmp_path)


def test_batch_failure_keeps_results_and_prevents_hard_difficulty(tmp_path, monkeypatch):
    wrapper, _ = mock_batch(tmp_path, monkeypatch)
    monkeypatch.setenv("JEV_BATCH_FAIL_POLICY", "dynamic")
    monkeypatch.setenv("JEV_BATCH_DELAYS", json.dumps({"dynamic": 0.3, "fresh": 30}))
    monkeypatch.setenv("JEV_BATCH_SPAWN_CHILDREN", "1")
    output = tmp_path / "out"
    run = subprocess.run(["bash", str(wrapper), "--output", str(output)], capture_output=True, text=True, timeout=10)
    assert run.returncode == 7, run.stdout + run.stderr
    assert {row["difficulty"] for row in _batch_events(tmp_path)} == {"E"}
    assert (output / "glm5_3_flash/persistent/E/summary.json").exists()
    assert (output / "glm5_3_flash/fresh/E/partial_results.json").exists()
    _assert_batch_processes_stopped(tmp_path)


def test_help_needs_no_key_or_python(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setenv("RTR_GYM_PYTHON", "/does/not/exist")
    run = subprocess.run(["bash", str(SHELL), "--help"], capture_output=True, text=True, timeout=5)
    assert run.returncode == 0 and "--difficulties" in run.stdout and "30 步" in run.stdout

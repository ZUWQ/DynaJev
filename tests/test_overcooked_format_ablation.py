"""Offline checks for Overcooked formats, terminal semantics and batch scheduling."""

import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from openai import OpenAI

import realtimegym
from realtimegym.agents.base import BaseAgent
from realtimegym.agents.format_ablation import FORMAT_MODES, PLANNING_POLICIES
from realtimegym.agents.overcooked_format_ablation import OvercookedFormatAgent
from realtimegym.model_profiles import ModelProfile
from realtimegym.prompts import overcooked
from tests.test_format_ablation import (
    CharTokenizer, FakeJevClient, _assert_batch_processes_stopped,
    _batch_events, _batch_status, _cleanup_mock_batch, _mock_jev_batch,
)


ROOT = Path(__file__).resolve().parents[1]
SHELL = ROOT / "scripts/run_overcooked_format_ablation_jev.sh"
HANDOFF = "FAST_HANDOFF\nSAFE: S->(2,3)[stay]\nTARGET: (0,2), task=pick up dish\nROUTE: S,S\nRISKS: none\nEND_FAST_HANDOFF"


def load_runner():
    spec = importlib.util.spec_from_file_location("overcooked_runner", ROOT / "scripts/run_overcooked_format_ablation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def prohibit_online_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline Overcooked tests must not connect to model services")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(BaseAgent, "generate", forbidden)


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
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
    monkeypatch.setattr(OvercookedFormatAgent, "_config_formatter", formatter)
    monkeypatch.setattr(OvercookedFormatAgent, "_generate_capped", generate)
    monkeypatch.setattr(format_ablation, "JevClient", jev)
    monkeypatch.setattr(runner, "load_model_profile", profile)
    monkeypatch.setenv("TYPESAFE_API_KEY", "offline-test-key")
    monkeypatch.setattr(format_ablation.JevConfig, "from_yaml", lambda path: FakeJevClient().config)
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


@pytest.mark.parametrize("difficulty", ["E", "M", "H"])
@pytest.mark.parametrize("policy", sorted(PLANNING_POLICIES))
@pytest.mark.parametrize("mode", sorted(FORMAT_MODES))
def test_every_format_and_policy_uses_overcooked_and_budget(offline, tmp_path, difficulty, policy, mode):
    runner, clients, generations = offline
    modes = ["only_jev"] if mode == "only_jev" else list(dict.fromkeys(["raw", mode]))
    args = arguments(runner, "--difficulty", difficulty, "--planning-policy", policy, "--modes", *modes)
    result = runner._run_case(mode, 0, tmp_path, args)
    assert result["game"] == "overcooked" and result["difficulty"] == difficulty
    assert result["action_trace"] == "SSS"
    assert result["delivery_reward"] == 0 and result["deliveries"] == 0
    assert not result["delivery_success"] and result["termination"] == "max_steps_truncation"
    assert result["actual_seed"] == 0
    assert result["layout"] == {"E": "cc_easy", "M": "cc_hard", "H": "cc_insane"}[difficulty]
    assert result["token_cap_violations"] == 0
    rows = [json.loads(line) for line in (tmp_path / f"{mode}_seed0/steps.jsonl").read_text().splitlines()]
    assert all(row["delivery_reward_delta"] == 0 for row in rows)
    assert not list(tmp_path.rglob("*.gif"))
    choices = [item for item in clients[0].requests if item["question_id"] == "action"]
    assert len(choices) == 3
    assert all(set(item["criteria"]) == {"move_up", "move_down", "move_left", "move_right", "interact", "stay"} for item in choices)
    assert all(item["state"]["game"] == "overcooked" for item in clients[0].requests)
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
            assert "Snake" not in content and "Freeway" not in content and "state.foods" not in content
            expected = 256 if item["model"] == "offline-formatter" else (
                (768 if mode in {"fast_handoff", "fast_handoff_raw", "slow_handoff"} else 1024)
                if policy == "fresh" else 4096
            )
            assert item["cap"] == expected
        if mode == "prompt_handoff":
            assert generations[0]["messages"][0]["content"].startswith(overcooked_prefix())
    if policy.startswith("dynamic") and mode != "only_jev":
        replans = [item for item in clients[0].requests if item["question_id"] == "replan"]
        key = {"dynamic": "REPLAN_CHECK_PROMPT"}[policy]
        assert [item["state"]["turn"] for item in replans] == [1, 2]
        assert all(item["instructions"] == getattr(overcooked, key) for item in replans)
        assert rows[-1]["jev_replan_api_called"] is False
    if mode == "fast_handoff":
        assert rows[0]["decision_information"] == HANDOFF
    elif mode == "fast_handoff_raw":
        assert "Original visible slow-plan prefix" in rows[0]["decision_information"]


def overcooked_prefix():
    return OvercookedFormatAgent.EARLY_HANDOFF_INSTRUCTION


@pytest.mark.parametrize("policy", ["dynamic"])
@pytest.mark.parametrize("mode,progress", [("raw", 1024), ("fast_handoff_raw", 768)])
def test_replan_discards_old_prefix_and_restarts_from_current_kitchen(offline, monkeypatch, tmp_path, policy, mode, progress):
    runner, _, generations = offline
    client = FakeJevClient(selected="stay", replan_flags=["CONTINUE", "REPLAN"])
    from realtimegym.agents import format_ablation
    monkeypatch.setattr(format_ablation, "JevClient", lambda config: client)
    args = arguments(runner, "--planning-policy", policy, "--difficulty", "M",
                     "--modes", *dict.fromkeys(["raw", mode]))
    result = runner._run_case(mode, 0, tmp_path, args)
    rows = [json.loads(line) for line in (tmp_path / f"{mode}_seed0/steps.jsonl").read_text().splitlines()]
    assert [row["plan_id"] for row in rows] == [1, 1, 2]
    assert [row["plan_origin_turn"] for row in rows] == [0, 0, 2]
    assert [row["planner_visible_tokens"] for row in rows] == [progress, 2 * progress, progress]
    assert rows[1]["replan_flag"] == "REPLAN"
    assert rows[1]["planner_discarded_tokens"] == 4096 - 2 * progress
    assert rows[2]["planner_restart_reason"] == "jev_replan"
    assert rows[2]["next_plan_reason"] == "max_steps"
    assert rows[2]["jev_replan_api_called"] is False
    assert result["planner_requests"] == 2 and result["jev_replan_flags"] == 1
    assert result["jev_decision_api_calls"] == 3 and result["jev_replan_api_calls"] == 2
    assert result["jev_api_calls"] == 5 and result["token_cap_violations"] == 0
    replans = [r for r in client.requests if r["question_id"] == "replan"]
    assert [r["state"]["current_state"]["game_turn"] for r in replans] == [1, 2]
    assert all(r["state"]["original_state"]["game_turn"] == 0 for r in replans)
    assert [len(r["state"]["visible_slow_plan"]) for r in replans] == [progress, 2 * progress]
    assert replans[-1]["state"]["executed_actions"] == [
        {"turn": 0, "action": "S"}, {"turn": 1, "action": "S"},
    ]
    planners = [g for g in generations if g["model"] == "offline-planner"]
    assert len(planners) == 2 and planners[0]["messages"] != planners[1]["messages"]


@pytest.mark.parametrize("difficulty", ["E", "M", "H"])
@pytest.mark.parametrize("cap", [17, 100, 120])
def test_real_environment_horizon_and_custom_cap(offline, tmp_path, difficulty, cap):
    runner, clients, generations = offline
    args = arguments(runner, "--modes", "only_jev", "--difficulty", difficulty, "--max-steps", str(cap))
    result = runner._run_case("only_jev", 0, tmp_path, args)
    assert result["steps"] == min(cap, 100)
    assert result["termination"] == ("max_steps_truncation" if cap < 100 else "environment_horizon")
    assert result["truncated"] is (cap < 100)
    assert result["jev_api_calls"] == result["steps"]
    assert result["planner_requests"] == result["formatter_requests"] == result["jev_replan_api_calls"] == 0
    assert not generations and len(clients[0].requests) == result["steps"]
    rows = [json.loads(line) for line in (tmp_path / "only_jev_seed0/steps.jsonl").read_text().splitlines()]
    assert rows[-1]["done"] is (cap >= 100)


def _place_for_interaction(env, *, player_index=0, station="S"):
    """Arrange a legal state; native step() still performs and scores the action."""
    from realtimegym.environments.overcooked_new.src.overcooked_ai_py.mdp.overcooked_mdp import SoupState
    from realtimegym.environments.overcooked_new.src.overcooked_ai_py.mdp.actions import Action

    state = env.gym_env.base_env.state
    tiles = env.gym_env.base_mdp.terrain_pos_dict
    tx, ty = tiles[station][0]
    floor = set(tiles[" "])
    player = state.players[player_index]
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        pos = (tx - dx, ty - dy)
        if pos in floor:
            player.update_pos_and_or(pos, (dx, dy))
            break
    else:
        raise AssertionError("Station has no adjacent floor")
    teammate = state.players[1 - player_index]
    if teammate.position == player.position:
        teammate.update_pos_and_or(next(p for p in sorted(floor) if p != player.position), (0, 1))
    if player.has_object():
        player.remove_object()
    if station == "S":
        player.set_object(SoupState.get_soup(player.position, num_onions=3, finished=True))
    elif station == "D":
        # Native shaping rewards only useful dish pickups, with a nonempty pot.
        pot = tiles["P"][0]
        if state.has_object(pot):
            state.remove_object(pot)
        state.add_object(SoupState.get_soup(pot, num_onions=3, finished=True))
    env.gym_env.script_agent[1].step = lambda *args: Action.INTERACT if player_index == 1 else Action.STAY


@pytest.mark.parametrize("station,expected_reward,expected_delivery", [("D", 3, 0), ("S", 20, 20)])
def test_native_interaction_distinguishes_shaping_from_delivery(offline, monkeypatch, tmp_path, station, expected_reward, expected_delivery):
    runner, clients, _ = offline
    make = realtimegym.make
    def prepared(*args, **kwargs):
        env, seed, renderer = make(*args, **kwargs)
        reset = env.reset
        def start():
            reset()
            _place_for_interaction(env, station=station)
            return env.observe(), False
        env.reset = start
        return env, seed, renderer
    monkeypatch.setattr(runner.realtimegym, "make", prepared)
    from realtimegym.agents import format_ablation
    monkeypatch.setattr(format_ablation, "JevClient", lambda config: FakeJevClient(selected="interact"))
    result = runner._run_case("only_jev", 0, tmp_path, arguments(runner, "--modes", "only_jev", "--max-steps", "1"))
    assert result["reward"] == expected_reward
    assert result["delivery_reward"] == expected_delivery
    assert result["delivery_success"] is (station == "S")
    assert result["deliveries"] == int(station == "S")


@pytest.mark.parametrize("difficulty", ["E", "M", "H"])
@pytest.mark.parametrize("player_index", [0, 1])
def test_delivery_on_final_turn_is_counted_for_either_player(offline, monkeypatch, tmp_path, player_index, difficulty):
    runner, _, _ = offline
    make = realtimegym.make
    def prepared(*args, **kwargs):
        env, seed, renderer = make(*args, **kwargs)
        step = env.step
        def run(action):
            if env.game_turn == 99:
                _place_for_interaction(env, player_index=player_index)
            return step(action)
        env.step = run
        return env, seed, renderer
    monkeypatch.setattr(runner.realtimegym, "make", prepared)
    from realtimegym.agents import format_ablation
    monkeypatch.setattr(format_ablation, "JevClient", lambda config: FakeJevClient(selected="interact"))
    args = arguments(runner, "--modes", "only_jev", "--max-steps", "100", "--difficulty", difficulty)
    result = runner._run_case("only_jev", 0, tmp_path, args)
    assert result["termination"] == "environment_horizon" and result["steps"] == 100
    assert result["delivery_success"] and result["delivery_reward"] == 20 and result["deliveries"] == 1
    rows = [json.loads(line) for line in (tmp_path / "only_jev_seed0/steps.jsonl").read_text().splitlines()]
    assert rows[-1]["done"] is True and rows[-1]["delivery_reward_delta"] == 20
    assert sum(row["delivery_reward_delta"] for row in rows) == 20


def test_only_jev_main_ignores_planning_dependencies_and_records_native_seed(offline, monkeypatch, tmp_path):
    runner, clients, generations = offline
    def forbidden(*args, **kwargs):
        pytest.fail("only_jev loaded a planning dependency")
    monkeypatch.setattr(runner, "load_model_profile", forbidden)
    monkeypatch.setattr(BaseAgent, "config_model2", forbidden)
    monkeypatch.setattr(OvercookedFormatAgent, "_config_formatter", forbidden)
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["runner", "--decision-provider", "jev", "--skip-jev-preflight",
        "--model-registry", str(tmp_path / "missing.yaml"), "--planning-policy", "dynamic",
        "--modes", "only_jev", "--seeds", "0", "4294967295", "--difficulty", "H",
        "--max-steps", "2", "--output", str(output)])
    runner.main()
    summary = json.loads((output / "summary.json").read_text())
    assert not generations and len(clients) == 2
    assert summary["manifest"]["seed_policy"] == "upstream_native"
    assert summary["manifest"]["primary_metric"] == "delivery_reward"
    assert summary["manifest"]["layout"] == "cc_insane"
    assert summary["aggregate"]["paired_vs_raw"] == []
    assert [r["actual_seed"] for r in summary["results"]] == [0, 4294967295]
    assert all(r["planner_requests"] == r["formatter_requests"] == r["jev_replan_api_calls"] == 0 for r in summary["results"])


@pytest.mark.parametrize("difficulty", ["E", "M", "H"])
def test_gif_is_optional_and_can_capture_final_kitchen(offline, tmp_path, difficulty):
    from PIL import Image
    runner, _, _ = offline
    result = runner._run_case("only_jev", 0, tmp_path, arguments(runner, "--modes", "only_jev",
        "--difficulty", difficulty, "--save-trajectory-gifs", "--max-steps", "100"))
    assert result["steps"] == 100 and result["save_trajectory_gifs"]
    with Image.open(tmp_path / "only_jev_seed0/trajectory.gif") as gif:
        assert gif.n_frames > 1 and gif.width > 0 and gif.height > 0


def test_advanced_prompts_and_delivery_pairing(offline, monkeypatch, tmp_path):
    runner, clients, generations = offline
    prompt = tmp_path / "formatter.txt"
    prompt.write_text("Custom Overcooked formatter; keep FAST_HANDOFF.")
    instruction = tmp_path / "planner.txt"
    instruction.write_text("CHECK FACING BEFORE INTERACTION")
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["runner", "--decision-provider", "jev", "--skip-jev-preflight",
        "--planning-policy", "dynamic", "--modes", "raw", "fast_handoff", "--max-steps", "2",
        "--formatter-system-prompt-file", str(prompt), "--formatter-append-raw", "--format-label", "custom-format",
        "--planning-instruction-file", str(instruction), "--planning-prompt-label", "custom-plan",
        "--planning-instruction-position", "after_state", "--decision-observation-tokens", "2048", "--output", str(output)])
    runner.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["manifest"]["formatter_override"]["append_raw_plan"]
    assert summary["manifest"]["replan_check_prompt"] == overcooked.REPLAN_CHECK_PROMPT
    for mode in ("raw", "fast_handoff"):
        config = json.loads((output / f"{mode}_seed0/config.json").read_text())
        assert config["format_label"] == "custom-format" and config["planning_prompt_label"] == "custom-plan"
    assert any("CHECK FACING BEFORE INTERACTION" in json.dumps(g["messages"]) for g in generations if g["model"] == "offline-planner")
    assert any(prompt.read_text() in json.dumps(g["messages"]) for g in generations if g["model"] == "offline-formatter")
    assert summary["aggregate"]["paired_vs_raw"][0]["delivery_reward_delta_vs_raw"] == 0
    cases = deepcopy(summary["results"])
    cases[0].update(reward=100, delivery_reward=0, delivery_success=False, deliveries=0)
    cases[1].update(reward=3, delivery_reward=20, delivery_success=True, deliveries=1)
    paired = runner._aggregate(["raw", "fast_handoff"], cases)["paired_vs_raw"][0]
    assert paired["delivery_reward_delta_vs_raw"] == 20 and paired["reward_delta_vs_raw"] == -97
    cases[1]["difficulty"] = "M"
    with pytest.raises(ValueError, match="one model"):
        runner._aggregate(["raw", "fast_handoff"], cases)


@pytest.mark.parametrize("text,complete", [
    (HANDOFF, True), (HANDOFF.replace("END_FAST_HANDOFF", ""), False),
    (HANDOFF.replace("TARGET:", "SAFE:"), False),
    ("FAST_HANDOFF\nSAFE: uncertain\n## Original visible slow-plan prefix\n" + HANDOFF, False),
])
def test_handoff_block_cannot_borrow_missing_fields(text, complete):
    assert OvercookedFormatAgent._format_metrics(text)["complete_handoff"] is complete


def test_handoff_coordinates_include_interaction_and_stay():
    state = {"state": {"players": [{"position": (2, 3), "orientation": (1, 0)}]},
             "layout": {"D": [(3, 3)], " ": [(2, 3)]}}
    text = "FAST_HANDOFF\nSAFE: I->(3,3)[pick_up_from_dispenser]; S->(2,3)[stay]\nTARGET: (3,3), task=pick up dish\nROUTE: I,S\nRISKS: none\nEND_FAST_HANDOFF"
    metrics = OvercookedFormatAgent._grounding_metrics(text, state, None)
    assert metrics["handoff_actions_valid"] and metrics["safe_coordinates_accurate"]
    assert metrics["target_is_station"] and metrics["route_actions_valid"]
    assert metrics["grounded_handoff"] is None
    invalid = OvercookedFormatAgent._grounding_metrics(text.replace("I->(3,3)", "I->(2,3)"), state, None)
    assert not invalid["safe_coordinates_accurate"]


@pytest.mark.parametrize("extra", [["--seeds", "4294967296"], ["--seeds", "-1"], ["--seeds", "0", "0"],
    ["--difficulty", "X"], ["--max-steps", "0"], ["--diff", "H"], ["--max-step", "1"]])
def test_runner_rejects_bad_matrix_before_environment(extra):
    with pytest.raises(SystemExit) as error:
        load_runner()._parse_args(extra)
    assert error.value.code == 2


def test_runner_defaults_match_upstream_seed_and_horizon():
    args = load_runner()._parse_args([])
    assert args.seeds == [0] and args.max_steps == 100 and not args.save_trajectory_gifs


def mock_batch(tmp_path, monkeypatch):
    # Game entrypoints share the process-group harness and difficulty barriers.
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
                          "--step-tokens", "8192"],
                         capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "本批共 27 局" in run.stdout
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 9
    runner = load_runner()
    for call in calls:
        assert call[0] == "scripts/run_overcooked_format_ablation.py"
        args = runner._parse_args(call[1:])
        assert args.batch_config_manifest == output / "config_snapshot.json"
        assert args.model_registry.parent == args.jev_model_config.parent
        assert not args.model_registry.parent.exists()
        assert args.model_profile == "glm5_3_flash" and args.max_steps == 100
        assert args.seeds == [0] and args.modes == ["raw", "fast_handoff", "fast_handoff_raw"]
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
    ["--seeds", "4294967296"], ["--seeds", "0", "0"], ["--max-steps", "0"],
    ["--seeds", "-1"], ["--seeds", "99999999999999999999999"], ["--seeds", "01"],
    ["--diff", "M"], ["--max-step=100"], ["--seed", "0"],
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
    assert run.returncode == 0 and "--difficulties" in run.stdout and "60 步" in run.stdout


def test_parallel_native_reset_with_an_empty_shared_planner_cache(tmp_path):
    """First-run workers must all initialize successfully from a cold cache."""
    cache = tmp_path / "planners"
    worker = tmp_path / "cold_cache_worker.py"
    worker.write_text('''
import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path
import realtimegym
from realtimegym.environments.overcooked_new.src.overcooked_ai_py import static
from realtimegym.environments.overcooked_new.src.overcooked_ai_py.data import planners as saved
from realtimegym.environments.overcooked_new.src.overcooked_ai_py.planning import planners

static.PLANNERS_DIR = saved.PLANNERS_DIR = planners.PLANNERS_DIR = sys.argv[2]
spec = importlib.util.spec_from_file_location("cold_cache_runner", sys.argv[1])
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
with contextlib.redirect_stdout(io.StringIO()):
    env, seed, _ = realtimegym.make("Overcooked-v0", seed=0)
    observation, done = runner._reset_environment(env)
    assert observation["game_turn"] == 0 and not done
    for _ in range(3):
        observation, done, reward, reset = env.step("S")
    assert observation["game_turn"] == 3 and not done and not reset
Path(sys.argv[3]).write_text(json.dumps(observation, sort_keys=True))
''')
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1",
                       SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1")
    workers = []
    try:
        for index in range(5):
            workers.append(subprocess.Popen([
                sys.executable, "-B", str(worker), str(ROOT / "scripts/run_overcooked_format_ablation.py"),
                str(cache), str(tmp_path / f"state{index}.json"),
            ], cwd=tmp_path, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        for process in workers:
            stdout, stderr = process.communicate(timeout=45)
            assert process.returncode == 0, stdout + stderr
    finally:
        for process in workers:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=5)
    assert (cache / "cc_easy_am.pkl").is_file(), "Expected native reset to populate the new cache"
    states = [(tmp_path / f"state{index}.json").read_text() for index in range(5)]
    assert all(state == states[0] for state in states)


def test_only_jev_real_batch_defaults_reach_native_horizon(monkeypatch, tmp_path):
    """Keep the key across real workers despite editing live YAML mid-run."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    wrapper, _ = mock_batch(tmp_path, monkeypatch)
    root = Path(__file__).resolve().parents[1]
    shutil.copy2(root / "scripts/run_overcooked_format_ablation.py", tmp_path / "scripts")
    (tmp_path / "src").symlink_to(root / "src", target_is_directory=True)
    (tmp_path / "model").rmdir()
    prefix, tail = wrapper.read_text().split("\nformat_modes=(", 1)
    _, suffix = tail.split("\n)", 1)
    wrapper.write_text(prefix + "\nformat_modes=(\n  # raw\n  only_jev\n)" + suffix)
    monkeypatch.setenv("RTR_GYM_PYTHON", sys.executable)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    requests, preflights, authorization_headers = [], [], []
    lock = threading.Lock()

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
            with lock:
                authorization_headers.append(self.headers.get("Authorization"))
            self.reply({"models": [{"name": "offline-jev"}]})

        def do_POST(self):
            if self.path != "/v1/systemone":
                self.send_error(404)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                requests.append(payload)
                authorization_headers.append(self.headers.get("Authorization"))
                request_id = len(requests)
                if request_id == 1:
                    # Later difficulties start new Python processes after this.
                    updated = yaml.safe_load(config.read_text())
                    updated["api_key"] = "offline-replacement-key"
                    config.write_text(yaml.safe_dump(updated))
            self.reply({
                "request_id": request_id,
                "answers": {"action": {
                    "type": "choice", "choice": "stay", "confidence": 1.0,
                    "probabilities": {name: float(name == "stay") for name in payload["questions"]["action"]["criteria"]},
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
        stdout, stderr = process.communicate(timeout=55)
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

    policies = ["persistent", "fresh", "dynamic"]
    assert len(preflights) == 9
    assert authorization_headers == ["Bearer offline-test-key"] * (len(preflights) + len(requests))
    metadata = json.loads((output / "config_snapshot.json").read_text())
    assert not Path(metadata["runtime_jev_config"]).parent.exists()
    assert "offline-test-key" not in json.dumps(metadata) + stdout + stderr
    assert all(set(payload["questions"]) == {"action"} for payload in requests)
    request_ids = []
    for difficulty, layout in (("E", "cc_easy"), ("M", "cc_hard"), ("H", "cc_insane")):
        first_requests = []
        for policy in policies:
            folder = output / "unused_model" / policy / difficulty
            summary = json.loads((folder / "summary.json").read_text())
            assert summary["manifest"]["batch_config_id"] == metadata["batch_config_id"]
            assert summary["manifest"]["planning_policy"] == policy
            assert summary["manifest"]["difficulty"] == difficulty
            assert summary["manifest"]["max_steps"] == 100
            assert summary["manifest"]["layout"] == layout and summary["manifest"]["seeds"] == [0]
            assert summary["manifest"]["seed_policy"] == "upstream_native"
            assert summary["aggregate"]["by_mode"]["only_jev"]["episodes"] == 1
            assert {r["input_seed"] for r in summary["results"]} == {0}
            for result in summary["results"]:
                assert result["batch_config_id"] == metadata["batch_config_id"]
                assert result["difficulty"] == difficulty and result["actual_seed"] == result["input_seed"]
                assert result["steps"] == 100
                assert result["planner_requests"] == result["formatter_requests"] == result["jev_replan_api_calls"] == 0
                case = folder / f"only_jev_seed{result['input_seed']}"
                case_config = json.loads((case / "config.json").read_text())
                assert case_config["max_steps"] == 100
                assert case_config["batch_config_id"] == metadata["batch_config_id"]
                audit = [json.loads(line) for line in (case / "trajectory.requests.jsonl").read_text().splitlines()]
                assert len(audit) == result["steps"] == result["jev_api_calls"]
                request_ids.extend(r["response"]["request_id"] for r in audit)
                assert all(r["stage"] == "reactive" for r in audit)
                if result["input_seed"] == 0:
                    assert result["steps"] == 100
                    assert result["layout"] == layout
                    assert result["primary_metric"] == "delivery_reward"
                    assert result["termination"] == "environment_horizon"
                    assert result["action_trace"] == "S" * 100
                    rows = [json.loads(line) for line in (case / "steps.jsonl").read_text().splitlines()]
                    assert [row["turn"] for row in rows] == list(range(100))
                    assert all(row["done"] is False for row in rows[:-1]) and rows[-1]["done"] is True
                    first_requests.append(audit[0]["request"])
        assert all(r == first_requests[0] for r in first_requests)
    assert len(list(output.glob("unused_model/*/*/only_jev_seed*/result.json"))) == 9
    assert len(request_ids) == len(set(request_ids)) == len(requests) == 900
    assert all(payload["state"]["game"] == "overcooked" for payload in requests)
    assert len(_batch_status(output)) == 18
    assert all(row["exit_code"] == "0" for row in _batch_status(output) if row["event"] == "finished")

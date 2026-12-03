"""Compare Overcooked information formats with optional token-simulated planning."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import statistics
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RTR_MODEL_DIR", str(Path(os.environ.get("DYNAJEV_RUNTIME_ROOT", ROOT)) / "models/Qwen3-14B-AWQ"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import realtimegym
from realtimegym.agents.action_context import ActionContextBuilder
from realtimegym.agents.planning_stream import (
    STREAM_EXECUTION, execution_for, managed_case, nullable_sum, nullable_mean,
    nullable_max, weighted_token_mean, validate_execution_group,
)
from realtimegym.agents.format_ablation import (
    DYNAMIC_PROMPT_KEYS, FORMAT_MODES, PLANNING_POLICIES,
    replan_prompt_for_policy,
)
from realtimegym.agents.overcooked_format_ablation import OvercookedFormatAgent
from realtimegym.environments.overcooked import cognitive_load_layout_mapping
from realtimegym.agents.jev import JevClient, JevConfig
from realtimegym.model_profiles import DEFAULT_REGISTRY, ModelProfile, load_model_profile
from realtimegym.paths import NEW_RUNS_ROOT
from realtimegym.batch_config import read_snapshot_reference


DEFAULT_MODES = [
    "raw",
    "prompt_handoff",
    "fast_handoff",
    "fast_handoff_raw",
    "slow_handoff",
]


def _write_json(path: Path, value: Any) -> None:  # noqa: ANN401
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _capture_frame(renderer: Any, env: Any) -> Any:
    """Capture the current kitchen, including the final horizon state."""
    import pygame
    from PIL import Image

    return Image.fromarray(pygame.surfarray.array3d(renderer.render(env)).swapaxes(0, 1))


def _reset_environment(env: Any) -> tuple[dict[str, Any], bool]:
    """Serialize native path-cache initialization for workers on the same layout."""
    from realtimegym.environments.overcooked_new.src.overcooked_ai_py.static import PLANNERS_DIR

    cache = Path(PLANNERS_DIR)
    cache.mkdir(parents=True, exist_ok=True)
    # The native reset/featurizer may compute and write layout-named pickle files.
    # Keep the lock file in place: unlinking it could split concurrent waiters.
    with (cache / f".{env.all_args.layout_name}.format-ablation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return env.reset()


def _delivery_metrics(env: Any) -> dict[str, Any]:
    """Use native team statistics even when the terminal observation is empty."""
    stats = env.gym_env.base_env.game_stats
    reward = float(sum(stats["cumulative_sparse_rewards_by_agent"]))
    return {
        "delivery_reward": reward,
        "deliveries": sum(len(events) for events in stats["soup_delivery"]),
        "delivery_success": reward > 0,
    }


def _selected_profile(args: argparse.Namespace) -> ModelProfile:
    profile = getattr(args, "selected_model_profile", None)
    if profile is None:
        # Also support existing callers of _run_case that construct a Namespace.
        profile = load_model_profile(
            getattr(args, "model_registry", DEFAULT_REGISTRY),
            getattr(args, "model_profile", None),
            check_environment=False,
        )
        args.selected_model_profile = profile
        args.model_profile = profile.name
    return profile


def _formatter_config(mode: str, profile: ModelProfile) -> str | None:
    return profile.formatter_config(mode)


def _make_agent(
    mode: str,
    trajectory_file: Path,
    args: argparse.Namespace,
) -> OvercookedFormatAgent:
    profile = _selected_profile(args) if mode != "only_jev" else None
    prompts = __import__("realtimegym.prompts.overcooked", fromlist=["unused"])
    is_reformat_mode = mode in {
        "fast_handoff",
        "fast_handoff_raw",
        "slow_handoff",
    }
    return OvercookedFormatAgent(
        prompts=prompts,
        file=str(trajectory_file),
        mode=mode,
        planning_model_config=str(profile.config_paths["planner"]) if profile else None,
        decision_model_config=(
            str(args.decision_model_config)
            if args.decision_provider == "qwen"
            else None
        ),
        formatter_model_config=_formatter_config(mode, profile) if profile else None,
        total_output_budget=args.total_output_budget,
        decision_budget=args.decision_budget,
        formatter_budget=args.formatter_budget,
        decision_observation_tokens=args.decision_observation_tokens,
        action_context_builder=(
            ActionContextBuilder("overcooked") if args.decision_provider == "qwen" else None
        ),
        decision_provider=args.decision_provider,
        jev_model_config=(
            str(args.jev_model_config)
            if args.decision_provider == "jev"
            else None
        ),
        formatter_system_prompt=getattr(
            args, "formatter_system_prompt", None
        )
        if is_reformat_mode
        else None,
        append_raw_plan=(
            getattr(args, "formatter_append_raw", False)
            if is_reformat_mode
            else False
        ),
        format_label=getattr(args, "format_label", None),
        planning_instruction=getattr(args, "planning_instruction", ""),
        planning_prompt_label=getattr(args, "planning_prompt_label", None),
        planning_instruction_position=getattr(
            args, "planning_instruction_position", "before_base"
        ),
        planning_policy=getattr(args, "planning_policy", None),
        planner_max_tokens=getattr(args, "planner_max_tokens", 4096),
        dynamic_planner_execution=getattr(args, "dynamic_planner_execution", "full"),
    )


@managed_case
def _run_case(
    mode: str,
    seed: int,
    output: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    profile = _selected_profile(args) if mode != "only_jev" else None
    formatter_role = (
        "slow_formatter" if mode == "slow_handoff" else "fast_formatter"
    ) if profile and profile.formatter_config(mode) else None
    model_info = {
        "dynamic_planner_execution": getattr(args, "dynamic_planner_execution", "full"),
        "planning_execution": execution_for(getattr(args, "planning_policy", None),
                                            getattr(args, "dynamic_planner_execution", "full"), mode != "only_jev"),
        **getattr(args, "batch_config_reference", {}),
        "game": "overcooked",
        # For only_jev these identify the experiment group, not a loaded model.
        "model_profile": profile.name if profile else (getattr(args, "model_profile", None) or "only_jev"),
        "model_registry": str(profile.registry if profile else getattr(args, "model_registry", DEFAULT_REGISTRY)),
        "planning_enabled": mode != "only_jev",
        "models": {
            "planner": profile.models["planner"] if profile else None,
            "formatter": profile.models[formatter_role] if formatter_role else None,
        },
    }
    case_dir = output / f"{mode}_seed{seed}"
    if case_dir.exists():
        raise RuntimeError(f"Refusing to reuse case directory {case_dir}")
    case_dir.mkdir(parents=True)
    agent = _make_agent(mode, case_dir / "trajectory.csv", args)
    version = {"E": 0, "M": 1, "H": 2}[args.difficulty]
    save_gifs = getattr(args, "save_trajectory_gifs", False)
    env, actual_seed, renderer = realtimegym.make(
        f"Overcooked-v{version}", seed=seed, render=save_gifs
    )
    config = {
        **model_info,
        "mode": mode,
        "game": "overcooked",
        "difficulty": args.difficulty,
        "environment_id": f"Overcooked-v{version}",
        "layout": env.all_args.layout_name,
        "environment_horizon": int(env.all_args.episode_length),
        "primary_metric": "delivery_reward",
        "seed_policy": "upstream_native",
        "input_seed": seed,
        "actual_seed": actual_seed,
        "max_steps": args.max_steps,
        "save_trajectory_gifs": save_gifs,
        "total_output_budget": args.total_output_budget if agent.planning_enabled else 0,
        "planner_budget": agent.planner_budget,
        "formatter_budget": agent.formatter_budget,
        "decision_budget": agent.decision_budget,
        "decision_observation_tokens": agent.decision_observation_tokens,
        "fresh_plan_each_timestep": agent.planning_enabled and agent.planning_policy in {None, "fresh"},
        "decision_provider": args.decision_provider,
        "format_label": getattr(args, "format_label", None) or mode,
        "custom_formatter_prompt": formatter_role is not None and bool(
            getattr(args, "formatter_system_prompt", None)
        ),
        "append_raw_plan": agent.append_raw_plan,
        "planning_prompt_label": agent.planning_prompt_label,
        "planning_instruction": agent.planning_instruction,
        "planning_instruction_position": agent.planning_instruction_position,
        "decision_budget_accounting": (
            "No planning-token budget; Jev actual usage is recorded separately."
            if not agent.planning_enabled else
            "model_completion_tokens"
            if args.decision_provider == "qwen"
            else f"{args.decision_budget}-token allocation reserved for "
            "comparability; Jev uses one System One Choice and exposes no "
            "comparable completion-token cap"
        ),
    }
    if args.decision_provider == "jev":
        config["decision_input"] = "prompt_state_and_all_actions"
    if agent.planning_policy is not None or not agent.planning_enabled:
        config.update({
            "planning_policy": agent.planning_policy,
            "planner_max_tokens": agent.planner_max_tokens,
            "planner_progress_budget": agent.planner_budget,
            "token_accounting": (
                "simulated_progress_plus_formatter_and_decision"
                if agent.planning_enabled else "jev_provider_usage_only"
            ),
            "replan_check_prompt_key": agent.replan_check_prompt_key,
            "replan_check_prompt": agent.replan_check_prompt,
        })
    _write_json(case_dir / "config.json", config)

    observation, done = _reset_environment(env)
    steps = 0
    cumulative_reward = float(env.reward)
    delivery = _delivery_metrics(env)
    frames = [_capture_frame(renderer, env)] if renderer is not None else []
    fallback_steps = 0
    context_rejections = 0
    output_token_totals = []
    budget_token_totals = []
    planning_records = []
    planner_token_totals = []
    formatter_token_totals = []
    decision_token_totals = []
    information_token_totals = []
    information_truncated_steps = 0
    jev_api_calls = 0
    jev_latency_totals = []
    handoff_present = 0
    handoff_at_start = 0
    complete_handoffs = 0
    grounded_handoffs = 0
    valid_target_handoffs = 0
    action_trace = []
    started = time.monotonic()
    with (case_dir / "steps.jsonl").open("w", encoding="utf-8") as trace, (
        case_dir / "environment.log"
    ).open("w", encoding="utf-8") as environment_log:
        while not done and steps < args.max_steps:
            before = time.monotonic()
            state_before = deepcopy(observation["state"])
            agent.observe(observation)
            agent.think()
            action = agent.act()
            if not isinstance(action, str) or len(action) != 1 or action not in agent.prompts.ALL_ACTIONS:
                raise ValueError(f"Invalid action {action!r} at step {steps}")
            previous_reward = cumulative_reward
            previous_delivery_reward = delivery["delivery_reward"]
            with contextlib.redirect_stdout(environment_log):
                observation, done, cumulative_reward, reset = env.step(action)
            agent.after_step(
                observation, action=action, done=done, reset=reset,
                has_next_step=steps + 1 < args.max_steps,
            )
            if agent.planning_policy is not None or not agent.planning_enabled:
                planning_records.append(deepcopy(agent.last_planning))
            reward_delta = float(cumulative_reward) - float(previous_reward)
            delivery = _delivery_metrics(env)
            if renderer is not None:
                frames.append(_capture_frame(renderer, env))
            fallback = agent.last_reactive_fallback
            fallback_steps += int(fallback is not None)
            context_rejections += int(
                fallback == "shared_context_rejected_action"
            )
            total_tokens = agent.logs["actual_total_output_tokens"][-1]
            output_token_totals.append(total_tokens)
            budget_tokens = (
                int(agent.last_planning["simulated_step_tokens"])
                if agent.planning_policy is not None else total_tokens
            )
            budget_token_totals.append(budget_tokens)
            planner_token_totals.append(agent.logs["model2_token_num"][-1])
            formatter_token_totals.append(
                int(agent.logs["formatter_token_num"][-1])
            )
            decision_token_totals.append(int(agent.logs["model1_token_num"][-1]))
            information_token_totals.append(
                int(agent.logs["plan_information_token_num"][-1])
            )
            information_truncated_steps += int(
                agent.logs["plan_information_truncated"][-1]
            )
            if args.decision_provider == "jev":
                jev_api_calls += int(agent.logs["jev_api_called"][-1])
                jev_latency_totals.append(
                    float(agent.logs["jev_latency_seconds"][-1])
                )
            handoff_present += int(agent.logs["fast_handoff_present"][-1])
            handoff_at_start += int(agent.logs["fast_handoff_at_start"][-1])
            complete_handoffs += int(agent.logs["complete_handoff"][-1])
            grounded_handoffs += int(agent.logs["grounded_handoff"][-1] is True)
            valid_target_handoffs += int(
                agent.logs["target_is_station"][-1]
            )
            action_trace.append(action)
            record = {
                "model_profile": model_info["model_profile"],
                "planning_enabled": agent.planning_enabled,
                "turn": steps,
                "state_before": state_before,
                "action": action,
                "reward": float(cumulative_reward),
                "reward_delta": reward_delta,
                **delivery,
                "delivery_reward_delta": delivery["delivery_reward"] - previous_delivery_reward,
                "done": bool(done),
                "reset": bool(reset),
                "raw_plan": agent.logs["model2_response"][-1],
                "planner_output_tokens": agent.logs["model2_token_num"][-1],
                "formatter_response": agent.logs["formatter_response"][-1],
                "formatter_output_tokens": agent.logs["formatter_token_num"][-1],
                "decision_information": agent.logs["plan_information"][-1],
                "decision_information_tokens": agent.logs[
                    "plan_information_token_num"
                ][-1],
                "decision_information_truncated": agent.logs[
                    "plan_information_truncated"
                ][-1],
                "fast_handoff_present": agent.logs[
                    "fast_handoff_present"
                ][-1],
                "fast_handoff_at_start": agent.logs[
                    "fast_handoff_at_start"
                ][-1],
                "complete_handoff": agent.logs["complete_handoff"][-1],
                "safe_entry_count": agent.logs["safe_entry_count"][-1],
                "safe_action_precision": agent.logs[
                    "safe_action_precision"
                ][-1],
                "safe_coordinate_accuracy": agent.logs[
                    "safe_coordinate_accuracy"
                ][-1],
                "safe_result_accuracy": agent.logs["safe_result_accuracy"][-1],
                "safe_actions_exact": agent.logs["safe_actions_exact"][-1],
                "safe_coordinates_accurate": agent.logs[
                    "safe_coordinates_accurate"
                ][-1],
                "safe_results_accurate": agent.logs[
                    "safe_results_accurate"
                ][-1],
                "target_coordinate": agent.logs["target_coordinate"][-1],
                "target_is_station": agent.logs[
                    "target_is_station"
                ][-1],
                "handoff_actions_valid": agent.logs["handoff_actions_valid"][-1],
                "route_actions_valid": agent.logs["route_actions_valid"][-1],
                "grounded_handoff": agent.logs["grounded_handoff"][-1],
                "decision_response": agent.logs["model1_response"][-1],
                "decision_output_tokens": agent.logs["model1_token_num"][-1],
                "decision_provider": args.decision_provider,
                "format_label": agent.format_label,
                "planning_prompt_label": agent.planning_prompt_label,
                "jev_api_called": (
                    agent.logs["jev_api_called"][-1]
                    if args.decision_provider == "jev"
                    else None
                ),
                "jev_selected_key": (
                    agent.logs["jev_selected_key"][-1]
                    if args.decision_provider == "jev"
                    else None
                ),
                "jev_latency_seconds": (
                    agent.logs["jev_latency_seconds"][-1]
                    if args.decision_provider == "jev"
                    else None
                ),
                "jev_confidence": (
                    agent.logs["jev_confidence"][-1]
                    if args.decision_provider == "jev"
                    else None
                ),
                "jev_probabilities": (
                    json.loads(agent.logs["jev_probabilities"][-1])
                    if args.decision_provider == "jev"
                    else None
                ),
                "jev_usage": (
                    json.loads(agent.logs["jev_usage"][-1])
                    if args.decision_provider == "jev"
                    else None
                ),
                "actual_total_output_tokens": total_tokens,
                "measured_model_output_tokens": total_tokens,
                "reactive_fallback": fallback,
                "think_seconds": time.monotonic() - before,
            }
            if args.decision_provider == "qwen":
                record["action_context"] = agent.last_action_context
            if agent.planning_policy is not None or not agent.planning_enabled:
                record.update(agent.last_planning)
            trace.write(json.dumps(record, ensure_ascii=False) + "\n")
            trace.flush()
            agent.log(cumulative_reward, reset)
            steps += 1
            print(
                f"{model_info['model_profile']}/{mode}/seed{seed} step={steps}/{args.max_steps} "
                f"action={action} reward={cumulative_reward} "
                f"delivery_reward={delivery['delivery_reward']} "
                f"model_tokens={total_tokens} "
                f"budget_tokens={budget_tokens}/{args.total_output_budget} "
                f"decision={args.decision_provider} "
                f"handoff={record['complete_handoff']} "
                f"grounded={record['grounded_handoff']} "
                f"think={record['think_seconds']:.1f}s",
                flush=True,
            )

    reached_cap = steps == args.max_steps and not done
    result = {
        **model_info,
        "completed": True,
        "mode": mode,
        "input_seed": seed,
        "actual_seed": actual_seed,
        "difficulty": args.difficulty,
        "environment_id": f"Overcooked-v{version}",
        "layout": env.all_args.layout_name,
        "environment_horizon": int(env.all_args.episode_length),
        "primary_metric": "delivery_reward",
        "seed_policy": "upstream_native",
        "steps": steps,
        "reward": float(cumulative_reward),
        **delivery,
        "truncated": reached_cap,
        "termination": (
            "environment_horizon" if done and steps >= env.all_args.episode_length else
            "environment_done" if done else "max_steps_truncation"
        ),
        "save_trajectory_gifs": save_gifs,
        "action_trace": "".join(action_trace),
        "reactive_fallback_steps": fallback_steps,
        "handoff_present_steps": handoff_present,
        "handoff_at_start_steps": handoff_at_start,
        "complete_handoff_steps": complete_handoffs,
        "valid_target_handoff_steps": valid_target_handoffs,
        "grounded_handoff_steps": (
            grounded_handoffs if args.decision_provider == "qwen" else None
        ),
        "mean_planner_output_tokens": nullable_mean(planner_token_totals),
        "mean_formatter_output_tokens": statistics.mean(formatter_token_totals),
        "mean_decision_output_tokens": statistics.mean(decision_token_totals),
        "mean_decision_information_tokens": statistics.mean(
            information_token_totals
        ),
        "decision_information_truncated_steps": information_truncated_steps,
        "jev_api_calls": jev_api_calls,
        "formatter_requests": steps if formatter_role else 0,
        "mean_jev_latency_seconds": (
            statistics.mean(jev_latency_totals) if jev_latency_totals else None
        ),
        "mean_actual_output_tokens": nullable_mean(output_token_totals),
        "max_actual_output_tokens": nullable_max(output_token_totals),
        "token_cap_violations": sum(
            value > args.total_output_budget for value in budget_token_totals
        ),
        "elapsed_seconds": time.monotonic() - started,
    }
    if args.decision_provider == "qwen":
        result["shared_context_rejected_action_steps"] = context_rejections
    if agent.planning_policy is not None or not agent.planning_enabled:
        replan_calls = sum(int(item["jev_replan_api_called"]) for item in planning_records)
        result.update({
            "planning_policy": agent.planning_policy,
            "replan_check_prompt_key": agent.replan_check_prompt_key,
            "planner_requests": sum(int(item["planner_started"]) for item in planning_records),
            "planner_reused_steps": (
                sum(not item["planner_started"] for item in planning_records)
                if agent.planning_enabled else 0
            ),
            "planner_discarded_tokens": sum(item["planner_discarded_tokens"] for item in planning_records),
            "mean_simulated_step_tokens": statistics.mean(budget_token_totals),
            "max_simulated_step_tokens": max(budget_token_totals),
            "jev_decision_api_calls": jev_api_calls,
            "jev_replan_api_calls": replan_calls,
            "jev_api_calls": jev_api_calls + replan_calls,
            "jev_replan_flags": sum(item["replan_flag"] == "REPLAN" for item in planning_records),
            "mean_jev_replan_latency_seconds": (
                sum(item["jev_replan_latency_seconds"] for item in planning_records) / replan_calls
                if replan_calls else None
            ),
        })
    if frames:
        frames[0].save(case_dir / "trajectory.gif", save_all=True,
                       append_images=frames[1:], duration=500, loop=0)
    result.update(agent.streaming_metrics(steps, sum(formatter_token_totals), sum(decision_token_totals)))
    _write_json(case_dir / "result.json", result)
    return result


def _aggregate(
    modes: list[str], results: list[dict[str, Any]]
) -> dict[str, Any]:
    validate_execution_group(results)
    groups = {
        (item["model_profile"], item.get("planning_policy"), item["difficulty"])
        for item in results
    }
    if len(groups) != 1:
        raise ValueError("Aggregate one model, planning policy, and difficulty at a time")
    aggregate = {}
    for mode in modes:
        cases = [item for item in results if item["mode"] == mode]
        total_steps = sum(item["steps"] for item in cases)
        aggregate[mode] = {
            "planning_enabled": mode != "only_jev",
            "episodes": len(cases),
            "primary_metric": "delivery_reward",
            "mean_delivery_reward": statistics.mean(item["delivery_reward"] for item in cases),
            "mean_deliveries": statistics.mean(item["deliveries"] for item in cases),
            "delivery_success_rate": statistics.mean(item["delivery_success"] for item in cases),
            "truncation_rate": statistics.mean(item["truncated"] for item in cases),
            "environment_horizon_rate": statistics.mean(item["termination"] == "environment_horizon" for item in cases),
            "mean_reward": statistics.mean(item["reward"] for item in cases),
            "mean_steps": statistics.mean(item["steps"] for item in cases),
            "complete_handoff_step_rate": (
                sum(item["complete_handoff_steps"] for item in cases) / total_steps
            ),
            "handoff_at_start_step_rate": (
                sum(item["handoff_at_start_steps"] for item in cases) / total_steps
            ),
            "valid_target_handoff_step_rate": (
                sum(item["valid_target_handoff_steps"] for item in cases)
                / total_steps
            ),
            "grounded_handoff_step_rate": (
                sum(item["grounded_handoff_steps"] for item in cases)
                / total_steps
                if all(item["grounded_handoff_steps"] is not None for item in cases)
                else None
            ),
            "grounded_given_complete_rate": (
                sum(item["grounded_handoff_steps"] for item in cases)
                / sum(item["complete_handoff_steps"] for item in cases)
                if all(item["grounded_handoff_steps"] is not None for item in cases)
                and sum(item["complete_handoff_steps"] for item in cases)
                else None
            ),
            "mean_planner_output_tokens": weighted_token_mean(cases, "mean_planner_output_tokens"),
            "mean_formatter_output_tokens": sum(
                item["mean_formatter_output_tokens"] * item["steps"]
                for item in cases
            )
            / total_steps,
            "mean_decision_output_tokens": sum(
                item["mean_decision_output_tokens"] * item["steps"]
                for item in cases
            )
            / total_steps,
            "mean_decision_information_tokens": sum(
                item["mean_decision_information_tokens"] * item["steps"]
                for item in cases
            )
            / total_steps,
            "decision_information_truncated_step_rate": sum(
                item["decision_information_truncated_steps"] for item in cases
            )
            / total_steps,
            "total_jev_api_calls": sum(item["jev_api_calls"] for item in cases),
            "total_formatter_requests": sum(item["formatter_requests"] for item in cases),
            "mean_jev_latency_seconds": (
                sum(
                    item["mean_jev_latency_seconds"] * item["steps"]
                    for item in cases
                    if item["mean_jev_latency_seconds"] is not None
                )
                / total_steps
                if any(
                    item["mean_jev_latency_seconds"] is not None for item in cases
                )
                else None
            ),
            "mean_actual_output_tokens": weighted_token_mean(cases, "mean_actual_output_tokens"),
            "total_token_cap_violations": sum(
                item["token_cap_violations"] for item in cases
            ),
            "total_reactive_fallback_steps": sum(
                item["reactive_fallback_steps"] for item in cases
            ),
        }
        if mode == "only_jev" or any(item.get("planning_policy") is not None for item in cases):
            aggregate[mode].update({
                "planning_policy": cases[0]["planning_policy"],
                "total_planner_requests": sum(item["planner_requests"] for item in cases),
                "total_planner_reused_steps": sum(item["planner_reused_steps"] for item in cases),
                "total_planner_discarded_tokens": sum(item["planner_discarded_tokens"] for item in cases),
                "total_jev_decision_api_calls": sum(item["jev_decision_api_calls"] for item in cases),
                "total_jev_replan_api_calls": sum(item["jev_replan_api_calls"] for item in cases),
                "total_jev_replan_flags": sum(item["jev_replan_flags"] for item in cases),
                "mean_simulated_step_tokens": sum(
                    item["mean_simulated_step_tokens"] * item["steps"] for item in cases
                ) / total_steps,
            })
    raw_by_seed = {
        item["input_seed"]: item for item in results if item["mode"] == "raw"
    }
    paired = []
    for item in results:
        if item["mode"] == "raw" or item["input_seed"] not in raw_by_seed:
            continue
        baseline = raw_by_seed[item["input_seed"]]
        paired.append(
            {
                "mode": item["mode"],
                "difficulty": item["difficulty"],
                "seed": item["input_seed"],
                "delivery_reward_delta_vs_raw": item["delivery_reward"] - baseline["delivery_reward"],
                "deliveries_delta_vs_raw": item["deliveries"] - baseline["deliveries"],
                "reward_delta_vs_raw": item["reward"] - baseline["reward"],
                "step_delta_vs_raw": item["steps"] - baseline["steps"],
                "delivery_success_delta_vs_raw": int(item["delivery_success"])
                - int(baseline["delivery_success"]),
            }
        )
    return {"by_mode": aggregate, "paired_vs_raw": paired}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-config-manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--model-registry", type=Path, default=DEFAULT_REGISTRY,
        help="Model-role registry; role config paths are relative to this YAML file.",
    )
    parser.add_argument(
        "--model-profile",
        help="Select one model profile; defaults to active_profile in the registry.",
    )
    parser.add_argument(
        "--modes", nargs="+",
        help="Defaults to five planning formats, plus only_jev when decision-provider is jev.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--difficulty", choices=["E", "M", "H"], default="E")
    # Upstream Overcooked setup_env sets episode_length=100.
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--save-trajectory-gifs", "--save_trajectory_gifs",
                        dest="save_trajectory_gifs", action="store_true", default=False)
    parser.add_argument("--no-save-trajectory-gifs", dest="save_trajectory_gifs", action="store_false")
    parser.add_argument(
        "--planning-policy", choices=sorted(PLANNING_POLICIES),
        help="Opt into token simulation: persistent, fresh, or dynamic (final short-horizon Jev checker). Omit for the legacy protocol.",
    )
    parser.add_argument("--planner-max-tokens", type=int, default=4096)
    parser.add_argument("--dynamic-planner-execution", choices=["full", "stream"], default="full",
                        help="Dynamic policies: full cached responses or cancellable streamed prefixes.")
    parser.add_argument(
        "--total-output-budget", type=int, default=1280,
        help="Per-step budget; with a planning policy, counts newly visible planner tokens plus formatter/decision, not cached API generation.",
    )
    parser.add_argument("--decision-budget", type=int, default=256)
    parser.add_argument("--formatter-budget", type=int, default=256)
    parser.add_argument(
        "--decision-observation-tokens", type=int,
        help="Planning-information input cap: default 1024 for legacy, at least 4608 for scheduled runs.",
    )
    parser.add_argument(
        "--formatter-system-prompt-file",
        type=Path,
        help=(
            "Advanced: override the formatter system prompt for reformat "
            "modes. The default five-format protocol leaves this unset."
        ),
    )
    parser.add_argument(
        "--formatter-append-raw",
        action="store_true",
        help=(
            "Advanced: append the raw slow-plan prefix after formatter output "
            "for reformat modes."
        ),
    )
    parser.add_argument(
        "--format-label",
        help="Optional audit label for a custom formatter format.",
    )
    parser.add_argument(
        "--planning-instruction-file",
        type=Path,
        help=(
            "Advanced: prepend a reusable process instruction to the slow "
            "planning prompt without replacing the base Overcooked task."
        ),
    )
    parser.add_argument(
        "--planning-prompt-label",
        help="Optional audit label for a custom slow-planning instruction.",
    )
    parser.add_argument(
        "--planning-instruction-position",
        choices=["before_base", "after_state"],
        default="before_base",
        help="Place a custom process instruction before the base task or after its current state.",
    )
    parser.add_argument(
        "--decision-provider",
        choices=["qwen", "jev"],
        default="qwen",
        help="Final action policy; Jev uses one native System One Choice per step.",
    )
    parser.add_argument(
        "--decision-model-config",
        type=Path,
        default=ROOT / "configs/local-qwen3-reactive.yaml",
        help="OpenAI-compatible decision config used with --decision-provider qwen.",
    )
    parser.add_argument(
        "--jev-model-config",
        type=Path,
        default=ROOT / "configs/jev.yaml",
        help="TypeSafe Jev config used with --decision-provider jev.",
    )
    parser.add_argument(
        "--skip-jev-preflight",
        action="store_true",
        help="Skip the Jev GET /models credential and connectivity check.",
    )
    args = parser.parse_args(argv)
    if args.modes is None:
        args.modes = DEFAULT_MODES + (["only_jev"] if args.decision_provider == "jev" else [])
    if args.planner_max_tokens <= 0:
        parser.error("planner-max-tokens must be positive")
    if args.planning_policy in DYNAMIC_PROMPT_KEYS and args.decision_provider != "jev":
        parser.error(f"--planning-policy {args.planning_policy} requires --decision-provider jev")
    if args.decision_observation_tokens is None:
        args.decision_observation_tokens = (
            max(4608, args.planner_max_tokens + args.formatter_budget + 256)
            if args.planning_policy is not None else 1024
        )
    if args.decision_observation_tokens <= 0:
        parser.error("decision-observation-tokens must be positive")
    if len(args.modes) != len(set(args.modes)):
        parser.error("modes must be unique")
    if any(mode not in FORMAT_MODES for mode in args.modes):
        parser.error(f"modes must be chosen from {sorted(FORMAT_MODES)}")
    if "only_jev" in args.modes and args.decision_provider != "jev":
        parser.error("only_jev requires --decision-provider jev")
    planning_enabled = args.modes != ["only_jev"]
    if planning_enabled and "raw" not in args.modes:
        parser.error("raw mode is required as the paired baseline")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("seeds must be unique")
    if any(not 0 <= seed <= 4294967295 for seed in args.seeds):
        parser.error("Overcooked seeds must be integers from 0 to 4294967295")
    if args.max_steps <= 0:
        parser.error("max-steps must be positive")
    if (
        args.decision_budget <= 0
        or args.formatter_budget <= 0
        or args.total_output_budget
        <= args.decision_budget + args.formatter_budget
    ):
        parser.error("Invalid output-token allocation")
    args.formatter_system_prompt = None
    if args.formatter_system_prompt_file is not None:
        try:
            args.formatter_system_prompt = (
                args.formatter_system_prompt_file.read_text(encoding="utf-8")
            )
        except OSError as exc:
            parser.error(str(exc))
        if not args.formatter_system_prompt.strip():
            parser.error("formatter system prompt file must not be empty")
        if not any(
            mode in {"fast_handoff", "fast_handoff_raw", "slow_handoff"}
            for mode in args.modes
        ):
            parser.error("formatter prompt override requires a reformat mode")
    if args.formatter_append_raw and not any(
        mode in {"fast_handoff", "fast_handoff_raw", "slow_handoff"}
        for mode in args.modes
    ):
        parser.error("--formatter-append-raw requires a reformat mode")
    args.planning_instruction = ""
    if args.planning_instruction_file is not None:
        try:
            args.planning_instruction = (
                args.planning_instruction_file.read_text(encoding="utf-8")
            ).strip()
        except OSError as exc:
            parser.error(str(exc))
        if not args.planning_instruction:
            parser.error("planning instruction file must not be empty")

    return args


def main() -> None:
    args = _parse_args()
    planning_enabled = args.modes != ["only_jev"]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    args.batch_config_reference = {}
    if args.batch_config_manifest is not None:
        try:
            args.batch_config_reference = read_snapshot_reference(
                args.batch_config_manifest,
                registry=args.model_registry, jev_config=args.jev_model_config,
            )
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Invalid batch configuration reference ({type(exc).__name__})")
    profile = None
    if planning_enabled:
        try:
            profile = load_model_profile(args.model_registry, args.model_profile)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.selected_model_profile = profile
        args.model_profile = profile.name
        print(f"模型配置组：{profile.name}；Planner：{profile.models['planner']['model']}", flush=True)
    else:
        args.model_profile = args.model_profile or "only_jev"
        print(f"实验分组：{args.model_profile}；仅 Jev 决策，不加载 Planner、Formatter 或 tokenizer。", flush=True)

    jev_public_config = None
    if args.decision_provider == "jev":
        try:
            jev_config = JevConfig.from_yaml(args.jev_model_config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        jev_public_config = jev_config.public_dict()
        if not args.skip_jev_preflight:
            models = JevClient(jev_config).check_connection()
            print("TypeSafe models: " + ", ".join(models), flush=True)

    output = args.output or (
        NEW_RUNS_ROOT
        / (
            f"overcooked-format-ablation-{args.model_profile}-{args.decision_provider}-"
            f"{datetime.now():%Y%m%d_%H%M%S}"
        )
    )
    output = output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.mkdir(parents=True)
    manifest = {
        "dynamic_planner_execution": args.dynamic_planner_execution,
        **args.batch_config_reference,
        "game": "overcooked",
        "environment_horizon": 100,
        "environment_id": f"Overcooked-v{ {'E': 0, 'M': 1, 'H': 2}[args.difficulty] }",
        "layout": cognitive_load_layout_mapping[args.difficulty],
        "primary_metric": "delivery_reward",
        "metric_definitions": {
            "delivery_reward": "Team sparse reward from native soup deliveries; primary comparison metric.",
            "reward": "Original environment cumulative reward for player 0, including shaping rewards.",
            "deliveries": "Native soup_delivery events for both players, including zero-score deliveries.",
            "delivery_success": "Positive cumulative team delivery_reward.",
        },
        "seed_policy": "upstream_native",
        "seed_note": "Input seed is passed unchanged. Layout follows difficulty; native script RNGs are preserved, including fixed internal seeds. Different input seeds do not imply different layouts.",
        "upstream_horizon_source": "https://github.com/SALT-NLP/RealtimeGym/blob/main/src/realtimegym/environments/overcooked.py",
        "save_trajectory_gifs": args.save_trajectory_gifs,
        **(profile.public_dict() if profile else {
            "model_profile": args.model_profile,
            "model_registry": str(args.model_registry.resolve()),
            "models": {"planner": None, "fast_formatter": None, "slow_formatter": None},
        }),
        "planning_enabled": planning_enabled,
        "planning_enabled_by_mode": {mode: mode != "only_jev" for mode in args.modes},
        "protocol": (
            "overcooked-fixed-planner-format-budget-jev-decision-v2"
            if args.decision_provider == "jev"
            else "overcooked-fixed-total-output-format-ablation-v1"
        ),
        "hypotheses": [
            "A strong prompt can move a structured handoff to the start of planner reasoning.",
            "Decision success differs across raw, reformatted, and combined information channels.",
        ],
        "modes": args.modes,
        "seeds": args.seeds,
        "difficulty": args.difficulty,
        "max_steps": args.max_steps,
        "budgets": {
            "total_output": args.total_output_budget,
            "measurable_model_output_cap": args.total_output_budget,
            "decision": args.decision_budget,
            "formatter": args.formatter_budget,
            "decision_observation": args.decision_observation_tokens,
            "jev_note": (
                "The decision allocation remains reserved so planner/formatter "
                "caps match the Qwen experiment. Jev exposes no comparable "
                "completion-token cap and is counted as one Choice call."
                if args.decision_provider == "jev"
                else None
            ),
        },
        "fresh_plan_each_timestep": planning_enabled and args.planning_policy in {None, "fresh"},
        "model": profile.models["planner"] if profile else None,
        "decision_provider": args.decision_provider,
        "decision_model": (
            jev_public_config
            if args.decision_provider == "jev"
            else {"config": str(args.decision_model_config.resolve())}
        ),
        "fast_formatter": profile.models["fast_formatter"] if profile else None,
        "slow_formatter": profile.models["slow_formatter"] if profile else None,
        "formatter_override": {
            "prompt_file": (
                str(args.formatter_system_prompt_file.resolve())
                if args.formatter_system_prompt_file is not None
                else None
            ),
            "append_raw_plan": args.formatter_append_raw,
            "format_label": args.format_label,
        },
        "planning_prompt_override": {
            "instruction_file": (
                str(args.planning_instruction_file.resolve())
                if args.planning_instruction_file is not None
                else None
            ),
            "prompt_label": args.planning_prompt_label,
            "position": args.planning_instruction_position,
        },
        "jev_substitution": (
            "OpenAI-compatible decision model"
            if args.decision_provider == "qwen"
            else None
        ),
    }
    if args.planning_policy is not None:
        manifest["protocol"] = (
            f"overcooked-token-simulated-format-{args.planning_policy}-{args.decision_provider}"
            + ("-v2" if args.decision_provider == "jev" else "-v1")
        )
        manifest["planning_policy"] = args.planning_policy
        manifest["planning_execution"] = execution_for(args.planning_policy, args.dynamic_planner_execution)
        if manifest["planning_execution"] == STREAM_EXECUTION:
            manifest["protocol"] += "-stream-v1"
            manifest["planner_usage_accounting"] = "per_request_usage_nullable; received_tokens_are_local_estimates"
        manifest["budgets"].update({
            "measurable_model_output_cap": None,
            "simulated_step_cap": args.total_output_budget,
            "planner_max_tokens": args.planner_max_tokens,
            "planner_progress_by_mode": {
                mode: (args.total_output_budget - args.decision_budget - (
                    args.formatter_budget if _formatter_config(mode, profile) else 0
                )) if mode != "only_jev" else 0 for mode in args.modes
            },
            "accounting_note": (
                "Streaming usage is settled per request; missing final usage is null. "
                "Received tokens are local estimates, not billing usage. The per-step budget "
                "counts newly visible planner tokens plus Formatter and decision allocations. "
                "Replan Choice usage is separate."
                if manifest["planning_execution"] == STREAM_EXECUTION else
                "API completion usage is charged once when generated, including discarded cache. "
                "Simulated progress uses the selected planner tokenizer on reconstructed thinking/content; "
                "provider token usage may differ. Formatter costs and the Jev decision reserve "
                "remain inside the per-step budget. Replan Choice calls are measured separately."
            ),
        })
        if planning_enabled and args.planning_policy in DYNAMIC_PROMPT_KEYS:
            prompts = __import__("realtimegym.prompts.overcooked", fromlist=["unused"])
            prompt_key, prompt = replan_prompt_for_policy(prompts, args.planning_policy)
            manifest["replan_check_prompt_key"] = prompt_key
            manifest["replan_check_prompt"] = prompt
    if "only_jev" in args.modes:
        manifest["only_jev"] = {
            "planning_enabled": False,
            "planner_budget": 0,
            "formatter_budget": 0,
            "decision_reserve": 0,
            "decision_information_tokens": 0,
            "replan_check_prompt_key": None,
            "policy_effect": "independent_repetition_label_only",
            "token_accounting": "jev_provider_usage_only",
        }
    if not planning_enabled:
        manifest["protocol"] = "overcooked-only-jev-v1"
        manifest["planning_execution"] = "disabled"
        manifest["budgets"].update({
            "total_output": 0, "measurable_model_output_cap": 0,
            "simulated_step_cap": 0, "planner_max_tokens": 0,
            "decision": 0, "formatter": 0, "decision_observation": 0,
            "jev_note": "No planning-token budget; Jev actual usage is recorded separately.",
            "accounting_note": "Jev provider usage only; planning policy labels independent repetitions.",
        })
    if args.decision_provider == "jev":
        manifest["decision_input"] = "prompt_state_and_all_actions"
    _write_json(output / "manifest.json", manifest)

    results = []
    for seed_index, seed in enumerate(args.seeds):
        print(
            f"[{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}] "
            f"模型={args.model_profile} 策略={args.planning_policy or 'legacy'} "
            f"seed={seed} 开始（{seed_index + 1}/{len(args.seeds)}）",
            flush=True,
        )
        rotation = seed_index % len(args.modes)
        ordered_modes = args.modes[rotation:] + args.modes[:rotation]
        for mode in ordered_modes:
            results.append(_run_case(mode, seed, output, args))
            _write_json(output / "partial_results.json", results)
    summary = {
        "manifest": manifest,
        "aggregate": _aggregate(args.modes, results),
        "results": results,
        "interpretation_limit": (
            "Compare team delivery_reward within the same model, policy, difficulty and input seed. "
            "Original reward includes shaping and is recorded separately. Horizon completion and "
            "max-steps truncation do not imply a scored delivery. Native script RNG behavior is preserved."
        ),
    }
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

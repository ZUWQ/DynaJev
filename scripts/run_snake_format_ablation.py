"""Compare Snake information formats with optional token-simulated planning."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import statistics
import time
import threading
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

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
    DYNAMIC_PROMPT_KEYS, FORMAT_MODES, PLANNING_POLICIES, SnakeFormatAgent,
    replan_prompt_for_policy,
)
from realtimegym.agents.jev import JevClient, JevConfig
from realtimegym.paths import NEW_RUNS_ROOT
from realtimegym.batch_config import (
    DEFAULT_SKILLBOOK, ROUND_PROTOCOL, completed_case, digest, file_digest,
    implementation_digest, load_skillbook, read_snapshot_reference, stable_config,
    write_json_atomic, write_skill_snapshot,
)
from realtimegym.model_profiles import DEFAULT_REGISTRY, ModelProfile, load_model_profile


DEFAULT_MODES = [
    "raw",
    "prompt_handoff",
    "fast_handoff",
    "fast_handoff_raw",
    "slow_handoff",
]


def _write_json(path: Path, value: Any) -> None:  # noqa: ANN401
    write_json_atomic(path, value)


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
) -> SnakeFormatAgent:
    profile = _selected_profile(args) if mode != "only_jev" else None
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    is_reformat_mode = mode in {
        "fast_handoff",
        "fast_handoff_raw",
        "slow_handoff",
    }
    return SnakeFormatAgent(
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
            ActionContextBuilder("snake") if args.decision_provider == "qwen" else None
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
        skill_fast_instruction=getattr(args, "skill_fast_instruction", ""),
        skill_slow_instruction=getattr(args, "skill_slow_instruction", ""),
        progress_callback=getattr(args, "progress_callback", None),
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
        **getattr(args, "skill_metadata", {"skills_enabled": False}),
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
    env, actual_seed, _ = realtimegym.make(
        f"Snake-v{version}", seed=seed, render=False
    )
    config = {
        **model_info,
        "mode": mode,
        "game": "snake",
        "difficulty": args.difficulty,
        "input_seed": seed,
        "actual_seed": actual_seed,
        "max_steps": args.max_steps,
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
        "skill_fast_instruction": getattr(args, "skill_fast_instruction", ""),
        "skill_slow_instruction": getattr(args, "skill_slow_instruction", "") if agent.planning_enabled else "",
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

    observation, done = env.reset()
    steps = 0
    cumulative_reward = 0.0
    food_collected = 0.0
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
            progress = getattr(args, "progress", None)
            if progress is not None:
                progress.update(step=steps + 1, stage="observe")
            before = time.monotonic()
            state_before = deepcopy(observation["state"])
            agent.observe(observation)
            agent.think()
            action = agent.act()
            if not isinstance(action, str) or len(action) != 1 or action not in "LRUD":
                raise ValueError(f"Invalid action {action!r} at step {steps}")
            previous_reward = cumulative_reward
            if progress is not None:
                progress.stage("environment_step")
            with contextlib.redirect_stdout(environment_log):
                observation, done, cumulative_reward, reset = env.step(action)
            agent.after_step(
                observation, action=action, done=done, reset=reset,
                has_next_step=steps + 1 < args.max_steps,
            )
            if agent.planning_policy is not None or not agent.planning_enabled:
                planning_records.append(deepcopy(agent.last_planning))
            reward_delta = float(cumulative_reward) - float(previous_reward)
            food_collected += max(0.0, reward_delta)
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
                agent.logs["target_is_positive_food"][-1]
            )
            action_trace.append(action)
            record = {
                **getattr(args, "skill_metadata", {"skills_enabled": False}),
                "model_profile": model_info["model_profile"],
                "planning_enabled": agent.planning_enabled,
                "turn": steps,
                "state_before": state_before,
                "action": action,
                "reward": float(cumulative_reward),
                "reward_delta": reward_delta,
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
                "target_lifespan": agent.logs["target_lifespan"][-1],
                "target_is_positive_food": agent.logs[
                    "target_is_positive_food"
                ][-1],
                "target_lifespan_accurate": agent.logs[
                    "target_lifespan_accurate"
                ][-1],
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
            if getattr(args, "use_skills", False):
                record.update({
                    "evidence_id": f"{args.skill_metadata['round_id']}/{model_info['model_profile']}/"
                                   f"{args.planning_policy}/{args.difficulty}/{mode}/seed{seed}/step{steps}",
                    "planning_prompt": agent.logs["model2_prompt"][-1],
                    "decision_prompt": agent.logs["model1_prompt"][-1],
                    "formatter_prompt": agent.logs["formatter_prompt"][-1],
                })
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
        "steps": steps,
        "reward": float(cumulative_reward),
        "food_collected": food_collected,
        "survival_success": reached_cap,
        "food_success": food_collected > 0,
        "combined_success": reached_cap and food_collected > 0,
        "termination": "max_steps_truncation" if reached_cap else "environment_done",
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
    result.update(agent.streaming_metrics(steps, sum(formatter_token_totals), sum(decision_token_totals)))
    result["artifact_sha256"] = {
        name: file_digest(case_dir / name)
        for name in ("config.json", "steps.jsonl", "trajectory.csv", "environment.log")
    }
    if result.get("planner_stream_records", 0):
        name = "trajectory.planner_stream.jsonl"
        result["artifact_sha256"][name] = file_digest(case_dir / name)
    _write_json(case_dir / "result.json", result)
    return result


def _aggregate(
    modes: list[str], results: list[dict[str, Any]]
) -> dict[str, Any]:
    validate_execution_group(results)
    aggregate = {}
    for mode in modes:
        cases = [item for item in results if item["mode"] == mode]
        total_steps = sum(item["steps"] for item in cases)
        aggregate[mode] = {
            "planning_enabled": mode != "only_jev",
            "episodes": len(cases),
            "survival_success_rate": statistics.mean(
                item["survival_success"] for item in cases
            ),
            "food_success_rate": statistics.mean(
                item["food_success"] for item in cases
            ),
            "combined_success_rate": statistics.mean(
                item["combined_success"] for item in cases
            ),
            "mean_reward": statistics.mean(item["reward"] for item in cases),
            "mean_food_collected": statistics.mean(
                item["food_collected"] for item in cases
            ),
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
            "mean_actual_output_tokens": nullable_mean(
                item["mean_actual_output_tokens"] for item in cases
            ),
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
                "seed": item["input_seed"],
                "reward_delta_vs_raw": item["reward"] - baseline["reward"],
                "step_delta_vs_raw": item["steps"] - baseline["steps"],
                "combined_success_delta_vs_raw": int(item["combined_success"])
                - int(baseline["combined_success"]),
            }
        )
    return {"by_mode": aggregate, "paired_vs_raw": paired}


class RunProgress:
    """Atomic worker progress; heartbeat reports the current stage, not a fake percentage."""
    def __init__(self, output: Path, args: argparse.Namespace, completed: int = 0) -> None:
        self.output = output
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.stage_started = time.monotonic()
        self.data = {
            **args.skill_metadata, "model_profile": args.model_profile,
            "planning_policy": args.planning_policy, "difficulty": args.difficulty,
            "status": "running", "dry_run": args.dry_run,
            "completed_episodes": completed, "total_episodes": len(args.seeds) * len(args.modes),
            "case": "", "step": 0, "stage": "initializing",
        }
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def update(self, **fields: Any) -> None:
        with self.lock:
            if fields.get("stage", self.data["stage"]) != self.data["stage"]:
                self.stage_started = time.monotonic()
            self.data.update(fields)
            self.data["stage_seconds"] = round(time.monotonic() - self.stage_started, 1)
            self.data["updated_at"] = datetime.now().astimezone().isoformat()
            _write_json(self.output / "progress.json", self.data)

    def stage(self, stage: str) -> None:
        self.update(stage=stage)

    def _heartbeat(self) -> None:
        while not self.stop_event.wait(10):
            self.update()
            with self.lock:
                d = self.data
                print(f"[{datetime.now():%H:%M:%S}] {d['model_profile']}/{d['planning_policy']} "
                      f"完成 {d['completed_episodes']}/{d['total_episodes']} | {d['case']} "
                      f"step={d['step']} | {d['stage']} 已等待 {d['stage_seconds']:.0f} 秒", flush=True)

    def __enter__(self) -> "RunProgress":
        self.update()
        self.thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.stop_event.set()
        self.thread.join()
        status = "failed" if exc_type else ("dry_run_complete" if self.data["dry_run"] else "completed")
        self.update(status=status, stage=status)


def _configure_skills(args: argparse.Namespace) -> None:
    args.skill_metadata = {"skills_enabled": False}
    args.skill_fast_instruction = args.skill_slow_instruction = ""
    args.skill_book = None
    if not args.use_skills:
        if args.skillbook is not None or args.skill_round_manifest is not None or args.resume:
            raise ValueError("--skillbook / --resume 需要 --use-skills")
        return
    if args.decision_provider != "jev":
        raise ValueError("技能模式需要 --decision-provider jev")
    if args.planning_instruction_file is not None:
        raise ValueError("技能模式不能同时指定 --planning-instruction-file")
    if args.round_index < 1:
        raise ValueError("round-index 必须是正整数")
    if args.resume and args.output is None:
        raise ValueError("--resume 必须指定 --output 原轮次目录")
    old = None
    if args.resume and args.output is not None and (args.output / "manifest.json").is_file():
        old = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
    path = args.skillbook
    if path is None:
        path = args.output / "skillbook.snapshot.json" if args.resume else DEFAULT_SKILLBOOK
    book = load_skillbook(path)
    args.skill_book = book
    args.skill_fast_instruction, args.skill_slow_instruction = book.fast, book.slow
    round_id = old["round_id"] if old else uuid4().hex
    if args.skill_round_manifest is not None:
        batch = json.loads(args.skill_round_manifest.read_text(encoding="utf-8"))
        if batch.get("protocol") != ROUND_PROTOCOL:
            raise ValueError("无效的技能轮次 manifest")
        if batch["compatibility"]["implementation_sha256"] != implementation_digest():
            raise ValueError("批次启动后实现代码或基础 prompt 已变化，请使用新轮次")
        if any(batch.get(key) != value for key, value in book.metadata.items()):
            raise ValueError("传入的技能与批次固定技能不一致")
        matrix = batch["matrix"]
        expected_formatter = matrix.get("advanced_prompt_sha256", {}).get("formatter_system_prompt")
        actual_formatter = digest(args.formatter_system_prompt) if args.formatter_system_prompt is not None else None
        if expected_formatter != actual_formatter:
            raise ValueError("Formatter prompt 与批次启动时的内容不一致，请使用新轮次")
        if (args.round_index != batch["round_index"] or args.dry_run != batch["dry_run"]
                or args.seeds != matrix["seeds"] or args.modes != matrix["modes"]
                or args.max_steps != matrix["max_steps"]
                or getattr(args, "dynamic_planner_execution", "full") != matrix.get("dynamic_planner_execution", "full")
                or args.model_profile not in matrix["model_profiles"]
                or args.planning_policy not in matrix["planning_policies"]
                or args.difficulty not in matrix["difficulties"]):
            raise ValueError("worker 参数与批次矩阵不一致")
        expected_output = args.skill_round_manifest.parent / args.model_profile / args.planning_policy / args.difficulty
        if args.output is None or args.output.resolve() != expected_output.resolve():
            raise ValueError("worker 输出目录与批次不一致")
        round_id = batch["round_id"]
    args.skill_metadata = {**book.metadata, "round_index": args.round_index, "round_id": round_id}


def _preview_case(mode: str, seed: int, output: Path, args: argparse.Namespace) -> None:
    """Use actual prompt constructors and initial state, without constructing any client."""
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    version = {"E": 0, "M": 1, "H": 2}[args.difficulty]
    env, actual_seed, _ = realtimegym.make(f"Snake-v{version}", seed=seed, render=False)
    observation, _ = env.reset()
    agent = object.__new__(SnakeFormatAgent)
    agent.mode = mode
    agent.planning_enabled = mode != "only_jev"
    agent.decision_provider = "jev"
    agent.planning_policy = args.planning_policy
    agent.planning_instruction = args.planning_instruction
    agent.planning_instruction_position = args.planning_instruction_position
    agent.skill_fast_instruction = args.skill_fast_instruction
    agent.skill_slow_instruction = args.skill_slow_instruction if agent.planning_enabled else ""
    agent._plan_origin_turn = observation["game_turn"]
    agent._plan_id = 1
    agent.append_raw_plan = args.formatter_append_raw
    placeholder_plan = "[DRY-RUN PLACEHOLDER: no planner was called]"
    placeholder_format = "[DRY-RUN PLACEHOLDER: no formatter was called]"
    planning = formatter = information = system = ""
    if agent.planning_enabled:
        base = prompts.state_to_description(observation["state"], mode="agile")
        reactive = base["reactive"]
        planning = agent._planning_prompt(base["planning"])
        if mode in {"fast_handoff", "fast_handoff_raw", "slow_handoff"}:
            formatter = agent._formatter_prompt(observation, placeholder_plan)
            system = args.formatter_system_prompt or agent.JEV_FORMATTER_PROMPT
        information = agent._plan_information(placeholder_plan, placeholder_format)
    else:
        reactive = prompts.state_to_description(observation["state"], mode="reactive")
    decision = agent._decision_prompt(reactive, information, observation["game_turn"])
    _write_json(output / "prompt_previews" / f"{mode}_seed{seed}.json", {
        **args.skill_metadata, "dry_run": True, "input_seed": seed, "actual_seed": actual_seed,
        "mode": mode, "state": observation["state"], "model_api_calls": 0,
        "note": "初始状态的 prompt 预览；规划/Formatter 内容为占位符，未运行游戏，不是实验结果。",
        "planning_prompt": planning, "formatter_system_prompt": system, "formatter_prompt": formatter,
        "decision_prompt": decision, "planning_information_cap": args.decision_observation_tokens,
        "replan_instructions": (replan_prompt_for_policy(prompts, args.planning_policy)[1]
                                if agent.planning_enabled and args.planning_policy in DYNAMIC_PROMPT_KEYS else None),
        "replan_original_planning_input": (planning if agent.planning_enabled and args.planning_policy in DYNAMIC_PROMPT_KEYS else None),
    })


def _only_initialization_files(output: Path) -> bool:
    """True only before any episode or model call could have been started."""
    names = {"manifest.json", "skillbook.snapshot.json"}
    return all(
        path.is_file() and not path.is_symlink() and (
            path.name in names or re.fullmatch(
                r"\.(?:manifest|skillbook\.snapshot)\.json\.[0-9a-f]{32}\.tmp", path.name
            )
        ) for path in output.iterdir()
    )


def _execute_run(args: argparse.Namespace, output: Path, manifest: dict[str, Any],
                 jev_config: JevConfig | None) -> None:
    # Source locations and temporary paths may change between attempts; effective
    # settings, source prompt text, code and the exact skill bytes must not.
    identity = stable_config(manifest)
    identity["formatter_prompt_sha256"] = digest(args.formatter_system_prompt)
    identity["planning_instruction_sha256"] = digest(args.planning_instruction)
    identity["implementation_sha256"] = implementation_digest()
    manifest["compatibility_sha256"] = digest(identity)
    existed = output.exists()
    if existed and not args.resume:
        raise ValueError(f"output already exists: {output}")
    if args.resume and not existed and args.skill_round_manifest is None:
        raise ValueError("要恢复的输出目录不存在")
    output.mkdir(parents=True, exist_ok=args.resume)
    with contextlib.ExitStack() as stack:
        # flock on the directory inode leaves no stale lock file after SIGKILL.
        lock_fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, lock_fd)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"该目录仍有进程运行：{output}") from None
        previous_path = output / "manifest.json"
        book_path = output / "skillbook.snapshot.json"
        if args.resume and previous_path.exists():
            previous = json.loads(previous_path.read_text(encoding="utf-8"))
            if previous.get("compatibility_sha256") != manifest["compatibility_sha256"]:
                raise ValueError("恢复配置与原运行不一致，请使用新的输出目录")
            if not book_path.exists():
                if not _only_initialization_files(output):
                    raise ValueError("技能快照缺失且已有运行记录，不能自动修复")
                # Earlier versions committed the manifest before the snapshot.
                # Its compatibility hash above must match the supplied book.
                write_skill_snapshot(book_path, args.skill_book)
            if load_skillbook(book_path).metadata != args.skill_book.metadata:
                raise ValueError("原目录的技能快照已变化")
        else:
            if existed and any(output.iterdir()) and not (
                args.resume and args.use_skills and _only_initialization_files(output)
            ):
                raise ValueError("目录含有运行记录但缺少 manifest，不能自动恢复")
            if args.skill_book is not None:
                if book_path.exists():
                    if load_skillbook(book_path).metadata != args.skill_book.metadata:
                        raise ValueError("初始化目录的技能快照与本次输入不一致")
                else:
                    write_skill_snapshot(book_path, args.skill_book)
            # The manifest is the initialization commit marker. No model client
            # or episode may start until it and the exact book are both committed.
            _write_json(previous_path, manifest)

        cases = []
        cached = {}
        for seed_index, seed in enumerate(args.seeds):
            rotation = seed_index % len(args.modes)
            for mode in args.modes[rotation:] + args.modes[:rotation]:
                cases.append((mode, seed))
                if args.resume:
                    expected = {**args.skill_metadata, "model_profile": args.model_profile,
                                "planning_policy": args.planning_policy, "difficulty": args.difficulty,
                                "mode": mode, "input_seed": seed}
                    result = completed_case(output / f"{mode}_seed{seed}", expected, args.max_steps)
                    if result is not None:
                        cached[(mode, seed)] = result
        attempt = output / "attempts" / uuid4().hex
        attempt.mkdir(parents=True)
        _write_json(attempt / "manifest.json", manifest)
        with RunProgress(output, args, len(cached)) as progress:
            args.progress = progress
            args.progress_callback = progress.stage
            if args.dry_run:
                (output / "prompt_previews").mkdir(exist_ok=True)
                for index, (mode, seed) in enumerate(cases, 1):
                    progress.update(case=f"{mode}/seed{seed}", stage="prompt_preview")
                    _preview_case(mode, seed, output, args)
                    print(f"预演 {index}/{len(cases)} | {mode}/seed{seed}；模型调用 0 次", flush=True)
                return
            if len(cached) != len(cases) and jev_config is not None and not args.skip_jev_preflight:
                progress.stage("jev_preflight")
                models = JevClient(jev_config).check_connection()
                print("TypeSafe models: " + ", ".join(models), flush=True)
            results = []
            finished = len(cached)
            for index, (mode, seed) in enumerate(cases, 1):
                if (mode, seed) in cached:
                    results.append(cached[(mode, seed)])
                    print(f"复用完整 episode {index}/{len(cases)} | {mode}/seed{seed}", flush=True)
                    continue
                case_dir = output / f"{mode}_seed{seed}"
                if case_dir.exists():
                    # Never resume inside an environment or append to a partial trajectory.
                    archive = output / "interrupted" / attempt.name
                    archive.mkdir(parents=True, exist_ok=True)
                    case_dir.rename(archive / case_dir.name)
                    print(f"中断单局已归档，从初始状态重跑：{mode}/seed{seed}", flush=True)
                label = (f"round_{args.round_index:03d}/V{args.skill_metadata['skill_version']}"
                         if args.use_skills else "NoSkill")
                print(f"[{label}] {args.model_profile}/{args.planning_policy}/{args.difficulty} "
                      f"episode {index}/{len(cases)} | {mode}/seed{seed}，已完成 {finished}/{len(cases)}", flush=True)
                progress.update(case=f"{mode}/seed{seed}", step=0, stage="initializing_episode")
                results.append(_run_case(mode, seed, output, args))
                finished += 1
                progress.update(completed_episodes=finished, stage="episode_complete")
                _write_json(output / "partial_results.json", results)
            summary = {
                "manifest": manifest, "aggregate": _aggregate(args.modes, results), "results": results,
                "interpretation_limit": (
                    "Skills are trained and rerun on the same A seeds; these results describe in-sample iteration, not held-out generalization."
                    if args.use_skills else
                    "Small deterministic pilot. Success rates are descriptive; use more seeds and full episodes for inferential claims."
                ),
            }
            _write_json(output / "partial_results.json", results)
            _write_json(output / "summary.json", summary)
            print(f"完成 {len(results)}/{len(cases)} 局；结果：{output / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path)
    skill_toggle = parser.add_mutually_exclusive_group()
    skill_toggle.add_argument("--use-skills", action="store_true")
    skill_toggle.add_argument("--no-skills", dest="use_skills", action="store_false")
    parser.set_defaults(use_skills=False)
    parser.add_argument("--skillbook", type=Path)
    parser.add_argument("--round-index", type=int, default=1)
    parser.add_argument("--skill-round-manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--batch-config-manifest", type=Path, help=argparse.SUPPRESS,
    )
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
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--difficulty", choices=["E", "M", "H"], default="H")
    parser.add_argument("--max-steps", type=int, default=15)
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
            "planning prompt without replacing the base Snake task."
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
    args = parser.parse_args()
    if args.dry_run and args.decision_provider != "jev":
        parser.error("--dry-run 当前用于 Jev 入口，请指定 --decision-provider jev")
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
    if any(seed < 0 or seed >= 32 for seed in args.seeds):
        parser.error("Snake seeds must be in [0, 31]")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("seeds must be unique")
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

    try:
        _configure_skills(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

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
    jev_config = None
    if args.decision_provider == "jev":
        try:
            jev_config = JevConfig.from_yaml(args.jev_model_config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        jev_public_config = jev_config.public_dict()

    output = args.output or (
        NEW_RUNS_ROOT
        / (
            f"snake-format-ablation-{args.model_profile}-{args.decision_provider}-"
            f"{datetime.now():%Y%m%d_%H%M%S}"
        )
    )
    output = output.resolve()
    manifest = {
        "dynamic_planner_execution": args.dynamic_planner_execution,
        **args.batch_config_reference,
        **args.skill_metadata,
        "dry_run": args.dry_run,
        **(profile.public_dict() if profile else {
            "model_profile": args.model_profile,
            "model_registry": str(args.model_registry.resolve()),
            "models": {"planner": None, "fast_formatter": None, "slow_formatter": None},
        }),
        "planning_enabled": planning_enabled,
        "planning_enabled_by_mode": {mode: mode != "only_jev" for mode in args.modes},
        "protocol": (
            "snake-fixed-planner-format-budget-jev-decision-v2"
            if args.decision_provider == "jev"
            else "snake-fixed-total-output-format-ablation-v1"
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
            f"snake-token-simulated-format-{args.planning_policy}-{args.decision_provider}"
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
            prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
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
        manifest["protocol"] = "snake-only-jev-v1"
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
    try:
        _execute_run(args, output, manifest, jev_config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

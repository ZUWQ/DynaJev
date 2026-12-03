"""Run a token-budget experiment, or inspect real prompt constructors offline."""
import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import realtimegym
from realtimegym.agents.format_ablation import FORMAT_MODES, REFORMAT_MODES, SnakeFormatAgent
from realtimegym.agents.freeway_format_ablation import FreewayFormatAgent
from realtimegym.agents.overcooked_format_ablation import OvercookedFormatAgent
from realtimegym.batch_config import load_skillbook

from ..wallclock.baselines import METHODS

ROOT = Path(__file__).resolve().parents[2]
GAMES = {
    "snake": ("Snake", SnakeFormatAgent, 32, 30),
    "freeway": ("Freeway", FreewayFormatAgent, 8, 30),
    "overcooked": ("Overcooked", OvercookedFormatAgent, 2**32, 60),
}
BUDGETS = (1024, 2048, 4096, 8192, 16384)


def resolve(args):
    if args.method:
        method = METHODS[args.method]
        policy, mode = method.policy, method.format
    elif args.policy or args.format:
        if not (args.policy and args.format):
            raise ValueError("Specify --policy and --format together for a custom ablation.")
        policy, mode = args.policy, args.format
    else:
        policy, mode = METHODS["dynajev"].policy, METHODS["dynajev"].format
    if args.skills != "none" and args.game != "snake":
        raise ValueError("V0/V1 skills are defined only for Snake.")
    env_id, _, n_seeds, cap = GAMES[args.game]
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < n_seeds for s in args.seeds):
        raise ValueError(f"{env_id} requires unique input seeds in 0..{n_seeds - 1}.")
    max_steps = args.max_steps if args.max_steps is not None else cap
    native_cap = 30 if args.game == "snake" else 100
    if not 1 <= max_steps <= native_cap or args.planner_max_tokens <= 0:
        raise ValueError(f"max steps must be in 1..{native_cap}; Planner generation cap must be positive.")
    formatter = args.step_tokens // 4
    decision = 256
    channel = (args.decision_observation_tokens if args.decision_observation_tokens is not None
               else max(4608, args.planner_max_tokens + formatter + decision))
    if channel <= 0:
        raise ValueError("Planning-information cap must be positive.")
    return policy, mode, max_steps, formatter, decision, channel


def preview(args, resolved):
    """Use the real game-specific prompt builders; model text is a placeholder."""
    policy, mode, max_steps, formatter, decision, channel = resolved
    env_name, agent_cls, _, _ = GAMES[args.game]
    version = {"E": 0, "M": 1, "H": 2}[args.difficulty]
    prompts = importlib.import_module("realtimegym.prompts." + args.game)
    book = load_skillbook(ROOT / "resources/skills" / f"snake-{args.skills}.json") if args.skills != "none" else None
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in args.seeds:
        env, actual_seed, _ = realtimegym.make(f"{env_name}-v{version}", seed=seed, render=False)
        observation, _ = env.reset()
        agent = object.__new__(agent_cls)
        agent.mode = mode
        agent.planning_enabled = mode != "only_jev"
        agent.decision_provider = "jev"
        agent.planning_policy = policy
        agent.planning_instruction, agent.planning_instruction_position = "", "before_base"
        agent.skill_fast_instruction = book.fast if book else ""
        agent.skill_slow_instruction = book.slow if book and agent.planning_enabled else ""
        agent._plan_origin_turn, agent._plan_id = observation["game_turn"], 1
        agent.append_raw_plan = False
        planning = formatted = information = system = None
        raw_placeholder = "[DRY-RUN PLACEHOLDER: no Planner was called]"
        format_placeholder = "[DRY-RUN PLACEHOLDER: no Formatter was called]"
        if agent.planning_enabled:
            base = prompts.state_to_description(observation["state"], mode="agile")
            reactive = base["reactive"]
            planning = agent._planning_prompt(base["planning"])
            if mode in REFORMAT_MODES:
                formatted = agent._formatter_prompt(observation, raw_placeholder)
                system = agent.JEV_FORMATTER_PROMPT
            information = agent._plan_information(raw_placeholder, format_placeholder)
        else:
            reactive = prompts.state_to_description(observation["state"], mode="reactive")
        data = {
            "dry_run": True, "model_api_calls": 0, "game": args.game, "policy": policy,
            "format": mode, "skills": args.skills, "input_seed": seed, "actual_seed": actual_seed,
            "difficulty": args.difficulty, "max_steps": max_steps, "step_tokens": args.step_tokens,
            "planner_max_tokens": args.planner_max_tokens,
            "formatter_budget": formatter if mode in REFORMAT_MODES else 0,
            "planner_progress_budget": 0 if not agent.planning_enabled else
                args.step_tokens - (formatter if mode in REFORMAT_MODES else 0),
            "decision_reserve": decision, "planning_information_cap": channel if agent.planning_enabled else 0,
            "planning_prompt": planning, "formatter_system_prompt": system,
            "formatter_prompt": formatted,
            "decision_prompt": agent._decision_prompt(reactive, information or "", observation["game_turn"]),
            "replan_instructions": prompts.REPLAN_CHECK_PROMPT if agent.planning_enabled and policy == "dynamic" else None,
            "state": observation["state"],
            "note": "Initial prompt preview only; placeholder model outputs are not experimental results.",
        }
        (args.output / f"{mode}_seed{seed}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(args.seeds)} offline prompt preview(s) to {args.output}")


def command(args, resolved):
    policy, mode, max_steps, formatter, decision, channel = resolved
    cmd = [sys.executable, str(ROOT / "scripts" / f"run_{args.game}_format_ablation.py"),
           "--decision-provider", "jev", "--model-profile", args.model_profile,
           "--planning-policy", policy, "--modes", mode,
           "--dynamic-planner-execution", args.planner_execution,
           "--difficulty", args.difficulty, "--max-steps", str(max_steps),
           "--total-output-budget", str(args.step_tokens + decision),
           "--formatter-budget", str(formatter), "--decision-budget", str(decision),
           "--planner-max-tokens", str(args.planner_max_tokens),
           "--decision-observation-tokens", str(channel),
           "--seeds", *map(str, args.seeds), "--output", str(args.output.resolve())]
    if args.model_registry:
        cmd += ["--model-registry", str(args.model_registry.resolve())]
    if args.jev_model_config:
        cmd += ["--jev-model-config", str(args.jev_model_config.resolve())]
    if args.game == "snake":
        if args.skills == "none":
            cmd += ["--no-skills"]
        else:
            cmd += ["--use-skills", "--skillbook", str(ROOT / "resources/skills" / f"snake-{args.skills}.json")]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("game", choices=GAMES)
    parser.add_argument("--method", choices=METHODS, help="Named paper-style method; default dynajev")
    parser.add_argument("--policy", choices=["persistent", "fresh", "dynamic"])
    parser.add_argument("--format", choices=sorted(FORMAT_MODES))
    parser.add_argument("--skills", choices=["none", "v0", "v1"], default="none")
    parser.add_argument("--difficulty", choices=["E", "M", "H"], help="Default H for Snake, E otherwise")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--step-tokens", type=int, choices=BUDGETS, default=2048)
    parser.add_argument("--planner-max-tokens", type=int, default=8192)
    parser.add_argument("--planner-execution", choices=["stream", "full"], default="full")
    parser.add_argument("--decision-observation-tokens", type=int)
    parser.add_argument("--model-profile", default="glm5_3_flash")
    parser.add_argument("--model-registry", type=Path)
    parser.add_argument("--jev-model-config", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New result or preview directory")
    parser.add_argument("--dry-run", action="store_true", help="Inspect prompts without model credentials, tokenizer or network")
    args = parser.parse_args()
    if args.difficulty is None:
        args.difficulty = "H" if args.game == "snake" else "E"
    if args.method and (args.policy or args.format):
        parser.error("--method cannot be combined with --policy/--format.")
    if args.output.exists():
        parser.error("--output must be a new directory.")
    try:
        resolved = resolve(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        preview(args, resolved)
    else:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        # The public runner uses its own source checkout, not a sibling private project.
        env.setdefault("DYNAJEV_ROOT", str(ROOT))
        raise SystemExit(subprocess.run(command(args, resolved), cwd=ROOT, env=env).returncode)


if __name__ == "__main__":
    main()

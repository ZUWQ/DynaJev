"""Run the five agreed functional episodes sequentially, with auditable logs.

This is token-clock validation, not a wall-clock benchmark or a statistical study.
Existing completed episodes in --output are retained; failed ones are not silently resumed.
"""
import argparse
import contextlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RTR_MODEL_DIR", str(Path(os.environ.get("DYNAJEV_RUNTIME_ROOT", ROOT)) / "models/Qwen3-14B-AWQ"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pygame
from PIL import Image
import realtimegym
from realtimegym.agents.agile import AgileThinker
from realtimegym.agents.planning import PlanningAgent
from realtimegym.agents.reactive import ReactiveAgent
from realtimegym.paths import NEW_RUNS_ROOT

CASES = [("freeway", "reactive"), ("freeway", "planning"), ("freeway", "agile"),
         ("snake", "agile"), ("overcooked", "agile")]


def run_case(game, mode, output, args):
    case_dir = output / f"{game}_{mode}"
    result_file = case_dir / "result.json"
    if result_file.exists():
        result = json.loads(result_file.read_text())
        if result.get("completed"):
            print(f"SKIP completed {game}/{mode}", flush=True)
            return result
        raise RuntimeError(f"Incomplete run exists at {case_dir}; use a new --output directory")
    case_dir.mkdir(parents=True, exist_ok=True)
    if (case_dir / "steps.jsonl").exists():
        raise RuntimeError(f"Partial run exists at {case_dir}; use a new --output directory")
    prompts = importlib.import_module(f"realtimegym.prompts.{game}")
    env, actual_seed, renderer = realtimegym.make(f"{game.capitalize()}-v0", seed=0, render=True)
    common = {"prompts": prompts, "file": str(case_dir / "trajectory.csv"), "time_unit": "token"}
    reactive_config = str(ROOT / "configs/local-qwen3-reactive.yaml")
    planning_config = str(ROOT / "configs/local-qwen3-planning.yaml")
    if mode == "reactive":
        agent = ReactiveAgent(**common, model1_config=reactive_config, internal_budget=args.reactive_budget)
    elif mode == "planning":
        agent = PlanningAgent(**common, model2_config=planning_config, skip_action=game != "overcooked")
    else:
        agent = AgileThinker(**common, model1_config=reactive_config,
                             model2_config=planning_config, internal_budget=args.reactive_budget)
    if hasattr(agent, "model1_config"):
        agent.model1_config["inference_parameters"]["max_tokens"] = args.reactive_budget
    if hasattr(agent, "model2_config"):
        agent.model2_config["inference_parameters"]["max_tokens"] = args.planning_max_tokens
    config = {"game": game, "mode": mode, "difficulty": "E", "input_seed": 0,
              "actual_seed": actual_seed, "time_unit": "token", "time_pressure": args.time_pressure,
              "reactive_budget": args.reactive_budget if mode != "planning" else 0,
              "planning_max_tokens": args.planning_max_tokens,
              "reactive_model": getattr(agent, "model1_config", None),
              "planning_model": getattr(agent, "model2_config", None)}
    (case_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.monotonic()
    obs, done = env.reset()
    frames = [Image.fromarray(pygame.surfarray.array3d(renderer.render(env)).swapaxes(0, 1))]
    steps, partial_steps, guidance_steps, fallback_steps = 0, 0, 0, 0
    try:
        with (case_dir / "steps.jsonl").open("w") as trace, (case_dir / "environment.log").open("w") as env_log:
            while not done:
                before = time.monotonic()
                agent.observe(obs)
                agent.think(timeout=args.time_pressure)
                action = agent.act()
                if not isinstance(action, str) or len(action) != 1 or action not in prompts.ALL_ACTIONS:
                    raise ValueError(f"Invalid action {action!r} at turn {obs['game_turn']}")
                visible = agent.logs.get("model2_response", [""])[-1]
                prompt = agent.logs.get("model1_prompt", [""])[-1]
                # Compare against the exact text injected into Agile's reactive prompt.
                injected = "\n".join("> " + line.strip() for line in agent.plan.split("\n")) if mode == "agile" else ""
                if mode == "agile" and visible:
                    assert injected in prompt, "Planning reference missing from reactive input"
                    guidance_steps += 1
                    if len(agent.gen_token) > max(0, agent.gen_accum):
                        partial_steps += 1
                fallback = agent.last_reactive_fallback
                fallback_steps += int(fallback is not None)
                record = {"turn": obs["game_turn"], "observation": obs["state_string"],
                          "action": action, "planning_origin_turn": agent.gen_turn,
                          "planning_visible_text": visible,
                          "planning_available_tokens": max(0, agent.gen_accum),
                          "planning_total_simulation_tokens": agent.gen_token_num,
                          "reactive_prompt": prompt, "reactive_fallback": fallback,
                          "think_seconds": time.monotonic() - before}
                with contextlib.redirect_stdout(env_log):
                    obs, done, reward, reset = env.step(action)
                record.update(reward=float(reward), reset=bool(reset), done=bool(done))
                trace.write(json.dumps(record, ensure_ascii=False) + "\n")
                trace.flush()
                agent.log(reward, reset)
                frames.append(Image.fromarray(pygame.surfarray.array3d(renderer.render(env)).swapaxes(0, 1)))
                steps += 1
                print(f"{game}/{mode} step={steps} action={action} reward={reward} "
                      f"think={record['think_seconds']:.1f}s partial_steps={partial_steps}", flush=True)
        result = {"completed": True, "game": game, "mode": mode, "steps": steps,
                  "reward": float(env.reward), "elapsed_seconds": time.monotonic() - started,
                  "guidance_steps": guidance_steps, "partial_guidance_steps": partial_steps,
                  "reactive_fallback_steps": fallback_steps,
                  "purpose": "functional_smoke_only_not_statistical_comparison"}
        frames[0].save(case_dir / "trajectory.gif", save_all=True, append_images=frames[1:], duration=500, loop=0)
        result_file.write_text(json.dumps(result, indent=2) + "\n")
        return result
    except Exception as exc:
        result_file.write_text(json.dumps({"completed": False, "game": game, "mode": mode,
                                          "steps": steps, "error": repr(exc)}, indent=2) + "\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=NEW_RUNS_ROOT / "local-smoke")
    parser.add_argument("--case", choices=[f"{g}/{m}" for g, m in CASES])
    parser.add_argument("--time-pressure", type=int, default=4096)
    parser.add_argument("--reactive-budget", type=int, default=1024)
    parser.add_argument("--planning-max-tokens", type=int, default=8192)
    args = parser.parse_args()
    if not 0 < args.reactive_budget <= args.time_pressure:
        parser.error("Require 0 < reactive budget <= environment budget")
    os.chdir(ROOT)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"upstream_commit": "3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b",
                "model": json.loads((ROOT / "local-model.json").read_text()),
                "git_diff": subprocess.check_output(["git", "diff"], text=True),
                "inference_mode": "sequential_single_model_token_clock"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    selected = [tuple(args.case.split("/"))] if args.case else CASES
    results = []
    for game, mode in selected:
        results.append(run_case(game, mode, args.output, args))
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

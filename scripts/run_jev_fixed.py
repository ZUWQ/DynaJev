"""Run Jev on a fixed, auditable three-game RealtimeGym setting."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame
from PIL import Image

import realtimegym
from realtimegym.agents.jev import JevAgent, JevClient, JevConfig
from realtimegym.paths import NEW_RUNS_ROOT

DIFFICULTY_VERSION = {"E": "0", "M": "1", "H": "2"}
SUPPORTED_GAMES = ("freeway", "snake", "overcooked")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_setting(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        setting = yaml.safe_load(handle)
    if not isinstance(setting, dict):
        raise ValueError("Fixed setting must be a YAML mapping")
    required = {
        "name",
        "games",
        "cognitive_load",
        "seeds",
        "repeat_times",
        "max_turns",
        "save_trajectory_gifs",
        "model_config",
    }
    missing = required - set(setting)
    if missing:
        raise ValueError("Fixed setting is missing: " + ", ".join(sorted(missing)))
    unknown_games = set(setting["games"]) - set(SUPPORTED_GAMES)
    if unknown_games:
        raise ValueError("Unsupported games: " + ", ".join(sorted(unknown_games)))
    if setting["cognitive_load"] not in DIFFICULTY_VERSION:
        raise ValueError("cognitive_load must be E, M, or H")
    if not setting["seeds"] or not all(
        isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0
        for seed in setting["seeds"]
    ):
        raise ValueError("seeds must be a non-empty list of nonnegative integers")
    for key in ("repeat_times", "max_turns"):
        value = setting[key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    return setting


def _resolve_from_setting(setting_path: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    root_candidate = ROOT / candidate
    if root_candidate.exists():
        return root_candidate
    return setting_path.parent / candidate


def _save_gif(frames: list[Image.Image], path: Path) -> None:
    if frames:
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=500,
            loop=0,
        )


def run_episode(
    *,
    game: str,
    raw_seed: int,
    repeat: int,
    setting: dict[str, Any],
    model_config: Path,
    output: Path,
) -> dict[str, Any]:
    case_dir = output / f"{game}_seed{raw_seed}_repeat{repeat}"
    result_path = case_dir / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("completed"):
            print(f"SKIP completed {case_dir.name}", flush=True)
            return result
        raise RuntimeError(
            f"Incomplete run exists at {case_dir}; choose a new output directory"
        )
    case_dir.mkdir(parents=True, exist_ok=True)
    request_log = case_dir / "trajectory.requests.jsonl"
    if request_log.exists():
        raise RuntimeError(
            f"Partial request log exists at {case_dir}; choose a new output directory"
        )

    version = DIFFICULTY_VERSION[setting["cognitive_load"]]
    render_enabled = bool(setting["save_trajectory_gifs"])
    env, actual_seed, renderer = realtimegym.make(
        f"{game.capitalize()}-v{version}", seed=raw_seed, render=render_enabled
    )
    prompts = importlib.import_module(f"realtimegym.prompts.{game}")
    agent = JevAgent(
        prompts=prompts,
        file=str(case_dir / "trajectory.csv"),
        game=game,
        model_config=str(model_config),
    )
    case_config = {
        "protocol": setting["name"],
        "policy": "jev_systemone_choice",
        "game": game,
        "cognitive_load": setting["cognitive_load"],
        "input_seed": raw_seed,
        "actual_seed": actual_seed,
        "repeat": repeat,
        "max_turns": setting["max_turns"],
        "action_calls_per_turn": 1,
        "clock_semantics": "one completed System One decision per environment turn",
        "decision_input": "prompt_state_and_all_actions",
        "model": agent.config.public_dict(),
    }
    (case_dir / "config.json").write_text(
        json.dumps(case_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    started = time.monotonic()
    obs, done = env.reset()
    frames: list[Image.Image] = []
    if renderer is not None:
        frame = pygame.surfarray.array3d(renderer.render(env)).swapaxes(0, 1)
        frames.append(Image.fromarray(frame))
    steps = 0
    try:
        while not done and steps < setting["max_turns"]:
            agent.observe(obs)
            agent.think()
            action = agent.act()
            if not isinstance(action, str) or action not in prompts.ALL_ACTIONS:
                raise ValueError(f"Invalid Jev action {action!r} at turn {obs['game_turn']}")
            obs, done, reward, reset = env.step(action)
            agent.log(reward, reset)
            steps += 1
            if renderer is not None:
                frame = pygame.surfarray.array3d(renderer.render(env)).swapaxes(0, 1)
                frames.append(Image.fromarray(frame))
            latency = (agent.last_call or {}).get("elapsed_seconds", 0.0)
            print(
                f"{game} seed={raw_seed} repeat={repeat} step={steps} "
                f"action={action} reward={reward} jev={latency:.3f}s",
                flush=True,
            )
        completed = bool(done)
        result = {
            "completed": completed,
            "game": game,
            "input_seed": raw_seed,
            "actual_seed": actual_seed,
            "repeat": repeat,
            "steps": steps,
            "reward": float(env.reward),
            "elapsed_seconds": time.monotonic() - started,
            "termination": "environment_done" if done else "max_turns_reached",
        }
        if renderer is not None:
            _save_gif(frames, case_dir / "trajectory.gif")
        result_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if not completed:
            raise RuntimeError(
                f"{case_dir.name} did not terminate within {setting['max_turns']} turns"
            )
        return result
    except Exception as exc:
        result_path.write_text(
            json.dumps(
                {
                    "completed": False,
                    "game": game,
                    "input_seed": raw_seed,
                    "repeat": repeat,
                    "steps": steps,
                    "error": repr(exc),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setting",
        type=Path,
        default=ROOT / "configs/jev-fixed-e-seed0.yaml",
    )
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--game", choices=SUPPORTED_GAMES)
    args = parser.parse_args()

    os.chdir(ROOT)
    setting_path = args.setting.resolve()
    setting = _load_setting(setting_path)
    model_config = (
        args.model_config.resolve()
        if args.model_config is not None
        else _resolve_from_setting(setting_path, setting["model_config"]).resolve()
    )
    output = (
        args.output.resolve()
        if args.output is not None
        else (NEW_RUNS_ROOT / (setting["name"] + "-prompt-only")).resolve()
    )
    output.mkdir(parents=True, exist_ok=True)

    jev_config = JevConfig.from_yaml(model_config)
    if not args.skip_preflight:
        models = JevClient(jev_config).check_connection()
        print("TypeSafe models: " + ", ".join(models), flush=True)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    selected_games = [args.game] if args.game else list(setting["games"])
    manifest = {
        "setting": setting,
        "setting_file": str(setting_path),
        "setting_sha256": _sha256(setting_path),
        "model": jev_config.public_dict(),
        "model_config_sha256": _sha256(model_config),
        "jev_agent_sha256": _sha256(
            ROOT / "src/realtimegym/agents/jev.py"
        ),
        "decision_input": "prompt_state_and_all_actions",
        "games": list(setting["games"]),
        "git_commit": commit,
        "note": (
            "Jev exposes neither a sampling seed nor a thinking budget. "
            "This fixes environment state, action protocol, and model version, "
            "not bitwise outputs."
        ),
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise RuntimeError(
                f"Manifest mismatch in {output}; use a new output directory"
            )
    else:
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    summary_path = output / "summary.json"
    result_by_case = {}
    if summary_path.exists():
        old_results = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(old_results, list):
            raise RuntimeError(f"Invalid existing summary at {summary_path}")
        for result in old_results:
            key = (result["game"], result["input_seed"], result["repeat"])
            result_by_case[key] = result
    for game in selected_games:
        for raw_seed in setting["seeds"]:
            for repeat in range(setting["repeat_times"]):
                result = run_episode(
                    game=game,
                    raw_seed=raw_seed,
                    repeat=repeat,
                    setting=setting,
                    model_config=model_config,
                    output=output,
                )
                result_by_case[(game, raw_seed, repeat)] = result
                results = list(result_by_case.values())
                summary_path.write_text(
                    json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
    results = list(result_by_case.values())
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

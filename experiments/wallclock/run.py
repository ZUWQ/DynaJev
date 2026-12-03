"""Run one independent Snake-H wall-clock episode (50 s per environment step)."""
import argparse
import asyncio
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from tokenizers import Tokenizer

from . import scheduler as wall
from .baselines import BaselineEpisode, METHODS, summary as baseline_summary
from .client import model_clients
from .inputs import ROOT, TEMPLATE_FILE, load_inputs, reset


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def make_episode(method_key, clients, config, templates, describe, tokenizer, glm_model, timing=None):
    inputs = dict(templates=templates, tokenizer=tokenizer, describe=describe, config=config,
                  timing=timing or wall.Timing(), glm_model=glm_model)
    if method_key == "dynajev":
        return wall.Episode(clients, **inputs)
    return BaselineEpisode(METHODS[method_key], clients, **inputs)


async def run(args):
    method = METHODS[args.method]
    config, templates, describe, skill_metadata = load_inputs(args.method, args.skills)
    config["max_steps"] = args.max_steps
    timing = wall.Timing()
    env, observation = reset(args.seed)
    metadata = {
        "protocol": "snake-h-wallclock-v1",
        "method": args.method,
        "planning_policy": method.policy,
        "format": method.format,
        "seed": args.seed,
        "actual_seed": args.seed + 8000,
        "difficulty": "H",
        "skills": args.skills,
        "skillbook_sha256": skill_metadata["skillbook_sha256"] if skill_metadata else None,
        "glm_model": args.glm_model if method.planner else None,
        "jev_model": wall.JEV_MODEL,
        "timing": asdict(timing),
        "snapshot_s": method.snapshot_at(timing),
        "request_template_sha256": sha256(TEMPLATE_FILE),
        "budgets": config,
        "planner_max_tokens": templates.get("planning", {}).get("max_tokens", 0),
        "formatter_max_tokens": templates.get("formatter", {}).get("max_tokens", 0),
    }
    if args.dry_run:
        metadata.update(status="dry_run", stages=sorted(method.stages),
                        initial_state=observation["state"],
                        initial_planning_prompt=describe(observation["state"], "agile")["planning"] if method.planner else None,
                        initial_reactive_prompt=describe(observation["state"], "reactive"),
                        checker_prompt=templates.get("replan", {}).get("questions", {}).get("replan", {}).get("instructions"))
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
            write_json(args.output / "preview.json", metadata)
        else:
            print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return
    # Validation and local file loading occur before starting an episode.
    load_dotenv(ROOT / ".env", override=False)
    tokenizer = None
    if method.planner:
        path = args.tokenizer or os.environ.get("DYNAJEV_WALLCLOCK_TOKENIZER")
        if not path:
            raise ValueError("A Planner run requires --tokenizer /path/to/tokenizer.json.")
        path = Path(path).expanduser()
        tokenizer = Tokenizer.from_file(str(path))
        metadata["tokenizer_sha256"] = sha256(path)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = args.output / "manifest.json"
    write_json(manifest, {**metadata, "status": "running"})
    try:
        async with model_clients(planning=method.planner) as clients:
            episode = make_episode(args.method, clients, config, templates, describe, tokenizer, args.glm_model, timing)
            with (args.output / "steps.jsonl").open("x", encoding="utf-8") as log:
                rows = await episode.play(env, observation, log)
            plans = episode.plan_log()
        result = (wall.summarize(rows, plans) if args.method == "dynajev"
                  else baseline_summary(rows, plans, config["planner_progress_budget"]))
        write_json(args.output / "planners.json", plans)
        write_json(args.output / "summary.json", result)
    except BaseException:
        write_json(manifest, {**metadata, "status": "interrupted"})
        raise
    write_json(manifest, {**metadata, "status": "completed"})
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default="dynajev")
    parser.add_argument("--skills", choices=["none", "v1"], default="none")
    parser.add_argument("--seed", type=int, choices=range(32), default=0)
    parser.add_argument("--max-steps", type=int, choices=range(1, 31), default=30, metavar="1..30")
    parser.add_argument("--glm-model", default=wall.GLM_MODEL)
    parser.add_argument("--tokenizer", type=Path, help="Local GLM tokenizer.json (not model weights)")
    parser.add_argument("--output", type=Path, help="A new result directory (required for live runs)")
    parser.add_argument("--dry-run", action="store_true", help="Inspect initial prompts and schedule without network access")
    args = parser.parse_args()
    if not args.dry_run and args.output is None:
        parser.error("Live runs require --output pointing to a new directory.")
    if args.output and args.output.exists():
        parser.error("--output must be a new directory.")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

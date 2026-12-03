"""Formatter-only token-budget ablation on Snake-Hard with fixed V1 skills."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

from realtimegym.agents.format_ablation import JEV_FORMATTER_SYSTEM_PROMPT
from realtimegym.agents.jev import JevClient, JevConfig, JevPolicy
from ..wallclock.client import PLANNING_CHANNEL, glm_payload, require_env
from ..wallclock.inputs import ROOT, TEMPLATE_FILE, load_inputs, reset
from ..wallclock.run import write_json, sha256


MODEL = "GLM-5.3-Flash"
STEP_TOKENS = 2048
HERE = Path(__file__).resolve()


def formatter_request(template, observation):
    body = glm_payload(template, MODEL, stream=False)
    original = template["messages"][0]["content"]
    if original != JEV_FORMATTER_SYSTEM_PROMPT:
        raise ValueError("Archived formatter prompt differs from the Snake source")
    # Omit only the references to converting, consulting and deriving a route from a slow plan.
    system = original.replace("Convert the supplied visible Snake plan into a", "Produce a").replace(
        "; use the\nvisible_slow_plan as strategic guidance and recheck it against that state.", "."
    ).replace("Derive ROUTE from the visible plan,", "Derive ROUTE,")
    if "plan" in system.lower() or body.get("reasoning_effort") != "low":
        raise ValueError("Unexpected formatter instructions or reasoning effort")
    body.update(max_tokens=STEP_TOKENS, messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(
            {"turn": observation["game_turn"], "state": observation["state"]},
            ensure_ascii=False, separators=(",", ":"),
        )},
    ])
    return body


def record(stream, **fields):
    stream.write(json.dumps(fields, ensure_ascii=False) + "\n")
    stream.flush()


def episode(seed, folder, glm, actor, cap=30):
    config, templates, describe, book = load_inputs("dynajev", "v1")
    env, obs = reset(seed)
    folder.mkdir()
    write_json(folder / "config.json", dict(
        mode="formatter_only", protocol="token_step", difficulty="H", input_seed=seed,
        actual_seed=8000 + seed, max_steps=cap, skill_version=1, skillbook_sha256=book["skillbook_sha256"],
        glm_model=MODEL, jev_model=actor.client.config.model, request_template_sha256=sha256(TEMPLATE_FILE),
        step_tokens=STEP_TOKENS, formatter_budget=STEP_TOKENS, formatter_max_retries=0,
        decision_reserve=config["decision_budget"], reasoning_effort="low", planning_enabled=False,
        implementation_sha256=hashlib.sha256(HERE.read_bytes()).hexdigest(),
    ))
    reward = food = 0.0
    actions = []
    complete = 0
    with (folder / "requests.jsonl").open("x") as audit, (folder / "steps.jsonl").open("x") as steps:
        for index in range(cap):
            body = formatter_request(templates["formatter"], obs)
            record(audit, step=index, stage="formatter", event="request", request=body)
            response = glm.post("chat/completions", json=body)
            response.raise_for_status()
            reply = response.json()
            record(audit, step=index, stage="formatter", event="response", response=reply)
            if reply.get("model", "").lower() != MODEL.lower():
                raise ValueError("Formatter model differs from the requested Flash model")
            choice = reply["choices"][0]
            handoff = choice["message"].get("content") or ""
            # Some compatible servers return inline thinking instead of a separate reasoning field.
            if "<think>" in handoff:
                _, closed, handoff = handoff.partition("</think>")
                if not closed:
                    handoff = ""
            usage = reply["usage"]["completion_tokens"]
            if not 0 <= usage <= STEP_TOKENS:
                raise ValueError("Formatter exceeded the step budget")
            prompt = (describe(obs["state"], mode="reactive") + PLANNING_CHANNEL
                      + "Use this bounded channel as strategic guidance, not as ground truth.\n" + handoff)
            try:
                action = actor.decide(observation=obs, reactive_prompt=prompt)
            finally:
                record(audit, step=index, stage="reactive", call=actor.last_call)
            following, done, new_reward, reset = env.step(action)
            food += max(0, new_reward - reward)
            reward = float(new_reward)
            actions.append(action)
            valid = handoff.strip().startswith("FAST_HANDOFF") and handoff.strip().endswith("END_FAST_HANDOFF")
            complete += int(valid)
            record(steps, step=index, turn=obs["game_turn"], state_before=json.loads(body["messages"][1]["content"])["state"],
                   action=action, reward=reward, done=bool(done), reset=bool(reset),
                   handoff=handoff, complete_handoff=valid, formatter_output_tokens=usage,
                   finish_reason=choice.get("finish_reason"),
                   simulated_step_tokens=usage + config["decision_budget"])
            print(f"{folder.parent.name} seed={seed} step={index+1} action={action} reward={reward}", flush=True)
            obs = following
            if done:
                break
    survived = len(actions) == cap and not done
    result = dict(input_seed=seed, completed=True, steps=len(actions), reward=reward, food_collected=food,
                  survival_success=survived, combined_success=survived and food > 0, food_success=food > 0,
                  action_trace="".join(actions), complete_handoff_steps=complete, formatter_requests=len(actions),
                  planner_requests=0, replan_requests=0)
    write_json(folder / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Snake seed indices (0..31)")
    parser.add_argument("--max-steps", type=int, choices=range(1, 31), default=30, metavar="1..30")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 32 for s in args.seeds):
        parser.error("Provide unique seeds in 0..31.")
    if args.output.exists():
        parser.error("Output must be a new directory.")
    if args.dry_run:
        _, templates, describe, book = load_inputs("dynajev", "v1")
        args.output.mkdir(parents=True)
        for seed in args.seeds:
            _, obs = reset(seed)
            write_json(args.output / f"seed-{seed}.json", {
                "dry_run": True, "formatter_request": formatter_request(templates["formatter"], obs),
                "initial_actor_prompt": describe(obs["state"], mode="reactive"),
                "skillbook_sha256": book["skillbook_sha256"],
            })
        return
    load_dotenv(ROOT / ".env", override=False)
    base = require_env("DYNAJEV_GLM53_FLASH_BASE_URL")
    key = require_env("DYNAJEV_GLM53_FLASH_API_KEY")
    # No hardcoded proxy; explicitly supplied proxy settings are optional.
    if os.environ.get("DYNAJEV_JEV_PROXY_URL"):
        os.environ["https_proxy"] = os.environ["DYNAJEV_JEV_PROXY_URL"]
    actor = JevPolicy(JevClient(JevConfig(
        api_key=require_env("TYPESAFE_API_KEY"),
        base_url=os.environ.get("DYNAJEV_JEV_BASE_URL", "https://api.typesafe.ai/v1"),
    )), "snake")
    args.output.mkdir(parents=True)
    with httpx.Client(base_url=base.rstrip("/") + "/", trust_env=False,
                      headers={"Authorization": "Bearer " + key}, timeout=600,
                      follow_redirects=False) as glm:
        results = [episode(seed, args.output / f"seed-{seed}", glm, actor, args.max_steps) for seed in args.seeds]
    write_json(args.output / "summary.json", results)


if __name__ == "__main__":
    main()

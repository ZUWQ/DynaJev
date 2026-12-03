"""Independent Snake-H inputs and archived-protocol template parameters."""
import json
from pathlib import Path

from realtimegym.prompts.snake import REPLAN_CHECK_PROMPT, state_to_description
from realtimegym.environments.snake import setup_env
from realtimegym.batch_config import load_skillbook

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_FILE = Path(__file__).with_name("request_templates.json")


def make_describer(book):
    from realtimegym.agents.format_ablation import SnakeFormatAgent
    from realtimegym.prompts.snake import state_to_description

    slow = SnakeFormatAgent._skill_block(book["instructions"]["slow"], "Slow")
    fast = SnakeFormatAgent._skill_block(book["instructions"]["fast"], "Fast")

    def describe(state, mode):
        base = state_to_description(state, mode=mode)
        if mode == "reactive":
            return base + fast
        if mode == "agile":
            return {"planning": base["planning"] + slow, "reactive": base["reactive"] + fast}
        raise ValueError(f"Unsupported Snake prompt mode {mode}")

    return describe


def load_inputs(method, skills):
    document = json.loads(TEMPLATE_FILE.read_text(encoding="utf-8"))
    entry = document["methods"][method]
    config, templates = entry["config"], entry["templates"]
    if "replan" in templates:
        if templates["replan"]["questions"]["replan"]["instructions"] != REPLAN_CHECK_PROMPT:
            raise ValueError("Wall-clock checker must match the public token-budget checker.")
    if skills == "none":
        return config, templates, state_to_description, None
    book_file = ROOT / "resources" / "skills" / f"snake-{skills}.json"
    book = load_skillbook(book_file)
    return config, templates, make_describer(json.loads(book_file.read_text(encoding="utf-8"))), book.metadata


def reset(seed):
    env, actual_seed, _ = setup_env(seed, "H")
    observation, done = env.reset()
    if done or actual_seed != 8000 + seed:
        raise ValueError("Unexpected initial Snake-Hard state.")
    return env, observation

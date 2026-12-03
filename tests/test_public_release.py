"""Public entry-point, final-checker and standalone wall-clock regressions."""
import asyncio
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from experiments.token_budget import run as token
from experiments.token_budget.formatter_only import formatter_request
from experiments.wallclock import scheduler as wall
from experiments.wallclock.baselines import METHODS, summary as baseline_summary
from experiments.wallclock.inputs import load_inputs, reset
from experiments.wallclock.run import make_episode
from realtimegym.agents.format_ablation import PLANNING_POLICIES, DYNAMIC_PROMPT_KEYS
from realtimegym.batch_config import load_skillbook
from realtimegym.prompts import snake, freeway, overcooked

ROOT = Path(__file__).resolve().parents[1]


def test_final_checker_fingerprints():
    assert PLANNING_POLICIES == {"persistent", "fresh", "dynamic"}
    assert DYNAMIC_PROMPT_KEYS == {"dynamic": "replan_check_prompt"}
    for module, digest in [
        (snake, "051a28391524893d350200bd2bf4da4b74d6e0f3bcba72f891dfa888ddf6da79"),
        (freeway, "2cbf3ec1b1b10f955d7765e410471479ee07ab4eb7bc5a2724088ff5d4eeef7e"),
        (overcooked, "d878b54ff9f63ce46efb7941e5d19d9f3df90a22cf9fec2715281ea56a7271db"),
    ]:
        assert hashlib.sha256(module.REPLAN_CHECK_PROMPT.encode()).hexdigest() == digest


@pytest.mark.parametrize("version", ["v0", "v1"])
def test_fixed_skillbook_instructions(version):
    path = ROOT / "resources/skills" / f"snake-{version}.json"
    doc = json.loads(path.read_text())
    book = load_skillbook(path)
    assert book.metadata["skill_version"] == int(version[1])
    assert len(book.metadata["skill_ids"]) == 5
    for role in ("fast", "slow"):
        assert getattr(book, role) == doc["instructions"][role]
        assert hashlib.sha256(getattr(book, role).encode()).hexdigest() == doc["provenance"]["evaluation_instruction_sha256"][role]


@pytest.mark.parametrize("game", token.GAMES)
@pytest.mark.parametrize("method", METHODS)
def test_public_token_preview(tmp_path, game, method):
    args = SimpleNamespace(game=game, method=method, policy=None, format=None,
        skills="v1" if game == "snake" else "none", difficulty="H" if game == "snake" else "E",
        seeds=[0], max_steps=None, planner_max_tokens=8192, step_tokens=2048,
        decision_observation_tokens=None, output=tmp_path / "preview")
    resolved = token.resolve(args)
    token.preview(args, resolved)
    spec = METHODS[method]
    j = json.loads((args.output / f"{spec.format}_seed0.json").read_text())
    assert j["model_api_calls"] == 0 and j["policy"] == spec.policy
    assert bool(j["planning_prompt"]) == spec.planner
    assert bool(j["formatter_prompt"]) == spec.formatter
    assert bool(j["replan_instructions"]) == spec.checker
    assert j["planner_progress_budget"] == (1536 if spec.formatter else 2048 if spec.planner else 0)


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(range(len(text))), offsets=[(i, i + 1) for i in range(len(text))])


@pytest.mark.parametrize("skills", ["none", "v1"])
@pytest.mark.parametrize("method", METHODS)
def test_wallclock_all_methods_with_mock_services(method, skills):
    spec = METHODS[method]
    config, templates, describe, _ = load_inputs(method, skills)
    config["max_steps"] = 2
    env, observation = reset(0)
    seen = []
    # Give the local CI scheduler generous headroom; production keeps the 50 s window.
    timings = wall.Timing(step_s=.50, formatter_at_s=.15, formatter_wait_s=.20,
                          lock_at_s=.45, checker_wait_s=.15)

    async def glm(request):
        p = json.loads(request.content)
        assert p["stream"] is True
        stage = "formatter" if p["messages"][0]["role"] == "system" else "planning"
        seen.append(stage)
        content = "FAST_HANDOFF\nSAFE: U\nEND_FAST_HANDOFF" if stage == "formatter" else "p" * 6000
        e = {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": "stop"}]}
        text = f"data: {json.dumps(e)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, text=text, headers={"Content-Type": "text/event-stream"})

    async def jev(request):
        p = json.loads(request.content)
        question_id, question = next(iter(p["questions"].items()))
        seen.append(question_id)
        if question_id == "action":
            choice = "move_up"
        else:
            assert question["instructions"] == snake.REPLAN_CHECK_PROMPT
            assert p["state"]["current_state"] != p["state"]["original_state"]
            assert p["state"]["executed_actions"]
            choice = "REPLAN"
        assert choice in question["criteria"]
        return httpx.Response(200, json={"answers": {question_id: {
            "type": "choice", "choice": choice, "probabilities": {choice: 1.0},
        }}})

    async def execute():
        async with httpx.AsyncClient(base_url="http://127.0.0.1/v1/", transport=httpx.MockTransport(glm)) as g:
            async with httpx.AsyncClient(base_url="http://127.0.0.1/v1/", transport=httpx.MockTransport(jev)) as j:
                ep = make_episode(method, (g,j), config, templates, describe, CharTokenizer(), wall.GLM_MODEL, timings)
                buf = io.StringIO()
                rows = await ep.play(env, observation, buf)
                return rows, ep.plan_log(), buf.getvalue()

    rows, plans, log = asyncio.run(execute())
    assert len(rows) == len(log.splitlines()) == 2
    assert all(r["actor"]["status"] == "ok" and r["action_fallback"] is None for r in rows)
    assert all(r["chosen_action"] == "U" for r in rows)
    assert ("planning" in seen) == spec.planner
    assert ("formatter" in seen) == spec.formatter
    assert seen.count("replan") == int(spec.checker)
    if spec.checker:
        assert rows[0]["checker"]["effective_choice"] == "REPLAN"
    if spec.planner:
        assert len(plans) == (2 if spec.policy in ("fresh", "dynamic") else 1)
    else:
        assert not plans
    result = wall.summarize(rows, plans) if method == "dynajev" else baseline_summary(rows, plans, config["planner_progress_budget"])
    assert result["steps"] == 2 and result["planner_requests"] == len(plans)


def test_formatter_only_input_has_no_planner():
    cfg, templates, _, _ = load_inputs("dynajev", "v1")
    _, observation = reset(0)
    req = formatter_request(templates["formatter"], observation)
    assert req["max_tokens"] == 2048 and req["stream"] is False
    assert "plan" not in req["messages"][0]["content"].lower()
    assert set(json.loads(req["messages"][1]["content"])) == {"turn", "state"}

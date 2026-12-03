"""Offline tests for the TypeSafe Jev integration."""

import io
import json
from http.client import RemoteDisconnected
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

import realtimegym
from realtimegym.agents import jev
from realtimegym.agents.jev import JevAgent, JevClient, JevConfig, JevError


class FakeJevClient:
    def __init__(self, selected_key):
        self.config = JevConfig(api_key="test-secret", base_url="https://example.test/v1")
        self.selected_key = selected_key
        self.last_request = None
        self.last_response = None

    def choose(self, *, state, instructions, criteria, question_id="action"):
        assert self.selected_key in criteria
        self.last_request = {
            "state": state,
            "model": self.config.model,
            "questions": {
                question_id: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }
        self.last_response = {
            "answers": {
                question_id: {
                    "type": "choice",
                    "choice": self.selected_key,
                    "confidence": 0.9,
                    "probabilities": {key: 1 / len(criteria) for key in criteria},
                }
            },
            "usage": {"input_tokens": 10},
        }
        return self.selected_key


class FailingJevClient(FakeJevClient):
    def choose(self, *, state, instructions, criteria, question_id="action"):
        self.last_request = {
            "state": state,
            "model": self.config.model,
            "questions": {question_id: {"criteria": criteria}},
        }
        raise RuntimeError("temporary failure")


def test_jev_config_resolves_key_without_exposing_it(tmp_path):
    path = tmp_path / "jev.yaml"
    path.write_text(
        "model: jev-1.13.0\n"
        "url: https://example.test/v1/\n"
        "api_key: ${TYPESAFE_API_KEY}\n"
        "request_timeout: 12\n"
    )
    config = JevConfig.from_yaml(path, {"TYPESAFE_API_KEY": "super-secret"})
    assert config.api_key == "super-secret"
    assert config.base_url == "https://example.test/v1"
    assert config.timeout == 12
    assert "super-secret" not in repr(config)
    assert "api_key" not in config.public_dict()


def test_jev_config_rejects_boolean_numeric_fields(tmp_path):
    path = tmp_path / "jev.yaml"
    path.write_text(
        "api_key: ${TYPESAFE_API_KEY}\n"
        "request_timeout: true\n"
        "max_retries: false\n"
    )
    with pytest.raises(ValueError, match="request_timeout"):
        JevConfig.from_yaml(path, {"TYPESAFE_API_KEY": "secret"})


@pytest.mark.parametrize(
    ("game", "env_id", "selected_key", "expected_action"),
    [
        ("freeway", "Freeway-v0", "move_up", "U"),
        ("snake", "Snake-v0", "move_up", "U"),
        ("overcooked", "Overcooked-v0", "interact", "I"),
    ],
)
def test_jev_maps_choice_to_game_action(
    tmp_path, game, env_id, selected_key, expected_action
):
    prompts = __import__(f"realtimegym.prompts.{game}", fromlist=["unused"])
    env, _, _ = realtimegym.make(env_id, seed=0, render=False)
    observation, _ = env.reset()
    client = FakeJevClient(selected_key)
    agent = JevAgent(
        prompts=prompts,
        file=str(tmp_path / f"{game}.csv"),
        game=game,
        model_config="unused.yaml",
        client=client,
    )
    agent.observe(observation)
    agent.think(timeout=999)
    assert agent.act() == expected_action
    assert client.last_request["state"] == {"game": game, "turn": 0}
    assert client.last_request["questions"]["action"]["instructions"][
        "reactive_prompt"
    ] == prompts.state_to_description(observation["state"], mode="reactive")
    assert agent.action_context_builder is None
    record = json.loads(
        (tmp_path / f"{game}.requests.jsonl").read_text().splitlines()[0]
    )
    assert record["action"] == expected_action
    assert "Authorization" not in json.dumps(record)
    assert "test-secret" not in json.dumps(record)
    assert "action_context" not in json.dumps(record)


def test_snake_keeps_all_choices_and_does_not_correct_reverse(tmp_path):
    prompts = __import__("realtimegym.prompts.snake", fromlist=["unused"])
    env, _, _ = realtimegym.make("Snake-v0", seed=0, render=False)
    observation, _ = env.reset()
    assert observation["state"]["snake_dir"] == "L"
    client = FakeJevClient("move_right")
    agent = JevAgent(
        prompts=prompts,
        file=str(tmp_path / "snake.csv"),
        game="snake",
        model_config="unused.yaml",
        client=client,
    )
    agent.observe(observation)
    agent.think()
    criteria = client.last_request["questions"]["action"]["criteria"]
    assert set(criteria) == {"move_left", "move_right", "move_up", "move_down"}
    assert all(set(option) == {"action", "meaning"} for option in criteria.values())
    assert agent.act() == "R"
    assert agent.last_reactive_fallback is None


def test_failed_call_is_still_audited(tmp_path):
    prompts = __import__("realtimegym.prompts.freeway", fromlist=["unused"])
    env, _, _ = realtimegym.make("Freeway-v0", seed=0, render=False)
    observation, _ = env.reset()
    agent = JevAgent(
        prompts=prompts,
        file=str(tmp_path / "failed.csv"),
        game="freeway",
        model_config="unused.yaml",
        client=FailingJevClient("move_up"),
    )
    agent.observe(observation)
    with pytest.raises(RuntimeError, match="temporary failure"):
        agent.think()
    record = json.loads((tmp_path / "failed.requests.jsonl").read_text())
    assert record["selected_key"] is None
    assert record["action"] is None
    assert record["error"] == "RuntimeError: temporary failure"
    assert record["request"]["state"]["turn"] == 0


def configured_retry_client():
    path = Path(__file__).resolve().parents[1] / "configs" / "jev.yaml"
    return JevClient(JevConfig.from_yaml(path, {"TYPESAFE_API_KEY": "test-secret"}))


def choice_response(question_id="action", selected="move_left"):
    return io.BytesIO(json.dumps({
        "answers": {
            question_id: {
                "type": "choice",
                "choice": selected,
                "probabilities": {selected: 1.0},
            }
        }
    }).encode("utf-8"))


@pytest.mark.parametrize("failures", [0, 1, 20])
@pytest.mark.parametrize(
    ("question_id", "selected", "criteria"),
    [
        ("action", "move_left", {"move_left": {}, "move_right": {}}),
        ("replan", "CONTINUE", {"CONTINUE": {}, "REPLAN": {}}),
    ],
)
def test_jev_retries_frozen_request_and_stops_on_success(
    monkeypatch, failures, question_id, selected, criteria
):
    client = configured_retry_client()
    calls, sleeps = [], []
    state = {"game": "snake", "turn": 1}

    def send(request, timeout):
        calls.append((request.full_url, request.data, timeout))
        if len(calls) <= failures:
            # Even caller-side mutation must not change the already serialized request.
            state["turn"] = 99
            raise URLError(OSError(101, "Network is unreachable"))
        return choice_response(question_id, selected)

    monkeypatch.setattr(jev, "urlopen", send)
    monkeypatch.setattr(jev.time, "sleep", sleeps.append)
    assert client.choose(
        state=state, instructions="Use the original plan.", criteria=criteria,
        question_id=question_id,
    ) == selected
    assert len(calls) == failures + 1
    assert sleeps == [30.0] * failures
    assert all(call == calls[0] for call in calls)
    assert calls[0][2] == 30
    assert json.loads(calls[0][1])["state"]["turn"] == 1
    assert client.last_request["state"]["turn"] == 1


def test_jev_raises_after_twenty_retries_without_returning_an_action(monkeypatch, caplog):
    client = configured_retry_client()
    calls, sleeps = [], []

    def send(request, timeout):
        calls.append(request.data)
        raise URLError(OSError(101, "Network is unreachable test-secret"))

    monkeypatch.setattr(jev, "urlopen", send)
    monkeypatch.setattr(jev.time, "sleep", sleeps.append)
    with pytest.raises(JevError, match="after 21 attempts") as error:
        client.choose(
            state={"turn": 1}, instructions="Keep this prompt.",
            criteria={"move_left": {}, "move_right": {}},
        )
    assert len(calls) == 21
    assert len(set(calls)) == 1
    assert sleeps == [30.0] * 20
    assert client.last_response is None
    assert "test-secret" not in str(error.value) + caplog.text
    assert "20/20" in caplog.text


@pytest.mark.parametrize(
    "failure",
    ["timeout", "wrapped_timeout", "os_error", "disconnected", "http_401",
     "http_429", "http_503", "invalid_json", "error_response", "invalid_choice"],
)
def test_jev_retries_api_failures_with_fixed_delay(monkeypatch, failure):
    client = configured_retry_client()
    calls, sleeps = [], []

    def send(request, timeout):
        calls.append(request.data)
        if len(calls) > 1:
            return choice_response()
        if failure == "timeout":
            raise TimeoutError()
        if failure == "wrapped_timeout":
            raise URLError(TimeoutError())
        if failure == "os_error":
            raise ConnectionResetError("Connection reset")
        if failure == "disconnected":
            raise RemoteDisconnected("Remote end closed connection")
        if failure.startswith("http_"):
            raise HTTPError(
                request.full_url, int(failure.split("_")[1]), "failure",
                {"retry-after": "1"}, io.BytesIO(b'{}'),
            )
        if failure == "invalid_json":
            return io.BytesIO(b'not JSON')
        if failure == "error_response":
            return io.BytesIO(b'{"error": "temporary failure"}')
        return choice_response(selected="unknown_action")

    monkeypatch.setattr(jev, "urlopen", send)
    monkeypatch.setattr(jev.time, "sleep", sleeps.append)
    assert client.choose(
        state={"turn": 1}, instructions="Choose the next move.",
        criteria={"move_left": {}, "move_right": {}},
    ) == "move_left"
    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert sleeps == [30.0]

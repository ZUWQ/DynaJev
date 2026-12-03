"""Regressions for local reasoning endpoints and token-clock visibility."""
import json
import queue
from types import SimpleNamespace

import httpx
from openai import APIConnectionError, BadRequestError, InternalServerError, OpenAI
import pytest
import yaml

from realtimegym.agents import base
from realtimegym.agents.base import BaseAgent, CompletionResponseError


def reply(
    content,
    reasoning=None,
    finish="stop",
    tokens=12,
    reasoning_field="reasoning_content",
):
    message = {"role": "assistant", "content": content}
    message[reasoning_field] = reasoning
    return {"id": "test", "created": 0, "model": "local", "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": tokens, "total_tokens": 10 + tokens}}


def make_agent(tmp_path, responses):
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        status, body = responses.pop(0)
        return httpx.Response(status, json=body)

    client = OpenAI(api_key="EMPTY", base_url="http://test/v1", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    agent = BaseAgent(SimpleNamespace(DEFAULT_ACTION="S", ALL_ACTIONS="UDLRSI"),
                      str(tmp_path / "trajectory.csv"), "token")
    agent.llm1 = agent.llm2 = client
    agent.model1 = agent.model2 = "local"
    agent.internal_budget = 32
    agent.model1_config = {"inference_parameters": {
        "max_tokens": 32, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}}
    agent.model2_config = {"inference_parameters": {"max_tokens": 100}}
    return agent, calls


def test_budget_forcing_preserves_mode_and_counts_extra_tokens(tmp_path):
    agent, calls = make_agent(tmp_path, [(200, reply("Move up", tokens=7)), (200, reply("U", tokens=1))])
    text, count = agent.reactive_inference([{"role": "user", "content": "play"}], 32)
    assert text.endswith("\\boxed{U}")
    assert count == 8
    assert len(calls) == 2
    assert all(call["chat_template_kwargs"]["enable_thinking"] is False for call in calls)
    assert agent.model1_config["inference_parameters"]["max_tokens"] == 32
    assert "messages" not in agent.model1_config["inference_parameters"]


def test_empty_budget_answer_uses_explicit_default(tmp_path):
    agent, calls = make_agent(tmp_path, [(200, reply("Move up"))] + [(200, reply(None))] * 3)
    text, _ = agent.reactive_inference([{"role": "user", "content": "play"}], 32)
    assert text.endswith("\\boxed{S}")
    assert agent.last_reactive_fallback == "budget_forcing_default"
    assert len(calls) == 4


def test_bad_context_fails_without_infinite_retries(tmp_path):
    agent, calls = make_agent(tmp_path, [(400, {"error": {"message": "context too long", "type": "invalid_request_error"}})])
    with pytest.raises(BadRequestError):
        agent.generate(agent.llm1, "local", [], {})
    assert len(calls) == 1


def test_truncated_thought_is_not_falsely_marked_finished(tmp_path):
    agent, _ = make_agent(tmp_path, [(200, reply(None, reasoning="Still considering", finish="length"))])
    text, _ = agent.generate(agent.llm2, "local", [], {})
    assert text == "<think>Still considering"
    assert "</think>" not in text


def test_vllm_reasoning_alias_is_not_mistaken_for_empty(tmp_path):
    response = reply(
        None,
        reasoning="Still considering",
        finish="length",
        tokens=32,
        reasoning_field="reasoning",
    )
    agent, _ = make_agent(tmp_path, [(200, response)])
    text, count = agent.generate(agent.llm2, "local", [], {})
    assert text == "<think>Still considering"
    assert count == 32


def test_reasoning_only_plan_continues_without_restarting(tmp_path):
    response = reply(
        None,
        reasoning="abcdefghij",
        finish="length",
        tokens=10,
        reasoning_field="reasoning",
    )
    agent, calls = make_agent(tmp_path, [(200, response)])
    agent.tokenizer = CharacterTokenizer()
    agent.internal_budget = 2
    first, _, _ = agent.planning_inference(
        [{"role": "user", "content": "plan"}], 5, 0
    )
    second, _, _ = agent.planning_inference([], 5, 1)
    assert first == "<th"
    assert second == "<think>a"
    assert agent.gen_text == "<think>abcdefghij"
    assert len(calls) == 1


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text)

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(tokens)


def test_planning_prefix_uses_same_clock_as_slicing(tmp_path):
    agent, calls = make_agent(tmp_path, [(200, reply("abcdefghij", tokens=2))])
    agent.tokenizer = CharacterTokenizer()
    agent.internal_budget = 2
    text, api_tokens, origin = agent.planning_inference([{"role": "user", "content": "plan"}], 5, 7)
    assert (text, api_tokens, origin) == ("abc", 2, 7)
    assert agent.gen_token_num == 10
    assert agent.gen_text  # Must not finish early because API usage was shorter.
    assert len(calls) == 1


def test_zero_visible_budget_does_not_slice_from_end(tmp_path):
    agent, _ = make_agent(tmp_path, [(200, reply("abcdefghij"))])
    agent.tokenizer = CharacterTokenizer()
    agent.internal_budget = 5
    text, _, _ = agent.planning_inference([{"role": "user", "content": "plan"}], 5, 0)
    assert text == ""


def test_usage_only_stream_chunk_does_not_crash(tmp_path):
    agent, _ = make_agent(tmp_path, [])
    agent.planning_queue = queue.Queue()
    agent.planning_queue.put(SimpleNamespace(choices=[], usage=SimpleNamespace(completion_tokens=42)))
    assert agent.get_planning_chunks() == ("", 42)


def test_streaming_reasoning_alias_is_supported(tmp_path):
    agent, _ = make_agent(tmp_path, [])
    agent.planning_queue = queue.Queue()
    delta = SimpleNamespace(reasoning="abc", content=None)
    agent.planning_queue.put(
        SimpleNamespace(
            choices=[SimpleNamespace(delta=delta)],
            usage=None,
        )
    )
    assert agent.get_planning_chunks() == ("<think>abc", 0)


def test_new_generic_tokenizer_class_loads_same_local_vocabulary(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer_path = tmp_path / "tokenizer"
    tokenizer_path.mkdir()
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "move": 1, "up": 2, "down": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens(["[SPECIAL]"])
    backend.save(str(tokenizer_path / "tokenizer.json"))
    (tokenizer_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "unk_token": "[UNK]",
        "extra_special_tokens": ["[SPECIAL]"],
    }))
    config_path = tmp_path / "planning.yaml"
    config_path.write_text(yaml.safe_dump({
        "model": "offline-test", "url": "https://example.test/v1", "api_key": "offline-key",
        "tokenizer": str(tokenizer_path), "tokenizer_local_files_only": True,
    }))
    agent = BaseAgent(SimpleNamespace(DEFAULT_ACTION="S"), str(tmp_path / "trace.csv"), "token")
    agent.config_model2(str(config_path))
    assert "[SPECIAL]" in agent.tokenizer.all_special_tokens
    for text in ("move up", "move down", "unknown", "[SPECIAL] move up"):
        ids = backend.encode(text, add_special_tokens=False).ids
        assert agent.tokenizer.encode(text, add_special_tokens=False) == ids
        assert agent.tokenizer.decode(ids, skip_special_tokens=False) == backend.decode(ids, skip_special_tokens=False)
    agent.llm2.close()


def test_tokenizer_compatibility_does_not_hide_other_loading_errors(monkeypatch, tmp_path):
    from realtimegym.agents import base

    config_path = tmp_path / "planning.yaml"
    config_path.write_text(yaml.safe_dump({
        "model": "offline-test", "url": "https://example.test/v1", "api_key": "offline-key",
        "tokenizer": str(tmp_path), "tokenizer_local_files_only": True,
    }))
    def invalid(*args, **kwargs):
        raise ValueError("Invalid tokenizer data")
    def forbidden(*args, **kwargs):
        pytest.fail("Unrelated loading errors must not trigger the compatibility loader")
    monkeypatch.setattr(base.AutoTokenizer, "from_pretrained", invalid)
    monkeypatch.setattr(base.PreTrainedTokenizerFast, "from_pretrained", forbidden)
    agent = BaseAgent(SimpleNamespace(DEFAULT_ACTION="S"), str(tmp_path / "trace.csv"), "token")
    with pytest.raises(ValueError, match="Invalid tokenizer data"):
        agent.config_model2(str(config_path))
    agent.llm2.close()


def retry_agent(tmp_path, handler, stage="planning", settings=None):
    client = OpenAI(
        api_key="offline-secret", base_url="https://offline.invalid/v1",
        max_retries=0, timeout=600,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    agent = BaseAgent(SimpleNamespace(DEFAULT_ACTION="L"), str(tmp_path / "trace.csv"), "token")
    client_name, config_name = {
        "planning": ("llm2", "model2_config"),
        "formatter": ("llm_formatter", "formatter_model_config"),
        "reactive": ("llm1", "model1_config"),
        "critic": ("llm_critic", "critic_model_config"),
    }[stage]
    setattr(agent, client_name, client)
    setattr(agent, config_name, {
        "max_retries": 20, "retry_base_delay": 30, "retry_max_delay": 30,
        "audit_requests": True, **(settings or {}),
    })
    return agent, client


@pytest.mark.parametrize("failures", [0, 1, 20])
def test_retry_freezes_request_and_stops_on_success(monkeypatch, tmp_path, failures):
    calls, waits = [], []
    messages = [{"role": "user", "content": "original planning prompt"}]
    params = {"max_tokens": 4096, "temperature": 0.3, "top_p": 0.8, "seed": 0,
              "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}

    def handler(request):
        calls.append(request.content)
        if len(calls) <= failures:
            raise httpx.ConnectError("offline failure offline-secret", request=request)
        return httpx.Response(200, json=reply("original plan"))

    def sleep(seconds):
        waits.append(seconds)
        messages[0]["content"] = "changed outside the request"
        params["max_tokens"] = 1
        params["extra_body"]["chat_template_kwargs"]["enable_thinking"] = False

    monkeypatch.setattr(base.time, "sleep", sleep)
    agent, client = retry_agent(tmp_path, handler)
    try:
        assert agent.generate(client, "offline-planner", messages, params) == ("original plan", 12)
        assert len(calls) == failures + 1
        assert len(set(calls)) == 1
        sent = json.loads(calls[0])
        assert sent["messages"][0]["content"] == "original planning prompt"
        assert sent["max_tokens"] == 4096
        assert sent["chat_template_kwargs"]["enable_thinking"] is True
        assert waits == [30] * failures
        text = (tmp_path / "trace.requests.jsonl").read_text()
        rows = [json.loads(line) for line in text.splitlines()]
        assert "offline-secret" not in text
        assert [r["attempt"] for r in rows] == list(range(1, failures + 2))
        assert [r["success"] for r in rows] == [False] * failures + [True]
        assert {r["call_id"] for r in rows} == {1}
        assert all(r["retry_delay_seconds"] == 30 for r in rows[:-1])
        assert rows[-1]["retry_scheduled"] is False
    finally:
        client.close()


def test_retry_exhaustion_raises_and_audits_all_twenty_one_attempts(monkeypatch, tmp_path):
    calls, waits = [], []

    def handler(request):
        calls.append(request.content)
        raise httpx.ConnectError("offline failure", request=request)

    monkeypatch.setattr(base.time, "sleep", waits.append)
    agent, client = retry_agent(tmp_path, handler)
    try:
        with pytest.raises(APIConnectionError):
            agent.generate(client, "offline", [{"role": "user", "content": "same"}], {})
        assert len(calls) == 21
        assert len(set(calls)) == 1
        assert waits == [30] * 20
        rows = [json.loads(line) for line in (tmp_path / "trace.requests.jsonl").read_text().splitlines()]
        assert len(rows) == 21 and not any(r["success"] for r in rows)
        assert rows[-1]["attempt"] == 21
        assert rows[-1]["retry_scheduled"] is False
        assert rows[-1]["retry_delay_seconds"] == 0
    finally:
        client.close()


@pytest.mark.parametrize("failure", [
    "timeout", "http_400", "http_401", "http_429", "http_503", "bad_json",
    "empty", "missing_choices", "missing_usage", "missing_message", "bad_usage",
])
def test_configured_retry_covers_transport_and_unusable_responses(monkeypatch, tmp_path, failure):
    calls, waits = [], []

    def handler(request):
        calls.append(request.content)
        if len(calls) > 1:
            return httpx.Response(200, json=reply("recovered"))
        if failure == "timeout":
            raise httpx.ReadTimeout("offline timeout", request=request)
        if failure.startswith("http_"):
            return httpx.Response(int(failure.split("_")[1]), json={"error": {"message": "offline error"}})
        if failure == "bad_json":
            return httpx.Response(200, content=b'not JSON', headers={"content-type": "application/json"})
        body = reply(None if failure == "empty" else "plan")
        if failure == "missing_choices":
            body["choices"] = []
        elif failure == "missing_usage":
            body.pop("usage")
        elif failure == "missing_message":
            body["choices"][0]["message"] = None
        elif failure == "bad_usage":
            body["usage"]["completion_tokens"] = None
        return httpx.Response(200, json=body)

    monkeypatch.setattr(base.time, "sleep", waits.append)
    agent, client = retry_agent(tmp_path, handler)
    try:
        assert agent.generate(client, "offline", [], {}) == ("recovered", 12)
        assert len(calls) == 2 and calls[0] == calls[1]
        assert waits == [30]
    finally:
        client.close()


@pytest.mark.parametrize("stage,delay", [("planning", 2), ("formatter", 7), ("reactive", 3), ("critic", 5)])
def test_each_client_reads_its_own_retry_policy(monkeypatch, tmp_path, stage, delay):
    calls, waits = [], []

    def handler(request):
        calls.append(request.content)
        return httpx.Response(503, json={"error": {"message": "offline failure"}})

    monkeypatch.setattr(base.time, "sleep", waits.append)
    agent, client = retry_agent(tmp_path, handler, stage, {
        "max_retries": 1, "retry_base_delay": delay, "retry_max_delay": delay,
    })
    try:
        with pytest.raises(InternalServerError) as error:
            agent.generate(client, "offline", [], {})
        assert error.value.status_code == 503
        assert len(calls) == 2
        assert waits == [delay]
        rows = [json.loads(line) for line in (tmp_path / "trace.requests.jsonl").read_text().splitlines()]
        assert {r["stage"] for r in rows} == {stage}
    finally:
        client.close()


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_configured_retry_accepts_budget_truncated_thinking(monkeypatch, tmp_path, field):
    calls, waits = [], []

    def handler(request):
        calls.append(request.content)
        return httpx.Response(200, json=reply(None, "still thinking", "length", 256, field))

    monkeypatch.setattr(base.time, "sleep", waits.append)
    agent, client = retry_agent(tmp_path, handler)
    try:
        assert agent.generate(client, "offline", [], {"max_tokens": 256}) == ("<think>still thinking", 256)
        assert len(calls) == 1 and waits == []
    finally:
        client.close()


@pytest.mark.parametrize("settings", [
    {"max_retries": True}, {"max_retries": -1}, {"max_retries": 21},
    {"retry_base_delay": float("nan")}, {"retry_max_delay": float("inf")},
    {"retry_base_delay": 31, "retry_max_delay": 30},
])
def test_invalid_retry_config_fails_before_sending(monkeypatch, tmp_path, settings):
    def handler(request):
        pytest.fail("Invalid retry config must not send a request")

    agent, client = retry_agent(tmp_path, handler, settings=settings)
    try:
        with pytest.raises(ValueError):
            agent.generate(client, "offline", [], {})
    finally:
        client.close()


def test_zero_retries_still_validates_response(monkeypatch, tmp_path):
    calls, waits = [], []

    def handler(request):
        calls.append(request.content)
        return httpx.Response(200, json=reply(None))

    monkeypatch.setattr(base.time, "sleep", waits.append)
    agent, client = retry_agent(tmp_path, handler, settings={"max_retries": 0})
    try:
        with pytest.raises(CompletionResponseError, match="empty completion"):
            agent.generate(client, "offline", [], {})
        assert len(calls) == 1 and waits == []
    finally:
        client.close()

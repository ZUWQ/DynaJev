"""Deterministic streaming tests: no paid model calls or external connections."""

import asyncio
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from realtimegym.agents import planning_stream, format_ablation
from realtimegym.agents.planning_stream import PlanningStream, PlanningStreamError, STREAM_EXECUTION
from .test_format_ablation import CharTokenizer, _scheduled_agent, _scheduled_observation, _scheduled_turn


def chunk(text=None, *, reasoning=None, finish=None, usage=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text, reasoning_content=reasoning),
                                 finish_reason=finish)],
        usage=None if usage is None else SimpleNamespace(completion_tokens=usage),
    )


class Gate:
    def __init__(self):
        self.opened = threading.Event()
        self.entered = threading.Event()

    async def wait(self):
        self.entered.set()
        while not self.opened.is_set():
            await asyncio.sleep(0.002)


class FakeStream:
    def __init__(self, items):
        self.items = items
        self.closed = False
        self.finished = threading.Event()

    async def __aiter__(self):
        for item in self.items:
            if isinstance(item, Gate):
                await item.wait()
            elif isinstance(item, Exception):
                raise item
            else:
                yield item
        self.finished.set()

    async def close(self):
        self.closed = True


class FakeProvider:
    def __init__(self, responses, header_gate=None):
        self.responses = iter(responses)
        self.calls = []
        self.clients = []
        self.header_gate = header_gate

    def client(self, **settings):
        provider = self

        class Client:
            def __init__(self):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
                self.closed = False
                self.settings = settings

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                self.closed = True

            async def create(self, **params):
                provider.calls.append(deepcopy(params))
                if provider.header_gate:
                    await provider.header_gate.wait()
                result = next(provider.responses)
                if isinstance(result, Exception):
                    raise result
                return result

        result = Client()
        self.clients.append(result)
        return result


@pytest.fixture
def streams():
    opened = []

    def make(provider, cap=8192, tokenizer=None, retries=0):
        result = PlanningStream(
            params={"model": "offline", "max_tokens": cap,
                    "messages": [{"role": "user", "content": "original state"}]},
            client_settings={"api_key": "test-secret"}, tokenizer=tokenizer or CharTokenizer(),
            cap=cap, retry_settings=(retries, 0, 0), configured_retries=True,
            client_factory=provider.client,
        )
        opened.append(result)
        result.start()
        return result

    yield make
    for stream in opened:
        stream.close("test_finished")


def test_first_prefix_does_not_wait_for_the_whole_response(streams):
    gate = Gate()
    response = FakeStream([chunk("A" * 2048), gate, chunk("B" * 6144), chunk(finish="length", usage=8192)])
    provider = FakeProvider([response])
    stream = streams(provider)
    assert stream.read_prefix(2048) == ("A" * 2048, 2048)
    assert not response.finished.is_set()
    assert not stream.exhausted()  # Empty currently available buffer is not EOS.
    assert provider.calls[0]["max_tokens"] == 8192
    assert provider.calls[0]["stream"] is True
    stream.close("jev_replan")
    assert response.closed and provider.clients[0].closed
    assert stream.snapshot()["api_output_tokens"] is None
    assert stream.snapshot()["attempts"][0]["status"] == "cancelled"


def test_continue_reads_the_same_request_and_counts_usage_once(streams):
    response = FakeStream([chunk("A" * 2048), chunk("B" * 2048), chunk(finish="length", usage=4096)])
    provider = FakeProvider([response])
    stream = streams(provider, cap=4096)
    assert stream.read_prefix(2048) == ("A" * 2048, 2048)
    assert stream.read_prefix(2048) == ("A" * 2048 + "B" * 2048, 2048)
    assert stream.exhausted()
    stream.close("planner_exhausted")
    assert len(provider.calls) == 1
    assert stream.snapshot()["api_output_tokens"] == 4096
    assert stream.snapshot()["unrevealed_received_tokens"] == 0


def test_cancel_while_waiting_for_response_headers(streams):
    gate = Gate()
    provider = FakeProvider([], header_gate=gate)
    stream = streams(provider)
    assert gate.entered.wait(2)
    stream.close("environment_done")
    assert provider.clients[0].closed
    assert not stream._thread.is_alive()
    stream.close("second_close_is_safe")


def test_intermediate_usage_is_not_mistaken_for_final_cost(streams):
    provider = FakeProvider([FakeStream([chunk("A" * 2048, usage=2048), Gate()])])
    stream = streams(provider)
    stream.read_prefix(2048)
    stream.close("jev_replan")
    record = stream.snapshot()
    assert record["api_output_tokens"] is None
    assert not record["usage_complete"]
    assert record["attempts"][0]["observed_usage_tokens"] == 2048


def test_usage_only_final_chunk_is_counted(streams):
    usage = SimpleNamespace(choices=[], usage=SimpleNamespace(completion_tokens=700))
    provider = FakeProvider([FakeStream([chunk("A" * 700), chunk(finish="stop"), usage])])
    stream = streams(provider)
    assert stream.read_prefix(2048)[0] == "A" * 700
    stream.close("planner_exhausted")
    assert stream.snapshot()["api_output_tokens"] == 700


@pytest.mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
def test_reasoning_and_content_match_nonstream_reconstruction(streams, reasoning_field):
    first = chunk()
    setattr(first.choices[0].delta, reasoning_field, "think")
    response = FakeStream([first, chunk("answer"), chunk(finish="stop", usage=10)])
    stream = streams(FakeProvider([response]))
    text = "<think>think\n</think>\nanswer"
    assert stream.read_prefix(2048) == (text, len(text))
    assert stream.exhausted()


def test_length_truncated_reasoning_stays_open(streams):
    stream = streams(FakeProvider([FakeStream([chunk(reasoning="partial"), chunk(finish="length", usage=7)])]))
    assert stream.read_prefix(2048)[0] == "<think>partial"


def test_cross_chunk_unicode_is_never_replaced_or_rewritten(streams):
    class ByteTokenizer:
        def encode(self, text, **kwargs):
            return list(text.encode())

        def decode(self, ids, **kwargs):
            return bytes(ids).decode(errors="replace")

    stream = streams(FakeProvider([FakeStream([chunk("中"), chunk("甲z"), chunk(finish="stop", usage=7)])]), tokenizer=ByteTokenizer())
    first, first_count = stream.read_prefix(4)
    second, second_count = stream.read_prefix(4)
    assert first == "中" and second == "中甲z"
    assert first_count <= 4 and second_count <= 4


def test_retry_before_publication_never_leaks_the_failed_prefix(streams):
    failed = FakeStream([chunk("unpublished"), httpx.ReadError("temporary test-secret")])
    success = FakeStream([chunk("B" * 2048), chunk(finish="stop", usage=2048)])
    provider = FakeProvider([failed, success])
    stream = streams(provider, retries=1)
    assert stream.read_prefix(2048)[0] == "B" * 2048
    stream.close("done")
    assert len(provider.calls) == 2 and provider.calls[0] == provider.calls[1]
    snapshot = stream.snapshot()
    assert snapshot["reported_output_tokens"] == 2048
    assert snapshot["api_output_tokens"] is None  # First attempt has no usage.
    assert "test-secret" not in json.dumps(snapshot)


def test_midstream_failure_after_publication_is_not_retried(streams):
    gate = Gate()
    provider = FakeProvider([FakeStream([chunk("A" * 2048), gate, httpx.ReadError("broken")])])
    stream = streams(provider, retries=2)
    assert stream.read_prefix(2048)[0] == "A" * 2048
    gate.opened.set()
    with pytest.raises(PlanningStreamError, match="broken"):
        stream.read_prefix(2048)
    assert len(provider.calls) == 1
    assert not stream.exhausted()


@pytest.mark.parametrize("items", [[], [chunk("partial")], [chunk(finish="stop", usage=0)],
                                  [chunk("x"), chunk(finish="content_filter")]])
def test_invalid_or_empty_stream_is_an_error(streams, items):
    stream = streams(FakeProvider([FakeStream(items)]))
    with pytest.raises(PlanningStreamError):
        stream.read_prefix(2048)


@pytest.mark.parametrize("policy", ["dynamic"])
@pytest.mark.parametrize("mode", ["raw", "prompt_handoff", "fast_handoff", "fast_handoff_raw", "slow_handoff"])
@pytest.mark.parametrize("step_tokens", [1024, 2048, 4096, 8192, 16384])
def test_dynamic_agent_uses_configured_budget_and_cancels_old_plan(
    monkeypatch, tmp_path, policy, mode, step_tokens,
):
    gate1, gate2 = Gate(), Gate()
    provider = FakeProvider([
        FakeStream([chunk("A" * (step_tokens * 2)), gate1]),
        FakeStream([chunk("B" * step_tokens), gate2]),
    ])
    monkeypatch.setattr(planning_stream, "AsyncOpenAI", provider.client)
    agent, jev, calls = _scheduled_agent(monkeypatch, tmp_path, mode=mode, policy=policy,
                                         flags=["CONTINUE", "REPLAN"])
    agent.dynamic_planner_execution = "stream"
    agent.planning_execution = STREAM_EXECUTION
    agent.total_output_budget = step_tokens + 256
    agent.formatter_budget = step_tokens // 4 if mode in format_ablation.REFORMAT_MODES else 0
    agent.planner_budget = step_tokens - agent.formatter_budget
    agent.planner_max_tokens = step_tokens * 4
    try:
        first = _scheduled_turn(agent, 0)
        second = _scheduled_turn(agent, 1)
        assert first["planner_visible_tokens"] == agent.planner_budget
        assert second["planner_visible_tokens"] == 2 * agent.planner_budget
        assert first["plan_id"] == second["plan_id"]
        assert second["next_plan_reason"] == "jev_replan"
        assert len(provider.calls) == 1
        assert provider.clients[0].closed
        third = _scheduled_turn(agent, 2, has_next_step=False)
        assert third["plan_id"] == first["plan_id"] + 1
        assert third["plan_origin_turn"] == 2
        assert agent.plan == "B" * agent.planner_budget
        assert len(provider.calls) == 2
        assert all(call["max_tokens"] == step_tokens * 4 for call in provider.calls)
        for request in jev.requests:
            if request["question_id"] == "replan":
                assert len(request["state"]["visible_slow_plan"]) <= 2 * agent.planner_budget
        assert all(row["cap"] == agent.formatter_budget for row in calls if row["model"] == "formatter")
        assert not any(row["model"] == "planner" for row in calls)
        assert third["simulated_step_tokens"] <= agent.total_output_budget
        metrics = agent.streaming_metrics(3, 0, 0)
        assert metrics["planner_api_requests"] == 2
        assert metrics["planner_usage_unknown_requests"] == 2
        assert metrics["mean_actual_output_tokens"] is None
        assert len(agent._stream_records) == 2
    finally:
        agent.close()


def test_agent_continues_after_buffer_is_temporarily_empty(monkeypatch, tmp_path):
    gate = Gate()
    provider = FakeProvider([FakeStream([chunk("A" * 1024), gate, chunk("B" * 1024), chunk(finish="stop", usage=2048)])])
    monkeypatch.setattr(planning_stream, "AsyncOpenAI", provider.client)
    agent, _, _ = _scheduled_agent(monkeypatch, tmp_path, policy="dynamic", flags=["CONTINUE"])
    agent.planning_execution = STREAM_EXECUTION
    try:
        first = _scheduled_turn(agent, 0)
        assert first["next_plan_reason"] is None
        gate.opened.set()
        second = _scheduled_turn(agent, 1, has_next_step=False)
        assert second["plan_id"] == first["plan_id"]
        assert agent.plan == "A" * 1024 + "B" * 1024
        assert agent.streaming_metrics(2, 0, 0)["total_planner_output_tokens"] == 2048
    finally:
        agent.close()


@pytest.mark.parametrize("transition, reason", [({"done": True}, "environment_done"),
    ({"reset": True}, "environment_reset"), ({"has_next_step": False}, "max_steps")])
def test_streaming_boundaries_cancel_without_replan_call(monkeypatch, tmp_path, transition, reason):
    provider = FakeProvider([FakeStream([chunk("A" * 2048), Gate()])])
    monkeypatch.setattr(planning_stream, "AsyncOpenAI", provider.client)
    agent, client, _ = _scheduled_agent(monkeypatch, tmp_path, policy="dynamic")
    agent.planning_execution = STREAM_EXECUTION
    try:
        row = _scheduled_turn(agent, 0, **transition)
        assert row["next_plan_reason"] == reason
        assert not any(r["question_id"] == "replan" for r in client.requests)
        assert agent._plan_stream is None and provider.clients[0].closed
    finally:
        agent.close()


def test_short_finished_stream_restarts_even_after_continue(monkeypatch, tmp_path):
    provider = FakeProvider([FakeStream([chunk("A" * 700), chunk(finish="stop", usage=700)]),
                             FakeStream([chunk("B" * 700), chunk(finish="stop", usage=700)])])
    monkeypatch.setattr(planning_stream, "AsyncOpenAI", provider.client)
    agent, _, _ = _scheduled_agent(monkeypatch, tmp_path, policy="dynamic", flags=["CONTINUE"])
    agent.planning_execution = STREAM_EXECUTION
    try:
        first = _scheduled_turn(agent, 0)
        second = _scheduled_turn(agent, 1, has_next_step=False)
        assert first["next_plan_reason"] == "planner_exhausted"
        assert first["planner_visible_tokens"] == 700
        assert second["plan_id"] != first["plan_id"]
        assert agent.streaming_metrics(2, 0, 0)["mean_planner_output_tokens"] == 700
    finally:
        agent.close()


def test_case_exception_cancels_a_live_planner(streams):
    provider = FakeProvider([FakeStream([chunk("A" * 2048), Gate()])])
    stream = streams(provider)

    class Agent:
        def close(self):
            stream.close("case_closed")

    @planning_stream.managed_case
    def run():
        planning_stream.register_case_agent(Agent())
        stream.read_prefix(2048)
        raise RuntimeError("formatter or Jev failed")

    with pytest.raises(RuntimeError, match="formatter or Jev"):
        run()
    assert provider.clients[0].closed and not stream._thread.is_alive()


@pytest.mark.parametrize("failed_log", ["planner_stream", "requests"])
def test_failed_audit_does_not_record_the_closed_plan_twice(monkeypatch, tmp_path, failed_log):
    provider = FakeProvider([FakeStream([chunk("A" * 2048), Gate()])])
    monkeypatch.setattr(planning_stream, "AsyncOpenAI", provider.client)
    agents = []

    @planning_stream.managed_case
    def run():
        agent, _, _ = _scheduled_agent(monkeypatch, tmp_path, policy="dynamic")
        agents.append(agent)
        agent.planning_execution = STREAM_EXECUTION

        def fail_audit(*args, **kwargs):
            raise OSError("injected audit write failure")

        if failed_log == "requests":
            monkeypatch.setattr(agent, "_audit_completion", fail_audit)
        else:
            original_open = Path.open
            target = Path(agent.file).with_suffix(".planner_stream.jsonl")

            def open_log(path, *args, **kwargs):
                if path == target:
                    fail_audit()
                return original_open(path, *args, **kwargs)

            monkeypatch.setattr(Path, "open", open_log)
        _scheduled_turn(agent, 0, has_next_step=False)

    with pytest.raises(OSError, match="injected audit write failure"):
        run()
    agent = agents[0]
    assert provider.clients[0].closed
    assert len(agent._stream_records) == 1
    assert agent._plan_stream is None
    assert agent.last_planning["next_plan_reason"] == "max_steps"
    agent.close()
    if failed_log == "requests":
        rows = Path(agent.file).with_suffix(".planner_stream.jsonl").read_text().splitlines()
        assert len(rows) == 1


@pytest.mark.parametrize("original", [None, ValueError("initial failure"), SystemExit(143)])
def test_cleanup_failure_preserves_original_error_and_closes_other_agents(original, caplog):
    closed = []

    class Agent:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def close(self):
            closed.append(self.name)
            if self.fail:
                raise OSError("injected cleanup failure")

    @planning_stream.managed_case
    def run():
        planning_stream.register_case_agent(Agent("first"))
        planning_stream.register_case_agent(Agent("second", fail=True))
        if original is not None:
            raise original

    with pytest.raises(type(original) if original is not None else OSError) as caught:
        run()
    if original is not None:
        assert caught.value is original
        assert "injected cleanup failure" in caplog.text
    assert closed == ["second", "first"]
    assert planning_stream._case_agents.get() is None


def test_retokenized_tail_never_rewrites_an_exposed_prefix(streams):
    class MergeTokenizer(CharTokenizer):
        def encode(self, text, **kwargs):
            return [-1, *map(ord, text[5:])] if text.startswith("hello") else list(map(ord, text))

        def decode(self, ids, **kwargs):
            return "".join("hello" if value == -1 else chr(value) for value in ids)

    gate = Gate()
    stream = streams(FakeProvider([FakeStream([chunk("hell"), gate, chunk("o!"), chunk(finish="stop", usage=2)])]),
                     tokenizer=MergeTokenizer())
    assert stream.read_prefix(4) == ("hell", 4)
    gate.opened.set()
    text, newly_visible = stream.read_prefix(4)
    assert text == "hello!" and 0 <= newly_visible <= 4
    assert stream.exhausted()


def test_huggingface_decoder_cleanup_cannot_truncate_stream_progress(streams):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    text = "I ' m thinking . Keep  two spaces ! 现在继续规划。\n" * 200
    backend = Tokenizer(models.BPE(unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator([text], trainers.BpeTrainer(
        vocab_size=350, special_tokens=["[UNK]"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    ))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, clean_up_tokenization_spaces=True)
    ids = tokenizer.encode(text, add_special_tokens=False)
    assert tokenizer.decode(ids) != text
    stream = streams(FakeProvider([FakeStream([chunk(text), chunk(finish="stop", usage=len(ids))])]),
                     tokenizer=tokenizer, cap=max(8192, len(ids)))
    first, count = stream.read_prefix(128)
    assert count == 128
    assert first == tokenizer.decode(ids[:128], clean_up_tokenization_spaces=False)
    second, count = stream.read_prefix(128)
    assert count == 128 and second.startswith(first)


def check_native_stream_case(offline, arguments, monkeypatch, tmp_path, policy, mode):
    runner, _, _ = offline
    provider = FakeProvider([FakeStream([chunk("P" * 4096), Gate()]) for _ in range(3)])
    monkeypatch.setattr(planning_stream, "AsyncOpenAI", provider.client)
    args = arguments(runner, "--planning-policy", policy, "--dynamic-planner-execution", "stream",
                     "--max-steps", "2", "--modes", *dict.fromkeys(["raw", mode]))
    result = runner._run_case(mode, 0, tmp_path, args)
    rows = [json.loads(line) for line in (tmp_path / f"{mode}_seed0/steps.jsonl").read_text().splitlines()]
    assert result["dynamic_planner_execution"] == "stream"
    if mode == "only_jev":
        assert result["planning_execution"] == "disabled"
        assert not provider.calls
    else:
        assert result["planning_execution"] == STREAM_EXECUTION
        assert provider.calls and all(client.closed for client in provider.clients)
        assert result["mean_actual_output_tokens"] is None
        assert result["planner_usage_unknown_requests"] == len(provider.calls)
        assert (tmp_path / f"{mode}_seed0/trajectory.planner_stream.jsonl").exists()
        assert all(row["planner_new_visible_tokens"] <= row["planner_progress_budget"] for row in rows)
    assert result["token_cap_violations"] == 0
    assert len(rows) == result["steps"]
    # The aggregate must preserve unknown usage instead of crashing or filling 0.
    runner._aggregate([mode], [result])
    with pytest.raises(ValueError, match="aggregate"):
        runner._aggregate([mode], [result, {**result, "dynamic_planner_execution": "full"}])


@pytest.fixture
def http_stream_server():
    requests = []
    disconnected = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"body": body, "authorization": self.headers.get("Authorization")})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            data = {"id": "local-stream", "object": "chat.completion.chunk", "created": 0,
                    "model": "offline", "choices": [{"index": 0,
                    "delta": {"content": "A" * 2048}, "finish_reason": None}]}
            self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
            self.wfile.flush()
            # No artificial end marker: the client must close a live HTTP read.
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                readable, _, _ = select.select([self.connection], [], [], 0.05)
                if readable:
                    if not self.connection.recv(1):
                        disconnected.set()
                        return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests, disconnected
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def test_real_sdk_stream_closes_socket_and_uses_frozen_credentials(http_stream_server, monkeypatch):
    url, requests, disconnected = http_stream_server
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    stream = PlanningStream(
        params={"model": "offline", "max_tokens": 8192,
                "messages": [{"role": "user", "content": "original"}]},
        client_settings={"api_key": "fixed-test-key", "base_url": url, "timeout": 10, "max_retries": 0},
        tokenizer=CharTokenizer(), cap=8192, retry_settings=(0, 0, 0),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "changed-after-start")
    try:
        stream.start()
        assert stream.read_prefix(2048)[0] == "A" * 2048
    finally:
        stream.close("jev_replan")
    assert disconnected.wait(2)
    assert requests[0]["authorization"] == "Bearer fixed-test-key"
    assert requests[0]["body"]["stream"] is True
    assert requests[0]["body"]["max_tokens"] == 8192
    assert stream.snapshot()["api_output_tokens"] is None


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
def test_runner_interrupt_cancels_live_http_before_exit(http_stream_server, tmp_path, stop_signal):
    url, _, disconnected = http_stream_server
    ready = tmp_path / "ready"
    source = '''
import sys, time
from pathlib import Path
from realtimegym.agents.planning_stream import PlanningStream, managed_case, register_case_agent
class Tokenizer:
    def encode(self, text, **kwargs): return list(text.encode())
    def decode(self, ids, **kwargs): return bytes(ids).decode()
class Agent:
    def close(self): self.stream.close('interrupted')
@managed_case
def run():
    agent = Agent()
    agent.stream = PlanningStream(params={'model':'offline', 'max_tokens':8192,
        'messages':[{'role':'user','content':'original'}]},
        client_settings={'api_key':'local-test', 'base_url':sys.argv[1], 'timeout':10, 'max_retries':0},
        tokenizer=Tokenizer(), cap=8192, retry_settings=(0,0,0))
    register_case_agent(agent)
    agent.stream.start()
    agent.stream.read_prefix(2048)
    Path(sys.argv[2]).touch()
    time.sleep(30)
run()
'''
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "NO_PROXY": "127.0.0.1,localhost"}
    process = subprocess.Popen([sys.executable, "-B", "-c", source, url, str(ready)],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists(), process.communicate(timeout=1)
        process.send_signal(stop_signal)
        _, stderr = process.communicate(timeout=3)
        assert process.returncode != 0, stderr
        assert disconnected.wait(1)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(3)


@pytest.mark.parametrize("game", ["snake", "freeway", "overcooked"])
@pytest.mark.parametrize("selection, expected", [([], "stream"),
    (["--dynamic-planner-execution", "full"], "full"),
    (["--dynamic-planner-execution=stream"], "stream")])
def test_all_shells_forward_execution_mode(monkeypatch, tmp_path, game, selection, expected):
    from .test_format_ablation import _mock_jev_batch
    if game == "snake":
        wrapper, log = _mock_jev_batch(tmp_path, monkeypatch)
    else:
        import importlib
        module = importlib.import_module(f"tests.test_{game}_format_ablation")
        wrapper, log = module.mock_batch(tmp_path, monkeypatch)
    result = subprocess.run(["bash", str(wrapper), "--output", str(tmp_path / "out"),
        "--model-profile", "glm5_3_flash", "--planning-policy", "dynamic", "--difficulty", "H",
        "--seeds", "0", "--modes", "only_jev", *selection], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 1
    args = calls[0]
    assert args[args.index("--dynamic-planner-execution") + 1] == expected

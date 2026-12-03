"""Cancellable, per-plan streaming and shared format-runner bookkeeping.

The receiver owns an asyncio loop in a worker thread. Cancelling its task also
cancels HTTP reads (including a request still waiting for response headers).
Only the runner thread tokenizes text, publishes prefixes and writes audit files.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
import signal
import statistics
import threading
import time
from copy import deepcopy
from typing import Any, Callable

import httpx
from openai import AsyncOpenAI, APIConnectionError, APIResponseValidationError, APIStatusError


STREAM_EXECUTION = "stream_prefix_then_cancel_on_replan_v1"
FULL_EXECUTION = "generate_full_response_then_reveal_cached_prefixes"
DYNAMIC_POLICIES = {"dynamic"}


def execution_for(policy: str | None, requested: str, enabled: bool = True) -> str:
    if not enabled:
        return "disabled"
    return STREAM_EXECUTION if policy in DYNAMIC_POLICIES and requested == "stream" else FULL_EXECUTION


class PlanningStreamError(RuntimeError):
    """A stream cannot safely provide more of the current plan."""


class PlanningStream:
    """One frozen planner request, with retries only before prefix publication."""

    def __init__(
        self, *, params: dict[str, Any], client_settings: dict[str, Any],
        tokenizer: Any, cap: int, retry_settings: tuple[int, float, float],
        configured_retries: bool = False, client_factory: Callable | None = None,
    ) -> None:
        self.params = deepcopy(params)
        self.params["stream"] = True
        self.client_settings = dict(client_settings)
        self.tokenizer = tokenizer
        self.cap = cap
        self.retry_settings = retry_settings
        self.configured_retries = configured_retries
        self.client_factory = client_factory
        self.condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task | None = None
        self._cancel = False
        self._done = False
        self._retrying = False
        self._error: str | None = None
        self._text = ""
        self._reasoning_open = False
        self._finish_reason: str | None = None
        self._usage: int | None = None
        self._usage_final = False
        self._attempt = 0
        self._attempts: list[dict[str, Any]] = []
        self._exposed = False
        self.visible_text = ""
        self.visible_tokens = 0
        self.cancel_reason: str | None = None
        self.started_at = time.monotonic()
        self.ended_at: float | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("A planning stream can only be started once")
        self._thread = threading.Thread(target=self._worker, name="format-planner-stream", daemon=True)
        self._thread.start()

    def _safe_error(self, exc: BaseException) -> str:
        value = f"{type(exc).__name__}: {exc}"
        secret = self.client_settings.get("api_key")
        if isinstance(secret, str) and secret:
            value = value.replace(secret, "[redacted]")
        return value[:600]

    def _worker(self) -> None:
        try:
            asyncio.run(self._receive())
        except BaseException as exc:
            with self.condition:
                if not self._cancel:
                    self._error = self._safe_error(exc)
        finally:
            with self.condition:
                self._done = True
                self.ended_at = time.monotonic()
                self.condition.notify_all()

    def _accept(self, chunk: Any) -> None:
        with self.condition:
            if self._cancel:
                return
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                tokens = getattr(usage, "completion_tokens", None)
                if type(tokens) is not int or not 0 <= tokens <= self.cap:
                    raise PlanningStreamError("Invalid planner completion token usage")
                self._usage = tokens
            choices = getattr(chunk, "choices", None)
            if choices:
                if len(choices) != 1:
                    raise PlanningStreamError("Expected one planner choice")
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                content = getattr(delta, "content", None)
                if any(value is not None and not isinstance(value, str) for value in (reasoning, content)):
                    raise PlanningStreamError("Planner delta must contain text")
                if reasoning:
                    if not self._reasoning_open:
                        if self._text:
                            raise PlanningStreamError("Reasoning arrived after planner content")
                        self._text += "<think>"
                        self._reasoning_open = True
                    self._text += reasoning
                if content:
                    if self._reasoning_open:
                        self._text += "\n</think>\n"
                        self._reasoning_open = False
                    self._text += content
                finish = getattr(choice, "finish_reason", None)
                if finish is not None:
                    if finish not in {"stop", "length"}:
                        raise PlanningStreamError(f"Unexpected planner finish reason: {finish}")
                    self._finish_reason = finish
                    if self._reasoning_open and finish != "length":
                        self._text += "\n</think>\n"
                        self._reasoning_open = False
            if usage is not None:
                # Some providers can emit running usage on every delta. Such a
                # value is not final unless a finish reason has also arrived.
                self._usage_final = self._finish_reason is not None
            self.condition.notify_all()

    def _retryable(self, exc: Exception) -> bool:
        supported = isinstance(exc, (
            APIConnectionError, APIStatusError, APIResponseValidationError,
            httpx.HTTPError, PlanningStreamError, UnicodeError,
        ))
        status = getattr(exc, "status_code", None)
        return supported and (self.configured_retries or (
            not isinstance(exc, (PlanningStreamError, APIResponseValidationError, UnicodeError))
            and (status is None or status in {408, 409, 429} or status >= 500)
        ))

    def _finish_attempt(self, status: str, started: float, error: str | None = None) -> None:
        # Called with the condition held; no tokenizer or file I/O in this thread.
        self._attempts.append({
            "attempt": self._attempt, "status": status, "error": error,
            "completion_tokens": self._usage if self._usage_final else None,
            "observed_usage_tokens": self._usage, "received_text": self._text,
            "finish_reason": self._finish_reason,
            "elapsed_seconds": time.monotonic() - started,
        })

    async def _receive(self) -> None:
        with self.condition:
            self._loop = asyncio.get_running_loop()
            self._task = asyncio.current_task()
            if self._cancel:
                return
        factory = self.client_factory or (lambda: AsyncOpenAI(**self.client_settings))
        async with factory() as client:
            retries, base_delay, max_delay = self.retry_settings
            for index in range(retries + 1):
                with self.condition:
                    if self._cancel:
                        return
                    self._attempt = index + 1
                    self._text = ""
                    self._reasoning_open = False
                    self._finish_reason = None
                    self._usage = None
                    self._usage_final = False
                    self._retrying = False
                    self.condition.notify_all()
                started = time.monotonic()
                stream = None
                try:
                    stream = await client.chat.completions.create(**deepcopy(self.params))
                    async for chunk in stream:
                        self._accept(chunk)
                    with self.condition:
                        if self._finish_reason is None or not self._text:
                            raise PlanningStreamError("Planner stream ended without a complete, nonempty response")
                        self._finish_attempt("completed", started)
                    return
                except asyncio.CancelledError:
                    with self.condition:
                        self._finish_attempt("cancelled", started)
                    raise
                except Exception as exc:
                    with self.condition:
                        detail = self._safe_error(exc)
                        retry = not self._exposed and not self._cancel and index < retries and self._retryable(exc)
                        self._finish_attempt("retry" if retry else "failed", started, detail)
                        self._retrying = retry
                        if not retry:
                            self._error = detail
                        self.condition.notify_all()
                    if not retry:
                        return
                finally:
                    if stream is not None:
                        await stream.close()
                await asyncio.sleep(min(max_delay, base_delay * (2 ** index)))

    def _prefix(self, text: str, target: int) -> tuple[str, int, int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        end = min(target, len(ids))
        # A token boundary may lie inside a Unicode character. Never publish a
        # replacement character or text that is not an exact source prefix.
        while end:
            decode_options = {"skip_special_tokens": False}
            if hasattr(self.tokenizer, "clean_up_tokenization_spaces"):
                # HF's optional punctuation/space cleanup changes the source
                # text and can otherwise prevent all later prefix publication.
                decode_options["clean_up_tokenization_spaces"] = False
            prefix = self.tokenizer.decode(ids[:end], **decode_options)
            if text.startswith(prefix) and prefix.startswith(self.visible_text):
                return prefix, end, len(ids)
            end -= 1
        return "", 0, len(ids)

    def read_prefix(self, budget: int) -> tuple[str, int]:
        """Release at most budget more tokens, without exposing read-ahead text."""
        if budget <= 0 or self._thread is None:
            raise ValueError("Reading requires a started stream and a positive budget")
        target = min(self.cap, self.visible_tokens + budget)
        while True:
            with self.condition:
                if self._error:
                    raise PlanningStreamError(self._error)
                if self._cancel:
                    raise PlanningStreamError("Cannot read a cancelled planner")
                text, attempt, done = self._text, self._attempt, self._done
                retrying = self._retrying
            prefix, count, available = self._prefix(text, target) if not retrying else ("", 0, 0)
            with self.condition:
                if self._error:
                    raise PlanningStreamError(self._error)
                if attempt != self._attempt or self._retrying or self._cancel:
                    if self._cancel:
                        raise PlanningStreamError("Cannot read a cancelled planner")
                    if self._retrying and not self._done:
                        self.condition.wait()
                    continue
                if prefix != self.visible_text and (available >= target or done):
                    previous = self.visible_tokens
                    # Incremental BPE tokenization can merge the former tail.
                    # Published text is immutable; the cumulative budget ledger
                    # stays monotonic even when that tail is retokenized.
                    self.visible_tokens = max(previous, count)
                    self.visible_text = prefix
                    self._exposed = True
                    return prefix, self.visible_tokens - previous
                if done:
                    if not self.visible_text:
                        raise PlanningStreamError("Planner returned no usable prefix")
                    return self.visible_text, 0
                # Do not miss a notification while tokenizing outside the lock.
                if text != self._text or done != self._done:
                    continue
                self.condition.wait()

    def exhausted(self) -> bool:
        with self.condition:
            text, done, error = self._text, self._done, self._error
        if error:
            # An interrupted stream must never masquerade as natural exhaustion.
            return False
        if self.visible_tokens >= self.cap:
            return True
        if not done:
            return False
        prefix, _, _ = self._prefix(text, self.cap)
        return prefix == self.visible_text

    def close(self, reason: str, timeout: float = 2.0) -> None:
        with self.condition:
            if self.cancel_reason is None:
                self.cancel_reason = reason
            self._cancel = True
            loop, task = self._loop, self._task
            self.condition.notify_all()
        if loop is not None and task is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass  # The worker completed between is_closed() and scheduling.
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise PlanningStreamError("Planner receiver did not stop within the shutdown deadline")

    def snapshot(self) -> dict[str, Any]:
        with self.condition:
            text = self._text
            records = deepcopy(self._attempts)
            done, error, ended = self._done, self._error, self.ended_at
        received = len(self.tokenizer.encode(text, add_special_tokens=False))
        for record in records:
            record["received_tokens"] = len(self.tokenizer.encode(record.pop("received_text"), add_special_tokens=False))
        known = [item["completion_tokens"] for item in records if item["completion_tokens"] is not None]
        complete = done and len(known) == len(records) and bool(records)
        return {
            "received_tokens": received, "visible_tokens": self.visible_tokens,
            "unrevealed_received_tokens": len(self.tokenizer.encode(text[len(self.visible_text):], add_special_tokens=False)),
            "api_output_tokens": sum(known) if complete else None,
            "reported_output_tokens": sum(known), "usage_complete": complete,
            "attempts": records, "done": done, "error": error,
            "cancel_reason": self.cancel_reason,
            "elapsed_seconds": (ended or time.monotonic()) - self.started_at,
        }


def nullable_sum(values: Any) -> int | float | None:
    values = list(values)
    return None if any(value is None for value in values) else sum(values)


def nullable_mean(values: Any) -> float | None:
    values = list(values)
    return None if any(value is None for value in values) else statistics.mean(values) if values else 0.0


def nullable_max(values: Any) -> int | float | None:
    values = list(values)
    return None if any(value is None for value in values) else max(values, default=0)


def weighted_token_mean(cases: list[dict], key: str) -> float | None:
    total = nullable_sum(None if row[key] is None else row[key] * row["steps"] for row in cases)
    steps = sum(row["steps"] for row in cases)
    return None if total is None else total / steps if steps else 0.0


def validate_execution_group(results: list[dict]) -> None:
    if len({row.get("dynamic_planner_execution", "full") for row in results}) > 1:
        raise ValueError("Cannot aggregate full and stream planning executions together")


_case_agents: contextvars.ContextVar = contextvars.ContextVar("format_case_agents", default=None)


def register_case_agent(agent: Any) -> None:
    agents = _case_agents.get()
    if agents is not None:
        agents.append(agent)


def managed_case(function: Callable) -> Callable:
    """Ensure live requests are cancelled on errors, SIGINT and SIGTERM."""
    @functools.wraps(function)
    def run(*args: Any, **kwargs: Any) -> Any:
        agents: list = []
        token = _case_agents.set(agents)
        previous = None
        interrupted = False
        case_error = None

        def stop(signum: int, frame: Any) -> None:
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                raise SystemExit(128 + signum)

        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGTERM, stop)
        try:
            return function(*args, **kwargs)
        except BaseException as exc:
            case_error = exc
            raise
        finally:
            cleanup_error = None
            try:
                for agent in reversed(agents):
                    try:
                        agent.close()
                    except Exception as exc:
                        # Close every registered request, preserving the original
                        # failure (including signal exit codes) if there was one.
                        logging.getLogger(__name__).error("Planner cleanup failed", exc_info=True)
                        if cleanup_error is None:
                            cleanup_error = exc
            finally:
                _case_agents.reset(token)
                if previous is not None:
                    signal.signal(signal.SIGTERM, previous)
            if cleanup_error is not None and case_error is None:
                raise cleanup_error
    return run

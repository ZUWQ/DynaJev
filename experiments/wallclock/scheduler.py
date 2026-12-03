"""Monotonic-clock DynaJev scheduler and request/prefix accounting."""
import asyncio
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from statistics import median
from time import monotonic

import httpx

from .client import glm_payload, PLANNING_CHANNEL

GLM_MODEL = "GLM-5.3-W4A8"
JEV_MODEL = "jev-1.13.0"
RAW_HEADING = "\n\n## Original visible slow-plan prefix\n"
THINK_OPEN = "<think>"


@dataclass(frozen=True)
class Timing:
    step_s: float = 50.0
    formatter_at_s: float = 34.0
    formatter_wait_s: float = 10.0
    lock_at_s: float = 49.75
    checker_wait_s: float = 2.0


@dataclass
class Plan:
    id: int
    turn: int
    state: dict
    prompt: str
    start_reason: str
    arrivals: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    published: str = ""
    sent_s: float | None = None
    headers_s: float | None = None
    ended_s: float | None = None
    finish_reason: str | None = None
    error: str | None = None
    retire_reason: str | None = None
    retirement: dict | None = None
    usage: dict | None = None
    task: asyncio.Task | None = None


def cap_prefix(text, budget, tokenizer):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    received = len(encoded.ids)
    if received <= budget:
        return text, received, received
    # Offsets keep the result an exact prefix of received text, including Unicode.
    end = encoded.offsets[budget - 1][1]
    while True:
        prefix = text[:end]
        count = len(tokenizer.encode(prefix, add_special_tokens=False).ids)
        if count <= budget:
            return prefix, count, received
        end -= 1


async def sse_data(response):
    lines = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))
        elif not line and lines:
            yield "\n".join(lines)
            lines.clear()
    if lines:
        yield "\n".join(lines)


@dataclass
class FormatterReply:
    reasoning: str = ""
    content: str = ""
    finish_reason: str | None = None
    finished: bool = False

    def append(self, message):
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        content = message.get("content")
        if any(value is not None and not isinstance(value, str) for value in (reasoning, content)):
            raise ValueError("Formatter reasoning and content must be text")
        self.reasoning += reasoning or ""
        self.content += content or ""

    def text(self):
        if not self.reasoning:
            return self.content or None
        # Match the archived completion parser for truncated reasoning.
        closing = "\n</think>\n" if self.content or (self.finished and self.finish_reason != "length") else ""
        return THINK_OPEN + self.reasoning + closing + self.content


def formatter_completion(body):
    choices = body.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    reply = FormatterReply(finish_reason=choice.get("finish_reason"), finished=True)
    reply.append(choice.get("message") or {})
    return reply if reply.reasoning or reply.content else None


def jev_choice(body, question_id, question):
    answer = (body.get("answers") or {}).get(question_id) or {}
    key = answer.get("choice")
    if (answer.get("type") == "choice" and isinstance(key, str)
            and key in question["criteria"] and key in (answer.get("probabilities") or {})):
        return answer
    return None


class Episode:
    def __init__(self, clients, templates, tokenizer, describe, config, timing=Timing(), *, glm_model=GLM_MODEL):
        self.glm, self.jev = clients
        self.glm_model = glm_model
        self.templates = templates
        self.tokenizer = tokenizer
        self.describe = describe
        self.timing = timing
        self.progress_budget = config["planner_progress_budget"]
        self.information_budget = config["decision_observation_tokens"]
        self.max_steps = config["max_steps"]
        self.plans = []
        self.tasks = set()

    def now(self):
        return monotonic() - self.origin

    async def sleep_until(self, target):
        while (remaining := target - self.now()) > 0:
            await asyncio.sleep(remaining)

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def start_plan(self, observation, reason):
        state = observation["state"]
        prompt = self.describe(state, mode="agile")["planning"]
        plan = Plan(len(self.plans) + 1, observation["game_turn"], state, prompt, reason)
        self.plans.append(plan)
        payload = glm_payload(self.templates["planning"], self.glm_model, stream=True)
        payload["messages"] = [{"role": "user", "content": prompt}]
        plan.task = self.spawn(self.stream_plan(plan, payload))
        return plan

    async def stream_plan(self, plan, payload):
        thinking = False
        plan.sent_s = self.now()
        try:
            async with self.glm.stream(
                "POST", "chat/completions", json=payload, headers={"Accept": "text/event-stream"},
            ) as response:
                plan.headers_s = self.now()
                response.raise_for_status()
                async for data in sse_data(response):
                    arrived = self.now()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise ValueError("Planner returned an API error in the stream.")
                    if event.get("usage"):
                        plan.usage = event["usage"]
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                        content = delta.get("content")
                        if reasoning:
                            plan.arrivals.append((arrived, reasoning if thinking else "<think>" + reasoning))
                            thinking = True
                        finish = choice.get("finish_reason")
                        if finish is not None:
                            plan.finish_reason = finish
                        if thinking and (content or (finish is not None and finish != "length")):
                            plan.arrivals.append((arrived, "\n</think>\n"))
                            thinking = False
                        if content:
                            plan.arrivals.append((arrived, content))
            if thinking and plan.finish_reason != "length":
                plan.arrivals.append((self.now(), "\n</think>\n"))
            if not plan.arrivals:
                plan.error = "Planner stream ended without visible text."
        except (httpx.HTTPError, ValueError, AttributeError, TypeError) as error:
            plan.error = request_error(error)
        finally:
            plan.ended_s = self.now()

    def pin_prefix(self, plan, cutoff):
        available = "".join(piece for arrived, piece in plan.arrivals if arrived <= cutoff)
        prev_count = len(self.tokenizer.encode(plan.published, add_special_tokens=False).ids)
        prefix, count, received = cap_prefix(
            available, prev_count + self.progress_budget, self.tokenizer,
        )
        if not prefix.startswith(plan.published):
            prefix, count = plan.published, prev_count
        plan.published = prefix
        return prefix, count, count - prev_count, received

    def record_plan_retirement(self, plan, published_tokens):
        # No await before cancellation, so the reader cannot append more chunks.
        sampled = self.now()
        received = "".join(piece for _, piece in plan.arrivals)
        received_tokens = len(self.tokenizer.encode(received, add_special_tokens=False).ids)
        plan.retirement = {
            "reason": plan.retire_reason,
            "sampled_s": sampled,
            "received_tokens": received_tokens,
            "published_tokens": published_tokens,
            "unpublished_tokens": max(0, received_tokens - published_tokens),
        }
        return plan.retirement

    def formatter_payload(self, plan, observation, prefix):
        payload = glm_payload(self.templates["formatter"], self.glm_model, stream=True)
        payload["messages"] = [dict(message) for message in payload["messages"]]
        payload["messages"][-1]["content"] = json.dumps({
            "turn": observation["game_turn"],
            "state": observation["state"],
            "visible_slow_plan": prefix,
            "plan_origin_turn": plan.turn,
            "plan_id": plan.id,
        }, ensure_ascii=False, separators=(",", ":"))
        return payload

    async def read_formatter_stream(self, response, reply, deadline):
        usage = None
        async for data in sse_data(response):
            if self.now() > deadline:
                break
            if data == "[DONE]":
                reply.finished = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise ValueError("Formatter returned an API error in the stream")
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                reply.append(choice.get("delta") or {})
                if choice.get("finish_reason") is not None:
                    reply.finish_reason = choice["finish_reason"]
                    reply.finished = True
            if reply.finished:
                break
        if not reply.finished:
            raise ValueError("Formatter stream ended before completion")
        return {
            "choices": [{
                "message": {"reasoning": reply.reasoning, "content": reply.content},
                "finish_reason": reply.finish_reason,
            }],
            "usage": usage,
        }

    async def format_plan(self, plan, observation, prefix, start, deadline):
        buffered = FormatterReply()
        completed, record = await self.request(
            self.glm, "chat/completions", self.formatter_payload(plan, observation, prefix),
            formatter_completion, start, deadline,
            read_stream=lambda response: self.read_formatter_stream(response, buffered, deadline),
        )
        reply = completed or buffered
        formatted = reply.text()
        if formatted is None:
            forwarded = "none"
        elif not reply.finished or reply.finish_reason == "length":
            forwarded = "partial"
        else:
            forwarded = "complete"
        record.update(
            forwarded=forwarded, reasoning_chars=len(reply.reasoning), output_chars=len(reply.content),
        )
        return formatted, record

    def actor_payload(self, plan, observation, prefix, formatted):
        information = prefix if formatted is None else formatted + RAW_HEADING + prefix
        visible, count, _ = cap_prefix(information, self.information_budget, self.tokenizer)
        turn = observation["game_turn"]
        reactive = self.describe(observation["state"], mode="reactive")
        payload = deepcopy(self.templates["reactive"])
        payload.update(state={"game": "snake", "turn": turn}, model=JEV_MODEL)
        payload["questions"]["action"]["instructions"]["reactive_prompt"] = (
            reactive + PLANNING_CHANNEL
            + "Use this bounded channel as strategic guidance, not as ground truth.\n"
            + visible
            + f"\n\nThis planning channel originated at turn {plan.turn}; the current turn is {turn}. "
            + "Recheck its guidance against the current state."
        )
        return payload, count, visible != information, visible[:len(formatted or "")]

    async def request(self, client, endpoint, payload, validate, start, deadline, *,
                      read_stream=None, trace_body=False):
        record = {"deadline_s": deadline}
        headers = {"Accept": "text/event-stream, application/json"} if read_stream is not None else None

        async def trace(event, _):
            if event in ("http11.send_request_body.complete", "http2.send_request_body.complete"):
                record["request_body_sent_s"] = self.now()

        async def receive():
            record["sent_s"] = self.now()
            try:
                async with client.stream(
                    "POST", endpoint, json=payload, headers=headers,
                    extensions={"trace": trace} if trace_body else None,
                ) as response:
                    record.update(http_status=response.status_code, headers_s=self.now())
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    if read_stream is not None and "application/json" not in content_type:
                        body = await read_stream(response)
                        record["body_received_s"] = self.now()
                    else:
                        await response.aread()
                        record["body_received_s"] = self.now()
                        body = response.json()
                if not isinstance(body, dict) or body.get("error"):
                    raise ValueError("Invalid API response envelope.")
                record["usage"] = body.get("usage")
                choices = body.get("choices")
                if choices and isinstance(choices[0], dict):
                    record["finish_reason"] = choices[0].get("finish_reason")
                result = validate(body)
                record["status"] = "ok" if result is not None else "invalid_response"
            except (httpx.HTTPError, ValueError, AttributeError, KeyError, TypeError) as error:
                result = None
                record.update(status="error", error=request_error(error))
            record["completed_s"] = self.now()
            return result

        remaining = deadline - self.now()
        if remaining <= 0:
            record.update(status="deadline_elapsed", decision_s=self.now())
            return None, record
        task = self.spawn(receive())
        completed, _ = await asyncio.wait({task}, timeout=remaining)
        if not completed:
            task.cancel()
        if not completed or record["completed_s"] > deadline:
            record["status"] = "timeout"
            result = None
        else:
            result = task.result()
        record["decision_s"] = self.now()
        if "sent_s" in record:
            record["start_in_step_s"] = record["sent_s"] - start
            end = record.get("completed_s", record["decision_s"])
            record["elapsed_s"] = end - record["sent_s"]
        return result, record

    async def check_replan(self, plan, observation, started, next_boundary):
        payload = {
            **self.templates["replan"],
            "model": JEV_MODEL,
            "state": {
                "game": "snake",
                "turn": observation["game_turn"],
                "plan_id": plan.id,
                "plan_origin_turn": plan.turn,
                "original_planning_input": plan.prompt,
                "original_state": plan.state,
                "current_state": observation["state"],
                "executed_actions": plan.actions,
                "visible_slow_plan": plan.published,
            },
        }
        question = payload["questions"]["replan"]
        decision, record = await self.request(
            self.jev, "systemone", payload, lambda body: jev_choice(body, "replan", question),
            started, min(started + self.timing.checker_wait_s, next_boundary),
        )
        record["choice"] = decision["choice"] if decision else None
        if decision:
            record["answer"] = decision
        record["effective_choice"] = record["choice"] or "CONTINUE"
        return record

    async def play(self, env, observation, step_log):
        self.origin = monotonic()
        plan = self.start_plan(observation, "episode_start")
        timing = self.timing
        rows = []
        reward = 0
        try:
            for index in range(self.max_steps):
                started = index * timing.step_s
                checkpoint = started + timing.formatter_at_s
                boundary = (index + 1) * timing.step_s
                deadline = started + timing.lock_at_s
                await self.sleep_until(checkpoint)
                sampled = self.now()
                prefix, count, new_count, received = self.pin_prefix(plan, min(sampled, checkpoint))
                interval_tokens = received
                retired_plan_tokens = 0
                if rows:
                    previous = rows[-1]
                    previous_received = previous["planner_tokens"]["received_at_snapshot"]
                    if previous["plan_id"] == plan.id:
                        interval_tokens -= previous_received
                    else:
                        retired_plan_tokens = (
                            previous["planner_retirement"]["received_tokens"] - previous_received
                        )
                        interval_tokens += retired_plan_tokens
                formatter_deadline = checkpoint + timing.formatter_wait_s
                formatted, formatter = await self.format_plan(
                    plan, observation, prefix, started, formatter_deadline,
                )
                payload, visible_count, truncated, included_formatter = self.actor_payload(
                    plan, observation, prefix, formatted,
                )
                question = payload["questions"]["action"]
                formatter_timed_out = formatter["status"] in ("timeout", "deadline_elapsed")
                answer, actor = await self.request(
                    self.jev, "systemone", payload, lambda body: jev_choice(body, "action", question),
                    started, deadline, trace_body=formatter_timed_out,
                )
                await self.sleep_until(deadline)
                locked = self.now()
                state = observation["state"]
                action = question["criteria"][answer["choice"]]["action"] if answer else state["snake_dir"]
                await self.sleep_until(boundary)
                applied = self.now()
                next_observation, done, total_reward, reset = env.step(action)
                env_returned = self.now()
                # The original environment returns an empty observation at terminal.
                state_after = next_observation.get("state") or env.state_builder()
                applied_direction = state_after["snake_dir"]
                turn = observation["game_turn"]
                plan.actions.append({"turn": turn, "action": applied_direction})
                if done or reset or index + 1 == self.max_steps:
                    stop_reason = "environment_done" if done else ("environment_reset" if reset else "max_steps")
                else:
                    stop_reason = None
                row = {
                    "step": index + 1, "turn": turn, "window_start_s": started,
                    "state_before": state, "state_after": state_after,
                    "plan_id": plan.id, "plan_origin_turn": plan.turn,
                    "snapshot_target_s": checkpoint, "sampled_s": sampled,
                    "snapshot_tokens": count, "new_snapshot_tokens": new_count, "raw_prefix": prefix,
                    "planner_tokens": {
                        "received_at_snapshot": received,
                        "received_since_previous_snapshot": interval_tokens,
                        "retired_plan_since_previous_snapshot": retired_plan_tokens,
                    },
                    "formatter": formatter, "formatter_text": formatted,
                    "jev_input": {
                        "complete": "handoff_and_raw_prefix",
                        "partial": "partial_formatter_and_raw_prefix",
                        "none": "raw_prefix",
                    }[formatter["forwarded"]],
                    "jev_information_tokens": visible_count, "jev_information_truncated": truncated,
                    "actor": actor, "actor_answer": answer,
                    "action_ready_in_step_s": actor["completed_s"] - started if answer else None,
                    "action_lock_target_s": deadline, "action_locked_s": locked,
                    "chosen_action": action, "applied_direction": applied_direction,
                    "action_fallback": None if answer else "keep_heading",
                    "environment_direction_coerced": action != applied_direction,
                    "step_target_s": boundary, "step_applied_s": applied,
                    "step_lag_s": applied - boundary, "env_returned_s": env_returned,
                    "reward": total_reward, "reward_delta": total_reward - reward,
                    "done": done, "reset": reset, "stop_reason": stop_reason,
                }
                if formatter_timed_out:
                    request_started = "sent_s" in actor
                    included = included_formatter if request_started else ""
                    thinking_end = len(THINK_OPEN) + formatter["reasoning_chars"]
                    content_start = len(formatted or "") - formatter["output_chars"]
                    row["jev_formatter_timeout"] = {
                        "request_started": request_started,
                        "request_body_sent_s": actor.get("request_body_sent_s"),
                        "http_status": actor.get("http_status"),
                        "formatter_prefix": included,
                        "thinking": included[len(THINK_OPEN):thinking_end],
                        "content": included[content_start:],
                    }
                reward = total_reward
                if stop_reason:
                    plan.retire_reason = stop_reason
                else:
                    checker = await self.check_replan(
                        plan, next_observation, applied, boundary + timing.formatter_at_s,
                    )
                    row["checker"] = checker
                    if plan.ended_s is not None and plan.published == "".join(
                        piece for _, piece in plan.arrivals
                    ):
                        plan.retire_reason = "planner_exhausted"
                    elif checker["effective_choice"] == "REPLAN":
                        plan.retire_reason = "jev_replan"
                if plan.retire_reason:
                    row["planner_retirement"] = self.record_plan_retirement(plan, count)
                    if not stop_reason:
                        plan.task.cancel()
                        plan = self.start_plan(next_observation, plan.retire_reason)
                observation = next_observation
                step_log.write(json.dumps(row, ensure_ascii=False) + "\n")
                step_log.flush()
                rows.append(row)
                ready = row["action_ready_in_step_s"]
                action_status = f"ready +{ready:.3f}s" if ready is not None else "keep heading"
                print(
                    f"Step {index + 1:02d} @ {applied:.3f}s: {applied_direction} ({action_status}); "
                    f"Formatter {formatter['status']}, Jev {actor['status']}, reward {reward}; "
                    f"Planner delta {interval_tokens}, prefix {count} (+{new_count})"
                    + (f"; {stop_reason}" if stop_reason else ""),
                    flush=True,
                )
                if stop_reason:
                    break
        finally:
            pending = tuple(self.tasks)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        return rows

    def plan_log(self):
        return [{
            "plan_id": plan.id, "origin_turn": plan.turn, "start_reason": plan.start_reason,
            "sent_s": plan.sent_s, "headers_s": plan.headers_s,
            "first_visible_s": plan.arrivals[0][0] if plan.arrivals else None,
            "last_visible_s": plan.arrivals[-1][0] if plan.arrivals else None,
            "ended_s": plan.ended_s, "finish_reason": plan.finish_reason,
            "usage": plan.usage, "error": plan.error, "retire_reason": plan.retire_reason,
            "retirement": plan.retirement,
            "published_tokens": len(self.tokenizer.encode(plan.published, add_special_tokens=False).ids),
        } for plan in self.plans]


def request_error(error):
    # Record status and exception class without logging echoed model inputs or credentials.
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    return type(error).__name__


def stats(values):
    values = [value for value in values if value is not None]
    return {"n": len(values), "min": min(values), "median": median(values), "max": max(values)} if values else {"n": 0}


def summarize(rows, plan_log):
    last = rows[-1]
    return {
        "steps": len(rows), "elapsed_s": last["step_applied_s"],
        "stop_reason": last["stop_reason"], "reward": last["reward"],
        "done": last["done"], "food_eaten": sum(max(0, row["reward_delta"]) for row in rows),
        "raw_prefix_fallback_steps": [row["step"] for row in rows if row["formatter_text"] is None],
        "keep_heading_steps": [row["step"] for row in rows if row["action_fallback"]],
        "formatter_status": dict(Counter(row["formatter"]["status"] for row in rows)),
        "actor_status": dict(Counter(row["actor"]["status"] for row in rows)),
        "checker_status": dict(Counter(row["checker"]["status"] for row in rows if "checker" in row)),
        "planner_requests": len(plan_log),
        "available_action_s": stats(row["action_ready_in_step_s"] for row in rows),
        "formatter_ok_elapsed_s": stats(row["formatter"]["elapsed_s"] for row in rows if row["formatter"]["status"] == "ok"),
        "actor_ok_elapsed_s": stats(row["actor"]["elapsed_s"] for row in rows if row["actor"]["status"] == "ok"),
        "step_lag_s": stats(row["step_lag_s"] for row in rows),
    }

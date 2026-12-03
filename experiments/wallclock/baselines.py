"""Baseline schedules for the Snake-H wall-clock experiment."""
import asyncio
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from time import monotonic

from . import scheduler as wall


@dataclass(frozen=True)
class Method:
    name: str
    policy: str
    format: str

    @property
    def planner(self):
        return self.format != "only_jev"

    @property
    def formatter(self):
        return self.format == "fast_handoff_raw"

    @property
    def checker(self):
        return self.policy == "dynamic"

    def snapshot_at(self, timing):
        if self.formatter:
            return timing.formatter_at_s
        if self.planner:
            return timing.formatter_at_s + timing.formatter_wait_s
        return None

    @property
    def stages(self):
        return {stage for stage, enabled in (("planning", self.planner), ("formatter", self.formatter),
                ("reactive", True), ("replan", self.checker)) if enabled}



METHODS = {
    "dynajev": Method("DynaJev", "dynamic", "fast_handoff_raw"),
    "jev-only": Method("Jev-only", "persistent", "only_jev"),
    "prefix-completion": Method("Prefix–Completion", "persistent", "raw"),
    "prefix-per-step": Method("Prefix–Per-Step", "fresh", "raw"),
    "prefix-feedback": Method("Prefix–Feedback", "dynamic", "raw"),
    "handoff-completion": Method("Handoff–Completion", "persistent", "fast_handoff_raw"),
    "handoff-per-step": Method("Handoff–Per-Step", "fresh", "fast_handoff_raw"),
}
TIMEOUT = {"timeout", "deadline_elapsed"}


class BaselineEpisode(wall.Episode):
    def __init__(self, method, clients, **inputs):
        super().__init__(clients, **inputs)
        self.method = method

    def pin_prefix(self, plan, cutoff):
        prefix, count, delta, received = super().pin_prefix(plan, cutoff)
        # Reconstructed thinking markers can add tokenizer IDs beyond the provider's generation cap.
        cap = self.templates["planning"]["max_tokens"]
        if count > cap:
            previous = count - delta
            prefix, count, _ = wall.cap_prefix(prefix, cap, self.tokenizer)
            plan.published = prefix
            delta = count - previous
        return prefix, count, delta, received

    def exhausted(self, plan, published_count):
        cap = self.templates["planning"]["max_tokens"]
        if published_count >= cap:
            return True
        if plan.ended_s is None:
            return False
        available = "".join(piece for _, piece in plan.arrivals)
        return plan.published == available or plan.published == wall.cap_prefix(available, cap, self.tokenizer)[0]

    def actor_payload(self, plan, observation, prefix, formatted):
        if self.method.planner:
            return super().actor_payload(plan, observation, prefix, formatted)
        payload = deepcopy(self.templates["reactive"])
        payload["state"] = {"game": "snake", "turn": observation["game_turn"]}
        payload["model"] = wall.JEV_MODEL
        payload["questions"]["action"]["instructions"]["reactive_prompt"] = self.describe(
            observation["state"], mode="reactive",
        )
        return payload, 0, False, ""

    async def prepare_action(self, plan, observation, start, row):
        prefix, formatted = "", None
        if plan is not None:
            checkpoint = start + self.method.snapshot_at(self.timing)
            await self.sleep_until(checkpoint)
            sampled = self.now()
            prefix, count, new_count, received = self.pin_prefix(plan, checkpoint)
            row.update(snapshot_target_s=checkpoint, sampled_s=sampled, raw_prefix=prefix,
                       snapshot_tokens=count, new_snapshot_tokens=new_count,
                       planner_tokens={"received_at_snapshot": received})
        timed_out = False
        if self.method.formatter:
            formatted, formatter = await self.format_plan(
                plan, observation, prefix, start, checkpoint + self.timing.formatter_wait_s,
            )
            chars = formatter["output_chars"]
            formatter["complete_body"] = bool(
                formatter["status"] == "ok" and formatter["forwarded"] == "complete" and chars
                and (formatted or "")[-chars:].strip()
            )
            row.update(formatter=formatter, formatter_text=formatted)
            timed_out = formatter["status"] in TIMEOUT
        payload, count, truncated, included_formatter = self.actor_payload(plan, observation, prefix, formatted)
        if self.method.formatter:
            channel = {"complete": "handoff_and_raw_prefix", "partial": "partial_formatter_and_raw_prefix",
                       "none": "raw_prefix"}[row["formatter"]["forwarded"]]
        else:
            channel = "raw_prefix" if self.method.planner else "reactive_only"
        row.update(jev_information_tokens=count, jev_information_truncated=truncated, jev_input=channel)
        question = payload["questions"]["action"]
        deadline = start + self.timing.lock_at_s
        answer, actor = await self.request(self.jev, "systemone", payload,
            lambda body: wall.jev_choice(body, "action", question), start, deadline, trace_body=timed_out)
        if timed_out:
            included = included_formatter if "sent_s" in actor else ""
            row["jev_formatter_timeout"] = {
                "request_started": "sent_s" in actor, "request_body_sent_s": actor.get("request_body_sent_s"),
                "http_status": actor.get("http_status"), "formatter_prefix": included,
                "thinking": included[len(wall.THINK_OPEN):len(wall.THINK_OPEN) + formatter["reasoning_chars"]],
                "content": included[len(formatted or "") - formatter["output_chars"]:],
            }
        row.update(actor=actor, actor_answer=answer, action_lock_target_s=deadline,
                   actor_window_s=max(0, deadline - actor["sent_s"]) if "sent_s" in actor else 0,
                   action_ready_in_step_s=actor["completed_s"] - start if answer else None,
                   action_fallback=None if answer else "keep_heading")
        return question["criteria"][answer["choice"]]["action"] if answer else observation["state"]["snake_dir"]

    async def after_move(self, plan, observation, row):
        if plan is None:
            return None
        plan.actions.append({"turn": row["turn"], "action": row["applied_direction"]})
        reason = row["stop_reason"]
        if not reason:
            if self.method.checker:
                row["checker"] = await self.check_replan(
                    plan, observation, row["step_applied_s"], row["step_target_s"] + self.method.snapshot_at(self.timing),
                )
            if self.exhausted(plan, row["snapshot_tokens"]):
                reason = "planner_exhausted"
            elif self.method.checker and row["checker"]["effective_choice"] == "REPLAN":
                reason = "jev_replan"
            elif self.method.policy == "fresh":
                reason = "fresh"
        if not reason:
            return plan
        plan.retire_reason = reason
        row["planner_retirement"] = self.record_plan_retirement(plan, row["snapshot_tokens"])
        plan.task.cancel()
        return None if row["stop_reason"] else self.start_plan(observation, reason)

    async def play(self, env, observation, step_log):
        self.origin = monotonic()
        plan = self.start_plan(observation, "episode_start") if self.method.planner else None
        reward, rows = 0, []
        try:
            for index in range(self.max_steps):
                start = index * self.timing.step_s
                boundary = (index + 1) * self.timing.step_s
                row = {"step": index + 1, "turn": observation["game_turn"], "window_start_s": start,
                       "plan_id": plan.id if plan else None, "plan_origin_turn": plan.turn if plan else None,
                       "state_before": observation["state"]}
                action = await self.prepare_action(plan, observation, start, row)
                await self.sleep_until(row["action_lock_target_s"])
                row["action_locked_s"] = self.now()
                await self.sleep_until(boundary)
                applied = self.now()
                observation, done, total, reset = env.step(action)
                returned = self.now()
                state = observation.get("state") or env.state_builder()
                reason = None
                if done or reset or index + 1 == self.max_steps:
                    reason = "environment_done" if done else ("environment_reset" if reset else "max_steps")
                row.update(step_target_s=boundary, step_applied_s=applied, step_lag_s=applied - boundary,
                           env_returned_s=returned, state_after=state, chosen_action=action,
                           applied_direction=state["snake_dir"], environment_direction_coerced=action != state["snake_dir"],
                           reward=total, reward_delta=total - reward, done=done, reset=reset, stop_reason=reason)
                plan = await self.after_move(plan, observation, row)
                step_log.write(json.dumps(row, ensure_ascii=False) + "\n")
                step_log.flush()
                rows.append(row)
                reward = total
                if reason:
                    break
        finally:
            pending = tuple(self.tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        return rows


def summary(rows, plans, budget):
    formatted = [r["formatter"] for r in rows if "formatter" in r]
    planned = [r for r in rows if r["plan_id"] is not None]
    last = rows[-1]

    def rate(hits, n):
        return {"hits": hits, "steps": n, "rate": hits / n if n else None}

    return {
        "steps": len(rows), "stop_reason": last["stop_reason"], "done": last["done"], "reward": last["reward"],
        "elapsed_s": last["step_applied_s"], "food_eaten": sum(max(0, r["reward_delta"]) for r in rows),
        "survived_30": last["step"] == 30 and last["stop_reason"] == "max_steps", "planner_requests": len(plans),
        "new_prefix_target_tokens": budget or None,
        "prefix_target": rate(sum(r["new_snapshot_tokens"] >= budget for r in planned), len(planned)),
        "formatter_complete_body": rate(sum(f["complete_body"] for f in formatted), len(formatted)),
        "actor_timeout": rate(sum(r["actor"]["status"] in TIMEOUT for r in rows), len(rows)),
        "actor_status": dict(Counter(r["actor"]["status"] for r in rows)),
        "formatter_status": dict(Counter(f["status"] for f in formatted)),
        "checker_status": dict(Counter(r["checker"]["status"] for r in rows if "checker" in r)),
        "keep_heading_steps": [r["step"] for r in rows if r["action_fallback"]],
    }

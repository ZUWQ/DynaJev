"""Snake information-format ablations with optional token-simulated planning."""

from __future__ import annotations

import json
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional

import yaml
from openai import OpenAI

from .base import BaseAgent, extract_boxed
from .planning_stream import (
    PlanningStream, STREAM_EXECUTION, execution_for, nullable_sum, register_case_agent,
)
from .jev import (
    JevClient,
    JevConfig,
    JevPolicy,
    append_jev_logs,
    write_jev_audit,
)


FORMAT_MODES = {
    "raw",
    "prompt_handoff",
    "fast_handoff",
    "fast_handoff_raw",
    "slow_handoff",
    "only_jev",
}
REFORMAT_MODES = {"fast_handoff", "fast_handoff_raw", "slow_handoff"}
DYNAMIC_PROMPT_KEYS = {
    "dynamic": "replan_check_prompt",
}
PLANNING_POLICIES = {"persistent", "fresh", *DYNAMIC_PROMPT_KEYS}


def replan_prompt_for_policy(
    prompts: Any, policy: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Resolve the same prompt for execution and reproducibility metadata."""
    key = DYNAMIC_PROMPT_KEYS.get(policy)
    if key is None:
        return None, None
    prompt = getattr(prompts, key.upper(), None)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Planning policy {policy!r} requires a nonempty {key!r}")
    return key, prompt

PROMPT_HANDOFF_INSTRUCTION = """## Mandatory early communication format
Your generated text, including the reasoning stream, MUST begin immediately
with the exact marker FAST_HANDOFF and this compact block before any preamble:
FAST_HANDOFF
SAFE: U->(x,y)[result]; D->(x,y)[result]; ...
TARGET: (x,y), remaining lifespan
ROUTE: comma-separated actions
RISKS: short collision, expiry, or uncertainty warning
END_FAST_HANDOFF
Do not begin with phrases such as "Okay", "Let's think", or a restatement of
the rules. After END_FAST_HANDOFF, continue deeper reasoning and obey the
original final-answer format.

"""
# 中文翻译：PROMPT_HANDOFF_INSTRUCTION
# ## 强制提前传达信息的格式
# 生成的文本（包括推理过程文本）必须立即以准确的标记 FAST_HANDOFF 开头，
# 并在任何开场白之前给出以下紧凑的信息块：
# FAST_HANDOFF
# SAFE: U->(x,y)[result]; D->(x,y)[result]; ...
# TARGET: (x,y), remaining lifespan
# ROUTE: comma-separated actions
# RISKS: short collision, expiry, or uncertainty warning
# END_FAST_HANDOFF
# 格式说明：SAFE 列出动作对应的坐标及结果；
# TARGET 填写目标坐标及剩余存续时间；ROUTE 填写以逗号分隔的动作；
# RISKS 填写简短的碰撞、过期或不确定性警告。
# 不要以 "Okay"、"Let's think" 等措辞或复述规则作为开头。
# 在 END_FAST_HANDOFF 之后，继续进行深入推理，
# 并遵守原有的最终回答格式。


FORMATTER_SYSTEM_PROMPT = """Convert the supplied visible Snake plan into a
compact decision handoff. The supplied state and deterministic action_context
are the only ground truth; do not repeat game rules or explain your work. Begin
the response immediately with FAST_HANDOFF and return exactly this schema:
FAST_HANDOFF
SAFE: U->(x,y)[exact action_context result]; ...
TARGET: (x,y), lifespan=integer
ROUTE: comma-separated actions
RISKS: one short warning or none
END_FAST_HANDOFF
For SAFE, copy every and only action in action_context.selectable_actions, its
coordinate from action_context.actions[action].target, and its exact result.
For TARGET, choose a coordinate only from a positive-valued entry in
state.foods and copy that entry's lifespan; never use the snake head as TARGET.
Derive ROUTE from the visible slow plan, using at most five action letters and
no spaces; write "uncertain" if it lacks a supported route. RISKS must contain
at most three words. Preserve uncertainty rather than inventing facts. Always
emit the exact final marker END_FAST_HANDOFF within the token budget.
"""
# 中文翻译：FORMATTER_SYSTEM_PROMPT
# 将所提供的可见贪吃蛇规划转换成紧凑的决策交接信息。
# 所提供的状态和确定性的 action_context 是唯一可信的事实依据；
# 不要重复游戏规则，也不要解释你的处理过程。
# 回答必须立即以 FAST_HANDOFF 开头，并严格使用以下格式：
# FAST_HANDOFF
# SAFE: U->(x,y)[exact action_context result]; ...
# TARGET: (x,y), lifespan=integer
# ROUTE: comma-separated actions
# RISKS: one short warning or none
# END_FAST_HANDOFF
# 格式说明：SAFE 中的结果必须与 action_context 完全一致；
# TARGET 给出目标坐标及整数形式的存续时间；ROUTE 填写以逗号分隔的动作；
# RISKS 填写一条简短警告，没有警告则填写 none。
# 对于 SAFE，必须逐一复制 action_context.selectable_actions 中的所有动作，
# 且不得包含其他动作；复制各动作在 action_context.actions[action].target
# 中的坐标，以及该动作的准确结果。
# 对于 TARGET，只能从 state.foods 中分值为正的条目选择坐标，
# 并复制该条目的 lifespan；绝不能将蛇头位置作为 TARGET。
# 从可见的慢思考规划中推导 ROUTE，最多使用五个动作字母，且不含空格；
# 如果规划中没有足以支持某条路线的信息，则填写 "uncertain"。
# RISKS 最多包含三个词。保留不确定性，不要编造事实。
# 始终在 token 预算内输出准确的结束标记 END_FAST_HANDOFF。


JEV_FORMATTER_SYSTEM_PROMPT = """Convert the supplied visible Snake plan into a
compact decision handoff. The current state is the factual source; use the
visible_slow_plan as strategic guidance and recheck it against that state.
Do not explain your work. Begin immediately with FAST_HANDOFF and use:
FAST_HANDOFF
SAFE: U->(x,y)[result]; ...
TARGET: (x,y), lifespan=integer
ROUTE: comma-separated actions
RISKS: one short warning or none
END_FAST_HANDOFF
Infer SAFE from the state using these Snake rules: state.snake is head first;
U changes y by +1, D by -1, L changes x by -1, R by +1. Avoid reversing
state.snake_dir, border cells at 0 or state.size-1, internal_obstacles, and
occupied body cells. The tail vacates its cell on a non-growing move; entering
a tail cell containing positive food causes a growing-tail collision. Food
entries are [x,y,lifespan,value]; positive food grows the snake. Actions happen
before food countdown updates. List only moves you can support, with their
target coordinates and result (move or eat_food); write SAFE: uncertain if
you cannot establish a safe move. No precomputed action results are supplied.
For TARGET, select a positive state.foods entry and copy its lifespan; do not
use the snake head. Derive ROUTE from the visible plan, at most five letters
separated by commas with no spaces; use uncertain if unsupported. RISKS has
at most three words. Emit END_FAST_HANDOFF within the output-token budget.
"""
# JEV 格式化指令：依据当前状态和上述游戏规则自行判断 SAFE；可见规划作为策略参考。
# 不提供预计算动作结果。保留 FAST_HANDOFF、SAFE、TARGET、ROUTE、RISKS 和结束标记；
# 无法确定时填写 uncertain，目标及存续时间取自正分食物，路线最多五步。


class SnakeFormatAgent(BaseAgent):
    """Generate, optionally reformat, then decide under one output-token cap.

    Without a planning policy, each timestep makes a fresh, capped request.
    Scheduled runs cache a full plan and reveal prefixes under the same split:

    ``planner_progress + formatter_cap + decision_cap == total_output_budget``.
    Cached generation costs are recorded separately from simulated progress.
    """

    # Game adapters override these hooks while sharing the planning protocol.
    GAME = "snake"
    EARLY_HANDOFF_INSTRUCTION = PROMPT_HANDOFF_INSTRUCTION
    JEV_FORMATTER_PROMPT = JEV_FORMATTER_SYSTEM_PROMPT
    QWEN_FORMATTER_PROMPT = FORMATTER_SYSTEM_PROMPT

    def __init__(
        self,
        prompts: Any,  # noqa: ANN401
        file: str,
        mode: str,
        planning_model_config: Optional[str],
        decision_model_config: Optional[str],
        total_output_budget: int,
        decision_budget: int,
        formatter_budget: int,
        decision_observation_tokens: int,
        formatter_model_config: Optional[str] = None,
        action_context_builder: Any = None,  # noqa: ANN401
        decision_provider: str = "qwen",
        jev_model_config: Optional[str] = None,
        jev_client: Optional[JevClient] = None,
        formatter_system_prompt: Optional[str] = None,
        append_raw_plan: bool = False,
        format_label: Optional[str] = None,
        planning_instruction: str = "",
        planning_prompt_label: Optional[str] = None,
        planning_instruction_position: str = "before_base",
        planning_policy: Optional[str] = None,
        planner_max_tokens: int = 4096,
        dynamic_planner_execution: str = "full",
        skill_fast_instruction: str = "",
        skill_slow_instruction: str = "",
        progress_callback: Any = None,
    ) -> None:
        if mode not in FORMAT_MODES:
            raise ValueError(f"Unknown format mode {mode!r}")
        if decision_provider not in {"qwen", "jev"}:
            raise ValueError(f"Unknown decision provider {decision_provider!r}")
        if mode == "only_jev" and decision_provider != "jev":
            raise ValueError("only_jev requires decision_provider='jev'")
        planning_enabled = mode != "only_jev"
        if (skill_fast_instruction or skill_slow_instruction) and (
            self.GAME != "snake" or decision_provider != "jev"
        ):
            raise ValueError("Snake skillbooks require the Snake Jev decision path")
        if planning_instruction and (skill_fast_instruction or skill_slow_instruction):
            raise ValueError("Use either a skillbook or a custom planning instruction")
        if planning_enabled and planning_model_config is None:
            raise ValueError("Planning modes require a planning model config")
        if decision_provider == "jev" and action_context_builder is not None:
            raise ValueError("Jev decisions use the state in the prompt only; omit action_context_builder")
        if decision_provider == "jev" and formatter_system_prompt and any(
            name in formatter_system_prompt.lower()
            for name in ("action_context", "selectable_actions")
        ):
            raise ValueError("Jev formatter prompts must not require a precomputed action table")
        if planning_policy is not None and planning_policy not in PLANNING_POLICIES:
            raise ValueError(f"Unknown planning policy {planning_policy!r}")
        if dynamic_planner_execution not in {"full", "stream"}:
            raise ValueError("dynamic_planner_execution must be full or stream")
        if planning_policy in DYNAMIC_PROMPT_KEYS and decision_provider != "jev":
            raise ValueError(f"{planning_policy} planning requires decision_provider='jev'")
        if planner_max_tokens <= 0:
            raise ValueError("planner_max_tokens must be positive")
        if decision_budget <= 0 or total_output_budget <= decision_budget:
            raise ValueError("Require 0 < decision_budget < total_output_budget")
        if decision_observation_tokens <= 0:
            raise ValueError("decision_observation_tokens must be positive")
        if planning_instruction_position not in {"before_base", "after_state"}:
            raise ValueError(
                "planning_instruction_position must be before_base or after_state"
            )
        if mode in REFORMAT_MODES:
            if formatter_model_config is None or formatter_budget <= 0:
                raise ValueError("Reformat modes require a positive formatter budget")
        else:
            formatter_budget = 0
            if formatter_system_prompt is not None or append_raw_plan:
                raise ValueError(
                    "Formatter overrides are only valid for reformat modes"
                )
        planner_budget = total_output_budget - decision_budget - formatter_budget
        if planner_budget <= 0:
            raise ValueError("Token allocations leave no planner budget")

        super().__init__(prompts=prompts, file=file, time_unit="token")
        self.mode = mode
        self.planning_enabled = planning_enabled
        self.total_output_budget = total_output_budget
        self.decision_budget = decision_budget if planning_enabled else 0
        self.formatter_budget = formatter_budget
        self.planner_budget = planner_budget if planning_enabled else 0
        self.planning_policy = planning_policy
        self.dynamic_planner_execution = dynamic_planner_execution
        self.planning_execution = execution_for(planning_policy, dynamic_planner_execution, planning_enabled)
        self._plan_stream: Optional[PlanningStream] = None
        self._stream_records: list[dict[str, Any]] = []
        self._stream_call_id: Optional[int] = None
        self.replan_check_prompt_key, self.replan_check_prompt = (
            replan_prompt_for_policy(prompts, planning_policy)
            if planning_enabled else (None, None)
        )
        self.planner_max_tokens = planner_max_tokens if planning_enabled else 0
        self._plan_cache: list[int] = []
        self._plan_visible = 0
        self._plan_id = 0
        self._plan_step = 0
        self._plan_origin_turn = 0
        self._plan_origin_state: dict[str, Any] = {}
        self._plan_prompt = ""
        self._plan_actions: list[dict[str, Any]] = []
        self._next_plan_reason = "initial"
        self.last_planning: dict[str, Any] = {}
        self.last_replan_call: Optional[dict[str, Any]] = None
        self.decision_observation_tokens = decision_observation_tokens if planning_enabled else 0
        self.decision_provider = decision_provider
        self.formatter_system_prompt = (
            formatter_system_prompt or (
                self.JEV_FORMATTER_PROMPT
                if decision_provider == "jev" else self.QWEN_FORMATTER_PROMPT
            )
        )
        self.append_raw_plan = append_raw_plan
        self.format_label = format_label or mode
        self.planning_instruction = planning_instruction.strip() if planning_enabled else ""
        self.planning_prompt_label = (planning_prompt_label or (
            "base" if not self.planning_instruction else "custom"
        )) if planning_enabled else None
        self.planning_instruction_position = planning_instruction_position
        # Keep the compiled text intact. No timescale filtering or online revision.
        self.skill_fast_instruction = skill_fast_instruction
        self.skill_slow_instruction = skill_slow_instruction if planning_enabled else ""
        self.progress_callback = progress_callback
        self.jev_config: Optional[JevConfig] = None
        self.jev_client: Optional[JevClient] = None
        self.jev_policy: Optional[JevPolicy] = None
        self.last_jev_call: Optional[dict[str, Any]] = None
        if decision_provider == "qwen":
            if decision_model_config is None:
                raise ValueError("Qwen decision provider requires a model config")
            self.config_model1(decision_model_config, decision_budget)
        else:
            if jev_client is None and jev_model_config is None:
                raise ValueError("Jev decision provider requires a model config")
            self.jev_config = (
                JevConfig.from_yaml(jev_model_config)
                if jev_client is None
                else jev_client.config
            )
            self.jev_client = (
                JevClient(self.jev_config) if jev_client is None else jev_client
            )
            self.jev_policy = self._make_jev_policy()
        if planning_enabled:
            self.config_model2(planning_model_config)
            if self.tokenizer is None:
                raise ValueError(f"{type(self).__name__} requires the planning tokenizer")
        self.formatter_model_config: Optional[dict[str, Any]] = None
        self.formatter_model: Optional[str] = None
        if formatter_model_config is not None and mode in REFORMAT_MODES:
            self._config_formatter(formatter_model_config)
        if action_context_builder is not None:
            self.set_action_context_builder(action_context_builder)
        register_case_agent(self)

    def _make_jev_policy(self) -> Any:
        """Allow games with structured actions to supply their own policy."""
        return JevPolicy(self.jev_client, self.GAME)

    def _decode_qwen_action(self, decision_text: str) -> str:
        candidate = re.sub(
            r"[^" + self.prompts.ALL_ACTIONS + "]", "", extract_boxed(decision_text)
        )
        if len(candidate) != 1:
            self.last_reactive_fallback = "missing_single_boxed_action"
            candidate = self.prompts.DEFAULT_ACTION
        return candidate

    def _config_formatter(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        api_key = self._resolve_env_var(config["api_key"])
        if not isinstance(api_key, str):
            raise TypeError("Formatter API key must resolve to a string")
        self.formatter_model_config = config
        self.llm_formatter = OpenAI(
            api_key=api_key,
            base_url=self._resolve_env_var(config.get("url")),
            timeout=config.get("request_timeout", 600),
            max_retries=0,
        )
        self.formatter_model = config["model"]

    @staticmethod
    def _params_with_cap(config: dict[str, Any], cap: int) -> dict[str, Any]:
        params = deepcopy(config.get("inference_parameters", {}))
        if "max_completion_tokens" in params:
            params["max_completion_tokens"] = cap
            params.pop("max_tokens", None)
        else:
            params["max_tokens"] = cap
        params.pop("stream", None)
        params.pop("stream_options", None)
        return params

    def _generate_capped(
        self,
        llm: OpenAI,
        model: str,
        config: dict[str, Any],
        messages: list[dict[str, str]],
        cap: int,
    ) -> tuple[str, int]:
        return self.generate(
            llm,
            model,
            messages,
            self._params_with_cap(config, cap),
        )

    def _truncate_information(self, text: str) -> tuple[str, int, bool]:
        assert self.tokenizer is not None
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        truncated = len(token_ids) > self.decision_observation_tokens
        visible_ids = token_ids[: self.decision_observation_tokens]
        return (
            self.tokenizer.decode(visible_ids, skip_special_tokens=False),
            len(visible_ids),
            truncated,
        )

    def _scheduled_plan(
        self, observation: dict[str, Any], planning_prompt: str
    ) -> tuple[str, Optional[int], str]:
        """Generate once, then reveal a monotonically growing token prefix."""
        if self.planning_execution == STREAM_EXECUTION:
            return self._streamed_plan(observation, planning_prompt)
        assert self.tokenizer is not None
        assert isinstance(self.llm2, OpenAI) and self.model2 is not None
        fresh = self.planning_policy == "fresh"
        exhausted = bool(self._plan_cache) and self._plan_visible >= len(self._plan_cache)
        started = fresh or not self._plan_cache or exhausted
        api_tokens = 0
        reason = None
        cap = min(self.planner_budget, self.planner_max_tokens) if fresh else self.planner_max_tokens
        if started:
            self._progress_stage("planner")
            reason = self._next_plan_reason or ("fresh" if fresh else "planner_exhausted")
            text, api_tokens = self._generate_capped(
                self.llm2, self.model2, self.model2_config,
                [{"role": "user", "content": planning_prompt}], cap,
            )
            if not 0 <= api_tokens <= cap:
                raise RuntimeError(f"Planner output tokens {api_tokens} exceed cap {cap}")
            # Use one token sequence for both slicing and exhaustion. Provider
            # usage may differ because generate() reconstructs thinking markers.
            self._plan_cache = self.tokenizer.encode(text, add_special_tokens=False)[:cap]
            if not self._plan_cache:
                raise ValueError("Planner returned no usable tokens")
            self._plan_visible = 0
            self._plan_step = 0
            self._plan_id += 1
            self._plan_origin_turn = observation["game_turn"]
            self._plan_origin_state = deepcopy(observation["state"])
            self._plan_prompt = planning_prompt
            self._plan_actions = []
            self._next_plan_reason = ""

        previous_visible = self._plan_visible
        self._plan_visible = min(len(self._plan_cache), previous_visible + self.planner_budget)
        self._plan_step += 1
        visible = self.tokenizer.decode(
            self._plan_cache[:self._plan_visible], skip_special_tokens=False
        )
        self.last_replan_call = None
        self.last_planning = {
            "planning_policy": self.planning_policy,
            "replan_check_prompt_key": self.replan_check_prompt_key,
            "plan_id": self._plan_id,
            "plan_origin_turn": self._plan_origin_turn,
            "planner_started": started,
            "planner_restart_reason": reason,
            "planner_generation_cap": cap,
            "planner_progress_budget": self.planner_budget,
            "planner_cached_tokens": len(self._plan_cache),
            "planner_visible_tokens": self._plan_visible,
            "planner_new_visible_tokens": self._plan_visible - previous_visible,
            "planner_cycle_step": self._plan_step,
            "planner_api_output_tokens": api_tokens,
            "planner_discarded_tokens": 0,
            "next_plan_reason": None,
            "replan_flag": None,
            "jev_replan_api_called": False,
            "jev_replan_latency_seconds": 0.0,
            "jev_replan_confidence": None,
            "jev_replan_probabilities": {},
            "jev_replan_usage": {},
        }
        return visible, api_tokens, self._plan_prompt

    def _streamed_plan(
        self, observation: dict[str, Any], planning_prompt: str,
    ) -> tuple[str, None, str]:
        if self._plan_stream is not None and self._plan_stream.exhausted():
            self._discard_cached_plan("planner_exhausted")
        started = self._plan_stream is None
        reason = self._next_plan_reason if started else None
        if started:
            self._plan_visible = 0
            self._plan_step = 0
            self._plan_id += 1
            self._plan_origin_turn = observation["game_turn"]
            self._plan_origin_state = deepcopy(observation["state"])
            self._plan_prompt = planning_prompt
            self._plan_actions = []
            self._next_plan_reason = ""
            params = self._params_with_cap(self.model2_config, self.planner_max_tokens)
            params.update(model=self.model2, messages=[{"role": "user", "content": planning_prompt}])
            # Providers differ in whether usage requires stream_options. Honor
            # an explicit setting; absent final usage remains unknown, never 0.
            stream_options = self.model2_config.get("inference_parameters", {}).get("stream_options")
            if stream_options is not None:
                params["stream_options"] = deepcopy(stream_options)
            self._completion_call_id += 1
            self._stream_call_id = self._completion_call_id
            self._plan_stream = PlanningStream(
                params=params,
                client_settings={"api_key": self.llm2.api_key, "base_url": self.llm2.base_url,
                                 "timeout": self.llm2.timeout, "max_retries": 0},
                tokenizer=self.tokenizer, cap=self.planner_max_tokens,
                retry_settings=self._retry_settings(self.model2_config),
                configured_retries="max_retries" in self.model2_config,
            )
            self._plan_stream.start()
        self._progress_stage("planner")
        before = time.monotonic()
        visible, new_tokens = self._plan_stream.read_prefix(self.planner_budget)
        wait_seconds = time.monotonic() - before
        self._plan_visible = self._plan_stream.visible_tokens
        self._plan_step += 1
        self.last_replan_call = None
        snapshot = self._plan_stream.snapshot()
        self.last_planning = {
            "planning_policy": self.planning_policy, "planning_execution": self.planning_execution,
            "replan_check_prompt_key": self.replan_check_prompt_key,
            "plan_id": self._plan_id, "plan_origin_turn": self._plan_origin_turn,
            "planner_started": started, "planner_restart_reason": reason,
            "planner_generation_cap": self.planner_max_tokens,
            "planner_progress_budget": self.planner_budget,
            "planner_cached_tokens": snapshot["received_tokens"],
            "planner_received_tokens": snapshot["received_tokens"],
            "planner_visible_tokens": self._plan_visible, "planner_new_visible_tokens": new_tokens,
            "planner_cycle_step": self._plan_step,
            # Streaming usage belongs to requests, not individual environment
            # steps. Final per-request totals are in planner_stream records.
            "planner_api_output_tokens": None,
            "planner_plan_api_output_tokens": snapshot["api_output_tokens"],
            "planner_usage_complete": snapshot["usage_complete"],
            "planner_prefix_wait_seconds": wait_seconds,
            "planner_discarded_tokens": 0, "next_plan_reason": None,
            "replan_flag": None, "jev_replan_api_called": False,
            "jev_replan_latency_seconds": 0.0, "jev_replan_confidence": None,
            "jev_replan_probabilities": {}, "jev_replan_usage": {},
        }
        return visible, None, self._plan_prompt

    def _plan_exhausted(self) -> bool:
        if self.planning_execution == STREAM_EXECUTION:
            return self._plan_stream is not None and self._plan_stream.exhausted()
        return self._plan_visible >= len(self._plan_cache)

    def close(self) -> None:
        if self._plan_stream is not None:
            self._discard_cached_plan("case_closed")

    def streaming_metrics(self, steps: int, formatter_tokens: int, decision_tokens: int) -> dict[str, Any]:
        if self.planning_execution != STREAM_EXECUTION:
            return {}
        self.close()
        records = self._stream_records
        total = nullable_sum(item["api_output_tokens"] for item in records)
        actual = nullable_sum([total, formatter_tokens, decision_tokens])
        return {
            "planner_api_requests": sum(len(item["attempts"]) for item in records),
            "planner_usage_complete": all(item["usage_complete"] for item in records),
            "planner_reported_output_tokens": sum(item["reported_output_tokens"] for item in records),
            "planner_received_output_tokens": sum(attempt["received_tokens"] for item in records for attempt in item["attempts"]),
            "planner_usage_unknown_requests": sum(attempt["completion_tokens"] is None for item in records for attempt in item["attempts"]),
            "total_planner_output_tokens": total,
            "mean_planner_output_tokens": None if total is None else total / steps if steps else 0,
            "total_actual_output_tokens": actual,
            "mean_actual_output_tokens": None if actual is None else actual / steps if steps else 0,
            "planner_stream_records": len(records),
        }

    def _discard_cached_plan(self, reason: str) -> None:
        stream = self._plan_stream
        record = None
        if stream is not None:
            stream.close(reason)
            record = {"plan_id": self._plan_id, "plan_origin_turn": self._plan_origin_turn,
                      "planning_execution": self.planning_execution, **stream.snapshot()}
            # Settle the closed request before fallible file I/O. The case's
            # final cleanup must not record it again if an audit write fails.
            self._plan_stream = None
            self._stream_records.append(record)
            if self.last_planning.get("plan_id") == self._plan_id:
                self.last_planning.update({
                    "planner_discarded_tokens": record["unrevealed_received_tokens"],
                    "planner_received_tokens": record["received_tokens"],
                    "planner_plan_api_output_tokens": record["api_output_tokens"],
                    "planner_usage_complete": record["usage_complete"],
                })
        else:
            self.last_planning["planner_discarded_tokens"] = max(
                0, len(self._plan_cache) - self._plan_visible
            )
        self.last_planning["next_plan_reason"] = reason
        self._plan_cache = []
        self._plan_visible = 0
        self._next_plan_reason = reason

        if record is not None:
            path = Path(self.file).with_suffix(".planner_stream.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            for attempt in record["attempts"]:
                self._audit_completion(self.llm2, self.model2_config, {
                    **attempt, "stage": "planning", "call_id": self._stream_call_id,
                    "plan_id": self._plan_id, "game_turn": self._plan_origin_turn,
                    "provider": "openai_compatible", "planning_execution": self.planning_execution,
                    "request": stream.params, "cancel_reason": reason,
                    "success": attempt["status"] == "completed",
                    "retry_scheduled": attempt["status"] == "retry",
                })

    def _jev_replan(self, observation: dict[str, Any]) -> str:
        assert self.jev_client is not None and self.jev_config is not None
        assert self.replan_check_prompt is not None
        self._progress_stage("jev_replan")
        state = {
            "game": self.GAME,
            "turn": observation["game_turn"],
            "plan_id": self._plan_id,
            "plan_origin_turn": self._plan_origin_turn,
            "original_planning_input": self._plan_prompt,
            "original_state": deepcopy(self._plan_origin_state),
            "current_state": deepcopy(observation["state"]),
            "executed_actions": deepcopy(self._plan_actions),
            "visible_slow_plan": self.plan,
        }
        criteria = {
            "REPLAN": "Discard the old plan and plan again from the current state.",
            "CONTINUE": "Keep the current plan and reveal its next prefix.",
        }
        call: dict[str, Any] = {
            "game_turn": observation["game_turn"],
            "plan_id": self._plan_id,
            "planning_policy": self.planning_policy,
            "replan_check_prompt_key": self.replan_check_prompt_key,
            "selected_key": None,
        }
        started = time.monotonic()
        self.last_planning["jev_replan_api_called"] = True
        try:
            flag = self.jev_client.choose(
                state=state, instructions=self.replan_check_prompt,
                criteria=criteria, question_id="replan",
            )
            if flag not in criteria:
                raise ValueError("Jev returned an invalid replan flag")
            call["selected_key"] = flag
            self.last_planning["replan_flag"] = flag
            response = self.jev_client.last_response or {}
            answer = response.get("answers", {}).get("replan", {})
            self.last_planning.update({
                "jev_replan_confidence": answer.get("confidence"),
                "jev_replan_probabilities": answer.get("probabilities", {}),
                "jev_replan_usage": response.get("usage") or {},
            })
            return flag
        except Exception as exc:
            call["error"] = str(exc).replace(self.jev_config.api_key, "[redacted]")[:300]
            self.last_planning["jev_replan_error"] = call["error"]
            raise
        finally:
            call["elapsed_seconds"] = time.monotonic() - started
            call["request"] = deepcopy(self.jev_client.last_request)
            call["response"] = deepcopy(self.jev_client.last_response)
            self.last_planning["jev_replan_latency_seconds"] = call["elapsed_seconds"]
            self._write_jev_audit(call, stage="replan")

    def after_step(
        self, observation: dict[str, Any], *, action: str,
        done: bool = False, reset: bool = False, has_next_step: bool = True,
    ) -> None:
        """Inspect the actual post-action state without replacing observe()."""
        if not self.planning_enabled or self.planning_policy is None:
            return
        if not self.last_planning or self.current_observation is None:
            raise RuntimeError("after_step requires a completed think()")
        self._plan_actions.append({
            "turn": self.current_observation["game_turn"], "action": action,
        })
        try:
            if done or not has_next_step or reset:
                reason = "environment_done" if done else (
                    "environment_reset" if reset else "max_steps"
                )
                self._discard_cached_plan(reason)
                return
            flag = self._jev_replan(observation) if self.planning_policy in DYNAMIC_PROMPT_KEYS else None
            if self._plan_exhausted():
                self._discard_cached_plan("planner_exhausted")
            elif flag == "REPLAN":
                self._discard_cached_plan("jev_replan")
            elif self.planning_policy == "fresh":
                self._discard_cached_plan("fresh")
        finally:
            self.logs["planning_trace"][-1] = json.dumps(self.last_planning, ensure_ascii=False)

    def _planning_prompt(self, base_prompt: str) -> str:
        if self.mode == "prompt_handoff":
            base_prompt = self.EARLY_HANDOFF_INSTRUCTION + base_prompt
        if self.skill_slow_instruction:
            return base_prompt + self._skill_block(self.skill_slow_instruction, "Slow")
        if not self.planning_instruction:
            return base_prompt
        if self.planning_instruction_position == "after_state":
            return (
                base_prompt
                + "\n## Required planning-process instruction\n"
                + "Apply this instruction now, using only the current state above. "
                + "Begin the reasoning directly with the requested state-specific "
                + "computations; do not spend the visible prefix restating the task "
                + "or game rules. Recompute facts rather than copying actions or "
                + "coordinates from prior episodes.\n"
                + self.planning_instruction
            )
        return (
            "## Optimized planning-process instruction\n"
            "Apply this reusable instruction to your reasoning process. "
            "Recompute every state-specific fact from the current state; do "
            "not copy actions or coordinates from prior episodes.\n"
            f"{self.planning_instruction}\n"
            f"## Base {self.GAME.capitalize()} planning task\n"
            + base_prompt
        )

    @staticmethod
    def _skill_block(instruction: str, role: str) -> str:
        if not instruction:
            return ""
        return (
            f"\n\n## Fixed Snake skills — {role}\n"
            "Apply each rule only when its guard holds in the current state. "
            "Recompute state-specific facts; follow the original task and output format.\n"
            + instruction
        )

    def _progress_stage(self, stage: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback(stage)

    def _decision_prompt(self, reactive_prompt: str, visible_information: str, turn: int) -> str:
        # The skill block is outside the bounded planning-information channel.
        prompt = reactive_prompt + self._skill_block(self.skill_fast_instruction, "Fast")
        if not self.planning_enabled:
            return prompt
        prompt += (
            "\n\n## Planning information channel\n"
            "Use this bounded channel as strategic guidance, not as ground truth.\n"
            + visible_information
        )
        if self.planning_policy is not None:
            prompt += (
                f"\n\nThis planning channel originated at turn {self._plan_origin_turn}; "
                f"the current turn is {turn}. "
                "Recheck its guidance against the current state."
            )
        return prompt

    def _formatter_prompt(
        self,
        observation: dict[str, Any],
        raw_plan: str,
    ) -> str:
        payload = {
            "turn": observation["game_turn"],
            "state": observation["state"],
            "visible_slow_plan": raw_plan,
        }
        if self.decision_provider == "qwen":
            payload["action_context"] = self.last_action_context
        if self.planning_policy is not None:
            payload["plan_origin_turn"] = self._plan_origin_turn
            payload["plan_id"] = self._plan_id
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _plan_information(self, raw_plan: str, formatted: str) -> str:
        if self.mode in {"raw", "prompt_handoff"}:
            return raw_plan
        if self.mode == "fast_handoff_raw" or self.append_raw_plan:
            return (
                formatted
                + "\n\n## Original visible slow-plan prefix\n"
                + raw_plan
            )
        if self.mode in {"fast_handoff", "slow_handoff"}:
            return formatted
        raise AssertionError(f"Unhandled mode {self.mode}")

    def _write_jev_audit(self, call: dict[str, Any], stage: str = "reactive") -> None:
        record = deepcopy(call)
        record["provider"] = "jev"
        record["stage"] = stage
        record["agent"] = f"{self.GAME}_format_ablation"
        record["format_mode"] = self.mode
        record["format_label"] = self.format_label
        if stage == "reactive":
            self.last_jev_call = record
        else:
            self.last_replan_call = record
        write_jev_audit(self.file, record)

    def _jev_decision(
        self,
        observation: dict[str, Any],
        decision_prompt: str,
    ) -> tuple[str, int]:
        if self.jev_policy is None:
            raise RuntimeError("Jev decision policy is not configured")
        self._progress_stage("jev_action")
        try:
            action = self.jev_policy.decide(
                observation=observation,
                reactive_prompt=decision_prompt,
            )
        except Exception:
            if self.jev_policy.last_call is not None:
                self._write_jev_audit(self.jev_policy.last_call)
            raise
        assert self.jev_policy.last_call is not None
        raw_action = action
        self.action = action
        self.jev_policy.last_call["raw_action"] = raw_action
        self.jev_policy.last_call["action"] = self.action
        self.jev_policy.last_call["reactive_fallback"] = (
            self.last_reactive_fallback
        )
        self._write_jev_audit(self.jev_policy.last_call)
        append_jev_logs(self.logs, self.jev_policy.last_call)
        self.logs["jev_api_called"].append(
            self.jev_policy.last_call.get("request") is not None
        )
        response = self.jev_policy.last_call.get("response")
        # Jev exposes service usage but no completion-token budget comparable
        # to Qwen. Its decision token count is deliberately recorded as zero.
        return json.dumps(response, ensure_ascii=False, sort_keys=True), 0

    @staticmethod
    def _format_metrics(text: str) -> dict[str, Any]:
        marker = text.find("FAST_HANDOFF")
        safe = re.search(r"\bSAFE\s*:", text)
        choice = re.search(r"\bCHOICE\s*:", text)
        route = re.search(r"\bROUTE\s*:", text)
        complete = all(
            [
                marker >= 0,
                safe is not None or choice is not None,
                route is not None,
                "END_FAST_HANDOFF" in text,
            ]
        )
        return {
            "fast_handoff_present": marker >= 0,
            "fast_handoff_at_start": 0 <= marker < 24,
            "safe_field_present": safe is not None,
            "route_field_present": route is not None,
            "complete_handoff": complete,
            "handoff_char_offset": marker if marker >= 0 else None,
        }

    @staticmethod
    def _grounding_metrics(
        text: str,
        state: dict[str, Any],
        action_context: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        """Score whether a handoff copies deterministic Snake facts correctly."""
        safe_line = re.search(r"^\s*SAFE\s*:\s*(.*?)\s*$", text, re.I | re.M)
        safe_entries: list[tuple[str, tuple[int, int], Optional[str]]] = []
        if safe_line is not None:
            entry_pattern = re.compile(
                r"\b([ULRD])\s*->\s*[\[(]\s*(-?\d+)\s*,\s*(-?\d+)\s*[\])]"
                r"(?:\s*\[([^\]]+)\])?",
                re.I,
            )
            safe_entries = [
                (
                    match.group(1).upper(),
                    (int(match.group(2)), int(match.group(3))),
                    match.group(4).strip() if match.group(4) else None,
                )
                for match in entry_pattern.finditer(safe_line.group(1))
            ]

        context_actions = (
            action_context.get("actions", {})
            if isinstance(action_context, dict)
            else {}
        )
        selectable = set(
            action_context.get("selectable_actions", [])
            if isinstance(action_context, dict)
            else []
        )
        selectable_hits = 0
        coordinate_hits = 0
        result_hits = 0
        seen_actions: list[str] = []
        for action, coordinate, result in safe_entries:
            detail = context_actions.get(action, {})
            seen_actions.append(action)
            selectable_hits += int(action in selectable)
            coordinate_hits += int(
                tuple(detail.get("target", ())) == coordinate
            )
            result_hits += int(
                result is not None and result == detail.get("result")
            )
        entry_count = len(safe_entries)
        safe_actions_exact = (
            entry_count > 0
            and len(seen_actions) == len(set(seen_actions))
            and set(seen_actions) == selectable
        )
        safe_coordinates_accurate = (
            entry_count > 0 and coordinate_hits == entry_count
        )
        safe_results_accurate = entry_count > 0 and result_hits == entry_count

        choice_match = re.search(
            r"^\s*CHOICE\s*:\s*best\s*=\s*([ULRD])\s*;\s*"
            r"backup\s*=\s*([ULRD])\s*$",
            text,
            re.I | re.M,
        )
        choice_actions_valid = bool(
            choice_match is not None
            and choice_match.group(1).upper() in selectable
            and choice_match.group(2).upper() in selectable
        )

        target_match = re.search(
            r"^\s*TARGET\s*:\s*[\[(]\s*(-?\d+)\s*,\s*(-?\d+)\s*[\])]"
            r"[^\n\r]*?(?:lifespan\s*=\s*)?(-?\d+)\s*$",
            text,
            re.I | re.M,
        )
        target_coordinate: Optional[tuple[int, int]] = None
        target_lifespan: Optional[int] = None
        if target_match is not None:
            target_coordinate = (
                int(target_match.group(1)),
                int(target_match.group(2)),
            )
            target_lifespan = int(target_match.group(3))
        positive_foods = {
            (int(x), int(y)): int(lifespan)
            for x, y, lifespan, value in state.get("foods", [])
            if int(value) > 0
        }
        target_is_positive_food = (
            target_coordinate is not None and target_coordinate in positive_foods
        )
        target_lifespan_accurate = bool(
            target_is_positive_food
            and target_lifespan == positive_foods[target_coordinate]
        )
        complete = SnakeFormatAgent._format_metrics(text)["complete_handoff"]
        decision_facts_grounded = (
            safe_actions_exact
            and safe_coordinates_accurate
            and safe_results_accurate
        ) if safe_line is not None else choice_actions_valid
        grounded = bool(
            complete
            and decision_facts_grounded
            and target_is_positive_food
            and target_lifespan_accurate
        )
        metrics = {
            "safe_entry_count": entry_count,
            "safe_action_precision": (
                selectable_hits / entry_count if entry_count else None
            ),
            "safe_coordinate_accuracy": (
                coordinate_hits / entry_count if entry_count else None
            ),
            "safe_result_accuracy": result_hits / entry_count if entry_count else None,
            "safe_actions_exact": safe_actions_exact,
            "safe_coordinates_accurate": safe_coordinates_accurate,
            "safe_results_accurate": safe_results_accurate,
            "target_coordinate": (
                list(target_coordinate) if target_coordinate is not None else None
            ),
            "target_lifespan": target_lifespan,
            "target_is_positive_food": target_is_positive_food,
            "target_lifespan_accurate": target_lifespan_accurate,
            "grounded_handoff": grounded,
        }
        if action_context is None:
            # No deterministic reference was supplied; these are unassessed,
            # not failed judgments. State-only target checks remain available.
            for key in (
                "safe_action_precision", "safe_coordinate_accuracy",
                "safe_result_accuracy", "safe_actions_exact",
                "safe_coordinates_accurate", "safe_results_accurate",
                "grounded_handoff",
            ):
                metrics[key] = None
        return metrics

    def _think_only_jev(self, observation: dict[str, Any]) -> None:
        """Choose from the current state; policy names only label independent runs."""
        decision_prompt = self.prompts.state_to_description(
            observation["state"], mode="reactive"
        )
        decision_prompt = self._decision_prompt(decision_prompt, "", observation["game_turn"])
        decision_text, _ = self._jev_decision(observation, decision_prompt)
        self.last_planning = {
            "planning_policy": self.planning_policy,
            "planning_enabled": False,
            "replan_check_prompt_key": None,
            "plan_id": None,
            "plan_origin_turn": None,
            "planner_started": False,
            "planner_restart_reason": None,
            "planner_generation_cap": 0,
            "planner_progress_budget": 0,
            "planner_cached_tokens": 0,
            "planner_visible_tokens": 0,
            "planner_new_visible_tokens": 0,
            "planner_cycle_step": 0,
            "planner_api_output_tokens": 0,
            "planner_discarded_tokens": 0,
            "next_plan_reason": None,
            "replan_flag": None,
            "jev_replan_api_called": False,
            "jev_replan_latency_seconds": 0.0,
            "jev_replan_confidence": None,
            "jev_replan_probabilities": {},
            "jev_replan_usage": {},
            # Jev provider usage remains in jev_usage, outside the slow-token budget.
            "simulated_step_tokens": 0,
        }
        self.logs["planning_trace"].append(json.dumps(self.last_planning, ensure_ascii=False))
        self._record_step(
            observation, raw_plan="", planning_prompt="", planner_tokens=0,
            formatter_prompt="", formatted="", formatter_tokens=0,
            visible_information="", visible_tokens=0, was_truncated=False,
            decision_prompt=decision_prompt, decision_text=decision_text,
            decision_tokens=0, total_tokens=0,
        )

    def think(self, timeout: Optional[float] = None) -> None:
        del timeout  # The explicit per-stage caps below are authoritative.
        if self.current_observation is None:
            raise ValueError(f"{type(self).__name__}.think() requires an observation")
        self.last_reactive_fallback = None
        observation = self.current_observation
        if not self.planning_enabled:
            self._think_only_jev(observation)
            return
        prompt_gen = self.prompts.state_to_description(
            observation["state"], mode="agile"
        )
        reactive_prompt = prompt_gen["reactive"]
        if self.decision_provider == "qwen":
            reactive_prompt = self.augment_reactive_prompt(reactive_prompt, observation)

        planning_prompt = self._planning_prompt(prompt_gen["planning"])
        assert isinstance(self.llm2, OpenAI) and self.model2 is not None
        if self.planning_policy is None:
            self._progress_stage("planner")
            raw_plan, planner_tokens = self._generate_capped(
                self.llm2,
                self.model2,
                self.model2_config,
                [{"role": "user", "content": planning_prompt}],
                self.planner_budget,
            )
        else:
            raw_plan, planner_tokens, planning_prompt = self._scheduled_plan(
                observation, planning_prompt
            )

        formatter_prompt = ""
        formatted = ""
        formatter_tokens = 0
        if self.mode in REFORMAT_MODES:
            if (
                self.llm_formatter is None
                or self.formatter_model is None
                or self.formatter_model_config is None
            ):
                raise RuntimeError("Formatter is not configured")
            formatter_prompt = self._formatter_prompt(observation, raw_plan)
            self._progress_stage("formatter")
            formatted, formatter_tokens = self._generate_capped(
                self.llm_formatter,
                self.formatter_model,
                self.formatter_model_config,
                [
                    {
                        "role": "system",
                        "content": self.formatter_system_prompt,
                    },
                    {"role": "user", "content": formatter_prompt},
                ],
                self.formatter_budget,
            )

        information_source = self._plan_information(raw_plan, formatted)
        visible_information, visible_tokens, was_truncated = (
            self._truncate_information(information_source)
        )
        decision_prompt = self._decision_prompt(
            reactive_prompt, visible_information, observation["game_turn"]
        )

        if self.decision_provider == "jev":
            decision_text, decision_tokens = self._jev_decision(
                observation,
                decision_prompt,
            )
        else:
            forced_action = self.forced_shared_action()
            decision_tokens = 0
            if forced_action is None:
                assert isinstance(self.llm1, OpenAI) and self.model1 is not None
                decision_text, decision_tokens = self._generate_capped(
                    self.llm1,
                    self.model1,
                    self.model1_config,
                    [{"role": "user", "content": decision_prompt}],
                    self.decision_budget,
                )
                candidate = self._decode_qwen_action(decision_text)
                self.action = self.enforce_shared_action(candidate)
            else:
                decision_text = f"\\boxed{{{forced_action}}}"
                self.action = forced_action
                self.last_reactive_fallback = "deterministic_single_action"

        total_tokens = nullable_sum([planner_tokens, formatter_tokens, decision_tokens])
        if not 0 <= formatter_tokens <= self.formatter_budget:
            raise RuntimeError("Formatter output exceeds its token cap")
        if not 0 <= decision_tokens <= self.decision_budget:
            raise RuntimeError("Decision output exceeds its token cap")
        budget_tokens = total_tokens
        if self.planning_policy is not None:
            budget_tokens = (
                self.last_planning["planner_new_visible_tokens"]
                + formatter_tokens
                + (self.decision_budget if self.decision_provider == "jev" else decision_tokens)
            )
            self.last_planning["simulated_step_tokens"] = budget_tokens
            self.logs["planning_trace"].append(json.dumps(self.last_planning, ensure_ascii=False))
        if budget_tokens > self.total_output_budget:
            raise RuntimeError(
                f"Accounted tokens {budget_tokens} exceed cap "
                f"{self.total_output_budget}"
            )
        self._record_step(
            observation, raw_plan=raw_plan, planning_prompt=planning_prompt,
            planner_tokens=planner_tokens, formatter_prompt=formatter_prompt,
            formatted=formatted, formatter_tokens=formatter_tokens,
            visible_information=visible_information, visible_tokens=visible_tokens,
            was_truncated=was_truncated, decision_prompt=decision_prompt,
            decision_text=decision_text, decision_tokens=decision_tokens,
            total_tokens=total_tokens,
        )

    def _record_step(
        self, observation: dict[str, Any], *, raw_plan: str, planning_prompt: str,
        planner_tokens: Optional[int], formatter_prompt: str, formatted: str,
        formatter_tokens: int, visible_information: str, visible_tokens: int,
        was_truncated: bool, decision_prompt: str, decision_text: str,
        decision_tokens: int, total_tokens: Optional[int],
    ) -> None:
        self.plan = raw_plan
        self.logs["plan"].append(raw_plan)
        self.logs["model2_prompt"].append(planning_prompt)
        self.logs["model2_response"].append(raw_plan)
        self.logs["model2_token_num"].append(planner_tokens)
        self.logs["formatter_prompt"].append(formatter_prompt)
        self.logs["formatter_response"].append(formatted)
        self.logs["formatter_token_num"].append(formatter_tokens)
        self.logs["plan_information"].append(visible_information)
        self.logs["plan_information_token_num"].append(visible_tokens)
        self.logs["plan_information_truncated"].append(was_truncated)
        metrics = self._format_metrics(visible_information)
        metrics.update(
            self._grounding_metrics(
                visible_information,
                observation["state"],
                self.last_action_context,
            )
        )
        for key, value in metrics.items():
            self.logs[key].append(value)
        self.logs["model1_prompt"].append(decision_prompt)
        self.logs["model1_response"].append(decision_text)
        self.logs["model1_token_num"].append(decision_tokens)
        self.logs["actual_total_output_tokens"].append(total_tokens)

    def truncate_logs(self) -> None:
        return

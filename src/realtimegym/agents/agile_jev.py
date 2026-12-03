"""AgileThinker planning paired with a Jev reactive policy."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Optional

from .base import BaseAgent
from .jev import (
    JevClient,
    JevConfig,
    JevPolicy,
    append_jev_logs,
    write_jev_audit,
)


class AgileJev(BaseAgent):
    """Reuse AgileThinker's slow planner and replace only its reactive model.

    ``internal_budget`` retains the same meaning it has in ``AgileThinker``:
    it is withheld from the slow planner on every turn. This ensures the two
    agile variants expose the same prefix of the same slow-model generation.
    Jev itself does not expose a token-budget or seed parameter.
    """

    def __init__(
        self,
        prompts: Any,  # noqa: ANN401 - dynamically loaded prompt module
        file: str,
        time_unit: str,
        model2_config: str,
        jev_model_config: str,
        internal_budget: int,
        game: str,
        client: Optional[JevClient] = None,
    ) -> None:
        super().__init__(prompts, file, time_unit)
        if internal_budget <= 0:
            raise ValueError("AgileJev internal_budget must be positive")
        self.config_model2(model2_config)
        self.internal_budget = internal_budget
        self.game = game
        self.config = (
            JevConfig.from_yaml(jev_model_config)
            if client is None
            else client.config
        )
        self.client = JevClient(self.config) if client is None else client
        self.policy = JevPolicy(self.client, game)
        self.last_call: Optional[dict[str, Any]] = None
        if self.time_unit == "token" and self.tokenizer is None:
            raise ValueError(
                "Tokenizer must be initialized for AgileJev under token-based "
                "time unit."
            )

    def truncate_logs(self) -> None:
        final_step = 0
        for i in range(len(self.logs["action"])):
            if "model2_prompt" in self.logs and self.logs["model2_prompt"][i] != "":
                final_step = i
        for col in self.logs:
            self.logs[col] = self.logs[col][:final_step]

    def think(self, timeout: Optional[float] = None) -> None:
        if self.current_observation is None or timeout is None:
            raise ValueError("AgileJev.think() requires an observation and timeout")
        self.last_reactive_fallback = None
        observation = self.current_observation
        self.state_string = observation["state_string"]
        game_turn = observation["game_turn"]
        prompt_gen = self.prompts.state_to_description(
            observation["state"], mode="agile"
        )

        planning_prompt = ""
        if self.gen_text == "":
            messages = [{"role": "user", "content": prompt_gen["planning"]}]
            planning_prompt = messages[-1]["content"]
        else:
            messages = []
        text, token_num, turn = self.planning_inference(
            messages, timeout, game_turn
        )
        self.plan = (
            "**Guidance from a Previous Thinking Model:** "
            f"Turn \\( t_1 = {turn} \\)\n{text}"
        )
        if self.log_thinking:
            self.logs["plan"].append(self.plan)
            self.logs["model2_prompt"].append(planning_prompt)
            self.logs["model2_response"].append(text)
        self.logs["model2_token_num"].append(token_num)

        reactive_prompt = prompt_gen["reactive"]
        for line in self.plan.split("\n"):
            reactive_prompt += f"> {line.strip()}\n"

        try:
            self.action = self.policy.decide(
                observation=observation,
                reactive_prompt=reactive_prompt,
            )
        except Exception:
            if self.policy.last_call is not None:
                self._write_audit(self.policy.last_call)
            raise
        assert self.policy.last_call is not None
        raw_action = self.action
        self.policy.last_call["raw_action"] = raw_action
        self.policy.last_call["action"] = self.action
        self.policy.last_call["reactive_fallback"] = self.last_reactive_fallback
        self._write_audit(self.policy.last_call)
        append_jev_logs(self.logs, self.policy.last_call)
        if self.log_thinking:
            self.logs["model1_prompt"].append(reactive_prompt)
            self.logs["model1_response"].append(
                json.dumps(
                    self.policy.last_call.get("response"),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        # Jev reports its own usage separately and has no comparable completion
        # token count, so this field is deliberately zero rather than estimated.
        self.logs["model1_token_num"].append(0)

    def _write_audit(self, call: dict[str, Any]) -> None:
        record = deepcopy(call)
        record["provider"] = "jev"
        record["stage"] = "reactive"
        record["agent"] = "agilejev"
        self.last_call = record
        write_jev_audit(self.file, record)

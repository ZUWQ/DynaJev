import re
from typing import Any, Optional

from .base import BaseAgent, extract_boxed


class ReactiveAgent(BaseAgent):
    def __init__(
        self,
        prompts: Any,  # noqa: ANN401 - prompts is a dynamically loaded module
        file: str,
        time_unit: str,
        model1_config: str,
        internal_budget: int,
        action_context_builder: Any = None,  # noqa: ANN401
    ) -> None:
        super().__init__(prompts, file, time_unit)
        self.config_model1(model1_config, internal_budget)
        if action_context_builder is not None:
            self.set_action_context_builder(action_context_builder)

    def truncate_logs(self) -> None:
        return

    def think(self, timeout: Optional[float] = None) -> None:
        assert self.current_observation is not None and timeout is not None
        budget = timeout
        observation = self.current_observation
        prompt_gen = self.prompts.state_to_description(
            observation["state"], mode="reactive"
        )
        prompt_gen = self.augment_reactive_prompt(prompt_gen, observation)
        messages = [{"role": "user", "content": prompt_gen}]
        forced_action = self.forced_shared_action()
        if forced_action is None:
            text, token_num = self.reactive_inference(messages, budget)
            self.action = re.sub(
                r"[^" + self.prompts.ALL_ACTIONS + "]", "", extract_boxed(text)
            )
            if self.action == "":
                self.action = self.prompts.DEFAULT_ACTION
            self.action = self.enforce_shared_action(self.action)
        else:
            self.action = forced_action
            text, token_num = f"\\boxed{{{forced_action}}}", 0
        if self.log_thinking:
            self.logs["plan"].append("N/A")
            self.logs["model1_prompt"].append(messages[-1]["content"])
            self.logs["model1_response"].append(text)
        self.logs["model1_token_num"].append(token_num)

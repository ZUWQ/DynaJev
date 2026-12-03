import re
from typing import Any, Optional

from .base import BaseAgent, extract_boxed


class AgileThinker(BaseAgent):
    def __init__(
        self,
        prompts: Any,  # noqa: ANN401 - prompts is a dynamically loaded module
        file: str,
        time_unit: str,
        model1_config: str,
        model2_config: str,
        internal_budget: int,
        action_context_builder: Any = None,  # noqa: ANN401
    ) -> None:
        super().__init__(prompts, file, time_unit)
        self.config_model1(model1_config, internal_budget)
        self.config_model2(model2_config)
        if action_context_builder is not None:
            self.set_action_context_builder(action_context_builder)
        if self.time_unit == "token":
            assert self.tokenizer is not None, (
                "Tokenizer must be initialized for agile agent under token-based time unit."
            )

    def truncate_logs(self) -> None:
        final_step = 0
        for i in range(len(self.logs["action"])):
            if "model2_prompt" in self.logs and self.logs["model2_prompt"][i] != "":
                final_step = i
        for col in self.logs:
            self.logs[col] = self.logs[col][:final_step]

    def think(self, timeout: Optional[float] = None) -> None:
        assert self.current_observation is not None and timeout is not None
        budget = timeout
        observation = self.current_observation
        self.state_string = observation["state_string"]
        game_turn = observation["game_turn"]
        prompt_gen = self.prompts.state_to_description(
            observation["state"], mode="agile"
        )
        prompt = ""
        if self.gen_text == "":  # check whether the last generation is finished
            messages = [{"role": "user", "content": prompt_gen["planning"]}]
            prompt = messages[-1]["content"]
        else:
            messages = []
        text, token_num, turn = self.planning_inference(messages, budget, game_turn)
        self.plan = f"""**Guidance from a Previous Thinking Model:** Turn \\( t_1 = {turn} \\)\n{text}"""
        if self.log_thinking:
            self.logs["plan"].append(self.plan)
            self.logs["model2_prompt"].append(prompt)
            self.logs["model2_response"].append(text)
        self.logs["model2_token_num"].append(token_num)

        prompt = prompt_gen["reactive"]
        if self.plan is not None:
            lines = self.plan.split("\n")
            for line in lines:
                prompt += f"> {line.strip()}\n"
        prompt = self.augment_reactive_prompt(prompt, observation)
        messages = [{"role": "user", "content": prompt}]
        forced_action = self.forced_shared_action()
        if forced_action is None:
            text, token_num = self.reactive_inference(
                messages, self.internal_budget
            )
            self.action = re.sub(
                r"[^" + self.prompts.ALL_ACTIONS + "]", "", extract_boxed(text)
            )
            if self.action == "" and self.action_context_builder is not None:
                self.action = self.prompts.DEFAULT_ACTION
            self.action = self.enforce_shared_action(self.action)
        else:
            self.action = forced_action
            text, token_num = f"\\boxed{{{forced_action}}}", 0
        if self.log_thinking:
            self.logs["model1_prompt"].append(prompt)
            self.logs["model1_response"].append(text)
        self.logs["model1_token_num"].append(token_num)

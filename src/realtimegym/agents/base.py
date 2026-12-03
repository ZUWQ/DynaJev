import os
import json
import logging
import math
import queue
import re
import threading
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, NoReturn, Optional, Union

import pandas as pd
import yaml
from openai import APIConnectionError, APIResponseValidationError, APIStatusError, OpenAI
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.models.auto.tokenization_auto import get_tokenizer_config

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass  # dotenv not installed, will use system environment variables only


class CompletionResponseError(ValueError):
    """A completion cannot be used because its response is empty or malformed."""


class BaseAgent:
    def __init__(
        self,
        prompts: Any,  # noqa: ANN401 - prompts is a dynamically loaded module
        file: str,
        time_unit: str,
    ) -> None:
        self.prompts = prompts
        self.file = file
        self.time_unit = time_unit
        self.model1 = None
        self.model2 = None
        self.tokenizer = None
        self.llm1 = None
        self.llm2 = None
        self.llm_critic = None
        self.llm_formatter = None
        self.internal_budget = 0

        self.logs = defaultdict(list)
        # better not set log_thinking to True for time-based budget, since storing logs can be slow and interfere with timing
        self.log_thinking = True if time_unit == "token" else False
        self.action = prompts.DEFAULT_ACTION
        self.to_flush = ""
        self.to_flush_turn = 0
        self.gen_turn = 0
        self.gen_accum = 0
        self.gen_text = ""
        self.gen_token = []
        self.gen_token_num = 0
        self.planning_queue = None
        self.planning_done = None
        self.planning_reasoning = False
        self.plan = ""
        self.state_string = ""

        # New API: store current observation
        self.current_observation = None
        self.audit_requests = False
        self._completion_call_id = 0
        self.planning_error = None
        self.last_reactive_fallback = None
        self.action_context_builder = None
        self.last_action_context = None

    def _resolve_env_var(
        self, value: Union[str, int, float, bool, None]
    ) -> Union[str, int, float, bool, None]:
        """
        Resolve environment variable references in config values.
        Supports ${VAR_NAME} syntax.

        Args:
            value: String that may contain ${VAR_NAME} references

        Returns:
            Resolved string with environment variables substituted
        """
        if not isinstance(value, str):
            return value

        # Match ${VAR_NAME} pattern
        pattern = r"\$\{([^}]+)\}"

        def replace_env_var(match: re.Match[str]) -> str:
            var_name = match.group(1)
            env_value = os.getenv(var_name)
            if env_value is None:
                raise ValueError(
                    f"Environment variable '{var_name}' not found. "
                    f"Please set it in your .env file or environment."
                )
            return env_value

        return re.sub(pattern, replace_env_var, value)

    def config_model1(self, model1_config: str, internal_budget: int) -> None:
        with open(model1_config, "r") as f:
            self.model1_config = yaml.safe_load(f)

        # Resolve environment variables in the shared provider credentials and URL.
        api_key = self._resolve_env_var(self.model1_config["api_key"])
        assert isinstance(api_key, str), "API key must be a string after resolution."

        self.llm1 = OpenAI(
            api_key=api_key,
            base_url=self._resolve_env_var(self.model1_config.get("url")),
            timeout=self.model1_config.get("request_timeout", 600),
            max_retries=0,
        )
        self.audit_requests |= self.model1_config.get("audit_requests", False)
        self.model1 = self.model1_config["model"]
        self.internal_budget = internal_budget

    def config_model2(self, model2_config: str) -> None:
        with open(model2_config, "r") as f:
            self.model2_config = yaml.safe_load(f)

        # Resolve environment variables in the shared provider credentials and URL.
        api_key = self._resolve_env_var(self.model2_config["api_key"])
        assert isinstance(api_key, str), "API key must be a string after resolution."

        self.llm2 = OpenAI(
            api_key=api_key,
            base_url=self._resolve_env_var(self.model2_config.get("url")),
            timeout=self.model2_config.get("request_timeout", 600),
            max_retries=0,
        )
        self.audit_requests |= self.model2_config.get("audit_requests", False)
        self.model2 = self.model2_config["model"]
        if "tokenizer" in self.model2_config:
            tokenizer_path = self._resolve_env_var(self.model2_config["tokenizer"])
            tokenizer_options = {
                "local_files_only": self.model2_config.get("tokenizer_local_files_only", False),
            }
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, **tokenizer_options)
            except ValueError as exc:
                if str(exc) != "Tokenizer class TokenizersBackend does not exist or is not currently imported.":
                    raise
                # New GLM tokenizer configs name the generic TokenizersBackend.
                # Older Transformers can read the same tokenizer.json through
                # PreTrainedTokenizerFast; keep the selected model's vocabulary.
                metadata = get_tokenizer_config(tokenizer_path, **tokenizer_options)
                extra_tokens = metadata.get("extra_special_tokens")
                if isinstance(extra_tokens, list):
                    # New configs use a list here; Transformers 4 expects a
                    # mapping and calls its list field additional_special_tokens.
                    tokenizer_options["extra_special_tokens"] = {}
                    tokenizer_options["additional_special_tokens"] = (
                        (metadata.get("additional_special_tokens") or []) + extra_tokens
                    )
                self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                    tokenizer_path, **tokenizer_options,
                )

    def observe(self, observation: dict[str, Any]) -> None:
        """
        Receive and store the current observation from the environment.

        Args:
            observation (dict): Observation containing state information
        """
        self.current_observation = observation

    def think(self, timeout: Optional[float] = None) -> NoReturn:
        """
        Process the current observation and decide on an action.

        Args:
            timeout: Time/token budget for thinking (optional, uses internal_budget if not provided)
        """
        raise NotImplementedError("This method should be overridden by subclasses.")

    def act(self) -> Optional[str]:
        """
        Return the chosen action. Returns None if no action was decided.

        Returns:
            action (str or None): The action to take, or None for default action
        """
        return self.action

    def set_action_context_builder(self, builder: Any) -> None:  # noqa: ANN401
        """Attach one policy-neutral context builder to this episode."""
        self.action_context_builder = builder

    def augment_reactive_prompt(
        self, prompt: str, observation: dict[str, Any]
    ) -> str:
        if self.action_context_builder is None:
            self.last_action_context = None
            return prompt
        context = self.action_context_builder.build(observation)
        self.last_action_context = context
        return prompt + self.action_context_builder.prompt_suffix(context)

    def enforce_shared_action(self, action: str) -> str:
        if self.action_context_builder is None or self.last_action_context is None:
            return action
        action, fallback = self.action_context_builder.enforce_action(
            action, self.last_action_context, self.prompts.DEFAULT_ACTION
        )
        if fallback is not None:
            self.last_reactive_fallback = fallback
        return action

    def forced_shared_action(self) -> Optional[str]:
        """Return the sole legal action when the shared context leaves no choice."""
        if self.last_action_context is None:
            return None
        selectable = self.last_action_context["selectable_actions"]
        if len(selectable) != 1:
            return None
        self.last_reactive_fallback = "deterministic_single_action"
        return selectable[0]

    def log(self, reward: float, reset: bool) -> None:
        assert self.current_observation is not None, "Current observation is not set!"
        if self.action_context_builder is not None:
            self.action_context_builder.record_transition(
                self.current_observation, self.action, reward, reset
            )
            self.logs["action_context"].append(
                json.dumps(
                    self.last_action_context,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            self.logs["action_context_hash"].append(
                self.action_context_builder.digest(self.last_action_context)
            )
        self.logs["render"].append(self.current_observation["state_string"])
        self.logs["action"].append(self.action)
        self.logs["reward"].append(reward)
        if reset:
            self.plan = ""
            if self.time_unit == "token":
                while self.gen_text != "":
                    self.planning_inference([], 80000, 0)
            else:
                while self.gen_text != "":
                    self.planning_inference([], 10.0 + self.internal_budget, 0)
            self.to_flush = ""
        df = pd.DataFrame(self.logs)
        df.to_csv(self.file)

    def resume_from_checkpoint(self, env: Any, checkpoint_file: str) -> None:  # noqa: ANN401
        df = pd.read_csv(checkpoint_file)
        self.logs = df.to_dict("list")  # remove unnamed column
        self.logs.pop("Unnamed: 0", None)
        self.truncate_logs()
        for a in self.logs["action"]:
            env.act(a)
        df = pd.DataFrame(self.logs)
        df.to_csv(self.file)

    def truncate_logs(self) -> NoReturn:
        raise NotImplementedError("This method should be overridden by subclasses.")

    def _completion_context(self, llm: OpenAI) -> tuple[str, dict[str, Any]]:
        for client_name, config_name, stage in (
            ("llm1", "model1_config", "reactive"),
            ("llm_critic", "critic_model_config", "critic"),
            ("llm_formatter", "formatter_model_config", "formatter"),
            ("llm2", "model2_config", "planning"),
        ):
            if llm is getattr(self, client_name, None):
                return stage, getattr(self, config_name, None) or {}
        return "planning", {}

    @staticmethod
    def _retry_settings(config: dict[str, Any]) -> tuple[int, float, float]:
        # Configs without retry fields retain the former 3 attempts / 1s, 2s waits.
        retries = config.get("max_retries", 2)
        base_delay = config.get("retry_base_delay", 1.0)
        max_delay = config.get("retry_max_delay", 2.0)
        if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 20:
            raise ValueError("max_retries must be an integer between 0 and 20")
        for name, value in (("retry_base_delay", base_delay), ("retry_max_delay", max_delay)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if max_delay < base_delay:
            raise ValueError("retry_max_delay must be at least retry_base_delay")
        return retries, float(base_delay), float(max_delay)

    def _audit_completion(self, llm: OpenAI, config: dict[str, Any], record: dict[str, Any]) -> None:
        if not (self.audit_requests or config.get("audit_requests", False)):
            return
        if record["stage"] == "reactive" and self.last_action_context is not None:
            record["action_context_hash"] = self.action_context_builder.digest(
                self.last_action_context
            )
        secret = getattr(llm, "api_key", None)

        def redact(value: Any) -> Any:
            if isinstance(value, dict):
                return {
                    key: redact(item) for key, item in value.items()
                    if str(key).lower().replace("-", "_") not in {
                        "api_key", "authorization", "proxy_authorization",
                        "access_token", "secret", "password", "x_api_key",
                    }
                }
            if isinstance(value, list):
                return [redact(item) for item in value]
            if isinstance(value, str) and isinstance(secret, str) and secret and secret != "EMPTY":
                return value.replace(secret, "[redacted]")
            return value

        path = Path(self.file).with_suffix(".requests.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(redact(record), ensure_ascii=False) + "\n")

    def _completion(
        self, llm: OpenAI, params: dict[str, Any],
        *, validate: Optional[Callable[[Any], Any]] = None,
    ) -> Any:
        """Retry a frozen request without rerunning the agent's planning step."""
        stage, config = self._completion_context(llm)
        max_retries, base_delay, max_delay = self._retry_settings(config)
        configured = "max_retries" in config
        frozen_params = deepcopy(params)
        self._completion_call_id += 1
        call_id = self._completion_call_id
        total_started = time.monotonic()
        for attempt in range(max_retries + 1):
            started = time.monotonic()
            response = None
            try:
                # SDK retries stay disabled; each iteration is one API attempt.
                response = llm.chat.completions.create(**deepcopy(frozen_params))
                if validate is not None:
                    validate(response)
            except (
                APIConnectionError, APIStatusError, APIResponseValidationError,
                json.JSONDecodeError, UnicodeDecodeError, CompletionResponseError,
            ) as exc:
                status = getattr(exc, "status_code", None)
                # Explicit retry policies match Jev. Legacy configs still fail fast
                # on permanent HTTP errors or invalid response data.
                retryable = configured or (
                    isinstance(exc, (APIConnectionError, APIStatusError))
                    and (status is None or status in (408, 409, 429) or status >= 500)
                )
                retry = retryable and attempt < max_retries
                delay = min(max_delay, base_delay * (2 ** attempt)) if retry else 0.0
                detail = str(exc)
                secret = getattr(llm, "api_key", None)
                if isinstance(secret, str) and secret and secret != "EMPTY":
                    detail = detail.replace(secret, "[redacted]")
                error = f"{type(exc).__name__}: {detail[:500]}"
                self._audit_completion(llm, config, {
                    "provider": "openai_compatible", "stage": stage,
                    "game_turn": (self.current_observation or {}).get("game_turn"),
                    "call_id": call_id, "attempt": attempt + 1, "max_retries": max_retries,
                    "success": False, "error": error, "status_code": status,
                    "retry_scheduled": retry, "retry_delay_seconds": delay,
                    "elapsed_seconds": time.monotonic() - started,
                    "total_elapsed_seconds": time.monotonic() - total_started,
                    "request": frozen_params,
                    "response": response.model_dump() if hasattr(response, "model_dump") else None,
                })
                if not retry:
                    logging.getLogger(__name__).error(
                        "%s [%s] 调用失败（已请求 %d 次），停止当前调用：%s",
                        frozen_params.get("model"), stage, attempt + 1, error,
                    )
                    raise
                logging.getLogger(__name__).warning(
                    "%s [%s] 调用失败：%s；等待 %g 秒后重试（%d/%d），重发原请求。",
                    frozen_params.get("model"), stage, error, delay, attempt + 1, max_retries,
                )
                time.sleep(delay)
                continue
            self._audit_completion(llm, config, {
                "provider": "openai_compatible", "stage": stage,
                "game_turn": (self.current_observation or {}).get("game_turn"),
                "call_id": call_id, "attempt": attempt + 1, "max_retries": max_retries,
                "success": True, "retry_scheduled": False, "retry_delay_seconds": 0.0,
                "elapsed_seconds": time.monotonic() - started,
                "total_elapsed_seconds": time.monotonic() - total_started,
                "request": frozen_params,
                "response": response.model_dump() if hasattr(response, "model_dump") else None,
            })
            return response
        raise RuntimeError("Completion attempts exhausted")

    def generate(
        self,
        llm: OpenAI,
        model: str,
        messages: list[dict[str, str]],
        sampling_params: dict[str, Any],
    ) -> tuple[str, int]:
        params = deepcopy(sampling_params)
        params["messages"] = messages
        params["model"] = model
        params.pop("stream", None)
        params.pop("stream_options", None)
        response = self._completion(
            llm, params, validate=lambda result: self._completion_text(result, model),
        )
        return self._completion_text(response, model)

    @staticmethod
    def _completion_text(response: Any, model: str) -> tuple[str, int]:
        choices = getattr(response, "choices", None)
        usage = getattr(response, "usage", None)
        if not isinstance(choices, list) or not choices or usage is None:
            raise CompletionResponseError("Completion is missing choices or token usage")
        message = getattr(choices[0], "message", None)
        if message is None:
            raise CompletionResponseError("Completion is missing its message")
        # vLLM has exposed parsed thinking under both names across releases.
        # A length-limited Qwen response can legitimately contain reasoning
        # only, so dropping this field incorrectly turns it into an empty reply.
        reasoning = getattr(message, "reasoning", None) or getattr(
            message, "reasoning_content", None
        )
        content = getattr(message, "content", None)
        if any(value is not None and not isinstance(value, str) for value in (reasoning, content)):
            raise CompletionResponseError("Completion content and reasoning must be text")
        text = ""
        if reasoning:
            text = "<think>" + reasoning
            # A length-truncated thought has not reached its closing delimiter.
            if content or getattr(choices[0], "finish_reason", None) != "length":
                text += "\n</think>\n"
        text += content or ""
        if not text:
            raise CompletionResponseError("Model returned an empty completion")
        token_num = getattr(usage, "completion_tokens", None)
        if "gemini" in model:
            total = getattr(usage, "total_tokens", None)
            prompt = getattr(usage, "prompt_tokens", None)
            if not all(isinstance(value, int) and not isinstance(value, bool) for value in (total, prompt)):
                raise CompletionResponseError("Completion is missing valid token usage")
            token_num = total - prompt
        if isinstance(token_num, bool) or not isinstance(token_num, int) or token_num < 0:
            raise CompletionResponseError("Completion is missing valid token usage")
        return text, token_num

    def start_planning_stream(
        self,
        llm: OpenAI,
        model: str,
        messages: list[dict[str, str]],
        sampling_params: dict[str, Any],
    ) -> None:
        self.planning_queue = queue.Queue()
        self.planning_done = threading.Event()
        self.planning_reasoning = False
        self.planning_error = None
        params = deepcopy(sampling_params)
        params["messages"] = messages
        params["model"] = model
        params["stream"] = True

        def planning_worker() -> None:
            assert self.planning_queue is not None, "Planning queue is not initialized!"
            assert self.planning_done is not None, (
                "Planning done event is not initialized!"
            )
            try:
                stream_obj = llm.chat.completions.create(**params)
                for chunk in stream_obj:
                    self.planning_queue.put(chunk)
                self.planning_done.set()
            except Exception as e:
                self.planning_error = e
                self.planning_done.set()

        threading.Thread(target=planning_worker, daemon=True).start()

    def get_planning_chunks(self) -> tuple[str, int]:
        text = ""
        token_num = 0
        assert self.planning_queue is not None, "Planning queue is not initialized!"
        if self.planning_error is not None:
            raise RuntimeError("Planning stream failed") from self.planning_error
        while not self.planning_queue.empty():
            chunk = self.planning_queue.get()
            if getattr(chunk, "usage", None) is not None:
                token_num = chunk.usage.completion_tokens
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning", None) or getattr(
                delta, "reasoning_content", None
            )
            if reasoning is not None:
                if not self.planning_reasoning:
                    text += "<think>"
                    self.planning_reasoning = True
                text += reasoning
            if (
                hasattr(delta, "content")
                and delta.content is not None
            ):
                if self.planning_reasoning:
                    text += "\n</think>\n"
                    self.planning_reasoning = False
                text += delta.content
            if hasattr(chunk, "usage") and chunk.usage is not None:
                token_num = chunk.usage.completion_tokens
        return text, token_num

    def is_planning_finished(self) -> bool:
        assert self.planning_done is not None, "Planning done event is not initialized!"
        return self.planning_done.is_set()

    def start_reactive_stream(
        self,
        llm: OpenAI,
        model: str,
        messages: list[dict[str, str]],
        sampling_params: dict[str, Any],
        max_time: float,
    ) -> tuple[str, int]:
        params = deepcopy(sampling_params)
        params["messages"] = messages
        params["model"] = model
        params["stream"] = True
        start_time = time.time()
        stream_obj = llm.chat.completions.create(**params)
        text, token_num = "", 0
        for chunk in stream_obj:
            if time.time() - start_time > max_time:
                break
            if getattr(chunk, "usage", None) is not None:
                token_num = chunk.usage.completion_tokens
            if not chunk.choices:
                continue
            if (
                hasattr(chunk.choices[0].delta, "content")
                and chunk.choices[0].delta.content is not None
            ):
                text += chunk.choices[0].delta.content
            if hasattr(chunk, "usage") and chunk.usage is not None:
                token_num = chunk.usage.completion_tokens
        stream_obj.close()
        current_time = time.time()
        if max_time - (current_time - start_time) > 0:
            time.sleep(max_time - (current_time - start_time))
        return text, token_num

    def reactive_inference(
        self, messages: list[dict[str, str]], budget: float
    ) -> tuple[str, int]:
        assert self.model1 is not None, "Reactive LLM is not initialized!"
        self.last_reactive_fallback = None
        sampling_params = deepcopy(self.model1_config.get("inference_parameters", {}))
        assert isinstance(self.llm1, OpenAI), "LLM1 is not an instance of OpenAI!"
        if self.time_unit == "token":
            if "max_completion_tokens" in sampling_params:
                sampling_params["max_completion_tokens"] = min(
                    self.internal_budget,
                    sampling_params["max_completion_tokens"],
                )
            else:
                sampling_params["max_tokens"] = min(
                    self.internal_budget,
                    sampling_params.get("max_tokens", 80000),
                )
            text, token_num = self.generate(
                self.llm1, self.model1, messages, sampling_params
            )
        else:
            text, token_num = self.start_reactive_stream(
                self.llm1,
                self.model1,
                messages,
                sampling_params,
                self.internal_budget,
            )
            time.sleep(budget - self.internal_budget)
        if "<think>" in text and "</think>" not in text:
            text += "</think>"
        if "oxed" in text.split("</think>")[-1]:
            return text, token_num
        ### s1 budget forcing ###
        self.last_reactive_fallback = "missing_boxed_answer"
        text += "\nTherefore, the final answer is \\boxed{"
        max_attempt = 3
        while max_attempt > 0:
            max_attempt -= 1
            new_params = deepcopy(sampling_params)
            new_params.pop("stream", None)
            new_params.pop("stream_options", None)
            new_params.update({
                "model": self.model1,
                "messages": messages + [{"role": "assistant", "content": text}],
                "temperature": 0,
                "top_p": 1,
            })
            if "max_completion_tokens" in sampling_params:
                new_params["max_completion_tokens"] = 1
            else:
                new_params["max_tokens"] = 1
            try:
                response = self._completion(self.llm1, new_params)
                if response.usage is not None:
                    token_num += response.usage.completion_tokens
                answer = (response.choices[0].message.content or "").strip()
                if (
                    answer and answer[0] in self.prompts.ALL_ACTIONS
                ):
                    text += answer[0] + "}"
                    self.last_reactive_fallback = "budget_forcing_answer"
                    break
            except (IndexError, AttributeError):
                pass
            if max_attempt == 0:
                text += self.prompts.DEFAULT_ACTION + "}"
                self.last_reactive_fallback = "budget_forcing_default"
        return text, token_num

    def planning_inference(
        self, messages: list[dict[str, str]], budget: float, game_turn: int
    ) -> tuple[str, int, int]:
        assert self.model2 is not None, "Planning LLM is not initialized!"
        token_num = 0
        assert isinstance(self.llm2, OpenAI), "LLM2 is not an instance of OpenAI!"
        sampling_params = deepcopy(self.model2_config.get("inference_parameters", {}))
        if self.time_unit == "token":
            # The original two-model scheduler reserves the fast model's
            # output budget when a new slow-planning cycle starts.  Agents
            # with another synchronous stage (for example a formatter) can
            # opt into a larger startup reserve without changing the legacy
            # AgileThinker behaviour.
            startup_reserve = getattr(
                self, "planning_startup_reserve", self.internal_budget
            )
            if messages != []:
                self.gen_turn = game_turn
                self.gen_accum = -startup_reserve
                self.gen_text, self.gen_token_num = self.generate(
                    self.llm2, self.model2, messages, sampling_params
                )
                token_num = self.gen_token_num
                if self.tokenizer is not None:
                    self.gen_token = self.tokenizer.encode(self.gen_text, add_special_tokens=False)
                    # Slice and advance on the SAME token sequence. The API's
                    # usage excludes reconstructed delimiters and can differ.
                    self.gen_token_num = len(self.gen_token)
            self.gen_accum += budget
            can_flush = (
                self.gen_accum >= self.gen_token_num or self.tokenizer is not None
            )
            if can_flush:
                self.to_flush_turn = self.gen_turn
                if self.gen_accum >= self.gen_token_num:
                    self.to_flush = self.gen_text
                elif self.tokenizer is not None:
                    self.to_flush = self.tokenizer.decode(
                        self.gen_token[: max(0, int(self.gen_accum))],
                        skip_special_tokens=False,
                    )
            text = self.to_flush
            turn = self.to_flush_turn
            self.to_flush = ""
            # check for completion: set the system in idle state
            if self.gen_accum + startup_reserve >= self.gen_token_num:
                self.gen_text = ""
        else:
            if messages != []:
                self.gen_turn = game_turn
                self.start_planning_stream(
                    self.llm2, self.model2, messages, sampling_params
                )
            time.sleep(budget - self.internal_budget)
            new_text, token_num = self.get_planning_chunks()
            self.gen_text += new_text
            text = self.gen_text
            turn = self.gen_turn
            if self.is_planning_finished():
                self.gen_text = ""
        return text, token_num, turn


def extract_boxed(text: str, default_value: str = "") -> str:
    """
    Extracts the \boxed{...} text from the input string.
    """
    pattern = r"oxed{"
    start_index = text.rfind(pattern)
    if start_index == -1:
        # Try to extract content enclosed in triple backticks if \boxed{...} is not found
        triple_backtick_pattern = r"```(.*?)```"
        matches = re.findall(triple_backtick_pattern, text, re.DOTALL)
        if matches:
            return matches[-1].strip()
        return default_value
    start_index += len(pattern) - 1
    stack = []
    for i in range(start_index, len(text)):
        if text[i] == "{":
            stack.append("{")
        elif text[i] == "}":
            if stack:
                stack.pop()
            if not stack:
                return text[start_index + 1 : i].strip()
    return default_value if default_value else text[start_index + 1 :].strip()

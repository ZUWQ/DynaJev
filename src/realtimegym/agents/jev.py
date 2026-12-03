"""TypeSafe Jev System One agent for RealtimeGym's discrete actions."""

from __future__ import annotations

import json
import logging
import math
import os
import random
import socket
import time
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import yaml

from .base import BaseAgent


class JevError(RuntimeError):
    """The TypeSafe API could not return a usable decision."""


def _validated_base_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except (TypeError, ValueError):
        raise ValueError("Jev url must be a valid HTTP(S) URL") from None
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or port == 0
    ):
        raise ValueError(
            "Jev url must be an HTTP(S) URL without credentials, query, or fragment"
        )
    return value.rstrip("/")


def _resolve_env(value: Any, environ: Mapping[str, str]) -> Any:
    if not isinstance(value, str):
        return value
    if value.startswith("${") and value.endswith("}") and value.count("${") == 1:
        name = value[2:-1]
        if name not in environ:
            raise ValueError(f"Environment variable {name!r} is required by Jev config")
        return environ[name]
    return value


@dataclass(frozen=True)
class JevConfig:
    """Connection settings for TypeSafe's hosted System One API."""

    api_key: str = field(repr=False)
    model: str = "jev-1.13.0"
    base_url: str = "https://api.typesafe.ai/v1"
    timeout: float = 30.0
    max_retries: int = 20
    retry_base_delay: float = 30.0
    retry_max_delay: float = 30.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", _validated_base_url(self.base_url))
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError("TYPESAFE_API_KEY is required for Jev")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Jev model must not be empty")
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("Jev request_timeout must be a positive finite number")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or not 0 <= self.max_retries <= 20
        ):
            raise ValueError("Jev max_retries must be an integer between 0 and 20")
        for name, value in (
            ("retry_base_delay", self.retry_base_delay),
            ("retry_max_delay", self.retry_max_delay),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"Jev {name} must be finite and nonnegative")
        if self.retry_max_delay < self.retry_base_delay:
            raise ValueError("Jev retry_max_delay must be at least retry_base_delay")

    @classmethod
    def from_yaml(
        cls, path: str | Path, environ: Optional[Mapping[str, str]] = None
    ) -> "JevConfig":
        environ = os.environ if environ is None else environ
        with Path(path).open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            raise ValueError("Jev model config must be a YAML mapping")
        allowed = {
            "api_key",
            "model",
            "url",
            "request_timeout",
            "max_retries",
            "retry_base_delay",
            "retry_max_delay",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError("Unknown Jev config fields: " + ", ".join(sorted(unknown)))
        values = {key: _resolve_env(value, environ) for key, value in raw.items()}
        if "url" in values:
            values["base_url"] = values.pop("url")
        if "request_timeout" in values:
            values["timeout"] = values.pop("request_timeout")
        for key, conversion in (
            ("timeout", float),
            ("max_retries", int),
            ("retry_base_delay", float),
            ("retry_max_delay", float),
        ):
            if key in values:
                if isinstance(values[key], bool):
                    continue
                try:
                    values[key] = conversion(values[key])
                except (TypeError, ValueError):
                    raise ValueError(f"Invalid numeric Jev config field {key!r}") from None
        return cls(**values)

    def public_dict(self) -> dict[str, Any]:
        """Return reproducibility metadata without the credential."""
        return {
            "model": self.model,
            "url": self.base_url,
            "request_timeout": self.timeout,
            "max_retries": self.max_retries,
            "retry_base_delay": self.retry_base_delay,
            "retry_max_delay": self.retry_max_delay,
        }


class JevClient:
    """Small synchronous client for one TypeSafe System One Choice question."""

    def __init__(self, config: JevConfig) -> None:
        self.config = config
        self.last_request: Optional[dict[str, Any]] = None
        self.last_response: Optional[dict[str, Any]] = None

    def _safe_error(self, text: Any) -> str:
        return str(text).replace(self.config.api_key, "[redacted]")[:300]

    def _retry_delay(self, retry_index: int, headers: Any) -> float:
        if self.config.retry_base_delay == self.config.retry_max_delay:
            return self.config.retry_base_delay
        delay = None
        if headers is not None:
            retry_after_ms = headers.get("retry-after-ms")
            if retry_after_ms is not None:
                try:
                    delay = float(retry_after_ms) / 1000
                except (TypeError, ValueError):
                    pass
            if delay is None:
                retry_after = headers.get("retry-after")
                if retry_after is not None:
                    try:
                        delay = float(retry_after)
                    except (TypeError, ValueError):
                        try:
                            target = parsedate_to_datetime(retry_after)
                            if target.tzinfo is None:
                                target = target.replace(tzinfo=timezone.utc)
                            delay = (
                                target - datetime.now(timezone.utc)
                            ).total_seconds()
                        except (TypeError, ValueError, OverflowError):
                            pass
        if delay is None:
            delay = self.config.retry_base_delay * (2**retry_index)
            delay *= random.uniform(0.75, 1.0)
        return max(0.0, min(delay, self.config.retry_max_delay))

    def _http_error_detail(self, body: bytes) -> str:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return ""
        if not isinstance(parsed, dict):
            return ""
        error = parsed.get("error")
        if isinstance(error, dict):
            error = error.get("message") or error.get("detail")
        if not isinstance(error, str):
            error = parsed.get("detail") or parsed.get("message")
        return ": " + self._safe_error(error) if isinstance(error, str) else ""

    def _request_json(
        self,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        validate: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            "Authorization": "Bearer " + self.config.api_key,
        }
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            # Freeze the full request once so retries use exactly the same prompt.
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            response_headers = None
            request = Request(self.config.base_url + path, data=data, headers=headers)
            try:
                with urlopen(request, timeout=self.config.timeout) as response:
                    body = response.read()
                try:
                    result = json.loads(body.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    raise JevError("TypeSafe API returned invalid JSON") from None
                if not isinstance(result, dict):
                    raise JevError("TypeSafe API response must be a JSON object")
                if "error" in result:
                    raise JevError("TypeSafe API returned an error response")
                if validate is not None:
                    validate(result)
                return result
            except HTTPError as exc:
                status = exc.code
                response_headers = exc.headers
                try:
                    error_body = exc.read()
                except (OSError, HTTPException):
                    error_body = b""
                finally:
                    exc.close()
                detail = self._http_error_detail(error_body)
                error = f"TypeSafe API returned HTTP {status}{detail}"
            except (TimeoutError, socket.timeout):
                error = f"TypeSafe API timed out after {self.config.timeout:g} seconds"
            except URLError as exc:
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    error = f"TypeSafe API timed out after {self.config.timeout:g} seconds"
                else:
                    error = "Cannot connect to TypeSafe API: " + self._safe_error(exc.reason)
            except OSError as exc:
                error = "TypeSafe API request failed: " + self._safe_error(exc)
            except HTTPException:
                error = "TypeSafe API returned an incomplete HTTP response"
            except JevError as exc:
                error = self._safe_error(exc)
            if attempt + 1 == attempts:
                raise JevError(f"{error} after {attempt + 1} attempts") from None
            delay = self._retry_delay(attempt, response_headers)
            logging.getLogger(__name__).warning(
                "Jev 请求失败：%s；等待 %g 秒后重试（%d/%d），重发原请求。",
                error, delay, attempt + 1, self.config.max_retries,
            )
            time.sleep(delay)

    def check_connection(self) -> list[str]:
        result = self._request_json("/models")
        models = result.get("models")
        if not isinstance(models, list):
            raise JevError("TypeSafe API returned an invalid /models response")
        names = [
            item["name"]
            for item in models
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        ]
        if not names:
            raise JevError("TypeSafe API returned no model aliases")
        return names

    def choose(
        self,
        *,
        state: dict[str, Any],
        instructions: str | dict[str, Any] | list[Any],
        criteria: dict[str, Any],
        question_id: str = "action",
    ) -> str:
        if not 2 <= len(criteria) <= 255:
            raise ValueError("Jev Choice criteria must contain between 2 and 255 options")
        if not question_id:
            raise ValueError("Jev Choice question_id must not be empty")
        payload = {
            "state": state,
            "model": self.config.model,
            "questions": {
                question_id: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }
        self.last_request = deepcopy(payload)
        self.last_response = None

        def validate(result: dict[str, Any]) -> None:
            self.last_response = deepcopy(result)
            answers = result.get("answers")
            answer = answers.get(question_id) if isinstance(answers, dict) else None
            if not isinstance(answer, dict) or answer.get("type") != "choice":
                raise JevError("TypeSafe API returned no Choice answer")
            choice = answer.get("choice")
            if not isinstance(choice, str) or choice not in criteria:
                raise JevError("TypeSafe API selected an unknown Choice option")
            probabilities = answer.get("probabilities")
            if not isinstance(probabilities, dict) or choice not in probabilities:
                raise JevError("TypeSafe API returned invalid Choice probabilities")

        result = self._request_json("/systemone", payload, validate=validate)
        return result["answers"][question_id]["choice"]


_ACTIONS = {
    "freeway": {
        "move_up": ("U", "Move one lane upward toward the goal."),
        "move_down": ("D", "Move one lane downward away from the goal."),
        "stay": ("S", "Stay in the current lane for this turn."),
    },
    "snake": {
        "move_left": ("L", "Move the snake head one cell left."),
        "move_right": ("R", "Move the snake head one cell right."),
        "move_up": ("U", "Move the snake head one cell up."),
        "move_down": ("D", "Move the snake head one cell down."),
    },
    "overcooked": {
        "move_up": ("U", "Move or face up."),
        "move_down": ("D", "Move or face down."),
        "move_left": ("L", "Move or face left."),
        "move_right": ("R", "Move or face right."),
        "interact": ("I", "Interact with the tile currently being faced."),
        "stay": ("S", "Stay and do nothing for this turn."),
    },
}


class JevPolicy:
    """Reusable Jev reactive policy shared by direct and agile agents."""

    def __init__(self, client: JevClient, game: str) -> None:
        if game not in _ACTIONS:
            raise ValueError(f"Unsupported Jev game {game!r}")
        self.client = client
        self.game = game
        self.last_call: Optional[dict[str, Any]] = None

    def _raw_choices(self) -> dict[str, dict[str, Any]]:
        actions = _ACTIONS[self.game]
        return {
            key: {"action": action, "meaning": meaning}
            for key, (action, meaning) in actions.items()
        }

    def decide(
        self,
        *,
        observation: dict[str, Any],
        reactive_prompt: str,
    ) -> str:
        choices = self._raw_choices()
        key_to_action = {
            key: detail["action"] for key, detail in choices.items()
        }
        # The reactive prompt already describes the current game state.
        state = {"game": self.game, "turn": observation["game_turn"]}
        instructions = {
            "task": "Select the single best action for the current turn.",
            "reactive_prompt": reactive_prompt,
            "selection_rule": (
                "Follow the reactive_prompt and return exactly one listed "
                "option key; do not invent hidden state."
            ),
        }

        started = time.monotonic()
        try:
            selected = self.client.choose(
                state=state,
                instructions=instructions,
                criteria=choices,
                question_id="action",
            )
        except Exception as exc:
            self.last_call = {
                "game_turn": observation["game_turn"],
                "elapsed_seconds": time.monotonic() - started,
                "selected_key": None,
                "action": None,
                "error": f"{type(exc).__name__}: {exc}",
                "request": deepcopy(self.client.last_request),
                "response": deepcopy(self.client.last_response),
            }
            raise
        action = key_to_action[selected]
        self.last_call = {
            "game_turn": observation["game_turn"],
            "elapsed_seconds": time.monotonic() - started,
            "selected_key": selected,
            "action": action,
            "request": deepcopy(self.client.last_request),
            "response": deepcopy(self.client.last_response),
        }
        return action


def write_jev_audit(file: str, call: dict[str, Any]) -> None:
    """Persist one Jev decision without authentication headers."""
    audit_path = Path(file).with_suffix(".requests.jsonl")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(call, ensure_ascii=False) + "\n")


def append_jev_logs(logs: Any, call: dict[str, Any]) -> None:  # noqa: ANN401
    response = call.get("response") or {}
    answers = response.get("answers", {})
    answer = answers.get("action", {}) if isinstance(answers, dict) else {}
    logs["jev_selected_key"].append(call.get("selected_key"))
    logs["jev_latency_seconds"].append(call["elapsed_seconds"])
    logs["jev_confidence"].append(answer.get("confidence"))
    logs["jev_probabilities"].append(
        json.dumps(answer.get("probabilities"), ensure_ascii=False, sort_keys=True)
    )
    logs["jev_usage"].append(
        json.dumps(response.get("usage"), ensure_ascii=False, sort_keys=True)
    )


class JevAgent(BaseAgent):
    """Choose one discrete game action per turn with Jev System One."""

    def __init__(
        self,
        prompts: Any,
        file: str,
        game: str,
        model_config: str,
        client: Optional[JevClient] = None,
        time_unit: str = "turn",
    ) -> None:
        super().__init__(prompts=prompts, file=file, time_unit=time_unit)
        self.game = game
        self.config = JevConfig.from_yaml(model_config) if client is None else client.config
        self.client = JevClient(self.config) if client is None else client
        self.policy = JevPolicy(self.client, game)
        self.last_call: Optional[dict[str, Any]] = None

    def truncate_logs(self) -> None:
        return

    def think(self, timeout: Optional[float] = None) -> None:
        del timeout  # System One exposes no token/time budget parameter.
        if self.current_observation is None:
            raise ValueError("JevAgent.think() requires a preceding observation")
        self.last_reactive_fallback = None
        observation = self.current_observation
        prompt = self.prompts.state_to_description(
            observation["state"], mode="reactive"
        )
        try:
            self.action = self.policy.decide(
                observation=observation,
                reactive_prompt=prompt,
            )
        except Exception:
            assert self.policy.last_call is not None
            self._write_audit(self.policy.last_call)
            raise
        assert self.policy.last_call is not None
        raw_action = self.action
        self.policy.last_call["raw_action"] = raw_action
        self.policy.last_call["action"] = self.action
        self.policy.last_call["reactive_fallback"] = self.last_reactive_fallback
        self._write_audit(self.policy.last_call)
        append_jev_logs(self.logs, self.policy.last_call)

    def _write_audit(self, call: dict[str, Any]) -> None:
        """Persist successful and failed calls without authentication headers."""
        record = deepcopy(call)
        record["provider"] = "jev"
        record["stage"] = "reactive"
        record["agent"] = "jev"
        self.last_call = record
        write_jev_audit(self.file, record)

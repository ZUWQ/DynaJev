"""Resolve Snake model-role configurations without calling model services."""

from __future__ import annotations

import argparse
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "configs/snake-format-models.yaml"
MODEL_ROLES = ("planner", "fast_formatter", "slow_formatter")
FORMATTER_ROLES = {
    "fast_handoff": "fast_formatter",
    "fast_handoff_raw": "fast_formatter",
    "slow_handoff": "slow_formatter",
}


def _read_mapping(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        # YAML parser diagnostics can contain lines with literal credentials.
        raise ValueError(f"Invalid YAML in {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _resolve(value: str, *, required: bool) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ and required:
            raise ValueError(f"Environment variable {name!r} is missing; set it in .env or the terminal")
        return os.environ.get(name, match.group(0))

    return re.sub(r"\$\{([^}]+)\}", replace, value)


def _public_parameters(value: Any) -> Any:
    """Exclude credentials even when supplied through extra headers/body."""
    if isinstance(value, dict):
        return {
            key: _public_parameters(item)
            for key, item in value.items()
            if str(key).lower().replace("-", "_") not in {
                "api_key", "authorization", "proxy_authorization", "access_token",
                "secret", "password", "x_api_key",
            }
        }
    if isinstance(value, list):
        return [_public_parameters(item) for item in value]
    return deepcopy(value)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    registry: Path
    config_paths: dict[str, Path]
    models: dict[str, dict[str, Any]]

    def formatter_config(self, mode: str) -> str | None:
        role = FORMATTER_ROLES.get(mode)
        return str(self.config_paths[role]) if role else None

    def public_dict(self) -> dict[str, Any]:
        return {
            "model_profile": self.name,
            "model_registry": str(self.registry),
            "models": deepcopy(self.models),
        }


def load_model_profile(
    registry: Path = DEFAULT_REGISTRY,
    name: str | None = None,
    *,
    check_environment: bool = True,
) -> ModelProfile:
    # Same precedence as BaseAgent: existing terminal variables override .env.
    load_dotenv(ROOT / ".env")
    registry = Path(registry).expanduser().resolve()
    document = _read_mapping(registry)
    profiles = document.get("model_profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"model_profiles must be a nonempty mapping in {registry}")
    name = document.get("active_profile") if name is None else name
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Model profile names must use letters, digits, underscores, dots or hyphens")
    if name not in profiles:
        raise ValueError(f"Unknown model profile {name!r}; available: {', '.join(map(str, profiles))}")
    roles = profiles[name]
    if not isinstance(roles, dict):
        raise ValueError(f"Model profile {name!r} must map roles to config paths")

    paths = {}
    models = {}
    for role in MODEL_ROLES:
        location = roles.get(role)
        if not isinstance(location, str) or not location.strip():
            raise ValueError(f"Model profile {name!r} requires a {role} config path")
        path = Path(location).expanduser()
        path = (registry.parent / path).resolve()
        config = _read_mapping(path)
        if not isinstance(config.get("model"), str) or not config["model"].strip():
            raise ValueError(f"Missing model name in {path}")
        key = config.get("api_key")
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Missing api_key or environment reference in {path}")
        if check_environment and not _resolve(key, required=True).strip():
            raise ValueError(f"Empty resolved API key for {role} in {path}")
        params = config.get("inference_parameters", {})
        if not isinstance(params, dict):
            raise ValueError(f"inference_parameters must be a mapping in {path}")
        public = {
            "config": str(path),
            "model": config["model"],
            "inference_parameters": _public_parameters(params),
        }
        for field in ("url", "tokenizer"):
            if field in config:
                value = config[field]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{field} must be a nonempty string in {path}")
                public[field] = _resolve(value, required=check_environment)
                if check_environment and not public[field].strip():
                    raise ValueError(f"Empty resolved {field} in {path}")
        for field in (
            "request_timeout", "max_retries", "retry_base_delay", "retry_max_delay",
            "audit_requests", "tokenizer_local_files_only",
        ):
            if field in config:
                public[field] = config[field]
        if role == "planner" and "tokenizer" not in public:
            raise ValueError(f"Planner requires a tokenizer in {path}")
        if role == "planner" and check_environment and public.get("tokenizer_local_files_only"):
            if not Path(public["tokenizer"]).is_dir():
                raise ValueError(f"Local planner tokenizer directory is missing: {public['tokenizer']}")
        paths[role] = path
        models[role] = public
    return ModelProfile(name, registry, paths, models)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--model-profiles", nargs="+")
    args = parser.parse_args()
    try:
        profiles = [
            load_model_profile(args.model_registry, name)
            for name in (args.model_profiles or [None])
        ]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for profile in profiles:
        print(f"模型配置检查通过：{profile.name}，Planner={profile.models['planner']['model']}", flush=True)
    print("仅检查配置、环境变量和本地目录；tokenizer 在实验初始化时加载。", flush=True)


if __name__ == "__main__":
    main()

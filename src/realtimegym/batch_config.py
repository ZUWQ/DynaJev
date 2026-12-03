"""Freeze the selected Snake batch configs before starting any workers.

The shell owns the private directory and removes it after all workers exit.
Only config_snapshot.json is copied to the permanent results directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

import yaml
from dotenv import load_dotenv

from realtimegym.model_profiles import (
    DEFAULT_REGISTRY, MODEL_ROLES, ROOT, _read_mapping, load_model_profile,
)


SNAPSHOT_PROTOCOL = "snake-batch-config-v1"
ROUND_PROTOCOL = "snake-fixed-skill-round-v1"
from realtimegym.paths import DEFAULT_V0_SKILLBOOK

DEFAULT_SKILLBOOK = DEFAULT_V0_SKILLBOOK


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_skill_snapshot(path: Path, book: "Skillbook") -> None:
    """Commit all original bytes together; interruption must not leave half a book."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(book.raw)
        temporary.chmod(0o444)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Skillbook:
    raw: bytes
    fast: str
    slow: str
    metadata: dict[str, Any]


class SkillbookError(ValueError):
    """Safe-to-print validation failure, separate from credential-bearing YAML errors."""


def load_skillbook(path: Path) -> Skillbook:
    """Read once, validate compiled channels, preserve the exact book bytes."""
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"技能库存在重复 JSON 字段：{key}")
            result[key] = value
        return result

    raw = Path(path).read_bytes()
    document = json.loads(raw, object_pairs_hook=unique_pairs)
    if not isinstance(document, dict) or document.get("protocol") != "snake-skillbook-v1":
        raise ValueError("技能库 protocol 必须是 snake-skillbook-v1")
    version = document.get("version")
    if type(version) is not int or version < 0:
        raise ValueError("技能库 version 必须是非负整数")
    skills = document.get("skills")
    if not isinstance(skills, list) or not skills:
        raise ValueError("技能库 skills 必须是非空列表")
    ids = [skill.get("skill_id") if isinstance(skill, dict) else None for skill in skills]
    if any(not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_\-]+", item) for item in ids):
        raise ValueError("技能库 skill_id 无效")
    if len(ids) != len(set(ids)):
        raise ValueError("技能库 skill_id 重复")
    instructions = document.get("instructions")
    if not isinstance(instructions, dict):
        raise ValueError("技能库缺少 instructions")
    for role in ("fast", "slow"):
        text = instructions.get(role)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"instructions.{role} 不能为空")
        headings = re.findall(r"^\[([A-Za-z0-9_\-]+)\]", text, flags=re.M)
        if len(headings) != len(ids) or set(headings) != set(ids):
            raise ValueError(f"instructions.{role} 必须用 [skill_id] 逐条覆盖全部技能一次")
    metadata = {
        "skills_enabled": True, "skill_version": version,
        "skillbook_sha256": hashlib.sha256(raw).hexdigest(), "skill_ids": ids,
        "fast_skill_ids": ids, "slow_skill_ids": ids,
        "fast_skill_chars": len(instructions["fast"]), "slow_skill_chars": len(instructions["slow"]),
    }
    return Skillbook(raw, instructions["fast"], instructions["slow"], metadata)


def stable_config(value: Any) -> Any:
    """Exclude locations/attempt IDs, retaining effective, public settings."""
    ignored = {"config", "model_registry", "source_registry", "source_jev_config",
               "runtime_registry", "runtime_jev_config", "runtime_skillbook",
               "batch_config_id", "frozen_at", "config_snapshot", "config_frozen_at"}
    if isinstance(value, dict):
        # Provider parameters can themselves contain keys such as "config".
        # Only our routing metadata is disposable, never a provider's settings.
        return {key: (deepcopy(item) if key == "inference_parameters" else stable_config(item))
                for key, item in value.items() if key not in ignored}
    if isinstance(value, list):
        return [stable_config(item) for item in value]
    return value


def implementation_digest() -> str:
    paths = ["scripts/run_snake_format_ablation_jev.sh", "scripts/run_snake_format_ablation.py",
             "src/realtimegym/batch_config.py", "src/realtimegym/agents/format_ablation.py",
             "src/realtimegym/agents/planning_stream.py",
             "src/realtimegym/prompts/snake.py", "src/realtimegym/prompts/snake.yaml"]
    return digest({name: file_digest(ROOT / name) for name in paths})


def completed_case(case_dir: Path, expected: Mapping[str, Any], max_steps: int) -> dict[str, Any] | None:
    """Only complete, internally consistent episodes can bypass a model call."""
    result_path = case_dir / "result.json"
    if not result_path.is_file():
        return None
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        return None  # An interrupted write is archived, never counted as complete.
    if not isinstance(result, dict) or result.get("completed") is not True:
        return None
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError(f"已完成 episode 的配置与本轮不一致：{case_dir}")
    steps = result.get("steps")
    if type(steps) is not int or not 0 < steps <= max_steps:
        raise ValueError(f"已完成 episode 的步数无效：{case_dir}")
    artifacts = result.get("artifact_sha256", {})
    expected_artifacts = {"config.json", "steps.jsonl", "trajectory.csv", "environment.log"}
    if result.get("planner_stream_records", 0):
        expected_artifacts.add("trajectory.planner_stream.jsonl")
    if set(artifacts) != expected_artifacts:
        raise ValueError(f"已完成 episode 缺少完整性记录：{case_dir}")
    for name, checksum in artifacts.items():
        path = case_dir / name
        if not path.is_file() or file_digest(path) != checksum:
            raise ValueError(f"已完成 episode 的文件不完整或已被修改：{path}")
    rows = [json.loads(line) for line in (case_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    if (len(rows) != steps or [r.get("turn") for r in rows] != list(range(steps))
            or "".join(r.get("action", "") for r in rows) != result.get("action_trace")):
        raise ValueError(f"已完成 episode 的轨迹与结果不一致：{case_dir}")
    if any(row.get("done") for row in rows[:-1]):
        raise ValueError(f"episode 在结束后仍包含动作：{case_dir}")
    terminated = rows[-1].get("done") is True
    if not terminated and steps != max_steps:
        raise ValueError(f"episode 既未结束也未到达步数上限：{case_dir}")
    if result.get("survival_success") != (not terminated and steps == max_steps):
        raise ValueError(f"episode 的存活结果与终止状态不一致：{case_dir}")
    return result


def _resolve(value: Any, environ: Mapping[str, str]) -> Any:
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in environ:
            raise ValueError(f"Missing environment variable {name!r}")
        return environ[name]

    resolved = re.sub(r"\$\{([^}]+)\}", replace, value)
    if re.search(r"\$\{([^}]+)\}", resolved):
        # The existing clients resolve YAML values again when each new agent
        # starts. Leaving another reference here would reintroduce live keys.
        raise ValueError("Nested environment references must be resolved before starting a batch")
    return resolved


def _write_private(path: Path, text: str) -> None:
    # Never overwrite a pre-existing file, including a symlink.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fchmod(handle.fileno(), 0o400)


def _write_yaml(path: Path, document: dict[str, Any]) -> None:
    _write_private(path, yaml.safe_dump(document, allow_unicode=True, sort_keys=False))


def _redact_values(value: Any, secrets: Sequence[str]) -> Any:
    if isinstance(value, dict):
        return {key: _redact_values(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_values(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret and secret != "EMPTY":
                value = value.replace(secret, "[redacted]")
    return value


def create_batch_snapshot(
    snapshot_dir: Path,
    *,
    registry: Path,
    profile_names: Sequence[str],
    jev_config: Path,
    only_jev: bool = False,
    dotenv_path: Path | None = None,
    skillbook: Path | None = None,
) -> dict[str, Any]:
    """Populate a caller-owned, empty private directory; make no API calls.

    Source files are read once per canonical path. Validation and all later
    reads use the copies. The caller must clean up even if validation fails.
    """
    snapshot_dir = Path(snapshot_dir)
    if snapshot_dir.is_symlink() or not snapshot_dir.is_dir() or any(snapshot_dir.iterdir()):
        raise ValueError("Snapshot directory must be an existing empty directory")
    snapshot_dir = snapshot_dir.resolve()
    snapshot_dir.chmod(0o700)
    try:
        book = load_skillbook(skillbook) if skillbook is not None else None
    except (OSError, ValueError) as exc:
        raise SkillbookError(f"无法读取或校验技能库 {skillbook}：{exc}") from None
    if not profile_names or len(profile_names) != len(set(profile_names)):
        raise ValueError("Select at least one unique model profile")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in profile_names):
        raise ValueError("Invalid model profile name")

    # Capture dotenv once with the same precedence as the existing clients.
    load_dotenv(ROOT / ".env" if dotenv_path is None else dotenv_path, override=False)
    environ = dict(os.environ)
    registry = Path(registry).expanduser().resolve()
    jev_config = Path(jev_config).expanduser().resolve()
    frozen_registry = snapshot_dir / "model-registry.yaml"
    frozen_jev = snapshot_dir / "jev.yaml"
    source_by_copy: dict[str, str] = {}
    copied: dict[Path, Path] = {}
    secrets: list[str] = []
    roles_by_profile: dict[str, dict[str, str]] = {}

    if not only_jev:
        document = _read_mapping(registry)
        profiles = document.get("model_profiles")
        if not isinstance(profiles, dict) or not profiles:
            raise ValueError("model_profiles must be a nonempty mapping")
        models_dir = snapshot_dir / "models"
        models_dir.mkdir(mode=0o700)
        for name in profile_names:
            source_roles = profiles.get(name)
            if not isinstance(source_roles, dict):
                raise ValueError(f"Missing model profile {name!r}")
            roles_by_profile[name] = {}
            for role in MODEL_ROLES:
                location = source_roles.get(role)
                if not isinstance(location, str) or not location.strip():
                    raise ValueError(f"Missing {role} config for {name}")
                source = (registry.parent / Path(location).expanduser()).resolve()
                if source not in copied:
                    config = _read_mapping(source)
                    for field in ("api_key", "url", "tokenizer"):
                        if field in config:
                            config[field] = _resolve(config[field], environ)
                    if isinstance(config.get("api_key"), str):
                        secrets.append(config["api_key"])
                    target = models_dir / f"model-{len(copied):03d}.yaml"
                    _write_yaml(target, config)
                    copied[source] = target
                    source_by_copy[str(target)] = str(source)
                roles_by_profile[name][role] = str(copied[source].relative_to(snapshot_dir))

    # only_jev does not read the source registry or any planning dependency.
    _write_yaml(frozen_registry, {
        "active_profile": profile_names[0], "model_profiles": roles_by_profile,
    })
    jev = {key: _resolve(value, environ) for key, value in _read_mapping(jev_config).items()}
    if isinstance(jev.get("api_key"), str):
        secrets.append(jev["api_key"])
    _write_yaml(frozen_jev, jev)

    public_profiles = {}
    for name in roles_by_profile:
        profile = load_model_profile(frozen_registry, name)
        public = profile.public_dict()
        public["model_registry"] = str(registry)
        for model in public["models"].values():
            model["config"] = source_by_copy[model["config"]]
        public_profiles[name] = public

    # Importing the config class creates no model client or tokenizer.
    from realtimegym.agents.jev import JevConfig

    jev_public = JevConfig.from_yaml(frozen_jev, environ={}).public_dict()
    redactions = sorted(set(secrets), key=len, reverse=True)
    for public in public_profiles.values():
        for role, model in public["models"].items():
            source_config = model["config"]
            settings = {key: value for key, value in model.items() if key != "config"}
            public["models"][role] = {
                "config": source_config, **_redact_values(settings, redactions),
            }
    metadata = {
        "protocol": SNAPSHOT_PROTOCOL,
        "batch_config_id": uuid4().hex,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "scope": "entire_shell_batch",
        "only_jev": only_jev,
        "selected_profiles": list(profile_names),
        "source_registry": None if only_jev else str(registry),
        "source_jev_config": str(jev_config),
        "profiles": public_profiles,
        "jev": _redact_values(jev_public, redactions),
        "runtime_registry": str(frozen_registry),
        "runtime_jev_config": str(frozen_jev),
    }
    if book is not None:
        frozen_book = snapshot_dir / "skillbook.snapshot.json"
        # Decode/re-encode preserves the original UTF-8 bytes, including spacing.
        _write_private(frozen_book, book.raw.decode("utf-8"))
        metadata.update({"skillbook": book.metadata, "runtime_skillbook": str(frozen_book)})
    # IDs, protocol names and paths are identity/routing fields, not config
    # values. Substring redaction there can corrupt them for short dummy keys.
    _write_private(
        snapshot_dir / "config_snapshot.json",
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
    )
    return metadata


def read_snapshot_reference(path: Path, *, registry: Path, jev_config: Path) -> dict[str, Any]:
    """Associate a runner with its batch without copying private YAML to logs."""
    metadata = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("protocol") != SNAPSHOT_PROTOCOL:
        raise ValueError("Invalid batch config metadata")
    if not re.fullmatch(r"[0-9a-f]{32}", str(metadata.get("batch_config_id", ""))):
        raise ValueError("Invalid batch config ID")
    for field, actual in (("runtime_registry", registry), ("runtime_jev_config", jev_config)):
        if metadata.get(field) != str(Path(actual).resolve()) or not Path(actual).is_file():
            raise ValueError("Batch config path does not match its frozen configuration")
    return {
        "batch_config_id": metadata["batch_config_id"],
        "config_snapshot": str(Path(path).resolve()),
        "config_frozen_at": metadata["frozen_at"],
    }


def prepare_round(output: Path, snapshot: Path, *, matrix: dict[str, Any], round_index: int,
                  resume: bool = False, dry_run: bool = False) -> dict[str, Any]:
    """Called with the shell's round directory lock held, before any worker."""
    metadata = json.loads(snapshot.read_text(encoding="utf-8"))
    book = load_skillbook(Path(metadata["runtime_skillbook"]))
    if metadata["skillbook"] != book.metadata:
        raise ValueError("固定的技能文件与配置记录不一致")
    if type(round_index) is not int or round_index < 1:
        raise ValueError("round-index 必须是正整数")
    compatibility = {"matrix": matrix, "models": stable_config(metadata),
                     "round_index": round_index, "dry_run": dry_run,
                     "implementation_sha256": implementation_digest()}
    signature = digest(compatibility)
    manifest_path = output / "batch_manifest.json"
    if resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol") != ROUND_PROTOCOL or manifest.get("compatibility_sha256") != signature:
            raise ValueError("恢复参数与原轮次不一致（模型配置、矩阵、预算、技能或代码已变化）；请新建轮次")
        saved = load_skillbook(output / "skillbook.snapshot.json")
        if saved.metadata != book.metadata:
            raise ValueError("恢复必须使用原轮次的技能快照")
        # Validate every finished case before starting even the first worker.
        for profile in matrix["model_profiles"]:
            for policy in matrix["planning_policies"]:
                for difficulty in matrix["difficulties"]:
                    for seed in matrix["seeds"]:
                        for mode in matrix["modes"]:
                            expected = {**book.metadata, "round_id": manifest["round_id"],
                                        "round_index": round_index, "model_profile": profile,
                                        "planning_policy": policy, "difficulty": difficulty,
                                        "input_seed": seed, "mode": mode}
                            completed_case(output / profile / policy / difficulty / f"{mode}_seed{seed}",
                                           expected, matrix["max_steps"])
    else:
        if manifest_path.exists():
            raise ValueError("轮次已存在；请显式使用 --resume")
        manifest = {
            "protocol": ROUND_PROTOCOL, "round_id": uuid4().hex, "round_index": round_index,
            **book.metadata, "created_at": datetime.now(timezone.utc).isoformat(),
            "dry_run": dry_run, "matrix": matrix, "compatibility_sha256": signature,
            "compatibility": compatibility, "skillbook_snapshot": "skillbook.snapshot.json",
            "total_episodes": (len(matrix["model_profiles"]) * len(matrix["planning_policies"])
                               * len(matrix["difficulties"]) * len(matrix["seeds"]) * len(matrix["modes"])),
        }
        write_skill_snapshot(output / "skillbook.snapshot.json", book)
        (output / "skills.fast.txt").write_text(book.fast, encoding="utf-8")
        (output / "skills.slow.txt").write_text(book.slow, encoding="utf-8")
        write_json_atomic(output / "config_snapshot.json", metadata)
        write_json_atomic(manifest_path, manifest)
    attempt = output / "attempts" / snapshot.parent.name
    attempt.mkdir(parents=True, exist_ok=False)
    write_json_atomic(attempt / "config_snapshot.json", metadata)
    write_json_atomic(attempt / "attempt.json", {
        "round_id": manifest["round_id"], "resume": resume, "dry_run": dry_run,
        "started_at": datetime.now(timezone.utc).isoformat(),
    })
    print(f"固定技能 V{book.metadata['skill_version']}，{len(book.metadata['skill_ids'])} 条；"
          f"round_{round_index:03d}，计划 {manifest['total_episodes']} 局。", flush=True)
    return manifest


def report_round_progress(output: Path, status: str = "running") -> dict[str, Any]:
    manifest = json.loads((output / "batch_manifest.json").read_text(encoding="utf-8"))
    matrix = manifest["matrix"]
    workers = []
    completed = 0
    for profile in matrix["model_profiles"]:
        for policy in matrix["planning_policies"]:
            for difficulty in matrix["difficulties"]:
                path = output / profile / policy / difficulty / "progress.json"
                if not path.exists():
                    continue
                progress = json.loads(path.read_text(encoding="utf-8"))
                completed += progress["completed_episodes"]
                workers.append({"worker": f"{profile}/{policy}/{difficulty}", **progress})
    report = {"round_id": manifest["round_id"], "round_index": manifest["round_index"],
              "skill_version": manifest["skill_version"], "status": status,
              "dry_run": manifest["dry_run"], "completed_episodes": completed,
              "total_episodes": manifest["total_episodes"], "workers": workers,
              "updated_at": datetime.now(timezone.utc).isoformat()}
    if status == "completed" and completed != manifest["total_episodes"]:
        raise ValueError(f"进程已退出，但只完成 {completed}/{manifest['total_episodes']} 局")
    write_json_atomic(output / "progress.json", report)
    active = [f"{w['worker']} {w.get('case', '')} step={w.get('step', 0)}/{matrix['max_steps']} "
              f"{w.get('stage', '')} {w.get('stage_seconds', 0):.0f}s"
              for w in workers if w.get("status") == "running"]
    print(f"[round_{manifest['round_index']:03d}/V{manifest['skill_version']}] "
          f"完成 {completed}/{manifest['total_episodes']} 局 | {status}"
          + (" | " + "；".join(active) if active else ""), flush=True)
    return report


def _round_command() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("command", choices=["prepare-round", "progress"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--round-index", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", default="running")
    parser.add_argument("--model-profiles", nargs="+")
    parser.add_argument("--planning-policies", nargs="+")
    parser.add_argument("--difficulties", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--step-tokens", type=int)
    parser.add_argument("--planner-max-tokens", type=int)
    parser.add_argument("--dynamic-planner-execution", choices=["full", "stream"], default="full")
    parser.add_argument("--runner-args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    try:
        if args.command == "progress":
            report_round_progress(args.output, args.status)
            return
        # Advanced prompt files also belong to the resume identity, not just their paths.
        prompt_hashes = {}
        for i, option in enumerate(args.runner_args):
            if option.split("=", 1)[0] == "--planning-instruction-file":
                raise ValueError("技能模式不能同时指定 --planning-instruction-file")
            if option.split("=", 1)[0] == "--formatter-system-prompt-file":
                location = option.split("=", 1)[1] if "=" in option else args.runner_args[i + 1]
                prompt_hashes["formatter_system_prompt"] = digest(Path(location).read_text(encoding="utf-8"))
        matrix = {name: getattr(args, name) for name in (
            "model_profiles", "planning_policies", "difficulties", "seeds", "modes",
            "max_steps", "step_tokens", "planner_max_tokens", "dynamic_planner_execution", "runner_args")}
        matrix["advanced_prompt_sha256"] = prompt_hashes
        prepare_round(args.output, args.snapshot, matrix=matrix, round_index=args.round_index,
                      resume=args.resume, dry_run=args.dry_run)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.error(str(exc))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in {"prepare-round", "progress"}:
        _round_command()
        return
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--model-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--model-profiles", nargs="+", required=True)
    parser.add_argument("--jev-model-config", type=Path, required=True)
    parser.add_argument("--only-jev", action="store_true")
    parser.add_argument("--skillbook", type=Path)
    args = parser.parse_args()
    try:
        metadata = create_batch_snapshot(
            args.snapshot_dir, registry=args.model_registry,
            profile_names=args.model_profiles, jev_config=args.jev_model_config,
            only_jev=args.only_jev, skillbook=args.skillbook,
        )
    except SkillbookError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, TypeError) as exc:
        # Parser errors/third-party validators can include raw credential lines.
        # Do not print those exceptions or a chained YAML-parser traceback.
        parser.error(
            f"Cannot freeze batch configuration ({type(exc).__name__}); "
            "check source YAML, required environment variables, and local tokenizer paths."
        )
    print(f"本批配置已固定：batch_config_id={metadata['batch_config_id']}", flush=True)
    print("后续所有模型、难度、策略和 seed 使用本批配置；不读取原始模型 YAML。", flush=True)


if __name__ == "__main__":
    main()

"""Skill routing, frozen inputs and recovery: all model calls are offline fakes."""

import fcntl
import json
import os
import subprocess
import sys
import textwrap
from argparse import Namespace
from itertools import repeat
from pathlib import Path

import pytest

from realtimegym.agents import format_ablation
from realtimegym.agents.format_ablation import SnakeFormatAgent
from realtimegym.batch_config import (
    DEFAULT_SKILLBOOK, completed_case, create_batch_snapshot, load_skillbook,
    prepare_round, report_round_progress,
    digest, stable_config,
)
from .test_batch_config import _sources
from .test_format_ablation import (
    FakeJevClient, _load_format_runner, _only_jev_offline_runner, _patch_configs,
    _scheduled_agent, _scheduled_observation, _scheduled_turn, _stub_generations,
)


def _book(tmp_path, suffix="original"):
    path = tmp_path / f"book-{suffix}.json"
    ids = [f"RULE_{i}" for i in range(5)]
    path.write_text(json.dumps({
        "protocol": "snake-skillbook-v1", "version": 0,
        "skills": [{"skill_id": item} for item in ids],
        "instructions": {role: "\n".join(f"[{item}] {role.upper()} {suffix}: guard and action" for item in ids)
                         for role in ("fast", "slow")},
    }))
    return path


@pytest.mark.parametrize("mode", ["raw", "prompt_handoff", "fast_handoff", "fast_handoff_raw", "slow_handoff"])
@pytest.mark.parametrize("policy", ["persistent", "fresh", "dynamic"])
def test_all_skills_routed_once_without_changing_formatter_or_replan(monkeypatch, tmp_path, mode, policy):
    book = load_skillbook(_book(tmp_path))
    agent, jev, calls = _scheduled_agent(monkeypatch, tmp_path, mode=mode, policy=policy,
                                        plans=["P" * 4096, "Q" * 4096], flags=["CONTINUE"])
    agent.skill_fast_instruction, agent.skill_slow_instruction = book.fast, book.slow
    agent.decision_observation_tokens = 12
    _scheduled_turn(agent, 0)
    _scheduled_turn(agent, 1, done=True)
    planners = [c for c in calls if c["model"] == "planner"]
    assert len(planners) == (2 if policy == "fresh" else 1)
    for call in planners:
        prompt = call["messages"][0]["content"]
        assert prompt.count(book.slow) == 1 and book.fast not in prompt
    action_requests = [r for r in jev.requests if r["question_id"] == "action"]
    for request in action_requests:
        prompt = request["instructions"]["reactive_prompt"]
        assert prompt.count(book.fast) == 1 and book.slow not in prompt
        assert prompt.index(book.fast) < prompt.index("## Planning information channel")
        assert prompt.index("## Fixed Snake skills") > 0
    assert agent.logs["plan_information_token_num"] == [12, 12]
    assert agent.logs["plan_information_truncated"] == [True, True]
    for call in [c for c in calls if c["model"] == "formatter"]:
        assert call["messages"][0]["content"] == agent.JEV_FORMATTER_PROMPT
        payload = json.loads(call["messages"][1]["content"])
        assert set(payload) == {"turn", "state", "visible_slow_plan", "plan_origin_turn", "plan_id"}
        assert book.fast not in json.dumps(call) and book.slow not in json.dumps(call)
    for request in [r for r in jev.requests if r["question_id"] == "replan"]:
        assert request["instructions"] == agent.replan_check_prompt
        assert book.fast not in json.dumps(request)
        assert request["state"]["original_planning_input"].count(book.slow) == 1
    assert agent.planner_max_tokens == 4096 and agent.formatter_budget == (256 if mode in {"fast_handoff", "fast_handoff_raw", "slow_handoff"} else 0)


def test_real_v0_has_all_five_ids_in_both_channels():
    book = load_skillbook(DEFAULT_SKILLBOOK)
    assert book.metadata["skill_version"] == 0
    assert len(book.metadata["skill_ids"]) == 5
    assert book.metadata["fast_skill_ids"] == book.metadata["slow_skill_ids"]


@pytest.mark.parametrize("damage", ["protocol", "version", "duplicate", "missing_fast", "missing_slow"])
def test_reject_bad_book_before_any_client(tmp_path, damage):
    path = _book(tmp_path)
    data = json.loads(path.read_text())
    if damage == "protocol":
        data["protocol"] = "wrong"
    elif damage == "version":
        data["version"] = True
    elif damage == "duplicate":
        data["skills"].append(data["skills"][0])
    else:
        data["instructions"][damage.split("_")[1]] = "incomplete"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_skillbook(path)


def _matrix():
    return {"model_profiles": ["glm5_3_flash"], "planning_policies": ["persistent"],
            "difficulties": ["H"], "seeds": [6, 7], "modes": ["raw", "fast_handoff"],
            "max_steps": 30, "step_tokens": 2048, "planner_max_tokens": 8192,
            "runner_args": [], "advanced_prompt_sha256": {}}


def _snapshot(tmp_path, registry, jev, book, name):
    private = tmp_path / name
    private.mkdir()
    create_batch_snapshot(private, registry=registry, profile_names=["glm5_3_flash"],
                          jev_config=jev, skillbook=book, dotenv_path=tmp_path / ".env")
    return private / "config_snapshot.json"


def test_round_freezes_bytes_and_resumes_with_new_private_paths(tmp_path):
    registry, jev, _ = _sources(tmp_path / "source")
    book = _book(tmp_path)
    original = book.read_bytes()
    first = _snapshot(tmp_path, registry, jev, book, "private1")
    book.write_text("external source changed after batch capture")
    output = tmp_path / "round_001"
    output.mkdir()
    manifest = prepare_round(output, first, matrix=_matrix(), round_index=1)
    assert (output / "skillbook.snapshot.json").read_bytes() == original
    old_public = (output / "config_snapshot.json").read_bytes()
    second = _snapshot(tmp_path, registry, jev, output / "skillbook.snapshot.json", "private2")
    resumed = prepare_round(output, second, matrix=_matrix(), round_index=1, resume=True)
    assert resumed == manifest
    assert (output / "config_snapshot.json").read_bytes() == old_public
    assert len(list((output / "attempts").iterdir())) == 2
    assert report_round_progress(output)["total_episodes"] == 4
    changed = {**_matrix(), "max_steps": 31}
    with pytest.raises(ValueError, match="不一致"):
        prepare_round(output, second, matrix=changed, round_index=1, resume=True)


def _offline_runner(monkeypatch, tmp_path):
    runner = _load_format_runner()
    _patch_configs(monkeypatch)
    clients = []
    def client(config):
        result = FakeJevClient(selected="move_right")
        clients.append(result)
        return result
    monkeypatch.setattr(format_ablation, "JevClient", client)
    original = runner._make_agent
    created = []
    def make(mode, file, args):
        agent = original(mode, file, args)
        _stub_generations(agent, repeat("OFFLINE_PLAN" * 200))
        created.append(agent)
        return agent
    monkeypatch.setattr(runner, "_make_agent", make)
    class Environment:
        def reset(self):
            self.turn = 0
            return _scheduled_observation(0), False
        def step(self, action):
            self.turn += 1
            return _scheduled_observation(self.turn), self.turn == 2, 0.0, False
    monkeypatch.setattr(runner.realtimegym, "make", lambda *a, **k: (Environment(), k["seed"], None))
    registry, jev, _ = _sources(tmp_path / "sources")
    book = _book(tmp_path)
    output = tmp_path / "run"
    argv = ["runner", "--model-registry", str(registry), "--model-profile", "glm5_3_flash",
            "--decision-provider", "jev", "--jev-model-config", str(jev), "--skip-jev-preflight",
            "--planning-policy", "persistent", "--seeds", "6", "7", "--modes", "raw", "fast_handoff",
            "--max-steps", "30", "--use-skills", "--skillbook", str(book), "--output", str(output)]
    return runner, argv, output, created, clients


@pytest.mark.parametrize("use_skills", [False, True])
@pytest.mark.parametrize("policy", ["persistent", "fresh", "dynamic"])
def test_fast_handoff_raw_runs_without_raw_baseline(monkeypatch, tmp_path, use_skills, policy):
    runner, argv, output, created, _ = _offline_runner(monkeypatch, tmp_path)
    start = argv.index("--modes") + 1
    argv[start:start + 2] = ["fast_handoff_raw"]
    argv[argv.index("--planning-policy") + 1] = policy
    if not use_skills:
        argv.remove("--use-skills")
        start = argv.index("--skillbook")
        del argv[start:start + 2]
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()

    summary = json.loads((output / "summary.json").read_text())
    assert summary["manifest"]["modes"] == ["fast_handoff_raw"]
    assert set(summary["aggregate"]["by_mode"]) == {"fast_handoff_raw"}
    assert summary["aggregate"]["paired_vs_raw"] == []
    assert len(created) == len(summary["results"]) == 2
    assert {r["input_seed"] for r in summary["results"]} == {6, 7}
    for result in summary["results"]:
        assert result["mode"] == "fast_handoff_raw"
        assert result["planning_policy"] == policy
        assert result["skills_enabled"] is use_skills
        assert result["completed"] and result["steps"] == 2
        assert result["planner_requests"] > 0 and result["formatter_requests"] > 0
    assert {p.name for p in output.glob("*_seed*")} == {
        "fast_handoff_raw_seed6", "fast_handoff_raw_seed7",
    }
    assert json.loads((output / "progress.json").read_text())["completed_episodes"] == 2


@pytest.mark.parametrize("policy", ["dynamic"])
def test_streaming_snake_round_records_protocol_and_recovers(monkeypatch, tmp_path, policy):
    from realtimegym.agents import planning_stream
    from .test_planning_stream import FakeProvider, FakeStream, Gate, chunk
    runner, argv, output, created, _ = _offline_runner(monkeypatch, tmp_path)
    provider = FakeProvider([FakeStream([chunk("P" * 4096), Gate()]) for _ in range(4)])
    monkeypatch.setattr(planning_stream, "AsyncOpenAI", provider.client)
    argv[argv.index("--planning-policy") + 1] = policy
    argv += ["--dynamic-planner-execution", "stream"]
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["manifest"]["planning_execution"] == planning_stream.STREAM_EXECUTION
    assert summary["manifest"]["protocol"].endswith("-stream-v1")
    assert len(provider.calls) == 4 and all(client.closed for client in provider.clients)
    assert all(row["planner_usage_unknown_requests"] == 1 for row in summary["results"])
    assert all(row["mean_actual_output_tokens"] is None for row in summary["results"])
    assert all(agent._plan_stream is None for agent in created)
    # A matching resume reuses complete episodes without a new stream.
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    runner.main()
    assert len(provider.calls) == 4
    changed = list(argv)
    changed[-1] = "full"
    monkeypatch.setattr(sys, "argv", changed + ["--resume"])
    with pytest.raises((ValueError, SystemExit)):
        runner.main()
    assert len(provider.calls) == 4


def test_resume_skips_completed_deaths_and_archives_interrupted_case(monkeypatch, tmp_path):
    runner, argv, output, created, clients = _offline_runner(monkeypatch, tmp_path)
    original = runner._run_case
    def interrupt(mode, seed, output, args):
        if seed == 7:
            partial = output / f"{mode}_seed{seed}"
            partial.mkdir()
            (partial / "partial.txt").write_text("retain this incomplete request log")
            raise RuntimeError("test interruption")
        return original(mode, seed, output, args)
    monkeypatch.setattr(runner, "_run_case", interrupt)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(RuntimeError, match="test interruption"):
        runner.main()
    before = (output / "raw_seed6/result.json").read_bytes()
    assert len(created) == 2
    monkeypatch.setattr(runner, "_run_case", original)
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    runner.main()
    assert len(created) == 4  # Exactly two missing episodes, no repeated successful requests.
    assert (output / "raw_seed6/result.json").read_bytes() == before
    assert len(list((output / "interrupted").rglob("partial.txt"))) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert len(summary["results"]) == 4
    assert all(r["steps"] == 2 and r["completed"] and not r["survival_success"] for r in summary["results"])
    assert len({r["input_seed"] for r in summary["results"]}) == 2
    assert json.loads((output / "progress.json").read_text())["completed_episodes"] == 4
    # Fully completed resume must not even run GET /models.
    def forbidden(*a, **k):
        pytest.fail("Completed resume touched a model")
    monkeypatch.setattr(runner, "JevClient", forbidden)
    monkeypatch.setattr(sys, "argv", [v for v in [*argv, "--resume"] if v != "--skip-jev-preflight"])
    runner.main()
    assert len(created) == 4


def test_resume_mismatch_or_corruption_fails_before_model(monkeypatch, tmp_path):
    runner, argv, output, created, clients = _offline_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    before = len(created)
    def forbidden(*a, **k):
        pytest.fail("Mismatched resume touched a model")
    monkeypatch.setattr(runner, "JevClient", forbidden)
    monkeypatch.setattr(sys, "argv", [*argv, "--resume", "--max-steps", "31"])
    with pytest.raises(SystemExit):
        runner.main()
    assert len(created) == before
    with (output / "raw_seed6/steps.jsonl").open("a") as handle:
        handle.write("{}\n")
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    with pytest.raises(SystemExit):
        runner.main()
    assert len(created) == before


def test_dry_run_builds_prompts_without_client_or_tokenizer(monkeypatch, tmp_path):
    runner, argv, output, created, clients = _offline_runner(monkeypatch, tmp_path)
    def forbidden(*a, **k):
        pytest.fail("Dry run constructed a client/tokenizer or ran an episode")
    monkeypatch.setattr(runner, "JevClient", forbidden)
    monkeypatch.setattr(runner, "_make_agent", forbidden)
    monkeypatch.setattr(runner, "_run_case", forbidden)
    monkeypatch.setattr(sys, "argv", [v for v in [*argv, "--dry-run"] if v != "--skip-jev-preflight"])
    runner.main()
    assert len(list((output / "prompt_previews").glob("*.json"))) == 4
    assert not list(output.glob("*_seed*")) and not (output / "summary.json").exists()
    assert json.loads((output / "progress.json").read_text())["completed_episodes"] == 0
    preview = json.loads((output / "prompt_previews/fast_handoff_seed6.json").read_text())
    assert "SLOW original" in preview["planning_prompt"]
    assert "FAST original" in preview["decision_prompt"]
    assert "SLOW original" not in preview["formatter_prompt"]
    assert "DRY-RUN PLACEHOLDER" in preview["formatter_prompt"]


def test_only_jev_skills_load_no_planning_dependencies(monkeypatch, tmp_path):
    runner, clients = _only_jev_offline_runner(monkeypatch)
    book = _book(tmp_path)
    output = tmp_path / "only"
    monkeypatch.setattr(sys, "argv", [
        "runner", "--decision-provider", "jev", "--skip-jev-preflight", "--use-skills",
        "--skillbook", str(book), "--modes", "only_jev", "--seeds", "6", "--max-steps", "1",
        "--output", str(output), "--model-registry", str(tmp_path / "missing.yaml"),
    ])
    runner.main()
    request = clients[0].requests[0]
    assert request["instructions"]["reactive_prompt"].count(load_skillbook(book).fast) == 1
    assert "SLOW original" not in json.dumps(request)


def test_directory_lock_prevents_concurrent_recovery(monkeypatch, tmp_path):
    runner, argv, output, created, clients = _offline_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
        with pytest.raises(SystemExit):
            runner.main()
        assert len(created) == 4
    finally:
        os.close(fd)


@pytest.mark.parametrize("custom_formatter", [False, True])
def test_real_shell_round_can_move_and_resume_without_replaying_models(tmp_path, custom_formatter):
    root = Path(__file__).resolve().parents[1]
    registry, jev, _ = _sources(tmp_path / "sources")
    book = _book(tmp_path)
    calls = tmp_path / "created-agents.txt"
    wrapper = tmp_path / "offline-python"
    wrapper.write_text(f"#!{sys.executable}\n" + textwrap.dedent('''
        import os, runpy, socket, sys
        from itertools import repeat
        def forbidden(*a, **k):
            raise RuntimeError("All network connections are disabled in this test")
        socket.socket.connect = forbidden
        socket.create_connection = forbidden
        args = sys.argv[1:]
        if args[:2] == ['-m', 'realtimegym.batch_config']:
            sys.argv = ['batch_config', *args[2:]]
            runpy.run_module('realtimegym.batch_config', run_name='__main__')
        else:
            import pytest
            from tests.test_format_ablation import _load_format_runner, _patch_configs, _stub_generations, FakeJevClient
            from realtimegym.agents import format_ablation
            patch = pytest.MonkeyPatch()
            _patch_configs(patch)
            patch.setattr(format_ablation, 'JevClient', lambda config: FakeJevClient(selected='move_right'))
            runner = _load_format_runner()
            original = runner._make_agent
            def make(mode, file, args):
                with open(os.environ['SNAKE_TEST_AGENT_LOG'], 'a') as log:
                    log.write(str(file) + '\\n')
                agent = original(mode, file, args)
                _stub_generations(agent, repeat('OFFLINE_PLAN' * 500))
                return agent
            patch.setattr(runner, '_make_agent', make)
            # Completed resume without --skip-jev-preflight must never create this client.
            patch.setattr(runner, 'JevClient', forbidden)
            sys.argv = args
            runner.main()
    '''))
    wrapper.chmod(0o700)
    env = {**os.environ, "RTR_GYM_PYTHON": str(wrapper), "SNAKE_TEST_AGENT_LOG": str(calls),
           "PYTHONPATH": str(root) + os.pathsep + str(root / "src")}
    output = tmp_path / "round_001"
    command = ["bash", "scripts/run_snake_format_ablation_jev.sh", "--use-skills",
               "--dynamic-planner-execution", "full",
               "--seeds", "6", "7", "--modes", "raw", "fast_handoff", "--max-steps", "2",
               "--model-registry", str(registry), "--jev-model-config", str(jev),
               "--skip-jev-preflight", "--model-profile", "glm5_3_flash"]
    if custom_formatter:
        formatter_file = tmp_path / "formatter.txt"
        formatter_file.write_text("Use the provided state and plan to produce a concise handoff.\n", encoding="utf-8")
        command += ["--formatter-system-prompt-file", str(formatter_file)]
    def run(extra):
        return subprocess.run([*command, *extra], cwd=root, env=env, capture_output=True, text=True, timeout=45)
    first = run(["--skillbook", str(book), "--output", str(output)])
    assert first.returncode == 0, first.stdout + first.stderr
    assert len(calls.read_text().splitlines()) == 12
    assert json.loads((output / "progress.json").read_text())["completed_episodes"] == 12
    first_snapshot = (output / "config_snapshot.json").read_bytes()
    # User moved previous log folders frequently; snapshots must remain usable.
    moved = tmp_path / "moved_round_001"
    output.rename(moved)
    book.write_text(_book(tmp_path, "changed-source").read_text())
    resumed = run(["--resume", "--output", str(moved)])
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert len(calls.read_text().splitlines()) == 12
    assert (moved / "config_snapshot.json").read_bytes() == first_snapshot
    assert len(list((moved / "attempts").iterdir())) == 2
    mismatch = run(["--resume", "--skillbook", str(book), "--output", str(moved)])
    assert mismatch.returncode != 0 and "不一致" in mismatch.stderr
    assert len(calls.read_text().splitlines()) == 12


def test_resume_after_worker_initialization_interruption(monkeypatch, tmp_path):
    runner, argv, output, created, _ = _offline_runner(monkeypatch, tmp_path)
    write_json = runner._write_json
    def interrupt(path, value):
        if path == output / "manifest.json":
            raise OSError("interrupted while initializing worker")
        write_json(path, value)
    monkeypatch.setattr(runner, "_write_json", interrupt)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        runner.main()
    assert not created
    # Model requests can only start after both the manifest and snapshot exist.
    assert (output / "skillbook.snapshot.json").exists()
    monkeypatch.setattr(runner, "_write_json", write_json)
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    runner.main()
    assert len(created) == 4


def test_resume_can_finish_old_manifest_before_snapshot_initialization(monkeypatch, tmp_path):
    runner, argv, output, created, _ = _offline_runner(monkeypatch, tmp_path)
    write_json = runner._write_json
    def interrupt(path, value):
        write_json(path, value)
        if path == output / "manifest.json":
            (output / "skillbook.snapshot.json").unlink(missing_ok=True)
            raise OSError("old initialization stopped after manifest")
    monkeypatch.setattr(runner, "_write_json", interrupt)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        runner.main()
    assert not created
    monkeypatch.setattr(runner, "_write_json", write_json)
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    runner.main()
    assert len(created) == 4


def test_nested_model_parameters_are_part_of_resume_identity():
    config = {"models": {"planner": {"config": "/tmp/old.yaml", "inference_parameters": {
        "extra_body": {"config": {"thinking": "enabled"}, "model_registry": "provider-specific-setting"}
    }}}}
    before = digest(stable_config(config))
    config["models"]["planner"]["config"] = "/tmp/new.yaml"
    assert digest(stable_config(config)) == before
    config["models"]["planner"]["inference_parameters"]["extra_body"]["config"]["thinking"] = "disabled"
    assert digest(stable_config(config)) != before


def test_changed_formatter_prompt_is_rejected_before_worker_requests(tmp_path):
    registry, jev, _ = _sources(tmp_path / "source")
    book = _book(tmp_path)
    snapshot = _snapshot(tmp_path, registry, jev, book, "private")
    output = tmp_path / "round"
    output.mkdir()
    matrix = _matrix()
    matrix["advanced_prompt_sha256"] = {"formatter_system_prompt": digest("original formatter")}
    prepare_round(output, snapshot, matrix=matrix, round_index=1)
    runner = _load_format_runner()
    args = Namespace(
        use_skills=True, skillbook=book, skill_round_manifest=output / "batch_manifest.json",
        decision_provider="jev", planning_instruction_file=None, round_index=1, resume=False,
        output=output / "glm5_3_flash/persistent/H", dry_run=False, seeds=matrix["seeds"],
        modes=matrix["modes"], max_steps=matrix["max_steps"], model_profile="glm5_3_flash",
        planning_policy="persistent", difficulty="H", formatter_system_prompt="changed formatter",
    )
    with pytest.raises(ValueError, match="Formatter"):
        runner._configure_skills(args)
    args.formatter_system_prompt = "original formatter"
    runner._configure_skills(args)
    assert args.skill_metadata["skills_enabled"] is True


@pytest.mark.parametrize("removed", ["manifest.json", "skillbook.snapshot.json"])
def test_initialization_repair_cannot_overwrite_existing_experiment(monkeypatch, tmp_path, removed):
    runner, argv, output, created, _ = _offline_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    (output / removed).unlink()
    before = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    with pytest.raises(SystemExit):
        runner.main()
    assert len(created) == 4
    after = {str(p.relative_to(output)): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    assert after == before

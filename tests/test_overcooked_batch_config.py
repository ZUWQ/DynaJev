"""Exercise frozen credentials through the Overcooked runner without API requests."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from realtimegym.agents import base, format_ablation
from realtimegym.agents.base import BaseAgent
from realtimegym.agents.overcooked_format_ablation import OvercookedFormatAgent
from realtimegym.model_profiles import load_model_profile
from tests.test_batch_config import _capture, _sources
from tests.test_format_ablation import CharTokenizer, _assert_batch_processes_stopped
from tests.test_overcooked_format_ablation import (
    arguments, mock_batch, offline, prohibit_online_calls,
)


CONFIGURE_PLANNER = BaseAgent.config_model2
CONFIGURE_JEV = format_ablation.JevConfig.__dict__["from_yaml"]


class OfflineOpenAI(SimpleNamespace):
    """Retain the agent's client type checks while making no network calls."""


@pytest.mark.parametrize("only_jev", [False, True])
def test_actual_agents_keep_keys_and_record_batch_across_seeds_and_modes(
    offline, monkeypatch, tmp_path, only_jev,
):
    runner, _, _ = offline
    # The general Overcooked fixture replaces Jev YAML loading; restore it here.
    monkeypatch.setattr(format_ablation.JevConfig, "from_yaml", CONFIGURE_JEV)
    registry, jev, expected = _sources(tmp_path / "source")
    private, metadata = _capture(tmp_path, registry, jev, only_jev=only_jev)
    manifest = tmp_path / "config_snapshot.json"
    manifest.write_text((private / "config_snapshot.json").read_text())
    output = tmp_path / "results"
    modes = ["only_jev"] if only_jev else ["raw", "fast_handoff", "slow_handoff", "only_jev"]
    args = arguments(
        runner, "--modes", *modes, "--seeds", "0", "1", "--max-steps", "2",
        "--model-registry", str(private / "model-registry.yaml"),
        "--jev-model-config", str(private / "jev.yaml"),
        "--batch-config-manifest", str(manifest), "--output", str(output),
    )
    # Run the real YAML/client initialization; replace only external services
    # and tokenizer loading. The existing fixture supplies offline generations.
    monkeypatch.setattr(BaseAgent, "config_model2", CONFIGURE_PLANNER)
    monkeypatch.setattr(OvercookedFormatAgent, "_config_formatter", format_ablation.SnakeFormatAgent._config_formatter)
    monkeypatch.setattr(runner, "load_model_profile", load_model_profile)
    monkeypatch.setattr(base.AutoTokenizer, "from_pretrained", lambda *a, **kw: CharTokenizer())
    monkeypatch.setattr(base, "OpenAI", OfflineOpenAI)
    monkeypatch.setattr(format_ablation, "OpenAI", OfflineOpenAI)
    make_agent = runner._make_agent
    seen = []

    def checked_agent(mode, trajectory, selected_args):
        if len(seen) == 1:
            _sources(tmp_path / "source", "B")
            registry.write_text("broken: [\n")
        agent = make_agent(mode, trajectory, selected_args)
        assert agent.jev_config.api_key == expected["jev"]
        if mode != "only_jev":
            assert agent.llm2.api_key == expected["planner"]
        if mode in {"fast_handoff", "slow_handoff"}:
            role = "slow_formatter" if mode == "slow_handoff" else "fast_formatter"
            assert agent.llm_formatter.api_key == expected[role]
        seen.append(mode)
        return agent

    monkeypatch.setattr(runner, "_make_agent", checked_agent)
    monkeypatch.setattr(runner, "_parse_args", lambda: args)
    runner.main()
    assert len(seen) == 2 * len(modes)
    summary = json.loads((output / "summary.json").read_text())
    records = [summary["manifest"], *summary["results"]]
    for path in [output / "manifest.json", *output.glob("*/config.json"), *output.glob("*/result.json")]:
        records.append(json.loads(path.read_text()))
    for record in records:
        assert record["game"] == "overcooked"
        assert record["batch_config_id"] == metadata["batch_config_id"]
        assert record["config_snapshot"] == str(manifest)
        assert record["config_frozen_at"] == metadata["frozen_at"]
    public = manifest.read_text() + "".join(path.read_text() for path in output.rglob("*.json"))
    assert not any(key in public for key in expected.values())


@pytest.mark.parametrize("invalid", ["source_paths", "missing_copy"])
def test_runner_rejects_invalid_snapshot_before_any_model_initialization(
    offline, monkeypatch, tmp_path, invalid,
):
    runner, _, _ = offline
    # The general Overcooked fixture replaces Jev YAML loading; restore it here.
    monkeypatch.setattr(format_ablation.JevConfig, "from_yaml", CONFIGURE_JEV)
    registry, jev, _ = _sources(tmp_path / "source")
    private, _ = _capture(tmp_path, registry, jev)
    output = tmp_path / "must-not-exist"
    if invalid == "missing_copy":
        (private / "jev.yaml").unlink()
    args = arguments(
        runner, "--modes", "only_jev", "--output", str(output),
        "--batch-config-manifest", str(private / "config_snapshot.json"),
        "--model-registry", str(registry if invalid == "source_paths" else private / "model-registry.yaml"),
        "--jev-model-config", str(jev if invalid == "source_paths" else private / "jev.yaml"),
    )

    def forbidden(*a, **kw):
        pytest.fail("Invalid snapshot reached model initialization")

    monkeypatch.setattr(runner.JevConfig, "from_yaml", forbidden)
    monkeypatch.setattr(runner, "load_model_profile", forbidden)
    monkeypatch.setattr(runner, "_parse_args", lambda: args)
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert not output.exists()


def test_only_jev_shell_freezes_literal_key_without_model_registry_or_export(
    tmp_path, monkeypatch,
):
    wrapper, _ = mock_batch(tmp_path, monkeypatch)
    jev = tmp_path / "jev.yaml"
    jev.write_text("api_key: offline-overcooked-jev-key\n")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setenv("JEV_BATCH_REAL_SNAPSHOT", "1")
    monkeypatch.setenv("JEV_BATCH_EXPECTED_KEYS", json.dumps({"jev": "offline-overcooked-jev-key"}))
    output = tmp_path / "results"
    run = subprocess.run([
        "bash", str(wrapper), "--modes", "only_jev", "--seeds", "0", "7",
        "--difficulty", "H", "--planning-policy", "persistent",
        "--model-registry", str(tmp_path / "missing-registry.yaml"),
        "--jev-model-config", str(jev), "--output", str(output),
    ], capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stdout + run.stderr
    metadata = json.loads((output / "config_snapshot.json").read_text())
    assert metadata["only_jev"] and metadata["profiles"] == {}
    assert metadata["source_registry"] is None
    assert "offline-overcooked-jev-key" not in run.stdout + run.stderr + json.dumps(metadata)
    _assert_batch_processes_stopped(tmp_path)
    assert not Path(metadata["runtime_jev_config"]).parent.exists()

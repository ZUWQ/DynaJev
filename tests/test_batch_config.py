"""Offline coverage of batch config capture, transport, and lifetime."""

import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from realtimegym.batch_config import create_batch_snapshot, read_snapshot_reference
from realtimegym.agents.jev import JevConfig
from realtimegym.model_profiles import load_model_profile


def _sources(root, suffix="A"):
    root.mkdir(parents=True, exist_ok=True)
    configs = root / "configs"
    configs.mkdir(exist_ok=True)
    keys = {
        "planner": f"offline-planner-key-{suffix}",
        "fast_formatter": f"offline-formatter-key-{suffix}",
        "slow_formatter": f"offline-planner-key-{suffix}",
        "jev": f"offline-jev-key-{suffix}",
    }
    for filename, role in [("planning.yaml", "planner"), ("formatter.yaml", "fast_formatter")]:
        config = {
            "model": "offline-model", "api_key": keys[role],
            "url": "https://example.test/v1", "tokenizer": "offline/tokenizer",
            "inference_parameters": {
                "temperature": 0.2,
                "extra_headers": {"Authorization": "offline-header-secret"},
            },
        }
        (configs / filename).write_text(yaml.safe_dump(config))
    roles = {"planner": "configs/planning.yaml", "fast_formatter": "configs/formatter.yaml", "slow_formatter": "configs/planning.yaml"}
    registry = root / "registry.yaml"
    registry.write_text(yaml.safe_dump({
        "active_profile": "glm5_3_flash",
        "model_profiles": {"glm5_3_flash": roles, "glm5_3": roles},
    }))
    jev = root / "jev.yaml"
    jev.write_text(yaml.safe_dump({"api_key": keys["jev"], "model": "offline-jev", "max_retries": 0}))
    return registry, jev, keys


def _capture(tmp_path, registry, jev, name="snapshot", **kwargs):
    private = tmp_path / name
    private.mkdir()
    metadata = create_batch_snapshot(
        private, registry=registry, jev_config=jev,
        profile_names=["glm5_3_flash", "glm5_3"],
        dotenv_path=tmp_path / ".env", **kwargs,
    )
    return private, metadata


def _assert_keys(private, expected):
    profile = load_model_profile(private / "model-registry.yaml", "glm5_3_flash")
    for role, path in profile.config_paths.items():
        assert yaml.safe_load(path.read_text())["api_key"] == expected[role]
    assert JevConfig.from_yaml(private / "jev.yaml").api_key == expected["jev"]


def test_snapshot_freezes_sources_and_each_new_batch_captures_new_values(tmp_path):
    registry, jev, keys_a = _sources(tmp_path / "source")
    private, metadata = _capture(tmp_path, registry, jev)
    # Both profiles and both planner roles reference the same captured file.
    assert len(list((private / "models").glob("*.yaml"))) == 2
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o400 for p in private.rglob("*") if p.is_file())
    _, _, keys_b = _sources(tmp_path / "source", "B")
    _assert_keys(private, keys_a)
    second, second_metadata = _capture(tmp_path, registry, jev, "snapshot-b")
    _assert_keys(second, keys_b)
    assert metadata["batch_config_id"] != second_metadata["batch_config_id"]
    # Removing all source YAML also cannot affect the captured config.
    shutil.rmtree(tmp_path / "source")
    _assert_keys(private, keys_a)
    public = (private / "config_snapshot.json").read_text()
    assert not any(key in public for key in [*keys_a.values(), "offline-header-secret"])
    assert metadata["profiles"]["glm5_3_flash"]["models"]["planner"]["config"] == str(registry.parent / "configs/planning.yaml")


def test_snapshot_resolves_dotenv_once_and_preserves_terminal_precedence(tmp_path, monkeypatch):
    registry, jev, _ = _sources(tmp_path / "source")
    monkeypatch.setenv("SNAKE_TEST_BATCH_PLANNER", "terminal-planner-key")
    monkeypatch.delenv("SNAKE_TEST_BATCH_FORMATTER", raising=False)
    monkeypatch.delenv("SNAKE_TEST_BATCH_JEV", raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "SNAKE_TEST_BATCH_PLANNER=dotenv-planner-key\n"
        "SNAKE_TEST_BATCH_FORMATTER=dotenv-formatter-key\n"
        "SNAKE_TEST_BATCH_JEV=dotenv-jev-key\n"
    )
    for filename, variable in [("planning.yaml", "SNAKE_TEST_BATCH_PLANNER"), ("formatter.yaml", "SNAKE_TEST_BATCH_FORMATTER")]:
        path = registry.parent / "configs" / filename
        data = yaml.safe_load(path.read_text())
        data["api_key"] = "${" + variable + "}"
        path.write_text(yaml.safe_dump(data))
    jev.write_text('api_key: "${SNAKE_TEST_BATCH_JEV}"\n')
    private, _ = _capture(tmp_path, registry, jev)
    env.write_text("SNAKE_TEST_BATCH_FORMATTER=changed-key\n")
    for name in ["PLANNER", "FORMATTER", "JEV"]:
        monkeypatch.setenv("SNAKE_TEST_BATCH_" + name, "changed-environment-key")
    _assert_keys(private, {
        "planner": "terminal-planner-key", "slow_formatter": "terminal-planner-key",
        "fast_formatter": "dotenv-formatter-key", "jev": "dotenv-jev-key",
    })


def test_new_formatter_clients_use_captured_key_after_source_edit(tmp_path, monkeypatch):
    from realtimegym.agents import format_ablation

    registry, jev, expected = _sources(tmp_path / "source")
    private, _ = _capture(tmp_path, registry, jev)
    profile = load_model_profile(private / "model-registry.yaml", "glm5_3_flash")
    clients = []

    def client(**kwargs):
        clients.append(kwargs)
        return object()

    monkeypatch.setattr(format_ablation, "OpenAI", client)
    for index in range(3):
        if index == 1:
            _sources(tmp_path / "source", "B")
        agent = object.__new__(format_ablation.SnakeFormatAgent)
        agent._config_formatter(str(profile.config_paths["fast_formatter"]))
    assert [client["api_key"] for client in clients] == [expected["fast_formatter"]] * 3


def test_only_jev_snapshot_does_not_read_registry_or_validate_planner(tmp_path, monkeypatch):
    from realtimegym import batch_config

    def forbidden(*args, **kwargs):
        pytest.fail("only_jev loaded a planning profile")

    monkeypatch.setattr(batch_config, "load_model_profile", forbidden)
    jev = tmp_path / "jev-source.yaml"
    jev.write_text("api_key: offline-jev-secret\n")
    private, metadata = _capture(tmp_path, tmp_path / "missing-registry.yaml", jev, only_jev=True)
    assert not (private / "models").exists()
    assert metadata["profiles"] == {} and metadata["source_registry"] is None
    assert JevConfig.from_yaml(private / "jev.yaml").api_key == "offline-jev-secret"


def test_snapshot_reference_rejects_original_paths_and_missing_copy(tmp_path):
    registry, jev, _ = _sources(tmp_path / "source")
    private, metadata = _capture(tmp_path, registry, jev)
    kwargs = {"registry": private / "model-registry.yaml", "jev_config": private / "jev.yaml"}
    reference = read_snapshot_reference(private / "config_snapshot.json", **kwargs)
    assert reference["batch_config_id"] == metadata["batch_config_id"]
    with pytest.raises(ValueError, match="does not match"):
        read_snapshot_reference(private / "config_snapshot.json", registry=registry, jev_config=jev)
    (private / "jev.yaml").unlink()
    with pytest.raises(ValueError, match="does not match"):
        read_snapshot_reference(private / "config_snapshot.json", **kwargs)


@pytest.mark.parametrize("key", ["batch", "a", "test"])
def test_short_keys_cannot_rewrite_snapshot_identity_or_routing(tmp_path, key):
    registry, jev, _ = _sources(tmp_path / "source")
    jev.write_text(yaml.safe_dump({"api_key": key}))
    private, metadata = _capture(tmp_path, registry, jev, "batch-test-snapshot")
    reference = read_snapshot_reference(
        private / "config_snapshot.json",
        registry=private / "model-registry.yaml", jev_config=private / "jev.yaml",
    )
    assert reference["batch_config_id"] == metadata["batch_config_id"]
    assert metadata["source_registry"] == str(registry)
    assert metadata["source_jev_config"] == str(jev)
    assert JevConfig.from_yaml(private / "jev.yaml").api_key == key


def test_capture_rejects_env_references_that_workers_would_resolve_again(tmp_path, monkeypatch):
    registry, jev, _ = _sources(tmp_path / "source")
    monkeypatch.setenv("SNAKE_TEST_OUTER_KEY", "${SNAKE_TEST_INNER_KEY}")
    monkeypatch.setenv("SNAKE_TEST_INNER_KEY", "offline-original-key")
    path = registry.parent / "configs/planning.yaml"
    config = yaml.safe_load(path.read_text())
    config["api_key"] = "${SNAKE_TEST_OUTER_KEY}"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Nested environment"):
        _capture(tmp_path, registry, jev)


def test_snapshot_refuses_nonempty_or_symlink_directory(tmp_path):
    registry, jev, _ = _sources(tmp_path / "source")
    private, _ = _capture(tmp_path, registry, jev)
    link = tmp_path / "link"
    link.symlink_to(private, target_is_directory=True)
    for target in [private, link]:
        with pytest.raises(ValueError, match="empty directory"):
            create_batch_snapshot(target, registry=registry, jev_config=jev, profile_names=["glm5_3_flash"])


def _wait_for(path, processes, timeout=15):
    deadline = time.monotonic() + timeout
    while not path.exists():
        for process in processes:
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                pytest.fail(f"Batch exited before reaching its test barrier:\n{stdout}\n{stderr}")
        assert time.monotonic() < deadline, f"Timed out waiting for {path}"
        time.sleep(0.02)


@pytest.fixture(params=["snake", "freeway", "overcooked"])
def batch_wrapper(request, tmp_path, monkeypatch):
    if request.param == "freeway":
        from .test_freeway_format_ablation import mock_batch
    elif request.param == "overcooked":
        from .test_overcooked_format_ablation import mock_batch
    else:
        from .test_format_ablation import _mock_jev_batch as mock_batch
    wrapper, log = mock_batch(tmp_path, monkeypatch)
    if request.param == "snake":
        # Credential tests do not depend on the user's chosen skillbook.
        wrapper.write_text(re.sub(r"^use_skills=.*$", "use_skills=false", wrapper.read_text(), flags=re.M))
    return wrapper, log


@pytest.mark.parametrize("equals", [False, True])
def test_real_snapshot_stays_fixed_across_workers_and_difficulties(tmp_path, monkeypatch, equals, batch_wrapper):
    from .test_format_ablation import _batch_events, _cleanup_mock_batch, _assert_batch_processes_stopped

    wrapper, _ = batch_wrapper
    registry, jev, expected = _sources(tmp_path / "source")
    monkeypatch.setenv("JEV_BATCH_REAL_SNAPSHOT", "1")
    monkeypatch.setenv("JEV_BATCH_EXPECTED_KEYS", json.dumps(expected))
    hold = tmp_path / "hold"
    hold.touch()
    monkeypatch.setenv("JEV_BATCH_HOLD_FILE", str(hold))
    output = tmp_path / "run"
    jev_arg = [f"--jev-model-config={jev}"] if equals else ["--jev-model-config", str(jev)]
    process = subprocess.Popen([
        "bash", str(wrapper), "--model-registry", str(registry), *jev_arg,
        "--model-profiles", "glm5_3_flash", "glm5_3", "--modes", "raw", "fast_handoff",
        "--seeds", "0", "1", "--output", str(output),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        _wait_for(tmp_path / "ready/glm5_3_flash/E/dynamic", [process])
        _sources(tmp_path / "source", "B")
        # Invalid live YAML proves later workers do not even parse the source.
        registry.write_text("broken: [\n")
        jev.write_text("api_key: offline-new-jev-key\n")
        hold.unlink()
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, stdout + stderr
        checks = [event for event in _batch_events(tmp_path) if event["event"] == "config_checked"]
        assert len(checks) == 2 * 3 * 3 * 2
        assert {event["phase"] for event in checks} == {"first_episode", "next_episode"}
        assert len({event["config_id"] for event in checks}) == 1
        assert len({event["snapshot"] for event in checks}) == 1
        _assert_batch_processes_stopped(tmp_path)
        public = (output / "config_snapshot.json").read_text()
        assert not any(key in stdout + stderr + public for key in expected.values())
        assert "本批临时配置已清理" in stdout
    finally:
        _cleanup_mock_batch(process, tmp_path)


def test_two_live_batches_keep_independent_keys_and_cleanup(tmp_path, monkeypatch, batch_wrapper):
    from .test_format_ablation import _cleanup_mock_batch

    wrapper, _ = batch_wrapper
    registry, jev, expected_a = _sources(tmp_path / "source")
    hold = tmp_path / "hold-a"
    hold.touch()
    base = dict(os.environ, JEV_BATCH_REAL_SNAPSHOT="1")
    env_a = dict(base, JEV_BATCH_EXPECTED_KEYS=json.dumps(expected_a), JEV_BATCH_HOLD_FILE=str(hold))
    args = ["bash", str(wrapper), "--model-registry", str(registry), "--jev-model-config", str(jev),
            "--planning-policy", "persistent", "--difficulty", "H", "--modes", "raw", "--seeds", "0"]
    first = subprocess.Popen(args + ["--output", str(tmp_path / "run-a")], env=env_a,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    second = None
    try:
        _wait_for(tmp_path / "ready/glm5_3_flash/H/persistent", [first])
        a = json.loads((tmp_path / "run-a/config_snapshot.json").read_text())
        _, _, expected_b = _sources(tmp_path / "source", "B")
        env_b = dict(base, JEV_BATCH_EXPECTED_KEYS=json.dumps(expected_b))
        second = subprocess.Popen(args + ["--output", str(tmp_path / "run-b")], env=env_b,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        stdout, stderr = second.communicate(timeout=15)
        assert second.returncode == 0, stdout + stderr
        b = json.loads((tmp_path / "run-b/config_snapshot.json").read_text())
        assert a["batch_config_id"] != b["batch_config_id"]
        assert Path(a["runtime_registry"]).is_file()
        assert not Path(b["runtime_registry"]).parent.exists()
        hold.unlink()
        stdout, stderr = first.communicate(timeout=10)
        assert first.returncode == 0, stdout + stderr
        assert not Path(a["runtime_registry"]).parent.exists()
    finally:
        if second is not None and second.poll() is None:
            second.terminate()
            second.communicate(timeout=7)
        _cleanup_mock_batch(first, tmp_path)


def test_real_capture_failure_cleans_partial_files_without_exposing_key(tmp_path, monkeypatch, batch_wrapper):
    wrapper, _ = batch_wrapper
    registry, jev, _ = _sources(tmp_path / "source")
    jev.write_text('api_key: "offline-secret-invalid-yaml\n')
    monkeypatch.setenv("JEV_BATCH_REAL_SNAPSHOT", "1")
    output = tmp_path / "failed"
    run = subprocess.run([
        "bash", str(wrapper), "--model-registry", str(registry), "--jev-model-config", str(jev),
        "--output", str(output),
    ], capture_output=True, text=True, timeout=15)
    assert run.returncode == 2
    assert not output.exists()
    assert not Path((tmp_path / "snapshot_dir.txt").read_text()).exists()
    assert "offline-secret-invalid-yaml" not in run.stdout + run.stderr


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
def test_stop_during_capture_cleans_files_before_starting_workers(tmp_path, monkeypatch, stop_signal, batch_wrapper):
    from .test_format_ablation import _cleanup_mock_batch

    wrapper, calls = batch_wrapper
    fake_python = tmp_path / "fake_python"
    ready = tmp_path / "capture-ready"
    release = tmp_path / "capture-release"
    # Pause the config helper after creating a partial snapshot. No workers run.
    marker = "            if '--only-jev' not in args:"
    # textwrap.dedent has removed the embedded script's outer indentation.
    marker = marker[8:]
    insertion = (
        "    (private / 'partial.yaml').write_text('offline partial config')\n"
        f"    Path({str(ready)!r}).touch()\n"
        "    deadline = time.monotonic() + 10\n"
        f"    while not Path({str(release)!r}).exists():\n"
        "        assert time.monotonic() < deadline\n"
        "        time.sleep(0.01)\n"
    )
    source = fake_python.read_text()
    assert source.count(marker) == 1
    fake_python.write_text(source.replace(marker, insertion + marker))
    output = tmp_path / "interrupted-capture"
    process = subprocess.Popen([
        "bash", str(wrapper), "--output", str(output),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        _wait_for(ready, [process])
        private = Path((tmp_path / "snapshot_dir.txt").read_text())
        assert (private / "partial.yaml").is_file()
        process.send_signal(stop_signal)
        # Bash dispatches a trapped signal after its foreground helper returns.
        release.touch()
        stdout, stderr = process.communicate(timeout=7)
        assert process.returncode == 128 + stop_signal, stdout + stderr
        assert not private.exists()
        assert not output.exists() and not calls.exists()
    finally:
        release.touch(exist_ok=True)
        _cleanup_mock_batch(process, tmp_path)

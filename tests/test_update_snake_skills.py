"""Offline generation/refinement contracts. Every model call is a local fake."""

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/update_snake_skills.py"


@pytest.fixture
def updater(monkeypatch):
    spec = importlib.util.spec_from_file_location("snake_skill_updater_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "API_KEY", "offline-test-key")

    def forbidden(*args, **kwargs):
        raise AssertionError("Tests must never reach a network/model request")

    monkeypatch.setattr(module, "http_completion", forbidden)
    monkeypatch.setattr(module, "complete_with_progress", forbidden)
    return module


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def _book(updater, version=0):
    skills = []
    for identifier in ("RULE_A", "RULE_B"):
        skills.append({
            "skill_id": identifier, "name": identifier, "timescale": "reactive",
            "explanation_zh": "根据当前状态检查安全动作。",
            "trigger": {"description": "Before a move", "predicates": ["The next cell is observable"]},
            "invariants": ["Avoid obstacles"], "procedure": ["Check the effective next cell"],
            "stop": "Recheck after moving", "fast_instruction": "If the next cell is blocked, select a safe turn.",
            "predicted_effect": {"metric": "survival", "direction": "increase"},
            "evidence": {"supporting_cases": [f"legacy/{identifier}:t0"], "contradicting_cases": []},
        })
    book = {"protocol": "snake-skillbook-v1", "version": version,
            "mode": "generated" if version == 0 else "refined", "skills": skills,
            "update_summary": "测试技能库", "limitations_zh": ["新版效果尚未验证"],
            "provenance": {"candidate_seeds": [6]}}
    book["instructions"] = updater.compile_instructions(book)[0]
    return book


def _round(updater, tmp_path, version=0, seeds=(6, 7)):
    root = tmp_path / "batch" / "round_001"
    root.mkdir(parents=True)
    parent = _book(updater, version)
    _write(root / "skillbook.snapshot.json", parent)
    parent_hash = updater.digest((root / "skillbook.snapshot.json").read_bytes())
    ids = [s["skill_id"] for s in parent["skills"]]
    metadata = {
        "round_id": "test_round", "round_index": 1, "skills_enabled": True,
        "skill_version": version, "skillbook_sha256": parent_hash, "skill_ids": ids,
        "fast_skill_ids": ids, "slow_skill_ids": ids,
        "fast_skill_chars": len(parent["instructions"]["fast"]),
        "slow_skill_chars": len(parent["instructions"]["slow"]),
    }
    profile, policy = "glm5_3_flash", "persistent"
    matrix = {"model_profiles": [profile], "planning_policies": [policy], "difficulties": ["H"],
              "seeds": list(seeds), "modes": ["raw", "fast_handoff"], "max_steps": 4}
    for seed in matrix["seeds"]:
        for mode in matrix["modes"]:
            folder = root / profile / policy / "H" / f"{mode}_seed{seed}"
            folder.mkdir(parents=True)
            fields = {**metadata, "model_profile": profile, "planning_policy": policy,
                      "mode": mode, "input_seed": seed, "actual_seed": 8000 + seed, "difficulty": "H"}
            config = {**fields, "game": "snake", "max_steps": 4}
            _write(folder / "config.json", config)
            state = {"snake": [[3, 3]], "snake_dir": "R", "size": 8,
                     "internal_obstacles": [], "foods": [[4, 5, 10, 1]], "game_turn": 0}
            actions = "RRRR" if seed == 6 else "UURR"
            steps, reward, food = [], 0.0, 0.0
            for turn, action in enumerate(actions):
                chosen = updater.analyze_snake_state(state)["actions"][action]
                delta = float(chosen["eats_positive_food"]) if chosen["safe"] else -1.0
                reward += delta
                food += max(0, delta)
                steps.append({
                    **fields, "turn": turn, "state_before": deepcopy(state), "action": action,
                    "reward_delta": delta, "reward": reward, "done": not chosen["safe"], "reset": False,
                    "evidence_id": f"test_round/{profile}/{policy}/H/{mode}/seed{seed}/step{turn}",
                    "raw_plan": f"{seed}-{mode}-{turn}:" + "p" * 2800,
                    "formatter_response": f"{seed}-{mode}-{turn}:" + "f" * 1700,
                    "decision_information": f"{seed}-{mode}-{turn}:" + "d" * 3300,
                })
                body = [chosen["next_head"]] + state["snake"]
                if not chosen["eats_positive_food"]:
                    body.pop()
                state = {**state, "snake": body, "snake_dir": chosen["effective_action"], "game_turn": turn + 1,
                         "foods": [f for f in state["foods"] if f[:2] != chosen["next_head"]]}
            (folder / "steps.jsonl").write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")
            (folder / "trajectory.csv").write_text("turn,action\n" + "\n".join(f"{i},{a}" for i, a in enumerate(actions)))
            (folder / "environment.log").write_text("")
            survived = not steps[-1]["done"]
            result = {**fields, "completed": True, "steps": len(steps), "reward": reward,
                      "food_collected": food, "survival_success": survived,
                      "combined_success": survived and food > 0,
                      "termination": "max_steps_truncation" if survived else "environment_done",
                      "action_trace": actions,
                      "artifact_sha256": {name: updater.digest((folder / name).read_bytes()) for name in (
                          "config.json", "steps.jsonl", "trajectory.csv", "environment.log")}}
            _write(folder / "result.json", result)
    total = len(matrix["seeds"]) * len(matrix["modes"])
    _write(root / "batch_manifest.json", {**metadata, "protocol": "snake-fixed-skill-round-v1",
                                         "matrix": matrix, "total_episodes": total, "dry_run": False})
    _write(root / "progress.json", {"round_id": "test_round", "round_index": 1, "skill_version": version,
                                   "status": "completed", "dry_run": False,
                                   "completed_episodes": total, "total_episodes": total})
    baseline = tmp_path / "baseline" / profile
    for path in (root / profile).rglob("result.json"):
        folder = baseline / path.parent.relative_to(root / profile)
        for name in ("config.json", "result.json"):
            data = _read(path.with_name(name))
            for key in (*metadata, "artifact_sha256"):
                data.pop(key, None)
            _write(folder / name, data)
        steps = [json.loads(line) for line in path.with_name("steps.jsonl").read_text().splitlines()]
        for step in steps:
            for key in (*metadata, "evidence_id"):
                step.pop(key, None)
            step["raw_plan"] = "BASELINE_TEXT_MUST_NOT_BE_SENT_AS_NEW_STEP_EVIDENCE"
        (folder / "steps.jsonl").write_text("\n".join(json.dumps(s) for s in steps) + "\n")
    return root


def _refine_args(root, output, *extra):
    return ["--mode", "refine", "--input-root", str(root), "--output-dir", str(output),
            "--baseline-root", str(root.parent.parent / "baseline/glm5_3_flash"),
            "--max-evidence-steps", "8", "--per-seed-target", "4", *extra]


def _kept_revision(parent):
    result = deepcopy(parent)
    result["version"] += 1
    result["mode"] = "refined"
    result["revision_log"] = [
        {"operation": "keep", "from_skill_ids": [s["skill_id"]], "to_skill_ids": [s["skill_id"]],
         "reason_zh": "没有足够新证据支持改变此规则。", "evidence_case_ids": []}
        for s in parent["skills"]
    ]
    return result


def _seed_report(request):
    parent = request["parent_skillbook"]
    case = request["allowed_new_evidence_case_ids"][0]
    pair = request["new_trajectory_evidence"]["baseline_comparison"]["pairs"][0]["pair_id"]
    return {
        "protocol": "snake-refine-seed-report-v1", "artifact_role": "seed_refinement_report_not_final",
        "seed": request["seed"], "parent_version": parent["version"], "parent_sha256": request["parent_sha256"],
        "skill_reviews": [
            {"skill_id": s["skill_id"], "assessment": "supported", "reason_zh": "当前步骤提供有限支持。",
             "supporting_new_case_ids": [case], "contradicting_new_case_ids": [], "pair_ids": [pair]}
            for s in parent["skills"]
        ],
        "suggestions": [], "limitations_zh": ["不能据单次配对结果确认因果关系。"],
    }


def _fake_provider(updater, monkeypatch, alter=None, review_alter=None):
    requests = []

    def complete(payload, args, audit, path, label=""):
        request = json.loads(payload["messages"][1]["content"])
        requests.append(request)
        if request["task"] == "refine_seed_review":
            book = _seed_report(request)
            if review_alter:
                review_alter(book, request)
        elif request["task"] in ("refine", "refine_merge"):
            book = _kept_revision(request["parent_skillbook"])
        else:
            book = _book(updater)
            for skill in book["skills"]:
                skill["evidence"]["supporting_cases"] = request["allowed_evidence_case_ids"][:1]
        if alter and request["task"] != "refine_seed_review":
            alter(book, request)
        response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(book, ensure_ascii=False)}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300}}
        audit.update({"raw_response": response, "status": "response_saved"})
        updater.write_json(path, audit)
        return response

    monkeypatch.setattr(updater, "complete_with_progress", complete)
    return requests


def test_defaults_preserve_generate(updater):
    args = updater.parse_args([])
    assert args.mode == "generate"
    assert args.input_root == updater.INPUT_ROOT
    assert args.max_request_bytes == 900_000
    assert args.max_tokens == 131072
    assert updater.PROTOCOL == "snake-offline-skill-update-v3"
    with pytest.raises(SystemExit):
        updater.parse_args(["--parent", "some-book.json"])


def test_refine_dry_run_full_input_and_context(updater, tmp_path):
    root = _round(updater, tmp_path)
    output = tmp_path / "preview"
    assert updater.main(_refine_args(root, output, "--dry-run")) == 0
    summary = _read(output / "analysis_summary.json")
    assert summary["status"] == "dry_run_complete"
    assert summary["statistics"]["overall"]["episodes"] == 4
    assert summary["statistics"]["overall"]["steps"] == 16
    assert summary["selection"]["selected_steps"] == 8
    assert summary["selection"]["episodes_covered"] == 4
    assert summary["selection"]["by_seed"] == {"6": 4, "7": 4}
    assert summary["selection"]["context_steps"] > 0
    assert summary["seed_overlap_with_parent_induction"] == [6]
    assert summary["settings"]["request_byte_limit"] == 2_000_000
    assert summary["excerpt_char_limits"] == {"raw_plan": 2500, "formatter_response": 1500, "decision_information": 3000}
    assert summary["logical_model_requests_this_run"] == 0
    assert not (output / "refined-v1.json").exists()
    audit = _read(output / "refined-v1.audit.json")
    parent, final_evidence = updater.validate_batched_audit(audit, (output / "parent-skillbook.snapshot.json").read_bytes())
    assert final_evidence is None
    evidence = _read(output / "selected-trajectory-evidence.json")
    assert parent == _read(root / "skillbook.snapshot.json")
    assert all(s["case_id"].startswith("test_round/") for s in evidence["selected_steps"])
    assert any(s["turn"] == 2 for s in evidence["selected_steps"] if s["seed"] == 6)
    assert (output / "parent-skillbook.snapshot.json").read_bytes() == (root / "skillbook.snapshot.json").read_bytes()
    assert summary["planned_model_requests"] == 3
    assert summary["final_request_prepared"] is False
    assert len(_read(output / "paired_episodes.json")) == 4
    assert _read(output / "baseline_manifest.json")["skill_loading_metadata"] == {"not_recorded": 4}
    for seed in (6, 7):
        stage = _read(output / f"batches/seed{seed}/audit.json")
        request = json.loads(stage["request"]["messages"][1]["content"])
        detail = request["new_trajectory_evidence"]
        assert request["parent_skillbook"] == parent
        assert {s["seed"] for s in detail["selected_steps"]} == {seed}
        assert len(detail["baseline_comparison"]["pairs"]) == 2
        assert "BASELINE_TEXT_MUST_NOT_BE_SENT" not in json.dumps(detail)


@pytest.mark.parametrize("parent_version", [0, 1])
def test_batched_refinement_compiles_all_channels_and_loads(updater, tmp_path, monkeypatch, parent_version):
    root = _round(updater, tmp_path, version=parent_version)
    output = tmp_path / "new-book"
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(_refine_args(root, output)) == 0
    assert [r["task"] for r in calls] == ["refine_seed_review", "refine_seed_review", "refine_merge"]
    assert [r["seed"] for r in calls[:2]] == [6, 7]
    assert calls[0]["parent_skillbook"] == calls[1]["parent_skillbook"] == calls[2]["parent_skillbook"]
    version = parent_version + 1
    path = output / f"refined-v{version}.json"
    book = _read(path)
    assert book["version"] == version and book["mode"] == "refined"
    for channel in ("fast", "slow"):
        assert f"V{version}" in book["instructions"][channel]
        for skill in book["skills"]:
            assert book["instructions"][channel].count(f"[{skill['skill_id']}]") == 1
    assert book["provenance"]["efficacy_evaluated"] is False
    assert (output / f"refined-v{version}.changes.json").is_file()
    from realtimegym.batch_config import load_skillbook
    loaded = load_skillbook(path)
    assert loaded.metadata["skill_version"] == version
    assert loaded.fast == book["instructions"]["fast"]
    summary = _read(output / "analysis_summary.json")
    assert summary["logical_model_requests_this_run"] == 3
    assert summary["usage_all_stages"]["total_tokens"] == 900
    assert summary["usage_this_run"]["total_tokens"] == 900
    final = calls[-1]["new_trajectory_evidence"]
    assert "text_catalog" not in final
    assert len(final["seed_reports"]) == 2


@pytest.mark.parametrize("damage", ["parent", "progress", "step_version", "artifact", "evidence_id", "bool_version"])
def test_wrong_or_incomplete_inputs_fail_before_model(updater, tmp_path, damage):
    root = _round(updater, tmp_path)
    if damage == "parent":
        path = root / "skillbook.snapshot.json"
        book = _read(path)
        book["update_summary"] = "changed"
        _write(path, book)
    elif damage == "progress":
        path = root / "progress.json"
        data = _read(path)
        data["status"] = "running"
        _write(path, data)
    elif damage == "artifact":
        next(root.rglob("trajectory.csv")).write_text("changed")
    else:
        path = next(root.rglob("steps.jsonl"))
        steps = [json.loads(line) for line in path.read_text().splitlines()]
        if damage == "evidence_id":
            steps[0]["evidence_id"] = "wrong-round/step0"
        else:
            steps[0]["skill_version"] = False if damage == "bool_version" else 9
        path.write_text("\n".join(json.dumps(s) for s in steps) + "\n")
    assert updater.main(_refine_args(root, tmp_path / "rejected")) == 1
    assert not (tmp_path / "rejected/refined-v1.json").exists()


@pytest.mark.parametrize("extra", [
    ["--allow-incomplete"], ["--seeds", "6"], ["--expected-max-steps", "15"],
    ["--seed", "6"], ["--expected-max-st=15"],
])
def test_refine_rejects_filters_conflicting_with_round(updater, tmp_path, extra):
    root = _round(updater, tmp_path)
    with pytest.raises(SystemExit):
        updater.parse_args(_refine_args(root, tmp_path / "out", *extra))


def test_byte_limit_failure_preserves_full_evidence_and_lengths(updater, tmp_path):
    root = _round(updater, tmp_path)
    output = tmp_path / "oversize"
    assert updater.main(_refine_args(root, output, "--dry-run", "--max-request-bytes", "100")) == 1
    evidence = _read(output / "selected-trajectory-evidence.json")
    assert len(evidence["selected_steps"]) == 8
    assert evidence["excerpt_char_limits"]["raw_plan"] == 2500
    assert _read(output / "refined-v1.audit.json")["status"] == "failed"


def test_in_place_resume_preflight_and_recovery_do_not_recall_model(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    output = tmp_path / "finished"
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(_refine_args(root, output)) == 0
    frozen = _snapshot(output)
    resume = ["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]
    assert updater.main(resume + ["--dry-run"]) == 0
    assert _snapshot(output) == frozen
    assert updater.main(resume) == 0
    assert len(calls) == 3
    summary = _read(output / "analysis_summary.json")
    assert summary["logical_model_requests_this_run"] == 0
    assert summary["usage_this_run"] == {}
    assert summary["usage_all_stages"]["total_tokens"] == 900
    again = tmp_path / "copied"
    assert updater.main(["--mode", "refine", "--resume-from", str(output), "--output-dir", str(again)]) == 0
    assert len(calls) == 3
    assert _read(again / "refined-v1.json") == _read(output / "refined-v1.json")


@pytest.mark.parametrize("override", [
    ["--model", "different-model"], ["--max-tok", "16"], ["--base-u=http://localhost:1/v1"],
])
def test_mismatched_resume_never_changes_old_artifacts(updater, tmp_path, monkeypatch, override):
    root = _round(updater, tmp_path)
    output = tmp_path / "old"
    _fake_provider(updater, monkeypatch)
    assert updater.main(_refine_args(root, output)) == 0
    frozen = _snapshot(output)
    assert updater.main(["--mode", "refine", "--resume-from", str(output), "--resume-in-place", *override]) == 1
    assert _snapshot(output) == frozen


def test_failed_validation_saves_response_and_never_auto_repairs(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    output = tmp_path / "invalid"

    def invalid(book, request):
        book["skills"][0]["fast_instruction"] = "A changed executable rule without new evidence"

    calls = _fake_provider(updater, monkeypatch, invalid)
    assert updater.main(_refine_args(root, output)) == 1
    audit = _read(output / "refined-v1.audit.json")
    assert audit["status"] == "failed" and "raw_response" in audit
    assert not (output / "refined-v1.json").exists()
    frozen = _snapshot(output)
    assert updater.main(["--mode", "refine", "--resume-from", str(output), "--resume-in-place", "--dry-run"]) == 1
    assert _snapshot(output) == frozen
    assert updater.main(["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]) == 1
    assert len(calls) == 3


@pytest.mark.parametrize("field", ["fast_instruction", "procedure"])
def test_compiled_heading_collision_fails_before_final_save_and_in_place_writes(
        updater, tmp_path, monkeypatch, field):
    root = _round(updater, tmp_path)
    output = tmp_path / "invalid-headings"

    def invalid(book, request):
        skill = book["skills"][0]
        text = "Check the next cell.\n[RULE_B] This is body text, not a second skill heading."
        skill[field] = [text] if field == "procedure" else text
        case = request["allowed_new_evidence_case_ids"][0]
        skill["evidence"]["supporting_cases"].append(case)
        book["revision_log"][0].update({"operation": "modify", "evidence_case_ids": [case]})

    calls = _fake_provider(updater, monkeypatch, invalid)
    assert updater.main(_refine_args(root, output)) == 1
    audit = _read(output / "refined-v1.audit.json")
    assert "raw_response" in audit and "逐条覆盖" in audit["error"]
    assert not (output / "refined-v1.json").exists()
    frozen = _snapshot(output)
    resume = ["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]
    assert updater.main(resume + ["--dry-run"]) == 1
    assert updater.main(resume) == 1
    assert _snapshot(output) == frozen
    assert len(calls) == 3


def test_reparse_uses_saved_snapshot_without_source_files(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    output = tmp_path / "original"
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(_refine_args(root, output)) == 0
    root.rename(root.with_name("source-offline"))
    (tmp_path / "baseline").rename(tmp_path / "baseline-offline")
    target = tmp_path / "reparsed"
    assert updater.main(["--mode", "refine", "--reparse-audit", str(output / "refined-v1.audit.json"),
                         "--output-dir", str(target)]) == 0
    assert len(calls) == 3
    assert _read(target / "refined-v1.json") == _read(output / "refined-v1.json")


def _validation_input(updater):
    parent = _book(updater)
    evidence = {"selected_steps": [{"case_id": "round/step0", "seed": 7, "policy": "persistent", "format": "raw"}]}
    return parent, evidence, _kept_revision(parent)


def test_changed_rules_require_new_support_in_both_book_and_change_log(updater):
    parent, evidence, book = _validation_input(updater)
    book["skills"][0]["procedure"].append("Prefer more reachable space")
    book["revision_log"][0].update({"operation": "modify", "evidence_case_ids": ["round/step0"]})
    with pytest.raises(ValueError, match="新支持证据"):
        updater.validate_refined_book(json.dumps(book), parent, evidence)
    book["skills"][0]["evidence"]["supporting_cases"].append("round/step0")
    accepted, report = updater.validate_refined_book(json.dumps(book), parent, evidence)
    assert accepted["version"] == 1
    assert report["revision_operations"] == {"modify": 1, "keep": 1}
    assert report["citation_coverage"]["RULE_A"]["inherited_supporting_steps"] == 1


@pytest.mark.parametrize("operation", ["add", "delete", "merge", "split"])
def test_revision_operations_cover_parent_and_output_exactly_once(updater, operation):
    parent, evidence, book = _validation_input(updater)
    new_skill = deepcopy(book["skills"][0])
    new_skill["skill_id"] = "RULE_C"
    new_skill["evidence"]["supporting_cases"] = ["round/step0"]
    change = {"operation": operation, "from_skill_ids": [], "to_skill_ids": [],
              "reason_zh": "本轮证据支持调整", "evidence_case_ids": ["round/step0"]}
    if operation == "add":
        book["skills"].append(new_skill)
        change["to_skill_ids"] = ["RULE_C"]
        book["revision_log"].append(change)
    elif operation == "delete":
        book["skills"].pop(0)
        change["from_skill_ids"] = ["RULE_A"]
        book["revision_log"][0] = change
    elif operation == "merge":
        book["skills"] = [new_skill]
        change.update({"from_skill_ids": ["RULE_A", "RULE_B"], "to_skill_ids": ["RULE_C"]})
        book["revision_log"] = [change]
    else:
        book["skills"][0]["evidence"]["supporting_cases"] = ["round/step0"]
        book["skills"].append(new_skill)
        change.update({"from_skill_ids": ["RULE_A"], "to_skill_ids": ["RULE_A", "RULE_C"]})
        book["revision_log"][0] = change
    updater.validate_refined_book(json.dumps(book), parent, evidence)
    book["revision_log"].append(deepcopy(change))
    with pytest.raises(ValueError, match="恰好覆盖"):
        updater.validate_refined_book(json.dumps(book), parent, evidence)


def test_unknown_contradictory_and_colliding_evidence_is_rejected(updater):
    parent, evidence, book = _validation_input(updater)
    book["skills"][0]["evidence"]["supporting_cases"] = ["fabricated"]
    with pytest.raises(ValueError, match="不存在或未发送"):
        updater.validate_refined_book(json.dumps(book), parent, evidence)
    book = _kept_revision(parent)
    book["skills"][0]["evidence"]["contradicting_cases"] = list(book["skills"][0]["evidence"]["supporting_cases"])
    with pytest.raises(ValueError, match="支持和反例"):
        updater.validate_refined_book(json.dumps(book), parent, evidence)
    evidence["selected_steps"][0]["case_id"] = parent["skills"][0]["evidence"]["supporting_cases"][0]
    with pytest.raises(ValueError, match="独立且唯一"):
        updater.validate_refined_book(json.dumps(_kept_revision(parent)), parent, evidence)


def test_long_fast_instruction_is_kept_with_warning(updater):
    parent, evidence, book = _validation_input(updater)
    book["skills"][0]["fast_instruction"] = "Check safety. " * 60
    book["skills"][0]["evidence"]["supporting_cases"] = ["round/step0"]
    book["revision_log"][0].update({"operation": "modify", "evidence_case_ids": ["round/step0"]})
    accepted, report = updater.validate_refined_book(json.dumps(book), parent, evidence)
    assert accepted["skills"][0]["fast_instruction"] == book["skills"][0]["fast_instruction"]
    assert report["fast_instruction_length_violations"][0]["action"] == "preserved_without_truncation"


def test_original_generate_pipeline_and_in_place_resume(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    output = tmp_path / "generated"
    calls = _fake_provider(updater, monkeypatch)
    argv = ["--input-root", str(root / "glm5_3_flash"), "--seeds", "6", "7", "--policies", "persistent",
            "--formats", "raw", "fast_handoff", "--difficulty", "H", "--expected-max-steps", "4",
            "--max-evidence-steps", "8", "--output-dir", str(output)]
    assert updater.main(argv) == 0
    assert [r["task"] for r in calls] == ["seed_candidates", "seed_candidates", "merge_v0"]
    book = _read(output / "generated-v0.json")
    assert book["version"] == 0 and book["mode"] == "generated"
    assert _read(output / "generated-v0.audit.json")["protocol"] == "snake-offline-skill-update-v3"
    assert updater.main(argv + ["--resume-from", str(output), "--resume-in-place"]) == 0
    assert len(calls) == 3
    assert _read(output / "generated-v0.json") == book


@pytest.mark.parametrize("field", ["request", "parameters", "parent", "input_files"])
def test_corrupt_audit_cannot_be_reparsed(updater, tmp_path, monkeypatch, field):
    root = _round(updater, tmp_path)
    output = tmp_path / "source"
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(_refine_args(root, output)) == 0
    path = output / "refined-v1.audit.json"
    saved = _read(path)
    if field == "request":
        saved["request"]["model"] = "altered"
    elif field == "parameters":
        saved["parameters"]["max_tokens"] += 1
    elif field == "input_files":
        saved["input_files"][0][1] = "bad-hash"
    else:
        snapshot = output / "parent-skillbook.snapshot.json"
        snapshot.write_bytes(snapshot.read_bytes() + b"\n")
    _write(path, saved)
    target = tmp_path / "rejected-reparse"
    assert updater.main(["--mode", "refine", "--reparse-audit", str(path), "--output-dir", str(target)]) == 1
    assert len(calls) == 3
    assert not (target / "refined-v1.json").exists()


def test_prepared_dry_run_can_resume_into_batched_requests(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    output = tmp_path / "prepared"
    assert updater.main(_refine_args(root, output, "--dry-run")) == 0
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]) == 0
    assert len(calls) == 3
    assert _read(output / "analysis_summary.json")["logical_model_requests_this_run"] == 3


def test_generate_rejects_refine_resume_directory_before_model_or_writes(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    source, target = tmp_path / "refine-cache", tmp_path / "wrong-mode"
    assert updater.main(_refine_args(root, source, "--dry-run")) == 0
    frozen = _snapshot(source)
    calls = _fake_provider(updater, monkeypatch)
    with pytest.raises(SystemExit):
        updater.main([
            "--input-root", str(root / "glm5_3_flash"), "--resume-from", str(source),
            "--output-dir", str(target), "--seeds", "6", "7", "--policies", "persistent",
            "--formats", "raw", "fast_handoff", "--expected-max-steps", "4",
            "--max-evidence-steps", "8",
        ])
    assert calls == []
    assert not target.exists()
    assert _snapshot(source) == frozen


@pytest.mark.parametrize("resume", [False, True])
def test_refine_directory_lock_blocks_duplicate_work(updater, tmp_path, resume):
    import fcntl
    import os

    root = _round(updater, tmp_path)
    output = tmp_path / "locked"
    if resume:
        assert updater.main(_refine_args(root, output, "--dry-run")) == 0
        argv = ["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]
    else:
        output.mkdir()
        argv = _refine_args(root, output)
    frozen = _snapshot(output)
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert updater.main(argv) == 2
        assert _snapshot(output) == frozen
    finally:
        os.close(descriptor)


def test_deleted_skill_also_needs_new_evidence(updater):
    parent, evidence, book = _validation_input(updater)
    book["skills"].pop(0)
    book["revision_log"][0].update({"operation": "delete", "to_skill_ids": []})
    with pytest.raises(ValueError, match="引用本轮新证据"):
        updater.validate_refined_book(json.dumps(book), parent, evidence)


def test_too_small_evidence_budget_stops_before_model(updater, tmp_path):
    root = _round(updater, tmp_path)
    assert updater.main(_refine_args(root, tmp_path / "too-small", "--max-evidence-steps", "3")) == 1


def _prepared(updater, root, output):
    args = updater.parse_args(_refine_args(root, output))
    summary = {"limitations": []}
    return args, summary, updater.prepare_batched_refine(args, summary)


def test_six_seeds_make_seven_requests_with_the_same_parent(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path, seeds=range(6, 12))
    output = tmp_path / "seven-stages"
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(_refine_args(root, output, "--max-evidence-steps", "24")) == 0
    assert len(calls) == 7
    assert [r["seed"] for r in calls[:-1]] == list(range(6, 12))
    parent = _read(root / "skillbook.snapshot.json")
    assert all(r["parent_skillbook"] == parent for r in calls)
    for request in calls[:-1]:
        evidence = request["new_trajectory_evidence"]
        assert len(evidence["episode_summaries"]) == 2
        assert len(evidence["selected_steps"]) == 4
        assert {s["seed"] for s in evidence["selected_steps"]} == {request["seed"]}
        assert len(evidence["baseline_comparison"]["pairs"]) == 2
    final = calls[-1]
    assert final["task"] == "refine_merge"
    assert len(final["new_trajectory_evidence"]["seed_reports"]) == 6
    assert len(final["new_trajectory_evidence"]["episode_summaries"]) == 12
    assert "raw_plan" not in json.dumps(final)
    audit = _read(output / "refined-v1.audit.json")
    assert audit["status"] == audit["merge_status"] == "complete"
    updater.validate_batched_audit(audit, (output / "parent-skillbook.snapshot.json").read_bytes())
    assert _read(output / "analysis_summary.json")["usage_all_stages"]["total_tokens"] == 2100


def test_refine_requires_explicit_baseline(updater, tmp_path):
    root = _round(updater, tmp_path)
    with pytest.raises(SystemExit):
        updater.parse_args(["--mode", "refine", "--input-root", str(root)])
    with pytest.raises(SystemExit):
        updater.parse_args(["--baseline-root", str(tmp_path / "baseline")])


@pytest.mark.parametrize("damage", ["missing_episode", "initial_state", "horizon", "actual_seed",
                                    "inference_parameters", "extra_episode", "skill_metadata"])
def test_bad_baseline_fails_before_first_request(updater, tmp_path, monkeypatch, damage):
    root = _round(updater, tmp_path)
    folder = tmp_path / "baseline/glm5_3_flash/persistent/H/raw_seed6"
    if damage == "missing_episode":
        (folder / "result.json").unlink()
    elif damage == "initial_state":
        path = folder / "steps.jsonl"
        steps = [json.loads(line) for line in path.read_text().splitlines()]
        steps[0]["state_before"]["foods"][0][0] = 6
        path.write_text("\n".join(json.dumps(s) for s in steps) + "\n")
    elif damage == "extra_episode":
        _write(folder.with_name("raw_seed8") / "result.json", _read(folder / "result.json"))
    else:
        path = folder / "config.json"
        config = _read(path)
        if damage == "horizon":
            config["max_steps"] += 1
        elif damage == "actual_seed":
            config["actual_seed"] += 1
        elif damage == "inference_parameters":
            # A nested provider key named config is an inference setting, not a path to ignore.
            config["planner"] = {"inference_parameters": {"config": {"temperature": 0.5}}}
        else:
            config["skills_enabled"] = "false"
        _write(path, config)
    calls = _fake_provider(updater, monkeypatch)
    output = tmp_path / "bad-baseline"
    assert updater.main(_refine_args(root, output)) == 1
    assert calls == []
    assert not (output / "refined-v1.json").exists()


def test_pairing_reports_descriptive_outcomes_and_preserves_legacy_unknowns(updater, tmp_path):
    root = _round(updater, tmp_path)
    _, _, prepared = _prepared(updater, root, tmp_path / "unused")
    comparison = prepared["audit"]["comparison"]
    assert comparison["overall"]["transitions"] == {"failure_to_failure": 2, "success_to_success": 2}
    assert comparison["overall"]["baseline"] == comparison["overall"]["new"]
    assert comparison["causal_effect_established"] is False
    manifest = prepared["audit"]["baseline_manifest"]
    assert manifest["history"]["verified"] is False
    assert manifest["skill_loading_metadata"] == {"not_recorded": 4}
    for pair in comparison["pairs"]:
        assert all(value == 0 for value in pair["delta"].values())
        assert pair["initial_state_matched"] is True
        assert pair["baseline_episode_id"].startswith("baseline/")
        assert pair["new_episode_id"].startswith("test_round/")


def test_baseline_historical_audit_checks_files_and_original_book(updater, tmp_path):
    root = _round(updater, tmp_path)
    args = updater.parse_args(_refine_args(root, tmp_path / "unused"))
    args.baseline_audit_dir = folder = tmp_path / "history"
    evidence = {"selected_steps": []}
    payload = {"messages": [{"role": "system", "content": "test"},
                            {"role": "user", "content": updater.json_text({"trajectory_evidence": evidence})}]}
    evidence_hash = updater.digest(updater.json_text(evidence).encode())
    book = _book(updater)
    book["provenance"]["evidence_sha256"] = evidence_hash
    _write(folder / "generated-v0.json", book)
    raw = (folder / "generated-v0.json").read_bytes()
    files = [{"path": str(path), "sha256": updater.digest(path.read_bytes())}
             for path in sorted(args.baseline_root.rglob("*")) if path.is_file()]
    former = Path("/old-location-before-rename/model")
    manifest = [{**item, "path": str(former / Path(item["path"]).relative_to(args.baseline_root))}
                for item in files]
    _write(folder / "analysis_summary.json", {"status": "complete", "input_root": str(former), "manifest": manifest})
    _write(folder / "generated-v0.audit.json", {
        "status": "complete", "protocol": updater.PROTOCOL, "pipeline": "seed_batches_then_merge",
        "stage": "merge_v0", "request": payload, "evidence_sha256": evidence_hash,
        "request_sha256": updater.digest(updater.json_text(payload).encode()),
    })
    history = updater.verify_baseline_history(args, files, book, raw, [])
    assert history["verified"] is True and history["files_verified"] == 12
    with pytest.raises(ValueError, match="父快照"):
        updater.verify_baseline_history(args, files, book, raw + b"\n", [])
    changed = deepcopy(files)
    changed[0]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="文件清单/哈希"):
        updater.verify_baseline_history(args, changed, book, raw, [])
    audit = _read(folder / "generated-v0.audit.json")
    audit["request"]["messages"][0]["content"] = "changed"
    _write(folder / "generated-v0.audit.json", audit)
    with pytest.raises(ValueError, match="请求哈希"):
        updater.verify_baseline_history(args, files, book, raw, [])


@pytest.mark.parametrize("damage", ["cross_seed", "pair_as_step", "historical_as_new", "missing_parent",
                                    "mixed_without_contradiction", "unknown_skill", "duplicate_support",
                                    "missing_suggestion_evidence", "merge_one_source", "parent_hash"])
def test_invalid_seed_report_stops_without_merge_or_auto_repair(updater, tmp_path, monkeypatch, damage):
    root = _round(updater, tmp_path)
    output = tmp_path / "bad-report"

    def invalidate(report, request):
        review = report["skill_reviews"][0]
        if damage == "cross_seed":
            review["supporting_new_case_ids"] = [review["supporting_new_case_ids"][0].replace("seed6", "seed7")]
        elif damage == "pair_as_step":
            review["supporting_new_case_ids"] = review["pair_ids"]
        elif damage == "historical_as_new":
            review["supporting_new_case_ids"] = request["allowed_parent_evidence_case_ids"][:1]
        elif damage == "missing_parent":
            report["skill_reviews"].pop()
        elif damage == "mixed_without_contradiction":
            review["assessment"] = "mixed"
        elif damage == "unknown_skill":
            review["skill_id"] = "UNKNOWN"
        elif damage == "duplicate_support":
            review["contradicting_new_case_ids"] = review["supporting_new_case_ids"]
        elif damage == "parent_hash":
            report["parent_sha256"] = "wrong"
        else:
            report["suggestions"] = [{
                "suggestion_id": "SEED6_S1", "operation": "merge" if damage == "merge_one_source" else "modify",
                "from_skill_ids": ["RULE_A"], "proposal_en": "Recheck safety before moving.",
                "reason_zh": "步骤证据", "pair_ids": [],
                "evidence_case_ids": review["supporting_new_case_ids"] if damage == "merge_one_source" else [],
            }]

    calls = _fake_provider(updater, monkeypatch, review_alter=invalidate)
    assert updater.main(_refine_args(root, output)) == 1
    assert len(calls) == 1
    stage = _read(output / "batches/seed6/audit.json")
    assert stage["status"] == "failed" and "raw_response" in stage
    # A rejected report still consumed the tokens reported by the provider.
    summary = _read(output / "analysis_summary.json")
    assert summary["usage_this_run"]["total_tokens"] == 300
    assert summary["usage_all_stages"]["total_tokens"] == 300
    assert not (output / "refined-v1.json").exists()
    frozen = _snapshot(output)
    assert updater.main(["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]) == 1
    assert _snapshot(output) == frozen
    assert len(calls) == 1


def test_final_can_only_cite_new_steps_that_seed_reports_used(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    output = tmp_path / "uncited-step"

    def invalid(book, request):
        allowed = set(request["allowed_new_evidence_case_ids"])
        case = next(s["case_id"] for s in request["new_trajectory_evidence"]["selected_steps"]
                    if s["case_id"] not in allowed)
        book["skills"][0]["evidence"]["supporting_cases"].append(case)

    calls = _fake_provider(updater, monkeypatch, invalid)
    assert updater.main(_refine_args(root, output)) == 1
    assert len(calls) == 3
    assert "seed 报告未引用" in _read(output / "refined-v1.audit.json")["error"]


@pytest.mark.parametrize("fail_at", ["seed7", "merge"])
def test_stage_failure_resumes_only_unfinished_requests(updater, tmp_path, monkeypatch, fail_at):
    root = _round(updater, tmp_path)
    output = tmp_path / "interrupted"
    calls = _fake_provider(updater, monkeypatch)
    complete = updater.complete_with_progress

    def fail(payload, args, audit, path, label=""):
        request = json.loads(payload["messages"][1]["content"])
        stage = "merge" if request["task"] == "refine_merge" else f"seed{request['seed']}"
        if stage == fail_at:
            audit["attempts"] = [{"attempt": 1, "status": "failed", "stream": {"events": 1}}]
            updater.write_json(path, audit)
            updater.write_json(path.with_name(path.name.replace("audit.json", "stream.partial.json")),
                               {"status": "failed", "content": "partial only"})
            raise updater.CompletionError("模拟流中断；不能自动重发")
        return complete(payload, args, audit, path, label)

    monkeypatch.setattr(updater, "complete_with_progress", fail)
    assert updater.main(_refine_args(root, output)) == 1
    complete_count = 1 if fail_at == "seed7" else 2
    assert len(calls) == complete_count
    assert _read(output / "analysis_summary.json")["usage_all_stages"]["total_tokens"] is None
    raw6 = _read(output / "batches/seed6/audit.json")["raw_response"]
    monkeypatch.setattr(updater, "complete_with_progress", complete)
    assert updater.main(["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]) == 0
    assert len(calls) == 3
    assert _read(output / "batches/seed6/audit.json")["raw_response"] == raw6
    summary = _read(output / "analysis_summary.json")
    assert summary["logical_model_requests_this_run"] == 3 - complete_count
    assert summary["usage_this_run"]["total_tokens"] == (3 - complete_count) * 300
    assert summary["usage_all_stages"]["total_tokens"] == 900
    archive = output / ("batches/seed7/previous_attempts" if fail_at == "seed7" else "previous_attempts")
    assert list(archive.rglob("*stream.partial.json"))


def test_all_seed_budgets_checked_before_any_model_call(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    calls = _fake_provider(updater, monkeypatch)
    original = updater.make_review_payload

    def enlarge(parent, evidence, context, args):
        payload = original(parent, evidence, context, args)
        if evidence["seed"] == 7:
            payload["messages"][0]["content"] += "a" * 100_000
        return payload

    monkeypatch.setattr(updater, "make_review_payload", enlarge)
    assert updater.main(_refine_args(root, tmp_path / "oversize-second", "--max-request-bytes", "90000")) == 1
    assert calls == []


def test_final_budget_failure_can_resume_without_repeating_seed_reviews(updater, tmp_path, monkeypatch):
    root = _round(updater, tmp_path)
    output = tmp_path / "large-reports"

    def enlarge(report, request):
        report["limitations_zh"] = ["Long report data: " + "a" * 100_000]

    calls = _fake_provider(updater, monkeypatch, review_alter=enlarge)
    assert updater.main(_refine_args(root, output, "--max-request-bytes", "90000")) == 1
    assert len(calls) == 2
    assert _read(output / "analysis_summary.json")["final_request_prepared"] is True
    frozen = _snapshot(output)
    resume = ["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]
    assert updater.main(resume + ["--dry-run"]) == 1
    assert _snapshot(output) == frozen
    assert updater.main(resume + ["--max-request-bytes", "900000"]) == 0
    assert len(calls) == 3
    assert _read(output / "analysis_summary.json")["logical_model_requests_this_run"] == 1


@pytest.mark.parametrize("started", [False, True])
def test_missing_stage_audit_is_only_safe_before_stage_was_started(updater, tmp_path, monkeypatch, started):
    root = _round(updater, tmp_path)
    output = tmp_path / "missing-stage"
    assert updater.main(_refine_args(root, output, "--dry-run")) == 0
    (output / "batches/seed7/audit.json").unlink()
    if started:
        path = output / "refined-v1.audit.json"
        audit = _read(path)
        audit["seed_plan"][1]["status"] = "requesting"
        _write(path, audit)
    frozen = _snapshot(output)
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(["--mode", "refine", "--resume-from", str(output), "--resume-in-place"]) == int(started)
    if started:
        assert _snapshot(output) == frozen and calls == []
    else:
        assert len(calls) == 3


@pytest.mark.parametrize("complete", [False, True])
def test_legacy_single_request_only_allows_complete_offline_reparse(updater, tmp_path, monkeypatch, complete):
    root = _round(updater, tmp_path)
    legacy = tmp_path / "legacy"
    args, summary, prepared = _prepared(updater, root, legacy)
    context = {k: v for k, v in prepared["audit"]["context"].items() if not k.startswith("baseline_")}
    evidence = prepared["full"]
    evidence["protocol"] = "snake-refine-evidence-v1"
    payload = updater.make_refine_payload(prepared["parent"], evidence, context, args)
    audit = updater.make_refine_audit(payload, evidence, context, args, summary["manifest"])
    audit["status"] = "complete" if complete else "failed"
    if complete:
        audit["raw_response"] = {"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(_kept_revision(prepared["parent"]))}}]}
    _write(legacy / "refined-v1.audit.json", audit)
    (legacy / "parent-skillbook.snapshot.json").write_bytes(prepared["raw"])
    frozen = _snapshot(legacy)
    calls = _fake_provider(updater, monkeypatch)
    with pytest.raises(SystemExit):
        updater.main(["--mode", "refine", "--resume-from", str(legacy), "--resume-in-place"])
    assert _snapshot(legacy) == frozen and calls == []
    root.rename(root.with_name("offline"))
    (tmp_path / "baseline").rename(tmp_path / "baseline-offline")
    target = tmp_path / "legacy-reparsed"
    assert updater.main(["--mode", "refine", "--reparse-audit", str(legacy / "refined-v1.audit.json"),
                         "--output-dir", str(target)]) == (0 if complete else 1)
    assert (target / "refined-v1.json").is_file() is complete
    assert calls == [] and _snapshot(legacy) == frozen


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("complete", [False, True])
def test_copy_resume_refuses_source_that_is_still_locked(updater, tmp_path, monkeypatch, dry_run, complete):
    import fcntl
    import os

    root = _round(updater, tmp_path)
    source, output = tmp_path / "source", tmp_path / "copied"
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(_refine_args(root, source, *([] if complete else ["--dry-run"]))) == 0
    previous_calls = len(calls)
    frozen = _snapshot(source)
    descriptor = os.open(source, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        argv = ["--mode", "refine", "--resume-from", str(source), "--output-dir", str(output)]
        assert updater.main(argv + (["--dry-run"] if dry_run else [])) == 2
        assert len(calls) == previous_calls
        assert _snapshot(source) == frozen
        assert not output.exists() or _snapshot(output) == {}
    finally:
        os.close(descriptor)


def test_failed_copy_lock_acquisition_releases_source_lock(updater, tmp_path):
    import fcntl
    import os

    root = _round(updater, tmp_path)
    source, output = tmp_path / "a-source", tmp_path / "z-output"
    assert updater.main(_refine_args(root, source, "--dry-run")) == 0
    output.mkdir()
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert updater.main(["--mode", "refine", "--resume-from", str(source),
                             "--output-dir", str(output)]) == 2
        source_descriptor = os.open(source, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(source_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(source_descriptor)
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("complete", [False, True])
def test_copy_dry_run_reports_cached_progress_without_new_usage(updater, tmp_path, monkeypatch, complete):
    root = _round(updater, tmp_path)
    source, output = tmp_path / "source", tmp_path / "copied-preview"
    calls = _fake_provider(updater, monkeypatch)
    assert updater.main(_refine_args(root, source, *([] if complete else ["--dry-run"]))) == 0
    previous_calls = len(calls)
    frozen = _snapshot(source)
    assert updater.main(["--mode", "refine", "--resume-from", str(source),
                         "--output-dir", str(output), "--dry-run"]) == 0
    summary = _read(output / "analysis_summary.json")
    assert summary["status"] == "dry_run_complete"
    assert summary["completed_batches"] == (2 if complete else 0)
    assert summary["usage_this_run"] == {}
    assert summary["logical_model_requests_this_run"] == 0
    if complete:
        assert summary["usage_all_stages"]["total_tokens"] == 900
    else:
        assert summary["usage_all_stages"] == {}
    assert not (output / "refined-v1.json").exists()
    assert len(calls) == previous_calls and _snapshot(source) == frozen

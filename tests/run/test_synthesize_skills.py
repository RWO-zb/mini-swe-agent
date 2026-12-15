import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from minisweagent.run.synthesize_skills import DEFAULT_CONFIG, app, run_reports
from minisweagent.synthesis.pipeline import generate

CONFIG = yaml.safe_load(DEFAULT_CONFIG.read_text())
ENTRY = {
    "title": "Read back",
    "trigger": "When changing serialization.",
    "action": "Read the saved value.",
    "lesson_id": "L1",
}
RESULT = {
    "name": "check-storage",
    "description": "Check: persisted values",
    "skills": [ENTRY | {"title": f"Read back {key}", "lesson_id": key} for key in ("L1", "L2", "L3", "L4")],
}


def report(task="alpha"):
    comparison = dict(
        id="C1",
        stage="repair",
        topic="How should persisted values be verified?",
        success_behavior="read",
        failure_behavior="skip",
        interpretation="verify",
        evidence_refs=[],
        uncertainties=[],
    )
    lesson = dict(
        id="L1",
        title="Read value",
        finding="Read-back checks reveal persistence differences.",
        rationale="check value",
        comparison_ids=["C1"],
        boundaries=[],
    )
    return dict(
        schema_version="2.0",
        pair={"task_id": task},
        task_summary=task,
        limitations=[],
        comparisons=[comparison, comparison | {"id": "unused"}],
        lessons=[lesson | {"id": key} for key in ("L1", "L2", "L3", "L4")],
    )


def test_evaluation_evidence_survives_report_loading():
    from minisweagent.synthesis.schema import Report

    body = report()
    evidence = {
        "trajectory_id": "mini/alpha",
        "source": "evaluation_output",
        "action_id": None,
        "start_line": 10,
        "end_line": 15,
        "note": "Failure in post-submission test log",
    }
    body["comparisons"][0]["evidence_refs"] = [evidence]
    payload = Report.model_validate(body).payload()
    assert payload["comparisons"][0]["evidence_refs"] == [evidence]
    assert payload["comparisons"][0]["topic"] == body["comparisons"][0]["topic"]
    assert payload["lessons"][0]["finding"] == body["lessons"][0]["finding"]
    assert payload["lessons"][0]["comparison_ids"] == ["C1"]


APPROVED = {"verdict": "approved", "issues": []}
REVISE = {
    "verdict": "revise",
    "issues": [{"lesson_ids": ["L1"], "problem": "Edit location disclosed", "reason": "Predicts the core edit"}],
}
CANDIDATE = {
    "name": RESULT["name"],
    "description": RESULT["description"],
    "decisions": [entry | {"decision": "keep"} for entry in RESULT["skills"]],
}


def responses(*runs):
    pending = iter(runs)

    def make_model(*, tools, **kwargs):
        name = tools[0]["function"]["name"]
        expected, submissions = next(pending)
        assert name == expected
        outputs = []
        for arguments in submissions:
            call = {
                "id": "s",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            action = {"tool_call_id": "s", "name": name, "arguments": arguments}
            outputs.append(make_toolcall_output(None, [call], [action]))
        return DeterministicToolcallModel(outputs=outputs, **kwargs)

    return make_model


def read_json(directory, filename):
    return json.loads((directory / filename).read_text())


def test_single_task_outputs_and_correction(tmp_path):
    path = tmp_path / "analysis.json"
    root = tmp_path / "results"
    for task in ("alpha", "beta"):
        path.write_text(json.dumps(report(task)))
        decisions = CANDIDATE["decisions"][:]
        decisions[1] = {"lesson_id": "L2", "decision": "skip", "reason": "Only an implementation recipe"}
        reversed_result = CANDIDATE | {"decisions": decisions[::-1]}
        incomplete_result = CANDIDATE | {"decisions": decisions[:-1]}
        directory = generate(
            path,
            root,
            CONFIG | {"review_model": {"model_name": "offline-review"}},
            responses(("submit_result", [incomplete_result, reversed_result]), ("submit_review", [APPROVED])),
        )
        trace = read_json(directory, "trajectory.json")
        payload = json.loads(trace["messages"][1]["content"])
        assert payload["task_summary"] == task and [c["id"] for c in payload["comparisons"]] == ["C1"]
        assert trace["info"]["model_stats"]["api_calls"] == 2
        generation = read_json(directory, "generation.json")
        assert not Path(generation["report_path"]).is_absolute()
        assert (directory / generation["report_path"]).resolve() == path.resolve()
        assert generation["task_id"] == directory.name == task
        assert directory.parent == root
        assert generation["source_namespace"] == f"{generation['run_id']}/{task}"
        assert generation["status"] == "generated" and generation["decisions"] == decisions
        assert generation["prompt_version"] == "6.2" and generation["review_model"] == "offline-review"
        assert generation["review_prompt_version"] == "2.2"
        skills = [entry for entry in RESULT["skills"] if entry["lesson_id"] != "L2"]
        assert generation["skills"] == skills
        markdown = (directory / "SKILL.md").read_text()
        audit = read_json(directory, "review-trajectory.json")
        audit_input = json.loads(audit["messages"][1]["content"])
        assert audit["info"]["model_stats"]["api_calls"] == 1
        assert audit_input == {"report": payload, "decisions": decisions, "replay_markdown": markdown}
        _, header, body = markdown.split("---\n")
        assert yaml.safe_load(header) == {"name": RESULT["name"], "description": RESULT["description"]}
        assert [section.splitlines()[0] for section in body.split("\n## ")[1:]] == [entry["title"] for entry in skills]
        assert "Only an implementation recipe" not in markdown
    assert len(list(root.glob("*/SKILL.md"))) == 2
    with pytest.raises(FileExistsError):
        generate(path, root, CONFIG, responses())


@pytest.mark.parametrize("lesson_id", ["L1", "unknown"])
def test_invalid_lesson_ids_leave_diagnostics(tmp_path, lesson_id):
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(report()))
    invalid = CANDIDATE | {
        "decisions": CANDIDATE["decisions"][:-1] + [CANDIDATE["decisions"][0] | {"lesson_id": lesson_id}]
    }
    with pytest.raises(ValueError, match="LimitsExceeded"):
        generate(path, tmp_path, CONFIG | {"step_limit": 1}, responses(("submit_result", [invalid])))
    directory = tmp_path / "alpha"
    assert read_json(directory, "generation.json")["status"] == "generation_failed"
    assert (directory / "trajectory.json").is_file()
    assert not (directory / "SKILL.md").exists()


def test_all_skipped_requires_approval(tmp_path):
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(report()))
    decisions = [
        {"lesson_id": entry["lesson_id"], "decision": "skip", "reason": "No supported diagnostic"}
        for entry in RESULT["skills"]
    ]
    directory = generate(
        path,
        tmp_path,
        CONFIG,
        responses(("submit_result", [CANDIDATE | {"decisions": decisions}]), ("submit_review", [APPROVED])),
    )
    record = read_json(directory, "generation.json")
    assert record["status"] == "no_replay_skill" and record["skills"] == [] and record["decisions"] == decisions
    audit = read_json(directory, "review-trajectory.json")
    assert json.loads(audit["messages"][1]["content"])["replay_markdown"] is None
    assert not (directory / "SKILL.md").exists()
    assert generate(path, tmp_path, CONFIG, responses(), skip_completed=True) == directory


@pytest.mark.parametrize("accepted", [True, False])
def test_review_allows_exactly_one_revision(tmp_path, accepted):
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(report()))
    model = responses(
        ("submit_result", [CANDIDATE]),
        ("submit_review", [REVISE]),
        ("submit_result", [CANDIDATE | {"name": "revised-storage"}]),
        ("submit_review", [APPROVED if accepted else REVISE]),
    )
    if accepted:
        directory = generate(path, tmp_path, CONFIG, model)
        assert "name: revised-storage" in (directory / "SKILL.md").read_text()
    else:
        with pytest.raises(ValueError, match="rejected both candidates"):
            generate(path, tmp_path, CONFIG, model)
        directory = tmp_path / "alpha"
        assert not (directory / "SKILL.md").exists()
    record = read_json(directory, "generation.json")
    assert record["status"] == ("generated" if accepted else "review_rejected")
    assert [item["verdict"] for item in record["reviews"]] == ["revise", "approved" if accepted else "revise"]
    revised_trace = read_json(directory, "trajectory-2.json")
    assert json.loads(revised_trace["messages"][1]["content"])["review_feedback"] == REVISE
    reviewed_again = read_json(directory, "review-trajectory-2.json")
    reviewed_input = json.loads(reviewed_again["messages"][1]["content"])
    assert "name: revised-storage" in reviewed_input["replay_markdown"]
    assert "review_feedback" not in reviewed_input


@pytest.mark.parametrize("audit_outputs", [[], [APPROVED | {"issues": REVISE["issues"]}]])
def test_failed_or_invalid_review_blocks_publication(tmp_path, audit_outputs):
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(report()))
    with pytest.raises(ValueError):
        generate(
            path,
            tmp_path,
            CONFIG,
            responses(("submit_result", [CANDIDATE]), ("submit_review", audit_outputs)),
        )
    directory = tmp_path / "alpha"
    record = read_json(directory, "generation.json")
    assert record["status"] == "review_failed" and record["skills"] == [] and record["reviews"] == []
    assert (directory / "review-trajectory.json").exists()
    assert not (directory / "SKILL.md").exists()


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        {},
        {"messages": []},
        report("../unsafe"),
        report() | {"schema_version": "old"},
        report() | {"comparisons": []},
        report() | {"lessons": report()["lessons"] * 2},
    ],
)
def test_cli_rejects_invalid_input_before_generation(tmp_path, invalid):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(invalid))
    output = tmp_path / "out"
    result = CliRunner().invoke(app, ["--input", str(path), "--output-dir", str(output)])
    assert result.exit_code and "Error" in result.output
    assert not output.exists()


def test_empty_report_does_not_call_model(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text(json.dumps(report() | {"lessons": []}))
    directory = generate(path, tmp_path / "out", CONFIG, responses())
    record = read_json(directory, "generation.json")
    assert record["status"] == "no_replay_skill" and record["skills"] == [] and record["decisions"] == []
    assert not (directory / "SKILL.md").exists() and not (directory / "trajectory.json").exists()


def test_batch_continues_after_failure_and_reuses_only_matching_results(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    paths = [inputs / f"{task}.analysis.json" for task in ("alpha", "beta", "gamma")]
    for task, path in zip(("alpha", "beta", "gamma"), paths, strict=True):
        path.write_text(json.dumps(report(task)))
    output = tmp_path / "results"
    factory = responses(
        ("submit_result", [CANDIDATE]),
        ("submit_review", []),
        ("submit_result", [CANDIDATE]),
        ("submit_review", [APPROVED]),
        ("submit_result", [CANDIDATE]),
        ("submit_review", [APPROVED]),
    )
    assert run_reports(paths, output, CONFIG, model_class=factory)
    assert read_json(output, "summary.json")["counts"] == {"completed": 2, "skipped": 0, "failed": 1}
    failed_trace = (output / "alpha/review-trajectory.json").read_bytes()
    assert run_reports(paths, output, CONFIG, skip_completed=True, model_class=responses())
    assert read_json(output, "summary.json")["counts"] == {"completed": 0, "skipped": 2, "failed": 1}
    assert (output / "alpha/review-trajectory.json").read_bytes() == failed_trace
    assert not run_reports(paths, output, CONFIG, task="gamma", skip_completed=True, model_class=responses())
    moved = tmp_path.with_name(tmp_path.name + "-moved")
    tmp_path.rename(moved)
    paths = [moved / "inputs" / p.name for p in paths]
    output = moved / "results"
    assert not run_reports(paths, output, CONFIG, task="beta", skip_completed=True, model_class=responses())
    with pytest.raises(FileExistsError):
        generate(paths[1], output, CONFIG | {"step_limit": 99}, responses(), skip_completed=True)
    paths[1].write_text(json.dumps(report("beta") | {"task_summary": "changed"}))
    with pytest.raises(FileExistsError):
        generate(paths[1], output, CONFIG, responses(), skip_completed=True)
    (output / "gamma/SKILL.md").write_text("changed")
    with pytest.raises(FileExistsError):
        generate(paths[2], output, CONFIG, responses(), skip_completed=True)


def test_batch_preflight_and_cli_selection(tmp_path):
    source = tmp_path / "inputs"
    source.mkdir()
    for name in ("one", "two"):
        (source / f"{name}.analysis.json").write_text(json.dumps(report() | {"lessons": []}))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Duplicate task ID"):
        run_reports(list(source.glob("*.analysis.json")), output, CONFIG, model_class=responses())
    assert not output.exists()
    (source / "two.analysis.json").write_text(json.dumps(report("beta") | {"lessons": []}))
    args = ["--input-dir", str(source), "--output-dir", str(output), "--task", "beta"]
    assert CliRunner().invoke(app, args).exit_code == 0
    assert not (output / "alpha").exists()
    assert CliRunner().invoke(app, args + ["--skip-completed"]).exit_code == 0
    assert read_json(output, "summary.json")["counts"] == {"completed": 0, "skipped": 1, "failed": 0}
    assert CliRunner().invoke(app, args).exit_code == 1
    assert CliRunner().invoke(app, args + ["--input", str(source / "one.analysis.json")]).exit_code == 1
    assert CliRunner().invoke(app, args + ["--task", "missing"]).exit_code == 1


def test_both_failed_generation(tmp_path):
    body = report()
    body.update(schema_version="2.1", mode="both-failed")
    for comparison in body["comparisons"]:
        comparison["failure_a_behavior"] = comparison.pop("success_behavior")
        comparison["failure_b_behavior"] = comparison.pop("failure_behavior")
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(body))
    output = generate(
        path, tmp_path / "results", CONFIG, responses(("submit_result", [CANDIDATE]), ("submit_review", [APPROVED]))
    )
    trace = read_json(output, "trajectory.json")
    payload = json.loads(trace["messages"][1]["content"])
    assert payload["mode"] == "both-failed"
    assert payload["comparisons"][0]["failure_a_behavior"] == "read"
    assert read_json(output, "generation.json")["mode"] == "both-failed"
    assert (output / "SKILL.md").is_file()


@pytest.mark.parametrize(("workers", "expected_peak"), [(1, 1), (2, 2)])
def test_generation_workers_keep_review_order_and_results(tmp_path, reset_global_stats, workers, expected_peak):
    from threading import Barrier, Lock

    barrier, lock = Barrier(2), Lock()
    active = peak = generation_calls = 0
    stages = {}

    class ConcurrentModel(DeterministicToolcallModel):
        def __init__(self, tools, **kwargs):
            self.stage = tools[0]["function"]["name"]
            arguments = CANDIDATE if self.stage == "submit_result" else APPROVED
            super().__init__(
                outputs=[
                    make_toolcall_output(
                        None,
                        [],
                        [
                            {
                                "name": self.stage,
                                "arguments": arguments,
                                "tool_call_id": "submit",
                            }
                        ],
                    )
                ],
                **kwargs,
            )

        def query(self, messages, **kwargs):
            nonlocal active, peak, generation_calls
            payload = json.loads(messages[1]["content"])
            task = payload["task_summary"] if self.stage == "submit_result" else payload["report"]["task_summary"]
            with lock:
                active += 1
                peak = max(peak, active)
                stages.setdefault(task, []).append(self.stage)
                if self.stage == "submit_result":
                    generation_calls += 1
                ordinal = generation_calls
            try:
                if workers == 2 and self.stage == "submit_result" and ordinal <= 2:
                    barrier.wait(timeout=5)
                if self.stage == "submit_review" and task == "alpha":
                    raise RuntimeError("offline review failure")
                return super().query(messages, **kwargs)
            finally:
                with lock:
                    active -= 1

    paths = [tmp_path / f"{task}.analysis.json" for task in ("alpha", "beta", "gamma")]
    for path in paths:
        path.write_text(json.dumps(report(path.name.split(".")[0])))
    output = tmp_path / "parallel"
    assert run_reports(paths, output, CONFIG, model_class=ConcurrentModel, workers=workers)
    assert peak == expected_peak
    summary = read_json(output, "summary.json")
    assert summary["counts"] == {"completed": 2, "skipped": 0, "failed": 1}
    assert [item["task_id"] for item in summary["tasks"]] == ["alpha", "beta", "gamma"]
    assert stages == {task: ["submit_result", "submit_review"] for task in ("alpha", "beta", "gamma")}
    assert read_json(output / "alpha", "generation.json")["status"] == "review_failed"
    assert (output / "alpha/review-trajectory.json").exists() and not (output / "alpha/SKILL.md").exists()
    saved = {task: (output / task / "SKILL.md").read_bytes() for task in ("beta", "gamma")}
    for task in saved:
        assert read_json(output / task, "generation.json")["task_id"] == task
        assert read_json(output / task, "review-trajectory.json")["info"]["model_stats"]["api_calls"] == 1
    assert run_reports(paths, output, CONFIG, model_class=ConcurrentModel, workers=workers, skip_completed=True)
    assert read_json(output, "summary.json")["counts"] == {"completed": 0, "skipped": 2, "failed": 1}
    assert generation_calls == 3
    assert all((output / task / "SKILL.md").read_bytes() == body for task, body in saved.items())

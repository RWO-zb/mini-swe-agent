import hashlib
import json
import sqlite3
from functools import partial
from pathlib import Path

import pytest

from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from minisweagent.synthesis.selection import read_json, select_batch

CONFIG = {
    "model": {"model_name": "deterministic"},
    "language": "English",
    "max_input_chars": 120_000,
    "step_limit": 8,
    "cost_limit": 0,
}


def model_for(*calls):
    outputs = []
    for name, arguments in calls:
        call_id = str(len(outputs))
        tool = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        action = {"name": name, "arguments": arguments, "tool_call_id": call_id}
        outputs.append(make_toolcall_output(None, [tool], [action]))
    return partial(DeterministicToolcallModel, outputs=outputs)


def write(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def batch(tmp_path):
    tasks = [
        {"task_id": task, "passed": task != "gamma", "skill_dir": f"{task}/v1"} for task in ("alpha", "beta", "gamma")
    ]
    pairs = []
    for task in tasks[:2]:
        name = task["task_id"]
        pair = {"task_id": name, "failure": f"old/codex/{name}.json", "success": f"old/mini/{name}.json"}
        pairs.append(pair)
        turns = [{"id": 1, "command": "check"}]
        for path, family in [
            (pair["failure"], "codex"),
            (pair["success"], "mini"),
            (f"replay/codex/{name}.json", "codex"),
        ]:
            write(tmp_path / path, {"trajectory_id": f"{family}/{name}", "turns": turns, "submission": "patch"})
        skill_dir = tmp_path / task["skill_dir"]
        write(
            skill_dir / "generation.json",
            {
                "task_summary": name,
                "source_namespace": f"original-run/{name}",
                "skills": [{"lesson_id": "L1"}, {"lesson_id": "L2"}],
            },
        )
        (skill_dir / "SKILL.md").write_text("# Skills\n\n## One\n\n- Action one\n\n## Two\n\n- Action two\n")
    for name in ("old", "replay"):
        with sqlite3.connect(tmp_path / f"{name}.sqlite") as db:
            db.execute("CREATE TABLE outputs (trajectory_id TEXT, action_id INTEGER, output_json TEXT)")
            db.execute("INSERT INTO outputs VALUES ('codex/alpha', 1, ?)", (json.dumps(name),))
    write(tmp_path / "pairs.json", pairs)
    path = tmp_path / "manifest.json"
    write(
        path,
        {
            "pairs": "pairs.json",
            "original_db": "old.sqlite",
            "replay_db": "replay.sqlite",
            "replay_index": "replay",
            "tasks": tasks,
        },
    )
    return path


FAILURE = {"role": "original_failure", "action_id": 1}
REPLAY = {"role": "replay", "action_id": 1}
KEEP = {
    "lesson_id": "L1",
    "decision": "keep",
    "contribution": "repair",
    "reason": "Changed the decision",
    "evidence": [FAILURE, REPLAY],
}
DROP = {
    "lesson_id": "L2",
    "decision": "drop",
    "contribution": "none",
    "reason": "Insufficient evidence",
    "evidence": [],
}


def test_support_needs_kept_lesson_and_matched_pair(batch, tmp_path):
    output = tmp_path / "selected"
    support = KEEP | {"lesson_id": "L2", "decision": "support", "contribution": "verification", "supports": "L1"}
    model = model_for(
        ("submit_selection", {"decisions": [KEEP, support | {"supports": "L2"}]}),
        ("submit_selection", {"decisions": [KEEP, support | {"evidence": [REPLAY]}]}),
        ("submit_selection", {"decisions": [KEEP, support]}),
    )
    select_batch(batch, output, CONFIG, "alpha", model)
    trace = read_json(output / "alpha/trajectory.json")
    errors = [m["content"] for m in trace["messages"] if m["role"] == "tool"]
    assert "support requires a kept lesson" in errors[0]
    assert "matched original/replay" in errors[1]
    entry = read_json(output / "alpha/selection.json")["skills"][1]
    assert entry["supports"] == "L1" and entry["contribution"] == "verification"


def test_uncertain_without_keep(batch, tmp_path):
    output = tmp_path / "selected"
    uncertain = DROP | {"lesson_id": "L1", "decision": "uncertain"}
    select_batch(batch, output, CONFIG, "alpha", model_for(("submit_selection", {"decisions": [uncertain, DROP]})))
    assert [s["decision"] for s in read_json(output / "alpha/selection.json")["skills"]] == ["uncertain", "drop"]


def test_select(batch, tmp_path):
    selection = tmp_path / "selected"
    invalid = KEEP | {"evidence": [FAILURE, REPLAY | {"action_id": 99}]}
    selection_model = model_for(
        ("read_evidence", {"locations": [FAILURE, REPLAY]}),
        ("submit_selection", {"decisions": [invalid, DROP]}),
        ("submit_selection", {"decisions": [KEEP, DROP]}),
    )
    select_batch(batch, selection, CONFIG, "alpha", selection_model)
    trace = read_json(selection / "alpha/trajectory.json")
    observations = [message["content"] for message in trace["messages"] if message["role"] == "tool"]
    assert '"output": "old"' in observations[0] and '"output": "replay"' in observations[0]
    assert "Unknown action 99" in observations[1]
    assert trace["info"]["model_stats"]["api_calls"] == 3
    assert read_json(selection / "alpha/selection.json")["prompt_version"] == "1.2"
    select_batch(batch, selection, CONFIG, model_class=model_for(("submit_selection", {"decisions": [KEEP, DROP]})))
    assert not (selection / "gamma").exists()
    record = read_json(selection / "alpha/selection.json")
    assert record["skills"][0]["source_id"] == "original-run/alpha/L1"
    assert not Path(record["skill_dir"]).is_absolute()
    assert (selection / "alpha" / record["skill_dir"]).resolve() == (tmp_path / "alpha/v1").resolve()
    for paths in record["trajectories"].values():
        assert all(
            not Path(value).is_absolute() and (selection / "alpha" / value).is_file() for value in paths.values()
        )
    moved = tmp_path.with_name(tmp_path.name + "-moved")
    tmp_path.rename(moved)
    select_batch(moved / "manifest.json", moved / "selected", CONFIG, model_class=model_for())
    assert (moved / "selected/alpha" / record["skill_dir"] / "SKILL.md").is_file()


def test_step_limit_reports_calls_and_keeps_trace(batch, tmp_path):
    selection = tmp_path / "selected"
    model = model_for(("read_evidence", {"locations": [FAILURE, REPLAY]}))
    with pytest.raises(ValueError, match=r"LimitsExceeded after 1 calls .*step limit 1"):
        select_batch(batch, selection, CONFIG | {"step_limit": 1}, "alpha", model)
    assert (selection / "alpha/trajectory.json").exists()
    assert not (selection / "alpha/selection.json").exists()


def test_reading_tools_and_targeted_repair(batch, tmp_path):
    from minisweagent.synthesis.repair import repair_task

    manifest = read_json(batch)
    manifest["tasks"][0]["passed"] = False
    write(batch, manifest)
    skill = tmp_path / "alpha/v1/SKILL.md"
    original = skill.read_text()
    report = tmp_path / "original-report.json"
    write(report, {"task_summary": "Source report stays outside repair context"})
    source = read_json(skill.parent / "generation.json") | {
        "report_path": "../../original-report.json",
        "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
    }
    write(skill.parent / "generation.json", source)
    decisions = [
        {
            "entry_id": "E1",
            "decision": "revise",
            "reason": "Missing applicability condition",
            "evidence": [FAILURE, REPLAY],
            "replacement": "## One\n\n- **Trigger:** Relevant conditions differ.\n- **Action:** Inspect only when relevant.",
        },
        {"entry_id": "E2", "decision": "keep", "reason": "No evidence of a defect", "evidence": []},
    ]
    output = tmp_path / "repair"
    repair_task(
        batch,
        "alpha",
        output,
        CONFIG,
        model_for(
            ("read_steps", {"trajectory_id": "replay:codex/alpha", "action_ids": [1, 99]}),
            ("read_action_output", {"trajectory_id": "original_failure:codex/alpha", "action_id": 1}),
            ("read_action_output", {"trajectory_id": "replay:codex/alpha", "action_id": 1}),
            ("submit_repair", {"diagnosis": "Final failure cause remains unknown", "decisions": decisions}),
        ),
    )
    trace = read_json(output / "trajectory.json")
    payload = json.loads(trace["messages"][1]["content"])
    assert set(payload) == {
        "task_id",
        "reported_replay_passed",
        "skill",
        "entries",
        "revision_allowed",
        "trajectory_ids",
        "trajectories",
    }
    assert set(payload["trajectories"]) == {"original_failure", "original_success", "replay"}
    assert payload["skill"] == original
    observations = [message["content"] for message in trace["messages"] if message["role"] == "tool"]
    assert '"found": false' in observations[0]
    assert '"output": "old"' in observations[1] and '"output": "replay"' in observations[2]
    assert skill.read_text() == original
    assert (output / "SKILL.md").read_text().split("\n## Two")[1] == original.split("\n## Two")[1]
    assert read_json(output / "repair.json")["status"] == "awaiting_replay"
    assert read_json(output / "repair.json")["prompt_version"] == "1.1"
    lineage = read_json(output / "generation.json")
    assert lineage["source_namespace"] == f"{source['source_namespace']}/repair-{lineage['skill_sha256']}"
    assert not Path(lineage["report_path"]).is_absolute()
    assert (output / lineage["report_path"]).resolve() == report.resolve()
    repair = read_json(output / "repair.json")
    assert (output / repair["skill_path"]).resolve() == skill.resolve()
    assert lineage["report_sha256"] == source["report_sha256"]
    assert [entry["lesson_id"] for entry in lineage["skills"]] == ["L1", "L2"]
    manifest["tasks"][0].update(skill_dir="repair", passed=True)
    write(batch, manifest)
    select_batch(
        batch,
        tmp_path / "repaired-selection",
        CONFIG,
        "alpha",
        model_for(("submit_selection", {"decisions": [KEEP, DROP]})),
    )
    selected = read_json(tmp_path / "repaired-selection/alpha/selection.json")
    assert "Inspect only when relevant" in selected["skills"][0]["text"]
    manifest["tasks"][0]["passed"] = False
    manifest["tasks"][0]["skill_dir"] = "repair"
    write(batch, manifest)
    second = tmp_path / "second"
    repair_task(
        batch,
        "alpha",
        second,
        CONFIG,
        model_for(
            (
                "submit_repair",
                {
                    "diagnosis": "Candidate paused after failed retry",
                    "decisions": [item | {"decision": "keep", "replacement": None} for item in decisions],
                },
            )
        ),
    )
    assert read_json(second / "repair.json")["status"] == "discarded"
    assert not (second / "SKILL.md").exists()


def test_repair_reads_evaluation_and_explicit_replay_path(batch, tmp_path):
    from minisweagent.synthesis.repair import repair_task

    manifest = read_json(batch)
    manifest["tasks"][0].update(passed=False, replay="replay/mini/alpha.json")
    write(batch, manifest)
    replay = read_json(tmp_path / "replay/codex/alpha.json")
    replay.update(trajectory_id="mini/alpha", evaluation={"resolved": False}, evaluation_output={"line_count": 3})
    write(tmp_path / "replay/mini/alpha.json", replay)
    with sqlite3.connect(tmp_path / "replay.sqlite") as db:
        db.execute("CREATE TABLE evaluation_outputs (trajectory_id TEXT PRIMARY KEY, output_text TEXT)")
        db.execute("INSERT INTO evaluation_outputs VALUES ('mini/alpha', 'test command\nassertion failed\nFAILED\n')")
    output = tmp_path / "evaluated-repair"
    repair_task(
        batch,
        "alpha",
        output,
        CONFIG,
        model_for(
            ("read_evaluation_output", {"trajectory_id": "mini/alpha", "start_line": 2, "end_line": 3}),
            ("read_evaluation_output", {"trajectory_id": "replay:mini/alpha", "start_line": 2, "end_line": 3}),
            (
                "submit_repair",
                {
                    "diagnosis": "Read replay log lines 2-3; no supported text defect",
                    "decisions": [
                        {"entry_id": key, "decision": "keep", "reason": "No supported defect", "evidence": []}
                        for key in ["E1", "E2"]
                    ],
                },
            ),
        ),
    )
    trace = read_json(output / "trajectory.json")
    payload = json.loads(trace["messages"][1]["content"])
    assert payload["trajectories"]["replay"]["evaluation"] == {"resolved": False}
    error = trace["messages"][3]
    assert error["extra"]["returncode"] == 1
    assert "Unknown or ambiguous trajectory ID: mini/alpha" in error["content"]
    assert "original_success:mini/alpha" in error["content"] and "replay:mini/alpha" in error["content"]
    observation = json.loads(trace["messages"][5]["content"].split("<output>\n", 1)[1].removesuffix("</output>"))
    assert observation["lines"] == [{"line": 2, "text": "assertion failed"}, {"line": 3, "text": "FAILED"}]
    assert read_json(output / "repair.json")["status"] == "diagnosed"
    assert not (output / "SKILL.md").exists()


@pytest.mark.parametrize(
    ("new_failed", "missing", "expected"),
    [
        ([], False, "improved"),
        (["stable"], False, "regressed"),
        ([], True, "incomparable"),
        (["target"], False, "unchanged"),
    ],
)
def test_replay_progress(new_failed, missing, expected):
    from minisweagent.synthesis.replay_progress import compare_evaluations

    original = {
        "resolved": False,
        "tests_status": {
            "FAIL_TO_PASS": {"success": [], "failure": ["target"]},
            "PASS_TO_PASS": {"success": ["stable"], "failure": []},
        },
    }
    replay = {
        "resolved": False,
        "tests_status": {
            "FAIL_TO_PASS": {
                "success": [] if "target" in new_failed else ["target"],
                "failure": ["target"] if "target" in new_failed else [],
            },
            "PASS_TO_PASS": {
                "success": [] if missing or "stable" in new_failed else ["stable"],
                "failure": ["stable"] if "stable" in new_failed else [],
            },
        },
    }
    result = compare_evaluations(original, replay)
    assert result["status"] == expected
    assert result["eligible"] == (expected == "improved")


def test_both_failed_selection(batch, tmp_path):
    from minisweagent.synthesis.replay_progress import load_evaluation

    manifest = read_json(batch)
    manifest.update(
        mode="both-failed",
        tasks=[
            manifest["tasks"][0]
            | {
                "passed": False,
                "baseline_role": "failure_a",
                "baseline_report": "baseline-report.json",
                "replay_report": "replay-report.json",
            }
        ],
    )
    pairs = read_json(tmp_path / "pairs.json")[:1]
    pairs[0] = {"task_id": "alpha", "failure_a": pairs[0]["failure"], "failure_b": pairs[0]["success"]}
    write(tmp_path / "pairs.json", pairs)
    write(batch, manifest)
    original = {
        "resolved": False,
        "tests_status": {
            "FAIL_TO_PASS": {"success": [], "failure": ["target", "remaining"]},
            "PASS_TO_PASS": {"success": ["stable"], "failure": []},
        },
    }
    replay = {
        "resolved": False,
        "tests_status": {
            "FAIL_TO_PASS": {"success": ["target"], "failure": ["remaining"]},
            "PASS_TO_PASS": {"success": ["stable"], "failure": []},
        },
    }
    write(tmp_path / "baseline-report.json", {"alpha": original})
    write(tmp_path / "replay-report.json", {"alpha": replay})
    assert load_evaluation({}, tmp_path / "baseline-report.json", "alpha") == original
    keep = KEEP | {"evidence": [{"role": "failure_a", "action_id": 1}, REPLAY]}
    output = tmp_path / "negative-selection"
    select_batch(
        batch,
        output,
        CONFIG,
        model_class=model_for(
            ("read_evidence", {"locations": keep["evidence"]}), ("submit_selection", {"decisions": [keep, DROP]})
        ),
    )
    record = read_json(output / "alpha/selection.json")
    assert record["baseline_role"] == "failure_a"
    assert record["replay_progress"]["status"] == "improved"
    assert record["skills"][0]["decision"] == "keep"
    assert read_json(output / "batch.json")["task_ids"] == ["alpha"]


@pytest.fixture
def joint_batch(batch, tmp_path):
    manifest = read_json(batch)
    original = {
        "resolved": False,
        "tests_status": {
            "FAIL_TO_PASS": {"success": [], "failure": ["target"]},
            "PASS_TO_PASS": {"success": ["stable"], "failure": []},
        },
    }
    replay = original | {
        "resolved": True,
        "tests_status": {
            "FAIL_TO_PASS": {"success": ["target"], "failure": []},
            "PASS_TO_PASS": {"success": ["stable"], "failure": []},
        },
    }
    for family in ("mini", "codex"):
        path = tmp_path / "old" / family / "alpha.json"
        write(path, read_json(path) | {"evaluation": original})
        write(
            tmp_path / "replay" / family / "alpha.json",
            read_json(path) | {"evaluation": replay},
        )
    for database in ("old", "replay"):
        with sqlite3.connect(tmp_path / f"{database}.sqlite") as db:
            db.execute("INSERT INTO outputs VALUES ('mini/alpha', 1, ?)", (json.dumps(database + " mini"),))
    write(
        tmp_path / "pairs.json",
        [{"task_id": "alpha", "failure_a": "old/codex/alpha.json", "failure_b": "old/mini/alpha.json"}],
    )
    write(
        batch,
        manifest
        | {
            "mode": "both-failed",
            "tasks": [
                {
                    "task_id": "alpha",
                    "skill_dir": "alpha/v1",
                    "replays": [
                        {"baseline_role": "failure_a", "replay": "replay/codex/alpha.json"},
                        {"baseline_role": "failure_b", "replay": "replay/mini/alpha.json"},
                    ],
                }
            ],
        },
    )
    return batch


@pytest.mark.parametrize(("baseline", "family"), [("failure_a", "codex"), ("failure_b", "mini")])
def test_joint_selection_single_success(joint_batch, tmp_path, baseline, family):
    manifest = read_json(joint_batch)
    manifest["tasks"][0]["replays"] = [
        entry for entry in manifest["tasks"][0]["replays"] if entry["baseline_role"] == baseline
    ]
    write(joint_batch, manifest)
    role = "replay_" + baseline[-1]
    keep = KEEP | {"evidence": [{"role": baseline, "action_id": 1}, {"role": role, "action_id": 1}]}
    output = tmp_path / "joint-selection"
    select_batch(
        joint_batch,
        output,
        CONFIG,
        model_class=model_for(
            ("read_evidence", {"locations": keep["evidence"]}),
            ("submit_selection", {"decisions": [keep, DROP]}),
        ),
    )
    record = read_json(output / "alpha/selection.json")
    assert record["replay_baselines"] == {role: baseline}
    assert record["prompt_version"] == "both-failed-1.3"
    assert record["replay_progress"][role]["status"] == "passed"
    assert record["trajectories"][role]["db"] != record["trajectories"][baseline]["db"]
    trace = read_json(output / "alpha/trajectory.json")
    tool_output = next(message["content"] for message in trace["messages"] if message["role"] == "tool")
    assert '"output": "old' in tool_output and '"output": "replay' in tool_output
    assert read_json(output / "batch.json")["task_ids"] == ["alpha"]
    assert record["skills"][0]["source_id"] == "original-run/alpha/L1"
    assert (output / "alpha" / record["trajectories"][role]["index"]).resolve() == (
        tmp_path / "replay" / family / "alpha.json"
    ).resolve()


def test_joint_selection_matches_evidence_and_reads_both_replays(joint_batch, tmp_path):
    output = tmp_path / "joint-selection"
    cross_pair = KEEP | {"evidence": [{"role": "failure_a", "action_id": 1}, {"role": "replay_b", "action_id": 1}]}
    first = KEEP | {"evidence": [{"role": "failure_a", "action_id": 1}, {"role": "replay_a", "action_id": 1}]}
    second = KEEP | {
        "lesson_id": "L2",
        "evidence": [{"role": "failure_b", "action_id": 1}, {"role": "replay_b", "action_id": 1}],
    }
    select_batch(
        joint_batch,
        output,
        CONFIG,
        model_class=model_for(
            ("read_action_output", {"trajectory_id": "replay_a:codex/alpha", "action_id": 1}),
            ("read_action_output", {"trajectory_id": "replay_b:mini/alpha", "action_id": 1}),
            ("submit_selection", {"decisions": [cross_pair, DROP]}),
            ("submit_selection", {"decisions": [first, second]}),
        ),
    )
    record = read_json(output / "alpha/selection.json")
    assert record["replay_baselines"] == {"replay_a": "failure_a", "replay_b": "failure_b"}
    assert [entry["decision"] for entry in record["skills"]] == ["keep", "keep"]
    trace = read_json(output / "alpha/trajectory.json")
    observations = [message["content"] for message in trace["messages"] if message["role"] == "tool"]
    assert '"output": "replay"' in observations[0]
    assert '"output": "replay mini"' in observations[1]
    assert "matched original/replay" in observations[2]
    payload = json.loads(next(message["content"] for message in trace["messages"] if message["role"] == "user"))
    assert payload["trajectories"]["replay_a"]["evaluation"]["resolved"] is True
    assert "tests_status" not in payload["trajectories"]["failure_a"]["evaluation"]
    assert payload["replay_progress"]["replay_b"]["improved_tests"] == ["target"]
    assert trace["info"]["model_stats"]["api_calls"] == 4
    assert len(record["skills"]) == 2


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("empty", "one or two successful"),
        ("duplicate", "distinct failure_a/failure_b"),
        ("wrong-agent", "same agent"),
        ("not-passed", "not officially successful"),
    ],
)
def test_joint_selection_invalid_input_before_model(joint_batch, tmp_path, case, message):
    manifest = read_json(joint_batch)
    entries = manifest["tasks"][0]["replays"]
    if case == "empty":
        entries.clear()
    elif case == "duplicate":
        entries[1] = entries[0].copy()
    elif case == "wrong-agent":
        entries[0]["replay"] = "replay/mini/alpha.json"
    else:
        path = tmp_path / entries[0]["replay"]
        replay = read_json(path)
        replay["evaluation"]["resolved"] = False
        write(path, replay)
    write(joint_batch, manifest)
    with pytest.raises(ValueError, match=message):
        select_batch(joint_batch, tmp_path / "joint-selection", CONFIG, model_class=model_for())
    assert not (tmp_path / "joint-selection").exists()


def test_pro_report_progress_and_passed_override(tmp_path):
    from minisweagent.synthesis.replay_progress import compare_evaluations, load_evaluation

    original = {
        "resolved": False,
        "tests_status": {
            "FAIL_TO_PASS": {"success": [], "failure": ["target"], "missing": []},
            "PASS_TO_PASS": {"success": ["stable"], "failure": [], "missing": []},
        },
    }
    path = tmp_path / "report.json"
    write(
        path,
        {
            "tests": [
                {"name": "target", "status": "PASSED"},
                {"name": "stable", "status": "PASSED"},
                {"name": "extra", "status": "FAILED"},
            ]
        },
    )
    replay = load_evaluation({"evaluation": original}, path, "alpha")
    assert compare_evaluations(original, replay)["status"] == "improved"
    assert "extra" not in replay["tests_status"]["FAIL_TO_PASS"]["failure"]
    assert compare_evaluations({}, {"resolved": True})["status"] == "passed"
    assert compare_evaluations({}, {})["status"] == "incomparable"


@pytest.mark.parametrize(("workers", "expected_peak"), [(1, 1), (2, 2)])
def test_selection_workers_isolate_outputs_and_continue(batch, tmp_path, reset_global_stats, workers, expected_peak):
    from threading import Barrier, Lock

    barrier, lock = Barrier(2), Lock()
    active = peak = calls = 0

    class ConcurrentModel(DeterministicToolcallModel):
        def __init__(self, tools, **kwargs):
            super().__init__(
                outputs=[
                    make_toolcall_output(
                        None,
                        [],
                        [
                            {
                                "name": "submit_selection",
                                "arguments": {"decisions": [KEEP, DROP]},
                                "tool_call_id": "select",
                            }
                        ],
                    )
                ],
                **kwargs,
            )

        def query(self, messages, **kwargs):
            nonlocal active, peak, calls
            with lock:
                active += 1
                peak = max(peak, active)
                calls += 1
                ordinal = calls
            try:
                if workers == 2 and ordinal <= 2:
                    barrier.wait(timeout=5)
                return super().query(messages, **kwargs)
            finally:
                with lock:
                    active -= 1

    manifest = read_json(batch)
    manifest["tasks"].append({"task_id": "broken", "passed": True, "skill_dir": "missing"})
    write(batch, manifest)
    output = tmp_path / "parallel"
    with pytest.raises(ValueError, match="broken.*KeyError"):
        select_batch(batch, output, CONFIG, model_class=ConcurrentModel, workers=workers)
    assert peak == expected_peak
    assert read_json(output / "summary.json")["counts"] == {"completed": 2, "skipped": 0, "failed": 1}
    before = {}
    for task in ("alpha", "beta"):
        path = output / task / "selection.json"
        record = read_json(path)
        assert record["task_id"] == task
        assert record["skills"][0]["source_id"] == f"original-run/{task}/L1"
        before[task] = path.read_bytes()
    with pytest.raises(ValueError, match="broken"):
        select_batch(batch, output, CONFIG, model_class=ConcurrentModel, workers=workers)
    assert calls == 2
    assert read_json(output / "summary.json")["counts"] == {"completed": 0, "skipped": 2, "failed": 1}
    assert all((output / task / "selection.json").read_bytes() == body for task, body in before.items())


def test_duplicate_selection_tasks_rejected_before_start(batch, tmp_path):
    manifest = read_json(batch)
    manifest["tasks"].append(manifest["tasks"][0])
    write(batch, manifest)
    output = tmp_path / "duplicates"
    with pytest.raises(ValueError, match="Duplicate task ID"):
        select_batch(batch, output, CONFIG, workers=2)
    assert not output.exists()

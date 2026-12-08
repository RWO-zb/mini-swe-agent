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
KEEP = {"lesson_id": "L1", "decision": "keep", "reason": "Changed the decision", "evidence": [FAILURE, REPLAY]}
DROP = {"lesson_id": "L2", "decision": "drop", "reason": "Insufficient evidence", "evidence": []}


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
    assert read_json(selection / "alpha/selection.json")["prompt_version"] == "1.0"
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

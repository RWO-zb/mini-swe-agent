import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.exceptions import FormatError, Submitted
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from minisweagent.run.analyze_trajectories import run_pairs
from minisweagent.trajectory_analysis import AnalysisEnvironment, AnalysisModel, get_tools


@pytest.fixture
def data(tmp_path):
    db = tmp_path / "outputs.sqlite"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE outputs (trajectory_id TEXT, action_id INTEGER, output_json TEXT)")
        connection.executemany(
            "INSERT INTO outputs VALUES (?, ?, ?)",
            [
                ("success", 1, json.dumps("success output")),
                ("failure", 1, json.dumps("failure output")),
            ],
        )
    for label in ["success", "failure"]:
        (tmp_path / f"{label}.json").write_text(
            json.dumps(
                {
                    "trajectory_id": label,
                    "initial_input": [{"role": "user", "content": "Fix the issue"}],
                    "turns": [{"id": 1, "name": "inspect", "arguments": {"path": "code.py"}}],
                    "submission": "patch",
                }
            )
        )
    pairs = tmp_path / "pairs.json"
    pairs.write_text(
        json.dumps(
            [{"task_id": task, "success": "success.json", "failure": "failure.json"} for task in ["first", "second"]]
        )
    )
    return pairs, db


def test_read_outputs(data):
    env = AnalysisEnvironment(data[1])
    for trajectory in ["success", "failure"]:
        assert json.loads(
            env.execute(
                {
                    "name": "read_action_output",
                    "arguments": {"trajectory_id": trajectory, "action_id": 1},
                }
            )["output"]
        ) == {
            "trajectory_id": trajectory,
            "action_id": 1,
            "found": True,
            "output": f"{trajectory} output",
        }
    assert json.loads(
        env.execute(
            {
                "name": "read_action_output",
                "arguments": {"trajectory_id": "success", "action_id": 2},
            }
        )["output"]
    ) == {"trajectory_id": "success", "action_id": 2, "found": False}
    with sqlite3.connect(data[1]) as connection:
        assert connection.execute("SELECT COUNT(*) FROM outputs").fetchone() == (2,)


def test_evaluation_read_and_citation(data):
    from minisweagent.trajectory_analysis import EvidenceRef

    with sqlite3.connect(data[1]) as connection:
        connection.execute("CREATE TABLE evaluation_outputs (trajectory_id TEXT PRIMARY KEY, output_text TEXT)")
        connection.execute(
            "INSERT INTO evaluation_outputs VALUES (?, ?)", ("failure", "command\nTraceback\nTypeError\n")
        )
    env = AnalysisEnvironment(data[1])
    result = json.loads(
        env.execute(
            {
                "name": "read_evaluation_output",
                "arguments": {"trajectory_id": "failure", "start_line": 2, "end_line": 9},
            }
        )["output"]
    )
    assert result == {
        "trajectory_id": "failure",
        "found": True,
        "line_count": 3,
        "lines": [{"line": 2, "text": "Traceback"}, {"line": 3, "text": "TypeError"}],
    }
    assert (
        json.loads(
            env.execute(
                {
                    "name": "read_evaluation_output",
                    "arguments": {"trajectory_id": "absent"},
                }
            )["output"]
        )["found"]
        is False
    )
    assert (
        EvidenceRef.model_validate(
            {
                "trajectory_id": "failure",
                "source": "evaluation_output",
                "action_id": None,
                "note": "Observed constructor failure",
                "start_line": 2,
                "end_line": 3,
            }
        ).end_line
        == 3
    )


def test_evaluation_batch_with_custom_prompt(data, tmp_path, reset_global_stats):
    for label in ("success", "failure"):
        path = data[0].parent / f"{label}.json"
        body = json.loads(path.read_text())
        body["evaluation_output"] = {"line_count": 2}
        path.write_text(json.dumps(body))
    with sqlite3.connect(data[1]) as connection:
        connection.execute("CREATE TABLE evaluation_outputs (trajectory_id TEXT PRIMARY KEY, output_text TEXT)")
        connection.execute("INSERT INTO evaluation_outputs VALUES ('failure', 'test command\nTypeError\n')")
    settings = get_config_from_spec(builtin_config_dir / "trajectory_analysis.yaml")
    settings["agent"]["system_template"] = "Compare the supplied records."
    settings["model"] |= {
        "model_name": "deterministic",
        "outputs": [
            make_toolcall_output(
                "Read invalid range and another log",
                [],
                [
                    {
                        "name": "read_evaluation_output",
                        "arguments": {"trajectory_id": "failure", "start_line": 380, "end_line": 260},
                        "tool_call_id": "eval_bad_range",
                    },
                    {
                        "name": "read_evaluation_output",
                        "arguments": {"trajectory_id": "failure", "start_line": 1, "end_line": 1},
                        "tool_call_id": "eval_other_log",
                    },
                ],
            ),
            make_toolcall_output(
                "Read tests",
                [],
                [
                    {
                        "name": "read_evaluation_output",
                        "arguments": {"trajectory_id": "failure"},
                        "tool_call_id": "eval_1",
                    }
                ],
            ),
            make_toolcall_output(
                "Submit",
                [],
                [
                    {
                        "name": "submit_analysis",
                        "arguments": {
                            "task_summary": "Test failure checked",
                            "comparisons": [],
                            "lessons": [],
                            "limitations": [],
                        },
                        "tool_call_id": "submit_1",
                    }
                ],
            ),
        ],
    }
    output = tmp_path / "results"
    run_pairs(
        *data,
        output,
        settings,
        model_class=DeterministicToolcallModel,
    )
    assert json.loads((output / "first.analysis.json").read_text())["evaluation_included"] is True
    trajectory = json.loads((output / "first.traj.json").read_text())
    assert "read_evaluation_output" in trajectory["messages"][0]["content"]
    observations = {m["tool_call_id"]: json.loads(m["content"]) for m in trajectory["messages"] if m["role"] == "tool"}
    assert "Correct the line range" in observations["eval_bad_range"]["error"]
    assert observations["eval_bad_range"]["start_line"] == 380
    assert observations["eval_other_log"]["lines"] == [{"line": 1, "text": "test command"}]
    assert observations["eval_1"]["lines"][-1] == {"line": 2, "text": "TypeError"}
    assert settings["agent"]["system_template"] == "Compare the supplied records."


@pytest.mark.parametrize(("arguments", "position"), [('{"action_id": 1,}', 17), ('{"action_id":', 14)])
def test_invalid_tool_json_requests_correction(arguments, position):
    model = AnalysisModel(model_name="test")
    call = SimpleNamespace(id="read_1", function=SimpleNamespace(name="read_action_output", arguments=arguments))
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])
    with pytest.raises(FormatError) as error:
        model._parse_actions(response)
    assert isinstance(error.value.__cause__, json.JSONDecodeError)
    assert error.value.__cause__.colno == position
    message = error.value.messages[0]
    assert message["role"] == "user"
    assert "Retry with valid JSON" in message["content"]
    assert message["extra"]["interrupt_type"] == "FormatError"


def test_parse_tools_and_observations():
    model = AnalysisModel(model_name="test")
    call = SimpleNamespace(
        id="read_1",
        function=SimpleNamespace(
            name="read_action_output",
            arguments='{"trajectory_id": "success", "action_id": 1}',
        ),
    )
    actions = model._parse_actions(
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])
    )
    assert actions == [
        {
            "name": "read_action_output",
            "arguments": {"trajectory_id": "success", "action_id": 1},
            "tool_call_id": "read_1",
        }
    ]
    observation = model.format_observation_messages(
        {"extra": {"actions": actions}},
        [{"output": "evidence", "returncode": 0, "exception_info": ""}],
    )[0]
    assert observation["role"] == "tool" and observation["tool_call_id"] == "read_1"
    assert "evidence" in observation["content"]
    tools = {tool["function"]["name"]: tool["function"] for tool in get_tools()}
    assert set(tools) == {
        "read_steps",
        "read_action_output",
        "read_evaluation_output",
        "submit_analysis",
    }
    assert tools["read_steps"]["parameters"]["properties"]["action_ids"]["minItems"] == 1
    assert "lessons" in tools["submit_analysis"]["parameters"]["required"]
    assert tools["submit_analysis"]["parameters"]["properties"]["lessons"]["maxItems"] == 3
    assert AnalysisModel(model_name="test").config.max_lessons == 3


@pytest.mark.parametrize(
    ("step_limit", "cost_limit", "status"),
    [(50, 3, "Submitted"), (1, 3, "LimitsExceeded"), (50, 1, "LimitsExceeded")],
)
def test_batch(data, tmp_path, step_limit, cost_limit, status, reset_global_stats):
    settings = get_config_from_spec(builtin_config_dir / "trajectory_analysis.yaml")
    settings["agent"]["step_limit"] = step_limit
    settings["agent"]["cost_limit"] = cost_limit
    settings["max_lessons"] = 2
    settings["model"] |= {
        "model_name": "deterministic",
        "outputs": [
            make_toolcall_output(
                "Read evidence",
                [],
                [
                    {
                        "name": "read_action_output",
                        "arguments": {"trajectory_id": "success", "action_id": 1},
                        "tool_call_id": "read_1",
                    }
                ],
            ),
            make_toolcall_output(
                "Submit",
                [],
                [
                    {
                        "name": "submit_analysis",
                        "arguments": {
                            "task_summary": "A candidate analysis",
                            "comparisons": [],
                            "lessons": [],
                            "limitations": [],
                        },
                        "tool_call_id": "submit_1",
                    }
                ],
            ),
        ],
    }
    output = tmp_path / "results"
    output.mkdir()
    (output / "first.analysis.json").write_text("stale")
    if status == "Submitted":
        run_pairs(*data, output, settings, model_class=DeterministicToolcallModel)
    else:
        with pytest.raises(ValueError, match=status):
            run_pairs(*data, output, settings, model_class=DeterministicToolcallModel)
        assert json.loads((output / "summary.json").read_text())["counts"]["failed"] == 2
    for task in ["first", "second"]:
        trajectory = json.loads((output / f"{task}.traj.json").read_text())
        assert trajectory["info"]["exit_status"] == status
        assert trajectory["info"]["model_stats"]["api_calls"] == (2 if status == "Submitted" else 1)
        assert "success output" in trajectory["messages"][3]["content"]
        assert '"name": "inspect"' in trajectory["messages"][1]["content"]
        assert "Select at most 2" in trajectory["messages"][0]["content"]
        assert trajectory["info"]["config"]["environment"]["max_lessons"] == 2
        if status == "Submitted":
            report = json.loads((output / f"{task}.analysis.json").read_text())
            assert report["pair"] == {
                "task_id": task,
                "success_trajectory_id": "success",
                "failure_trajectory_id": "failure",
                "label_source": "human",
            }
            assert report["lessons"] == [] and report["schema_version"] == "2.0"
            assert report["analysis_spec_version"] == "1.7.3"
        else:
            assert not (output / f"{task}.analysis.json").exists()


def test_invalid_submission(data):
    result = AnalysisEnvironment(data[1]).execute(
        {"name": "submit_analysis", "arguments": {"task_summary": "Incomplete"}}
    )
    assert result["returncode"] == 1
    assert json.loads(result["output"])["accepted"] is False
    assert json.loads(result["output"])["details"][0]["loc"] == ["comparisons"]


@pytest.mark.parametrize(("max_lessons", "count"), [(3, 0), (3, 2), (3, 3), (3, 4), (1, 1), (1, 2)])
def test_lesson_limit(data, max_lessons, count):
    evidence = {"trajectory_id": "success", "source": "output", "action_id": 1, "note": "Observed output"}
    lesson = {
        "id": "L1",
        "title": "Preserve local axis state",
        "finding": "Each axis has local categories",
        "rationale": "Each subplot has its own categories",
        "comparison_ids": ["C1"],
        "boundaries": ["Unshared axes"],
    }
    arguments = {
        "task_summary": "Nominal axis limits",
        "comparisons": [
            {
                "id": f"C{i}",
                "stage": f"Finalization check {i}",
                "topic": "Which axis determines the limits?",
                "success_behavior": "Uses axis ticks",
                "failure_behavior": "Uses global categories",
                "interpretation": "May lose local context",
                "evidence_refs": [evidence],
                "uncertainties": ["Not reproduced"],
            }
            for i in range(5)
        ],
        "lessons": [lesson | {"id": f"L{i}"} for i in range(count)],
        "limitations": [],
    }
    schema = next(
        tool["function"]["parameters"]
        for tool in get_tools(max_lessons)
        if tool["function"]["name"] == "submit_analysis"
    )
    assert schema["properties"]["lessons"]["maxItems"] == max_lessons
    assert "maxItems" not in schema["properties"]["comparisons"]
    assert "scope" not in schema["$defs"]["Lesson"]["properties"]
    assert AnalysisModel(model_name="test", max_lessons=max_lessons).config.max_lessons == max_lessons
    env = AnalysisEnvironment(data[1], max_lessons=max_lessons)
    if count > max_lessons:
        with pytest.raises(ValueError, match=f"Expected at most {max_lessons} lessons"):
            env.execute({"name": "submit_analysis", "arguments": arguments})
    else:
        with pytest.raises(Submitted) as submitted:
            env.execute({"name": "submit_analysis", "arguments": arguments})
        assert json.loads(submitted.value.messages[0]["extra"]["submission"]) == arguments


def test_default_config():
    settings = get_config_from_spec(builtin_config_dir / "trajectory_analysis.yaml")
    assert settings["max_lessons"] == 3
    assert settings["analysis_spec_version"] == "1.7.3"
    prompt = settings["agent"]["system_template"]
    assert "## 2. Workflow and decision criteria" in prompt
    assert "Return fewer lessons when fewer qualify" in prompt
    assert "Do not require cross-task generality" not in prompt
    schema = next(
        tool["function"]["parameters"] for tool in get_tools() if tool["function"]["name"] == "submit_analysis"
    )
    assert "comparative findings" in schema["properties"]["lessons"]["description"]
    assert set(schema["$defs"]["Lesson"]["properties"]) == {
        "id",
        "title",
        "finding",
        "rationale",
        "comparison_ids",
        "boundaries",
    }
    assert "topic" in schema["$defs"]["Comparison"]["required"]


@pytest.mark.parametrize(
    ("trajectory_id", "action_ids"),
    [
        ("success", [15]),
        ("success", [42, 15, 42]),
        ("success", [42, 99, 15]),
        ("success", [99]),
        ("unknown", [15]),
    ],
)
def test_read_steps(tmp_path, trajectory_id, action_ids):
    steps = [
        {"id": 15, "command": "echo original", "metadata": {"note": "preserve"}},
        {"id": 42, "name": "inspect", "arguments": {"path": "code.py"}},
    ]
    db = tmp_path / "absent.sqlite"
    env = AnalysisEnvironment(db, trajectories=[{"trajectory_id": "success", "turns": steps}])
    output = env.execute(
        {
            "name": "read_steps",
            "arguments": {
                "trajectory_id": trajectory_id,
                "action_ids": action_ids,
            },
        }
    )
    expected = {step["id"]: step for step in steps} if trajectory_id == "success" else {}
    assert json.loads(output["output"]) == {
        "trajectory_id": trajectory_id,
        "results": [
            {
                "action_id": action_id,
                "found": action_id in expected,
                **({"step": expected[action_id]} if action_id in expected else {}),
            }
            for action_id in action_ids
        ],
    }
    assert output["returncode"] == 0 and output["exception_info"] == ""
    assert not db.exists()
    assert env.serialize()["info"]["config"]["environment"] == {"db": str(db), "max_lessons": 3}


def test_read_steps_validation_and_legacy_environment(tmp_path):
    env = AnalysisEnvironment(tmp_path / "absent.sqlite")
    assert json.loads(
        env.execute(
            {
                "name": "read_steps",
                "arguments": {
                    "trajectory_id": "unknown",
                    "action_ids": [1],
                },
            }
        )["output"]
    )["results"] == [{"action_id": 1, "found": False}]
    for arguments in [
        {"trajectory_id": "success", "action_ids": []},
        {"trajectory_id": "success", "action_ids": ["invalid"]},
        {"trajectory_id": "success"},
    ]:
        response = env.execute({"name": "read_steps", "arguments": arguments})
        assert response["returncode"] == 1 and response["exception_info"] == "ValidationError"
        assert "action_ids must be a non-empty list" in json.loads(response["output"])["error"]


@pytest.mark.parametrize(
    ("trajectories", "error"),
    [
        ([{"trajectory_id": "same", "turns": []}, {"trajectory_id": "same", "turns": []}], "Duplicate trajectory ID"),
        ([{"trajectory_id": "same", "turns": [{"id": 7}, {"id": 7}]}], "Duplicate action ID"),
    ],
)
def test_duplicate_step_indexes(tmp_path, trajectories, error):
    with pytest.raises(ValueError, match=error):
        AnalysisEnvironment(tmp_path / "absent.sqlite", trajectories=trajectories)


def test_reread_output_and_submit(data, tmp_path, reset_global_stats):
    settings = get_config_from_spec(builtin_config_dir / "trajectory_analysis.yaml")
    settings["agent"]["cost_limit"] = 10
    calls = [
        ("read_steps", {"trajectory_id": "success", "action_ids": [1]}, "steps_1"),
        ("read_action_output", {"trajectory_id": "success", "action_id": 1}, "output_1"),
        (
            "submit_analysis",
            {"task_summary": "Checked", "comparisons": [], "lessons": [], "limitations": []},
            "submit_1",
        ),
    ]
    settings["model"] |= {
        "model_name": "deterministic",
        "outputs": [
            make_toolcall_output("Analyze", [], [{"name": name, "arguments": arguments, "tool_call_id": call_id}])
            for name, arguments, call_id in calls
        ],
    }
    run_pairs(
        *data,
        tmp_path / "results",
        settings,
        model_class=DeterministicToolcallModel,
    )
    for task in ["first", "second"]:
        trajectory = json.loads((tmp_path / "results" / f"{task}.traj.json").read_text())
        messages = trajectory["messages"]
        initial = json.loads(messages[1]["content"].split("\n", 1)[1])
        for label in ["success", "failure"]:
            assert initial[label] == json.loads((data[0].parent / f"{label}.json").read_text())
        assert "read_steps" in messages[0]["content"]
        assert messages[3]["role"] == "tool" and messages[3]["tool_call_id"] == "steps_1"
        assert json.loads(messages[3]["content"])["results"][0]["step"] == initial["success"]["turns"][0]
        assert messages[5]["tool_call_id"] == "output_1"
        assert json.loads(messages[5]["content"])["output"] == "success output"
        assert trajectory["info"]["model_stats"]["api_calls"] == 3
        assert trajectory["info"]["exit_status"] == "Submitted"
        report = json.loads((tmp_path / "results" / f"{task}.analysis.json").read_text())
        assert report["task_summary"] == "Checked" and report["schema_version"] == "2.0"
        assert report["analysis_spec_version"] == "1.7.3"


def test_submission_repair_and_skip(data, tmp_path, reset_global_stats):
    lesson = {
        "id": "L1",
        "title": "Check serialization",
        "finding": "Array types preserve boundaries",
        "rationale": "Preserve semantics",
        "comparison_ids": ["C1"],
        "boundaries": "Only JSON fields",
    }
    comparison = {
        "id": "C1",
        "stage": "verification",
        "topic": "How are array boundaries preserved?",
        "success_behavior": "Checks array-valued output",
        "failure_behavior": "Accepts a string",
        "interpretation": "The output shapes differ",
        "evidence_refs": [{"trajectory_id": "success", "source": "output", "action_id": 1, "note": "Array output"}],
        "uncertainties": [],
    }
    invalid = {"task_summary": "Test", "comparisons": [comparison], "lessons": [lesson], "limitations": []}
    valid = invalid | {"lessons": [lesson | {"boundaries": ["Only JSON fields"]}]}
    settings = get_config_from_spec(builtin_config_dir / "trajectory_analysis.yaml")
    settings["agent"]["cost_limit"] = 10
    settings["model"] |= {
        "model_name": "deterministic",
        "outputs": [
            make_toolcall_output(
                "Submit", [], [{"name": "submit_analysis", "arguments": args, "tool_call_id": f"call{i}"}]
            )
            for i, args in enumerate([invalid, valid])
        ],
    }
    output = tmp_path / "results"
    run_pairs(
        *data,
        output,
        settings,
        model_class=DeterministicToolcallModel,
    )
    original = {path.name: path.read_bytes() for path in output.iterdir() if path.name != "summary.json"}
    for task in ["first", "second"]:
        trajectory = json.loads((output / f"{task}.traj.json").read_text())
        assert trajectory["info"]["exit_status"] == "Submitted"
        assert trajectory["info"]["model_stats"]["api_calls"] == 2
        assert trajectory["messages"][3]["tool_call_id"] == "call0"
        assert '"boundaries"' in trajectory["messages"][3]["content"]
        assert json.loads((output / f"{task}.analysis.json").read_text())["lessons"][0]["boundaries"] == [
            "Only JSON fields"
        ]
        saved = json.loads((output / f"{task}.analysis.json").read_text())
        assert saved["comparisons"] == [comparison]
        assert saved["lessons"] == valid["lessons"]
    settings["model"]["outputs"] = []
    run_pairs(
        *data,
        output,
        settings,
        model_class=DeterministicToolcallModel,
        skip_completed=True,
    )
    assert {path.name: path.read_bytes() for path in output.iterdir() if path.name != "summary.json"} == original
    assert json.loads((output / "summary.json").read_text())["counts"]["skipped"] == 2
    report = output / "first.analysis.json"
    contents = json.loads(report.read_text())
    for field, old_version in [("analysis_spec_version", "1.6"), ("schema_version", "1.1")]:
        report.write_text(json.dumps(contents | {field: old_version}))
        with pytest.raises(ValueError, match="does not match"):
            run_pairs(*data, output, settings, model_class=DeterministicToolcallModel, skip_completed=True)
    contents["pair"]["success_trajectory_id"] = "wrong"
    report.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="does not match"):
        run_pairs(
            *data,
            output,
            settings,
            model_class=DeterministicToolcallModel,
            skip_completed=True,
        )


@pytest.mark.parametrize(
    ("custom_prompt", "expected_system"), [(False, "## 1. Task, input materials"), (True, "Compare records.")]
)
def test_evaluation_batch_without_cards(data, tmp_path, reset_global_stats, custom_prompt, expected_system):
    for label in ["success", "failure"]:
        path = data[0].parent / f"{label}.json"
        body = json.loads(path.read_text())
        body["evaluation_output"] = {"line_count": 1}
        path.write_text(json.dumps(body))
    with sqlite3.connect(data[1]) as connection:
        connection.execute("CREATE TABLE evaluation_outputs (trajectory_id TEXT PRIMARY KEY, output_text TEXT)")
        connection.execute("INSERT INTO evaluation_outputs VALUES ('failure', 'TypeError\n')")
    settings = get_config_from_spec(builtin_config_dir / "trajectory_analysis.yaml")
    if custom_prompt:
        settings["agent"]["system_template"] = "Compare records."
    settings["model"] |= {
        "model_name": "deterministic",
        "outputs": [
            make_toolcall_output(
                "Read tests",
                [],
                [
                    {
                        "name": "read_evaluation_output",
                        "arguments": {"trajectory_id": "failure"},
                        "tool_call_id": "eval",
                    }
                ],
            ),
            make_toolcall_output(
                "Submit",
                [],
                [
                    {
                        "name": "submit_analysis",
                        "tool_call_id": "submit",
                        "arguments": {"task_summary": "Checked", "comparisons": [], "lessons": [], "limitations": []},
                    }
                ],
            ),
        ],
    }
    output = tmp_path / "results"
    run_pairs(
        *data,
        output,
        settings,
        model_class=DeterministicToolcallModel,
    )
    for task in ["first", "second"]:
        trajectory = json.loads((output / f"{task}.traj.json").read_text())
        assert trajectory["info"]["exit_status"] == "Submitted"
        assert expected_system in trajectory["messages"][0]["content"]
        assert "task_knowledge" not in trajectory["messages"][0]["content"]
        assert "gold_patch" not in trajectory["messages"][0]["content"]
        initial = json.loads(trajectory["messages"][1]["content"].split("\n", 1)[1])
        assert "task_knowledge" not in initial
        assert "evaluation" not in initial["failure"]
        assert initial["failure"]["evaluation_output"] == {"line_count": 1}
        assert "TypeError" in trajectory["messages"][3]["content"]
        report = json.loads((output / f"{task}.analysis.json").read_text())
        assert "task_knowledge_source" not in report and report["evaluation_included"] is True
    settings["model"]["outputs"] = []
    run_pairs(
        *data,
        output,
        settings,
        model_class=DeterministicToolcallModel,
        skip_completed=True,
    )


def test_both_failed_extraction(data, tmp_path, reset_global_stats):
    from minisweagent.trajectory_analysis import get_tools

    pairs, db = data
    pairs.write_text(json.dumps([{"task_id": "first", "failure_a": "success.json", "failure_b": "failure.json"}]))
    for name in ("success", "failure"):
        path = pairs.parent / f"{name}.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"evaluation_output": {"line_count": 0}}))
    comparison = {
        "id": "C1",
        "stage": "verification",
        "topic": "How was contradictory output handled?",
        "failure_a_behavior": "Ignored the result",
        "failure_b_behavior": "Repeated the assumption",
        "interpretation": "Both retained an unsupported assumption",
        "evidence_refs": [],
        "uncertainties": [],
    }
    submission = {
        "task_summary": "Avoid ignoring contradictory evidence",
        "comparisons": [comparison],
        "lessons": [],
        "limitations": [],
    }
    settings = get_config_from_spec(builtin_config_dir / "trajectory_analysis_both_failed.yaml")
    settings["model"] |= {
        "model_name": "deterministic",
        "outputs": [
            make_toolcall_output(
                "Submit", [], [{"name": "submit_analysis", "arguments": submission, "tool_call_id": "submit"}]
            )
        ],
    }
    output = tmp_path / "negative"
    run_pairs(pairs, db, output, settings, mode="both-failed", model_class=DeterministicToolcallModel)
    report = json.loads((output / "first.analysis.json").read_text())
    assert report["schema_version"] == "2.1" and report["mode"] == "both-failed"
    assert report["comparisons"] == [comparison]
    schema = get_tools(mode="both-failed")[-1]["function"]["parameters"]
    assert "failure_a_behavior" in schema["$defs"]["BothFailedComparison"]["required"]
    settings["model"]["outputs"] = []
    run_pairs(
        pairs, db, output, settings, mode="both-failed", model_class=DeterministicToolcallModel, skip_completed=True
    )


def test_read_steps_corrects_scalar_argument():
    env = AnalysisEnvironment(
        Path("unused.sqlite"), trajectories=[{"trajectory_id": "failed", "turns": [{"id": 17, "command": "inspect"}]}]
    )
    response = env.execute({"name": "read_steps", "arguments": {"trajectory_id": "failed", "action_ids": 17}})
    assert response["returncode"] == 1
    corrected = env.execute({"name": "read_steps", "arguments": {"trajectory_id": "failed", "action_ids": [17]}})
    assert json.loads(corrected["output"])["results"][0]["step"]["command"] == "inspect"


@pytest.mark.parametrize(("workers", "expected_peak"), [(1, 1), (2, 2)])
def test_task_workers_isolate_runs_and_continue(data, tmp_path, reset_global_stats, workers, expected_peak):
    from threading import Barrier, Lock

    barrier, lock = Barrier(2), Lock()
    active = peak = calls = 0

    class ConcurrentModel(DeterministicToolcallModel):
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

    entries = json.loads(data[0].read_text())
    entries += [entries[0] | {"task_id": "third"}, entries[0] | {"task_id": "broken", "success": "missing.json"}]
    data[0].write_text(json.dumps(entries))
    settings = get_config_from_spec(builtin_config_dir / "trajectory_analysis.yaml")
    settings["model"] |= {
        "model_name": "deterministic",
        "outputs": [
            make_toolcall_output(
                "Submit",
                [],
                [
                    {
                        "name": "submit_analysis",
                        "tool_call_id": "submit",
                        "arguments": {"task_summary": "Checked", "comparisons": [], "lessons": [], "limitations": []},
                    }
                ],
            )
        ],
    }
    output = tmp_path / "parallel"
    with pytest.raises(ValueError, match="broken.*FileNotFoundError"):
        run_pairs(*data, output, settings, model_class=ConcurrentModel, workers=workers)
    assert peak == expected_peak
    summary = json.loads((output / "summary.json").read_text())
    assert summary["counts"] == {"completed": 3, "skipped": 0, "failed": 1}
    assert [item["task_id"] for item in summary["tasks"]] == [entry["task_id"] for entry in entries]
    before = {}
    for task in ("first", "second", "third"):
        path = output / f"{task}.analysis.json"
        assert json.loads(path.read_text())["pair"]["task_id"] == task
        assert json.loads((output / f"{task}.traj.json").read_text())["info"]["model_stats"]["api_calls"] == 1
        before[task] = path.read_bytes()
    with pytest.raises(ValueError, match="broken"):
        run_pairs(*data, output, settings, model_class=ConcurrentModel, workers=workers, skip_completed=True)
    assert calls == 3
    assert json.loads((output / "summary.json").read_text())["counts"] == {"completed": 0, "skipped": 3, "failed": 1}
    assert all((output / f"{task}.analysis.json").read_bytes() == body for task, body in before.items())


def test_duplicate_pairs_rejected_before_start(data, tmp_path):
    entries = json.loads(data[0].read_text())
    data[0].write_text(json.dumps([entries[0], entries[0]]))
    output = tmp_path / "duplicate"
    with pytest.raises(ValueError, match="Duplicate task ID"):
        run_pairs(*data, output, {}, workers=2)
    assert not output.exists()

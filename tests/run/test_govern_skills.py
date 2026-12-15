import json
import sqlite3
from functools import partial
from pathlib import Path

import pytest

from minisweagent.governance.files import read_json
from minisweagent.governance.generalization import GeneralizationEnvironment, MergePlan, generalize_batch
from minisweagent.governance.retrieval import BehaviorIndex
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output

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
def selected(tmp_path):
    directory = tmp_path / "selected"
    write(directory / "batch.json", {"task_ids": ["alpha", "beta"]})
    for task in ("alpha", "beta"):
        (tmp_path / "skills" / task / "v1").mkdir(parents=True)
        write(
            directory / task / "selection.json",
            {
                "task_id": task,
                "skill_dir": f"../../skills/{task}/v1",
                "skill_sha256": "a" * 64,
                "trajectories": {},
                "skills": [
                    {
                        "source_id": f"{task}/v1/L1",
                        "lesson_id": "L1",
                        "text": "Inspect relevant state",
                        "decision": "keep",
                        "reason": "Observed relevant diagnostic",
                        "evidence": [{"role": "replay", "action_id": 1}],
                    }
                ],
            },
        )
    return directory


def generalization_model(sources, skill, reject=False, reject_again=False):
    reviews = iter(
        [
            {"verdict": "revise", "issues": [{"source_ids": sources, "reason": "Different conditions"}]},
            (
                {"verdict": "revise", "issues": [{"source_ids": [sources[0]], "reason": "Unsupported action"}]}
                if reject_again
                else {"verdict": "approved", "issues": []}
            ),
        ]
        if reject
        else [{"verdict": "approved", "issues": []}]
    )

    def factory(tools, **kwargs):
        name = tools[0]["function"]["name"]
        if name == "submit_plan":
            payload = {
                "groups": [
                    {
                        "source_ids": sources,
                        "relation": "equivalent",
                        "reason": "Same decision",
                        "required_conditions": ["State affects behavior"],
                    }
                ]
            }
        elif name == "submit_generalization_review":
            payload = next(reviews)
        else:
            payload = {"skills": [skill], "omitted": []}
            if reject:
                payload["skills"] = [skill | {"source_ids": [key]} for key in sources]
                # The first generation still follows the merged plan.
                if not getattr(factory, "generated", False):
                    payload["skills"] = [skill]
                factory.generated = True
        return model_for((name, payload))(tools=tools, **kwargs)

    return factory


def test_rejected_merge_splits_sources(selected, tmp_path):
    sources = ["alpha/v1/L1", "beta/v1/L1"]
    skill = {
        "title": "Inspect",
        "trigger": "State change",
        "action": "Read state",
        "source_ids": sources,
        "boundaries": ["Retain source conditions"],
        "merge_reason": "Equivalent",
    }
    output = tmp_path / "general"
    generalize_batch(selected, output, CONFIG, generalization_model(sources, skill, reject=True))
    record = read_json(output / "generalization.json")
    assert record["status"] == "text_approved"
    assert [item["source_ids"] for item in record["skills"]] == [[sources[0]], [sources[1]]]
    assert len(record["reviews"]) == 2
    assert "**Boundaries:** Retain source conditions" in (output / "SKILL.md").read_text()


@pytest.mark.parametrize("limit", [None, "omitted", 120_000])
def test_generalization_optional_input_limit(selected, tmp_path, limit):
    source = selected / "alpha/selection.json"
    value = read_json(source)
    value["skills"][0]["text"] = "Inspect state and verify behavior. " * 5_000
    write(source, value)
    config = CONFIG | {"max_input_chars": limit}
    if limit == "omitted":
        del config["max_input_chars"]
    sources = ["alpha/v1/L1", "beta/v1/L1"]
    skill = {"title": "Inspect", "trigger": "State change", "action": "Read state", "source_ids": sources}
    output = tmp_path / "large-generalization"
    model = generalization_model(sources, skill)
    if limit == 120_000:
        with pytest.raises(ValueError, match="exceeds max_input_chars"):
            generalize_batch(selected, output, config, model)
        assert not (output / "plan-trajectory.json").exists()
        assert not (output / "SKILL.md").exists()
    else:
        generalize_batch(selected, output, config, model)
        assert read_json(output / "generalization.json")["status"] == "text_approved"
        assert (output / "SKILL.md").is_file()


def test_plan_rejects_duplicate_sources():
    environment = GeneralizationEnvironment({"a", "b"}, MergePlan)
    with pytest.raises(ValueError, match="exactly once"):
        environment.handle(
            "submit_plan",
            {
                "groups": [
                    {
                        "source_ids": ["a", "a", "b"],
                        "relation": "equivalent",
                        "reason": "Duplicate",
                        "required_conditions": [],
                    },
                ]
            },
        )


def test_second_review_rejection_does_not_publish(selected, tmp_path):
    sources = ["alpha/v1/L1", "beta/v1/L1"]
    skill = {"title": "Inspect", "trigger": "State change", "action": "Read state", "source_ids": sources}
    output = tmp_path / "general"
    with pytest.raises(ValueError, match="review rejected"):
        generalize_batch(selected, output, CONFIG, generalization_model(sources, skill, reject=True, reject_again=True))
    assert read_json(output / "generalization.json")["status"] == "review_rejected"
    assert not (output / "SKILL.md").exists()


def test_support_stays_with_its_task_and_out_of_groups(selected, tmp_path):
    path = selected / "alpha/selection.json"
    data = read_json(path)
    core = data["skills"][0]
    core["contribution"] = "repair"
    support = core | {
        "source_id": "alpha/v1/L2",
        "lesson_id": "L2",
        "decision": "support",
        "supports": "L1",
        "contribution": "verification",
        "text": "Read through the consumer",
    }
    uncertain = core | {"source_id": "alpha/v1/L3", "lesson_id": "L3", "decision": "uncertain"}
    data["skills"] = [support, uncertain, core]
    write(path, data)
    sources = ["alpha/v1/L1", "beta/v1/L1"]
    skill = {"title": "Inspect", "trigger": "State change", "action": "Read state", "source_ids": sources}
    output = tmp_path / "generalized"
    generalize_batch(selected, output, CONFIG, generalization_model(sources, skill))
    record = read_json(output / "generalization.json")
    assert set(record["sources"]) == set(sources)
    assert record["sources"][sources[0]]["supporting_entries"] == [support]
    assert record["sources"][sources[1]]["supporting_entries"] == []
    assert record["skills"][0]["source_ids"] == sources


def test_generalization_complete_and_empty(selected, tmp_path):
    sources = ["alpha/v1/L1", "beta/v1/L1"]
    skill = {"title": "Inspect", "trigger": "State change", "action": "Read state", "source_ids": sources}
    output = tmp_path / "general"
    generalize_batch(selected, output, CONFIG, generalization_model(sources, skill))
    record = read_json(output / "generalization.json")
    assert record["status"] == "text_approved" and set(record["sources"]) == set(sources)
    assert record["prompt_versions"] == {"plan": "1.1", "generalization": "1.2", "review": "1.2"}
    assert (output / "SKILL.md").is_file()
    assert all(
        not Path(source["skill_dir"]).is_absolute() and (output / source["skill_dir"]).is_dir()
        for source in record["sources"].values()
    )
    assert all(not Path(path).is_absolute() and (output / path).is_file() for path in record["selections"])

    for task in ("alpha", "beta"):
        path = selected / task / "selection.json"
        value = read_json(path)
        value["skills"][0]["decision"] = "drop"
        write(path, value)
    generalize_batch(selected, tmp_path / "empty", CONFIG, model_for())
    assert read_json(tmp_path / "empty/generalization.json")["status"] == "empty"
    assert not (tmp_path / "empty/SKILL.md").exists()
    moved = tmp_path.with_name(tmp_path.name + "-moved")
    tmp_path.rename(moved)
    for source in record["sources"].values():
        assert (moved / "general" / source["skill_dir"]).is_dir()
    from minisweagent.governance.sources import load_sources

    for path in record["selections"]:
        selection_path = moved / "general" / path
        value = read_json(selection_path)
        value["skills"][0]["decision"] = "keep"
        write(selection_path, value)
    loaded, _ = load_sources(moved / "selected")
    assert all(Path(source["skill_dir"]).is_relative_to(moved) for source in loaded.values())


def test_missing_and_duplicate_sources(selected, tmp_path):
    path = selected / "beta/selection.json"
    value = read_json(path)
    value["skills"][0]["source_id"] = "alpha/v1/L1"
    write(path, value)
    with pytest.raises(ValueError, match="Duplicate source"):
        generalize_batch(selected, tmp_path / "duplicate", CONFIG, model_for())
    path.unlink()
    with pytest.raises(ValueError, match="Missing selection.*beta"):
        generalize_batch(selected, tmp_path / "missing", CONFIG, model_for())


@pytest.fixture
def replay_batch(tmp_path):
    import hashlib

    candidate = tmp_path / "candidate"
    body = b"---\nname: inspect-state\n---\n\n## Inspect state\n\nRead state under source conditions.\n"
    candidate.mkdir()
    (candidate / "SKILL.md").write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    write(
        candidate / "generalization.json",
        {
            "status": "text_approved",
            "skill_sha256": digest,
            "skills": [{"title": "Inspect", "source_ids": ["alpha/L1", "beta/L1"]}],
            "sources": {f"{task}/L1": {"task_id": task, "text": "Inspect state"} for task in ("alpha", "beta")},
        },
    )
    tasks = []
    database = tmp_path / "outputs.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE outputs (trajectory_id TEXT, action_id INTEGER, output_json TEXT)")
        for task in ("alpha", "beta"):
            write(
                tmp_path / f"{task}.json",
                {
                    "trajectory_id": task,
                    "turns": [{"id": 1, "command": "inspect"}],
                    "submission": "patch",
                },
            )
            db.execute("INSERT INTO outputs VALUES (?, 1, ?)", (task, json.dumps({"state": "observed"})))
            tasks.append(
                {
                    "task_id": task,
                    "passed": True,
                    "index": f"{task}.json",
                    "db": "outputs.sqlite",
                    "skill_sha256": digest,
                }
            )
    manifest = tmp_path / "replays.json"
    write(manifest, {"skill_sha256": digest, "tasks": tasks})
    return candidate, manifest


ACCEPT = {
    "verdict": "accept",
    "adoption": "observed",
    "reason": "Relevant diagnostic observed",
    "action_ids": [1],
    "defects": [],
}


def test_replay_validation_reads_outputs_and_publishes_exact_candidate(replay_batch, tmp_path):
    from minisweagent.governance.validation import validate_batch

    candidate, manifest = replay_batch
    output = tmp_path / "validation"
    validate_batch(
        candidate,
        manifest,
        output,
        1.0,
        CONFIG,
        model_for(
            ("read_steps", {"action_ids": [1]}),
            ("read_action_output", {"action_id": 1}),
            ("submit_validation", ACCEPT),
        ),
    )
    result = read_json(output / "validation.json")
    assert result["status"] == "accepted" and result["pass_rate"] == 1 and result["total"] == 2
    assert set(result["assessments"]) == {"alpha", "beta"}
    assert not Path(result["candidate"]).is_absolute() and not Path(result["manifest"]).is_absolute()
    assert (output / result["candidate"]).resolve() == candidate.resolve()
    assert (output / result["manifest"]).resolve() == manifest.resolve()

    assert (output / "final/SKILL.md").read_bytes() == (candidate / "SKILL.md").read_bytes()
    trace = read_json(output / "alpha.trajectory.json")
    assert any("observed" in str(message["content"]) for message in trace["messages"] if message["role"] == "tool")
    with pytest.raises(FileExistsError):
        validate_batch(candidate, manifest, output, 1.0, CONFIG, model_for())


@pytest.mark.parametrize(
    ("kind", "status"),
    [
        ("below_threshold", "rejected"),
        ("defect", "rejected"),
        ("unclear", "inconclusive"),
        ("missing_task", "incomplete"),
        ("error", "incomplete"),
        ("missing_index", "incomplete"),
        ("missing_db", "incomplete"),
        ("missing_label", "incomplete"),
    ],
)
def test_validation_blocks_publication(replay_batch, tmp_path, kind, status):
    from minisweagent.governance.validation import validate_batch

    candidate, manifest = replay_batch
    data = read_json(manifest)
    verdict = ACCEPT
    if kind == "below_threshold":
        data["tasks"][0]["passed"] = False
    elif kind == "defect":
        verdict = ACCEPT | {
            "verdict": "reject",
            "defects": [
                {"skill_id": "S1", "reason": "Lost source condition", "action_ids": [1]},
            ],
        }
    elif kind == "unclear":
        verdict = ACCEPT | {"verdict": "insufficient_evidence", "adoption": "unclear", "action_ids": []}
    elif kind == "missing_task":
        data["tasks"].pop()
    elif kind == "error":
        data["tasks"][0].update(status="error", passed=None, error="Runner failed")
    elif kind == "missing_label":
        data["tasks"][0]["passed"] = None
    else:
        data["tasks"][0]["index" if kind == "missing_index" else "db"] = "absent"
    write(manifest, data)
    output = tmp_path / "validation"
    validate_batch(candidate, manifest, output, 1.0, CONFIG, model_for(("submit_validation", verdict)))
    result = read_json(output / "validation.json")
    assert result["status"] == status and not (output / "final/SKILL.md").exists()
    if status == "incomplete":
        assert not list(output.glob("*.trajectory.json"))


@pytest.mark.parametrize(
    "kind",
    [
        "candidate_hash",
        "manifest_hash",
        "task_hash",
        "duplicate_task",
        "extra_task",
        "bad_label",
        "bad_threshold",
        "bad_evidence",
    ],
)
def test_invalid_validation_inputs_never_publish(replay_batch, tmp_path, kind):
    from minisweagent.governance.validation import validate_batch

    candidate, manifest = replay_batch
    data = read_json(manifest)
    threshold = 1.0
    if kind == "candidate_hash":
        (candidate / "SKILL.md").write_text("Changed after review")
    elif kind == "manifest_hash":
        data["skill_sha256"] = "b" * 64
    elif kind == "task_hash":
        data["tasks"][0]["skill_sha256"] = "b" * 64
    elif kind == "duplicate_task":
        data["tasks"].append(data["tasks"][0])
    elif kind == "extra_task":
        data["tasks"][0]["task_id"] = "unexpected"
    elif kind == "bad_label":
        data["tasks"][0]["passed"] = "false"
    elif kind == "bad_threshold":
        threshold = float("nan")
    write(manifest, data)
    output = tmp_path / "validation"
    with pytest.raises(ValueError):
        validate_batch(
            candidate,
            manifest,
            output,
            threshold,
            CONFIG | {"step_limit": 1},
            model_for(("submit_validation", ACCEPT | {"action_ids": [99]})),
        )
    assert not (output / "final/SKILL.md").exists()


def test_governance_cli_requires_threshold():
    from typer.testing import CliRunner

    from minisweagent.run.govern_skills import app

    result = CliRunner().invoke(app, ["validate"])
    assert result.exit_code != 0
    assert "threshold" in CliRunner().invoke(app, ["validate", "--help"]).output


def behavior_library(tmp_path: Path) -> Path:
    path = tmp_path / "library.jsonl"
    rows = [
        dict(task_id=task, agent=agent, behavior_id="B1", context=context, mechanism="marker", strategy="recompute")
        for task, agent, context in [
            ("other", "mini", "state invalidation"),
            ("other", "codex", "state invalidation"),
            ("another", "mini", "state"),
            ("alpha", "mini", "state invalidation"),
        ]
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    return path


def test_group_retrieval(tmp_path):
    path = behavior_library(tmp_path)
    index = BehaviorIndex(path, top_k=2)
    source = {"task_id": "alpha", "text": "## marker\n- **Trigger:** unrelated\n- **Action:** unknown"}
    assert index.search([source]) == []
    source["supporting_entries"] = [{"text": "state invalidation"}]
    assert [b["task_id"] for b in index.search([source])] == ["other", "another"]
    assert [b["behavior_id"] for b in BehaviorIndex(path).search([source])] == ["C0001", "C0003", "C0002"]


def test_match_provenance_and_retry(selected, tmp_path):
    other = tmp_path / "other"
    write(selected / "batch.json", {"task_ids": ["alpha"]})
    write(other / "batch.json", {"task_ids": ["beta"]})
    (selected / "beta").rename(other / "beta")
    ids = ["alpha/v1/L1", "beta/v1/L1"]
    matches = [
        {"behavior_id": "C0001", "relation": "support", "reason": "Shared constraint"},
        {"behavior_id": "C0002", "relation": "support", "reason": "Same decision"},
        {"behavior_id": "C0003", "relation": "boundary", "reason": "Different timing"},
    ]
    skill = dict(
        title="Inspect", trigger="State changed", action="Read state", source_ids=ids, behavior_matches=matches
    )
    config = CONFIG | {"behavior_library": str(behavior_library(tmp_path)), "top_k": 4}
    output = tmp_path / "retrieved"
    generalize_batch([selected, other], output, config, generalization_model(ids, skill, reject=True))
    record = read_json(output / "generalization.json")
    assert record["status"] == "text_approved"
    first, second = record["retrieved_behaviors"]
    assert first["source_ids"] == [ids[0]] and second["source_ids"] == [ids[1]]
    assert first["support_task_count"] == second["support_task_count"] == 1
    assert first["behavior_matches"] == matches
    assert {c["task_id"] for c in first["candidates"]} == {"other", "another"}
    assert {c["task_id"] for c in second["candidates"]} == {"other", "another", "alpha"}
    assert "behavior_matches" not in record["skills"][0]
    assert "C0001" not in (output / "SKILL.md").read_text()
    assert "C0001" not in (output / "plan-trajectory.json").read_text()
    for name in ["trajectory", "review-trajectory-1", "fallback-trajectory", "review-trajectory-2"]:
        assert "C0001" in read_json(output / f"{name}.json")["messages"][1]["content"]


def test_wrong_group_and_duplicate_matches():
    group = {"source_ids": ["one"], "candidates": [{"behavior_id": "C0001"}]}
    env = GeneralizationEnvironment({"one"}, retrieved=[group])
    skill = dict(title="Inspect", trigger="State changed", action="Read state", source_ids=["one"])
    match = {"behavior_id": "C0001", "relation": "support", "reason": "Same cause"}
    for matches in [[match, match], [match | {"behavior_id": "C0002"}]]:
        with pytest.raises(ValueError, match="candidate ID"):
            env.handle("submit_generalization", {"skills": [skill | {"behavior_matches": matches}], "omitted": []})

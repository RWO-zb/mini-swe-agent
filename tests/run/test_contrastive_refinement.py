import json

import pytest

from minisweagent.governance.refinement import pipeline as p
from minisweagent.governance.refinement.schema import Comparison, Review, Revision, Skill

BODY = """---
name: repair
description: Repair guidance.
---

## Check ownership

- **Trigger:** A resource crosses contexts.
- **Action:** Compare resource owners before cleanup.
"""


@pytest.mark.parametrize("reject", [True, False])
def test_pipeline_evidence_review_and_no_evaluation(tmp_path, monkeypatch, reject):
    before, after = tmp_path / "before", tmp_path / "after"
    for folder in (before, after):
        folder.mkdir()
        (folder / "task.json").write_text(
            json.dumps(
                {
                    "initial_input": [{"role": "user", "content": "Fix resource cleanup"}],
                    "turns": [{"id": 1, "command": "inspect", "output": "owner mismatch"}],
                    "submission": "patch",
                    "evaluation": "PRIVATE_OFFICIAL_LABEL",
                }
            )
        )
    (after / "SKILL.md").write_text(BODY)
    calls = []

    def run(payload, prompt, tools, environment, schema, config, trace, model_class):
        calls.append(schema)
        assert "PRIVATE_OFFICIAL_LABEL" not in json.dumps(payload)
        if schema is Comparison:
            assert "output" not in payload["before"]["turns"][0]
            assert (
                "owner mismatch"
                in environment.handle("read_action_output", {"side": "after", "action_id": 1})["output"]
            )
            return Comparison(
                findings=[
                    {
                        "skill_id": "S01",
                        "usage": "applied",
                        "impact": "limited",
                        "issue": "action",
                        "before_actions": [1],
                        "after_actions": [1],
                        "observation": "Mismatch",
                        "mechanism": "Ownership",
                        "improvement": "Inspect owners explicitly",
                    }
                ]
            )
        if schema is Revision:
            return Revision(
                skill_id="S01",
                decision="rewrite_action",
                evidence_ids=["task:1"],
                reason="Clarify decision",
                title="Check ownership",
                trigger="A resource crosses contexts.",
                action="Inspect owners and compare identities.",
            )
        assert (
            "owner mismatch"
            in environment.handle("read_action_output", {"evidence_id": "task:1", "side": "after", "action_id": 1})[
                "output"
            ]
        )
        return Review(
            rejected=[{"skill_id": "S01", "reason": "Unsupported detail", "evidence_ids": ["task:1"]}] if reject else []
        )

    monkeypatch.setattr(p, "run_refinement", run)
    out = tmp_path / "out"
    p.refine_batch(before, after, out, {"model": {}})
    assert calls == [Comparison, Revision, Review]
    state = json.loads((out / "refinement.json").read_text())
    assert state["changed"] == ([] if reject else ["S01"])
    assert ("Inspect owners" in (out / "SKILL.md").read_text()) != reject
    state["status"] = "comparing"
    (out / "refinement.json").write_text(json.dumps(state))
    calls.clear()
    p.refine_batch(before, after, out, {"model": {}})
    assert calls == [Revision, Review]


def test_invalid_action_reference():
    env = p.Environment(
        "submit_comparison",
        Comparison,
        {"before": {"turns": []}, "after": {"turns": []}},
        {"S01": Skill(title="Title", trigger="Condition", action="Procedure")},
    )
    with pytest.raises(ValueError, match="Unknown action"):
        env.handle(
            "submit_comparison",
            {
                "findings": [
                    {
                        "skill_id": "S01",
                        "usage": "missed",
                        "impact": "uncertain",
                        "issue": "trigger",
                        "before_actions": [9],
                        "after_actions": [],
                        "observation": "Missing",
                        "mechanism": "Ownership",
                        "improvement": "Clarify",
                    }
                ]
            },
        )

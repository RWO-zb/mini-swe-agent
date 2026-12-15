"""Independent paired-trajectory refinement; no evaluation files are consumed."""

import json
import re
from pathlib import Path

import yaml

from minisweagent.governance.agent import (
    RefinementEnvironment,
    SynthesisModel,
    refinement_tool,
    run_refinement,
)
from minisweagent.governance.files import read_json, render, write_json
from minisweagent.governance.refinement.prompts import COMPARISON_PROMPT, REFINEMENT_PROMPT, REVIEW_PROMPT
from minisweagent.governance.refinement.schema import Comparison, Review, Revision, Skill


def read_skills(path: Path) -> tuple[dict, dict[str, Skill]]:
    _, header, body = path.read_text().split("---", 2)
    skills = {}
    for number, entry in enumerate(re.split(r"(?m)^## ", body)[1:], 1):
        title, text = entry.split("\n", 1)
        fields = dict(re.findall(r"(?m)^- \*\*(Trigger|Action|Boundaries):\*\* (.+)$", text))
        skills[f"S{number:02d}"] = Skill(
            title=title,
            trigger=fields["Trigger"],
            action=fields["Action"],
            boundaries=[fields["Boundaries"]] if fields.get("Boundaries") else [],
        )
    if not skills:
        raise ValueError("SKILL.md contains no entries")
    return yaml.safe_load(header), skills


class Environment(RefinementEnvironment):
    def __init__(self, submit_name, schema, traces, skills, evidence=None, changed=None):
        self.submit_name, self.schema = submit_name, schema
        self.traces, self.skills = traces, skills
        self.evidence = evidence or {}
        self.changed = changed

    def handle(self, name: str, arguments: dict) -> dict:
        if name == "read_action_output":
            trace = self.traces
            if self.evidence:
                trace = trace[self.evidence[arguments["evidence_id"]]["task_id"]]
            action = next((a for a in trace[arguments["side"]]["turns"] if a["id"] == arguments["action_id"]), None)
            if action is None:
                raise ValueError("Unknown action ID")
            return {"output": json.dumps(action, ensure_ascii=False), "returncode": 0, "exception_info": ""}
        if name != self.submit_name:
            raise ValueError(f"Unknown tool: {name}")
        result = self.schema.model_validate(arguments)
        if isinstance(result, Comparison):
            for finding in result.findings:
                if finding.skill_id not in self.skills:
                    raise ValueError("Unknown skill ID")
                if not finding.before_actions and not finding.after_actions:
                    raise ValueError("Finding requires action evidence")
                for side in ("before", "after"):
                    if set(getattr(finding, side + "_actions")) - {a["id"] for a in self.traces[side]["turns"]}:
                        raise ValueError("Unknown action ID")
        else:
            entries = result.rejected if isinstance(result, Review) else [result]
            for entry in entries:
                if entry.skill_id not in self.skills or (
                    self.changed is not None and entry.skill_id not in self.changed
                ):
                    raise ValueError("Unknown or unchanged skill ID")
                if set(entry.evidence_ids) - self.evidence.keys():
                    raise ValueError("Unknown evidence ID")
                if any(self.evidence[e]["skill_id"] != entry.skill_id for e in entry.evidence_ids):
                    raise ValueError("Evidence belongs to another skill")
                if isinstance(entry, Revision) and entry.decision != "keep" and not entry.evidence_ids:
                    raise ValueError("Revision requires evidence")
        return self.submit(result)


def output_tool(review=False):
    properties = {"side": {"type": "string", "enum": ["before", "after"]}, "action_id": {"type": "integer"}}
    if review:
        properties["evidence_id"] = {"type": "string"}
    return {
        "type": "function",
        "function": {
            "name": "read_action_output",
            "description": "Read a recorded action and its output.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


def index(trace):
    return {
        "initial_input": trace["initial_input"],
        "turns": [{k: v for k, v in a.items() if k != "output"} for a in trace["turns"]],
        "submission": trace["submission"],
    }


def refine_batch(before: Path, after: Path, output: Path, config: dict, model_class=SynthesisModel):
    names = sorted({p.name for p in before.glob("*.json")} & {p.name for p in after.glob("*.json")})
    if not names:
        raise ValueError("No paired trajectory files")
    header, skills = read_skills(after / "SKILL.md")
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("comparisons", "revisions", "trajectories"):
        (output / folder).mkdir(exist_ok=True)
    traces, evidence, revisions = {}, {}, {}
    state = {
        "status": "comparing",
        "before_dir": str(before.resolve()),
        "after_dir": str(after.resolve()),
        "tasks": [Path(n).stem for n in names],
        "prompt_version": "1.0",
    }
    previous = output / "refinement.json"
    if previous.exists():
        saved = read_json(previous)
        if any(saved[key] != state[key] for key in ("before_dir", "after_dir", "tasks")):
            raise ValueError("Resume inputs differ from the existing run")
        if saved["status"] == "completed":
            return
    write_json(output / "refinement.json", state)
    original = {k: v.model_dump() for k, v in skills.items()}

    def run(payload, prompt, name, schema, env, trace, review=False, tools=()):
        options = config | ({"model": config["model"] | config.get("review_model", {})} if review else {})
        return run_refinement(
            payload,
            prompt,
            [*tools, refinement_tool(name, "Submit structured result.", schema)],
            env,
            schema,
            options,
            output / "trajectories" / trace,
            model_class=model_class,
        )

    for name in names:
        task = Path(name).stem
        pair = traces[task] = {
            side: {k: value[k] for k in ("initial_input", "turns", "submission")}
            for side, value in (("before", read_json(before / name)), ("after", read_json(after / name)))
        }
        comparison_path = output / "comparisons" / name
        if comparison_path.exists():
            result = Comparison.model_validate(read_json(comparison_path))
        else:
            result = run(
                {"skills": original, **{side: index(trace) for side, trace in pair.items()}},
                COMPARISON_PROMPT,
                "submit_comparison",
                Comparison,
                Environment("submit_comparison", Comparison, pair, skills),
                task + "-comparison.json",
                tools=[output_tool()],
            )
            write_json(output / "comparisons" / name, result.model_dump())
        for number, finding in enumerate(result.findings, 1):
            evidence[f"{task}:{number}"] = {"task_id": task, **finding.model_dump()}

    candidates = dict(skills)
    for sid, skill in skills.items():
        findings = {key: value for key, value in evidence.items() if value["skill_id"] == sid}
        if not any(f["issue"] != "none" for f in findings.values()):
            continue
        revision = run(
            {"skill_id": sid, "original": skill.model_dump(), "findings": findings},
            REFINEMENT_PROMPT,
            "submit_refinement",
            Revision,
            Environment("submit_refinement", Revision, {}, {sid: skill}, findings),
            sid + "-revision.json",
        )
        value = Skill(**{k: getattr(revision, k) for k in Skill.model_fields})
        allowed = {
            "keep": set(),
            "rewrite_trigger": {"trigger"},
            "rewrite_action": {"action"},
            "rewrite_boundaries": {"boundaries"},
            "rewrite": set(Skill.model_fields),
        }[revision.decision]
        if any(getattr(value, k) != getattr(skill, k) for k in Skill.model_fields if k not in allowed):
            raise ValueError("Revision changed fields outside its decision")
        candidates[sid] = value
        revisions[sid] = revision.model_dump()
        write_json(output / "revisions" / (sid + ".json"), revision.model_dump())

    changed = {sid for sid in skills if candidates[sid] != skills[sid]}
    review = Review(rejected=[])
    if changed:
        state["status"] = "reviewing"
        write_json(output / "refinement.json", state)
        review = run(
            {
                "original": original,
                "candidate": {k: v.model_dump() for k, v in candidates.items()},
                "revisions": revisions,
                "evidence": evidence,
            },
            REVIEW_PROMPT,
            "submit_review",
            Review,
            Environment("submit_review", Review, traces, skills, evidence, changed),
            "review.json",
            review=True,
            tools=[output_tool(review=True)],
        )
    for rejection in review.rejected:
        candidates[rejection.skill_id] = skills[rejection.skill_id]
    write_json(output / "review.json", review.model_dump())
    (output / "SKILL.md").write_text(render(header["name"], header["description"], list(candidates.values())))
    state.update(
        status="completed",
        evidence=evidence,
        revisions=revisions,
        reverted=[r.skill_id for r in review.rejected],
        changed=[sid for sid in skills if candidates[sid] != skills[sid]],
    )
    write_json(output / "refinement.json", state)

import hashlib
import json
from datetime import datetime, timezone
from os.path import relpath
from pathlib import Path
from uuid import uuid4

import yaml

from minisweagent.synthesis.agent import PROMPT_VERSION, REVIEW_PROMPT_VERSION, SynthesisModel, extract, review
from minisweagent.synthesis.schema import KeepLesson, Report, SkillEntry


def reject_secrets(value: dict) -> None:
    for key, child in value.items():
        if key.lower() in {"api_key", "token", "password", "authorization", "headers", "extra_headers"}:
            raise ValueError("Configure credentials through environment variables")
        if isinstance(child, dict):
            reject_secrets(child)


def render(name: str, description: str, skills: list[SkillEntry]) -> str:
    header = yaml.safe_dump({"name": name, "description": description}, sort_keys=False, allow_unicode=True)
    entries = [f"## {entry.title}\n\n- **Trigger:** {entry.trigger}\n- **Action:** {entry.action}" for entry in skills]
    entries = [
        text
        + (
            "\n- **Boundaries:** " + " ".join(getattr(entry, "boundaries", []))
            if getattr(entry, "boundaries", [])
            else ""
        )
        for text, entry in zip(entries, skills, strict=True)
    ]
    return "---\n" + header + "---\n\n" + "\n\n".join(entries) + "\n"


def settings_sha256(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def generate(
    path: Path, output_root: Path, config: dict, model_class=SynthesisModel, *, skip_completed: bool = False
) -> Path:
    reject_secrets(config)
    if not path.is_file():
        raise ValueError("Input must be one analysis.json file")
    data = path.read_bytes()
    report = Report.model_validate_json(data)
    source = report.payload()
    payload = source
    output = output_root / report.pair.task_id
    if output.exists():
        if skip_completed:
            record = json.loads((output / "generation.json").read_text())
            matches = (
                record.get("task_id") == report.pair.task_id
                and record.get("report_sha256") == hashlib.sha256(data).hexdigest()
                and record.get("settings_sha256") == settings_sha256(config)
                and record.get("prompt_version") == PROMPT_VERSION
                and record.get("review_prompt_version") == REVIEW_PROMPT_VERSION
            )
            status = record.get("status")
            skill_path = output / "SKILL.md"
            if matches and (
                status == "generated"
                and skill_path.is_file()
                and hashlib.sha256(skill_path.read_bytes()).hexdigest() == record.get("skill_sha256")
                or status == "no_replay_skill"
                and not record.get("skills")
                and not skill_path.exists()
            ):
                return output
        raise FileExistsError(
            f"Existing result is incomplete or does not match; choose a new output directory: {output}"
        )
    output.mkdir(parents=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex
    review_config = config | {"model": config["model"] | (config.get("review_model") or {})}
    record = {
        "task_id": report.pair.task_id,
        "mode": report.mode,
        "run_id": run_id,
        "source_namespace": f"{run_id}/{report.pair.task_id}",
        "settings_sha256": settings_sha256(config),
        "report_path": relpath(path.resolve(), output.resolve()),
        "report_sha256": hashlib.sha256(data).hexdigest(),
        "task_summary": report.task_summary,
        "model": config["model"]["model_name"],
        "prompt_version": PROMPT_VERSION,
        "review_model": review_config["model"]["model_name"],
        "review_prompt_version": REVIEW_PROMPT_VERSION,
        "skills": [],
        "reviews": [],
    }
    record_path = output / "generation.json"

    def save(status: str) -> None:
        record_path.write_text(json.dumps(record | {"status": status}, ensure_ascii=False, indent=2) + "\n")

    if not report.lessons:
        record["decisions"] = []
        save("no_replay_skill")
        return output

    for attempt in range(1, 3):
        suffix = "" if attempt == 1 else "-2"
        stage = "generation"
        try:
            result = extract(payload, config, output / f"trajectory{suffix}.json", model_class)
            by_lesson = {entry.lesson_id: entry for entry in result.decisions}
            ordered = [by_lesson[lesson.id] for lesson in report.lessons]
            decisions = [entry.model_dump() for entry in ordered]
            skills = [
                SkillEntry.model_validate(entry.model_dump(exclude={"decision"}))
                for entry in ordered
                if isinstance(entry, KeepLesson)
            ]
            markdown = render(result.name, result.description, skills) if skills else None
            record.update(name=result.name, description=result.description, decisions=decisions)
            stage = "review"
            candidate = {"decisions": decisions, "replay_markdown": markdown}
            verdict = review(
                {"report": source, **candidate},
                review_config,
                output / f"review-trajectory{suffix}.json",
                model_class,
            )
        except Exception as error:
            record["error"] = {"stage": stage, "attempt": attempt, "type": type(error).__name__}
            save(f"{stage}_failed")
            if isinstance(error, ValueError):
                raise
            raise ValueError(f"Skill {stage} failed ({type(error).__name__}); see {output.resolve()}") from error

        record["reviews"].append(verdict.model_dump() | {"attempt": attempt})
        if verdict.verdict == "approved":
            if markdown is None:
                save("no_replay_skill")
                return output
            record["skills"] = [entry.model_dump() for entry in skills]
            record["skill_sha256"] = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
            temporary = output / "SKILL.md.tmp"
            temporary.write_text(markdown)
            save("generated")
            temporary.replace(output / "SKILL.md")
            return output

        save("review_rejected")
        payload = source | {"previous_candidate": candidate, "review_feedback": verdict.model_dump()}

    raise ValueError(f"Skill review rejected both candidates; see {output.resolve()}")

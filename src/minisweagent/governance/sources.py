from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

from minisweagent.governance.files import read_json
from minisweagent.governance.schema import TaskId, Text


class SelectedEntry(BaseModel):
    source_id: Text
    lesson_id: Text
    text: Text
    decision: Literal["keep", "drop"]
    reason: Text
    evidence: list[dict]


class Selection(BaseModel):
    task_id: TaskId
    skill_dir: Text
    skill_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    trajectories: dict
    skills: list[SelectedEntry]


def load_sources(directory: Path) -> tuple[dict, list[Path]]:
    task_ids = read_json(directory / "batch.json")["task_ids"]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Duplicate task IDs in selection batch")
    sources, paths, seen = {}, [], set()
    for task_id in task_ids:
        # Validate before using a task identifier as a directory name.
        TypeAdapter(TaskId).validate_python(task_id)
        path = directory / task_id / "selection.json"
        if not path.is_file():
            raise ValueError(f"Missing selection results: {task_id}")
        selection = Selection.model_validate(read_json(path))
        if selection.task_id != task_id:
            raise ValueError(f"Selection task mismatch: {task_id}")
        paths.append(path)
        for entry in selection.skills:
            if entry.source_id in seen:
                raise ValueError(f"Duplicate source ID: {entry.source_id}")
            seen.add(entry.source_id)
            if entry.decision == "keep":
                if not entry.evidence:
                    raise ValueError(f"Missing selection evidence: {entry.source_id}")
                sources[entry.source_id] = entry.model_dump() | {
                    "task_id": task_id,
                    "skill_dir": str((path.parent / selection.skill_dir).resolve()),
                    "skill_sha256": selection.skill_sha256,
                }
    return sources, paths

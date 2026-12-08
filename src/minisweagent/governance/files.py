import json
from pathlib import Path

import yaml


def reject_secrets(value: dict) -> None:
    for key, child in value.items():
        if key.lower() in {"api_key", "token", "password", "authorization", "headers", "extra_headers"}:
            raise ValueError("Configure credentials through environment variables")
        if isinstance(child, dict):
            reject_secrets(child)


def render(name: str, description: str, skills: list) -> str:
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


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)

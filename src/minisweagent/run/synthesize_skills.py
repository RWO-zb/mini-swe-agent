"""Generate reviewed skills from one report or a directory of reports."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from os.path import relpath
from pathlib import Path

import typer
import yaml

from minisweagent.synthesis.pipeline import generate, reject_secrets
from minisweagent.synthesis.schema import Report
from minisweagent.utils.serialize import recursive_merge

app = typer.Typer()
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "skill_synthesis.yaml"


@app.command()
def main(
    input_path: Path | None = typer.Option(None, "--input", exists=True, dir_okay=False),
    input_dir: Path | None = typer.Option(None, "--input-dir", exists=True, file_okay=False),
    task: str | None = typer.Option(None, "--task"),
    skip_completed: bool = typer.Option(False, "--skip-completed"),
    workers: int = typer.Option(1, "--workers", min=1, help="Number of tasks to generate concurrently."),
    config: Path | None = typer.Option(None, "--config", exists=True, dir_okay=False),
    model: str | None = typer.Option(None, "--model"),
    output_dir: Path = typer.Option(Path("../results/deepseek-v4.1-flash-1017/skill-synthesis"), "--output-dir"),
) -> None:
    settings = recursive_merge(
        yaml.safe_load(DEFAULT_CONFIG.read_text()), yaml.safe_load(config.read_text()) if config else {}
    )
    if model:
        settings["model"]["model_name"] = model
    try:
        if (input_path is None) == (input_dir is None):
            raise ValueError("Specify exactly one of --input and --input-dir")
        failed = run_reports(
            [input_path] if input_path else sorted(input_dir.glob("*.analysis.json")),
            output_dir,
            settings,
            task=task,
            skip_completed=skip_completed,
            workers=workers,
        )
    except (ValueError, OSError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(str(output_dir.resolve()))
    if failed:
        raise typer.Exit(1)


def run_reports(
    paths: list[Path],
    output: Path,
    config: dict,
    *,
    task: str | None = None,
    skip_completed: bool = False,
    model_class=None,
    workers: int = 1,
) -> bool:
    reject_secrets(config)
    reports = {}
    for path in paths:
        report = Report.model_validate_json(path.read_bytes())
        report.payload()
        if report.pair.task_id in reports:
            raise ValueError(f"Duplicate task ID: {report.pair.task_id}")
        reports[report.pair.task_id] = path
    if task is not None:
        if task not in reports:
            raise ValueError(f"Task not found: {task}")
        reports = {task: reports[task]}
    if not reports:
        raise ValueError("No analysis reports found")
    output.mkdir(parents=True, exist_ok=True)

    def run_task(task_id, path):
        directory = output / task_id
        existed = directory.exists()
        item = {
            "task_id": task_id,
            "input": relpath(path.resolve(), output.resolve()),
            "output": relpath(directory.resolve(), output.resolve()),
        }
        try:
            generate(
                path,
                output,
                deepcopy(config),
                **({"model_class": model_class} if model_class else {}),
                skip_completed=skip_completed,
            )
            item.update(
                status="skipped" if existed else "completed",
                result_status=json.loads((directory / "generation.json").read_text())["status"],
            )
        except Exception as error:
            item.update(status="failed", error=f"{type(error).__name__}: {error}")
        return item

    items = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(run_task, task_id, path) for task_id, path in reports.items()]
        for future in as_completed(pending):
            item = future.result()
            items[item["task_id"]] = item
            summary = {"tasks": [items[key] for key in reports if key in items]}
            summary["counts"] = {
                status: sum(entry["status"] == status for entry in summary["tasks"])
                for status in ("completed", "skipped", "failed")
            }
            temporary = output / "summary.json.tmp"
            temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
            temporary.replace(output / "summary.json")
            typer.echo(f"{item['task_id']}: {item['status']}" + (f" ({item['error']})" if "error" in item else ""))
    typer.echo("; ".join(f"{status}={count}" for status, count in summary["counts"].items()))
    return bool(summary["counts"]["failed"])


if __name__ == "__main__":
    app()

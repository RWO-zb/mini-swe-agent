"""Compare human-labeled trajectory pairs and extract evidence-backed case lessons."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from enum import Enum
from pathlib import Path

import typer

from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.models import get_model_name
from minisweagent.trajectory_analysis import AnalysisEnvironment, AnalysisModel, analysis_schema

app = typer.Typer()


class AnalysisMode(str, Enum):
    contrastive = "contrastive"
    both_failed = "both-failed"


@app.command()
def main(
    pairs: Path = typer.Option(..., "--pairs"),
    db: Path = typer.Option(..., "--db"),
    model: str | None = typer.Option(None, "--model"),
    output_dir: Path = typer.Option(Path("../results/deepseek-v4.1-flash-1017/experience-extraction"), "--output-dir"),
    skip_completed: bool = typer.Option(False, "--skip-completed", help="Skip matching, valid existing reports."),
    config: Path | None = typer.Option(None, "--config"),
    mode: AnalysisMode = typer.Option(AnalysisMode.contrastive, "--mode"),
    workers: int = typer.Option(1, "--workers", min=1, help="Number of tasks to analyze concurrently."),
) -> None:
    filename = (
        "trajectory_analysis_both_failed.yaml" if mode == AnalysisMode.both_failed else "trajectory_analysis.yaml"
    )
    settings = get_config_from_spec(config or builtin_config_dir / filename)
    run_pairs(
        pairs,
        db,
        output_dir,
        settings,
        model,
        skip_completed=skip_completed,
        mode=mode.value,
        workers=workers,
    )


def run_pairs(
    pairs: Path,
    db: Path,
    output_dir: Path,
    settings: dict,
    model: str | None = None,
    *,
    model_class=AnalysisModel,
    skip_completed: bool = False,
    mode: str = "contrastive",
    workers: int = 1,
) -> None:
    entries = json.loads(pairs.read_text())
    ids = [pair["task_id"] for pair in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task ID in pairs")
    output_dir.mkdir(parents=True, exist_ok=True)
    items = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(
                run_pair,
                pair,
                pairs,
                db,
                output_dir,
                deepcopy(settings),
                model,
                model_class=model_class,
                skip_completed=skip_completed,
                mode=mode,
            ): pair["task_id"]
            for pair in entries
        }
        for future in as_completed(pending):
            task_id = pending[future]
            try:
                item = {"task_id": task_id, "status": future.result()}
            except Exception as error:
                item = {"task_id": task_id, "status": "failed", "error": f"{type(error).__name__}: {error}"}
            items[task_id] = item
            summary = {"tasks": [items[key] for key in ids if key in items]}
            summary["counts"] = {
                status: sum(row["status"] == status for row in summary["tasks"])
                for status in ("completed", "skipped", "failed")
            }
            temporary = output_dir / "summary.json.tmp"
            temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
            temporary.replace(output_dir / "summary.json")
            typer.echo(f"{task_id}: {item['status']}" + (f" ({item['error']})" if "error" in item else ""))
    failures = [item for item in items.values() if item["status"] == "failed"]
    if failures:
        raise ValueError("; ".join(f"{item['task_id']}: {item['error']}" for item in failures))


def run_pair(
    pair: dict,
    pairs: Path,
    db: Path,
    output_dir: Path,
    settings: dict,
    model: str | None = None,
    *,
    model_class=AnalysisModel,
    skip_completed: bool = False,
    mode: str = "contrastive",
) -> str:
    roles = ("failure_a", "failure_b") if mode == "both-failed" else ("success", "failure")
    schema_version = "2.1" if mode == "both-failed" else "2.0"
    trajectories = {role: json.loads((pairs.parent / pair[role]).read_text()) for role in roles}
    evaluation_included = any("evaluation_output" in trace for trace in trajectories.values())
    expected_pair = {
        "task_id": pair["task_id"],
        **{f"{role}_trajectory_id": trace["trajectory_id"] for role, trace in trajectories.items()},
        "label_source": "human",
    }
    report_path = output_dir / f"{pair['task_id']}.analysis.json"
    if skip_completed and report_path.exists():
        report = json.loads(report_path.read_text())
        analysis_schema(mode).model_validate(report)
        if (
            report.get("pair") != expected_pair
            or report.get("schema_version") != schema_version
            or report.get("mode", "contrastive") != mode
            or report.get("analysis_spec_version") != settings["analysis_spec_version"]
            or len(report["lessons"]) > settings["max_lessons"]
            or report.get("evaluation_included", False) != evaluation_included
        ):
            raise ValueError(f"Existing report does not match this run: {report_path}")
        return "skipped"
    report_path.unlink(missing_ok=True)
    agent_settings = settings["agent"] | {"output_path": output_dir / f"{pair['task_id']}.traj.json"}
    if evaluation_included and "read_evaluation_output" not in agent_settings["system_template"]:
        agent_settings["system_template"] += (
            "\nPost-submission evaluation output is available through read_evaluation_output. "
            "Use read_evaluation_output with trajectory_id and optional start_line/end_line "
            "(inclusive, starting at 1) to read test failures before explaining final outcomes. "
            "For Pro, only failure details are stored; empty output does not establish success. "
            "Accept task labels from the pair. Cite "
            "source=evaluation_output with start_line/end_line for retrieved logs, action_id=null."
        )
    agent = DefaultAgent(
        model_class(
            **(
                settings.get("model", {})
                | {
                    "model_name": get_model_name(model, settings.get("model")),
                    "max_lessons": settings["max_lessons"],
                    "analysis_mode": mode,
                }
            )
        ),
        AnalysisEnvironment(
            db,
            max_lessons=settings["max_lessons"],
            trajectories=list(trajectories.values()),
            mode=mode,
        ),
        **agent_settings,
    )
    result = agent.run(
        json.dumps(
            {
                "task_id": pair["task_id"],
                "label_source": "human",
                **trajectories,
            }
        ),
    )
    if result["exit_status"] == "Submitted":
        report_path.write_text(
            json.dumps(
                {
                    "schema_version": schema_version,
                    "mode": mode,
                    "analysis_spec_version": settings["analysis_spec_version"],
                    "evaluation_included": evaluation_included,
                    "pair": expected_pair,
                    **json.loads(result["submission"]),
                },
                indent=2,
            )
        )
    if result["exit_status"] != "Submitted":
        raise ValueError(f"Analysis ended with {result['exit_status']}; see {agent_settings['output_path']}")
    return "completed"


if __name__ == "__main__":
    app()

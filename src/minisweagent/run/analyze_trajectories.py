"""Compare human-labeled trajectory pairs and extract evidence-backed case lessons."""

import json
from pathlib import Path

import typer

from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.models import get_model_name
from minisweagent.trajectory_analysis import Analysis, AnalysisEnvironment, AnalysisModel

app = typer.Typer()


@app.command()
def main(
    pairs: Path = typer.Option(..., "--pairs"),
    db: Path = typer.Option(..., "--db"),
    model: str | None = typer.Option(None, "--model"),
    output_dir: Path = typer.Option(Path("../results/experience-extraction"), "--output-dir"),
    skip_completed: bool = typer.Option(False, "--skip-completed", help="Skip matching, valid existing reports."),
    config: Path = typer.Option(builtin_config_dir / "trajectory_analysis.yaml", "--config"),
) -> None:
    settings = get_config_from_spec(config)
    run_pairs(
        pairs,
        db,
        output_dir,
        settings,
        model,
        skip_completed=skip_completed,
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
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for pair in json.loads(pairs.read_text()):
        success = json.loads((pairs.parent / pair["success"]).read_text())
        failure = json.loads((pairs.parent / pair["failure"]).read_text())
        evaluation_included = "evaluation" in success or "evaluation" in failure
        if evaluation_included and (
            success.get("evaluation", {}).get("resolved") is not True
            or failure.get("evaluation", {}).get("resolved") is not False
        ):
            raise ValueError(f"Evaluation results disagree with success/failure pair: {pair['task_id']}")
        report_path = output_dir / f"{pair['task_id']}.analysis.json"
        if skip_completed and report_path.exists():
            report = json.loads(report_path.read_text())
            Analysis.model_validate(report)
            expected_pair = {
                "task_id": pair["task_id"],
                "success_trajectory_id": success["trajectory_id"],
                "failure_trajectory_id": failure["trajectory_id"],
                "label_source": "human",
            }
            if (
                report.get("pair") != expected_pair
                or report.get("schema_version") != "2.0"
                or report.get("analysis_spec_version") != settings["analysis_spec_version"]
                or len(report["lessons"]) > settings["max_lessons"]
                or report.get("evaluation_included", False) != evaluation_included
            ):
                raise ValueError(f"Existing report does not match this run: {report_path}")
            typer.echo(f"{pair['task_id']}: Skipped (completed)")
            continue
        report_path.unlink(missing_ok=True)
        agent_settings = settings["agent"] | {"output_path": output_dir / f"{pair['task_id']}.traj.json"}
        if evaluation_included and "read_evaluation_output" not in agent_settings["system_template"]:
            agent_settings["system_template"] += (
                "\nPost-submission evaluation reports are in each trajectory's evaluation field. "
                "Use read_evaluation_output with trajectory_id and optional start_line/end_line "
                "(inclusive, starting at 1) to read compact test logs before explaining final outcomes. "
                "Report resolved labels and log failures may differ; preserve both observations. "
                "Environment setup output was removed. Cite source=evaluation for reports or "
                "source=evaluation_output with start_line/end_line for retrieved logs, action_id=null."
            )
        agent = DefaultAgent(
            model_class(
                **(
                    settings.get("model", {})
                    | {
                        "model_name": get_model_name(model, settings.get("model")),
                        "max_lessons": settings["max_lessons"],
                    }
                )
            ),
            AnalysisEnvironment(
                db,
                max_lessons=settings["max_lessons"],
                trajectories=[success, failure],
            ),
            **agent_settings,
        )
        result = agent.run(
            json.dumps(
                {
                    "task_id": pair["task_id"],
                    "label_source": "human",
                    "success": success,
                    "failure": failure,
                }
            ),
        )
        if result["exit_status"] == "Submitted":
            report_path.write_text(
                json.dumps(
                    {
                        "schema_version": "2.0",
                        "analysis_spec_version": settings["analysis_spec_version"],
                        "evaluation_included": evaluation_included,
                        "pair": {
                            "task_id": pair["task_id"],
                            "success_trajectory_id": success["trajectory_id"],
                            "failure_trajectory_id": failure["trajectory_id"],
                            "label_source": "human",
                        },
                        **json.loads(result["submission"]),
                    },
                    indent=2,
                )
            )
        typer.echo(f"{pair['task_id']}: {result['exit_status']}")


if __name__ == "__main__":
    app()

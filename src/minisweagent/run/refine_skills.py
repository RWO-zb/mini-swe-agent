"""Select replay-supported skills and repair failed candidates."""

from pathlib import Path

import typer
import yaml

from minisweagent.run.synthesize_skills import DEFAULT_CONFIG
from minisweagent.synthesis.agent import RefinementFailed
from minisweagent.synthesis.pipeline import reject_secrets
from minisweagent.synthesis.repair import repair_task
from minisweagent.synthesis.selection import select_batch
from minisweagent.utils.serialize import recursive_merge

app = typer.Typer()


def settings(config: Path | None, model: str | None, **defaults) -> dict:
    options = recursive_merge(
        yaml.safe_load(DEFAULT_CONFIG.read_text()), defaults, yaml.safe_load(config.read_text()) if config else {}
    )
    if model:
        options["model"]["model_name"] = model
    reject_secrets(options)
    return options


@app.command()
def select(
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(...),
    task: str | None = typer.Option(None),
    config: Path | None = typer.Option(None, exists=True, dir_okay=False),
    model: str | None = typer.Option(None),
    workers: int = typer.Option(1, "--workers", min=1, help="Number of tasks to select concurrently."),
) -> None:
    try:
        select_batch(manifest, output_dir, settings(config, model, step_limit=16), task, workers=workers)
    except RefinementFailed as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(str(output_dir.resolve()))


@app.command()
def repair(
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    task: str = typer.Option(...),
    output_dir: Path = typer.Option(...),
    config: Path | None = typer.Option(None, exists=True, dir_okay=False),
    model: str | None = typer.Option(None),
) -> None:
    try:
        repair_task(manifest, task, output_dir, settings(config, model, step_limit=16))
    except RefinementFailed as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(str(output_dir.resolve()))


if __name__ == "__main__":
    app()

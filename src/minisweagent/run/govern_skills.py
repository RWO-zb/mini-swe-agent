"""Generalize selected skills and validate external source-task replays."""

from pathlib import Path

import typer
import yaml

from minisweagent.governance.files import reject_secrets
from minisweagent.governance.generalization import generalize_batch
from minisweagent.governance.validation import validate_batch
from minisweagent.utils.serialize import recursive_merge

app = typer.Typer()
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "skill_governance.yaml"


def settings(config: Path | None, model: str | None) -> dict:
    options = recursive_merge(
        yaml.safe_load(DEFAULT_CONFIG.read_text()), yaml.safe_load(config.read_text()) if config else {}
    )
    if model:
        options["model"]["model_name"] = model
    reject_secrets(options)
    return options


@app.command()
def generalize(
    selection_dir: list[Path] = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(...),
    config: Path | None = typer.Option(None, exists=True, dir_okay=False),
    model: str | None = typer.Option(None),
) -> None:
    generalize_batch(selection_dir, output_dir, settings(config, model))
    typer.echo(str(output_dir.resolve()))


@app.command()
def validate(
    candidate_dir: Path = typer.Option(..., exists=True, file_okay=False),
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(...),
    threshold: float = typer.Option(..., min=0, max=1),
    config: Path | None = typer.Option(None, exists=True, dir_okay=False),
    model: str | None = typer.Option(None),
) -> None:
    validate_batch(candidate_dir, manifest, output_dir, threshold, settings(config, model))
    typer.echo(str(output_dir.resolve()))


@app.command()
def refine(
    before_dir: Path = typer.Option(..., exists=True, file_okay=False),
    after_dir: Path = typer.Option(..., exists=True, file_okay=False),
    output_dir: Path = typer.Option(...),
    config: Path | None = typer.Option(None, exists=True, dir_okay=False),
    model: str | None = typer.Option(None),
) -> None:
    """Refine existing skills from paired processed trajectories."""
    from minisweagent.governance.refinement.pipeline import refine_batch

    refine_batch(before_dir, after_dir, output_dir, settings(config, model))
    typer.echo(str(output_dir.resolve()))


if __name__ == "__main__":
    app()

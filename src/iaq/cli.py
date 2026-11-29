"""CLI `iaq`: prepare, train, evaluate, fuse."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from iaq.config import DEFAULT_DATA_CONFIG, load_data_config, load_model_config

app = typer.Typer(
    help="Pronóstico de contaminantes de aire interior y riesgo SBS.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

ConfigOpt = Annotated[
    Path, typer.Option("--config", "-c", help="Ruta a configs/data.yaml.", exists=True)
]


def _fail(msg: str) -> None:
    typer.secho(f"Error: {msg}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


@app.command()
def prepare(config: ConfigOpt = DEFAULT_DATA_CONFIG) -> None:
    """Valida el hash y construye tramos, split, ventanas y escalador en data/processed/."""
    from iaq.data import DataIntegrityError, format_report, run_prepare

    cfg = load_data_config(config)
    try:
        prep = run_prepare(cfg)
    except (DataIntegrityError, FileNotFoundError) as exc:
        _fail(str(exc))
    typer.echo(format_report(prep.report))
    typer.secho(f"\nArtefactos en {cfg.path('processed')}", fg=typer.colors.GREEN)


@app.command()
def train(
    model: Annotated[str, typer.Option("--model", "-m", help="Nombre del modelo.")],
    horizon: Annotated[int | None, typer.Option("--horizon", "-h", help="Horizonte.")] = None,
    seed: Annotated[int, typer.Option("--seed", "-s", help="Semilla.")] = 0,
    all_: Annotated[
        bool, typer.Option("--all", help="Todos los horizontes y semillas del modelo.")
    ] = False,
    config: ConfigOpt = DEFAULT_DATA_CONFIG,
) -> None:
    """Entrena un modelo y escribe sus predicciones de val y test en results/predictions/."""
    from iaq.data import DataIntegrityError, load_prepared
    from iaq.models import MODELS
    from iaq.train import model_seeds, train_one

    cfg = load_data_config(config)
    configs_dir = config.resolve().parent
    if model not in MODELS:
        _fail(f"modelo desconocido {model!r}; disponibles: {sorted(MODELS)}")
    model_cfg = load_model_config(model, configs_dir)
    if not model_cfg.implemented:
        _fail(f"{model} todavía no está implementado (stub). Ver src/iaq/models/{model}.py")
    if all_:
        runs = [(h, s) for h in cfg.horizons for s in model_seeds(model_cfg, cfg)]
    elif horizon is None:
        _fail("indica --horizon o usa --all")
    else:
        runs = [(horizon, seed)]
    try:
        prepared = load_prepared(cfg)
    except (DataIntegrityError, FileNotFoundError) as exc:
        _fail(str(exc))
    for h, s in runs:
        try:
            path = train_one(model, h, s, cfg, prepared, configs_dir)
        except ValueError as exc:
            _fail(str(exc))
        typer.echo(f"{model} h={h} seed={s} → {path.relative_to(cfg.root)}")


@app.command()
def evaluate(
    notion: Annotated[bool, typer.Option("--notion", help="Publica las corridas en Notion.")] = (
        False
    ),
    figures: Annotated[bool, typer.Option(help="Genera figuras.")] = True,
    config: ConfigOpt = DEFAULT_DATA_CONFIG,
) -> None:
    """Calcula métricas, pruebas DM y figuras a partir de results/predictions/."""
    from iaq.evaluate import run_evaluate

    cfg = load_data_config(config)
    try:
        ev = run_evaluate(cfg, figures=figures)
    except FileNotFoundError as exc:
        _fail(f"{exc}. Corre primero `uv run iaq train ...`")
    for p in ev.tables + ev.figures:
        typer.echo(f"→ {p.relative_to(cfg.root)}")

    test = ev.concentration[ev.concentration["split"] == "test"]
    summary = test.groupby(["model", "target", "horizon"])[["mae", "rmse", "r2", "skill"]].mean()
    typer.echo("\nTest (media sobre semillas):")
    typer.echo(summary.round(4).to_string())

    if notion:
        from iaq.notion import build_rows, credentials, publish

        creds = credentials(cfg.root / ".env")
        if creds is None:
            typer.secho(
                "Aviso: falta .env con NOTION_TOKEN y NOTION_RUNS_DATABASE_ID; "
                "no se publica en Notion.",
                fg=typer.colors.YELLOW,
            )
            return
        n = publish(build_rows(ev.concentration, ev.risk, ev.metadata), *creds)
        typer.secho(f"Notion: {n} corridas publicadas.", fg=typer.colors.GREEN)


@app.command()
def fuse() -> None:
    """Fusión de expertos (pendiente: ver src/iaq/fusion.py)."""
    _fail("la fusión todavía no está implementada (stub). Ver src/iaq/fusion.py")


if __name__ == "__main__":
    app()

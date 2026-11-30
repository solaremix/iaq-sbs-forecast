"""CLI `iaq`: prepare, train, evaluate, fuse, complement, robustness."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from iaq.config import DEFAULT_DATA_CONFIG, load_data_config, load_model_config

# Las variables ya exportadas tienen prioridad sobre las de .env.
load_dotenv(override=False)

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


def _check_allowed(model: str) -> None:
    """Respeta `IAQ_ALLOWED_MODELS` (lista separada por comas) si está definida."""
    raw = os.environ.get("IAQ_ALLOWED_MODELS", "").strip()
    allowed = {name.strip() for name in raw.split(",") if name.strip()}
    if allowed and model not in allowed:
        _fail(
            f"{model} no está en IAQ_ALLOWED_MODELS ({', '.join(sorted(allowed))}); "
            "en esta máquina no se corre."
        )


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
    skip_existing: Annotated[
        bool,
        typer.Option("--skip-existing", help="No reentrena un Parquet que ya sea válido."),
    ] = False,
    config: ConfigOpt = DEFAULT_DATA_CONFIG,
) -> None:
    """Entrena un modelo y escribe sus predicciones de val y test en results/predictions/."""
    import pandera.errors

    from iaq.data import DataIntegrityError, load_prepared
    from iaq.hparams import materialize
    from iaq.models import MODELS
    from iaq.results import prediction_path, read_predictions
    from iaq.train import model_seeds, train_one

    cfg = load_data_config(config)
    configs_dir = config.resolve().parent
    if model not in MODELS:
        _fail(f"modelo desconocido {model!r}; disponibles: {sorted(MODELS)}")
    _check_allowed(model)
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
        if skip_existing:
            existing = prediction_path(cfg.path("predictions"), model, h, s)
            if existing.exists():
                try:
                    read_predictions(existing)
                except (OSError, ValueError, KeyError, pandera.errors.SchemaError):
                    typer.echo(f"{model} h={h} seed={s} no es válido, se reentrena")
                else:
                    typer.echo(f"{model} h={h} seed={s} ya existe, se omite")
                    continue
        run_configs = configs_dir
        temp = None
        if model_cfg.params.get("frozen_by_horizon"):
            temp = tempfile.TemporaryDirectory()
            run_configs = materialize(configs_dir, model, h, Path(temp.name))
        try:
            path = train_one(model, h, s, cfg, prepared, run_configs)
        except (ValueError, RuntimeError) as exc:
            _fail(str(exc))
        finally:
            if temp is not None:
                temp.cleanup()
        typer.echo(f"{model} h={h} seed={s} → {path.relative_to(cfg.root)}")


@app.command()
def tune(
    model: Annotated[str, typer.Option("--model", "-m", help="Nombre del modelo.")],
    horizon: Annotated[int | None, typer.Option("--horizon", "-h", help="Horizonte.")] = None,
    all_: Annotated[bool, typer.Option("--all", help="Todos los horizontes del modelo.")] = False,
    trials: Annotated[
        int | None,
        typer.Option("--trials", help="Total de trials del estudio. Por defecto, el YAML."),
    ] = None,
    freeze: Annotated[
        bool,
        typer.Option("--freeze", help="Escribe el mejor trial en el YAML del modelo."),
    ] = False,
    config: ConfigOpt = DEFAULT_DATA_CONFIG,
) -> None:
    """Busca hiperparámetros con Optuna usando solo validación."""
    from iaq.data import DataIntegrityError, load_prepared
    from iaq.models import MODELS
    from iaq.tune import tune_horizons, tune_one

    cfg = load_data_config(config)
    configs_dir = config.resolve().parent
    if model not in MODELS:
        _fail(f"modelo desconocido {model!r}; disponibles: {sorted(MODELS)}")
    _check_allowed(model)
    model_cfg = load_model_config(model, configs_dir)
    if not model_cfg.implemented:
        _fail(f"{model} todavía no está implementado (stub).")
    if all_ and horizon is not None:
        _fail("usa --horizon o --all, no los dos")
    if all_:
        try:
            horizons = tune_horizons(model_cfg, cfg.horizons)
        except ValueError as exc:
            _fail(str(exc))
    elif horizon is None:
        _fail("indica --horizon o usa --all")
    else:
        horizons = [horizon]
    try:
        prepared = load_prepared(cfg)
    except (DataIntegrityError, FileNotFoundError) as exc:
        _fail(str(exc))
    for h in horizons:
        try:
            path = tune_one(model, h, cfg, prepared, configs_dir, n_trials=trials, freeze=freeze)
        except (ValueError, RuntimeError) as exc:
            _fail(str(exc))
        typer.echo(f"{model} h={h} → {path.relative_to(cfg.root)}")


@app.command()
def evaluate(
    notion: Annotated[bool, typer.Option("--notion", help="Publica las corridas en Notion.")] = (
        False
    ),
    figures: Annotated[bool, typer.Option(help="Genera figuras.")] = True,
    config: ConfigOpt = DEFAULT_DATA_CONFIG,
) -> None:
    """Calcula métricas, pruebas DM y figuras a partir de results/predictions/."""
    from iaq.evaluate import concentration_summary, run_evaluate

    cfg = load_data_config(config)
    try:
        ev = run_evaluate(cfg, figures=figures)
    except FileNotFoundError as exc:
        _fail(f"{exc}. Corre primero `uv run iaq train ...`")
    for p in ev.tables + ev.figures:
        typer.echo(f"→ {p.relative_to(cfg.root)}")

    summary = concentration_summary(ev.concentration)
    shown = summary.copy()
    for column in shown.columns:
        if column.endswith(("_mean", "_std")):
            shown[column] = shown[column].map(lambda value: f"{value:.4f}")
    typer.echo("\nTest (media ± DE sobre semillas):")
    typer.echo(shown.to_string(index=False))

    if notion:
        from iaq.config import load_notion_config
        from iaq.notion import build_rows, credentials, publish

        creds = credentials(cfg.root / ".env")
        if creds is None:
            typer.secho(
                "Aviso: falta .env con NOTION_TOKEN y NOTION_RUNS_DATABASE_ID; "
                "no se publica en Notion.",
                fg=typer.colors.YELLOW,
            )
            return
        notion_cfg = load_notion_config(config.resolve().parent / "notion.yaml")
        try:
            rows = build_rows(ev.concentration, ev.risk, ev.metadata, notion_cfg)
            n = publish(rows, *creds)
        except (ValueError, RuntimeError) as exc:
            _fail(f"no se publicó nada en Notion: {exc}")
        typer.secho(f"Notion: {n} corridas publicadas.", fg=typer.colors.GREEN)


@app.command()
def fuse(
    method: Annotated[
        str | None,
        typer.Option("--method", help="mean, best, weighted, ridge, kan_gate o mlp_gate."),
    ] = None,
    horizon: Annotated[int | None, typer.Option("--horizon", "-h", help="Horizonte.")] = None,
    seed: Annotated[int, typer.Option("--seed", "-s", help="Semilla de la fusión.")] = 0,
    all_: Annotated[
        bool, typer.Option("--all", help="Todos los horizontes y semillas de data.yaml.")
    ] = False,
    all_methods: Annotated[
        bool, typer.Option("--all-methods", help="Los seis métodos de fusión.")
    ] = False,
    allow_missing: Annotated[
        bool,
        typer.Option(
            "--allow-missing",
            help="Sigue sin los expertos que no tengan predicciones (por ejemplo la GNN).",
        ),
    ] = False,
    ablations: Annotated[
        bool,
        typer.Option("--ablations", help="Compuertas sin cada experto y con LightGBM."),
    ] = False,
    config: ConfigOpt = DEFAULT_DATA_CONFIG,
) -> None:
    """Ajusta fusiones con validación y escribe sus predicciones de val y test."""
    from iaq.data import DataIntegrityError, load_prepared
    from iaq.fusion import METHODS, run_fuse

    cfg = load_data_config(config)
    if all_methods:
        methods = list(METHODS)
    elif method is None:
        _fail(f"indica --method o --all-methods. Métodos: {', '.join(METHODS)}")
    else:
        methods = [method]
    if all_:
        horizons = list(cfg.horizons)
        seeds = list(cfg.seeds)
    elif horizon is None:
        _fail("indica --horizon o usa --all")
    else:
        horizons = [horizon]
        seeds = [seed]
    try:
        prepared = load_prepared(cfg)
        paths = run_fuse(
            cfg,
            prepared,
            methods=methods,
            horizons=horizons,
            seeds=seeds,
            allow_missing=allow_missing,
            ablations=ablations,
            configs_dir=config.resolve().parent,
        )
    except (DataIntegrityError, FileNotFoundError, ValueError, RuntimeError) as exc:
        _fail(str(exc))
    for path in paths:
        typer.echo(f"→ {path.relative_to(cfg.root)}")


@app.command()
def complement(config: ConfigOpt = DEFAULT_DATA_CONFIG) -> None:
    """Correlación de errores, tramos y techo del oráculo entre los expertos disponibles."""
    from iaq.complementarity import run_complement
    from iaq.data import load_prepared

    cfg = load_data_config(config)
    try:
        prepared = load_prepared(cfg)
        paths = run_complement(cfg, prepared)
    except (FileNotFoundError, ValueError) as exc:
        _fail(str(exc))
    for path in paths:
        typer.echo(f"→ {path.relative_to(cfg.root)}")


@app.command()
def robustness(
    only: Annotated[
        str | None,
        typer.Option("--only", help="Un modelo. Sin esto, cada uno corre en su proceso."),
    ] = None,
    config: ConfigOpt = DEFAULT_DATA_CONFIG,
) -> None:
    """Falla de un sensor en test, sin reentrenar. No entra en evaluate ni en Notion."""
    import subprocess
    import sys

    from iaq.data import load_prepared
    from iaq.robustness import RUNS, run_inference, write_robustness_report

    cfg = load_data_config(config)
    try:
        prepared = load_prepared(cfg)
        if only is None:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
            for name in RUNS:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "iaq.cli",
                        "robustness",
                        "--only",
                        name,
                        "--config",
                        str(config),
                    ],
                    check=True,
                    env=env,
                )
            paths = write_robustness_report(cfg, prepared)
        else:
            paths = run_inference(cfg, prepared, only, config.resolve().parent)
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        _fail(str(exc))
    for path in paths:
        typer.echo(f"→ {path.relative_to(cfg.root)}")


if __name__ == "__main__":
    app()

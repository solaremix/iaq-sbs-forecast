"""Tuning con Optuna sobre validación. El test no se abre.

El objetivo es el MAE estandarizado medio de los 4 contaminantes en val. TPE con
semilla 0. SigKAN y GNN usan ``n_startup_trials`` 5 y ``MedianPruner``, y se tunean
en h = 10 y h = 30. Los de h = 10 se reutilizan en h = 1. LightGBM se tunea en los
tres horizontes. ``n_trials`` es el total del estudio: si ya existe, solo corre lo
que falta. ``--freeze`` escribe el mejor trial en el YAML. El CSV se versiona; la
base SQLite, no.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from iaq.config import DataConfig, ModelConfig, load_model_config
from iaq.data import Prepared
from iaq.models import get_model_class
from iaq.training import TrialPruned, standardize, standardized_mae
from iaq.utils import set_seed


def tune_horizons(model_cfg: ModelConfig, available: list[int] | tuple[int, ...]) -> list[int]:
    """Horizontes que cubre ``iaq tune --all``. Sin ``tune_horizons``, son todos."""
    raw = model_cfg.params.get("tune_horizons")
    if raw is None:
        return list(available)
    horizons = [int(h) for h in raw]
    missing = [h for h in horizons if h not in available]
    if not horizons or missing:
        raise ValueError(f"tune_horizons {horizons} no está dentro de {list(available)}")
    return horizons


def tuning_dir(cfg: DataConfig) -> Path:
    path = cfg.root / "results" / "tuning"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _score(model, val) -> float:
    cached = getattr(model, "best_val_mae_", None)
    if cached is not None:
        return float(cached)
    y_hat = model.predict_array(val)
    return standardized_mae(standardize(val, val.targets()), standardize(val, y_hat))


def trials_remaining(finished: int, target: int) -> int:
    """Trials que faltan para llegar al total. Un estudio completo devuelve 0."""
    return max(0, target - finished)


def tune_one(
    model_name: str,
    horizon: int,
    data_cfg: DataConfig,
    prepared: Prepared,
    configs_dir: Path = Path("configs"),
    n_trials: int | None = None,
    freeze: bool = False,
) -> Path:
    """Minimiza el MAE de val. Devuelve la ruta del CSV con los trials."""
    import optuna

    model_cfg = load_model_config(model_name, configs_dir)
    if horizon not in data_cfg.horizons:
        raise ValueError(f"horizonte {horizon} no está en {data_cfg.horizons}")
    trials = int(model_cfg.params.get("n_trials", 30) if n_trials is None else n_trials)
    suggest = getattr(get_model_class(model_name), "suggest", None)
    if suggest is None:
        raise ValueError(f"{model_name} no tiene espacio de búsqueda")
    train = prepared.window_set(horizon, "train")
    val = prepared.window_set(horizon, "val")
    out_dir = tuning_dir(data_cfg)
    db_path = out_dir / f"{model_name}_h{horizon}.db"
    startup = int(model_cfg.params.get("sampler_startup_trials", 10))
    pruner_name = str(model_cfg.params.get("pruner", "none"))
    if pruner_name == "median":
        pruner = optuna.pruners.MedianPruner(n_startup_trials=startup, n_warmup_steps=0)
    elif pruner_name == "none":
        pruner = optuna.pruners.NopPruner()
    else:
        raise ValueError(f"pruner {pruner_name!r} no es median ni none")
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=startup),
        pruner=pruner,
        storage=f"sqlite:///{db_path}",
        study_name=f"{model_name}_h{horizon}",
        load_if_exists=True,
    )

    def objective(trial) -> float:
        params = suggest(trial, dict(model_cfg.params))
        threads = params.get("torch_threads")
        set_seed(0, None if threads is None else int(threads))
        model = get_model_class(model_name)(ModelConfig(name=model_name, params=params), seed=0)
        model.optuna_trial = trial
        try:
            model.fit(train, val)
        except TrialPruned as exc:
            raise optuna.TrialPruned(str(exc)) from exc
        return _score(model, val)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    finished = sum(trial.state.is_finished() for trial in study.trials)
    remaining = trials_remaining(finished, trials)
    if remaining:
        study.optimize(objective, n_trials=remaining)
    if freeze:
        from iaq.hparams import freeze_params

        complete = [
            trial
            for trial in study.trials
            if trial.state.name == "COMPLETE" and trial.value is not None
        ]
        if not complete:
            raise ValueError(f"{model_name} h={horizon}: no hay un trial completo para congelar")
        best = min(complete, key=lambda trial: trial.value)
        tuned = tune_horizons(model_cfg, data_cfg.horizons)
        reuse = len(tuned) == 1
        # El primer horizonte tuneado se copia a los que no entran al estudio (h = 1).
        also = (
            [h for h in data_cfg.horizons if h not in tuned]
            if not reuse and tuned and int(horizon) == tuned[0]
            else []
        )
        freeze_params(
            configs_dir / f"{model_name}.yaml",
            best.params,
            horizon,
            reuse_for_all=reuse,
            also_horizons=also,
        )
    rows = [
        {
            "number": trial.number,
            "value": trial.value,
            "state": trial.state.name,
            "params": json.dumps(trial.params, ensure_ascii=False),
        }
        for trial in study.trials
    ]
    csv_path = out_dir / f"{model_name}_h{horizon}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path

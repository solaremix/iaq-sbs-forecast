"""Entrenamiento: ajusta un modelo y escribe sus predicciones de val y test."""

from __future__ import annotations

import time
from pathlib import Path

from iaq.config import DataConfig, ModelConfig, load_model_config
from iaq.data import Prepared
from iaq.models import get_model_class
from iaq.results import write_predictions
from iaq.utils import git_commit, now_iso, set_seed, trained_by


def model_seeds(model_cfg: ModelConfig, data_cfg: DataConfig) -> tuple[int, ...]:
    return model_cfg.seeds if model_cfg.seeds is not None else data_cfg.seeds


def train_one(
    model_name: str,
    horizon: int,
    seed: int,
    data_cfg: DataConfig,
    prepared: Prepared,
    configs_dir: Path = Path("configs"),
) -> Path:
    model_cfg = load_model_config(model_name, configs_dir)
    if horizon not in data_cfg.horizons:
        raise ValueError(f"horizonte {horizon} no está en configs/data.yaml {data_cfg.horizons}")
    allowed = model_seeds(model_cfg, data_cfg)
    if seed not in allowed:
        raise ValueError(f"{model_name}: semilla {seed} no está en {allowed}")
    set_seed(seed)
    model = get_model_class(model_name)(model_cfg, seed=seed)
    start = time.perf_counter()
    model.fit(prepared.window_set(horizon, "train"), prepared.window_set(horizon, "val"))
    preds = model.predict(prepared.window_set(horizon, ("val", "test")))
    metadata = {
        "model": model_name,
        "horizon": horizon,
        "seed": seed,
        "trained_by": trained_by(),
        "commit": git_commit(),
        "created_at": now_iso(),
        "fit_predict_seconds": round(time.perf_counter() - start, 3),
        "data_fingerprint": data_cfg.fingerprint(),
        "params": model_cfg.params,
    }
    return write_predictions(preds, data_cfg.path("predictions"), metadata)

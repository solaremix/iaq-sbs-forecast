"""Evaluación: junta todas las predicciones y escribe tablas y figuras."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from iaq.config import DataConfig
from iaq.figures import make_figures
from iaq.metrics import concentration_metrics, dm_table, risk_frame, risk_metrics
from iaq.results import list_prediction_files, read_all_predictions, read_metadata


@dataclass
class Evaluation:
    concentration: pd.DataFrame
    risk: pd.DataFrame
    dm: pd.DataFrame
    tables: list[Path]
    figures: list[Path]
    metadata: dict[tuple[str, int, int], dict[str, Any]]


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def run_evaluate(cfg: DataConfig, figures: bool = True) -> Evaluation:
    pred_dir = cfg.path("predictions")
    preds = read_all_predictions(pred_dir)
    metadata = {}
    for p in list_prediction_files(pred_dir):
        meta = read_metadata(p)
        metadata[(meta.get("model", p.parent.name), meta.get("horizon"), meta.get("seed"))] = meta

    conc = concentration_metrics(preds)
    risk = risk_metrics(risk_frame(preds, cfg.risk.pm10_cutoff))
    dm = dm_table(preds, split="test")

    tables_dir = cfg.path("tables")
    tables = [
        _write(conc, tables_dir / "metrics_concentration.csv"),
        _write(risk, tables_dir / "metrics_risk.csv"),
        _write(dm, tables_dir / "dm_tests.csv"),
    ]
    figs = make_figures(conc, risk, cfg.path("figures")) if figures else []
    return Evaluation(conc, risk, dm, tables, figs, metadata)

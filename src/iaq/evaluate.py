"""Evaluación: junta todas las predicciones y escribe tablas y figuras."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iaq.config import DataConfig
from iaq.figures import make_figures
from iaq.metrics import concentration_metrics, dm_table, risk_frame, risk_metrics
from iaq.results import experts_complete, list_prediction_files, read_all_predictions, read_metadata


@dataclass
class Evaluation:
    concentration: pd.DataFrame
    risk: pd.DataFrame
    dm: pd.DataFrame
    tables: list[Path]
    figures: list[Path]
    metadata: dict[tuple[str, int, int], dict[str, Any]]


def _mean_std(group: pd.DataFrame, column: str) -> tuple[float, float]:
    std = group[column].std(ddof=1) if len(group) > 1 else 0.0
    return float(group[column].mean()), float(0.0 if pd.isna(std) else std)


def concentration_summary(concentration: pd.DataFrame) -> pd.DataFrame:
    """Tabla principal de test: media y desviación sobre semillas."""
    sub = concentration[concentration["split"] == "test"]
    rows = []
    for (model, target, horizon), group in sub.groupby(["model", "target", "horizon"], sort=True):
        row = {
            "model": model,
            "target": target,
            "horizon": int(horizon),
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in ("mae", "rmse", "r2", "skill"):
            mean, std = _mean_std(group, metric)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
    return pd.DataFrame(rows)


def risk_summary(risk: pd.DataFrame) -> pd.DataFrame:
    """E5: macro-F1, precisión y recall de alto en test, media y desviación sobre semillas."""
    sub = risk[risk["split"] == "test"]
    rows = []
    for (model, horizon), group in sub.groupby(["model", "horizon"], sort=True):
        row = {
            "model": model,
            "horizon": int(horizon),
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in ("macro_f1", "high_precision", "high_recall"):
            mean, std = _mean_std(group, metric)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
    return pd.DataFrame(rows)


def cost_table(metadata: dict[tuple[str, int, int], dict[str, Any]]) -> pd.DataFrame:
    """Parámetros, device y tiempos registrados en el Parquet de cada corrida."""
    rows = []
    for (model, horizon, seed), meta in sorted(metadata.items(), key=lambda item: item[0]):
        rows.append(
            {
                "model": model,
                "horizon": horizon,
                "seed": seed,
                "n_parameters": meta.get("n_parameters"),
                "n_parameters_unit": meta.get("n_parameters_unit"),
                "device": meta.get("device"),
                "fit_seconds": meta.get("fit_seconds", meta.get("fit_predict_seconds")),
                "predict_seconds": meta.get("predict_seconds"),
                "target_mode": meta.get("target_mode"),
            }
        )
    return pd.DataFrame(rows)


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def fusion_summary(concentration: pd.DataFrame) -> pd.DataFrame:
    """MAE y skill de cada fusión, y su ganancia frente al mejor modelo que no es fusión."""
    rows = []
    fusions = sorted(
        model for model in concentration["model"].unique() if str(model).startswith("fusion_")
    )
    experts = [
        model
        for model in concentration["model"].unique()
        if model not in fusions and model != "persistence"
    ]
    note = "" if experts_complete(concentration["model"]) else "PRELIMINAR: sin GNN"
    for model in fusions:
        sub = concentration[concentration["model"] == model]
        grouped = sub.groupby(["split", "target", "horizon"], sort=True)
        for (split, target, horizon), group in grouped:
            others = concentration[
                (concentration["split"] == split)
                & (concentration["target"] == target)
                & (concentration["horizon"] == horizon)
                & (concentration["model"].isin(experts))
            ]
            best = (
                float(others.groupby("model")["mae"].mean().min()) if not others.empty else np.nan
            )
            mae = float(group["mae"].mean())
            rows.append(
                {
                    "model": model,
                    "split": split,
                    "target": target,
                    "horizon": int(horizon),
                    "n_seeds": int(group["seed"].nunique()),
                    "mae_mean": mae,
                    "skill_mean": float(group["skill"].mean()),
                    "best_expert_mae": best,
                    "gain": best - mae,
                    "note": note,
                }
            )
    return pd.DataFrame(rows)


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
        _write(concentration_summary(conc), tables_dir / "metrics_summary.csv"),
        _write(risk, tables_dir / "metrics_risk.csv"),
        _write(risk_summary(risk), tables_dir / "e5_risk.csv"),
        _write(cost_table(metadata), tables_dir / "cost.csv"),
        _write(dm, tables_dir / "dm_tests.csv"),
    ]
    summary = fusion_summary(conc)
    if not summary.empty:
        tables.append(_write(summary, tables_dir / "fusion_summary.csv"))
    figs = make_figures(conc, risk, cfg.path("figures"), metadata) if figures else []
    return Evaluation(conc, risk, dm, tables, figs, metadata)

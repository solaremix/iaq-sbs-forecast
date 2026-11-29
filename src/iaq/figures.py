"""Figuras base de evaluación (matplotlib + SciencePlots, sin LaTeX)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401  (registra los estilos "science")
import seaborn as sns

from iaq.columns import TARGETS
from iaq.risk import LEVEL_NAMES

STYLE = ["science", "no-latex", "grid"]
UNITS = {"CO2": "ppm", "TVOC": "ppb", "PM2.5": "µg/m³", "PM10": "µg/m³"}


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return path


def metric_by_horizon(conc: pd.DataFrame, metric: str, out: Path, split: str = "test") -> Path:
    """Métrica por horizonte, un panel por contaminante, una línea por modelo (±1 DE semillas)."""
    sub = conc[conc["split"] == split]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7, 5), sharex=True)
        for ax, target in zip(axes.flat, TARGETS, strict=True):
            t = sub[sub["target"] == target]
            for model, g in t.groupby("model"):
                agg = g.groupby("horizon")[metric].agg(["mean", "std"]).reset_index()
                ax.errorbar(
                    agg["horizon"],
                    agg["mean"],
                    yerr=agg["std"].fillna(0),
                    marker="o",
                    capsize=2,
                    label=model,
                )
            unit = f" ({UNITS[target]})" if metric in {"mae", "rmse"} else ""
            ax.set_title(target)
            ax.set_ylabel(f"{metric.upper()}{unit}")
            ax.set_xticks(sorted(sub["horizon"].unique()))
        for ax in axes[1]:
            ax.set_xlabel("Horizonte h (filas)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=max(1, len(labels)),
            bbox_to_anchor=(0.5, 1.03),
        )
        fig.tight_layout()
        return _save(fig, out)


def risk_confusion(risk: pd.DataFrame, model: str, out: Path, split: str = "test") -> Path:
    """Matrices de confusión de riesgo normalizadas por fila, una por horizonte (suma semillas)."""
    sub = risk[(risk["split"] == split) & (risk["model"] == model)]
    horizons = sorted(sub["horizon"].unique())
    labels = [LEVEL_NAMES[k] for k in sorted(LEVEL_NAMES)]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(
            1, len(horizons), figsize=(3.6 * len(horizons), 3.4), squeeze=False
        )
        for ax, h in zip(axes[0], horizons, strict=True):
            cms = [
                np.array(json.loads(c)) for c in sub.loc[sub["horizon"] == h, "confusion_matrix"]
            ]
            cm = np.sum(cms, axis=0)
            rows = cm.sum(axis=1, keepdims=True)
            norm = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0)
            sns.heatmap(
                norm,
                annot=True,
                fmt=".2f",
                cmap="Blues",
                vmin=0,
                vmax=1,
                cbar=False,
                xticklabels=labels,
                yticklabels=labels,
                ax=ax,
            )
            ax.set_title(f"h = {h}")
            ax.tick_params(axis="y", labelrotation=0)
            ax.tick_params(axis="x", labelrotation=30)
            ax.set_xlabel("Pronosticado")
            ax.set_ylabel("Real")
            ax.grid(False)
        fig.suptitle(f"Riesgo SBS — {model} ({split})")
        fig.tight_layout()
        return _save(fig, out)


def make_figures(conc: pd.DataFrame, risk: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths = [
        metric_by_horizon(conc, "mae", out_dir / "mae_by_horizon.png"),
        metric_by_horizon(conc, "r2", out_dir / "r2_by_horizon.png"),
        metric_by_horizon(conc, "skill", out_dir / "skill_by_horizon.png"),
    ]
    for model in sorted(risk["model"].unique()):
        paths.append(risk_confusion(risk, model, out_dir / f"risk_confusion_{model}.png"))
    return paths

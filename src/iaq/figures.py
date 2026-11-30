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
from iaq.results import experts_complete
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


def fusion_gain(conc: pd.DataFrame, out: Path, split: str = "test") -> Path | None:
    """MAE del mejor experto de la fusión menos el de cada método principal.

    Positivo: la fusión gana. La referencia es SigKAN, Chronos-2 o la GNN. LightGBM y las
    ablaciones quedan en ``fusion_summary.csv``.
    """
    sub = conc[conc["split"] == split]
    fusions = sorted(
        model
        for model in sub["model"].unique()
        if str(model).startswith("fusion_") and "_wo_" not in model and "_plus_" not in model
    )
    experts = sorted(model for model in ("sigkan", "chronos", "gnn") if model in set(sub["model"]))
    if not fusions or not experts:
        return None
    preliminar = not experts_complete(sub["model"])
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7, 5), sharex=True)
        for ax, target in zip(axes.flat, TARGETS, strict=True):
            piece = sub[sub["target"] == target]
            for fusion in fusions:
                rows = []
                for horizon, group in piece.groupby("horizon"):
                    expert = group[group["model"].isin(experts)]
                    fused = group[group["model"] == fusion]
                    if expert.empty or fused.empty:
                        continue
                    best = float(expert.groupby("model")["mae"].mean().min())
                    rows.append({"horizon": horizon, "gain": best - float(fused["mae"].mean())})
                if not rows:
                    continue
                table = pd.DataFrame(rows)
                ax.plot(table["horizon"], table["gain"], marker="o", label=fusion)
            ax.axhline(0, color="black", linewidth=0.6)
            ax.set_title(target)
            ax.set_ylabel("Ganancia de MAE")
        for ax in axes[1]:
            ax.set_xlabel("Horizonte h (filas)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
        title = f"Ganancia frente al mejor experto ({split})"
        if preliminar:
            title = f"PRELIMINAR (sin GNN) — {title}"
        fig.suptitle(title)
        fig.tight_layout()
        return _save(fig, out)


def fusion_gate_weights(metadata: dict, out: Path, preliminar: bool) -> Path | None:
    """Peso medio de cada experto según la ocupación, promediando el resto del contexto."""
    rows = []
    for key, meta in metadata.items():
        model = key[0] if isinstance(key, tuple) else meta.get("model")
        if model != "fusion_kan_gate":
            continue
        rows.extend(meta.get("gate_weights") or [])
    if not rows:
        return None
    table = pd.DataFrame(rows)
    density = "People density"
    with plt.style.context(STYLE):
        targets = [target for target in TARGETS if target in set(table["target"])]
        fig, axes = plt.subplots(2, 2, figsize=(7, 5), sharex=True)
        for ax, target in zip(axes.flat, targets, strict=False):
            piece = table[table["target"] == target]
            for expert, group in piece.groupby("expert"):
                curve = group.groupby(density)["weight"].mean().sort_index()
                ax.plot(curve.index, curve.to_numpy(), marker="o", label=expert)
            ax.set_ylim(0, 1)
            ax.set_title(target)
            ax.set_ylabel("Peso")
        for ax in axes[1]:
            ax.set_xlabel("People density")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
        title = "Pesos de la compuerta según ocupación"
        if preliminar:
            title = f"PRELIMINAR (sin GNN) — {title}"
        fig.suptitle(title)
        fig.tight_layout()
        return _save(fig, out)


def make_figures(
    conc: pd.DataFrame,
    risk: pd.DataFrame,
    out_dir: Path,
    metadata: dict | None = None,
) -> list[Path]:
    paths = [
        metric_by_horizon(conc, "mae", out_dir / "mae_by_horizon.png"),
        metric_by_horizon(conc, "r2", out_dir / "r2_by_horizon.png"),
        metric_by_horizon(conc, "skill", out_dir / "skill_by_horizon.png"),
    ]
    for model in sorted(risk["model"].unique()):
        paths.append(risk_confusion(risk, model, out_dir / f"risk_confusion_{model}.png"))
    for split in ("val", "test"):
        gain = fusion_gain(conc, out_dir / f"fusion_gain_{split}.png", split)
        if gain is not None:
            paths.append(gain)
    if metadata is not None:
        preliminar = not experts_complete(conc["model"])
        weights = fusion_gate_weights(metadata, out_dir / "fusion_gate_weights.png", preliminar)
        if weights is not None:
            paths.append(weights)
    return paths

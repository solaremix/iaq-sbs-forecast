"""Complementariedad de los expertos. El test solo se reporta: no elige nada.

Los expertos son los que tengan predicciones entre LightGBM, SigKAN, Chronos-2 y la GNN.
Si falta alguno de SigKAN, la GNN o Chronos-2, las tablas y las figuras quedan
marcadas como preliminares. Al llegar las predicciones que faltan, el mismo
comando las incorpora.

La correlación por contexto entre SigKAN y Chronos-2 se calcula solo en validación:
ahí están los contextos que la compuerta puede aprender.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from iaq.columns import CONTEXT, TARGETS
from iaq.config import DataConfig
from iaq.data import Prepared
from iaq.figures import STYLE, _save
from iaq.results import experts_complete, list_prediction_files, read_predictions

EXPERTS: tuple[str, ...] = ("lightgbm", "sigkan", "chronos", "gnn")
_CONTEXT_PAIR = ("chronos", "sigkan")
_NOTE = "PRELIMINAR: sin GNN"


def available_experts(root: Path) -> list[str]:
    return [name for name in EXPERTS if list_prediction_files(root, name)]


def _nanmean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or np.all(np.isnan(array)):
        return float("nan")
    return float(np.nanmean(array))


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 3 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def _seed_pairs(seeds_a: list[int], seeds_b: list[int]) -> list[tuple[int, int]]:
    if len(seeds_a) == 1 and len(seeds_b) > 1:
        return [(seeds_a[0], seed) for seed in seeds_b]
    if len(seeds_b) == 1 and len(seeds_a) > 1:
        return [(seed, seeds_b[0]) for seed in seeds_a]
    return [(seed, seed) for seed in sorted(set(seeds_a) & set(seeds_b))]


def _slice(
    frame: pd.DataFrame, *, split: str, target: str, horizon: int, seed: int
) -> pd.DataFrame:
    mask = (
        (frame["split"] == split)
        & (frame["target"] == target)
        & (frame["horizon"] == horizon)
        & (frame["seed"] == seed)
    )
    return frame.loc[mask, ["sample_id", "segment_id", "y_true", "y_pred"]]


def _aligned(
    left: pd.DataFrame, right: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    merged = left.merge(right, on="sample_id", suffixes=("_a", "_b"))
    err_a = (merged["y_pred_a"] - merged["y_true_a"]).to_numpy(dtype=np.float64)
    err_b = (merged["y_pred_b"] - merged["y_true_b"]).to_numpy(dtype=np.float64)
    return (
        err_a,
        err_b,
        merged["sample_id"].to_numpy(),
        merged["segment_id_a"].to_numpy(),
    )


def pair_correlations(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Correlación de Pearson del error con signo y del error absoluto, por par."""
    rows = []
    names = [name for name in EXPERTS if name in frames]
    for model_a, model_b in combinations(names, 2):
        left, right = frames[model_a], frames[model_b]
        seeds_a = sorted(int(seed) for seed in left["seed"].unique())
        seeds_b = sorted(int(seed) for seed in right["seed"].unique())
        pairs = _seed_pairs(seeds_a, seeds_b)
        horizons = sorted(set(left["horizon"]).intersection(right["horizon"]))
        splits = sorted(set(left["split"]).intersection(right["split"]))
        for split in splits:
            for target in TARGETS:
                for horizon in horizons:
                    signed, absolute, counts = [], [], []
                    for seed_a, seed_b in pairs:
                        err_a, err_b, _, _ = _aligned(
                            _slice(left, split=split, target=target, horizon=horizon, seed=seed_a),
                            _slice(right, split=split, target=target, horizon=horizon, seed=seed_b),
                        )
                        if len(err_a) == 0:
                            continue
                        signed.append(_corr(err_a, err_b))
                        absolute.append(_corr(np.abs(err_a), np.abs(err_b)))
                        counts.append(len(err_a))
                    if not counts:
                        continue
                    rows.append(
                        {
                            "kind": "correlation",
                            "split": split,
                            "target": target,
                            "horizon": int(horizon),
                            "model_a": model_a,
                            "model_b": model_b,
                            "n": int(np.mean(counts)),
                            "signed_corr": _nanmean(signed),
                            "abs_corr": _nanmean(absolute),
                        }
                    )
    return pd.DataFrame(rows)


def context_correlations(frames: dict[str, pd.DataFrame], context: pd.DataFrame) -> pd.DataFrame:
    """Correlación SigKAN–Chronos-2 dentro de cada contexto de validación."""
    if any(name not in frames for name in _CONTEXT_PAIR):
        return pd.DataFrame()
    left, right = frames["sigkan"], frames["chronos"]
    pairs = _seed_pairs(
        sorted(int(seed) for seed in left["seed"].unique()),
        sorted(int(seed) for seed in right["seed"].unique()),
    )
    horizons = sorted(set(left["horizon"]).intersection(right["horizon"]))
    rows = []
    for target in TARGETS:
        for horizon in horizons:
            grouped: dict[tuple[float, ...], dict[str, list]] = {}
            for seed_a, seed_b in pairs:
                err_a, err_b, sample_id, _ = _aligned(
                    _slice(left, split="val", target=target, horizon=int(horizon), seed=seed_a),
                    _slice(right, split="val", target=target, horizon=int(horizon), seed=seed_b),
                )
                if len(sample_id) == 0:
                    continue
                raw = context.reindex(sample_id)[list(CONTEXT)]
                valid = raw.notna().all(axis=1).to_numpy()
                err_a, err_b = err_a[valid], err_b[valid]
                raw = raw.loc[valid]
                keys = np.round(raw.to_numpy(dtype=np.float64), 6)
                codes = pd.factorize(pd.Series(map(tuple, keys.tolist())), sort=False)[0]
                for code in np.unique(codes):
                    mask = codes == code
                    key = tuple(float(value) for value in keys[mask][0])
                    slot = grouped.setdefault(key, {"signed": [], "abs": [], "n": []})
                    piece_a, piece_b = err_a[mask], err_b[mask]
                    slot["signed"].append(_corr(piece_a, piece_b))
                    slot["abs"].append(_corr(np.abs(piece_a), np.abs(piece_b)))
                    slot["n"].append(int(mask.sum()))
            for key, slot in grouped.items():
                row = {
                    "kind": "context_correlation",
                    "split": "val",
                    "target": target,
                    "horizon": int(horizon),
                    "model_a": "sigkan",
                    "model_b": "chronos",
                    "n": int(np.mean(slot["n"])),
                    "signed_corr": _nanmean(slot["signed"]),
                    "abs_corr": _nanmean(slot["abs"]),
                }
                for column, value in zip(CONTEXT, key, strict=True):
                    row[column] = value
                rows.append(row)
    return pd.DataFrame(rows)


def _mean_prediction(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.groupby(["split", "target", "horizon", "sample_id", "segment_id"], sort=False).agg(
        y_pred=("y_pred", "mean"), y_true=("y_true", "first")
    )
    out = out.reset_index()
    out["abs_err"] = (out["y_pred"] - out["y_true"]).abs()
    return out


def oracle_and_segments(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Techo del oráculo y experto de menor MAE en cada tramo.

    El experto global es el de menor MAE en ese split, objetivo y horizonte. La fracción
    es cuántas muestras gana otro experto, muestra a muestra.
    """
    means = {name: _mean_prediction(frame) for name, frame in frames.items()}
    names = [name for name in EXPERTS if name in means]
    if len(names) < 2:
        return pd.DataFrame()
    rows = []
    base = means[names[0]]
    keys = base.groupby(["split", "target", "horizon"], sort=True).size().reset_index()
    for split, target, horizon in keys[["split", "target", "horizon"]].itertuples(index=False):
        pieces = []
        for name in names:
            part = means[name]
            part = part[
                (part["split"] == split) & (part["target"] == target) & (part["horizon"] == horizon)
            ][["sample_id", "segment_id", "abs_err"]].rename(columns={"abs_err": name})
            pieces.append(part.set_index("sample_id"))
        aligned = pieces[0][["segment_id"]].copy()
        for name, part in zip(names, pieces, strict=True):
            aligned[name] = part[name]
        aligned = aligned.dropna()
        if aligned.empty:
            continue
        mae = aligned[names].mean()
        global_best = str(mae.sort_index().idxmin())
        per_sample = aligned[names].min(axis=1)
        better = per_sample < aligned[global_best] - 1e-12
        rows.append(
            {
                "kind": "oracle",
                "split": split,
                "target": target,
                "horizon": int(horizon),
                "winner": global_best,
                "n": len(aligned),
                "oracle_fraction": float(better.mean()),
            }
        )
        for segment, group in aligned.groupby("segment_id"):
            segment_mae = group[names].mean()
            rows.append(
                {
                    "kind": "segment",
                    "split": split,
                    "target": target,
                    "horizon": int(horizon),
                    "segment_id": int(segment),
                    "winner": str(segment_mae.sort_index().idxmin()),
                    "n": len(group),
                }
            )
    return pd.DataFrame(rows)


def summarize(
    frames: dict[str, pd.DataFrame],
    context: pd.DataFrame | None,
    *,
    preliminary: bool,
) -> pd.DataFrame:
    parts = [pair_correlations(frames), oracle_and_segments(frames)]
    if context is not None:
        parts.append(context_correlations(frames, context))
    table = pd.concat([part for part in parts if not part.empty], ignore_index=True)
    table["note"] = _NOTE if preliminary else ""
    return table


def _context_table(prepared: Prepared, sample_ids: np.ndarray) -> pd.DataFrame:
    rows = prepared.raw.iloc[sample_ids]
    table = rows[list(CONTEXT)].copy()
    table.index = pd.Index(sample_ids, name="sample_id")
    return table


def scatter_errors(
    frames: dict[str, pd.DataFrame], out_dir: Path, *, preliminary: bool
) -> list[Path]:
    """Dispersión del error con signo en h=10. Una figura por par y split."""
    paths = []
    names = [name for name in EXPERTS if name in frames]
    for model_a, model_b in combinations(names, 2):
        left, right = frames[model_a], frames[model_b]
        pairs = _seed_pairs(
            sorted(int(seed) for seed in left["seed"].unique()),
            sorted(int(seed) for seed in right["seed"].unique()),
        )
        seed_a, seed_b = pairs[0]
        for split in ("val", "test"):
            with plt.style.context(STYLE):
                fig, axes = plt.subplots(2, 2, figsize=(7, 5), sharex=False, sharey=False)
                empty = True
                for ax, target in zip(axes.flat, TARGETS, strict=True):
                    err_a, err_b, _, _ = _aligned(
                        _slice(left, split=split, target=target, horizon=10, seed=seed_a),
                        _slice(right, split=split, target=target, horizon=10, seed=seed_b),
                    )
                    if len(err_a) == 0:
                        ax.set_axis_off()
                        continue
                    empty = False
                    ax.scatter(err_a, err_b, s=4, alpha=0.25, linewidths=0)
                    ax.axhline(0, color="black", linewidth=0.4)
                    ax.axvline(0, color="black", linewidth=0.4)
                    ax.set_title(target)
                    ax.set_xlabel(model_a)
                    ax.set_ylabel(model_b)
                if empty:
                    plt.close(fig)
                    continue
                title = f"Errores en h=10, {split}: {model_a} y {model_b}"
                if preliminary:
                    title = f"PRELIMINAR (sin GNN) — {title}"
                fig.suptitle(title)
                fig.tight_layout()
                paths.append(_save(fig, out_dir / f"error_scatter_{model_a}_{model_b}_{split}.png"))
    return paths


def context_figure(table: pd.DataFrame, out: Path, *, preliminary: bool) -> Path | None:
    piece = table[table["kind"] == "context_correlation"]
    if piece.empty:
        return None
    density = "People density"
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7, 5), sharex=True)
        for ax, target in zip(axes.flat, TARGETS, strict=True):
            sub = piece[piece["target"] == target]
            for horizon, group in sub.groupby("horizon"):
                curve = group.groupby(density)["signed_corr"].mean().sort_index()
                ax.plot(curve.index, curve.to_numpy(), marker="o", label=f"h={int(horizon)}")
            ax.axhline(0, color="black", linewidth=0.4)
            ax.set_title(target)
            ax.set_ylabel("Correlación del error")
        for ax in axes[1]:
            ax.set_xlabel("People density")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
        title = "SigKAN y Chronos-2 por contexto (val)"
        if preliminary:
            title = f"PRELIMINAR (sin GNN) — {title}"
        fig.suptitle(title)
        fig.tight_layout()
        return _save(fig, out)


def segment_figure(table: pd.DataFrame, out: Path, *, preliminary: bool) -> Path | None:
    """Qué experto gana cada tramo en h=10. Una columna por contaminante."""
    piece = table[(table["kind"] == "segment") & (table["horizon"] == 10)]
    if piece.empty:
        return None
    names = [name for name in EXPERTS if name in set(piece["winner"])]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"][: len(names)]
    cmap = ListedColormap(colors)
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7, 6), sharey=True)
        drawn = False
        for ax, split in zip(axes, ("val", "test"), strict=True):
            sub = piece[piece["split"] == split]
            segments = sorted(int(value) for value in sub["segment_id"].unique())
            grid = np.full((len(segments), len(TARGETS)), np.nan)
            index = {segment: row for row, segment in enumerate(segments)}
            for record in sub.itertuples(index=False):
                row = index[int(record.segment_id)]
                column = list(TARGETS).index(record.target)
                grid[row, column] = names.index(record.winner)
            if len(segments) == 0:
                ax.set_axis_off()
                continue
            drawn = True
            ax.imshow(grid, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5)
            ax.set_xticks(range(len(TARGETS)), list(TARGETS), rotation=45, ha="right")
            ax.set_yticks(range(len(segments)), [str(segment) for segment in segments], fontsize=6)
            ax.set_title(split)
            ax.set_ylabel("Tramo")
        if not drawn:
            plt.close(fig)
            return None
        fig.legend(
            [Patch(facecolor=color, label=name) for name, color in zip(names, colors, strict=True)],
            names,
            loc="upper center",
            ncol=len(names),
            bbox_to_anchor=(0.5, 1.08),
        )
        title = "Experto ganador por tramo (h=10)"
        if preliminary:
            title = f"PRELIMINAR (sin GNN) — {title}"
        fig.suptitle(title)
        fig.tight_layout()
        return _save(fig, out)


def run_complement(cfg: DataConfig, prepared: Prepared) -> list[Path]:
    """Escribe la tabla y las figuras. Vuelve a correr igual cuando llegue la GNN."""
    root = cfg.path("predictions")
    present = available_experts(root)
    if len(present) < 2:
        raise ValueError("hacen falta al menos dos expertos con predicciones")
    frames = {
        name: pd.concat(
            [read_predictions(path) for path in list_prediction_files(root, name)],
            ignore_index=True,
        )
        for name in present
    }
    val_rows = frames[present[0]]
    val_rows = val_rows.loc[val_rows["split"] == "val", "sample_id"]
    sample_ids = np.unique(val_rows)
    context = _context_table(prepared, sample_ids)
    preliminary = not experts_complete(present)
    table = summarize(frames, context, preliminary=preliminary)
    out = cfg.path("tables") / "complementarity.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.6g")
    figures = cfg.path("figures")
    paths = [out, *scatter_errors(frames, figures, preliminary=preliminary)]
    context_path = context_figure(
        table, figures / "error_corr_by_context.png", preliminary=preliminary
    )
    if context_path is not None:
        paths.append(context_path)
    segment_path = segment_figure(
        table, figures / "segment_winners_h10.png", preliminary=preliminary
    )
    if segment_path is not None:
        paths.append(segment_path)
    return paths

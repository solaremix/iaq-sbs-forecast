"""Métricas de concentración, de riesgo y prueba de Diebold-Mariano.

Todas las funciones reciben predicciones en el formato fijo de `iaq.results`.
"""

from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from iaq.columns import TARGETS
from iaq.risk import DEFAULT_PM10_CUTOFF, LEVELS, is_high, risk_level

BASELINE = "persistence"
CO2_FLOOR = 400.0  # piso del sensor: el 39 % de las lecturas es exactamente 400 ppm
CONC_GROUP = ["model", "split", "target", "horizon", "seed"]
RISK_GROUP = ["model", "split", "horizon", "seed"]


# --------------------------------------------------------------------------- concentración


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² con la misma convención que scikit-learn (`force_finite=True`)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    ss_res = float(np.sum((y_true - np.asarray(y_pred)) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def _baseline_abs_errors(preds: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Errores absolutos del baseline (su semilla más baja) por split, objetivo y horizonte."""
    base = preds[preds["model"] == baseline]
    if base.empty:
        return pd.DataFrame(columns=["split", "target", "horizon", "sample_id", "base_abs_err"])
    base = base[base["seed"] == base["seed"].min()]
    return base.assign(base_abs_err=(base["y_true"] - base["y_pred"]).abs())[
        ["split", "target", "horizon", "sample_id", "base_abs_err"]
    ]


def concentration_metrics(preds: pd.DataFrame, baseline: str = BASELINE) -> pd.DataFrame:
    """MAE, RMSE, R², skill frente al baseline y MAE de CO2 con `y_true > 400`.

    skill = 1 − MAE_modelo / MAE_baseline, calculado sobre las mismas muestras (mismo split,
    objetivo, horizonte y `sample_id`). Si el baseline no está, skill es NaN.
    """
    base = _baseline_abs_errors(preds, baseline)
    merged = preds.merge(base, on=["split", "target", "horizon", "sample_id"], how="left")
    rows = []
    for key, g in merged.groupby(CONC_GROUP, sort=True):
        yt, yp = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        row = dict(zip(CONC_GROUP, key, strict=True))
        row |= {"n": len(g), "mae": mae(yt, yp), "rmse": rmse(yt, yp), "r2": r2(yt, yp)}
        has_base = g["base_abs_err"].notna().to_numpy()
        if has_base.any():
            base_mae = float(g.loc[has_base, "base_abs_err"].mean())
            model_mae = mae(yt[has_base], yp[has_base])
            row["skill"] = 1.0 - model_mae / base_mae if base_mae > 0 else np.nan
        else:
            row["skill"] = np.nan
        if row["target"] == "CO2":
            above = yt > CO2_FLOOR
            row["n_co2_gt400"] = int(above.sum())
            row["mae_co2_gt400"] = mae(yt[above], yp[above]) if above.any() else np.nan
        else:
            row["n_co2_gt400"] = 0
            row["mae_co2_gt400"] = np.nan
        rows.append(row)
    cols = [*CONC_GROUP, "n", "mae", "rmse", "r2", "skill", "mae_co2_gt400", "n_co2_gt400"]
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- riesgo


def risk_frame(preds: pd.DataFrame, pm10_cutoff: float = DEFAULT_PM10_CUTOFF) -> pd.DataFrame:
    """Nivel de riesgo real y pronosticado por muestra.

    Une los 4 objetivos por (`sample_id`, `horizon`, `seed`, `model`) y aplica `iaq.risk` a
    los valores reales y a los pronósticos. Las muestras sin los 4 objetivos se descartan.
    """
    keys = ["model", "split", "horizon", "seed", "sample_id"]
    wide = preds.pivot_table(
        index=keys, columns="target", values=["y_true", "y_pred"], aggfunc="first"
    )
    wide = wide.dropna()
    if wide.empty:
        return pd.DataFrame(columns=[*keys, "level_true", "level_pred"])
    out = wide.index.to_frame(index=False)
    for side, name in (("y_true", "level_true"), ("y_pred", "level_pred")):
        if not set(TARGETS) <= set(wide[side].columns):
            return pd.DataFrame(columns=[*keys, "level_true", "level_pred"])
        out[name] = risk_level(
            wide[(side, "CO2")].to_numpy(),
            wide[(side, "TVOC")].to_numpy(),
            wide[(side, "PM2.5")].to_numpy(),
            wide[(side, "PM10")].to_numpy(),
            pm10_cutoff,
        )
    return out


def confusion(y_true: np.ndarray, y_pred: np.ndarray, labels=LEVELS) -> np.ndarray:
    """Matriz de confusión: filas = real, columnas = pronóstico."""
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[idx[int(t)], idx[int(p)]] += 1
    return cm


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 sobre las clases presentes en `y_true` o `y_pred` (como scikit-learn)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.union1d(y_true, y_pred)
    f1s = []
    for lab in labels:
        tp = np.sum((y_true == lab) & (y_pred == lab))
        fp = np.sum((y_true != lab) & (y_pred == lab))
        fn = np.sum((y_true == lab) & (y_pred != lab))
        f1s.append(_prf(tp, fp, fn)[2])
    return float(np.mean(f1s))


def high_risk_scores(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Precision y recall de "alto" (niveles 3–4) frente a 1–2."""
    t, p = is_high(y_true), is_high(y_pred)
    precision, recall, _ = _prf(np.sum(t & p), np.sum(~t & p), np.sum(t & ~p))
    return precision, recall


def risk_metrics(rf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in rf.groupby(RISK_GROUP, sort=True):
        yt, yp = g["level_true"].to_numpy(), g["level_pred"].to_numpy()
        precision, recall = high_risk_scores(yt, yp)
        rows.append(
            dict(zip(RISK_GROUP, key, strict=True))
            | {
                "n": len(g),
                "accuracy": float(np.mean(yt == yp)),
                "macro_f1": macro_f1(yt, yp),
                "high_precision": precision,
                "high_recall": recall,
                "n_high_true": int(is_high(yt).sum()),
                "confusion_matrix": json.dumps(confusion(yt, yp).tolist()),
            }
        )
    cols = [
        *RISK_GROUP,
        "n",
        "accuracy",
        "macro_f1",
        "high_precision",
        "high_recall",
        "n_high_true",
        "confusion_matrix",
    ]
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- Diebold-Mariano


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, horizon: int) -> tuple[float, float]:
    """Prueba DM sobre errores absolutos con varianza HAC y corrección HLN (1997).

    d_t = |e1_t| − |e2_t|. La varianza de la media usa las autocovarianzas de d hasta el
    rezago h − 1 (ponderación rectangular, como en Diebold y Mariano, 1995). El estadístico
    se multiplica por sqrt((n + 1 − 2h + h(h − 1)/n) / n) y se compara con una t de Student
    con n − 1 grados de libertad (Harvey, Leybourne y Newbold, 1997).

    Estadístico negativo ⇒ el modelo 1 tiene menor error absoluto. Devuelve (NaN, NaN) si
    la varianza estimada no es positiva.
    """
    d = np.abs(np.asarray(e1, dtype=np.float64)) - np.abs(np.asarray(e2, dtype=np.float64))
    n, h = len(d), int(horizon)
    if n < 2 or h < 1:
        return np.nan, np.nan
    dc = d - d.mean()
    gamma = [float(np.dot(dc[k:], dc[: n - k]) / n) for k in range(min(h, n))]
    var_mean = (gamma[0] + 2.0 * sum(gamma[1:])) / n
    if not var_mean > 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var_mean)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dm * correction)
    p_value = float(2.0 * stats.t.sf(abs(stat), df=n - 1))
    return stat, p_value


def _seed_pairs(seeds_a: list[int], seeds_b: list[int]) -> list[tuple[int, int]]:
    """Semilla única (p. ej. persistencia) contra todas las del otro; si no, semillas iguales."""
    if len(seeds_a) == 1:
        return [(seeds_a[0], s) for s in seeds_b]
    if len(seeds_b) == 1:
        return [(s, seeds_b[0]) for s in seeds_a]
    return [(s, s) for s in sorted(set(seeds_a) & set(seeds_b))]


def dm_table(preds: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """DM entre todos los pares de modelos, por objetivo, horizonte y semilla, en `split`.

    Si un modelo tiene una sola semilla (p. ej. persistencia) se compara contra cada semilla
    del otro; si ambos tienen varias, se emparejan semillas iguales. Los errores se alinean
    por `sample_id` y se ordenan cronológicamente.
    """
    cols = [
        "model_a",
        "model_b",
        "split",
        "target",
        "horizon",
        "seed_a",
        "seed_b",
        "n",
        "mae_a",
        "mae_b",
        "dm_stat",
        "p_value",
    ]
    sub = preds[preds["split"] == split]
    models = sorted(sub["model"].unique())
    rows = []
    for a, b in combinations(models, 2):
        pa_, pb_ = sub[sub["model"] == a], sub[sub["model"] == b]
        for (target, horizon), ga in pa_.groupby(["target", "horizon"]):
            gb = pb_[(pb_["target"] == target) & (pb_["horizon"] == horizon)]
            if gb.empty:
                continue
            for sa, sb in _seed_pairs(sorted(ga["seed"].unique()), sorted(gb["seed"].unique())):
                m = (
                    ga[ga["seed"] == sa]
                    .merge(gb[gb["seed"] == sb], on="sample_id", suffixes=("_a", "_b"))
                    .sort_values("sample_id")
                )
                if m.empty:
                    continue
                ea = (m["y_true_a"] - m["y_pred_a"]).to_numpy()
                eb = (m["y_true_b"] - m["y_pred_b"]).to_numpy()
                stat, p = diebold_mariano(ea, eb, int(horizon))
                rows.append(
                    {
                        "model_a": a,
                        "model_b": b,
                        "split": split,
                        "target": target,
                        "horizon": int(horizon),
                        "seed_a": int(sa),
                        "seed_b": int(sb),
                        "n": len(m),
                        "mae_a": float(np.abs(ea).mean()),
                        "mae_b": float(np.abs(eb).mean()),
                        "dm_stat": stat,
                        "p_value": p,
                    }
                )
    return pd.DataFrame(rows, columns=cols)

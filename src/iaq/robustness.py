"""Falla de un sensor en las últimas filas de la ventana. Solo se infiere en test.

No se reentrena: persistencia no tiene parámetros; LightGBM, SigKAN y la GNN cargan el
checkpoint; Chronos-2 solo descarga el modelo zero-shot. El barrido por defecto no incluye
la GNN porque sus checkpoints viven en la máquina que la entrenó: allí se corre
``iaq robustness --only gnn``. Cada modelo corre en su propio proceso: LightGBM y torch
traen OpenMP distinto y en el mismo proceso se bloquean. La fusión se reajusta con la
validación limpia (el mismo protocolo) y se aplica a los pronósticos de test ya degradados.
El contexto no se toca.

Con ``k = L`` la falla ocupa la ventana entera y solo cabe la media de train; el último
valor válido se usa cuando ``k < L``. Chronos-2 (y por eso la fusión) se limita a
h = 10 y al último valor: el resto del barrido no cabe en una hora.

Las predicciones van a ``results/predictions/robustness/`` y no entran en
``iaq evaluate``, en Diebold-Mariano ni en Notion.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iaq.columns import CONTEXT, INPUTS, TARGETS
from iaq.config import DataConfig, ModelConfig
from iaq.data import Prepared, WindowSet
from iaq.figures import FOCUS_HORIZON, STYLE, _save
from iaq.metrics import macro_f1, mae
from iaq.results import (
    PRELIMINARY_NOTE,
    experts_complete,
    prediction_path,
    preliminary_title,
    read_predictions,
    write_predictions,
)
from iaq.risk import risk_level
from iaq.training import target_stats

SENSORS: tuple[str, ...] = ("CO2", "TVOC", "PM2.5", "PM10", "Temperature", "Humidity")
FAILURE_ROWS: tuple[int, ...] = (10, 30)
_MODELS = ("persistence", "lightgbm", "sigkan", "chronos")
_LOADABLE = (*_MODELS, "gnn")
RUNS: tuple[str, ...] = (*_MODELS, "fusion")
_SLUG = {
    "CO2": "co2",
    "TVOC": "tvoc",
    "PM2.5": "pm25",
    "PM10": "pm10",
    "Temperature": "temperature",
    "Humidity": "humidity",
}
_INFERENCE_NOTE = "Inferencia en test; no se reentrenó."
_NOTE = f"{PRELIMINARY_NOTE}. {_INFERENCE_NOTE}"


def public_note(models: set[str]) -> str:
    """Vacío solo con los tres expertos. Hasta entonces la tabla sigue siendo preliminar."""
    if experts_complete(models):
        return ""
    return _NOTE


def scenarios(window_length: int) -> list[tuple[str, int, str]]:
    """Sensor, k e imputación. El último valor válido solo existe si k < L."""
    found = []
    for sensor in SENSORS:
        for k in FAILURE_ROWS:
            if k > window_length:
                continue
            methods = ("last", "mean") if k < window_length else ("mean",)
            found.extend((sensor, k, method) for method in methods)
    return found


def scenario_name(sensor: str, k: int, method: str) -> str:
    return f"{_SLUG[sensor]}_k{k}_{method}"


class FailedWindows:
    """Copia de un conjunto de test con un sensor imputado en las últimas k filas.

    ``k = 0`` no cambia nada: sirve para comprobar que, sin falla, el pronóstico
    coincide con el normal. Rechaza train y val para no alterar esos bloques.
    """

    def __init__(self, base: WindowSet, sensor: str, k: int, method: str) -> None:
        splits = set(base.index["split"].unique())
        if splits != {"test"}:
            raise ValueError(f"la falla de sensor solo se aplica a test; llegó {sorted(splits)}")
        if sensor not in SENSORS:
            raise ValueError(f"sensor {sensor!r} no se degrada; el contexto queda intacto")
        length = base.prepared.window_length
        if k < 0 or k > length:
            raise ValueError(f"k={k} no cabe en una ventana de {length}")
        if method not in {"last", "mean"}:
            raise ValueError(f"imputación {method!r} no es last ni mean")
        if method == "last" and k >= length:
            raise ValueError("el último valor válido solo se usa si k < L")
        self.base = base
        self.sensor = sensor
        self.k = k
        self.method = method
        self.prepared = base.prepared
        self.horizon = base.horizon
        self.index = base.index

    def __len__(self) -> int:
        return len(self.base)

    @property
    def sample_ids(self) -> np.ndarray:
        return self.base.sample_ids

    def targets(self) -> np.ndarray:
        return self.base.targets()

    def context(self) -> np.ndarray:
        return self.base.context()

    def inputs(self, scaled: bool = True) -> np.ndarray:
        values = np.array(self.base.inputs(scaled=scaled), copy=True)
        if self.k == 0:
            return values
        column = list(INPUTS).index(self.sensor)
        if self.method == "last":
            source = values[:, -self.k - 1, column]
            values[:, -self.k :, column] = source[:, None]
        else:
            values[:, -self.k :, column] = self._fill(scaled)
        return values

    def current_targets(self) -> np.ndarray:
        current = np.array(self.base.current_targets(), copy=True)
        if self.k == 0 or self.sensor not in TARGETS:
            return current
        observed = self.inputs(scaled=False)
        column = list(INPUTS).index(self.sensor)
        current[:, list(TARGETS).index(self.sensor)] = observed[:, -1, column]
        return current

    def _fill(self, scaled: bool) -> float:
        if scaled:
            return 0.0
        scaler = self.prepared.scaler
        return float(scaler.mean[list(scaler.columns).index(self.sensor)])


def _scales(prepared: Prepared) -> dict[str, float]:
    _, scale = target_stats(prepared.scaler)
    return dict(zip(TARGETS, map(float, scale), strict=True))


def _levels(frame: pd.DataFrame, pm10_cutoff: float) -> pd.DataFrame:
    keys = ["model", "horizon", "seed", "sample_id"]
    wide = frame.pivot_table(
        index=keys, columns="target", values=["y_true", "y_pred"], aggfunc="first"
    ).dropna()
    out = wide.index.to_frame(index=False)
    for side, name in (("y_true", "level_true"), ("y_pred", "level_pred")):
        out[name] = risk_level(
            wide[(side, "CO2")].to_numpy(),
            wide[(side, "TVOC")].to_numpy(),
            wide[(side, "PM2.5")].to_numpy(),
            wide[(side, "PM10")].to_numpy(),
            pm10_cutoff,
        )
    return out


def _macro_f1(frame: pd.DataFrame, pm10_cutoff: float) -> float:
    levels = _levels(frame, pm10_cutoff)
    if levels.empty:
        return float("nan")
    return macro_f1(levels["level_true"].to_numpy(), levels["level_pred"].to_numpy())


def degradation_table(
    clean: pd.DataFrame,
    robust: pd.DataFrame,
    scales: dict[str, float],
    pm10_cutoff: float,
) -> pd.DataFrame:
    """MAE y macro-F1 del pronóstico degradado frente al mismo modelo sin falla.

    ``robust`` trae columnas ``sensor``, ``k`` e ``imputation``. Ambas tablas son de test.
    """
    rows = []
    note = public_note(set(robust["model"].astype(str)))
    group_cols = ["model", "horizon", "seed", "sensor", "k", "imputation"]
    for key, group in robust.groupby(group_cols, sort=True):
        model, horizon, seed, sensor, k, method = key
        baseline = clean[
            (clean["model"] == model) & (clean["horizon"] == horizon) & (clean["seed"] == seed)
        ]
        f1 = _macro_f1(group, pm10_cutoff)
        f1_clean = _macro_f1(baseline, pm10_cutoff)
        for target in TARGETS:
            left = group[group["target"] == target]
            right = baseline[baseline["target"] == target]
            merged = left.merge(
                right,
                on=["sample_id", "target"],
                suffixes=("", "_clean"),
            )
            if merged.empty:
                continue
            scale = scales[target]
            err = np.abs(merged["y_true"] - merged["y_pred"])
            err_clean = np.abs(merged["y_true"] - merged["y_pred_clean"])
            raw = mae(merged["y_true"].to_numpy(), merged["y_pred"].to_numpy())
            raw_clean = mae(merged["y_true"].to_numpy(), merged["y_pred_clean"].to_numpy())
            std = float(np.mean(err / scale))
            std_clean = float(np.mean(err_clean / scale))
            rows.append(
                {
                    "model": model,
                    "seed": int(seed),
                    "horizon": int(horizon),
                    "sensor": sensor,
                    "k": int(k),
                    "imputation": method,
                    "target": target,
                    "mae": raw,
                    "mae_clean": raw_clean,
                    "mae_delta": raw - raw_clean,
                    "mae_std": std,
                    "mae_std_clean": std_clean,
                    "mae_std_delta": std - std_clean,
                    "macro_f1": f1,
                    "macro_f1_clean": f1_clean,
                    "macro_f1_delta": f1 - f1_clean,
                    "note": note,
                }
            )
    return pd.DataFrame(rows)


def degradation_figure(table: pd.DataFrame, out: Path) -> Path | None:
    """Degradación en el horizonte foco. Positivo: empeora respecto del modelo intacto."""
    piece = table[table["horizon"] == FOCUS_HORIZON]
    if piece.empty:
        return None
    models = [name for name in (*_LOADABLE, "fusion_kan_gate") if name in set(piece["model"])]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True)
        for row, k in enumerate(FAILURE_ROWS):
            sub = piece[piece["k"] == k]
            _panel(axes[row, 0], sub, models, "mae_std_delta", "Δ MAE estandarizado")
            _panel(axes[row, 1], sub, models, "macro_f1_delta", "Δ macro-F1")
            axes[row, 0].set_ylabel(f"k={k}")
        for ax in axes[1]:
            ax.set_xlabel("Sensor")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
        preliminary = bool(public_note(set(piece["model"].astype(str))))
        title = f"Falla de un sensor en test, h={FOCUS_HORIZON}"
        fig.suptitle(preliminary_title(title, preliminary))
        fig.tight_layout()
        return _save(fig, out)


def _panel(ax, table: pd.DataFrame, models: list[str], column: str, title: str) -> None:
    ax.axhline(0, color="black", linewidth=0.4)
    ax.set_title(title)
    for model in models:
        sub = table[table["model"] == model]
        for method, marker in (("last", "o"), ("mean", "x")):
            curve = sub[sub["imputation"] == method]
            if curve.empty:
                continue
            summary = curve.groupby("sensor")[column].mean().reindex(list(SENSORS))
            ax.plot(
                list(SENSORS),
                summary.to_numpy(),
                marker=marker,
                label=f"{model}, {method}",
            )
    ax.tick_params(axis="x", labelrotation=45)


def _chronos_case(horizon: int, method: str) -> bool:
    """Chronos-2 solo en el horizonte foco con último valor: el barrido completo pasa de 1 h."""
    return horizon == FOCUS_HORIZON and method == "last"


def _load_model(name: str, cfg: ModelConfig, seed: int, horizon: int, windows: WindowSet):
    if name == "persistence":
        from iaq.models.persistence import PersistenceModel

        return PersistenceModel(cfg, seed)
    if name == "lightgbm":
        from iaq.models.lightgbm import LightGBMModel

        model = LightGBMModel(cfg, seed)
        model.load_checkpoint(horizon)
        return model
    if name == "sigkan":
        from iaq.models.sigkan import SigKANModel

        model = SigKANModel(cfg, seed)
        model.load_checkpoint(horizon, windows.prepared.window_length)
        return model
    if name == "chronos":
        from iaq.models.chronos import ChronosModel

        model = ChronosModel(cfg, seed)
        model.fit(windows, windows)  # solo carga Chronos2Pipeline
        return model
    if name == "gnn":
        from iaq.models.gnn import GNNModel

        model = GNNModel(cfg, seed)
        model.load_checkpoint(horizon, windows)
        return model
    raise ValueError(f"modelo {name!r} no entra en la prueba de robustez")


def _jobs(data_cfg: DataConfig, configs_dir: Path, only: str) -> list[tuple[str, int, ModelConfig]]:
    from iaq.config import load_model_config
    from iaq.train import model_seeds

    if only not in _LOADABLE:
        raise ValueError(f"modelo {only!r} no entra en la prueba de robustez")
    cfg = load_model_config(only, configs_dir)
    return [(only, seed, cfg) for seed in model_seeds(cfg, data_cfg)]


def _metadata(model: str, horizon: int, seed: int, sensor: str, k: int, method: str) -> dict:
    from iaq.utils import git_commit, now_iso, trained_by

    return {
        "model": model,
        "horizon": horizon,
        "seed": seed,
        "trained_by": trained_by(),
        "commit": git_commit(),
        "created_at": now_iso(),
        "robustness": True,
        "scenario": scenario_name(sensor, k, method),
        "sensor": sensor,
        "k": k,
        "imputation": method,
        "split": "test",
        "note": _INFERENCE_NOTE,
    }


def _label(frame: pd.DataFrame, sensor: str, k: int, method: str) -> pd.DataFrame:
    labeled = frame.copy()
    labeled["sensor"] = sensor
    labeled["k"] = k
    labeled["imputation"] = method
    return labeled


def _predict_experts(
    data_cfg: DataConfig,
    prepared: Prepared,
    configs_dir: Path,
    only: str,
) -> list[Path]:
    root = data_cfg.path("predictions")
    length = prepared.window_length
    jobs = _jobs(data_cfg, configs_dir, only)
    written: list[Path] = []
    loaded: dict[tuple[str, int, int], object] = {}
    for horizon in data_cfg.horizons:
        windows = prepared.window_set(horizon, "test")
        for sensor, k, method in scenarios(length):
            failed = FailedWindows(windows, sensor, k, method)
            folder = root / "robustness" / scenario_name(sensor, k, method)
            for name, seed, cfg in jobs:
                if name == "chronos" and not _chronos_case(horizon, method):
                    continue
                key = (name, seed, horizon)
                if key not in loaded:
                    try:
                        loaded[key] = _load_model(name, cfg, seed, horizon, windows)
                    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                        print(
                            f"{name} h={horizon} s={seed}: checkpoint no usable, no se reentrena "
                            f"({exc.__class__.__name__})",
                            file=sys.stderr,
                        )
                        loaded[key] = None
                if loaded[key] is None:
                    continue
                frame = loaded[key].predict(failed)
                path = write_predictions(
                    frame, folder, _metadata(name, horizon, seed, sensor, k, method)
                )
                written.append(path)
    return written


def _fuse_robust(
    data_cfg: DataConfig,
    prepared: Prepared,
    configs_dir: Path,
) -> list[Path]:
    from iaq.config import load_model_config
    from iaq.fusion import METHODS, _as_long, _fit_method, load_expert_panel, resolve_experts

    params = load_model_config("fusion", configs_dir).params
    requested = [str(name) for name in params["experts"]]
    root = data_cfg.path("predictions")
    written: list[Path] = []
    fitted: dict[tuple[str, int, int], tuple] = {}
    for sensor, k, method in scenarios(prepared.window_length):
        folder = root / "robustness" / scenario_name(sensor, k, method)
        for horizon in data_cfg.horizons:
            if not _chronos_case(horizon, method):
                continue
            for seed in data_cfg.seeds:
                present, _missing = resolve_experts(
                    root, requested, horizon, seed, allow_missing=True
                )
                if not _experts_ready(folder, present, horizon, seed):
                    continue
                for fusion_method in METHODS:
                    name = f"fusion_{fusion_method}"
                    key = (fusion_method, horizon, seed)
                    if key not in fitted:
                        val = load_expert_panel(prepared, root, present, horizon, seed, "val")
                        fit = _fit_method(fusion_method, val, params, seed, name)
                        fitted[key] = (*fit, present)
                    fusion_fit, fusion_model, experts = fitted[key]
                    panel = load_expert_panel(prepared, folder, experts, horizon, seed, "test")
                    frame = _as_long(
                        panel, fusion_model.predict(panel, fusion_fit), name=name, seed=seed
                    )
                    written.append(
                        write_predictions(
                            frame, folder, _metadata(name, horizon, seed, sensor, k, method)
                        )
                    )
    return written


def _experts_ready(folder: Path, experts: list[str], horizon: int, seed: int) -> bool:
    from iaq.fusion import expert_seed

    return all(
        prediction_path(folder, name, horizon, expert_seed(name, seed)).exists() for name in experts
    )


def _clean_test(root: Path, frames: list[pd.DataFrame]) -> pd.DataFrame:
    index = pd.concat(frames, ignore_index=True)
    keys = index[["model", "horizon", "seed"]].drop_duplicates()
    parts = []
    for model, horizon, seed in keys.itertuples(index=False):
        path = prediction_path(root, str(model), int(horizon), int(seed))
        if not path.exists():
            continue
        frame = read_predictions(path)
        parts.append(frame[frame["split"] == "test"])
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def run_inference(
    data_cfg: DataConfig,
    prepared: Prepared,
    only: str,
    configs_dir: Path = Path("configs"),
) -> list[Path]:
    """Infiere un solo modelo. El proceso no debe cargar LightGBM y torch a la vez."""
    if set(SENSORS) & set(CONTEXT):
        raise ValueError("el contexto no se degrada")
    if only == "fusion":
        return _fuse_robust(data_cfg, prepared, configs_dir)
    return _predict_experts(data_cfg, prepared, configs_dir, only)


def _read_robust(root: Path) -> list[pd.DataFrame]:
    from iaq.results import read_metadata

    frames = []
    for path in sorted((root / "robustness").glob("*/*/h*_s*.parquet")):
        meta = read_metadata(path)
        frames.append(
            _label(read_predictions(path), meta["sensor"], int(meta["k"]), meta["imputation"])
        )
    return frames


def write_robustness_report(data_cfg: DataConfig, prepared: Prepared) -> list[Path]:
    """Tabla y figura públicas a partir de las predicciones ya escritas."""
    labeled = _read_robust(data_cfg.path("predictions"))
    if not labeled:
        raise FileNotFoundError("no hay predicciones en results/predictions/robustness/")
    robust = pd.concat(labeled, ignore_index=True)
    clean = _clean_test(data_cfg.path("predictions"), labeled)
    table = degradation_table(clean, robust, _scales(prepared), data_cfg.risk.pm10_cutoff)
    out = data_cfg.path("tables") / "robustness.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.6g")
    paths = [out]
    figure = degradation_figure(table, data_cfg.path("figures") / "robustness.png")
    if figure is not None:
        paths.append(figure)
    return paths

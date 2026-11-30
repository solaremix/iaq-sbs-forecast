"""LightGBM con features tabulares de la ventana.

Un regresor por objetivo y por horizonte. Las features salen de las 10 entradas ya
escaladas: rezagos, estadísticos de la ventana y el contexto en t. ``deterministic=True``,
``random_state=seed`` y early stopping con validación. El objetivo sigue el modo
``delta`` o ``level`` de `iaq.training`.

Espacio de tuning (val, TPE semilla 0): ``target_mode`` {delta, level},
``learning_rate`` {0.03, 0.05, 0.1}, ``num_leaves`` {15, 31, 63},
``min_child_samples`` {20, 50, 100}.

Requiere el grupo ``models`` y, en macOS, ``brew install libomp``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from iaq.columns import CONTEXT, INPUTS, TARGETS
from iaq.data import WindowSet
from iaq.models.base import ForecastModel
from iaq.training import checkpoint_dir, reconstruct, target_mode, training_targets

_STATS = {
    "mean": lambda x: x.mean(axis=1),
    "std": lambda x: x.std(axis=1),
    "min": lambda x: x.min(axis=1),
    "max": lambda x: x.max(axis=1),
    "last_minus_first": lambda x: x[:, -1, :] - x[:, 0, :],
}


class _SavedBooster:
    """Booster de LightGBM con el mismo ``predict`` que el regresor de sklearn."""

    def __init__(self, path: Path) -> None:
        import lightgbm as lgb

        self._booster = lgb.Booster(model_file=str(path))

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self._booster.predict(features)


def window_features(windows: WindowSet, lags: list[int], stats: list[str]) -> np.ndarray:
    """Matriz (n, p) con rezagos, estadísticos y el contexto escalado en t."""
    values = windows.inputs(scaled=True)
    _, length, _ = values.shape
    parts: list[np.ndarray] = []
    for lag in lags:
        lag = int(lag)
        if lag < 1 or lag > length:
            raise ValueError(f"rezago {lag} no cabe en una ventana de longitud {length}")
        parts.append(values[:, -lag, :])
    for name in stats:
        if name not in _STATS:
            raise ValueError(f"estadístico desconocido {name!r}; válidos: {sorted(_STATS)}")
        parts.append(_STATS[name](values))
    context_at_t = [INPUTS.index(column) for column in CONTEXT]
    parts.append(values[:, -1, context_at_t])
    return np.concatenate(parts, axis=1)


class LightGBMModel(ForecastModel):
    name = "lightgbm"

    @staticmethod
    def suggest(trial, params: dict) -> dict:
        chosen = dict(params)
        chosen["target_mode"] = trial.suggest_categorical("target_mode", ["delta", "level"])
        chosen["learning_rate"] = trial.suggest_categorical("learning_rate", [0.03, 0.05, 0.1])
        chosen["num_leaves"] = trial.suggest_categorical("num_leaves", [15, 31, 63])
        chosen["min_child_samples"] = trial.suggest_categorical("min_child_samples", [20, 50, 100])
        return chosen

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        import lightgbm as lgb

        params = self.config.params
        mode = target_mode(params)
        x_train = window_features(train, params["lags"], params["window_stats"])
        x_val = window_features(val, params["lags"], params["window_stats"])
        y_train = training_targets(train, mode)
        y_val = training_targets(val, mode)
        rounds = int(params.get("early_stopping_rounds", 50))
        self.models_ = []
        scores = []
        folder = checkpoint_dir()
        for j, target in enumerate(TARGETS):
            reg = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=int(params.get("n_estimators", 1000)),
                learning_rate=float(params.get("learning_rate", 0.05)),
                num_leaves=int(params.get("num_leaves", 31)),
                min_child_samples=int(params.get("min_child_samples", 20)),
                random_state=self.seed,
                deterministic=True,
                n_jobs=1,
                verbose=-1,
            )
            reg.fit(
                x_train,
                y_train[:, j],
                eval_X=x_val,
                eval_y=y_val[:, j],
                eval_metric="l1",
                callbacks=[
                    lgb.early_stopping(rounds, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
            filename = f"lightgbm_h{train.horizon}_s{self.seed}_{target}.txt"
            reg.booster_.save_model(str(folder / filename))
            self.models_.append(reg)
            valid = reg.best_score_.get("valid_0", {})
            scores.append(float(next(iter(valid.values()))))
        self.mode_ = mode
        self.best_val_mae_ = float(np.mean(scores))
        self.n_parameters = int(sum(reg.booster_.num_trees() for reg in self.models_))
        self.n_parameters_unit = "trees"
        self.device = "cpu"
        self.library_versions = {"lightgbm": lgb.__version__}

    def load_checkpoint(self, horizon: int) -> None:
        """Carga los boosters ya entrenados. No vuelve a ajustar."""
        from iaq.hparams import resolve_params

        params = resolve_params(self.config.params, horizon)
        self.config = self.config.model_copy(update={"params": params})
        self.mode_ = target_mode(params)
        folder = checkpoint_dir()
        loaded = []
        for target in TARGETS:
            path = folder / f"lightgbm_h{horizon}_s{self.seed}_{target}.txt"
            if not path.exists():
                raise FileNotFoundError(f"no hay checkpoint {path.name}; no se reentrena")
            loaded.append(_SavedBooster(path))
        expected = (
            len(params["lags"]) * len(INPUTS)
            + len(params["window_stats"]) * len(INPUTS)
            + len(CONTEXT)
        )
        found = loaded[0]._booster.num_feature()
        if found != expected:
            raise ValueError(
                f"checkpoint h={horizon} tiene {found} features y la config arma {expected}"
            )
        self.models_ = loaded
        self.device = "cpu"

    def predict_array(self, windows: WindowSet) -> np.ndarray:
        params = self.config.params
        features = window_features(windows, params["lags"], params["window_stats"])
        output = np.column_stack([reg.predict(features) for reg in self.models_])
        return reconstruct(windows, output, self.mode_)

    def predict(self, windows: WindowSet) -> pd.DataFrame:
        return self._to_long(windows, self.predict_array(windows))

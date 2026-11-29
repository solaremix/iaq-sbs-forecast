"""Chronos-2 zero-shot (chronos-forecasting 2.3.x).

``fit`` solo carga ``Chronos2Pipeline``. El contexto de cada ventana son las L filas
de los 4 objetivos, en el orden de las filas (el índice sintético regular: la API
``predict`` no recibe marcas de tiempo). Las otras 6 entradas van como covariables
pasadas. ``future_covariates: false`` es el resultado principal; ``true`` repite el
contexto del tramo (constante) en t + 1 … t + h y queda como ablación.

``predict`` devuelve ``(n_variates, n_quantiles, prediction_length)`` con cuantiles
``[0.1, …, 0.9]``. Se toma el cuantil 0.5 en el paso h. Semilla única.

``target_mode`` se fija en ``level``: el modelo pronostica la serie que se le da y no
se entrena un residuo. ``standardize: true`` pasa la ventana por el escalador de train
y desescala la mediana; es la única elección que se tunear (2 trials).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from iaq.columns import CONTEXT, INPUTS, TARGETS
from iaq.data import WindowSet
from iaq.models.base import ForecastModel
from iaq.training import reconstruct, resolve_device

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
_COVARIATES = [column for column in INPUTS if column not in TARGETS]


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def median_at_horizon(pred, horizon: int) -> np.ndarray:
    """Cuantil 0.5 en el paso ``horizon`` de un tensor (variables, cuantiles, pasos)."""
    array = _as_numpy(pred)
    if array.ndim != 3:
        raise ValueError(
            f"Chronos devolvió forma {array.shape}; se esperaba (variables, cuantiles, pasos)"
        )
    quantile = QUANTILES.index(0.5) if array.shape[1] == len(QUANTILES) else array.shape[1] // 2
    return array[:, quantile, horizon - 1]


class ChronosModel(ForecastModel):
    name = "chronos"
    pipeline = None

    @staticmethod
    def suggest(trial, params: dict) -> dict:
        chosen = dict(params)
        chosen["target_mode"] = "level"
        chosen["future_covariates"] = False
        chosen["standardize"] = trial.suggest_categorical("standardize", [False, True])
        return chosen

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        del train, val
        params = self.config.params
        if params.get("target_mode", "level") != "level":
            raise ValueError("Chronos-2 es zero-shot y solo admite target_mode=level")
        device = resolve_device(str(params.get("device", "auto")))
        if self.pipeline is None:
            from chronos import Chronos2Pipeline

            self.pipeline = Chronos2Pipeline.from_pretrained(
                params.get("model_id", "amazon/chronos-2"),
                device_map=device,
            )
            self.n_parameters = _count_parameters(self.pipeline)
        else:
            self.n_parameters = 0
        self.mode_ = "level"
        self.device = device
        self.n_parameters_unit = "weights"
        self.best_val_mae_ = None
        self.library_versions = _versions()
        if device == "mps":
            self.determinism_note = (
                "Chronos-2 en MPS sigue el device_map de transformers; la mediana no se reentrena."
            )

    def predict_array(self, windows: WindowSet) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Chronos no está cargado; llama fit antes de predict")
        params = self.config.params
        standardize = bool(params.get("standardize", False))
        values = windows.inputs(scaled=standardize)
        horizon = windows.horizon
        future = bool(params.get("future_covariates", False))
        batch_size = int(params.get("batch_size", 256))
        target_idx = [INPUTS.index(column) for column in TARGETS]
        cov_idx = [INPUTS.index(column) for column in _COVARIATES]
        inputs = [
            _item(values[i], target_idx, cov_idx, horizon, future) for i in range(len(values))
        ]
        forecasts = self.pipeline.predict(inputs, prediction_length=horizon, batch_size=batch_size)
        if len(forecasts) != len(values):
            raise RuntimeError(
                f"Chronos devolvió {len(forecasts)} series para {len(values)} ventanas"
            )
        median = np.stack([median_at_horizon(forecast, horizon) for forecast in forecasts])
        return reconstruct(windows, median, "level") if standardize else median

    def predict(self, windows: WindowSet) -> pd.DataFrame:
        return self._to_long(windows, self.predict_array(windows))


def _item(
    window: np.ndarray,
    target_idx: list[int],
    cov_idx: list[int],
    horizon: int,
    future: bool,
) -> dict:
    past = {
        INPUTS[index]: np.ascontiguousarray(window[:, index], dtype=np.float32) for index in cov_idx
    }
    item = {
        "target": np.ascontiguousarray(window[:, target_idx].T, dtype=np.float32),
        "past_covariates": past,
    }
    if future:
        item["future_covariates"] = {
            name: np.full(horizon, past[name][-1], dtype=np.float32) for name in CONTEXT
        }
    return item


def _count_parameters(pipeline) -> int:
    module = getattr(pipeline, "model", None)
    parameters = getattr(module, "parameters", None)
    if parameters is None:
        return 0
    return int(sum(parameter.numel() for parameter in parameters()))


def _versions() -> dict[str, str]:
    import importlib

    versions = {}
    for name in ("chronos", "torch"):
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", "unknown")
    return versions

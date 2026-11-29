"""Interfaz común de los modelos (expertos y baselines)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
import pandas as pd

from iaq.columns import TARGETS
from iaq.config import ModelConfig
from iaq.data import WindowSet
from iaq.results import to_frame


class ForecastModel(ABC):
    """Pronostica los 4 objetivos en t + h a partir de la ventana [t − L + 1, t].

    Contrato:

    * ``fit(train, val)`` solo puede usar ventanas de train y val (val para early stopping o
      selección). Nunca recibe test.
    * ``predict(windows)`` devuelve un DataFrame en el formato fijo de `iaq.results`, en
      escala original. Use ``self._to_long`` para construirlo.
    * El modelo ve solo las 10 entradas de `iaq.columns.INPUTS`; nunca `Level` ni `Risk`.
    """

    name: ClassVar[str]

    def __init__(self, config: ModelConfig, seed: int = 0) -> None:
        if config.name != self.name:
            raise ValueError(f"config de {config.name!r} pasada a {self.name!r}")
        self.config = config
        self.seed = seed

    @abstractmethod
    def fit(self, train: WindowSet, val: WindowSet) -> None: ...

    @abstractmethod
    def predict(self, windows: WindowSet) -> pd.DataFrame: ...

    def _to_long(self, windows: WindowSet, y_pred: np.ndarray) -> pd.DataFrame:
        """Convierte un arreglo (n, 4) de pronósticos al formato largo fijo."""
        y_pred = np.asarray(y_pred, dtype=np.float64)
        if y_pred.shape != (len(windows), len(TARGETS)):
            raise ValueError(f"y_pred debe tener forma {(len(windows), len(TARGETS))}")
        y_true = windows.targets()
        idx = windows.index
        parts = [
            to_frame(
                sample_id=idx["sample_id"].to_numpy(),
                segment_id=idx["segment_id"].to_numpy(),
                split=idx["split"].to_numpy(),
                target=[target] * len(idx),
                horizon=windows.horizon,
                seed=self.seed,
                model=self.name,
                y_true=y_true[:, j],
                y_pred=y_pred[:, j],
            )
            for j, target in enumerate(TARGETS)
        ]
        return pd.concat(parts, ignore_index=True)


class StubModel(ForecastModel):
    """Modelo con interfaz definida y diseño documentado, aún sin implementar."""

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        raise NotImplementedError(f"{self.name}: pendiente (ver docstring de {type(self)!r})")

    def predict(self, windows: WindowSet) -> pd.DataFrame:
        raise NotImplementedError(f"{self.name}: pendiente (ver docstring de {type(self)!r})")

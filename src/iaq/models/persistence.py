"""Baseline de persistencia: ŷ(t + h) = y(t)."""

from __future__ import annotations

import pandas as pd

from iaq.data import WindowSet
from iaq.models.base import ForecastModel


class PersistenceModel(ForecastModel):
    """Repite el último valor observado de cada objetivo. Determinista: solo semilla 0.

    Es la referencia del skill: skill = 1 − MAE_modelo / MAE_persistencia.
    """

    name = "persistence"

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        """No tiene parámetros."""

    def predict(self, windows: WindowSet) -> pd.DataFrame:
        return self._to_long(windows, windows.current_targets())

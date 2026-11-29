"""Fusión de expertos (STUB).

Los expertos son SigKAN, GNN y Chronos-2. Toda fusión se ajusta SOLO con las predicciones
de validación de los expertos (``results/predictions/{experto}/…``, ``split == "val"``) y
escribe sus predicciones de val y test en el formato fijo de `iaq.results` con
``model = "fusion_<método>"``. Diseño previsto (Fase 2):

* `WeightedAverageFusion`: pesos no negativos que suman 1 por objetivo y horizonte,
  ajustados minimizando el MAE de validación.
* `RidgeStackingFusion`: regresión ridge (``params.ridge_alpha``) de las predicciones de los
  expertos al valor real, por objetivo y horizonte.
* `KANGateFusion`: compuerta contextual mini-KAN (``pykan``) que recibe People density,
  ventilación normal, ventilación natural y puerta en t y devuelve pesos softmax sobre
  los expertos; ŷ = Σ_k w_k(contexto) · ŷ_k. Los pesos aprendidos se guardan para
  interpretar qué experto domina en cada contexto.
"""

from __future__ import annotations

import pandas as pd


class _FusionStub:
    name: str

    def fit(self, val_predictions: pd.DataFrame, context: pd.DataFrame) -> None:
        raise NotImplementedError(f"{self.name}: pendiente (ver docstring de iaq.fusion)")

    def predict(self, predictions: pd.DataFrame, context: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError(f"{self.name}: pendiente (ver docstring de iaq.fusion)")


class WeightedAverageFusion(_FusionStub):
    name = "fusion_weighted"


class RidgeStackingFusion(_FusionStub):
    name = "fusion_ridge"


class KANGateFusion(_FusionStub):
    name = "fusion_kan_gate"

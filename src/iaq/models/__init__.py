"""Registro de modelos. Torch, Keras y Chronos se importan dentro de fit y predict."""

from __future__ import annotations

from iaq.models.base import ForecastModel, StubModel
from iaq.models.chronos import ChronosModel
from iaq.models.gnn import GNNModel
from iaq.models.lightgbm import LightGBMModel
from iaq.models.persistence import PersistenceModel
from iaq.models.sigkan import SigKANModel

MODELS: dict[str, type[ForecastModel]] = {
    m.name: m for m in (PersistenceModel, LightGBMModel, SigKANModel, GNNModel, ChronosModel)
}


def get_model_class(name: str) -> type[ForecastModel]:
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"modelo desconocido {name!r}; disponibles: {sorted(MODELS)}") from None


__all__ = ["MODELS", "ForecastModel", "StubModel", "get_model_class"]

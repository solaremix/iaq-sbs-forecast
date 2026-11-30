from __future__ import annotations

import os
from pathlib import Path

# SigKAN importa Keras. Sin esto, Keras pide TensorFlow, que no es dependencia.
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KERAS_TORCH_DEVICE", "cpu")
# LightGBM y PyTorch traen cada uno su OpenMP. En macOS, entrenar los dos en el
# mismo proceso aborta si OpenMP queda con varios hilos. El CLI entrena un modelo
# por proceso, así que esto solo afecta a pytest.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

from iaq.columns import RAW_COLUMNS
from iaq.config import DataConfig, PathsConfig

ROOT = Path(__file__).resolve().parents[1]
RAW_DATASET = ROOT / "data" / "raw" / "dataset.csv"

#: Variables de la máquina (vienen de .env) que no deben cambiar el resultado de un test.
MACHINE_ENV = (
    "IAQ_TRAINED_BY",
    "IAQ_ALLOWED_MODELS",
    "IAQ_PREDICTIONS_REPO",
    "NOTION_TOKEN",
    "NOTION_RUNS_DATABASE_ID",
)


@pytest.fixture(autouse=True)
def _isolate_machine_env(tmp_path, monkeypatch):
    for name in MACHINE_ENV:
        monkeypatch.delenv(name, raising=False)
    # Los expertos de prueba guardan pesos. Sin esto pisan checkpoints/ de las corridas reales.
    monkeypatch.setenv("IAQ_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))


def make_raw(segment_lengths: list[int], seed: int = 0) -> pd.DataFrame:
    """Dataset sintético con tramos de las longitudes dadas (contexto distinto por tramo)."""
    rng = np.random.default_rng(seed)
    n = sum(segment_lengths)
    seg = np.repeat(np.arange(len(segment_lengths)), segment_lengths)
    df = pd.DataFrame(
        {
            "Temperature": rng.normal(24, 1, n).round(2),
            "CO2": rng.integers(400, 1200, n),
            "TVOC": rng.integers(0, 800, n),
            "Humidity": rng.normal(40, 5, n).round(2),
            "People": 5 + (seg % 3),
            "PM2.5": rng.integers(0, 30, n),
            "PM10": rng.integers(0, 60, n),
            "People density": (0.05 * (seg % 3 + 1)).round(2),
            "Normal ventilation": seg % 2,
            "Natural ventilation": (seg // 2) % 2,
            "Door open": (seg // 4) % 2,
            "Level": 1,
            "Risk": "Low",
        }
    )
    df.index = pd.RangeIndex(n, name="sample_id")
    return df[list(RAW_COLUMNS)]


def make_cfg(tmp_path: Path | None = None, **overrides) -> DataConfig:
    base = tmp_path or Path("/nonexistent")
    params = {
        "sha256": "0" * 64,
        "window_length": 5,
        "horizons": (1, 3),
        "seeds": (0,),
        "paths": PathsConfig(
            raw=base / "raw.csv",
            processed=base / "processed",
            predictions=base / "predictions",
            tables=base / "tables",
            figures=base / "figures",
        ),
    }
    params.update(overrides)
    return DataConfig(**params)


@pytest.fixture
def synthetic_raw() -> pd.DataFrame:
    # tramos largos (divididos), medianos y cortos (solo-train), incluido uno de 1 fila
    return make_raw([200, 120, 30, 1, 80, 9, 300])


@pytest.fixture
def cfg(tmp_path) -> DataConfig:
    return make_cfg(tmp_path)

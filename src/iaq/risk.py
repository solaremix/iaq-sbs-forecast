"""Regla de riesgo de Síndrome del Edificio Enfermo (SBS).

Nivel = máximo de las categorías de cada contaminante:

============  =======================================================
CO2 (ppm)     < 800 → 1;  800–999 → 2;  ≥ 1000 → 3
TVOC (ppb)    < 65 → 1;  65–220 → 2;  221–660 → 3;  ≥ 661 → 4
PM2.5 (µg/m³) < 16 → 1;  ≥ 16 → 2
PM10 (µg/m³)  < corte → 1;  ≥ corte → 3   (corte por defecto 40)
============  =======================================================

Niveles: 1 = Low, 2 = Moderate, 3 = High, 4 = Very High. "Alto" = niveles 3–4.

Los umbrales se aplican como límites inferiores de cada categoría (``x >= 221`` → TVOC 3), de
modo que un pronóstico continuo como 220.4 ppb cae en la categoría 2. En valores enteros
equivale exactamente a la tabla. Los pronósticos no se redondean.

El riesgo SIEMPRE se calcula a partir de concentraciones (reales o pronosticadas);
`Level` y `Risk` nunca son entradas ni objetivos de un modelo.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

LEVEL_NAMES: Final[dict[int, str]] = {1: "Low", 2: "Moderate", 3: "High", 4: "Very High"}
LEVELS: Final[tuple[int, ...]] = (1, 2, 3, 4)
HIGH_THRESHOLD: Final[int] = 3
DEFAULT_PM10_CUTOFF: Final[float] = 40.0


def _categorize(x: np.ndarray, lower_bounds: list[float], values: list[int]) -> np.ndarray:
    """`values[i]` para `lower_bounds[i-1] <= x < lower_bounds[i]`."""
    x = np.asarray(x, dtype=np.float64)
    if np.isnan(x).any():
        raise ValueError("no se puede calcular el riesgo con valores NaN")
    return np.asarray(values)[np.searchsorted(lower_bounds, x, side="right")]


def co2_level(x: np.ndarray) -> np.ndarray:
    return _categorize(x, [800, 1000], [1, 2, 3])


def tvoc_level(x: np.ndarray) -> np.ndarray:
    return _categorize(x, [65, 221, 661], [1, 2, 3, 4])


def pm25_level(x: np.ndarray) -> np.ndarray:
    return _categorize(x, [16], [1, 2])


def pm10_level(x: np.ndarray, cutoff: float = DEFAULT_PM10_CUTOFF) -> np.ndarray:
    return _categorize(x, [cutoff], [1, 3])


def risk_level(
    co2: np.ndarray,
    tvoc: np.ndarray,
    pm25: np.ndarray,
    pm10: np.ndarray,
    pm10_cutoff: float = DEFAULT_PM10_CUTOFF,
) -> np.ndarray:
    """Nivel de riesgo (1–4) = máximo de las categorías de los 4 contaminantes."""
    return np.max(
        np.stack(
            [co2_level(co2), tvoc_level(tvoc), pm25_level(pm25), pm10_level(pm10, pm10_cutoff)]
        ),
        axis=0,
    )


def risk_level_frame(df: pd.DataFrame, pm10_cutoff: float = DEFAULT_PM10_CUTOFF) -> np.ndarray:
    """Igual que `risk_level` pero a partir de un DataFrame con columnas CO2, TVOC, PM2.5, PM10."""
    return risk_level(df["CO2"], df["TVOC"], df["PM2.5"], df["PM10"], pm10_cutoff)


def is_high(level: np.ndarray) -> np.ndarray:
    """Riesgo alto: niveles 3 (High) y 4 (Very High)."""
    return np.asarray(level) >= HIGH_THRESHOLD

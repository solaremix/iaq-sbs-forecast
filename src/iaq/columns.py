"""Columnas del dataset y roles fijados por el protocolo de datos.

Estas listas no son configurables: cambiarlas cambia el problema experimental.
"""

from typing import Final

RAW_COLUMNS: Final[tuple[str, ...]] = (
    "Temperature",
    "CO2",
    "TVOC",
    "Humidity",
    "People",
    "PM2.5",
    "PM10",
    "People density",
    "Normal ventilation",
    "Natural ventilation",
    "Door open",
    "Level",
    "Risk",
)

#: Objetivos de pronóstico (en t + h). También son entradas.
TARGETS: Final[tuple[str, ...]] = ("CO2", "TVOC", "PM2.5", "PM10")

#: Las 10 entradas de todo modelo. `People` se descarta (redundante con `People density`).
INPUTS: Final[tuple[str, ...]] = (
    *TARGETS,
    "Temperature",
    "Humidity",
    "People density",
    "Normal ventilation",
    "Natural ventilation",
    "Door open",
)

#: Variables de contexto: definen los tramos y alimentan la compuerta de la fusión.
CONTEXT: Final[tuple[str, ...]] = (
    "People density",
    "Normal ventilation",
    "Natural ventilation",
    "Door open",
)

#: Un tramo = filas consecutivas con los mismos valores en estas columnas.
SEGMENT_KEYS: Final[tuple[str, ...]] = ("People", *CONTEXT)

#: Etiquetas de riesgo: NUNCA son entradas ni objetivos de un modelo.
LABELS: Final[tuple[str, ...]] = ("Level", "Risk")

SPLITS: Final[tuple[str, ...]] = ("train", "val", "test")

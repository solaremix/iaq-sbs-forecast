"""Formato fijo de predicciones (largo, Parquet) validado con pandera al escribir y al leer.

Ruta: ``results/predictions/{model}/h{h}_s{seed}.parquet``. Todo modelo, incluida la
fusión, escribe en este formato. Columnas, en este orden:

* ``sample_id``  índice de la fila t en el CSV original
* ``segment_id`` tramo de la fila t
* ``split``      train / val / test
* ``target``     CO2 / TVOC / PM2.5 / PM10
* ``horizon``    h (filas)
* ``seed``       semilla
* ``model``      nombre del modelo
* ``y_true``     valor real en t + h (escala original)
* ``y_pred``     pronóstico de t + h (escala original)

Los metadatos de la corrida (quién entrenó, commit, fecha) van en los metadatos del archivo
Parquet bajo la clave ``iaq``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pyarrow as pa_arrow
import pyarrow.parquet as pq

from iaq.columns import SPLITS, TARGETS

COLUMNS: tuple[str, ...] = (
    "sample_id",
    "segment_id",
    "split",
    "target",
    "horizon",
    "seed",
    "model",
    "y_true",
    "y_pred",
)
KEY: list[str] = ["sample_id", "target", "horizon", "seed", "model"]
EXPERTS = frozenset({"sigkan", "gnn", "chronos"})


PRELIMINARY_NOTE = "PRELIMINAR: sin GNN"


def preliminary_title(title: str, preliminary: bool) -> str:
    return f"PRELIMINAR (sin GNN) — {title}" if preliminary else title


def experts_complete(models) -> bool:
    """Verdadero solo con SigKAN, la GNN y Chronos-2. Hasta entonces las tablas son preliminares."""
    return {str(name) for name in models} >= EXPERTS


_MODEL_NAME = r"^[a-z0-9][a-z0-9_\-]*$"
_META_KEY = b"iaq"
_FINITE = pa.Check(np.isfinite, error="valores finitos (sin NaN ni inf)")

PREDICTIONS_SCHEMA = pa.DataFrameSchema(
    {
        "sample_id": pa.Column("int64", pa.Check.ge(0)),
        "segment_id": pa.Column("int64", pa.Check.ge(0)),
        "split": pa.Column(str, pa.Check.isin(SPLITS)),
        "target": pa.Column(str, pa.Check.isin(TARGETS)),
        "horizon": pa.Column("int64", pa.Check.gt(0)),
        "seed": pa.Column("int64", pa.Check.ge(0)),
        "model": pa.Column(str, pa.Check.str_matches(_MODEL_NAME)),
        "y_true": pa.Column("float64", _FINITE),
        "y_pred": pa.Column("float64", _FINITE),
    },
    strict=True,
    ordered=True,
    unique=KEY,
    coerce=False,
    name="predictions",
)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    return PREDICTIONS_SCHEMA.validate(df.reset_index(drop=True), lazy=True)


def prediction_path(root: Path, model: str, horizon: int, seed: int) -> Path:
    return root / model / f"h{horizon}_s{seed}.parquet"


def _single(df: pd.DataFrame, col: str) -> Any:
    vals = df[col].unique()
    if len(vals) != 1:
        raise ValueError(f"un archivo de predicciones debe tener un solo {col}; hay {list(vals)}")
    return vals[0]


def to_frame(
    *,
    sample_id,
    segment_id,
    split,
    target,
    horizon: int,
    seed: int,
    model: str,
    y_true,
    y_pred,
) -> pd.DataFrame:
    """Construye un DataFrame en el formato fijo con los dtypes correctos."""
    df = pd.DataFrame(
        {
            "sample_id": pd.Series(sample_id, dtype="int64"),
            "segment_id": pd.Series(segment_id, dtype="int64"),
            "split": pd.Series(split, dtype=str),
            "target": pd.Series(target, dtype=str),
            "horizon": horizon,
            "seed": seed,
            "model": model,
            "y_true": pd.Series(y_true, dtype="float64"),
            "y_pred": pd.Series(y_pred, dtype="float64"),
        }
    )
    df["horizon"] = df["horizon"].astype("int64")
    df["seed"] = df["seed"].astype("int64")
    df["model"] = df["model"].astype(str)
    return df[list(COLUMNS)]


def write_predictions(df: pd.DataFrame, root: Path, metadata: dict[str, Any] | None = None) -> Path:
    """Valida y escribe un archivo (un modelo, un horizonte, una semilla)."""
    df = validate(df)
    model, horizon, seed = _single(df, "model"), _single(df, "horizon"), _single(df, "seed")
    path = prediction_path(root, str(model), int(horizon), int(seed))
    path.parent.mkdir(parents=True, exist_ok=True)
    sort_cols = ["split", "target", "sample_id"]
    df = df.sort_values(sort_cols, kind="stable").reset_index(drop=True)
    table = pa_arrow.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[_META_KEY] = json.dumps(metadata or {}, ensure_ascii=False).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)
    return path


def read_metadata(path: Path) -> dict[str, Any]:
    meta = pq.read_schema(path).metadata or {}
    return json.loads(meta.get(_META_KEY, b"{}"))


_FILE_RE = re.compile(r"^h(\d+)_s(\d+)\.parquet$")


def list_prediction_files(root: Path, model: str | None = None) -> list[Path]:
    """Parquets de pronóstico. ``robustness/`` no entra: evaluate, DM y Notion lo ignoran."""
    if not root.exists():
        return []
    pattern = f"{model}/h*_s*.parquet" if model else "*/h*_s*.parquet"
    return sorted(
        path
        for path in root.glob(pattern)
        if _FILE_RE.match(path.name) and "robustness" not in path.parts
    )


def read_predictions(path: Path) -> pd.DataFrame:
    df = validate(pd.read_parquet(path))
    m = _FILE_RE.match(path.name)
    if m is None:
        raise ValueError(f"nombre de archivo inválido: {path}")
    expected = (path.parent.name, int(m.group(1)), int(m.group(2)))
    actual = (_single(df, "model"), int(_single(df, "horizon")), int(_single(df, "seed")))
    if actual != expected:
        raise ValueError(f"{path}: contenido {actual} no coincide con la ruta {expected}")
    return df


def read_all_predictions(root: Path, model: str | None = None) -> pd.DataFrame:
    files = list_prediction_files(root, model)
    if not files:
        raise FileNotFoundError(f"no hay predicciones en {root}")
    return validate(pd.concat([read_predictions(p) for p in files], ignore_index=True))

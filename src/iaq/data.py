"""Pipeline de datos sin fuga: tramos, split cronológico, ventanas y escalador.

Reglas (ver CLAUDE.md):

* El orden de las filas del CSV es el orden temporal: nunca se ordena, baraja ni deduplica.
* Un tramo = filas consecutivas con los mismos valores en `SEGMENT_KEYS`.
* Split cronológico dentro de cada tramo de `n` filas::

      c1 = floor(train · n)           c2 = floor((train + val) · n)
      train = [0, c1)   val = [c1 + gap, c2)   test = [c2 + gap, n)

  Las `gap` filas se descartan al inicio de val y de test. Un tramo se divide solo si val
  y test (sin el hueco) tienen cada uno >= L + h_max filas, es decir, al menos una ventana
  para todos los horizontes; si no, el tramo completo va a train. Así el conjunto de tramos
  divididos es el mismo para todos los horizontes.
* Ventana con índice `t`: entrada = filas [t − L + 1, t], objetivo = fila t + h. Entrada y
  objetivo caen completos dentro de un mismo bloque (nunca cruzan tramos ni bloques).
* El escalador se ajusta solo con filas de train.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iaq.columns import CONTEXT, INPUTS, RAW_COLUMNS, SEGMENT_KEYS, SPLITS, TARGETS
from iaq.config import DataConfig, SplitConfig
from iaq.utils import sha256_file

GAP = "gap"
BLOCKS = (*SPLITS, GAP)


class DataIntegrityError(RuntimeError):
    """El dataset o los artefactos procesados no son los esperados."""


# --------------------------------------------------------------------------- carga


def load_raw(path: Path, expected_sha256: str | None = None) -> pd.DataFrame:
    """Lee el CSV original respetando el orden de filas. El índice es `sample_id`."""
    if not path.exists():
        raise FileNotFoundError(f"no existe {path}; copia el dataset ahí (ver README)")
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise DataIntegrityError(
                f"SHA-256 de {path} no coincide:\n  esperado {expected_sha256}\n  obtenido {actual}"
            )
    df = pd.read_csv(path)
    if tuple(df.columns) != RAW_COLUMNS:
        raise DataIntegrityError(f"columnas inesperadas: {list(df.columns)}")
    if df.isna().to_numpy().any():
        raise DataIntegrityError("el dataset tiene valores nulos")
    df.index = pd.RangeIndex(len(df), name="sample_id")
    return df


# --------------------------------------------------------------------------- tramos


def compute_segments(df: pd.DataFrame) -> np.ndarray:
    """`segment_id` (0, 1, 2, ...) por fila: cambia cuando cambia alguna de `SEGMENT_KEYS`."""
    keys = df[list(SEGMENT_KEYS)]
    changed = keys.ne(keys.shift()).any(axis=1).to_numpy(copy=True)
    changed[0] = True
    return np.cumsum(changed) - 1


@dataclass(frozen=True)
class SegmentSplit:
    """Bloques de un tramo en índices globales de fila, intervalos [start, stop)."""

    segment_id: int
    start: int
    stop: int
    divided: bool
    blocks: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return self.stop - self.start


def _floor_frac(frac: float, n: int) -> int:
    # round() evita que 0.7 + 0.15 = 0.8499999… pierda una fila por error de coma flotante.
    return math.floor(round(frac * n, 9))


def split_segment(
    segment_id: int,
    start: int,
    stop: int,
    *,
    window_length: int,
    max_horizon: int,
    split: SplitConfig,
    gap: int,
) -> SegmentSplit:
    n = stop - start
    c1 = start + _floor_frac(split.train, n)
    c2 = start + _floor_frac(split.train + split.val, n)
    val = (c1 + gap, c2)
    test = (c2 + gap, stop)
    min_len = window_length + max_horizon
    if val[1] - val[0] >= min_len and test[1] - test[0] >= min_len:
        return SegmentSplit(
            segment_id, start, stop, True, {"train": (start, c1), "val": val, "test": test}
        )
    return SegmentSplit(segment_id, start, stop, False, {"train": (start, stop)})


def split_all_segments(segment_ids: np.ndarray, cfg: DataConfig) -> list[SegmentSplit]:
    bounds = np.flatnonzero(np.diff(segment_ids)) + 1
    starts = np.concatenate([[0], bounds])
    stops = np.concatenate([bounds, [len(segment_ids)]])
    return [
        split_segment(
            int(segment_ids[a]),
            int(a),
            int(b),
            window_length=cfg.window_length,
            max_horizon=cfg.max_horizon,
            split=cfg.split,
            gap=cfg.effective_gap,
        )
        for a, b in zip(starts, stops, strict=True)
    ]


def row_blocks(segments: list[SegmentSplit], n_rows: int) -> np.ndarray:
    """Bloque de cada fila: train / val / test / gap."""
    out = np.full(n_rows, GAP, dtype=object)
    for seg in segments:
        for name, (a, b) in seg.blocks.items():
            out[a:b] = name
    return out


# --------------------------------------------------------------------------- ventanas


def build_windows(segments: list[SegmentSplit], window_length: int, horizon: int) -> pd.DataFrame:
    """Índice de ventanas: una fila por `t` válido, con su tramo y split."""
    parts = []
    for seg in segments:
        for name, (a, b) in seg.blocks.items():
            t = np.arange(a + window_length - 1, b - horizon)
            if t.size:
                parts.append(
                    pd.DataFrame({"sample_id": t, "segment_id": seg.segment_id, "split": name})
                )
    if not parts:
        return pd.DataFrame(
            {
                "sample_id": pd.Series(dtype="int64"),
                "segment_id": pd.Series(dtype="int64"),
                "split": pd.Series(dtype="object"),
            }
        )
    out = pd.concat(parts, ignore_index=True)
    out["sample_id"] = out["sample_id"].astype("int64")
    out["segment_id"] = out["segment_id"].astype("int64")
    return out


# --------------------------------------------------------------------------- escalador


@dataclass
class Scaler:
    """Estandarización por columna (media y desviación poblacional) ajustada solo con train."""

    columns: list[str]
    mean: list[float]
    scale: list[float]

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: tuple[str, ...] = INPUTS) -> Scaler:
        values = df[list(columns)].to_numpy(dtype=np.float64)
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std[std == 0] = 1.0
        return cls(list(columns), mean.tolist(), std.tolist())

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        values = df[self.columns].to_numpy(dtype=np.float64)
        return (values - np.asarray(self.mean)) / np.asarray(self.scale)

    def inverse_transform(self, values: np.ndarray, columns: list[str] | None = None) -> np.ndarray:
        idx = [self.columns.index(c) for c in (columns or self.columns)]
        return values * np.asarray(self.scale)[idx] + np.asarray(self.mean)[idx]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Scaler:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- preparación


@dataclass
class Prepared:
    """Todo lo que `prepare` produce. Los modelos lo consumen vía `window_set`."""

    raw: pd.DataFrame
    rows: pd.DataFrame  # índice sample_id; columnas segment_id, block
    segments: list[SegmentSplit]
    windows: dict[int, pd.DataFrame]
    scaler: Scaler
    report: dict[str, Any]
    window_length: int

    def window_set(self, horizon: int, split: str | tuple[str, ...]) -> WindowSet:
        if horizon not in self.windows:
            raise KeyError(f"horizonte {horizon} no preparado; disponibles {sorted(self.windows)}")
        splits = (split,) if isinstance(split, str) else split
        idx = self.windows[horizon]
        idx = idx[idx["split"].isin(splits)].reset_index(drop=True)
        return WindowSet(self, horizon, idx)


@dataclass
class WindowSet:
    """Conjunto de ventanas para un horizonte. Construye arreglos bajo demanda."""

    prepared: Prepared
    horizon: int
    index: pd.DataFrame  # sample_id, segment_id, split

    def __len__(self) -> int:
        return len(self.index)

    @property
    def sample_ids(self) -> np.ndarray:
        return self.index["sample_id"].to_numpy()

    def inputs(self, scaled: bool = True) -> np.ndarray:
        """Arreglo (n, L, 10) con las filas [t − L + 1, t] de las 10 entradas."""
        L = self.prepared.window_length
        if scaled:
            values = self.prepared.scaler.transform(self.prepared.raw)
        else:
            values = self.prepared.raw[list(INPUTS)].to_numpy(dtype=np.float64)
        view = np.lib.stride_tricks.sliding_window_view(values, L, axis=0)  # (N-L+1, 10, L)
        return np.ascontiguousarray(view[self.sample_ids - L + 1].transpose(0, 2, 1))

    def targets(self) -> np.ndarray:
        """Valores reales (escala original) de los 4 objetivos en t + h: (n, 4)."""
        raw = self.prepared.raw[list(TARGETS)].to_numpy(dtype=np.float64)
        return raw[self.sample_ids + self.horizon]

    def current_targets(self) -> np.ndarray:
        """Valores (escala original) de los 4 objetivos en t: (n, 4)."""
        raw = self.prepared.raw[list(TARGETS)].to_numpy(dtype=np.float64)
        return raw[self.sample_ids]

    def context(self) -> np.ndarray:
        """Variables de contexto en t (sin escalar): (n, 4)."""
        return self.prepared.raw[list(CONTEXT)].to_numpy(dtype=np.float64)[self.sample_ids]


def build_report(
    raw: pd.DataFrame,
    rows: pd.DataFrame,
    segments: list[SegmentSplit],
    windows: dict[int, pd.DataFrame],
    cfg: DataConfig,
) -> dict[str, Any]:
    divided = [s for s in segments if s.divided]
    train_only = [s for s in segments if not s.divided]
    rows_per_split = {b: int((rows["block"] == b).sum()) for b in BLOCKS}
    win_counts = {
        f"h{h}": {s: int((w["split"] == s).sum()) for s in SPLITS} for h, w in windows.items()
    }
    return {
        "fingerprint": cfg.fingerprint(),
        "sha256": cfg.sha256,
        "n_rows": len(raw),
        "n_segments": len(segments),
        "window_length": cfg.window_length,
        "horizons": list(cfg.horizons),
        "gap": cfg.effective_gap,
        "split": cfg.split.model_dump(),
        "n_segments_divided": len(divided),
        "n_segments_train_only": len(train_only),
        "rows_in_divided_segments": sum(s.n_rows for s in divided),
        "rows_in_divided_segments_frac": sum(s.n_rows for s in divided) / len(raw),
        "segments_divided": [s.segment_id for s in divided],
        "segments_train_only": [s.segment_id for s in train_only],
        "rows_per_split": rows_per_split,
        "windows_per_split": win_counts,
        "segments": [
            {
                "segment_id": s.segment_id,
                "start": s.start,
                "stop": s.stop,
                "n_rows": s.n_rows,
                "divided": s.divided,
                "blocks": {k: list(v) for k, v in s.blocks.items()},
            }
            for s in segments
        ],
    }


def prepare_data(raw: pd.DataFrame, cfg: DataConfig) -> Prepared:
    """Construye tramos, split, ventanas y escalador en memoria (sin escribir nada)."""
    seg_ids = compute_segments(raw)
    segments = split_all_segments(seg_ids, cfg)
    rows = pd.DataFrame(
        {"segment_id": seg_ids.astype("int64"), "block": row_blocks(segments, len(raw))},
        index=raw.index,
    )
    windows = {h: build_windows(segments, cfg.window_length, h) for h in cfg.horizons}
    scaler = Scaler.fit(raw.loc[rows["block"] == "train"])
    report = build_report(raw, rows, segments, windows, cfg)
    return Prepared(raw, rows, segments, windows, scaler, report, cfg.window_length)


# --------------------------------------------------------------------------- E/S


def save_prepared(prep: Prepared, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prep.rows.reset_index().to_parquet(out_dir / "rows.parquet", index=False)
    for h, w in prep.windows.items():
        w.to_parquet(out_dir / f"windows_h{h}.parquet", index=False)
    prep.scaler.save(out_dir / "scaler.json")
    (out_dir / "report.json").write_text(
        json.dumps(prep.report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def run_prepare(cfg: DataConfig) -> Prepared:
    raw = load_raw(cfg.path("raw"), cfg.sha256)
    prep = prepare_data(raw, cfg)
    save_prepared(prep, cfg.path("processed"))
    return prep


def load_prepared(cfg: DataConfig) -> Prepared:
    """Carga los artefactos de `prepare`; falla si están desactualizados respecto a la config."""
    out_dir = cfg.path("processed")
    report_path = out_dir / "report.json"
    if not report_path.exists():
        raise DataIntegrityError(f"no existe {report_path}; corre `uv run iaq prepare`")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("fingerprint") != cfg.fingerprint():
        raise DataIntegrityError(
            "los artefactos de data/processed no corresponden a configs/data.yaml; "
            "corre `uv run iaq prepare`"
        )
    raw = load_raw(cfg.path("raw"), cfg.sha256)
    rows = pd.read_parquet(out_dir / "rows.parquet").set_index("sample_id")
    windows = {h: pd.read_parquet(out_dir / f"windows_h{h}.parquet") for h in cfg.horizons}
    segments = [
        SegmentSplit(
            s["segment_id"],
            s["start"],
            s["stop"],
            s["divided"],
            {k: (v[0], v[1]) for k, v in s["blocks"].items()},
        )
        for s in report["segments"]
    ]
    scaler = Scaler.load(out_dir / "scaler.json")
    return Prepared(raw, rows, segments, windows, scaler, report, cfg.window_length)


def format_report(report: dict[str, Any]) -> str:
    """Reporte legible de `prepare`."""
    lines = [
        f"Filas: {report['n_rows']:,}   Tramos: {report['n_segments']}   "
        f"L = {report['window_length']}   horizontes = {report['horizons']}   "
        f"gap = {report['gap']}",
        f"Tramos divididos en train/val/test: {report['n_segments_divided']} "
        f"({report['rows_in_divided_segments']:,} filas, "
        f"{report['rows_in_divided_segments_frac']:.1%})",
        f"Tramos solo-train: {report['n_segments_train_only']}",
        f"  ids: {report['segments_train_only']}",
        "",
        "Filas por bloque:",
    ]
    total = report["n_rows"]
    for b, n in report["rows_per_split"].items():
        lines.append(f"  {b:<6} {n:>7,}  ({n / total:.1%})")
    lines += [
        "",
        "Ventanas por split y horizonte:",
        f"  {'h':<5}" + "".join(f"{s:>9}" for s in SPLITS),
    ]
    for h, counts in report["windows_per_split"].items():
        lines.append(f"  {h:<5}" + "".join(f"{counts[s]:>9,}" for s in SPLITS))
    return "\n".join(lines)

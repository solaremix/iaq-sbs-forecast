"""Protocolo común de entrenamiento: modo delta o level, device y early stopping.

Los modelos predicen en el espacio estandarizado con el escalador de train. En modo
``delta`` (el default) el objetivo es z(t + h) − z(t) y la reconstrucción es
ŷ = inversa(z(t) + Δ̂). Con Δ̂ = 0 se recupera la persistencia. En modo ``level`` el
objetivo es z(t + h). El modo se elige con validación, nunca con test.

La pérdida de los modelos entrenables es L1 sobre esos objetivos, promediada en los
4 contaminantes. El MAE de validación que se usa para early stopping y para Optuna
es ese mismo promedio.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from iaq.columns import TARGETS
from iaq.data import WindowSet

TARGET_MODES = ("delta", "level")


def target_mode(params: dict) -> str:
    mode = params.get("target_mode", "delta")
    if mode not in TARGET_MODES:
        raise ValueError(f"target_mode {mode!r} no es uno de {TARGET_MODES}")
    return mode


def target_stats(scaler) -> tuple[np.ndarray, np.ndarray]:
    """Media y escala del escalador de train para los 4 objetivos."""
    idx = [scaler.columns.index(column) for column in TARGETS]
    mean = np.asarray(scaler.mean, dtype=np.float64)[idx]
    scale = np.asarray(scaler.scale, dtype=np.float64)[idx]
    return mean, scale


def standardize(windows: WindowSet, values: np.ndarray) -> np.ndarray:
    """Pasa concentraciones en escala original al espacio del escalador de train."""
    mean, scale = target_stats(windows.prepared.scaler)
    return (np.asarray(values, dtype=np.float64) - mean) / scale


def training_targets(windows: WindowSet, mode: str) -> np.ndarray:
    """Objetivo (n, 4) en espacio estandarizado, según ``mode``."""
    future = standardize(windows, windows.targets())
    if mode == "level":
        return future
    if mode == "delta":
        return future - standardize(windows, windows.current_targets())
    raise ValueError(f"target_mode {mode!r} no es uno de {TARGET_MODES}")


def reconstruct(windows: WindowSet, output: np.ndarray, mode: str) -> np.ndarray:
    """Salida estandarizada del modelo → concentraciones en escala original (n, 4)."""
    output = np.asarray(output, dtype=np.float64)
    if output.shape != (len(windows), len(TARGETS)):
        raise ValueError(f"salida {output.shape} no coincide con {(len(windows), len(TARGETS))}")
    if mode not in TARGET_MODES:
        raise ValueError(f"target_mode {mode!r} no es uno de {TARGET_MODES}")
    current = standardize(windows, windows.current_targets())
    future_z = output if mode == "level" else current + output
    mean, scale = target_stats(windows.prepared.scaler)
    return future_z * scale + mean


def standardized_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def resolve_device(requested: str = "auto") -> str:
    """``auto`` elige cuda, después mps, después cpu. No importa torch si se pide cpu."""
    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(f"device {requested!r} no es auto, cpu, cuda ni mps")
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def epoch_indices(n: int, seed: int, epoch: int, shuffle: bool) -> np.ndarray:
    if not shuffle:
        return np.arange(n)
    return np.random.default_rng(seed + epoch).permutation(n)


class TrialPruned(Exception):
    """Optuna pidió cortar el trial. ``tune`` lo convierte en ``optuna.TrialPruned``."""


def report_epoch(trial, score: float, step: int) -> None:
    """Informa el MAE de validación. No hace nada si no hay un trial de Optuna."""
    if trial is None:
        return
    trial.report(float(score), int(step))
    if trial.should_prune():
        raise TrialPruned(f"podado en el paso {step}")


class EarlyStop:
    """Se detiene cuando el MAE de validación no mejora durante ``patience`` épocas."""

    def __init__(self, patience: int) -> None:
        if patience < 1:
            raise ValueError("patience debe ser >= 1")
        self.patience = patience
        self.best = math.inf
        self.waits = 0
        self.state = None

    def update(self, score: float, state) -> bool:
        """Devuelve True cuando toca detenerse. ``state`` se conserva en la mejor época."""
        if score < self.best:
            self.best = float(score)
            self.waits = 0
            self.state = state
            return False
        self.waits += 1
        return self.waits >= self.patience


def checkpoint_dir(root: Path | None = None) -> Path:
    """Carpeta de pesos. ``IAQ_CHECKPOINT_DIR`` evita que un test pise las corridas."""
    override = os.environ.get("IAQ_CHECKPOINT_DIR")
    path = Path(override) if override else (root or Path(".")) / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    return path

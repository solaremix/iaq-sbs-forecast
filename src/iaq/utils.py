"""Utilidades: semillas, hash de archivos y metadatos de la corrida."""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Fija semillas de Python, NumPy y (si está instalado) PyTorch, en modo determinista."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - semilla global para librerías de terceros
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def git_commit() -> str:
    """Commit corto de HEAD; agrega `-dirty` si hay cambios sin commitear en código."""
    sha = _git("rev-parse", "--short", "HEAD")
    if sha is None:
        return "unknown"
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", "src", "configs")
    return f"{sha}-dirty" if dirty else sha


#: Opciones fijas de la propiedad «Entrenó» en la base Corridas. No se crean otras.
TRAINERS = frozenset({"Rodrigo", "Franco"})


def trained_by() -> str:
    """Quién entrenó, tomado de `IAQ_TRAINED_BY` y validado contra las opciones de Notion."""
    raw = os.environ.get("IAQ_TRAINED_BY", "").strip()
    if raw not in TRAINERS:
        raise RuntimeError(
            "exporta IAQ_TRAINED_BY=Rodrigo o IAQ_TRAINED_BY=Franco antes de entrenar "
            f"(valor actual: {raw!r})"
        )
    return raw


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()

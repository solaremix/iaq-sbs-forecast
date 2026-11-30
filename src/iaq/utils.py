"""Utilidades: semillas, hash de archivos y metadatos de la corrida."""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def set_seed(seed: int, torch_threads: int | None = None) -> None:
    """Fija semillas de Python, NumPy y (si está instalado) PyTorch, en modo determinista.

    ``torch_threads`` llama a ``torch.set_num_threads``. Con otra cantidad de hilos
    el mismo modelo y la misma semilla no reproducen el resultado.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - semilla global para librerías de terceros
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch_threads is not None:
        torch.set_num_threads(int(torch_threads))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


def torch_num_threads() -> int | None:
    """Hilos que PyTorch está usando, o ``None`` si no está instalado."""
    try:
        import torch
    except ImportError:
        return None
    return int(torch.get_num_threads())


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


def trained_by() -> str:
    """Quién entrenó: `IAQ_TRAINED_BY` (en el entorno o en `.env`). No puede estar vacío."""
    name = os.environ.get("IAQ_TRAINED_BY", "").strip()
    if not name:
        raise RuntimeError("define IAQ_TRAINED_BY en tu .env (o expórtala) antes de entrenar")
    return name


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()

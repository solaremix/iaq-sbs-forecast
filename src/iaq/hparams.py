"""Congela hiperparámetros en el YAML y los aplica por horizonte.

``--freeze`` escribe el mejor trial sin rehacer el archivo: conserva comentarios.
Si el modelo se tunea en un solo horizonte, esos valores quedan en la raíz y se
reutilizan en los demás. Si se tunea por horizonte, quedan en ``frozen_by_horizon``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from iaq.config import load_model_config

_BLOCK_START = "  # iaq-frozen-by-horizon"
_BLOCK_END = "  # /iaq-frozen-by-horizon"


def yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, ".12g")
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_./+-]+", value):
        return value
    return yaml.safe_dump(value).strip()


def _replace_top(text: str, key: str, value: Any) -> str:
    pattern = rf"^(  {re.escape(key)}: ).*$"
    updated, count = re.subn(
        pattern, lambda match: match.group(1) + yaml_scalar(value), text, count=1, flags=re.M
    )
    if count != 1:
        raise ValueError(f"no encontré «{key}» en el YAML para congelarlo")
    return updated


def _strip_block(text: str) -> str:
    pattern = rf"\n?{_re(_BLOCK_START)}\n.*?{_re(_BLOCK_END)}\n?"
    return re.sub(pattern, "\n", text, count=1, flags=re.S)


def _re(literal: str) -> str:
    return re.escape(literal)


def resolve_params(params: dict[str, Any], horizon: int) -> dict[str, Any]:
    """Params efectivos de un horizonte. Sin bloque congelado, devuelve el resto."""
    chosen = {key: value for key, value in params.items() if key != "frozen_by_horizon"}
    by_horizon = params.get("frozen_by_horizon") or {}
    if not by_horizon:
        return chosen
    override = by_horizon.get(horizon, by_horizon.get(str(horizon)))
    if override is None:
        raise ValueError(f"frozen_by_horizon no incluye el horizonte {horizon}")
    chosen.update(override)
    return chosen


def freeze_params(
    path: Path,
    best: dict[str, Any],
    horizon: int,
    *,
    reuse_for_all: bool,
    also_horizons: list[int] | None = None,
) -> None:
    """Escribe el mejor trial. ``reuse_for_all`` lo deja en la raíz del YAML.

    ``also_horizons`` copia el mismo trial a horizontes que no se tunean (h = 1
    reutiliza el de h = 10). Así el bloque cubre todos los horizontes de entrenamiento.
    """
    text = path.read_text(encoding="utf-8")
    if reuse_for_all:
        for key, value in best.items():
            text = _replace_top(text, key, value)
        path.write_text(text, encoding="utf-8")
        return
    current = yaml.safe_load(text) or {}
    stored = dict((current.get("params") or {}).get("frozen_by_horizon") or {})
    stored[int(horizon)] = dict(best)
    for extra in also_horizons or []:
        stored[int(extra)] = dict(best)
    text = _strip_block(text).rstrip() + "\n"
    lines = [_BLOCK_START, "  frozen_by_horizon:"]
    for key in sorted(stored, key=lambda item: int(item)):
        body = ", ".join(f"{name}: {yaml_scalar(stored[key][name])}" for name in stored[key])
        lines.append(f"    {int(key)}: {{{body}}}")
    lines.append(_BLOCK_END)
    path.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")


def materialize(configs_dir: Path, model: str, horizon: int, dest: Path) -> Path:
    """Copia el YAML con los params de ese horizonte ya resueltos, sin el bloque."""
    source = configs_dir / f"{model}.yaml"
    raw = load_model_config(model, configs_dir).params
    resolve_params(raw, horizon)
    by_horizon = raw.get("frozen_by_horizon") or {}
    override = by_horizon.get(horizon, by_horizon.get(str(horizon))) or {}
    text = _strip_block(source.read_text(encoding="utf-8"))
    # Solo las claves del trial. Reescribir una lista (lags) la parte en varias líneas.
    for key, value in override.items():
        text = _replace_top(text, key, value)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / source.name).write_text(text, encoding="utf-8")
    return dest

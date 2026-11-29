"""Publicación opcional de corridas en la base de Notion del proyecto.

Lee ``NOTION_TOKEN`` y ``NOTION_RUNS_DATABASE_ID`` de ``.env``. Una página por corrida
(modelo × contaminante × horizonte × semilla) con las métricas de test. Si la corrida ya
existe (mismo título en "Corrida"), se actualiza en vez de duplicarse.

Los valores se formatean según el tipo real de cada propiedad en Notion (título, texto,
número, select, fecha…), que se lee del esquema de la base.
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from iaq.utils import TRAINERS

COLUMNS = (
    "Corrida",
    "Modelo",
    "Contaminante",
    "Horizonte",
    "Semilla",
    "MAE",
    "RMSE",
    "R2",
    "Skill",
    "Macro-F1 riesgo",
    "Recall Alto/Muy alto",
    "Entrenó",
    "Commit",
    "Fecha",
)


def run_title(model: str, target: str, horizon: int, seed: int) -> str:
    return f"{model} · {target} · h{horizon} · s{seed}"


#: Nombre interno → opción fija de la propiedad «Modelo». Las variantes fusion_* comparten opción.
MODEL_OPTIONS = {
    "persistence": "Persistencia",
    "lightgbm": "LightGBM",
    "sigkan": "SigKAN",
    "gnn": "GNN",
    "chronos": "Chronos-2",
}
FUSION_OPTION = "Fusión"


def map_model(name: str) -> str:
    """Traduce el nombre interno a una opción existente. Rechaza lo que no esté en la lista."""
    if name in MODEL_OPTIONS:
        return MODEL_OPTIONS[name]
    if name == "fusion" or name.startswith("fusion_"):
        return FUSION_OPTION
    known = ", ".join([*MODEL_OPTIONS, "fusion_*"])
    raise ValueError(f"modelo {name!r} no tiene opción en Notion; válidos: {known}")


def map_trainer(value: Any) -> str:
    """Acepta solo Rodrigo o Franco. El valor sale de `IAQ_TRAINED_BY` al entrenar."""
    text = "" if value is None else str(value).strip()
    if text not in TRAINERS:
        raise ValueError(
            f"Entrenó={text!r} no es una opción de Notion (Rodrigo, Franco). "
            "Exporta IAQ_TRAINED_BY=Rodrigo o IAQ_TRAINED_BY=Franco antes de entrenar."
        )
    return text


def build_rows(
    conc: pd.DataFrame,
    risk: pd.DataFrame,
    metadata: dict[tuple[str, int, int], dict[str, Any]],
    split: str = "test",
) -> list[dict[str, Any]]:
    """Filas para Notion (nombres de columna = propiedades de la base)."""
    c = conc[conc["split"] == split]
    r = risk[risk["split"] == split].set_index(["model", "horizon", "seed"])
    rows = []
    for rec in c.itertuples(index=False):
        key = (rec.model, int(rec.horizon), int(rec.seed))
        meta = metadata.get(key, {})
        rk = r.loc[key] if key in r.index else None
        rows.append(
            {
                "Corrida": run_title(rec.model, rec.target, rec.horizon, rec.seed),
                "Modelo": map_model(rec.model),
                "Contaminante": rec.target,
                "Horizonte": int(rec.horizon),
                "Semilla": int(rec.seed),
                "MAE": rec.mae,
                "RMSE": rec.rmse,
                "R2": rec.r2,
                "Skill": rec.skill,
                "Macro-F1 riesgo": None if rk is None else float(rk["macro_f1"]),
                "Recall Alto/Muy alto": None if rk is None else float(rk["high_recall"]),
                "Entrenó": map_trainer(meta.get("trained_by")),
                "Commit": meta.get("commit"),
                "Fecha": meta.get("created_at"),
            }
        )
    return rows


def format_property(prop_type: str, value: Any) -> dict[str, Any] | None:
    """Valor → payload de propiedad de Notion según su tipo. `None` = no se envía."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return {"number": None} if prop_type == "number" else None
    text = str(value)
    match prop_type:
        case "title":
            return {"title": [{"text": {"content": text}}]}
        case "rich_text":
            return {"rich_text": [{"text": {"content": text}}]}
        case "number":
            return {"number": float(value)}
        case "select":
            return {"select": {"name": text}}
        case "status":
            return {"status": {"name": text}}
        case "multi_select":
            return {"multi_select": [{"name": text}]}
        case "date":
            return {"date": {"start": text}}
        case "url":
            return {"url": text}
        case "checkbox":
            return {"checkbox": bool(value)}
        case _:
            return None


def _reject_unknown_option(prop: dict[str, Any], name: str, value: Any) -> None:
    """No envía un select con un nombre que Notion no tiene: la API crearía la opción."""
    if prop.get("type") != "select" or value is None:
        return
    options = (prop.get("select") or {}).get("options") or []
    allowed = {opt["name"] for opt in options}
    if allowed and str(value) not in allowed:
        raise ValueError(
            f"{name}={value!r} no está entre las opciones de Notion: {sorted(allowed)}"
        )


def credentials(env_file: Path = Path(".env")) -> tuple[str, str] | None:
    if not env_file.exists():
        return None
    load_dotenv(env_file, override=False)
    token = os.environ.get("NOTION_TOKEN", "").strip()
    db_id = os.environ.get("NOTION_RUNS_DATABASE_ID", "").strip()
    if not token or not db_id:
        return None
    return token, db_id


def publish(rows: list[dict[str, Any]], token: str, database_id: str, client=None) -> int:
    """Crea o actualiza una página por fila. Devuelve cuántas se publicaron."""
    if client is None:
        from notion_client import Client

        client = Client(auth=token)
    db = client.databases.retrieve(database_id=database_id)
    sources = db.get("data_sources") or []
    if not sources:
        raise RuntimeError("la base de Notion no tiene data sources accesibles")
    ds_id = sources[0]["id"]
    properties = client.data_sources.retrieve(ds_id)["properties"]
    schema = {k: v["type"] for k, v in properties.items()}
    title_prop = next((k for k, t in schema.items() if t == "title"), None)
    if title_prop is None:
        raise RuntimeError("la base de Notion no tiene propiedad de título")
    missing = [c for c in COLUMNS if c not in schema]
    if missing:
        warnings.warn(f"columnas ausentes en Notion (se omiten): {missing}", stacklevel=2)
    skipped = {
        c
        for c in COLUMNS
        if c in schema and format_property(schema[c], 0) is None and schema[c] != "number"
    }
    if skipped:
        warnings.warn(
            f"tipos de propiedad no soportados (se omiten): {sorted(skipped)}", stacklevel=2
        )

    for row in rows:
        props = {}
        for name, value in row.items():
            if name not in schema:
                continue
            _reject_unknown_option(properties[name], name, value)
            payload = format_property(schema[name], value)
            if payload is not None:
                props[name] = payload
        title = row["Corrida"]
        props[title_prop] = format_property("title", title)
        found = client.data_sources.query(
            ds_id, filter={"property": title_prop, "title": {"equals": title}}
        )["results"]
        if found:
            client.pages.update(page_id=found[0]["id"], properties=props)
        else:
            client.pages.create(
                parent={"type": "data_source_id", "data_source_id": ds_id}, properties=props
            )
    return len(rows)

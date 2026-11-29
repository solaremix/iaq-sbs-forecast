"""Publicación opcional de corridas en una base de Notion.

``NOTION_TOKEN`` y ``NOTION_RUNS_DATABASE_ID`` se leen de ``.env``; los nombres de las
propiedades y las etiquetas de los modelos, de ``configs/notion.yaml``. Se publica una
página por corrida (modelo × contaminante × horizonte × semilla) con las métricas del split
configurado. Si ya existe una página con el mismo título, se actualiza.

Los valores se formatean según el tipo de cada propiedad, que se lee del esquema de la
base. Antes de escribir nada se validan todas las filas: un select con un valor que no está
entre las opciones de Notion aborta la publicación, porque la API crearía la opción.
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from iaq.config import NotionConfig


def model_label(name: str, cfg: NotionConfig) -> str:
    """Etiqueta de Notion del modelo. Todas las variantes ``fusion_*`` comparten la suya."""
    if name in cfg.model_labels:
        return cfg.model_labels[name]
    if name == "fusion" or name.startswith("fusion_"):
        return cfg.fusion_label
    known = ", ".join([*cfg.model_labels, "fusion_*"])
    raise ValueError(f"modelo {name!r} sin etiqueta en configs/notion.yaml; válidos: {known}")


def run_title(model: str, target: str, horizon: int, seed: int, cfg: NotionConfig) -> str:
    label = model_label(model, cfg)
    if model.startswith("fusion_"):
        label = f"{label} ({model.removeprefix('fusion_')})"
    return f"{label} · {target} · h{horizon} · s{seed}"


def _trainer(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        raise ValueError("la corrida no registra quién la entrenó (IAQ_TRAINED_BY vacío)")
    return text


def build_rows(
    conc: pd.DataFrame,
    risk: pd.DataFrame,
    metadata: dict[tuple[str, int, int], dict[str, Any]],
    cfg: NotionConfig,
) -> list[dict[str, Any]]:
    """Filas para Notion, con las propiedades de la base como claves."""
    p = cfg.properties
    c = conc[conc["split"] == cfg.split]
    r = risk[risk["split"] == cfg.split].set_index(["model", "horizon", "seed"])
    rows = []
    for rec in c.itertuples(index=False):
        key = (rec.model, int(rec.horizon), int(rec.seed))
        meta = metadata.get(key, {})
        rk = r.loc[key] if key in r.index else None
        rows.append(
            {
                cfg.title: run_title(rec.model, rec.target, rec.horizon, rec.seed, cfg),
                p["model"]: model_label(rec.model, cfg),
                p["target"]: rec.target,
                p["horizon"]: int(rec.horizon),
                p["seed"]: int(rec.seed),
                p["mae"]: rec.mae,
                p["rmse"]: rec.rmse,
                p["r2"]: rec.r2,
                p["skill"]: rec.skill,
                p["macro_f1"]: None if rk is None else float(rk["macro_f1"]),
                p["high_recall"]: None if rk is None else float(rk["high_recall"]),
                p["trained_by"]: _trainer(meta.get("trained_by")),
                p["commit"]: meta.get("commit"),
                p["created_at"]: meta.get("created_at"),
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
    columns = list(rows[0]) if rows else []
    if rows and title_prop not in columns:
        raise RuntimeError(
            f"el título de la base es {title_prop!r}; ajusta `title` en configs/notion.yaml"
        )
    missing = [c for c in columns if c not in schema]
    if missing:
        warnings.warn(f"columnas ausentes en Notion (se omiten): {missing}", stacklevel=2)

    payloads = []
    for row in rows:
        props = {}
        for name, value in row.items():
            if name not in schema:
                continue
            _reject_unknown_option(properties[name], name, value)
            payload = format_property(schema[name], value)
            if payload is not None:
                props[name] = payload
        title = str(row[title_prop])
        props[title_prop] = format_property("title", title)
        payloads.append((title, props))

    for title, props in payloads:
        found = client.data_sources.query(
            ds_id, filter={"property": title_prop, "title": {"equals": title}}
        )["results"]
        if found:
            client.pages.update(page_id=found[0]["id"], properties=props)
        else:
            client.pages.create(
                parent={"type": "data_source_id", "data_source_id": ds_id}, properties=props
            )
    return len(payloads)

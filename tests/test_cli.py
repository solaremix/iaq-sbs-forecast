"""Flujo de punta a punta de la CLI con un dataset sintético (sin el dataset real)."""

from __future__ import annotations

import shutil

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from iaq.cli import app
from iaq.notion import build_rows, format_property, publish
from iaq.results import read_all_predictions, read_metadata
from iaq.utils import sha256_file
from tests.conftest import ROOT, make_raw

runner = CliRunner()


@pytest.fixture
def project(tmp_path):
    """Proyecto temporal: configs/ copiado y data.yaml apuntando a un CSV sintético."""
    (tmp_path / "configs").mkdir()
    for p in (ROOT / "configs").glob("*.yaml"):
        shutil.copy(p, tmp_path / "configs" / p.name)
    raw = tmp_path / "data" / "raw" / "dataset.csv"
    raw.parent.mkdir(parents=True)
    make_raw([400, 300, 20, 250]).to_csv(raw, index=False)
    cfg_path = tmp_path / "configs" / "data.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg |= {"sha256": sha256_file(raw), "window_length": 10, "horizons": [1, 5]}
    cfg_path.write_text(yaml.safe_dump(cfg))
    return tmp_path, cfg_path


def _run(*args):
    result = runner.invoke(app, [str(a) for a in args])
    return result


def test_end_to_end(project):
    root, cfg = project
    r = _run("prepare", "--config", cfg)
    assert r.exit_code == 0, r.output
    assert "Tramos solo-train: 1" in r.output
    report = (root / "data" / "processed" / "report.json").read_text()
    assert '"segments_train_only": [\n    2\n  ]' in report

    r = _run("train", "--model", "persistence", "--all", "--config", cfg)
    assert r.exit_code == 0, r.output
    preds = read_all_predictions(root / "results" / "predictions")
    assert set(preds["horizon"]) == {1, 5} and set(preds["seed"]) == {0}
    assert set(preds["split"]) == {"val", "test"}
    meta = read_metadata(root / "results" / "predictions" / "persistence" / "h1_s0.parquet")
    assert {"trained_by", "commit", "created_at"} <= set(meta)

    r = _run("evaluate", "--config", cfg, "--notion")
    assert r.exit_code == 0, r.output
    assert "no se publica en Notion" in r.output
    for name in ("metrics_concentration.csv", "metrics_risk.csv", "dm_tests.csv"):
        assert (root / "results" / "tables" / name).exists()
    assert (root / "results" / "figures" / "mae_by_horizon.png").exists()
    conc = pd.read_csv(root / "results" / "tables" / "metrics_concentration.csv")
    assert (conc["skill"] == 0).all()


def test_train_errors(project):
    _, cfg = project
    r = _run("train", "--model", "persistence", "--horizon", "1", "--config", cfg)
    assert r.exit_code == 1 and "prepare" in r.output
    _run("prepare", "--config", cfg)
    r = _run("train", "--model", "gnn", "--all", "--config", cfg)
    assert r.exit_code == 1 and "stub" in r.output
    r = _run("train", "--model", "persistence", "--horizon", "7", "--config", cfg)
    assert r.exit_code == 1 and "horizonte" in r.output
    r = _run("train", "--model", "persistence", "--horizon", "1", "--seed", "3", "--config", cfg)
    assert r.exit_code == 1 and "semilla" in r.output
    r = _run("train", "--model", "persistence", "--config", cfg)
    assert r.exit_code == 1 and "--all" in r.output
    r = _run("train", "--model", "nope", "--all", "--config", cfg)
    assert r.exit_code == 1


def test_prepare_rejects_bad_hash(project):
    _, cfg = project
    data = yaml.safe_load(cfg.read_text()) | {"sha256": "a" * 64}
    cfg.write_text(yaml.safe_dump(data))
    r = _run("prepare", "--config", cfg)
    assert r.exit_code == 1 and "SHA-256" in r.output


def test_fuse_is_stub():
    r = _run("fuse")
    assert r.exit_code == 1 and "stub" in r.output


# --------------------------------------------------------------------------- Notion


def test_format_property():
    assert format_property("title", "x") == {"title": [{"text": {"content": "x"}}]}
    assert format_property("number", float("nan")) == {"number": None}
    assert format_property("number", 1) == {"number": 1.0}
    assert format_property("select", "gnn") == {"select": {"name": "gnn"}}
    assert format_property("date", "2026-01-01") == {"date": {"start": "2026-01-01"}}
    assert format_property("people", "x") is None
    assert format_property("rich_text", None) is None


class _FakeNotion:
    def __init__(self, existing_titles=()):
        self.created, self.updated = [], []
        self.existing = set(existing_titles)
        schema = {
            "Corrida": "title",
            "Modelo": "select",
            "Contaminante": "select",
            "Horizonte": "number",
            "Semilla": "number",
            "MAE": "number",
            "RMSE": "number",
            "R2": "number",
            "Skill": "number",
            "Macro-F1 riesgo": "number",
            "Recall Alto/Muy alto": "number",
            "Entrenó": "rich_text",
            "Commit": "rich_text",
            "Fecha": "date",
        }
        outer = self

        class _DB:
            def retrieve(self, database_id):
                return {"data_sources": [{"id": "ds1"}]}

        class _DS:
            def retrieve(self, ds_id):
                return {"properties": {k: {"type": v} for k, v in schema.items()}}

            def query(self, ds_id, filter):
                title = filter["title"]["equals"]
                return {"results": [{"id": "p1"}] if title in outer.existing else []}

        class _Pages:
            def create(self, parent, properties):
                outer.created.append((parent, properties))

            def update(self, page_id, properties):
                outer.updated.append((page_id, properties))

        self.databases, self.data_sources, self.pages = _DB(), _DS(), _Pages()


def test_notion_publish_creates_and_updates():
    conc = pd.DataFrame(
        [
            {
                "model": "persistence",
                "split": "test",
                "target": t,
                "horizon": 1,
                "seed": 0,
                "mae": 1.0,
                "rmse": 2.0,
                "r2": 0.9,
                "skill": 0.0,
            }
            for t in ("CO2", "TVOC")
        ]
        + [
            {
                "model": "persistence",
                "split": "val",
                "target": "CO2",
                "horizon": 1,
                "seed": 0,
                "mae": 1.0,
                "rmse": 2.0,
                "r2": 0.9,
                "skill": 0.0,
            }
        ]
    )
    risk = pd.DataFrame(
        [
            {
                "model": "persistence",
                "split": "test",
                "horizon": 1,
                "seed": 0,
                "macro_f1": 0.6,
                "high_recall": 0.8,
            }
        ]
    )
    meta = {("persistence", 1, 0): {"trained_by": "Franco", "commit": "abc", "created_at": "x"}}
    rows = build_rows(conc, risk, meta)
    assert len(rows) == 2 and rows[0]["Macro-F1 riesgo"] == 0.6 and rows[0]["Entrenó"] == "Franco"

    fake = _FakeNotion(existing_titles={rows[1]["Corrida"]})
    assert publish(rows, "t", "db", client=fake) == 2
    assert len(fake.created) == 1 and len(fake.updated) == 1
    parent, props = fake.created[0]
    assert parent == {"type": "data_source_id", "data_source_id": "ds1"}
    assert props["Modelo"] == {"select": {"name": "persistence"}}
    assert props["Recall Alto/Muy alto"] == {"number": 0.8}

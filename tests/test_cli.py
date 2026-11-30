"""Flujo de punta a punta de la CLI con un dataset sintético (sin el dataset real)."""

from __future__ import annotations

import shutil

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from iaq.cli import app
from iaq.config import load_notion_config
from iaq.notion import (
    _reject_unknown_option,
    build_rows,
    format_property,
    model_label,
    publish,
    run_title,
)
from iaq.results import read_all_predictions, read_metadata
from iaq.utils import sha256_file, trained_by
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


def test_end_to_end(project, monkeypatch):
    monkeypatch.setenv("IAQ_TRAINED_BY", "tester")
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
    assert meta["trained_by"] == "tester"
    assert {"commit", "created_at"} <= set(meta)

    r = _run("evaluate", "--config", cfg, "--notion")
    assert r.exit_code == 0, r.output
    assert "no se publica en Notion" in r.output
    for name in (
        "metrics_concentration.csv",
        "metrics_summary.csv",
        "metrics_risk.csv",
        "e5_risk.csv",
        "dm_tests.csv",
    ):
        assert (root / "results" / "tables" / name).exists()
    summary = pd.read_csv(root / "results" / "tables" / "metrics_summary.csv")
    assert (summary["skill_mean"] == 0).all() and (summary["skill_std"] == 0).all()
    assert (root / "results" / "figures" / "mae_by_horizon.png").exists()
    conc = pd.read_csv(root / "results" / "tables" / "metrics_concentration.csv")
    assert (conc["skill"] == 0).all()


def test_skip_existing_does_not_rewrite_a_valid_parquet(project, monkeypatch):
    monkeypatch.setenv("IAQ_TRAINED_BY", "tester")
    root, cfg = project
    assert _run("prepare", "--config", cfg).exit_code == 0
    assert _run("train", "--model", "persistence", "--horizon", "1", "--config", cfg).exit_code == 0
    path = root / "results" / "predictions" / "persistence" / "h1_s0.parquet"
    stamp = path.stat().st_mtime_ns
    again = _run(
        "train",
        "--model",
        "persistence",
        "--horizon",
        "1",
        "--skip-existing",
        "--config",
        cfg,
    )
    assert again.exit_code == 0 and "ya existe" in again.output
    assert path.stat().st_mtime_ns == stamp


def test_allowed_models_blocks_other_models(project, monkeypatch):
    monkeypatch.setenv("IAQ_TRAINED_BY", "tester")
    monkeypatch.setenv("IAQ_ALLOWED_MODELS", "persistence, lightgbm")
    _, cfg = project
    result = _run("tune", "--model", "gnn", "--horizon", "1", "--config", cfg)
    assert result.exit_code == 1 and "IAQ_ALLOWED_MODELS" in result.output
    assert _run("prepare", "--config", cfg).exit_code == 0
    ok = _run("train", "--model", "persistence", "--horizon", "1", "--config", cfg)
    assert ok.exit_code == 0, ok.output


def test_train_errors(project, monkeypatch):
    monkeypatch.delenv("IAQ_TRAINED_BY", raising=False)
    _, cfg = project
    r = _run("train", "--model", "persistence", "--horizon", "1", "--config", cfg)
    assert r.exit_code == 1 and "prepare" in r.output
    _run("prepare", "--config", cfg)
    r = _run("train", "--model", "persistence", "--all", "--config", cfg)
    assert r.exit_code == 1 and "IAQ_TRAINED_BY" in r.output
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


def test_fuse_requires_a_method():
    r = _run("fuse")
    assert r.exit_code == 1 and "kan_gate" in r.output


def test_format_property():
    assert format_property("title", "x") == {"title": [{"text": {"content": "x"}}]}
    assert format_property("number", float("nan")) == {"number": None}
    assert format_property("number", 1) == {"number": 1.0}
    assert format_property("select", "gnn") == {"select": {"name": "gnn"}}
    assert format_property("date", "2026-01-01") == {"date": {"start": "2026-01-01"}}
    assert format_property("people", "x") is None
    assert format_property("rich_text", None) is None


class _FakeNotion:
    def __init__(self, existing_titles=(), trainers=("tester",)):
        self.created, self.updated = [], []
        self.existing = set(existing_titles)
        cfg = load_notion_config(ROOT / "configs" / "notion.yaml")
        p = cfg.properties
        number = ("horizon", "seed", "mae", "rmse", "r2", "skill", "macro_f1", "high_recall")
        props = {cfg.title: {"type": "title"}}
        props |= {p[k]: {"type": "number"} for k in number}
        props[p["target"]] = {"type": "select"}
        props[p["commit"]] = {"type": "rich_text"}
        props[p["created_at"]] = {"type": "date"}
        props[p["model"]] = _select([*cfg.model_labels.values(), cfg.fusion_label])
        props[p["trained_by"]] = _select(trainers)
        outer = self

        class _DB:
            def retrieve(self, database_id):
                return {"data_sources": [{"id": "ds1"}]}

        class _DS:
            def retrieve(self, ds_id):
                return {"properties": props}

            def query(self, ds_id, filter):
                title = filter["title"]["equals"]
                return {"results": [{"id": "p1"}] if title in outer.existing else []}

        class _Pages:
            def create(self, parent, properties):
                outer.created.append((parent, properties))

            def update(self, page_id, properties):
                outer.updated.append((page_id, properties))

        self.databases, self.data_sources, self.pages = _DB(), _DS(), _Pages()


def _select(names):
    return {"type": "select", "select": {"options": [{"name": n} for n in names]}}


def _frames(model="persistence", targets=("CO2",), split="test"):
    conc = pd.DataFrame(
        [
            {
                "model": model,
                "split": split,
                "target": t,
                "horizon": 1,
                "seed": 0,
                "mae": 1.0,
                "rmse": 2.0,
                "r2": 0.9,
                "skill": 0.0,
            }
            for t in targets
        ]
    )
    risk = pd.DataFrame(
        [
            {
                "model": model,
                "split": split,
                "horizon": 1,
                "seed": 0,
                "macro_f1": 0.6,
                "high_recall": 0.8,
            }
        ]
    )
    return conc, risk


@pytest.fixture
def notion_cfg():
    return load_notion_config(ROOT / "configs" / "notion.yaml")


def test_notion_publish_creates_and_updates(notion_cfg):
    conc, risk = _frames(targets=("CO2", "TVOC"))
    val_conc, _ = _frames(split="val")
    meta = {("persistence", 1, 0): {"trained_by": "tester", "commit": "abc", "created_at": "x"}}
    rows = build_rows(pd.concat([conc, val_conc]), risk, meta, notion_cfg)
    p = notion_cfg.properties
    assert len(rows) == 2
    assert rows[0][p["macro_f1"]] == 0.6 and rows[0][p["trained_by"]] == "tester"
    assert rows[0][notion_cfg.title] == "Persistencia · CO2 · h1 · s0"

    fake = _FakeNotion(existing_titles={rows[1][notion_cfg.title]})
    assert publish(rows, "t", "db", client=fake) == 2
    assert len(fake.created) == 1 and len(fake.updated) == 1
    parent, props = fake.created[0]
    assert parent == {"type": "data_source_id", "data_source_id": "ds1"}
    assert props[p["model"]] == {"select": {"name": "Persistencia"}}
    assert props[p["high_recall"]] == {"number": 0.8}


def test_notion_labels_and_titles(notion_cfg):
    assert model_label("chronos", notion_cfg) == "Chronos-2"
    assert model_label("fusion_kan_gate", notion_cfg) == notion_cfg.fusion_label
    assert run_title("fusion_ridge", "PM10", 30, 2, notion_cfg).startswith("Fusión (ridge) ·")
    with pytest.raises(ValueError, match="sin etiqueta"):
        model_label("xgboost", notion_cfg)


def test_notion_requires_trainer(notion_cfg):
    conc, risk = _frames()
    with pytest.raises(ValueError, match="IAQ_TRAINED_BY"):
        build_rows(conc, risk, {("persistence", 1, 0): {}}, notion_cfg)


def test_notion_aborts_before_writing_on_unknown_option(notion_cfg):
    conc, risk = _frames(targets=("CO2", "TVOC"))
    rows = build_rows(conc, risk, {("persistence", 1, 0): {"trained_by": "tester"}}, notion_cfg)
    rows[1][notion_cfg.properties["trained_by"]] = "desconocido"
    fake = _FakeNotion()
    with pytest.raises(ValueError, match="opciones"):
        publish(rows, "t", "db", client=fake)
    assert fake.created == [] and fake.updated == []


def test_notion_rejects_select_outside_live_options():
    prop = _select(["Persistencia", "GNN"])
    _reject_unknown_option(prop, "Modelo", "Persistencia")
    with pytest.raises(ValueError, match="opciones"):
        _reject_unknown_option(prop, "Modelo", "persistence")


def test_trained_by_requires_a_name(monkeypatch):
    monkeypatch.delenv("IAQ_TRAINED_BY", raising=False)
    with pytest.raises(RuntimeError, match="IAQ_TRAINED_BY"):
        trained_by()
    monkeypatch.setenv("IAQ_TRAINED_BY", "  ")
    with pytest.raises(RuntimeError, match="IAQ_TRAINED_BY"):
        trained_by()
    monkeypatch.setenv("IAQ_TRAINED_BY", "tester")
    assert trained_by() == "tester"

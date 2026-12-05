"""Tests de integración con el dataset real. Se saltan si falta data/raw/dataset.csv."""

from __future__ import annotations

import pytest

from iaq.config import ModelConfig, load_data_config
from iaq.data import load_raw, prepare_data
from iaq.metrics import concentration_metrics
from iaq.models.persistence import PersistenceModel
from iaq.risk import risk_level_frame
from iaq.utils import sha256_file
from tests.conftest import RAW_DATASET, ROOT

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not RAW_DATASET.exists(), reason="falta data/raw/dataset.csv"),
]


@pytest.fixture(scope="module")
def cfg():
    return load_data_config(ROOT / "configs" / "data.yaml")


@pytest.fixture(scope="module")
def prepared(cfg):
    return prepare_data(load_raw(RAW_DATASET, cfg.sha256), cfg)


def test_hash(cfg):
    assert sha256_file(RAW_DATASET) == cfg.sha256


def test_shape_and_duplicates_preserved(prepared):
    raw = prepared.raw
    assert raw.shape == (74_826, 13)
    assert raw.duplicated().sum() == 3_144


def test_85_segments(prepared):
    assert prepared.report["n_segments"] == 85
    assert prepared.rows["segment_id"].nunique() == 85


def test_divided_segments_match_reference(prepared):
    # Referencia del protocolo: con L = 30 y h <= 30, 25 tramos (88,8 % de las filas).
    assert prepared.report["n_segments_divided"] == 25
    assert prepared.report["rows_in_divided_segments_frac"] == pytest.approx(0.888, abs=0.005)


@pytest.mark.parametrize("cutoff", [36, 40, 48])
def test_risk_rule_reproduces_level(prepared, cutoff):
    raw = prepared.raw
    assert (risk_level_frame(raw, cutoff) == raw["Level"].to_numpy()).all()


def test_persistence_pm25_h1_sanity(prepared):
    model = PersistenceModel(ModelConfig(name="persistence"))
    preds = model.predict(prepared.window_set(1, "test"))
    m = concentration_metrics(preds)
    r2 = m.loc[m["target"] == "PM2.5", "r2"].item()
    assert r2 > 0.99

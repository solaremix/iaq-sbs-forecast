import numpy as np
import pytest

from iaq.config import ModelConfig, load_model_config
from iaq.data import prepare_data
from iaq.fusion import KANGateFusion, RidgeStackingFusion, WeightedAverageFusion
from iaq.models import MODELS, StubModel, get_model_class
from iaq.models.persistence import PersistenceModel
from iaq.results import validate
from tests.conftest import ROOT


def test_persistence_predicts_last_value(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    ws = prep.window_set(3, ("val", "test"))
    model = PersistenceModel(ModelConfig(name="persistence"), seed=0)
    model.fit(prep.window_set(3, "train"), prep.window_set(3, "val"))
    df = validate(model.predict(ws))
    assert len(df) == 4 * len(ws)
    assert set(df["split"]) == {"val", "test"}
    co2 = df[df["target"] == "CO2"].set_index("sample_id")
    raw = synthetic_raw["CO2"].to_numpy(float)
    for t, row in co2.head(20).iterrows():
        assert row["y_pred"] == raw[t]
        assert row["y_true"] == raw[t + 3]


def test_registry_and_configs():
    assert set(MODELS) == {"persistence", "lightgbm", "sigkan", "gnn", "chronos"}
    for name, cls in MODELS.items():
        cfg = load_model_config(name, ROOT / "configs")
        assert cfg.implemented == (not issubclass(cls, StubModel))
    assert load_model_config("fusion", ROOT / "configs").implemented is False
    with pytest.raises(KeyError):
        get_model_class("nope")


@pytest.mark.parametrize("name", ["lightgbm", "sigkan", "gnn", "chronos"])
def test_stubs_raise_and_document_design(name, synthetic_raw, cfg):
    cls = get_model_class(name)
    assert cls.__module__.endswith(name)
    import importlib

    assert len(importlib.import_module(cls.__module__).__doc__) > 200
    model = cls(ModelConfig(name=name), seed=0)
    prep = prepare_data(synthetic_raw, cfg)
    with pytest.raises(NotImplementedError):
        model.fit(prep.window_set(1, "train"), prep.window_set(1, "val"))
    with pytest.raises(NotImplementedError):
        model.predict(prep.window_set(1, "val"))


def test_fusion_stubs_raise():
    for cls in (WeightedAverageFusion, RidgeStackingFusion, KANGateFusion):
        with pytest.raises(NotImplementedError):
            cls().fit(None, None)


def test_config_name_mismatch():
    with pytest.raises(ValueError, match="config"):
        PersistenceModel(ModelConfig(name="gnn"))


def test_to_long_shape_check(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    model = PersistenceModel(ModelConfig(name="persistence"))
    with pytest.raises(ValueError, match="forma"):
        model._to_long(prep.window_set(1, "val"), np.zeros((1, 4)))

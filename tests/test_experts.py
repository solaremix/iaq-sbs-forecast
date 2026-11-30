"""Fit y predict de los expertos sobre datos sintéticos. El test no entra en fit."""

import numpy as np
import pytest

from iaq.config import ModelConfig
from iaq.data import prepare_data
from iaq.results import validate

LGB_PARAMS = {
    "target_mode": "delta",
    "lags": [1, 2],
    "window_stats": ["mean", "last_minus_first"],
    "n_estimators": 20,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 1,
    "early_stopping_rounds": 5,
}
SIGKAN_PARAMS = {
    "target_mode": "delta",
    "device": "cpu",
    "units": 4,
    "signature_level": 2,
    "dropout": 0.0,
    "epochs": 2,
    "batch_size": 64,
    "learning_rate": 0.01,
    "patience": 2,
    "keras_backend": "torch",
}
GNN_PARAMS = {
    "target_mode": "delta",
    "device": "cpu",
    "graph": "learned",
    "correlation_threshold": 0.3,
    "hidden_dim": 8,
    "heads": 2,
    "num_layers": 1,
    "dropout": 0.0,
    "epochs": 2,
    "batch_size": 64,
    "learning_rate": 0.01,
    "patience": 2,
}


def _forbid_test(prepared):
    original = prepared.window_set

    def wrapped(horizon, split):
        splits = (split,) if isinstance(split, str) else tuple(split)
        if "test" in splits:
            raise AssertionError("fit no debe abrir el test")
        return original(horizon, split)

    prepared.window_set = wrapped


def _fit_predict(cls, name, params, synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    train, val = prep.window_set(1, "train"), prep.window_set(1, "val")
    _forbid_test(prep)
    model = cls(ModelConfig(name=name, params=params), seed=0)
    model.fit(train, val)
    frame = validate(model.predict(val))
    assert set(frame["model"]) == {name}
    assert set(frame["split"]) == {"val"}
    assert len(frame) == 4 * len(val)
    return model, val


def test_lightgbm_fit_predict_and_cpu_determinism(synthetic_raw, cfg):
    pytest.importorskip("lightgbm")
    from iaq.models.lightgbm import LightGBMModel

    model, val = _fit_predict(LightGBMModel, "lightgbm", LGB_PARAMS, synthetic_raw, cfg)
    again = LightGBMModel(ModelConfig(name="lightgbm", params=LGB_PARAMS), seed=0)
    prep = prepare_data(synthetic_raw, cfg)
    again.fit(prep.window_set(1, "train"), prep.window_set(1, "val"))
    np.testing.assert_allclose(model.predict_array(val), again.predict_array(val))


def test_sigkan_fit_predict_and_cpu_determinism(synthetic_raw, cfg):
    pytest.importorskip("sigkan")
    from iaq.models.sigkan import SigKANModel

    model, val = _fit_predict(SigKANModel, "sigkan", SIGKAN_PARAMS, synthetic_raw, cfg)
    assert model.n_parameters > 0
    assert model.device == "cpu"
    again = SigKANModel(ModelConfig(name="sigkan", params=SIGKAN_PARAMS), seed=0)
    prep = prepare_data(synthetic_raw, cfg)
    again.fit(prep.window_set(1, "train"), prep.window_set(1, "val"))
    np.testing.assert_allclose(model.predict_array(val), again.predict_array(val), atol=1e-5)


def test_gnn_fit_predict_correlation_and_cpu_determinism(synthetic_raw, cfg):
    pytest.importorskip("torch_geometric")
    from iaq.models.gnn import GNNModel

    model, val = _fit_predict(GNNModel, "gnn", GNN_PARAMS, synthetic_raw, cfg)
    assert model.extra_metadata["graph"] == "learned"
    assert len(model.extra_metadata["adjacency"]) == 10
    corr_params = {**GNN_PARAMS, "graph": "correlation"}
    corr_model, _ = _fit_predict(GNNModel, "gnn", corr_params, synthetic_raw, cfg)
    assert corr_model.extra_metadata["graph"] == "correlation"
    again = GNNModel(ModelConfig(name="gnn", params=GNN_PARAMS), seed=0)
    prep = prepare_data(synthetic_raw, cfg)
    again.fit(prep.window_set(1, "train"), prep.window_set(1, "val"))
    np.testing.assert_allclose(model.predict_array(val), again.predict_array(val), atol=1e-5)
    reloaded = GNNModel(ModelConfig(name="gnn", params=GNN_PARAMS), seed=0)
    reloaded.load_checkpoint(1, prep.window_set(1, "val"))
    np.testing.assert_allclose(model.predict_array(val), reloaded.predict_array(val), atol=1e-5)


def test_chronos_fake_pipeline_matches_persistence_and_skips_future(synthetic_raw, cfg):
    pytest.importorskip("chronos")
    from iaq.models.chronos import ChronosModel

    class _Fake:
        def __init__(self):
            self.saw_future = False

        def predict(self, inputs, prediction_length, batch_size=32, **kwargs):
            out = []
            for item in inputs:
                self.saw_future = self.saw_future or "future_covariates" in item
                target = np.asarray(item["target"])
                pred = np.zeros((target.shape[0], 9, prediction_length), dtype=np.float64)
                pred[:, 4, :] = target[:, -1][:, None]
                out.append(pred)
            return out

    prep = prepare_data(synthetic_raw, cfg)
    params = {
        "target_mode": "level",
        "device": "cpu",
        "standardize": False,
        "future_covariates": False,
        "batch_size": 16,
    }
    fake = _Fake()
    model = ChronosModel(ModelConfig(name="chronos", params=params), seed=0)
    model.pipeline = fake
    train, val = prep.window_set(1, "train"), prep.window_set(1, "val")
    _forbid_test(prep)
    model.fit(train, val)
    frame = validate(model.predict(val))
    assert not fake.saw_future
    np.testing.assert_allclose(model.predict_array(val), val.current_targets())
    assert set(frame["model"]) == {"chronos"}

    params["future_covariates"] = True
    other = ChronosModel(ModelConfig(name="chronos", params=params), seed=0)
    other.pipeline = _Fake()
    other.fit(train, val)
    other.predict_array(val)
    assert other.pipeline.saw_future


def test_tune_lightgbm_does_not_open_test(synthetic_raw, cfg, tmp_path):
    pytest.importorskip("lightgbm")
    pytest.importorskip("optuna")
    from iaq.tune import tune_one

    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "lightgbm.yaml").write_text(
        "name: lightgbm\nimplemented: true\nparams:\n"
        "  target_mode: delta\n  n_trials: 1\n  lags: [1, 2]\n"
        "  window_stats: [mean]\n  n_estimators: 15\n  learning_rate: 0.1\n"
        "  num_leaves: 7\n  min_child_samples: 1\n  early_stopping_rounds: 3\n"
    )
    scoped = cfg.model_copy(update={"root": tmp_path})
    prep = prepare_data(synthetic_raw, scoped)
    _forbid_test(prep)
    path = tune_one("lightgbm", 1, scoped, prep, configs, n_trials=1)
    assert path.exists()
    assert "target_mode" in path.read_text()

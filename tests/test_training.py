"""Protocolo delta/level, sin abrir el test."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from iaq.data import Prepared, prepare_data
from iaq.models.gnn import train_correlation
from iaq.training import (
    TrialPruned,
    reconstruct,
    report_epoch,
    resolve_device,
    standardized_mae,
    target_mode,
    training_targets,
)


def test_zero_delta_is_persistence(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    windows = prep.window_set(1, "val")
    zeros = np.zeros((len(windows), 4))
    got = reconstruct(windows, zeros, "delta")
    np.testing.assert_allclose(got, windows.current_targets())
    assert standardized_mae(training_targets(windows, "delta"), zeros) >= 0


def test_level_roundtrip_matches_inverse(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    windows = prep.window_set(1, "val")
    target = training_targets(windows, "level")
    np.testing.assert_allclose(reconstruct(windows, target, "level"), windows.targets())


def test_target_mode_rejects_unknown():
    with pytest.raises(ValueError, match="target_mode"):
        target_mode({"target_mode": "residual"})


def test_resolve_device_cpu_does_not_need_a_gpu():
    assert resolve_device("cpu") == "cpu"


def test_correlation_ignores_val_and_test(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    before = train_correlation(prep)
    raw = prep.raw.copy()
    held_out = prep.rows.index[prep.rows["block"].isin(["val", "test"])]
    raw.loc[held_out, "CO2"] = 0
    changed = Prepared(
        raw, prep.rows, prep.segments, prep.windows, prep.scaler, prep.report, prep.window_length
    )
    np.testing.assert_array_equal(before, train_correlation(changed))
    raw.loc[prep.rows.index[prep.rows["block"] == "train"], "CO2"] += 50
    touched = Prepared(
        raw, prep.rows, prep.segments, prep.windows, prep.scaler, prep.report, prep.window_length
    )
    assert not np.array_equal(before, train_correlation(touched))


def test_report_epoch_prunes_only_when_a_trial_asks():
    report_epoch(None, 1.0, 0)

    class Trial:
        def report(self, score, step):
            self.seen = (score, step)

        def should_prune(self):
            return True

    trial = Trial()
    with pytest.raises(TrialPruned):
        report_epoch(trial, 0.2, 3)
    assert trial.seen == (0.2, 3)


def test_freeze_keeps_comments_and_stores_each_horizon(tmp_path):
    from iaq.hparams import freeze_params, materialize, resolve_params

    path = tmp_path / "lightgbm.yaml"
    path.write_text(
        "# comentario\nname: lightgbm\nimplemented: true\nparams:\n"
        "  learning_rate: 0.05\n  num_leaves: 31\n",
        encoding="utf-8",
    )
    freeze_params(path, {"learning_rate": 0.1, "num_leaves": 63}, 1, reuse_for_all=False)
    freeze_params(path, {"learning_rate": 0.05, "num_leaves": 15}, 10, reuse_for_all=False)
    freeze_params(
        path,
        {"learning_rate": 0.1, "num_leaves": 31},
        10,
        reuse_for_all=False,
        also_horizons=[1],
    )
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# comentario")
    assert text.count("frozen_by_horizon") == 1
    params = yaml.safe_load(text)["params"]
    assert params["learning_rate"] == 0.05
    assert resolve_params(params, 1)["num_leaves"] == 31
    assert resolve_params(params, 10)["learning_rate"] == 0.1
    assert resolve_params(params, 10)["num_leaves"] == 31
    with pytest.raises(ValueError, match="frozen_by_horizon"):
        resolve_params(params, 30)
    dest = materialize(tmp_path, "lightgbm", 1, tmp_path / "out")
    written = (dest / "lightgbm.yaml").read_text(encoding="utf-8")
    assert "frozen_by_horizon" not in written
    assert "num_leaves: 31" in written

    shared = tmp_path / "sigkan.yaml"
    shared.write_text(
        "# se conserva\nname: sigkan\nimplemented: true\nparams:\n"
        "  units: 16\n  learning_rate: 0.001\n",
        encoding="utf-8",
    )
    freeze_params(shared, {"units": 8, "learning_rate": 0.0003}, 10, reuse_for_all=True)
    frozen = shared.read_text(encoding="utf-8")
    assert frozen.startswith("# se conserva")
    assert "units: 8" in frozen and "learning_rate: 0.0003" in frozen


def test_materialize_keeps_flow_lists(tmp_path):
    from iaq.config import load_model_config
    from iaq.hparams import materialize

    dest = materialize(Path("configs"), "lightgbm", 1, tmp_path)
    text = (dest / "lightgbm.yaml").read_text(encoding="utf-8")
    assert "lags: [1, 2, 3, 5, 10, 20, 30]" in text
    cfg = load_model_config("lightgbm", dest)
    assert cfg.params["num_leaves"] == 63
    assert cfg.params["lags"] == [1, 2, 3, 5, 10, 20, 30]
    assert "frozen_by_horizon" not in cfg.params


def test_run_metadata_records_torch_threads(synthetic_raw, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("IAQ_TRAINED_BY", "tester")
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "persistence.yaml").write_text(
        "name: persistence\nseeds: [0]\nimplemented: true\nparams:\n  torch_threads: 3\n",
        encoding="utf-8",
    )
    from iaq.data import prepare_data
    from iaq.results import read_metadata
    from iaq.train import train_one
    from tests.conftest import make_cfg

    cfg = make_cfg(tmp_path)
    path = train_one("persistence", 1, 0, cfg, prepare_data(synthetic_raw, cfg), configs)
    recorded = read_metadata(path)["torch_threads"]
    assert recorded == 3
    assert recorded == torch.get_num_threads()


def test_trials_remaining_stops_at_the_target():
    from iaq.tune import trials_remaining

    assert trials_remaining(8, 20) == 12
    assert trials_remaining(30, 30) == 0
    assert trials_remaining(31, 30) == 0


def test_tune_budget_matches_the_decision():
    from iaq.config import load_model_config
    from iaq.tune import tune_horizons

    for name in ("sigkan", "gnn"):
        model = load_model_config(name)
        assert tune_horizons(model, (1, 10, 30)) == [10, 30]
        assert model.params["device"] == "cpu"
        assert model.params["torch_threads"] == 6
        assert model.params["n_trials"] == 20
        assert model.params["epochs"] == 40
        assert model.params["patience"] == 8
        assert model.params["pruner"] == "median"
        assert model.params["sampler_startup_trials"] == 5
    lightgbm = load_model_config("lightgbm")
    assert tune_horizons(lightgbm, (1, 10, 30)) == [1, 10, 30]
    assert lightgbm.params["n_trials"] == 30
    assert lightgbm.seeds == (0,)
    assert load_model_config("chronos").params["device"] == "cpu"
    with pytest.raises(ValueError, match="tune_horizons"):
        tune_horizons(load_model_config("sigkan"), (1, 30))

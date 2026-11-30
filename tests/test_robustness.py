"""La falla de sensor no toca train ni val, y sin falla el pronóstico no cambia."""

import numpy as np
import pandas as pd

from iaq.columns import CONTEXT, INPUTS, TARGETS
from iaq.config import ModelConfig
from iaq.data import prepare_data
from iaq.models.persistence import PersistenceModel
from iaq.results import to_frame
from iaq.robustness import _NOTE, FailedWindows, degradation_table, public_note, scenarios
from tests.conftest import make_raw


def _test_windows(tmp_path):
    from tests.conftest import make_cfg

    raw = make_raw([200, 120, 300])
    cfg = make_cfg(tmp_path, window_length=5, horizons=(1,), gap=0)
    prep = prepare_data(raw, cfg)
    return prep, prep.window_set(1, "test")


def test_checkpoint_dir_can_be_redirected(tmp_path, monkeypatch):
    monkeypatch.setenv("IAQ_CHECKPOINT_DIR", str(tmp_path))
    from iaq.training import checkpoint_dir

    assert checkpoint_dir() == tmp_path


def test_scenarios_keep_context_and_skip_last_valid_on_a_full_window():
    found = scenarios(30)
    assert len(found) == 18
    assert ("CO2", 10, "last") in found
    assert ("CO2", 30, "mean") in found
    assert ("CO2", 30, "last") not in found
    assert not set(CONTEXT) & {sensor for sensor, _, _ in found}


def test_failure_rejects_train_and_does_not_change_it(tmp_path):
    prep, _test = _test_windows(tmp_path)
    train = prep.window_set(1, "train")
    before = train.inputs()
    try:
        FailedWindows(train, "CO2", 2, "last")
    except ValueError:
        pass
    else:
        raise AssertionError("train no debe aceptar una falla de sensor")
    np.testing.assert_array_equal(train.inputs(), before)


def test_no_failure_reproduces_persistence(tmp_path):
    _prep, test = _test_windows(tmp_path)
    model = PersistenceModel(ModelConfig(name="persistence"), 0)
    plain = model.predict(test)
    intact = model.predict(FailedWindows(test, "CO2", 0, "mean"))
    pd.testing.assert_frame_equal(plain, intact)


def test_last_valid_and_train_mean_only_touch_the_failed_sensor(tmp_path):
    prep, test = _test_windows(tmp_path)
    clean = test.inputs(scaled=False)
    last = FailedWindows(test, "CO2", 2, "last").inputs(scaled=False)
    column = list(INPUTS).index("CO2")
    source = clean[:, -3, column]
    np.testing.assert_allclose(last[:, -2, column], source)
    np.testing.assert_allclose(last[:, -1, column], source)
    other = [index for index in range(len(INPUTS)) if index != column]
    np.testing.assert_array_equal(last[:, :, other], clean[:, :, other])

    scaled = FailedWindows(test, "Humidity", 2, "mean").inputs(scaled=True)
    humidity = list(INPUTS).index("Humidity")
    assert np.all(scaled[:, -2:, humidity] == 0.0)
    assert not np.all(scaled[:, :-2, humidity] == 0.0)

    model = PersistenceModel(ModelConfig(name="persistence"), 0)
    plain = model.predict(test)
    humid = model.predict(FailedWindows(test, "Humidity", 2, "mean"))
    pd.testing.assert_frame_equal(plain, humid)
    dropped = model.predict(FailedWindows(test, "CO2", 2, "last"))
    co2_plain = plain.loc[plain["target"] == "CO2", "y_pred"].to_numpy()
    co2_dropped = dropped.loc[dropped["target"] == "CO2", "y_pred"].to_numpy()
    assert not np.allclose(co2_plain, co2_dropped)
    same = plain.loc[plain["target"] == "TVOC", "y_pred"].to_numpy()
    still = dropped.loc[dropped["target"] == "TVOC", "y_pred"].to_numpy()
    np.testing.assert_array_equal(same, still)
    full = prep.window_length
    try:
        FailedWindows(test, "CO2", full, "last")
    except ValueError:
        pass
    else:
        raise AssertionError("k = L no tiene último valor válido")


def _four(y_pred: np.ndarray) -> pd.DataFrame:
    return to_frame(
        sample_id=np.zeros(4, dtype=np.int64),
        segment_id=np.zeros(4, dtype=np.int64),
        split=np.array(["test"] * 4),
        target=list(TARGETS),
        horizon=10,
        seed=0,
        model="persistence",
        y_true=np.array([500.0, 10.0, 5.0, 10.0]),
        y_pred=y_pred,
    )


def test_degradation_is_zero_without_a_change_and_positive_when_it_worsens():
    clean = _four(np.array([500.0, 10.0, 5.0, 10.0]))
    same = _four(np.array([500.0, 10.0, 5.0, 10.0]))
    same["sensor"] = "CO2"
    same["k"] = 10
    same["imputation"] = "last"
    scales = {target: 10.0 for target in TARGETS}
    table = degradation_table(clean, same, scales, 40.0)
    assert len(table) == 4
    assert np.allclose(table["mae_delta"], 0.0)
    assert np.allclose(table["mae_std_delta"], 0.0)
    assert np.allclose(table["macro_f1_delta"], 0.0)

    worse = _four(np.array([1500.0, 800.0, 40.0, 80.0]))
    worse["sensor"] = "CO2"
    worse["k"] = 10
    worse["imputation"] = "mean"
    table = degradation_table(clean, worse, scales, 40.0)
    assert (table["mae_delta"] > 0).all()
    assert (table["mae_std_delta"] > 0).all()


def test_public_note_waits_for_the_three_experts():
    assert public_note({"sigkan", "chronos"}) == _NOTE
    assert public_note({"sigkan", "gnn"}) == _NOTE
    assert public_note({"sigkan", "gnn", "chronos", "lightgbm"}) == ""

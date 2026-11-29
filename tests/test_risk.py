import numpy as np
import pytest

from iaq.risk import (
    LEVEL_NAMES,
    co2_level,
    is_high,
    pm10_level,
    pm25_level,
    risk_level,
    risk_level_frame,
    tvoc_level,
)


@pytest.mark.parametrize(
    ("fn", "below", "above", "lv_below", "lv_above"),
    [
        (tvoc_level, 64, 65, 1, 2),
        (tvoc_level, 220, 221, 2, 3),
        (tvoc_level, 660, 661, 3, 4),
        (co2_level, 799, 800, 1, 2),
        (co2_level, 999, 1000, 2, 3),
        (pm25_level, 15, 16, 1, 2),
        (pm10_level, 39, 40, 1, 3),
    ],
)
def test_edges(fn, below, above, lv_below, lv_above):
    assert fn(np.array([below]))[0] == lv_below
    assert fn(np.array([above]))[0] == lv_above


def test_continuous_values_use_lower_bounds():
    assert tvoc_level(np.array([64.99, 220.4, 220.99, 660.5]))[[0, 1, 2, 3]].tolist() == [
        1,
        2,
        2,
        3,
    ]
    assert co2_level(np.array([799.9, 999.99]))[[0, 1]].tolist() == [1, 2]


def test_pm10_cutoff_configurable():
    assert pm10_level(np.array([40]), cutoff=45)[0] == 1
    assert pm10_level(np.array([45]), cutoff=45)[0] == 3


def test_risk_is_max_of_categories():
    lv = risk_level(
        co2=np.array([400, 850, 400, 400, 1200]),
        tvoc=np.array([0, 0, 700, 0, 100]),
        pm25=np.array([5, 5, 5, 20, 5]),
        pm10=np.array([10, 10, 10, 10, 50]),
    )
    assert lv.tolist() == [1, 2, 4, 2, 3]


def test_frame_and_high():
    import pandas as pd

    df = pd.DataFrame({"CO2": [400, 1000], "TVOC": [0, 0], "PM2.5": [0, 0], "PM10": [0, 0]})
    assert risk_level_frame(df).tolist() == [1, 3]
    assert is_high(np.array([1, 2, 3, 4])).tolist() == [False, False, True, True]
    assert LEVEL_NAMES[4] == "Very High"


def test_nan_raises():
    with pytest.raises(ValueError, match="NaN"):
        co2_level(np.array([np.nan]))

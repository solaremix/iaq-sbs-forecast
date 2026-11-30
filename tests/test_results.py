import numpy as np
import pandas as pd
import pandera.errors
import pytest

from iaq.results import (
    COLUMNS,
    list_prediction_files,
    prediction_path,
    read_all_predictions,
    read_metadata,
    read_predictions,
    to_frame,
    write_predictions,
)


def _frame(model="persistence", horizon=1, seed=0, n=6):
    targets = ["CO2", "TVOC", "PM2.5", "PM10"]
    sid = np.repeat(np.arange(n // 2) + 100, 2)
    return to_frame(
        sample_id=sid,
        segment_id=np.zeros(n, int),
        split=["val", "test"] * (n // 2),
        target=[targets[i % 4] for i in range(n)],
        horizon=horizon,
        seed=seed,
        model=model,
        y_true=np.linspace(1, 2, n),
        y_pred=np.linspace(1, 2, n) + 0.1,
    )


def test_roundtrip_with_metadata(tmp_path):
    df = _frame()
    path = write_predictions(df, tmp_path, {"trained_by": "tester", "commit": "abc"})
    assert path == prediction_path(tmp_path, "persistence", 1, 0)
    assert path.name == "h1_s0.parquet"
    back = read_predictions(path)
    assert tuple(back.columns) == COLUMNS
    assert len(back) == len(df)
    assert read_metadata(path)["trained_by"] == "tester"


def test_read_all(tmp_path):
    write_predictions(_frame(horizon=1), tmp_path)
    write_predictions(_frame(horizon=10), tmp_path)
    write_predictions(_frame(model="gnn", seed=3), tmp_path)
    assert len(list_prediction_files(tmp_path)) == 3
    assert len(list_prediction_files(tmp_path, "gnn")) == 1
    all_ = read_all_predictions(tmp_path)
    assert set(all_["model"]) == {"persistence", "gnn"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.assign(split="holdout"),
        lambda d: d.assign(target="Level"),
        lambda d: d.assign(y_pred=np.nan),
        lambda d: d.assign(y_true=np.inf),
        lambda d: d.assign(extra=1),
        lambda d: d[list(reversed(d.columns))],
        lambda d: pd.concat([d, d.iloc[:1]]),  # clave duplicada
        lambda d: d.assign(model="Bad Name"),
    ],
)
def test_invalid_frames_rejected(tmp_path, mutate):
    with pytest.raises((pandera.errors.SchemaErrors, pandera.errors.SchemaError)):
        write_predictions(mutate(_frame()), tmp_path)


def test_one_file_per_model_horizon_seed(tmp_path):
    df = pd.concat([_frame(horizon=1), _frame(horizon=10)], ignore_index=True)
    with pytest.raises(ValueError, match="horizon"):
        write_predictions(df, tmp_path)


def test_read_detects_path_mismatch(tmp_path):
    path = write_predictions(_frame(), tmp_path)
    wrong = path.with_name("h10_s0.parquet")
    path.rename(wrong)
    with pytest.raises(ValueError, match="no coincide"):
        read_predictions(wrong)


def test_robustness_folder_is_ignored(tmp_path):
    write_predictions(_frame(), tmp_path)
    hidden = _frame(model="robustness")
    write_predictions(hidden, tmp_path)
    nested = tmp_path / "robustness" / "persistence"
    write_predictions(_frame(), nested)
    found = list_prediction_files(tmp_path)
    assert [path.parent.name for path in found] == ["persistence"]
    loaded = read_all_predictions(tmp_path)
    assert set(loaded["model"]) == {"persistence"}


def test_read_all_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_all_predictions(tmp_path)

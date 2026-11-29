import json

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

from iaq.metrics import (
    concentration_metrics,
    confusion,
    diebold_mariano,
    dm_table,
    high_risk_scores,
    macro_f1,
    mae,
    r2,
    risk_frame,
    risk_metrics,
    rmse,
)
from iaq.results import to_frame

TARGETS = ["CO2", "TVOC", "PM2.5", "PM10"]


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_regression_metrics_match_sklearn(rng):
    y = rng.normal(500, 100, 300)
    p = y + rng.normal(0, 30, 300)
    assert mae(y, p) == pytest.approx(skm.mean_absolute_error(y, p))
    assert rmse(y, p) == pytest.approx(np.sqrt(skm.mean_squared_error(y, p)))
    assert r2(y, p) == pytest.approx(skm.r2_score(y, p))


@pytest.mark.parametrize(("y", "p"), [([3, 3, 3], [3, 3, 3]), ([3, 3, 3], [1, 2, 3])])
def test_r2_constant_target_matches_sklearn(y, p):
    assert r2(np.array(y, float), np.array(p, float)) == skm.r2_score(y, p)


def test_classification_metrics_match_sklearn(rng):
    yt = rng.integers(1, 5, 500)
    yp = np.where(rng.random(500) < 0.7, yt, rng.integers(1, 5, 500))
    assert macro_f1(yt, yp) == pytest.approx(skm.f1_score(yt, yp, average="macro"))
    precision, recall = high_risk_scores(yt, yp)
    assert precision == pytest.approx(skm.precision_score(yt >= 3, yp >= 3))
    assert recall == pytest.approx(skm.recall_score(yt >= 3, yp >= 3))
    np.testing.assert_array_equal(
        confusion(yt, yp), skm.confusion_matrix(yt, yp, labels=[1, 2, 3, 4])
    )


def test_macro_f1_missing_classes_matches_sklearn():
    yt = np.array([1, 1, 2, 2, 1])
    yp = np.array([1, 3, 2, 1, 1])
    assert macro_f1(yt, yp) == pytest.approx(skm.f1_score(yt, yp, average="macro", zero_division=0))
    assert high_risk_scores(np.array([1, 2]), np.array([1, 2])) == (0.0, 0.0)


def _preds(model, y_true, y_pred, target="CO2", horizon=1, seed=0, split="test", start=0):
    n = len(y_true)
    return to_frame(
        sample_id=np.arange(start, start + n),
        segment_id=np.zeros(n, int),
        split=[split] * n,
        target=[target] * n,
        horizon=horizon,
        seed=seed,
        model=model,
        y_true=y_true,
        y_pred=y_pred,
    )


def test_skill_and_co2_floor():
    y = np.array([400.0, 400.0, 600.0, 800.0])
    base = _preds("persistence", y, y + 20)  # MAE 20
    good = _preds("gnn", y, y + np.array([0, 0, 10, 10]))  # MAE 5
    m = concentration_metrics(pd.concat([base, good], ignore_index=True))
    m = m.set_index("model")
    assert m.loc["persistence", "skill"] == pytest.approx(0.0)
    assert m.loc["gnn", "skill"] == pytest.approx(1 - 5 / 20)
    assert m.loc["gnn", "mae_co2_gt400"] == pytest.approx(10.0)
    assert m.loc["gnn", "n_co2_gt400"] == 2


def test_skill_without_baseline_is_nan():
    y = np.array([1.0, 2.0])
    m = concentration_metrics(_preds("gnn", y, y, target="TVOC"))
    assert np.isnan(m.loc[0, "skill"]) and np.isnan(m.loc[0, "mae_co2_gt400"])


def test_risk_frame_joins_four_targets():
    true = {"CO2": [400, 1000], "TVOC": [0, 0], "PM2.5": [0, 20], "PM10": [0, 0]}
    pred = {"CO2": [900, 400], "TVOC": [0, 700], "PM2.5": [0, 0], "PM10": [0, 50]}
    df = pd.concat(
        [
            _preds("m", np.array(true[t], float), np.array(pred[t], float), target=t)
            for t in TARGETS
        ],
        ignore_index=True,
    )
    rf = risk_frame(df)
    assert rf["level_true"].tolist() == [1, 3]
    assert rf["level_pred"].tolist() == [2, 4]
    rm = risk_metrics(rf)
    assert rm.loc[0, "accuracy"] == 0.0
    assert rm.loc[0, "high_recall"] == 1.0 and rm.loc[0, "high_precision"] == 1.0
    cm = np.array(json.loads(rm.loc[0, "confusion_matrix"]))
    assert cm[0, 1] == 1 and cm[2, 3] == 1


def test_risk_frame_drops_incomplete_samples():
    df = pd.concat(
        [_preds("m", np.ones(3), np.ones(3), target=t) for t in TARGETS[:3]], ignore_index=True
    )
    assert risk_frame(df).empty


def _dm_reference(e1, e2, h):
    """Implementación directa de las fórmulas, independiente de la del paquete."""
    d = np.abs(e1) - np.abs(e2)
    n = len(d)
    dbar = d.mean()
    acov = [np.sum((d[k:] - dbar) * (d[: n - k] - dbar)) / n for k in range(h)]
    v = (acov[0] + 2 * sum(acov[1:])) / n
    dm = dbar / np.sqrt(v)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    from scipy.stats import t

    return dm, 2 * t.sf(abs(dm), n - 1)


@pytest.mark.parametrize("h", [1, 3, 10])
def test_dm_matches_reference(rng, h):
    e1 = rng.normal(0, 1, 400)
    e2 = rng.normal(0, 1.3, 400)
    stat, p = diebold_mariano(e1, e2, h)
    ref_stat, ref_p = _dm_reference(e1, e2, h)
    assert stat == pytest.approx(ref_stat)
    assert p == pytest.approx(ref_p)


def test_dm_properties(rng):
    e1 = rng.normal(0, 1, 500)
    e2 = rng.normal(0, 3, 500)
    stat, p = diebold_mariano(e1, e2, 1)
    assert stat < 0 and p < 1e-6
    stat2, p2 = diebold_mariano(e2, e1, 1)
    assert stat2 == pytest.approx(-stat) and p2 == pytest.approx(p)
    assert np.isnan(diebold_mariano(e1, e1, 1)[0])


def test_dm_table_pairs_seeds(rng):
    y = rng.normal(500, 50, 200)
    parts = [_preds("persistence", y, y + rng.normal(0, 20, 200), seed=0)]
    parts += [_preds("gnn", y, y + rng.normal(0, 5, 200), seed=s) for s in (0, 1, 2)]
    parts += [_preds("gnn", y, y, split="val", seed=0)]
    dm = dm_table(pd.concat(parts, ignore_index=True))
    assert len(dm) == 3
    assert set(dm["seed_b"]) == {0} and set(dm["seed_a"]) == {0, 1, 2}
    assert (dm["model_a"] == "gnn").all() and (dm["dm_stat"] < 0).all()
    assert set(dm["split"]) == {"test"}


def test_summaries_average_seeds_on_test_only():
    from iaq.evaluate import concentration_summary, risk_summary

    concentration = pd.DataFrame(
        [
            dict(
                model="gnn",
                split="test",
                target="CO2",
                horizon=1,
                seed=0,
                mae=1.0,
                rmse=2.0,
                r2=0.5,
                skill=0.1,
            ),
            dict(
                model="gnn",
                split="test",
                target="CO2",
                horizon=1,
                seed=1,
                mae=3.0,
                rmse=4.0,
                r2=0.7,
                skill=0.3,
            ),
            dict(
                model="gnn",
                split="val",
                target="CO2",
                horizon=1,
                seed=0,
                mae=9.0,
                rmse=9.0,
                r2=0.0,
                skill=0.0,
            ),
        ]
    )
    summary = concentration_summary(concentration)
    assert len(summary) == 1
    assert summary.loc[0, "mae_mean"] == pytest.approx(2.0)
    assert summary.loc[0, "mae_std"] == pytest.approx(np.std([1.0, 3.0], ddof=1))
    risk = pd.DataFrame(
        [
            dict(
                model="gnn",
                split="test",
                horizon=1,
                seed=0,
                macro_f1=0.4,
                high_precision=0.5,
                high_recall=0.6,
            ),
            dict(
                model="gnn",
                split="test",
                horizon=1,
                seed=1,
                macro_f1=0.6,
                high_precision=0.7,
                high_recall=0.8,
            ),
        ]
    )
    got = risk_summary(risk)
    assert got.loc[0, "high_precision_mean"] == pytest.approx(0.6)
    assert got.loc[0, "high_recall_mean"] == pytest.approx(0.7)

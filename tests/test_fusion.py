"""Fusión con paneles sintéticos: el ajuste no ve test y la compuerta elige al experto perfecto."""

from __future__ import annotations

import numpy as np
import pytest

from iaq.fusion import (
    BestFusion,
    ExpertPanel,
    MeanFusion,
    WeightedFusion,
    bspline_basis,
    iter_group_folds,
    open_uniform_knots,
    resolve_experts,
    temporal_split,
)
from iaq.fusion import _run_job as run_job
from iaq.results import validate


def _panel(
    split: str, *, perfect: str | None = None, n: int = 40, n_segments: int = 2, offset: int = 0
) -> ExpertPanel:
    rng = np.random.default_rng(0)
    segment = np.arange(n) % n_segments
    context_id = segment % 2
    y = rng.normal(0, 1, (n, 4))
    noise = rng.normal(0, 1, (n, 2, 4))
    if perfect == "by_context":
        noise[:, 0] = np.where(context_id[:, None] == 0, 0.0, noise[:, 0])
        noise[:, 1] = np.where(context_id[:, None] == 1, 0.0, noise[:, 1])
        preds = y[:, None, :] + noise
    elif perfect == "first":
        preds = np.stack([y, y + 5], axis=1)
    else:
        preds = y[:, None, :] + noise
    context = np.zeros((n, 4))
    context[:, 0] = np.where(context_id == 0, -1.5, 1.5)
    return ExpertPanel(
        sample_id=np.arange(n) + offset,
        segment_id=segment,
        split=np.full(n, split, dtype=object),
        context=context,
        context_raw=context.copy(),
        y_true=y,
        preds=preds,
        experts=["sigkan", "chronos"],
        horizon=1,
        target_mean=np.zeros(4),
        target_scale=np.ones(4),
    )


def test_bspline_basis_partitions_unity():
    knots = open_uniform_knots(6, 3, -2.0, 2.0)
    x = np.linspace(-2.0, 2.0, 21)
    basis = bspline_basis(x, knots, 3)
    assert basis.shape == (21, 6)
    assert np.allclose(basis.sum(axis=1), 1.0)


def test_temporal_split_keeps_a_gap_and_short_segments_in_train():
    sample_id = np.arange(220)
    segment = np.array([0] * 20 + [1] * 200)
    train, val = temporal_split(sample_id, segment, train_frac=0.70, gap=30)
    assert set(range(20)).issubset(set(train.tolist()))
    assert set(range(20)).isdisjoint(set(val.tolist()))
    seg_train = train[train >= 20]
    seg_val = val[val >= 20]
    assert len(seg_train) == int(np.floor(0.70 * 200))
    assert seg_train.max() + 30 <= seg_val.min()
    assert set(seg_train.tolist()).isdisjoint(set(seg_val.tolist()))


def test_group_folds_do_not_mix_segments():
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    seen = 0
    for train_idx, val_idx in iter_group_folds(groups, 4):
        seen += 1
        assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
    assert seen == 4


def test_fit_rejects_test_rows():
    with pytest.raises(ValueError, match="validación"):
        MeanFusion().fit(_panel("test"))


def test_mean_is_exact():
    panel = _panel("val")
    fitted = MeanFusion().fit(panel)
    assert np.allclose(MeanFusion().predict(panel, fitted), panel.preds.mean(axis=1))


def test_weighted_weights_lie_on_the_simplex_and_pick_a_perfect_expert():
    panel = _panel("val", perfect="first")
    fitted = WeightedFusion().fit(panel)
    weights = fitted.weights_
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.all(weights >= -1e-8)
    assert np.all(weights[:, 0] > 0.9)


def test_best_copies_the_expert_with_lower_val_mae():
    panel = _panel("val", perfect="first")
    fitted = BestFusion().fit(panel)
    out = BestFusion().predict(panel, fitted)
    assert np.allclose(out, panel.preds[:, 0, :])


def test_missing_expert_requires_the_flag(tmp_path):
    with pytest.raises(ValueError, match="allow-missing"):
        resolve_experts(tmp_path, ["sigkan", "gnn"], 1, 0, allow_missing=False)
    folder = tmp_path / "sigkan"
    folder.mkdir()
    (folder / "h1_s0.parquet").write_bytes(b"")
    present, missing = resolve_experts(tmp_path, ["sigkan", "gnn"], 1, 0, allow_missing=True)
    assert present == ["sigkan"]
    assert missing == ["gnn"]


def test_run_job_reads_test_only_after_fitting(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake(prepared, root, experts, horizon, seed, split):
        calls.append(split)
        return _panel(split, offset=0 if split == "val" else 1_000)

    monkeypatch.setattr("iaq.fusion.load_expert_panel", fake)
    path = run_job(
        prepared=None,
        root=tmp_path,
        params={"cv": "temporal"},
        method="mean",
        experts=["sigkan", "chronos"],
        name="fusion_mean",
        horizon=1,
        seed=0,
        missing=["gnn"],
        who="tester",
        commit="abc",
    )
    assert calls == ["val", "val", "test"]
    frame = validate(__import__("pandas").read_parquet(path))
    assert set(frame["split"]) == {"val", "test"}
    assert set(frame["model"]) == {"fusion_mean"}


def test_gate_selects_the_perfect_expert_in_each_context():
    pytest.importorskip("torch")
    from iaq.fusion import GateFusion

    panel = _panel("val", perfect="by_context", n=80, n_segments=8)
    params = {
        "cv": "group",
        "n_splits": 4,
        "gate_epochs": 80,
        "gate_patience": 30,
        "gate_lr": 0.08,
        "batch_size": 80,
        "kan_bases": [6],
        "kan_l2": [0.0],
        "mlp_hidden": [8],
        "mlp_l2": [0.0],
    }
    for kind, name in (("kan", "fusion_kan_gate"), ("mlp", "fusion_mlp_gate")):
        fitted = GateFusion(kind, params, seed=0, name=name).fit(panel)
        weights = {
            (row["People density"], row["expert"]): row["weight"]
            for row in fitted.context_weights_
            if row["target"] == "CO2"
        }
        assert weights[(-1.5, "sigkan")] > 0.9
        assert weights[(1.5, "chronos")] > 0.9


def test_temporal_cv_learns_the_expert_of_each_context():
    pytest.importorskip("torch")
    from iaq.fusion import GateFusion

    panel = _panel("val", perfect="by_context", n=400, n_segments=2)
    params = {
        "cv": "temporal",
        "train_frac": 0.70,
        "gap": 30,
        "gate_epochs": 80,
        "gate_patience": 25,
        "gate_lr": 0.08,
        "batch_size": 128,
        "kan_bases": [6],
        "kan_l2": [0.0],
        "mlp_hidden": [8],
        "mlp_l2": [0.0],
    }
    fitted = GateFusion("kan", params, seed=0, name="fusion_kan_gate").fit(panel)
    assert fitted.chosen_["cv"] == "temporal"
    assert fitted.chosen_["epochs"] >= 1
    weights = {
        (row["People density"], row["expert"]): row["weight"]
        for row in fitted.context_weights_
        if row["target"] == "CO2"
    }
    assert weights[(-1.5, "sigkan")] > 0.9
    assert weights[(1.5, "chronos")] > 0.9


def test_format_roundtrip_uses_pandera(tmp_path, monkeypatch):
    def fake(*args, **kwargs):
        split = args[-1]
        return _panel(split, offset=0 if split == "val" else 1_000)

    monkeypatch.setattr("iaq.fusion.load_expert_panel", fake)
    path = run_job(
        prepared=None,
        root=tmp_path,
        params={"ridge_alphas": [1.0], "cv": "group", "n_splits": 2},
        method="ridge",
        experts=["sigkan", "chronos"],
        name="fusion_ridge",
        horizon=1,
        seed=0,
        missing=[],
        who="tester",
        commit="abc",
    )
    validate(__import__("pandas").read_parquet(path))

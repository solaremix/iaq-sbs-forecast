from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from iaq.columns import INPUTS, LABELS, SEGMENT_KEYS, TARGETS
from iaq.data import (
    DataIntegrityError,
    Scaler,
    build_windows,
    compute_segments,
    load_prepared,
    load_raw,
    prepare_data,
    save_prepared,
    split_segment,
)
from iaq.utils import sha256_file
from tests.conftest import make_cfg, make_raw


def test_labels_are_never_inputs_or_targets():
    assert not set(LABELS) & set(INPUTS)
    assert not set(LABELS) & set(TARGETS)
    assert "People" not in INPUTS
    assert len(INPUTS) == 10 and set(TARGETS) <= set(INPUTS)


def test_segments_change_on_any_key_and_on_return_to_previous_values():
    df = make_raw([3, 4, 5])
    # tramo 2 repite exactamente el contexto del tramo 0 → sigue siendo un tramo nuevo
    df.loc[
        7:, ["People", "People density", "Normal ventilation", "Natural ventilation", "Door open"]
    ] = df.loc[
        0, ["People", "People density", "Normal ventilation", "Natural ventilation", "Door open"]
    ].to_numpy()
    seg = compute_segments(df)
    assert seg.tolist() == [0] * 3 + [1] * 4 + [2] * 5


def test_split_segment_long_is_divided_with_gaps(cfg):
    s = split_segment(0, 100, 300, window_length=5, max_horizon=3, split=cfg.split, gap=3)
    assert s.divided
    assert s.blocks == {"train": (100, 240), "val": (243, 270), "test": (273, 300)}


def test_split_segment_threshold_is_L_plus_hmax(cfg):
    # n = 100 → val = [70+g, 85), test = [85+g, 100); con g = 7 cada bloque tiene 8 = L + h_max
    s = split_segment(0, 0, 100, window_length=5, max_horizon=3, split=cfg.split, gap=7)
    assert s.divided
    s = split_segment(0, 0, 100, window_length=5, max_horizon=3, split=cfg.split, gap=8)
    assert not s.divided and s.blocks == {"train": (0, 100)}


def test_float_rounding_does_not_lose_rows(cfg):
    # 0.7 + 0.15 = 0.8499999… en coma flotante; con n = 20, c2 debe ser 17, no 16
    s = split_segment(0, 0, 200, window_length=1, max_horizon=1, split=cfg.split, gap=0)
    assert s.blocks["val"] == (140, 170) and s.blocks["test"] == (170, 200)


def test_prepare_preserves_row_order_and_duplicates(synthetic_raw, cfg):
    raw = pd.concat([synthetic_raw.iloc[:5], synthetic_raw.iloc[:5]], ignore_index=True)
    raw = pd.concat([raw, synthetic_raw], ignore_index=True)
    raw.index.name = "sample_id"
    prep = prepare_data(raw, cfg)
    assert prep.rows.index.equals(raw.index)
    assert len(prep.raw) == len(raw)
    pd.testing.assert_frame_equal(prep.raw, raw)


@pytest.mark.parametrize("gap", [None, 0, 2, 5])
def test_windows_never_cross_segments_or_blocks(synthetic_raw, tmp_path, gap):
    cfg = make_cfg(tmp_path, gap=gap)
    prep = prepare_data(synthetic_raw, cfg)
    seg = prep.rows["segment_id"].to_numpy()
    block = prep.rows["block"].to_numpy()
    L = cfg.window_length
    for h, w in prep.windows.items():
        assert len(w) > 0
        for t, s, split in w.itertuples(index=False):
            span = slice(t - L + 1, t + h + 1)  # entrada + objetivo
            assert t - L + 1 >= 0
            assert (seg[span] == s).all(), f"h={h} t={t} cruza tramos"
            assert (block[span] == split).all(), f"h={h} t={t} cruza bloques"


def test_windows_are_exhaustive_within_blocks(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    L = cfg.window_length
    for h in cfg.horizons:
        expected = sum(
            max(0, (b - a) - L - h + 1) for s in prep.segments for a, b in s.blocks.values()
        )
        assert len(prep.windows[h]) == expected
        assert prep.windows[h]["sample_id"].is_unique


def test_same_divided_segments_for_all_horizons(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    for s in prep.segments:
        for h in cfg.horizons:
            w = prep.windows[h]
            splits = set(w.loc[w["segment_id"] == s.segment_id, "split"])
            if s.divided:
                assert splits == {"train", "val", "test"}
            else:
                assert splits <= {"train"}


def test_short_segments_go_to_train(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    by_id = {s.segment_id: s for s in prep.segments}
    assert [i for i, s in by_id.items() if not s.divided] == [2, 3, 5]
    assert prep.report["segments_train_only"] == [2, 3, 5]
    assert set(prep.rows.loc[prep.rows["segment_id"].isin([2, 3, 5]), "block"]) == {"train"}


def test_scaler_only_sees_train(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    corrupted = synthetic_raw.copy()
    not_train = prep.rows["block"] != "train"
    assert not_train.any()
    # solo columnas que no definen tramos (si no, cambiaría el split)
    free = [c for c in INPUTS if c not in SEGMENT_KEYS]
    corrupted.loc[not_train, free] = 1e9
    prep2 = prepare_data(corrupted, cfg)
    assert prep2.scaler == prep.scaler
    expected = Scaler.fit(synthetic_raw.loc[prep.rows["block"] == "train"])
    np.testing.assert_allclose(prep.scaler.mean, expected.mean)
    np.testing.assert_allclose(prep.scaler.scale, expected.scale)


def test_scaler_constant_column_and_roundtrip(tmp_path):
    df = pd.DataFrame({c: np.arange(10.0) for c in INPUTS})
    df["Door open"] = 1.0
    sc = Scaler.fit(df)
    z = sc.transform(df)
    assert np.isfinite(z).all()
    np.testing.assert_allclose(sc.inverse_transform(z), df[list(INPUTS)].to_numpy())
    sc.save(tmp_path / "s.json")
    assert Scaler.load(tmp_path / "s.json") == sc


def test_window_set_arrays(synthetic_raw, cfg):
    prep = prepare_data(synthetic_raw, cfg)
    ws = prep.window_set(3, "val")
    x = ws.inputs(scaled=False)
    assert x.shape == (len(ws), cfg.window_length, len(INPUTS))
    t = ws.sample_ids[0]
    expected = synthetic_raw[list(INPUTS)].to_numpy(float)[t - cfg.window_length + 1 : t + 1]
    np.testing.assert_array_equal(x[0], expected)
    np.testing.assert_array_equal(
        ws.targets()[0], synthetic_raw[list(TARGETS)].to_numpy(float)[t + 3]
    )
    np.testing.assert_array_equal(
        ws.current_targets()[0], synthetic_raw[list(TARGETS)].to_numpy(float)[t]
    )
    xs = ws.inputs(scaled=True)
    np.testing.assert_allclose(prep.scaler.inverse_transform(xs[0]), expected)
    assert set(ws.index["split"]) == {"val"}


def test_report_contents(synthetic_raw, cfg):
    rep = prepare_data(synthetic_raw, cfg).report
    assert rep["n_segments"] == 7
    assert sum(rep["rows_per_split"].values()) == len(synthetic_raw)
    assert set(rep["windows_per_split"]) == {"h1", "h3"}
    assert rep["n_segments_divided"] + rep["n_segments_train_only"] == 7


def test_save_load_roundtrip_and_stale_detection(synthetic_raw, tmp_path):
    raw_path = tmp_path / "raw.csv"
    synthetic_raw.to_csv(raw_path, index=False)
    cfg = make_cfg(tmp_path, sha256=sha256_file(raw_path))
    prep = prepare_data(load_raw(raw_path, cfg.sha256), cfg)
    save_prepared(prep, cfg.path("processed"))
    loaded = load_prepared(cfg)
    assert loaded.scaler == prep.scaler
    for h in cfg.horizons:
        pd.testing.assert_frame_equal(loaded.windows[h], prep.windows[h])
    assert loaded.segments == prep.segments
    with pytest.raises(DataIntegrityError, match="prepare"):
        load_prepared(make_cfg(tmp_path, sha256=cfg.sha256, window_length=6))


def test_load_raw_rejects_wrong_hash(synthetic_raw, tmp_path):
    p = tmp_path / "raw.csv"
    synthetic_raw.to_csv(p, index=False)
    with pytest.raises(DataIntegrityError, match="SHA-256"):
        load_raw(p, "f" * 64)


def test_build_windows_empty():
    assert build_windows([], 5, 1).empty

"""Complementariedad con errores sintéticos: el oráculo y la correlación por contexto."""

from __future__ import annotations

import numpy as np
import pandas as pd

from iaq.columns import CONTEXT, TARGETS
from iaq.complementarity import context_correlations, oracle_and_segments, pair_correlations


def _frame(model: str, y_pred: np.ndarray, *, seed: int = 0, split: str = "val") -> pd.DataFrame:
    n = len(y_pred)
    rows = []
    for target_index, target in enumerate(TARGETS):
        rows.append(
            pd.DataFrame(
                {
                    "sample_id": np.arange(n),
                    "segment_id": np.array([0, 1] * (n // 2)),
                    "split": split,
                    "target": target,
                    "horizon": 10,
                    "seed": seed,
                    "model": model,
                    "y_true": np.zeros(n),
                    "y_pred": y_pred[:, target_index],
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_identical_errors_correlate_at_one():
    rng = np.random.default_rng(0)
    error = rng.normal(size=(40, 4))
    table = pair_correlations(
        {"sigkan": _frame("sigkan", error), "chronos": _frame("chronos", error)}
    )
    assert np.allclose(table["signed_corr"], 1.0)
    assert np.allclose(table["abs_corr"], 1.0)


def test_oracle_is_zero_when_one_expert_always_wins():
    weak = np.full((20, 4), 2.0)
    strong = np.full((20, 4), 0.2)
    table = oracle_and_segments(
        {"sigkan": _frame("sigkan", weak), "chronos": _frame("chronos", strong)}
    )
    oracle = table[table["kind"] == "oracle"]
    assert set(oracle["winner"]) == {"chronos"}
    assert np.allclose(oracle["oracle_fraction"], 0.0)
    assert set(table.loc[table["kind"] == "segment", "winner"]) == {"chronos"}


def test_oracle_counts_samples_where_the_other_expert_is_closer():
    n = 20
    chronos = np.full((n, 4), 1.0)
    sigkan = np.full((n, 4), 1.2)
    sigkan[:2] = 0.0
    table = oracle_and_segments(
        {"sigkan": _frame("sigkan", sigkan), "chronos": _frame("chronos", chronos)}
    )
    oracle = table[(table["kind"] == "oracle") & (table["target"] == "CO2")].iloc[0]
    assert oracle["winner"] == "chronos"
    assert oracle["oracle_fraction"] == 2 / 20


def test_context_correlation_is_only_on_validation_and_differs_by_context():
    n = 40
    shared = np.linspace(-1, 1, n)
    sigkan = np.column_stack([shared] * 4)
    chronos = sigkan.copy()
    chronos[n // 2 :] *= -1
    context = pd.DataFrame(
        np.column_stack([np.array([0.0] * (n // 2) + [1.0] * (n // 2)), np.zeros((n, 3))]),
        index=np.arange(n),
        columns=list(CONTEXT),
    )
    table = context_correlations(
        {
            "sigkan": _frame("sigkan", sigkan),
            "chronos": _frame("chronos", chronos, split="val"),
        },
        context,
    )
    assert set(table["split"]) == {"val"}
    co2 = table[table["target"] == "CO2"].sort_values("People density")
    assert len(co2) == 2
    assert co2["signed_corr"].iloc[0] > 0.9
    assert co2["signed_corr"].iloc[1] < -0.9

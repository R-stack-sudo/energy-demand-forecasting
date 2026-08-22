"""Tests for the cross-validation protocol and metrics.

The fold-boundary tests matter more than they look. An off-by-one that lets a
training window include its own cutoff hour would improve every reported number
and would be invisible in the results table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg
from eload import cv, metrics


@pytest.fixture(scope="module")
def index() -> pd.DatetimeIndex:
    return pd.date_range("2019-01-01", "2024-04-30 23:00", freq="h", name="datetime")


def test_folds_are_expanding_and_disjoint(index: pd.DatetimeIndex) -> None:
    folds = cv.expanding_origin_folds(index)
    assert len(folds) >= 5

    for prev, nxt in zip(folds, folds[1:]):
        assert len(nxt.train_index) > len(prev.train_index), "history must expand"

    for fold in folds:
        assert fold.train_index.max() < fold.cutoff
        assert fold.test_index.min() >= fold.cutoff
        assert not fold.train_index.intersection(fold.test_index).size
        assert len(fold.test_index) == cfg.EVAL_BLOCK_HOURS


def test_test_blocks_cover_both_seasons(index: pd.DatetimeIndex) -> None:
    """The regional story lives in the monsoon; testing only in January would
    measure the one season where the regions look most alike."""
    months = {f.cutoff.month for f in cv.expanding_origin_folds(index)}
    assert len(months) >= 2, f"all evaluation blocks fall in month(s) {months}"


def test_sanity_check_rejects_a_leaky_fold(index: pd.DatetimeIndex) -> None:
    fold = cv.expanding_origin_folds(index)[0]
    bad = cv.Fold(
        name="bad",
        cutoff=fold.cutoff,
        train_index=index[index <= fold.cutoff],   # includes the cutoff hour
        test_index=fold.test_index,
    )
    with pytest.raises(AssertionError, match="reaches the cutoff"):
        cv.sanity_check_fold(bad, horizon=1)


def test_lags_never_reach_inside_the_horizon() -> None:
    for h in cfg.HORIZONS:
        lags = cv.lags_for_horizon(h)
        assert lags, f"no lags available at horizon {h}"
        assert min(lags) >= h, f"horizon {h} got a lag of {min(lags)}"


def test_every_horizon_gets_usable_history() -> None:
    """A horizon left with one or two lags cannot express weekly structure."""
    for h in cfg.HORIZONS:
        assert len(cv.lags_for_horizon(h)) >= 4, (
            f"horizon {h} has only {len(cv.lags_for_horizon(h))} lags"
        )


def test_metrics_agree_with_hand_computation() -> None:
    y = pd.Series([100.0, 200.0, 300.0, 400.0])
    p = np.array([110.0, 190.0, 330.0, 360.0])

    assert metrics.mae(y, p) == pytest.approx(np.mean([10, 10, 30, 40]))
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt(np.mean([100, 100, 900, 1600])))
    assert metrics.mape(y, p) == pytest.approx(
        np.mean([10 / 100, 10 / 200, 30 / 300, 40 / 400]) * 100
    )


def test_metrics_ignore_nan_pairs() -> None:
    y = pd.Series([100.0, np.nan, 300.0])
    p = np.array([110.0, 200.0, np.nan])
    assert metrics.mae(y, p) == pytest.approx(10.0)


def test_mase_is_one_for_the_seasonal_naive_it_normalises_by() -> None:
    rng = np.random.default_rng(0)
    insample = np.cumsum(rng.normal(0, 1, 2000)) + 100
    # A "forecast" whose errors are exactly seasonal-naive differences.
    y = pd.Series(insample[168:368])
    p = insample[:200]
    value = metrics.mase(y, p, insample, season=168)
    assert 0.5 < value < 2.0, value


def test_peak_hour_error_uses_circular_distance() -> None:
    idx = pd.date_range("2022-01-01", periods=48, freq="h")
    actual = pd.Series(np.tile(np.arange(24), 2).astype(float), index=idx)
    # Predicted peak sits one hour later, wrapping past midnight on day 1.
    shifted = np.roll(actual.to_numpy(), 1)
    out = metrics.peak_hour_error(actual, shifted)
    assert out["peak_hour_mae"] <= 1.0


def test_rank_models_prefers_consistency_over_one_good_fold() -> None:
    rows = []
    for fold in ("f1", "f2", "f3"):
        rows.append({"series": "national", "horizon": 24, "fold": fold,
                     "model": "steady", "mape": 2.0})
        rows.append({"series": "national", "horizon": 24, "fold": fold,
                     "model": "spiky", "mape": 0.1 if fold == "f1" else 9.0})
    ranked = cv.rank_models(pd.DataFrame(rows))
    steady = ranked.loc[ranked["model"] == "steady", "mean_rank"].iloc[0]
    spiky = ranked.loc[ranked["model"] == "spiky", "mean_rank"].iloc[0]
    assert steady < spiky

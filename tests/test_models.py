"""Tests for the model zoo.

`test_model_names_are_unique` exists because of a real bug: `DriftedSeasonalNaive`
inherited `SeasonalNaive.__init__`, which assigns `self.name` and so shadowed the
subclass's class attribute. Both baselines were labelled `naive_weekly`, and the
results table silently averaged two different models together under one name.
Nothing in the output looked wrong - there was simply one fewer model than there
should have been.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg
from eload import cv, features, models


@pytest.fixture(scope="module")
def series() -> pd.Series:
    idx = pd.date_range("2019-01-01", periods=24 * 400, freq="h", name="datetime")
    t = np.arange(len(idx))
    rng = np.random.default_rng(0)
    return pd.Series(
        100_000 + 9_000 * np.sin(2 * np.pi * t / 24)
        + 2_500 * np.sin(2 * np.pi * t / 168)
        + 4 * t + rng.normal(0, 700, len(idx)),
        index=idx, name="national",
    )


@pytest.fixture(scope="module")
def design(series: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.DataFrame({s: series.to_numpy() for s in cfg.SERIES}, index=series.index)
    frame["max_temp"] = 28.0
    frame["temp_is_climatology"] = False
    return features.build_feature_matrix(frame, "national",
                                         lags=cv.lags_for_horizon(24), min_lag=24)


def test_model_names_are_unique(series: pd.Series) -> None:
    for horizon in cfg.HORIZONS:
        zoo = models.build_model_zoo(series, horizon)
        names = [m.name for m in zoo]
        assert len(names) == len(set(names)), (
            f"duplicate model names at horizon {horizon}: "
            f"{sorted(n for n in names if names.count(n) > 1)}"
        )


def test_seasonal_naive_reaches_back_far_enough(series: pd.Series) -> None:
    """The lookup must never land inside the forecast horizon."""
    for horizon in cfg.HORIZONS:
        for season in (24, 168):
            m = models.SeasonalNaive(series, horizon, season=season)
            assert m.effective_lag >= horizon
            assert m.effective_lag % season == 0


def test_seasonal_naive_predicts_the_right_observation(series: pd.Series) -> None:
    m = models.SeasonalNaive(series, horizon=24, season=168)
    probe = series.index[5_000:5_010]
    pred = m.predict(pd.DataFrame(index=probe))
    expected = series.reindex(probe - pd.Timedelta(hours=168)).to_numpy()
    np.testing.assert_allclose(pred, expected)


def test_every_model_fits_and_predicts(series: pd.Series, design) -> None:
    X, y = design
    ok = y.notna()
    X_tr, y_tr = X.loc[ok].iloc[:6000], y.loc[ok].iloc[:6000]
    X_te = X.loc[ok].iloc[6000:6200]

    for model in models.build_model_zoo(series, horizon=24):
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        assert len(pred) == len(X_te), model.name
        assert np.isfinite(np.asarray(pred, dtype=float)).all(), model.name


def test_drift_correction_moves_the_forecast_with_the_trend(series: pd.Series) -> None:
    """On a rising series the drifted baseline must sit above the plain one."""
    plain = models.SeasonalNaive(series, horizon=168, season=168)
    drift = models.DriftedSeasonalNaive(series, horizon=168, season=168)
    frame = pd.DataFrame(index=series.index[-500:])

    plain.fit(frame, series)
    drift.fit(frame, series)
    assert drift.drift > 0
    assert np.nanmean(drift.predict(frame)) > np.nanmean(plain.predict(frame))

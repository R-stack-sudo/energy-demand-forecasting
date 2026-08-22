"""Numerical proof that the feature matrix is causal.

The central test is `test_future_perturbation_does_not_change_past_features`:
it rebuilds the whole design matrix after corrupting every observation past a
cut point, and asserts that not one feature value at or before the cut moved.
That is a stronger guarantee than inspecting the code, because it catches
leakage introduced by any future edit to `features.py`, including in code paths
nobody remembered to review.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg
from eload import features


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    """Two years of synthetic hourly load with realistic multi-seasonality."""
    idx = pd.date_range("2019-01-01", periods=24 * 730, freq="h", name="datetime")
    rng = np.random.default_rng(0)
    t = np.arange(len(idx))
    signal = (
        100_000
        + 8_000 * np.sin(2 * np.pi * t / 24)
        + 3_000 * np.sin(2 * np.pi * t / 168)
        + 12_000 * np.sin(2 * np.pi * t / 8766)
        + 5 * t
        + rng.normal(0, 800, len(idx))
    )
    df = pd.DataFrame({s: signal * (1 + 0.05 * i) for i, s in enumerate(cfg.SERIES)},
                      index=idx)
    df["max_temp"] = 25 + 6 * np.sin(2 * np.pi * t / 8766)
    df["temp_is_climatology"] = False
    return df


def test_future_perturbation_does_not_change_past_features(frame: pd.DataFrame) -> None:
    """Corrupt the future; the past must not move by a single float."""
    target = "national"
    cut = len(frame) // 2

    X_ref, y_ref = features.build_feature_matrix(frame, target)

    corrupted = frame.copy()
    rng = np.random.default_rng(1)
    for col in cfg.SERIES:
        vals = corrupted[col].to_numpy(copy=True)
        vals[cut:] = rng.normal(1e6, 1e5, len(vals) - cut)
        corrupted[col] = vals

    X_bad, _ = features.build_feature_matrix(corrupted, target)

    assert list(X_ref.columns) == list(X_bad.columns)

    head_ref = X_ref.iloc[:cut]
    head_bad = X_bad.iloc[:cut]
    diff = (head_ref - head_bad).abs()
    offenders = diff.max()[lambda s: s.fillna(0) > 1e-9]

    assert offenders.empty, (
        "these features changed when only future target values were altered, "
        f"so they read the future: {offenders.to_dict()}"
    )
    assert y_ref.iloc[:cut].equals(frame[target].iloc[:cut])


def test_lag_features_are_exact_shifts(frame: pd.DataFrame) -> None:
    target = "national"
    X, _ = features.build_feature_matrix(frame, target)
    for lag in (1, 24, 168):
        expected = frame[target].shift(lag)
        pd.testing.assert_series_equal(
            X[f"lag_{lag}"], expected, check_names=False, check_freq=False
        )


def test_rolling_window_excludes_current_observation(frame: pd.DataFrame) -> None:
    """roll_mean_24 at t must equal the mean of t-24 .. t-1, not t-23 .. t."""
    target = "national"
    X, _ = features.build_feature_matrix(frame, target)
    s = frame[target]

    probe = 5_000
    manual = s.iloc[probe - 24:probe].mean()
    assert X["roll_mean_24"].iloc[probe] == pytest.approx(manual, rel=1e-12)

    leaky = s.iloc[probe - 23:probe + 1].mean()
    assert X["roll_mean_24"].iloc[probe] != pytest.approx(leaky, rel=1e-12)


def test_no_raw_load_series_survive_into_features(frame: pd.DataFrame) -> None:
    """Regions must never see each other, and nothing may see the raw target.

    National is the exact sum of the five regions in this dataset, so leaving
    any raw series in the matrix would hand a regional model the answer.
    """
    for target in ("national", "southern"):
        X, _ = features.build_feature_matrix(frame, target)
        overlap = set(X.columns) & set(cfg.SERIES)
        assert not overlap, f"raw load columns leaked into features: {overlap}"


def test_non_causal_parameters_are_rejected(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="causal"):
        features.add_lag_features(frame, "national", lags=(0,))
    with pytest.raises(ValueError, match="causal"):
        features.add_rolling_features(frame, "national", windows=(24,), min_lag=0)


def test_calendar_and_holiday_features_are_index_only(frame: pd.DataFrame) -> None:
    """Calendar features are known in advance, so they may depend on the index
    but must not depend on any observed value."""
    scrambled = frame.copy()
    rng = np.random.default_rng(2)
    for col in cfg.SERIES:
        scrambled[col] = rng.normal(5e5, 1e5, len(scrambled))

    X_ref, _ = features.build_feature_matrix(frame, "national")
    X_scr, _ = features.build_feature_matrix(scrambled, "national")

    calendar_like = [
        c for c in X_ref.columns
        if not c.startswith(("lag_", "roll_", "diff_"))
    ]
    pd.testing.assert_frame_equal(X_ref[calendar_like], X_scr[calendar_like])


def test_covid_terms_cover_the_lockdown_window(frame: pd.DataFrame) -> None:
    X, _ = features.build_feature_matrix(frame, "national")
    assert X.loc["2020-04-15", "is_lockdown"].eq(1).all()
    assert X.loc["2020-02-15", "is_lockdown"].eq(0).all()
    # Recovery ramp decays monotonically after the lockdown lifts.
    ramp = X.loc["2020-06-01":"2020-10-31", "covid_recovery"]
    assert ramp.iloc[0] > ramp.iloc[-1] >= 0.0
    assert X.loc["2019-06-01", "covid_recovery"].eq(0.0).all()

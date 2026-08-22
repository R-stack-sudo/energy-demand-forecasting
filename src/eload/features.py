"""Phase 3 - feature construction, built to be provably leak-free.

The single invariant this module enforces: **every feature at timestamp t is
computable from information available strictly before t**, with the exception
of calendar and holiday fields, which are known arbitrarily far in advance, and
the monthly temperature regressor, which is treated as a known covariate (see
the caveat in `add_temperature_features`).

Concretely that means every rolling statistic is computed on a shifted series,
never on the raw one. `df[c].rolling(24).mean()` includes the current
observation and would hand the model its own answer; `df[c].shift(1).rolling(24)`
does not. `tests/test_leakage.py` asserts this property numerically rather than
trusting the code to be read correctly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg

# India's national lockdown ran 2020-03-25 to 2020-05-31, followed by staged
# "Unlock" reopening through 2020. Load fell to ~76% of the prior-year level at
# the trough, which is far outside anything the seasonal components can absorb.
# Left unmodelled it contaminates every window that spans it.
LOCKDOWN_START = pd.Timestamp("2020-03-25")
LOCKDOWN_END = pd.Timestamp("2020-05-31")
RECOVERY_END = pd.Timestamp("2020-10-31")

DEFAULT_LAGS = (1, 2, 3, 24, 25, 48, 168, 169, 336, 8766)
DEFAULT_ROLL_WINDOWS = (24, 168)


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour, weekday, month and week-structure flags.

    Saturday and Sunday get separate flags rather than one ``is_weekend``:
    the Indian working week treats Sunday as the universal off-day while
    Saturday is widely a working or half-working day, so collapsing them
    averages away a real difference in the load shape.
    """
    out = df.copy()
    idx = out.index

    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["dayofyear"] = idx.dayofyear
    out["year"] = idx.year
    out["day"] = idx.day
    out["weekofyear"] = idx.isocalendar().week.to_numpy().astype(int)
    out["quarter"] = idx.quarter

    out["is_sunday"] = (idx.dayofweek == 6).astype(int)
    out["is_saturday"] = (idx.dayofweek == 5).astype(int)
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    # Linear time index. Load grows 7-10% a year here, and a pure lag model has
    # no way to express that; an explicit trend term gives the linear branch a
    # fighting chance and gives the tree branch something to split on.
    out["t_index"] = np.arange(len(out), dtype=float)

    return out


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """sin/cos encodings so hour 23 sits next to hour 0.

    Needed by the linear and neural branches, which otherwise see midnight as
    maximally distant from 23:00. Trees do not need this but are unharmed.
    """
    out = df.copy()
    idx = out.index

    for name, values, period in (
        ("hour", idx.hour.to_numpy(), 24.0),
        ("dow", idx.dayofweek.to_numpy(), 7.0),
        ("doy", idx.dayofyear.to_numpy(), 365.25),
        ("month", idx.month.to_numpy(), 12.0),
    ):
        angle = 2.0 * np.pi * values / period
        out[f"{name}_sin"] = np.sin(angle)
        out[f"{name}_cos"] = np.cos(angle)

    return out


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Indian national holiday flags, plus distance-to-holiday.

    Diwali gets a multi-day window rather than a single flag: the festival
    period runs roughly five days and depresses industrial load across all of
    it, not only on the gazetted date.
    """
    import holidays as holidays_lib

    out = df.copy()
    years = sorted(set(out.index.year))
    cal = holidays_lib.India(years=years)

    dates = pd.Series(out.index.date, index=out.index)
    out["is_holiday"] = dates.map(lambda d: d in cal).astype(int)

    names = dates.map(lambda d: cal.get(d) or "")
    out["is_diwali"] = names.str.contains("Diwali", case=False, na=False).astype(int)
    out["is_holi"] = names.str.contains("Holi", case=False, na=False).astype(int)

    # Widen Diwali to +/-2 days around each gazetted date.
    diwali_dates = [d for d, n in cal.items() if "Diwali" in n]
    window = pd.Series(0, index=out.index, dtype=int)
    for d in diwali_dates:
        start = pd.Timestamp(d) - pd.Timedelta(days=2)
        end = pd.Timestamp(d) + pd.Timedelta(days=2, hours=23)
        window.loc[start:end] = 1
    out["is_diwali_window"] = window

    holiday_days = pd.DatetimeIndex(sorted({pd.Timestamp(d) for d in cal}))
    day_stamps = pd.DatetimeIndex(out.index.normalize())
    if len(holiday_days):
        pos = holiday_days.searchsorted(day_stamps)
        nxt = np.where(pos < len(holiday_days), pos, len(holiday_days) - 1)
        prv = np.clip(pos - 1, 0, len(holiday_days) - 1)
        out["days_to_holiday"] = (
            (holiday_days[nxt].to_numpy() - day_stamps.to_numpy())
            / np.timedelta64(1, "D")
        ).clip(0, 60)
        out["days_since_holiday"] = (
            (day_stamps.to_numpy() - holiday_days[prv].to_numpy())
            / np.timedelta64(1, "D")
        ).clip(0, 60)
    else:
        out["days_to_holiday"] = 60.0
        out["days_since_holiday"] = 60.0

    # A holiday landing next to a weekend produces a longer shutdown.
    out["is_bridge_day"] = (
        (out["is_holiday"] == 0)
        & (out["is_weekend"] == 0)
        & ((out["days_to_holiday"] == 1) | (out["days_since_holiday"] == 1))
    ).astype(int)

    return out


def add_covid_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lockdown indicator and a linear recovery ramp.

    Two terms, because the shock had two shapes: a hard step during the
    national lockdown, and a gradual return over the following months. A single
    dummy would force the model to treat June 2020 as fully normal.
    """
    out = df.copy()
    idx = out.index

    out["is_lockdown"] = ((idx >= LOCKDOWN_START) & (idx <= LOCKDOWN_END)).astype(int)

    ramp = np.zeros(len(idx), dtype=float)
    in_recovery = (idx > LOCKDOWN_END) & (idx <= RECOVERY_END)
    span = (RECOVERY_END - LOCKDOWN_END).total_seconds()
    elapsed = (idx[in_recovery] - LOCKDOWN_END).total_seconds()
    ramp[in_recovery] = 1.0 - elapsed / span
    out["covid_recovery"] = ramp

    return out


def add_temperature_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived terms on the monthly max-temperature regressor.

    Two caveats travel with these features and must be repeated wherever the
    results are reported:

    1. The source resolution is *monthly*, so within a month every hour shares
       one value. It can express the annual cycle but cannot explain a heatwave.
    2. Only 2019-01 to 2021-12 is measured. The remaining 43.7% of rows carry a
       calendar-month climatology, flagged by ``temp_is_climatology``.

    Cooling and heating degree terms use a 24 degC base, near the observed
    monthly minimum, so CDD carries almost all of the signal in this range.
    """
    out = df.copy()
    if "max_temp" not in out.columns:
        return out

    base = 24.0
    out["cdd"] = (out["max_temp"] - base).clip(lower=0)
    out["hdd"] = (base - out["max_temp"]).clip(lower=0)
    out["temp_sq"] = out["max_temp"] ** 2
    out["temp_is_climatology"] = out["temp_is_climatology"].astype(int)
    return out


# --------------------------------------------------------------------------- #
# Target-derived features - the leak-sensitive part
# --------------------------------------------------------------------------- #
def add_lag_features(
    df: pd.DataFrame,
    target: str,
    lags: tuple[int, ...] = DEFAULT_LAGS,
) -> pd.DataFrame:
    """Plain shifted copies of the target. Safe by construction for lag >= 1."""
    out = df.copy()
    for lag in lags:
        if lag < 1:
            raise ValueError(f"lag must be >= 1 to stay causal, got {lag}")
        out[f"lag_{lag}"] = out[target].shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame,
    target: str,
    windows: tuple[int, ...] = DEFAULT_ROLL_WINDOWS,
    min_lag: int = 1,
) -> pd.DataFrame:
    """Rolling mean/std/min/max over a window ending at ``t - min_lag``.

    The shift is applied *before* the rolling call. Rolling first and shifting
    after would give the same column name and a subtly different, leaking,
    quantity.
    """
    if min_lag < 1:
        raise ValueError(f"min_lag must be >= 1 to stay causal, got {min_lag}")

    out = df.copy()
    base = out[target].shift(min_lag)

    for w in windows:
        roll = base.rolling(w, min_periods=max(2, w // 4))
        out[f"roll_mean_{w}"] = roll.mean()
        out[f"roll_std_{w}"] = roll.std()
        out[f"roll_min_{w}"] = roll.min()
        out[f"roll_max_{w}"] = roll.max()

    # Same-hour-yesterday vs same-hour-last-week: a cheap momentum signal that
    # tells the model whether the level is drifting up or down week on week.
    if "lag_24" in out.columns and "lag_168" in out.columns:
        out["diff_24_168"] = out["lag_24"] - out["lag_168"]
    if "lag_1" in out.columns and "lag_24" in out.columns:
        out["diff_1_24"] = out["lag_1"] - out["lag_24"]

    return out


def build_feature_matrix(
    df: pd.DataFrame,
    target: str,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    windows: tuple[int, ...] = DEFAULT_ROLL_WINDOWS,
    min_lag: int = 1,
    drop_incomplete: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Assemble the full design matrix for one series.

    Every other load series is dropped: forecasting `northern` from the
    contemporaneous `national` value would be leakage of the worst kind, since
    national is the exact sum of the regions and therefore contains the answer.

    Returns ``(X, y)`` aligned on the same index. Rows where long lags are
    undefined keep NaN unless ``drop_incomplete`` is set; the gradient-boosting
    models consume NaN natively and dropping would cost the first year of data.
    """
    if target not in df.columns:
        raise KeyError(f"target {target!r} not in frame")

    out = df.copy()
    out = add_calendar_features(out)
    out = add_cyclical_features(out)
    out = add_holiday_features(out)
    out = add_covid_features(out)
    out = add_temperature_features(out)
    out = add_lag_features(out, target, lags)
    out = add_rolling_features(out, target, windows, min_lag)

    y = out[target].copy()

    # Drop every raw load column, target included. Anything derived from the
    # target survives only as an explicit lag or rolling statistic.
    feature_cols = [c for c in out.columns if c not in cfg.SERIES]
    X = out[feature_cols]

    if drop_incomplete:
        keep = X.notna().all(axis=1)
        X, y = X.loc[keep], y.loc[keep]

    return X, y


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Group feature names for reporting importance by family."""
    groups: dict[str, list[str]] = {
        "calendar": [], "cyclical": [], "holiday": [], "covid": [],
        "temperature": [], "lag": [], "rolling": [], "other": [],
    }
    for c in columns:
        if c.startswith("lag_"):
            groups["lag"].append(c)
        elif c.startswith(("roll_", "diff_")):
            groups["rolling"].append(c)
        elif c.startswith(("is_diwali", "is_holi", "is_holiday", "days_to_holiday",
                           "days_since_holiday", "is_bridge_day")):
            groups["holiday"].append(c)
        elif c.startswith(("is_lockdown", "covid_")):
            groups["covid"].append(c)
        elif c in {"max_temp", "cdd", "hdd", "temp_sq", "temp_is_climatology"}:
            groups["temperature"].append(c)
        elif c.endswith(("_sin", "_cos")):
            groups["cyclical"].append(c)
        elif c in {"hour", "dayofweek", "month", "dayofyear", "year", "day",
                   "weekofyear", "quarter", "is_sunday", "is_saturday",
                   "is_weekend", "t_index"}:
            groups["calendar"].append(c)
        else:
            groups["other"].append(c)
    return {k: v for k, v in groups.items() if v}

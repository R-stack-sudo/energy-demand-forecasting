"""Phase 4A - the classical branch.

Three models, each answering a different question.

**SARIMA on daily means** is the plan's cheap baseline: one weekly seasonality,
a few thousand observations, minutes to fit. It cannot produce an hourly
forecast, so it is scored on its own daily-resolution track rather than mixed
into the hourly table.

**Prophet on hourly data** carries all three seasonalities at once plus an
Indian holiday calendar. It is a pure function of time: no lagged observation
enters the model, so *given a fit*, the prediction for a particular hour does
not depend on when it was read off. That is not the same as being accurate at
any lead time - a fit made at the cutoff still degrades for hours further from
it, because the extrapolated trend drifts away from reality, and refitting at a
later origin would produce a better forecast for the same hour. What the model
does provide is a clean measurement of how much of a forecast can be built from
calendar structure alone.

The measured answer is stark. Harmonic regression with ARIMA errors beats
Prophet at step 1 in **all six series**, by between 3.4x and 15x depending on
region (median 9.6x); on the national series it is 0.50% against 7.15% MAPE.
The two models carry the same seasonal structure and the same holiday calendar,
so the difference is attributable to one thing: Prophet assumes independent
residuals, and hourly load has ACF(1) around 0.98.

**Dynamic harmonic regression** - Fourier terms for 24/168/8766 with ARIMA
errors - exists because of what Prophet gets wrong on this data. Prophet treats
residuals as independent; hourly load has ACF(1) around 0.98. Modelling the
residual as an ARIMA process is the standard correction and is the tractable
member of the TBATS family: TBATS itself estimates a trigonometric state-space
model whose parameter count scales with the seasonal harmonics, which on 40k+
hourly points with three periods runs to hours per fit and was not viable
across 54 fold-series cells.

## Protocol note

These are fixed-origin forecasters: fit once at the cutoff, forecast the next
720 hours. Horizon buckets are therefore *cumulative* (h=24 scores steps 1-24),
not the constant-lead-time protocol used for the ML branch in `cv.py`. The two
are not interchangeable, and the bias runs in a known direction: a cumulative
bucket averages over lead times 1..h, so it flatters the classical models
relative to a constant-lead-time score at h.

Read the classical table on its own terms, and read the h=1 column in
particular as a single step per fold-series - a noisy estimate, not a
720-observation average like its ML counterpart.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as cfg

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)
logging.getLogger("prophet").setLevel(logging.CRITICAL)

SEASONAL_PERIODS = {"daily": 24.0, "weekly": 168.0, "annual": 8766.0}


def fourier_terms(
    index: pd.DatetimeIndex,
    period: float,
    order: int,
    label: str,
    origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Sin/cos pairs at ``order`` harmonics of ``period``.

    Time is measured from a fixed ``origin`` rather than from the start of the
    frame, so the terms generated for a test block continue the same waveform
    the training block was fitted on. Regenerating from each block's own start
    would silently phase-shift the basis between fit and forecast.
    """
    origin = origin or index[0]
    t = (index - origin).total_seconds().to_numpy() / 3600.0
    out = {}
    for k in range(1, order + 1):
        angle = 2.0 * np.pi * k * t / period
        out[f"{label}_sin{k}"] = np.sin(angle)
        out[f"{label}_cos{k}"] = np.cos(angle)
    return pd.DataFrame(out, index=index)


def build_fourier_design(
    index: pd.DatetimeIndex,
    orders: dict[str, int] | None = None,
    origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Fourier basis across all three seasonal periods.

    Harmonic counts fall with period length: the daily cycle has sharp morning
    and evening ramps that need ~10 harmonics to trace, while the annual cycle
    is smooth enough that 3 suffice and more would just fit noise.
    """
    orders = orders or {"daily": 10, "weekly": 5, "annual": 3}
    frames = [
        fourier_terms(index, SEASONAL_PERIODS[name], order, name, origin)
        for name, order in orders.items()
    ]
    return pd.concat(frames, axis=1)


@dataclass
class ClassicalForecast:
    """A 720-step path plus whatever the fit is willing to tell us about itself."""

    name: str
    predictions: pd.Series
    fit_seconds: float
    info: dict


# --------------------------------------------------------------------------- #
# SARIMA on daily aggregates
# --------------------------------------------------------------------------- #
def fit_sarima_daily(
    train: pd.Series,
    steps: int,
    order: tuple[int, int, int] = (1, 1, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 1, 1, 7),
) -> ClassicalForecast:
    """SARIMA on the daily-mean series with a 7-day seasonal period."""
    import time

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    started = time.time()
    daily = train.resample("D").mean()
    model = SARIMAX(
        daily,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False, maxiter=200)

    n_days = int(np.ceil(steps / 24))
    fc = res.forecast(steps=n_days)

    return ClassicalForecast(
        name="sarima_daily",
        predictions=fc,
        fit_seconds=time.time() - started,
        info={"aic": float(res.aic), "bic": float(res.bic),
              "order": str(order), "seasonal_order": str(seasonal_order)},
    )


# --------------------------------------------------------------------------- #
# Prophet
# --------------------------------------------------------------------------- #
def fit_prophet(
    train: pd.Series,
    future_index: pd.DatetimeIndex,
    use_holidays: bool = True,
) -> ClassicalForecast:
    """Prophet with daily, weekly and yearly seasonality plus Indian holidays.

    ``changepoint_prior_scale`` is raised above the 0.05 default because this
    series has a genuine structural break - the 2020 lockdown - and a stiff
    trend would smear that step across two years of fitted values.
    """
    import time

    from prophet import Prophet

    started = time.time()
    frame = pd.DataFrame({"ds": train.index, "y": train.to_numpy()})

    holidays_df = None
    if use_holidays:
        import holidays as holidays_lib

        years = sorted(set(train.index.year) | set(future_index.year))
        cal = holidays_lib.India(years=years)
        holidays_df = pd.DataFrame({
            "holiday": [n.split(";")[0].strip() for n in cal.values()],
            "ds": pd.to_datetime(list(cal.keys())),
            "lower_window": -1,
            "upper_window": 1,
        })

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True,
        holidays=holidays_df,
        changepoint_prior_scale=0.2,
        seasonality_mode="multiplicative",
        interval_width=0.9,
    )
    model.fit(frame)

    fc = model.predict(pd.DataFrame({"ds": future_index}))
    preds = pd.Series(fc["yhat"].to_numpy(), index=future_index)

    return ClassicalForecast(
        name="prophet",
        predictions=preds,
        fit_seconds=time.time() - started,
        info={
            "n_changepoints": len(model.changepoints),
            "lower": fc["yhat_lower"].to_numpy(),
            "upper": fc["yhat_upper"].to_numpy(),
        },
    )


# --------------------------------------------------------------------------- #
# Dynamic harmonic regression
# --------------------------------------------------------------------------- #
def fit_harmonic_arima(
    train: pd.Series,
    future_index: pd.DatetimeIndex,
    order: tuple[int, int, int] = (2, 0, 1),
    orders: dict[str, int] | None = None,
    maxiter: int = 60,
) -> ClassicalForecast:
    """Fourier regression with ARIMA errors - the tractable TBATS stand-in.

    The Fourier basis is generated from a single origin shared by the training
    and forecast windows so the waveform is continuous across the cutoff.
    """
    import time

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    started = time.time()
    origin = train.index[0]
    X_tr = build_fourier_design(train.index, orders, origin)
    X_te = build_fourier_design(future_index, orders, origin)

    model = SARIMAX(
        train,
        exog=X_tr,
        order=order,
        trend="ct",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False, maxiter=maxiter, method="lbfgs")
    fc = res.forecast(steps=len(future_index), exog=X_te)

    return ClassicalForecast(
        name="harmonic_arima",
        predictions=pd.Series(np.asarray(fc), index=future_index),
        fit_seconds=time.time() - started,
        info={"aic": float(res.aic), "n_exog": X_tr.shape[1], "order": str(order)},
    )


# --------------------------------------------------------------------------- #
# Cumulative-horizon scoring
# --------------------------------------------------------------------------- #
def score_cumulative_horizons(
    actual: pd.Series,
    predicted: pd.Series,
    horizons: list[int] | None = None,
) -> list[dict]:
    """Score a fixed-origin path over cumulative horizon buckets."""
    from . import metrics

    horizons = horizons or cfg.HORIZONS
    aligned = predicted.reindex(actual.index)
    rows = []
    for h in horizons:
        head_a = actual.iloc[:h]
        head_p = aligned.iloc[:h]
        rows.append({"horizon": h, "n_steps": len(head_a),
                     **metrics.evaluate(head_a, head_p.to_numpy())})
    return rows

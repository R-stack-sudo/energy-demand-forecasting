"""Phase 5 - expanding-origin cross-validation and the multi-horizon protocol.

## What "h hours ahead" means here

There are two defensible readings of a 720-hour horizon and they give very
different numbers, so this project commits to one and says which.

*Fixed origin.* One forecast is issued at the cutoff and runs 720 hours. The
"24h ahead" error is then the error at step 24 of that single path - one
observation per fold. Cheap, but the horizon-1 estimate rests on five numbers
across the whole study, and it conflates lead time with error accumulation.

*Rolling origin at fixed lead time* - **the protocol used here**. Over the
720-hour evaluation block, a forecast for every hour is issued exactly `h`
hours before that hour occurs. Horizon 24 therefore means "the day-ahead
forecast", evaluated 720 times per fold. This is how a control-area operator
actually experiences forecast error, and it gives each horizon a properly sized
sample.

Under this protocol the honest way to build a model for horizon `h` is the
*direct* strategy: restrict every feature to information at or before `t - h`,
then predict `y[t]` in one shot. That is what `lags_for_horizon` enforces. The
alternative - recursive one-step prediction fed back into itself - is not used,
because its error compounding is an artefact of the strategy rather than a
property of the model, and it would make the horizon comparison a comparison of
recursion depth.

Model parameters are fit once per fold on data strictly before the cutoff and
then frozen. Features inside the evaluation block advance with real observations
lagged by at least `h`, which mirrors an operator who refits monthly but
re-forecasts hourly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as cfg

# Candidate lags, in hours. The set is deliberately dense at short range and
# anchored on 24/168 multiples further out, so that after filtering by horizon
# every model still receives seasonally aligned history.
LAG_POOL = (
    1, 2, 3, 6, 12,
    24, 25, 26, 48, 72,
    168, 169, 170, 336, 504,
    720, 744, 888, 1008,
    1440, 2160, 4380, 8766,
)


def lags_for_horizon(h: int, pool: tuple[int, ...] = LAG_POOL) -> tuple[int, ...]:
    """Lags usable by a direct model at lead time ``h``.

    Any lag shorter than ``h`` would reference an observation that has not
    happened yet at the moment the forecast is issued.
    """
    usable = tuple(l for l in pool if l >= h)
    if not usable:
        raise ValueError(f"no lag in the pool is >= horizon {h}")
    return usable


@dataclass
class Fold:
    """One expanding-origin split."""

    name: str
    cutoff: pd.Timestamp
    train_index: pd.DatetimeIndex
    test_index: pd.DatetimeIndex

    @property
    def train_years(self) -> float:
        span = self.train_index[-1] - self.train_index[0]
        return span.total_seconds() / (365.25 * 24 * 3600)

    def describe(self) -> str:
        return (
            f"{self.name}: train {self.train_index[0]:%Y-%m-%d} -> "
            f"{self.train_index[-1]:%Y-%m-%d} ({len(self.train_index):,} h, "
            f"{self.train_years:.2f} y) | test {self.test_index[0]:%Y-%m-%d} -> "
            f"{self.test_index[-1]:%Y-%m-%d} ({len(self.test_index):,} h)"
        )


def expanding_origin_folds(
    index: pd.DatetimeIndex,
    cutoffs: list[str] | None = None,
    eval_hours: int = cfg.EVAL_BLOCK_HOURS,
) -> list[Fold]:
    """Build expanding-origin folds; training history grows, test block is fixed.

    A fold is skipped rather than truncated if fewer than ``eval_hours`` remain
    after its cutoff. Scoring a short final block would silently change what the
    720-hour horizon means for that fold.
    """
    cutoffs = cutoffs or cfg.CV_CUTOFFS
    folds: list[Fold] = []

    for i, c in enumerate(cutoffs, start=1):
        cutoff = pd.Timestamp(c)
        train = index[index < cutoff]
        block = index[index >= cutoff][:eval_hours]

        if len(train) < 24 * 300 or len(block) < eval_hours:
            continue

        folds.append(Fold(f"fold{i}", cutoff, train, block))

    return folds


def evaluation_slice(
    X: pd.DataFrame,
    y: pd.Series,
    fold: Fold,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Split a prepared design matrix along one fold.

    Training rows carrying NaN in the target are dropped; NaN *features* are
    kept, since the gradient-boosting models handle them natively and dropping
    would discard the first year to satisfy the 8766-hour lag alone.
    """
    X_tr = X.loc[fold.train_index]
    y_tr = y.loc[fold.train_index]
    ok = y_tr.notna()
    X_tr, y_tr = X_tr.loc[ok], y_tr.loc[ok]

    X_te = X.loc[fold.test_index]
    y_te = y.loc[fold.test_index]

    return X_tr, y_tr, X_te, y_te


def sanity_check_fold(fold: Fold, horizon: int) -> None:
    """Assert the fold cannot see across its own boundary."""
    if fold.train_index.max() >= fold.cutoff:
        raise AssertionError(f"{fold.name}: training data reaches the cutoff")
    if fold.test_index.min() < fold.cutoff:
        raise AssertionError(f"{fold.name}: test block starts before the cutoff")
    gap = (fold.test_index.min() - fold.train_index.max()).total_seconds() / 3600
    if gap != 1:
        raise AssertionError(f"{fold.name}: train/test are not contiguous ({gap}h)")
    if horizon < 1:
        raise AssertionError(f"horizon must be >= 1, got {horizon}")


def summarise(results: pd.DataFrame, by: list[str], metric: str = "mape") -> pd.DataFrame:
    """Mean metric across folds, pivoted for reporting."""
    return (
        results.groupby(by)[metric]
        .mean()
        .unstack(level=-1)
        .round(3)
    )


def rank_models(results: pd.DataFrame, metric: str = "mape") -> pd.DataFrame:
    """Rank models within each (series, horizon), then average the ranks.

    Averaging ranks rather than raw metric values stops one badly-behaved fold
    from deciding the overall ordering - and one fold here is much harder than
    the rest: fold 2 trains through the 2020 lockdown collapse and then forecasts
    the July 2020 recovery, where the level had not yet returned to trend.
    """
    df = results.copy()
    df["rank"] = df.groupby(["series", "horizon", "fold"])[metric].rank()
    return (
        df.groupby(["series", "horizon", "model"])["rank"]
        .mean()
        .reset_index()
        .rename(columns={"rank": "mean_rank"})
    )

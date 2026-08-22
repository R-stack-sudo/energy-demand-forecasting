"""Forecast accuracy metrics.

RMSE is reported because it is what the optimisers minimise; MAPE because it is
what a utility planner reads. MASE is included as the scale-free tiebreaker:
comparing RMSE across regions is meaningless when Northern averages 48 GW and
North-Eastern averages 2 GW, and MAPE quietly rewards the flatter series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _align(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: {yt.shape} vs {yp.shape}")
    ok = np.isfinite(yt) & np.isfinite(yp)
    return yt[ok], yp[ok]


def rmse(y_true, y_pred) -> float:
    yt, yp = _align(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2))) if yt.size else float("nan")


def mae(y_true, y_pred) -> float:
    yt, yp = _align(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp))) if yt.size else float("nan")


def mape(y_true, y_pred) -> float:
    """Percentage error. Safe here: hourly load is strictly positive."""
    yt, yp = _align(y_true, y_pred)
    if not yt.size:
        return float("nan")
    nz = yt != 0
    return float(np.mean(np.abs((yt[nz] - yp[nz]) / yt[nz])) * 100.0)


def smape(y_true, y_pred) -> float:
    yt, yp = _align(y_true, y_pred)
    if not yt.size:
        return float("nan")
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    nz = denom != 0
    return float(np.mean(np.abs(yt[nz] - yp[nz]) / denom[nz]) * 100.0)


def mase(y_true, y_pred, insample: np.ndarray, season: int = 168) -> float:
    """MAE scaled by the in-sample seasonal-naive MAE.

    A value below 1 means the model beats "same hour last week" on the training
    period; above 1 means it does not, which for an hourly load model is a
    failure regardless of how respectable the MAPE looks.
    """
    yt, yp = _align(y_true, y_pred)
    ins = np.asarray(insample, dtype=float).ravel()
    if ins.size <= season or not yt.size:
        return float("nan")
    scale = np.mean(np.abs(ins[season:] - ins[:-season]))
    return float(np.mean(np.abs(yt - yp)) / scale) if scale > 0 else float("nan")


def peak_hour_error(
    y_true: pd.Series,
    y_pred: np.ndarray,
    freq: str = "D",
) -> dict[str, float]:
    """How well the model finds the daily peak, in MW and in hours.

    Utilities dispatch against the peak, not the mean, so a model with a good
    average error that systematically misses the evening ramp is still the
    wrong model. ``peak_hour_mae`` is the mean absolute distance, in hours,
    between the predicted and actual daily peak hour.
    """
    df = pd.DataFrame({"actual": y_true.to_numpy(), "pred": np.asarray(y_pred).ravel()},
                      index=y_true.index)
    grouped = df.groupby(df.index.to_period(freq))
    actual_peak = grouped["actual"].max()
    pred_peak = grouped["pred"].max()
    actual_hour = grouped["actual"].idxmax().map(lambda t: t.hour)
    pred_hour = grouped["pred"].idxmax().map(lambda t: t.hour)

    # Circular distance: 23:00 vs 00:00 is one hour apart, not 23.
    delta = (actual_hour - pred_hour).abs()
    circular = np.minimum(delta, 24 - delta)

    return {
        "peak_mape": float(np.mean(np.abs((actual_peak - pred_peak) / actual_peak)) * 100),
        "peak_bias_mw": float(np.mean(pred_peak - actual_peak)),
        "peak_hour_mae": float(np.mean(circular)),
        "peak_hour_exact_pct": float(np.mean(circular == 0) * 100),
    }


def evaluate(
    y_true: pd.Series,
    y_pred: np.ndarray,
    insample: np.ndarray | None = None,
    with_peak: bool = False,
) -> dict[str, float]:
    out = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
    }
    if insample is not None:
        out["mase"] = mase(y_true, y_pred, insample)
    if with_peak:
        out.update(peak_hour_error(y_true, y_pred))
    return out

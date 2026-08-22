"""Phase 2 - exploratory analysis that earns the modelling choices.

The point of this module is to produce *evidence* for the claims the modelling
phase leans on: that the series is multi-seasonal, that the seasonal periods are
24/168/8766, and that the regions differ enough to deserve separate models.
Every claim gets a number, not just a picture.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL, STL
from statsmodels.tsa.stattools import acf, pacf

from . import config as cfg

# Hours in a mean Gregorian year; the annual cycle is not an integer number of
# hours, which is itself a reason harmonic terms beat an integer-lag SARIMA.
HOURS_PER_YEAR = 8766

# India Meteorological Department season definitions. Using these rather than
# the temperate four-season split is what makes the regional comparison read as
# domain-literate: the monsoon is the load-relevant boundary here, not autumn.
IMD_SEASONS = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Summer", 4: "Summer", 5: "Summer",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Post-monsoon", 11: "Post-monsoon",
}
SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-monsoon"]

PALETTE = {
    "national": "#1f2937",
    "northern": "#2563eb",
    "western": "#d97706",
    "eastern": "#059669",
    "southern": "#dc2626",
    "north_eastern": "#7c3aed",
}


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# --------------------------------------------------------------------------- #
# Seasonal strength
# --------------------------------------------------------------------------- #
@dataclass
class SeasonalStrength:
    """Wang-Smith-Hyndman strength measures for one series."""

    series: str
    daily: float
    weekly: float
    annual: float
    trend: float


def _strength(component: np.ndarray, remainder: np.ndarray) -> float:
    """F_s = max(0, 1 - Var(R) / Var(S + R)).

    Reads as the share of the de-trended variance the component explains: 0
    means the component is noise, values above ~0.6 mean it dominates.
    """
    denom = np.nanvar(component + remainder)
    if denom <= 0:
        return 0.0
    return float(max(0.0, 1.0 - np.nanvar(remainder) / denom))


def seasonal_strength(s: pd.Series, name: str) -> tuple[SeasonalStrength, MSTL, STL]:
    """Decompose at hourly (daily+weekly) and daily (annual) resolution.

    Annual seasonality is measured on the daily-mean series rather than on the
    hourly one: an 8766-lag STL over 46k hourly points costs far more than it
    reveals, and the annual cycle has no sub-daily structure to lose.
    """
    mstl = MSTL(s, periods=(24, 168)).fit()
    seas = mstl.seasonal
    resid = mstl.resid.to_numpy()

    daily = _strength(seas["seasonal_24"].to_numpy(), resid)
    weekly = _strength(seas["seasonal_168"].to_numpy(), resid)
    trend = _strength(mstl.trend.to_numpy() - np.nanmean(mstl.trend.to_numpy()), resid)

    daily_mean = s.resample("D").mean()
    stl_annual = STL(daily_mean, period=365, robust=True).fit()
    annual = _strength(stl_annual.seasonal.to_numpy(), stl_annual.resid.to_numpy())

    return SeasonalStrength(name, daily, weekly, annual, trend), mstl, stl_annual


# --------------------------------------------------------------------------- #
# Autocorrelation
# --------------------------------------------------------------------------- #
def acf_at_lags(s: pd.Series, lags: tuple[int, ...] = (1, 24, 168, HOURS_PER_YEAR)) -> dict[str, float]:
    """ACF/PACF evaluated at the candidate seasonal periods.

    Computing the full ACF out to 8766 lags on 46k points is wasteful, so the
    long lag is evaluated on the daily-mean series (lag 365) and reported on the
    same scale.
    """
    max_short = 200
    a = acf(s.to_numpy(), nlags=max_short, fft=True)
    p = pacf(s.to_numpy(), nlags=min(max_short, len(s) // 2 - 1), method="ywm")

    out: dict[str, float] = {}
    for lag in lags:
        if lag <= max_short:
            out[f"acf_lag{lag}"] = float(a[lag])
            out[f"pacf_lag{lag}"] = float(p[lag])
    daily_mean = s.resample("D").mean().to_numpy()
    a_daily = acf(daily_mean, nlags=370, fft=True)
    out["acf_lag8766_via_daily365"] = float(a_daily[365])
    out["acf_daily_lag7"] = float(a_daily[7])
    return out


def full_acf(s: pd.Series, nlags: int = 336) -> tuple[np.ndarray, np.ndarray]:
    return (
        acf(s.to_numpy(), nlags=nlags, fft=True),
        pacf(s.to_numpy(), nlags=min(nlags, len(s) // 2 - 1), method="ywm"),
    )


# --------------------------------------------------------------------------- #
# Regional characterisation
# --------------------------------------------------------------------------- #
def seasonal_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Mean load per (series, IMD season), normalised by each series own mean.

    Normalising is what makes the comparison legible: raw MW puts Northern and
    North-Eastern two orders of magnitude apart and hides the shape difference
    that actually matters.
    """
    season = pd.Series(df.index.month, index=df.index).map(IMD_SEASONS)
    rows = {}
    for col in cfg.SERIES:
        grouped = df[col].groupby(season.to_numpy()).mean()
        rows[col] = (grouped / df[col].mean()).reindex(SEASON_ORDER)
    return pd.DataFrame(rows).T


def diurnal_profile(df: pd.DataFrame, series: str) -> pd.DataFrame:
    """Hour-of-day mean by IMD season, normalised - the AC-signature chart."""
    season = pd.Series(df.index.month, index=df.index).map(IMD_SEASONS)
    tmp = pd.DataFrame({
        "hour": df.index.hour,
        "season": season.to_numpy(),
        "load": df[series].to_numpy(),
    })
    piv = tmp.pivot_table(index="hour", columns="season", values="load", aggfunc="mean")
    return (piv / df[series].mean()).reindex(columns=SEASON_ORDER)


def summer_winter_ratio(df: pd.DataFrame) -> pd.Series:
    """Summer mean / Winter mean per series.

    Above 1 means a cooling-driven system; near or below 1 means heating and
    industrial demand carry the winter. This single number is the cleanest
    separator between the southern/western and northern regimes.
    """
    prof = seasonal_profile(df)
    return (prof["Summer"] / prof["Winter"]).sort_values(ascending=False)


def load_duration_curve(s: pd.Series) -> pd.DataFrame:
    """Sorted load against percent of time exceeded - the utility-standard view."""
    vals = np.sort(s.to_numpy())[::-1]
    pct = np.arange(1, len(vals) + 1) / len(vals) * 100
    return pd.DataFrame({"pct_time": pct, "load": vals})


def peak_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Peak/base ratios and load factor - how peaky each region is."""
    rows = {}
    for col in cfg.SERIES:
        s = df[col]
        rows[col] = {
            "mean_mw": s.mean(),
            "peak_mw": s.max(),
            "min_mw": s.min(),
            "load_factor": s.mean() / s.max(),
            "peak_to_base": s.max() / s.min(),
            "p95_to_p50": s.quantile(0.95) / s.quantile(0.50),
            "cv": s.std() / s.mean(),
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_raw_series(df: pd.DataFrame, path) -> None:
    _style()
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), height_ratios=[1, 1.3])

    axes[0].plot(df.index, df["national"], lw=0.25, color=PALETTE["national"])
    axes[0].plot(df.index, df["national"].rolling(168, center=True).mean(),
                 lw=1.4, color="#f59e0b", label="168h rolling mean")
    axes[0].set_title("National hourly demand, 2019-01 to 2024-04")
    axes[0].set_ylabel("MW")
    axes[0].legend(loc="upper left", frameon=False)

    for col in cfg.REGIONS:
        axes[1].plot(df.index, df[col].rolling(168, center=True).mean(),
                     lw=0.9, color=PALETTE[col], label=col)
    axes[1].set_title("Regional demand (168h rolling mean)")
    axes[1].set_ylabel("MW")
    axes[1].legend(ncol=5, loc="upper left", frameon=False)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mstl(mstl: MSTL, stl_annual: STL, name: str, path) -> None:
    _style()
    fig, axes = plt.subplots(5, 1, figsize=(13, 10), sharex=False)
    obs = mstl.observed

    axes[0].plot(obs.index, obs, lw=0.2, color="#111827")
    axes[0].set_ylabel("observed")
    axes[1].plot(obs.index, mstl.trend, lw=1.0, color="#f59e0b")
    axes[1].set_ylabel("trend")

    # One representative fortnight: the daily and weekly components are
    # invisible when 46k hours are squeezed onto one axis.
    win = slice(24 * 200, 24 * 214)
    axes[2].plot(obs.index[win], mstl.seasonal["seasonal_24"].iloc[win], lw=1.0, color="#2563eb")
    axes[2].set_ylabel("daily (24h)\n[2-week window]")
    axes[3].plot(obs.index[win], mstl.seasonal["seasonal_168"].iloc[win], lw=1.0, color="#059669")
    axes[3].set_ylabel("weekly (168h)\n[2-week window]")

    axes[4].plot(stl_annual.seasonal.index, stl_annual.seasonal, lw=1.0, color="#dc2626")
    axes[4].set_ylabel("annual\n[daily means]")

    axes[0].set_title(f"MSTL decomposition - {name}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_acf_pacf(s: pd.Series, name: str, path, nlags: int = 336) -> None:
    _style()
    a, p = full_acf(s, nlags)
    daily_mean = s.resample("D").mean()
    a_daily = acf(daily_mean.to_numpy(), nlags=400, fft=True)

    fig, axes = plt.subplots(3, 1, figsize=(13, 8))
    ci = 1.96 / np.sqrt(len(s))

    axes[0].bar(range(len(a)), a, width=0.9, color="#2563eb")
    for lag in (24, 48, 72, 168, 336):
        axes[0].axvline(lag, color="#dc2626", ls="--", lw=0.8, alpha=0.7)
    axes[0].axhspan(-ci, ci, color="grey", alpha=0.2)
    axes[0].set_title(f"ACF to lag {nlags} - {name}  (red: 24h multiples and 168h)")

    axes[1].bar(range(len(p)), p, width=0.9, color="#059669")
    for lag in (24, 48, 72, 168):
        axes[1].axvline(lag, color="#dc2626", ls="--", lw=0.8, alpha=0.7)
    axes[1].axhspan(-ci, ci, color="grey", alpha=0.2)
    axes[1].set_title("PACF")

    axes[2].bar(range(len(a_daily)), a_daily, width=0.9, color="#7c3aed")
    axes[2].axvline(365, color="#dc2626", ls="--", lw=0.9)
    axes[2].axvline(7, color="#f59e0b", ls="--", lw=0.9)
    axes[2].set_title("ACF of daily means to lag 400 (red: 365d annual, orange: 7d weekly)")
    axes[2].set_xlabel("lag")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_regional_profiles(df: pd.DataFrame, path) -> None:
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
    for ax, col in zip(axes.ravel(), cfg.SERIES):
        prof = diurnal_profile(df, col)
        for season in SEASON_ORDER:
            if season in prof.columns:
                ax.plot(prof.index, prof[season], lw=1.4, label=season)
        ax.axhline(1.0, color="grey", lw=0.7, ls=":")
        ax.set_title(col)
        ax.set_xlabel("hour of day")
        ax.set_xticks([0, 6, 12, 18, 23])
    axes[0, 0].set_ylabel("load / series mean")
    axes[1, 0].set_ylabel("load / series mean")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Diurnal shape by IMD season, normalised within series", y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_load_duration(df: pd.DataFrame, path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    ldc = load_duration_curve(df["national"])
    axes[0].plot(ldc["pct_time"], ldc["load"], lw=1.6, color=PALETTE["national"])
    axes[0].fill_between(ldc["pct_time"], ldc["load"], alpha=0.12, color=PALETTE["national"])
    axes[0].set_title("National load duration curve")
    axes[0].set_xlabel("% of hours load is exceeded")
    axes[0].set_ylabel("MW")

    for col in cfg.REGIONS:
        c = load_duration_curve(df[col])
        axes[1].plot(c["pct_time"], c["load"] / df[col].max(), lw=1.3,
                     color=PALETTE[col], label=col)
    axes[1].set_title("Regional LDCs, normalised by each region peak")
    axes[1].set_xlabel("% of hours load is exceeded")
    axes[1].set_ylabel("load / peak")
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_weekly_heatmap(df: pd.DataFrame, path) -> None:
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5))
    for ax, col in zip(axes.ravel(), cfg.SERIES):
        tmp = pd.DataFrame({
            "hour": df.index.hour,
            "dow": df.index.dayofweek,
            "load": df[col].to_numpy(),
        })
        piv = tmp.pivot_table(index="hour", columns="dow", values="load", aggfunc="mean")
        piv = piv / df[col].mean()
        im = ax.imshow(piv.to_numpy(), aspect="auto", origin="lower",
                       cmap="RdYlBu_r", vmin=0.82, vmax=1.18)
        ax.set_title(col, fontsize=9)
        ax.set_xticks(range(7))
        ax.set_xticklabels(["M", "T", "W", "T", "F", "S", "S"], fontsize=8)
        ax.set_yticks([0, 6, 12, 18, 23])
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.7, label="load / series mean")
    fig.suptitle("Hour-of-day x day-of-week intensity", y=0.98)
    fig.savefig(path)
    plt.close(fig)


def plot_temperature_response(df: pd.DataFrame, path) -> None:
    _style()
    measured = df.loc[~df["temp_is_climatology"]]
    monthly = measured.groupby(measured.index.to_period("M")).agg(
        {**{c: "mean" for c in cfg.SERIES}, "max_temp": "first"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    for col in cfg.REGIONS:
        norm = monthly[col] / monthly[col].mean()
        axes[0].scatter(monthly["max_temp"], norm, s=18, alpha=0.75,
                        color=PALETTE[col], label=col)
    axes[0].set_xlabel("monthly max temperature (degC)")
    axes[0].set_ylabel("monthly mean load / region mean")
    axes[0].set_title("Load-temperature response, measured months only (2019-2021)")
    axes[0].legend(frameon=False, fontsize=8)

    corr = pd.Series(
        {c: monthly[c].corr(monthly["max_temp"]) for c in cfg.SERIES}
    ).sort_values()
    axes[1].barh(corr.index, corr.to_numpy(),
                 color=[PALETTE[c] for c in corr.index])
    axes[1].axvline(0, color="grey", lw=0.8)
    axes[1].set_xlabel("Pearson r (monthly mean load vs max temp)")
    axes[1].set_title("Temperature sensitivity by series")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

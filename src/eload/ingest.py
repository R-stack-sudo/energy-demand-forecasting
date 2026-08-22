"""Phase 1 - ingestion, integrity auditing and cleaning.

The guiding rule here is that nothing silently repairs the data. Every gap,
duplicate and imputed value is recorded in an audit structure that the caller
can persist, so a later reader can tell exactly which observations are measured
and which are reconstructed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import config as cfg

MONTH_ABBR = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


# --------------------------------------------------------------------------- #
# Raw loading
# --------------------------------------------------------------------------- #
def load_raw_load() -> pd.DataFrame:
    """Read the hourly workbook and return a tidy, datetime-indexed frame.

    Columns are renamed via :data:`config.LOAD_COLUMNS`; the index is left as
    naive local time (IST). India has no DST transition, so there is no
    ambiguous or non-existent hour to localise around - see `audit_index`,
    which verifies that claim rather than assuming it.
    """
    df = pd.read_excel(cfg.RAW_LOAD_XLSX)

    missing = set(cfg.LOAD_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"hourly workbook is missing expected columns: {sorted(missing)}")

    df = df.rename(columns=cfg.LOAD_COLUMNS)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    return df[cfg.SERIES]


def load_raw_temp() -> pd.DataFrame:
    """Read the monthly max-temperature workbook.

    The workbook also carries a ``Monthly_load`` column. It is a monthly
    aggregate of the very series we forecast, so it is dropped here and never
    reaches the feature builder - keeping it would leak the target.
    """
    df = pd.read_excel(cfg.RAW_TEMP_XLSX)

    df["month_num"] = df["Month"].map(MONTH_ABBR)
    if df["month_num"].isna().any():
        bad = df.loc[df["month_num"].isna(), "Month"].unique().tolist()
        raise ValueError(f"unrecognised month labels in temperature file: {bad}")

    periods = pd.PeriodIndex(
        [pd.Period(year=int(y), month=int(m), freq="M")
         for y, m in zip(df["Year"], df["month_num"])],
        freq="M",
    )
    out = pd.DataFrame({"max_temp": df["max_temp"].to_numpy()}, index=periods)
    out.index.name = "period"
    # Kept aside (never merged into features) purely as a cross-check that our
    # own monthly means reproduce the aggregate shipped with the workbook.
    out.attrs["vendor_monthly_load"] = pd.Series(
        df["Monthly_load"].to_numpy(), index=periods, name="vendor_monthly_load"
    )
    return out.sort_index()


# --------------------------------------------------------------------------- #
# Integrity audit
# --------------------------------------------------------------------------- #
@dataclass
class IndexAudit:
    """Everything we learned about the time index before touching a value."""

    start: pd.Timestamp
    end: pd.Timestamp
    n_rows: int
    n_expected: int
    n_duplicate_stamps: int
    duplicate_stamps: list[pd.Timestamp]
    n_missing_hours: int
    missing_gaps: list[dict[str, Any]]
    is_monotonic: bool
    has_dst_artifacts: bool

    def summary(self) -> str:
        return "\n".join([
            f"span              : {self.start}  ->  {self.end}",
            f"rows present      : {self.n_rows:,}",
            f"hours expected    : {self.n_expected:,}",
            f"duplicate stamps  : {self.n_duplicate_stamps}",
            f"missing hours     : {self.n_missing_hours} across {len(self.missing_gaps)} gap(s)",
            f"monotonic index   : {self.is_monotonic}",
            f"DST artifacts     : {self.has_dst_artifacts}",
        ])


def audit_index(df: pd.DataFrame) -> IndexAudit:
    """Characterise the time index without modifying it.

    Duplicates and gaps are counted independently, because a series can have
    both and still show the expected row count - the coincidence that hides
    missing data behind a clean total.
    """
    idx = df.index
    start, end = idx.min(), idx.max()
    full = pd.date_range(start, end, freq=cfg.FREQ)

    dup_stamps = sorted(set(idx[idx.duplicated(keep=False)]))
    missing = full.difference(idx)

    return IndexAudit(
        start=start,
        end=end,
        n_rows=len(idx),
        n_expected=len(full),
        n_duplicate_stamps=len(dup_stamps),
        duplicate_stamps=dup_stamps,
        n_missing_hours=len(missing),
        missing_gaps=_group_consecutive(missing),
        is_monotonic=bool(idx.is_monotonic_increasing),
        # A DST-shifted feed repeats one local hour on a couple of dates a year.
        # India observes none, so a hit here is a data bug, not a timezone quirk.
        has_dst_artifacts=_looks_like_dst(dup_stamps),
    )


def _group_consecutive(stamps: pd.DatetimeIndex) -> list[dict[str, Any]]:
    """Collapse a set of missing hours into contiguous runs."""
    if len(stamps) == 0:
        return []
    stamps = stamps.sort_values()
    breaks = np.where(np.diff(stamps.to_numpy().astype("int64")) != 3_600_000_000_000)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(stamps) - 1]])
    return [
        {"start": stamps[s], "end": stamps[e], "hours": int(e - s + 1)}
        for s, e in zip(starts, ends)
    ]


def _looks_like_dst(dups: list[pd.Timestamp]) -> bool:
    """DST duplicates cluster on a couple of dates a year, all at one hour."""
    if not dups:
        return False
    hours = {t.hour for t in dups}
    dates = {t.date() for t in dups}
    return len(hours) <= 2 and len(dates) <= 4


@dataclass
class ValueAudit:
    """Per-series value-level checks: implausible readings and stuck meters."""

    per_series: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.per_series).T


def audit_values(df: pd.DataFrame, flat_run_threshold: int = 3) -> ValueAudit:
    """Flag non-positive readings, NaNs, and runs of identical values.

    A flat run of >= ``flat_run_threshold`` hours in an hourly load series is
    physically implausible - demand never holds constant to two decimals for
    three hours - and is the usual signature of a frozen telemetry feed.
    """
    audit = ValueAudit()
    for col in df.columns:
        s = df[col]
        audit.per_series[col] = {
            "n_nan": int(s.isna().sum()),
            "n_nonpositive": int((s <= 0).sum()),
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "longest_flat_run": _longest_flat_run(s),
            "n_flat_runs_ge_thresh": _count_flat_runs(s, flat_run_threshold),
        }
    return audit


def _flat_run_lengths(s: pd.Series) -> np.ndarray:
    vals = s.to_numpy()
    if len(vals) == 0:
        return np.array([], dtype=int)
    boundaries = np.concatenate([[True], np.diff(vals) != 0, [True]])
    return np.diff(np.flatnonzero(boundaries))


def _longest_flat_run(s: pd.Series) -> int:
    runs = _flat_run_lengths(s)
    return int(runs.max()) if runs.size else 0


def _count_flat_runs(s: pd.Series, threshold: int) -> int:
    runs = _flat_run_lengths(s)
    return int((runs >= threshold).sum())


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_load(
    df: pd.DataFrame,
    audit: IndexAudit,
    max_interpolate_hours: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a gap-free hourly frame plus a boolean mask of imputed cells.

    Short gaps (<= ``max_interpolate_hours``) are filled by time interpolation,
    which is safe over a few hours of a smooth diurnal curve. Longer gaps are
    filled from the same hour one week earlier - a seasonal-naive fill that
    preserves the daily and weekly shape instead of drawing a straight line
    through a whole day of structure. Anything still missing after both passes
    is left as NaN for the caller to decide about.
    """
    df = df[~df.index.duplicated(keep="first")].sort_index()
    full = pd.date_range(audit.start, audit.end, freq=cfg.FREQ)
    out = df.reindex(full)
    out.index.name = "datetime"

    was_missing = out.isna()

    filled = out.interpolate(method="time", limit=max_interpolate_hours, limit_area="inside")
    for _ in range(2):
        remaining = filled.isna() & was_missing
        if not remaining.to_numpy().any():
            break
        filled = filled.where(~remaining, filled.shift(168))

    return filled, was_missing


def attach_temperature(load: pd.DataFrame, temp: pd.DataFrame) -> pd.DataFrame:
    """Broadcast monthly max temperature onto the hourly index.

    The temperature file stops at 2021-12 while load runs to 2024-04, so months
    past the end of that record take the calendar-month climatology computed
    over the overlapping years. ``temp_is_climatology`` marks those rows; it is
    the single most important caveat in the feature set, so it is carried as
    data rather than left in a docstring.
    """
    months = load.index.to_period("M")
    observed = temp["max_temp"]
    climatology = observed.groupby(observed.index.month).mean()

    values = observed.reindex(months).to_numpy()
    is_climatology = np.isnan(values)
    values = np.where(is_climatology, climatology.reindex(months.month).to_numpy(), values)

    out = load.copy()
    out["max_temp"] = values
    out["temp_is_climatology"] = is_climatology
    return out

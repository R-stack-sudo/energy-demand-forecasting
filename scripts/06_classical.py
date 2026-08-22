"""Phase 4A - SARIMA (daily), Prophet and dynamic harmonic regression.

Run:  python scripts/06_classical.py [--quick]

SARIMA is cheap enough to run on every series and every fold. Prophet and the
harmonic model cost 85-140s per fit, so they run on a fold subset chosen to
span both the history range and both test seasons - fold 2 (1.5y, monsoon),
fold 5 (3y, winter), fold 8 (4.5y, monsoon), fold 9 (5y, winter).

Writes
    reports/tables/phase4_classical_hourly.csv
    reports/tables/phase4_sarima_daily.csv
    data/processed/prophet_intervals.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import classical, config as cfg, cv, metrics

warnings.filterwarnings("ignore")

HOURLY_FOLDS = ["fold2", "fold5", "fold8", "fold9"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg.ensure_dirs()
    df = pd.read_parquet(cfg.DATA_INTERIM / "load_clean.parquet")
    folds = cv.expanding_origin_folds(df.index)

    series_list = cfg.SERIES[:1] if args.quick else cfg.SERIES
    hourly_folds = ["fold9"] if args.quick else HOURLY_FOLDS

    daily_rows: list[dict] = []
    hourly_rows: list[dict] = []
    interval_frames: list[pd.DataFrame] = []
    t0 = time.time()

    # --- SARIMA on daily aggregates, full grid ----------------------------- #
    print("SARIMA on daily means (all series x all folds)")
    for series in series_list:
        for fold in folds:
            train = df.loc[fold.train_index, series]
            actual_daily = df.loc[fold.test_index, series].resample("D").mean()

            fc = classical.fit_sarima_daily(train, cfg.EVAL_BLOCK_HOURS)
            pred = fc.predictions.reindex(actual_daily.index)

            daily_rows.append({
                "series": series, "fold": fold.name,
                "train_years": round(fold.train_years, 2),
                "model": "sarima_daily", "resolution": "daily",
                "fit_seconds": round(fc.fit_seconds, 1),
                "aic": fc.info["aic"],
                **metrics.evaluate(actual_daily, pred.to_numpy()),
            })
            print(f"  {series:14s} {fold.name}  MAPE={daily_rows[-1]['mape']:6.3f}%  "
                  f"[{time.time() - t0:6.1f}s]")

    pd.DataFrame(daily_rows).to_csv(cfg.TABLES / "phase4_sarima_daily.csv", index=False)

    # --- Prophet and harmonic regression, hourly, fold subset -------------- #
    print(f"\nProphet + harmonic ARIMA (hourly, folds {hourly_folds})")
    for series in series_list:
        for fold in folds:
            if fold.name not in hourly_folds:
                continue

            train = df.loc[fold.train_index, series]
            actual = df.loc[fold.test_index, series]

            for fitter, label in (
                (classical.fit_prophet, "prophet"),
                (classical.fit_harmonic_arima, "harmonic_arima"),
            ):
                try:
                    fc = fitter(train, fold.test_index)
                except Exception as exc:  # noqa: BLE001 - record and continue
                    print(f"  {series:14s} {fold.name} {label:15s} FAILED: {exc}")
                    continue

                for row in classical.score_cumulative_horizons(actual, fc.predictions):
                    hourly_rows.append({
                        "series": series, "fold": fold.name,
                        "train_years": round(fold.train_years, 2),
                        "model": label, "protocol": "fixed_origin_cumulative",
                        "fit_seconds": round(fc.fit_seconds, 1),
                        **row,
                    })

                full = [r for r in hourly_rows
                        if r["series"] == series and r["fold"] == fold.name
                        and r["model"] == label and r["horizon"] == 720][0]
                print(f"  {series:14s} {fold.name} {label:15s} "
                      f"MAPE(720)={full['mape']:6.3f}%  "
                      f"{fc.fit_seconds:5.1f}s  [{time.time() - t0:6.1f}s]")

                if label == "prophet" and "lower" in fc.info:
                    interval_frames.append(pd.DataFrame({
                        "datetime": fold.test_index,
                        "series": series, "fold": fold.name,
                        "actual": actual.to_numpy(),
                        "pred": fc.predictions.to_numpy(),
                        "lower": fc.info["lower"], "upper": fc.info["upper"],
                    }))

    pd.DataFrame(hourly_rows).to_csv(
        cfg.TABLES / "phase4_classical_hourly.csv", index=False
    )
    if interval_frames:
        pd.concat(interval_frames, ignore_index=True).to_parquet(
            cfg.DATA_PROCESSED / "prophet_intervals.parquet"
        )

    print(f"\ndone in {time.time() - t0:.1f}s")

    daily = pd.DataFrame(daily_rows)
    print("\nSARIMA daily-resolution MAPE by series (mean over folds)")
    print(daily.groupby("series")["mape"].mean().round(3).to_string())

    if hourly_rows:
        hourly = pd.DataFrame(hourly_rows)
        print("\nHourly classical MAPE by model and horizon (mean over series/folds)")
        print(hourly.pivot_table(index="model", columns="horizon",
                                 values="mape", aggfunc="mean").round(3).to_string())


if __name__ == "__main__":
    main()

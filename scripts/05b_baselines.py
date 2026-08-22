"""Recompute the naive baselines across the full grid, standalone.

Run:  python scripts/05b_baselines.py

Baselines need no fitting - they are index lookups - so the whole grid costs
seconds. Having them in their own stage means the benchmark can be refreshed
without paying for another full gradient-boosting sweep, and it is how the
`naive_weekly` / `naive_weekly_drift` label collision was repaired without
re-running the 97-minute grid that produced it.

Idempotent: drops every existing `naive_*` row from the results table before
appending freshly computed ones, then writes the table back in place.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg, cv, features, metrics, models

RESULTS = cfg.TABLES / "phase5_results_ml.csv"


def baseline_zoo(series: pd.Series, horizon: int) -> list[models.Forecaster]:
    return [
        models.SeasonalNaive(series, horizon, season=168),
        models.SeasonalNaive(series, horizon, season=24),
        models.DriftedSeasonalNaive(series, horizon, season=168),
    ]


def main() -> None:
    cfg.ensure_dirs()
    df = pd.read_parquet(cfg.DATA_INTERIM / "load_clean.parquet")
    folds = cv.expanding_origin_folds(df.index)

    rows: list[dict] = []
    t0 = time.time()

    for series in cfg.SERIES:
        target = df[series]
        for horizon in cfg.HORIZONS:
            X, y = features.build_feature_matrix(
                df, series, lags=cv.lags_for_horizon(horizon), min_lag=horizon
            )
            for fold in folds:
                cv.sanity_check_fold(fold, horizon)
                X_tr, y_tr, X_te, y_te = cv.evaluation_slice(X, y, fold)

                for model in baseline_zoo(target, horizon):
                    started = time.time()
                    model.fit(X_tr, y_tr)
                    pred = model.predict(X_te)
                    rows.append({
                        "series": series, "horizon": horizon, "fold": fold.name,
                        "cutoff": fold.cutoff,
                        "train_years": round(fold.train_years, 2),
                        "model": model.name,
                        "fit_seconds": round(time.time() - started, 3),
                        **metrics.evaluate(y_te, pred, insample=y_tr.to_numpy(),
                                           with_peak=True),
                    })
        print(f"  {series:14s} done  [{time.time() - t0:5.1f}s]")

    fresh = pd.DataFrame(rows)
    names = sorted(fresh["model"].unique())
    assert len(names) == 3, f"expected 3 distinct baselines, got {names}"
    print(f"\ncomputed {len(fresh):,} baseline rows: {names}")

    if RESULTS.exists():
        existing = pd.read_csv(RESULTS)
        before = len(existing)
        existing = existing[~existing["model"].str.startswith("naive_")]
        combined = pd.concat([existing, fresh], ignore_index=True)
        combined.to_csv(RESULTS, index=False)
        print(f"rewrote {RESULTS.name}: {before:,} rows -> {len(combined):,} "
              f"({before - len(existing):,} stale naive rows replaced)")
    else:
        fresh.to_csv(RESULTS, index=False)
        print(f"wrote {RESULTS.name} ({len(fresh):,} rows)")

    print("\nBaseline MAPE (%) by model and horizon")
    print(fresh.pivot_table(index="model", columns="horizon",
                            values="mape", aggfunc="mean").round(3).to_string())


if __name__ == "__main__":
    main()

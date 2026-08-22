"""Phases 4B + 5 - baselines, linear and gradient-boosting branches under
expanding-origin CV, scored at every (series, fold, horizon).

Run:  python scripts/05_train_eval.py [--series national] [--quick]

Writes
    reports/tables/phase5_results_ml.csv        one row per model/series/fold/horizon
    reports/tables/phase5_importance.csv        LightGBM gain by feature, final fold
    data/processed/predictions_final_fold.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg
from eload import cv, features, metrics, models

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="one series, two folds - for smoke-testing the loop")
    args = ap.parse_args()

    cfg.ensure_dirs()
    df = pd.read_parquet(cfg.DATA_INTERIM / "load_clean.parquet")

    series_list = args.series or cfg.SERIES
    folds = cv.expanding_origin_folds(df.index)
    if args.quick:
        series_list = series_list[:1]
        folds = folds[:2]

    print(f"series : {series_list}")
    print(f"folds  : {len(folds)}")
    for f in folds:
        print("  " + f.describe())
    print()

    rows: list[dict] = []
    importance_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    t0 = time.time()

    for series in series_list:
        target = df[series]

        for horizon in cfg.HORIZONS:
            lags = cv.lags_for_horizon(horizon)
            X, y = features.build_feature_matrix(
                df, series, lags=lags, min_lag=horizon
            )

            for fold in folds:
                cv.sanity_check_fold(fold, horizon)
                X_tr, y_tr, X_te, y_te = cv.evaluation_slice(X, y, fold)

                for model in models.build_model_zoo(target, horizon):
                    started = time.time()
                    model.fit(X_tr, y_tr)
                    pred = model.predict(X_te)

                    scores = metrics.evaluate(
                        y_te, pred, insample=y_tr.to_numpy(), with_peak=True
                    )
                    rows.append({
                        "series": series,
                        "horizon": horizon,
                        "fold": fold.name,
                        "cutoff": fold.cutoff,
                        "train_years": round(fold.train_years, 2),
                        "model": model.name,
                        "fit_seconds": round(time.time() - started, 2),
                        **scores,
                    })

                    if fold is folds[-1]:
                        prediction_frames.append(pd.DataFrame({
                            "datetime": X_te.index,
                            "series": series,
                            "horizon": horizon,
                            "model": model.name,
                            "actual": y_te.to_numpy(),
                            "pred": np.asarray(pred).ravel(),
                        }))
                        imp = model.importances()
                        if imp is not None and model.name == "lightgbm":
                            for feat, val in imp.items():
                                importance_rows.append({
                                    "series": series, "horizon": horizon,
                                    "feature": feat, "gain": float(val),
                                })

                done = pd.DataFrame(rows)
                best = done.query(
                    "series == @series and horizon == @horizon and fold == @fold.name"
                ).nsmallest(1, "mape")
                print(f"  {series:14s} h={horizon:<4d} {fold.name}  "
                      f"best={best['model'].iloc[0]:20s} "
                      f"mape={best['mape'].iloc[0]:6.3f}%  "
                      f"[{time.time() - t0:6.1f}s]")

    results = pd.DataFrame(rows)
    results.to_csv(cfg.TABLES / "phase5_results_ml.csv", index=False)
    print(f"\nwrote {len(results):,} result rows in {time.time() - t0:.1f}s")

    if importance_rows:
        pd.DataFrame(importance_rows).to_csv(
            cfg.TABLES / "phase5_importance.csv", index=False
        )
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_parquet(
            cfg.DATA_PROCESSED / "predictions_final_fold.parquet"
        )

    # --- headline view ------------------------------------------------------ #
    print("\nMean MAPE (%) by model and horizon, averaged over series and folds")
    print(results.pivot_table(index="model", columns="horizon",
                              values="mape", aggfunc="mean").round(3).to_string())

    print("\nWinning model per series x horizon (mean MAPE across folds)")
    agg = results.groupby(["series", "horizon", "model"])["mape"].mean().reset_index()
    winners = agg.loc[agg.groupby(["series", "horizon"])["mape"].idxmin()]
    print(winners.pivot(index="series", columns="horizon", values="model").to_string())


if __name__ == "__main__":
    main()

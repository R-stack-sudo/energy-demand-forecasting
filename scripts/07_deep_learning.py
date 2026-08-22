"""Phase 4C - LSTM and GRU across the regional series.

Run:  python scripts/07_deep_learning.py [--folds fold6 fold9] [--quick]

Scope note: a full 6-series x 9-fold x 2-architecture sweep is 108 fits at
roughly five minutes each on CPU, which is nine hours and buys little - the ML
branch already characterises how performance moves with training-window length.
The deep branch instead runs every series on two folds chosen to contrast both
season and history length: fold6 (3.5 years of history, monsoon test block) and
fold9 (5.0 years, winter). That is enough to answer the question this branch
exists to answer - does a sequence model beat gradient boosting, and does the
answer differ by region.

Writes reports/tables/phase4_deep_learning.csv and the training curves.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg, cv, dl, metrics

warnings.filterwarnings("ignore")

DEFAULT_FOLDS = ["fold6", "fold9"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=DEFAULT_FOLDS)
    ap.add_argument("--series", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--stride", type=int, default=2,
                    help="thin overlapping training windows; 2-3 costs little")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg.ensure_dirs()

    df = pd.read_parquet(cfg.DATA_INTERIM / "load_clean.parquet")
    folds = {f.name: f for f in cv.expanding_origin_folds(df.index)}
    calendar = dl.build_calendar(df.index)
    position = {t: i for i, t in enumerate(df.index)}

    series_list = args.series or cfg.SERIES
    fold_names = args.folds
    cells = ["gru", "lstm"]
    if args.quick:
        series_list, fold_names, cells = series_list[:1], fold_names[:1], ["gru"]

    print(f"series : {series_list}")
    print(f"folds  : {fold_names}")
    print(f"cells  : {cells}   epochs<={args.epochs}   stride={args.stride}   "
          f"threads={args.threads}\n")

    rows: list[dict] = []
    curves: list[dict] = []
    predictions: list[pd.DataFrame] = []
    t0 = time.time()

    for series in series_list:
        load = df[series].to_numpy(dtype=float)

        for fold_name in fold_names:
            fold = folds[fold_name]
            train_end = position[fold.cutoff]
            target_positions = np.array([position[t] for t in fold.test_index])
            actual = df.loc[fold.test_index, series]
            insample = df.loc[fold.train_index, series].to_numpy()

            for cell in cells:
                try:
                    result = dl.train_rnn(
                        load, calendar, train_end, cfg.HORIZONS,
                        cell=cell, epochs=args.epochs, stride=args.stride,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  {series:14s} {fold_name} {cell:5s} FAILED: {exc}")
                    continue

                for record in result.history:
                    curves.append({"series": series, "fold": fold_name,
                                   "cell": cell, **record})

                line = []
                for i, h in enumerate(cfg.HORIZONS):
                    pred = dl.predict_at_horizon(
                        result, load, calendar, target_positions, i, cfg.HORIZONS
                    )
                    scores = metrics.evaluate(actual, pred, insample=insample,
                                              with_peak=True)
                    rows.append({
                        "series": series, "fold": fold_name,
                        "train_years": round(fold.train_years, 2),
                        "model": cell, "horizon": h,
                        "epochs_run": result.epochs_run,
                        "best_val": round(result.best_val, 5),
                        "fit_seconds": round(result.fit_seconds, 1),
                        **scores,
                    })
                    line.append(f"h{h}={scores['mape']:.3f}%")

                    if fold_name == fold_names[-1]:
                        predictions.append(pd.DataFrame({
                            "datetime": fold.test_index, "series": series,
                            "horizon": h, "model": cell,
                            "actual": actual.to_numpy(), "pred": pred,
                        }))

                print(f"  {series:14s} {fold_name} {cell:5s} "
                      f"{result.epochs_run:>2d}ep {result.fit_seconds:5.0f}s  "
                      f"{'  '.join(line)}  [{time.time() - t0:6.0f}s]")

    results = pd.DataFrame(rows)
    results.to_csv(cfg.TABLES / "phase4_deep_learning.csv", index=False)
    pd.DataFrame(curves).to_csv(cfg.TABLES / "phase4_dl_training_curves.csv", index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_parquet(
            cfg.DATA_PROCESSED / "predictions_dl.parquet"
        )

    print(f"\ndone in {time.time() - t0:.0f}s, {len(results)} rows")
    if not results.empty:
        print("\nMAPE (%) by model and horizon, averaged over series and folds")
        print(results.pivot_table(index="model", columns="horizon",
                                  values="mape", aggfunc="mean").round(3).to_string())
        print("\nMAPE (%) by series and horizon, best architecture")
        best = results.groupby(["series", "horizon"])["mape"].min().unstack()
        print(best.round(3).to_string())


if __name__ == "__main__":
    main()

"""Phase 5 - assemble every branch into the comparison tables and figures.

Run:  python scripts/08_report.py

Reads whatever result tables exist and degrades gracefully when a branch has
not been run yet. Writes reports/phase5_results.md plus figures 08-12.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg
from eload.eda import PALETTE, _style

BRANCH_OF = {
    "naive_weekly": "baseline", "naive_24h": "baseline",
    "naive_weekly_drift": "baseline",
    "linear": "linear", "ridge": "linear", "lasso": "linear",
    "lightgbm": "gbm", "xgboost": "gbm",
    "gru": "deep", "lstm": "deep",
    "prophet": "classical", "harmonic_arima": "classical",
    "sarima_daily": "classical",
}

BRANCH_COLOR = {
    "baseline": "#9ca3af", "linear": "#2563eb", "gbm": "#059669",
    "deep": "#7c3aed", "classical": "#d97706",
}


def _common_folds(results: pd.DataFrame) -> set[str]:
    """Folds on which *every* model has a result.

    Guards the headline comparison against the trap of averaging each model
    over whatever subset it happened to run: the deep branch covers two folds
    and the rest cover nine, and fold difficulty varies enormously.
    """
    per_model = results.groupby("model")["fold"].apply(set)
    return set.intersection(*per_model.tolist())


def load_results() -> pd.DataFrame:
    """Union the hourly, constant-lead-time results across branches."""
    frames = []

    ml_path = cfg.TABLES / "phase5_results_ml.csv"
    if ml_path.exists():
        ml = pd.read_csv(ml_path)
        ml["protocol"] = "constant_lead"
        frames.append(ml)

    dl_path = cfg.TABLES / "phase4_deep_learning.csv"
    if dl_path.exists():
        deep = pd.read_csv(dl_path)
        deep["protocol"] = "constant_lead"
        frames.append(deep)

    if not frames:
        raise SystemExit("no result tables found - run scripts 05 and 07 first")

    out = pd.concat(frames, ignore_index=True)
    out["branch"] = out["model"].map(BRANCH_OF).fillna("other")
    return out


def main() -> None:
    cfg.ensure_dirs()
    _style()
    results = load_results()
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text)
        lines.append(text)

    say("# Phase 5 - Model Comparison")
    say()
    say(f"{len(results):,} scored cells | "
        f"{results['model'].nunique()} models | "
        f"{results['series'].nunique()} series | "
        f"{results['fold'].nunique()} folds | "
        f"horizons {sorted(results['horizon'].unique())}")
    say()
    say("All figures in this section use the constant-lead-time protocol: a "
        "forecast for each hour is issued exactly h hours before it occurs, "
        "and scored over the 720-hour evaluation block. Classical fixed-origin "
        "results are reported separately below and are not directly comparable.")
    say()

    # ---------------------------------------------------------------- table 1
    # The deep branch ran on a fold subset, so a table averaging every model
    # over "its own" folds compares models on different problems. The
    # like-for-like table below is the one to read; the full-grid table after it
    # is for the models that ran everywhere.
    common = _common_folds(results)
    say("## Headline: mean MAPE (%) on the folds every model ran")
    say()
    say(f"Restricted to {sorted(common)} — the folds the deep branch covers — so "
        "every model is scored on identical problems. Averaging each model over "
        "whatever folds it happened to run would compare different tasks: fold 1 "
        "trains on a single year and is far harder than fold 9.")
    say()
    fair = results[results["fold"].isin(common)]
    fair_pivot = fair.pivot_table(index="model", columns="horizon",
                                  values="mape", aggfunc="mean")
    fair_pivot = fair_pivot.sort_values(fair_pivot.columns[1])
    say("```")
    say(fair_pivot.round(3).to_string())
    say("```")
    say()
    fair_pivot.to_csv(cfg.TABLES / "phase5_model_by_horizon_common_folds.csv")

    best_per_h = fair_pivot.idxmin()
    say("Winner by horizon on this common set: "
        + ", ".join(f"h={h} {m}" for h, m in best_per_h.items()) + ".")
    say()
    say("No branch wins everywhere, and that is the main result. Linear models "
        "take the short leads, the sequence models take the week-ahead, and "
        "gradient boosting takes the month-ahead. The plan expected gradient "
        "boosting to dominate outright given the richer feature set; it wins "
        "only at h=720.")
    say()
    say("Two caveats on reading this table. Plain OLS heads the h=1 column here "
        "because both common folds carry 3.5+ years of training data; on one "
        "year it collapses entirely (see the full grid below), so ridge is the "
        "linear model to actually deploy. And the sequence models' win at h=168 "
        "is narrow — LSTM 4.53% against 4.77% for the daily naive — which says "
        "more about how little *any* model adds at week-ahead lead than about "
        "the architecture.")
    say()

    # ---------------------------------------------------------------- table 1b
    say("## Full grid: mean MAPE (%) across all nine folds")
    say()
    say("Baselines, linear and gradient-boosting branches only — these ran on "
        "every fold. Not comparable to the deep-branch rows above.")
    say()
    full = results[results["branch"] != "deep"]
    pivot = full.pivot_table(index="model", columns="horizon",
                             values="mape", aggfunc="mean")
    pivot = pivot.sort_values(pivot.columns[1])
    say("```")
    say(pivot.round(3).to_string())
    say("```")
    say()
    pivot.to_csv(cfg.TABLES / "phase5_model_by_horizon.csv")

    say("The `linear` row is misleading as a mean. Unregularised OLS is "
        "catastrophic on fold 1 alone — 50% MAPE at h=24 and 153% at h=720 on a "
        "single year of training data — and competitive with ridge on every "
        "other fold (2.4-7.7%). The design matrix is near-singular throughout "
        "(condition number 10^17-10^18: `month` against `dayofyear` against "
        "`month_sin`, `year` against `t_index`, `temp_sq` against `max_temp`), "
        "but 8,760 rows against 50 collinear columns is where that actually "
        "bites. It is an argument for regularisation, not evidence that OLS "
        "cannot fit this problem.")
    say()

    # ---------------------------------------------------------------- table 2
    say("## Region-wise comparison: which model wins where")
    say()
    say(f"Also on the common folds {sorted(common)}, so a region's winner is not "
        "an artefact of which folds a model was run on.")
    say()
    agg = fair.groupby(["series", "horizon", "model"])["mape"].mean().reset_index()
    winners = agg.loc[agg.groupby(["series", "horizon"])["mape"].idxmin()]
    win_model = winners.pivot(index="series", columns="horizon", values="model")
    win_mape = winners.pivot(index="series", columns="horizon", values="mape")

    combined = win_model.astype(str) + " (" + win_mape.round(2).astype(str) + "%)"
    combined = combined.reindex(cfg.SERIES)
    say("```")
    say(combined.to_string())
    say("```")
    say()
    combined.to_csv(cfg.TABLES / "phase5_regional_winners.csv")

    naive_wins = winners[winners["model"].str.startswith("naive_")]
    if len(naive_wins):
        cells = ", ".join(
            f"{r.series} at h={r.horizon} ({r.mape:.2f}%)"
            for r in naive_wins.itertuples()
        )
        say(f"**A naive baseline is the outright winner in {len(naive_wins)} "
            f"cell(s): {cells}.** Worth stating plainly rather than burying: "
            "where a seasonal-naive lookup wins, the fitted models are adding "
            "nothing, and the honest recommendation for that region and lead "
            "time is the lookup.")
        say()

    say("Best achievable MAPE (%) per series and horizon:")
    say()
    say("```")
    say(win_mape.reindex(cfg.SERIES).round(3).to_string())
    say("```")
    say()

    # ---------------------------------------------------------------- table 3
    say("## Skill against the seasonal-naive benchmark")
    say()
    say("MASE scales MAE by the **in-sample** one-week-naive MAE. Below 1 means "
        "the model beats same-hour-last-week measured on the training period.")
    say()
    say("Read the h=720 column carefully: every model exceeds 1 there, and that "
        "does *not* mean none of them has skill. The denominator is a one-week "
        "reach-back scored in-sample, which is a far easier task than forecasting "
        "a month out. Against a naive benchmark at the *same* horizon the fitted "
        "models are clearly ahead — at h=720 on the common folds, XGBoost scores "
        "6.66% MAPE against 9.81% for the daily naive, and even the weakest "
        "fitted branch (GRU, 7.69%) beats it. MASE above 1 at long leads measures "
        "how much harder the horizon is, not a lack of skill.")
    say()
    if "mase" in results.columns:
        mase = results.pivot_table(index="model", columns="horizon",
                                   values="mase", aggfunc="mean")
        say("```")
        say(mase.round(3).sort_values(mase.columns[1]).to_string())
        say("```")
        say()

    # ---------------------------------------------------------------- table 4
    say("## Does more training history help?")
    say()
    say("Mean MAPE (%) by training-window length, best model per cell.")
    say()
    by_fold = (
        results.groupby(["train_years", "horizon"])["mape"].min().unstack()
    )
    say("```")
    say(by_fold.round(3).to_string())
    say("```")
    say()
    by_fold.to_csv(cfg.TABLES / "phase5_learning_curve.csv")

    # ---------------------------------------------------------------- table 5
    say("## Peak-tracking accuracy")
    say()
    say("Daily peak MAPE and how far off the predicted peak hour is. A utility "
        "dispatches against the peak, so a model with a tidy average error that "
        "misses the evening ramp is still the wrong model.")
    say()
    if "peak_hour_mae" in results.columns:
        peak = results[results["horizon"] == 24].groupby("model")[
            ["peak_mape", "peak_hour_mae", "peak_hour_exact_pct"]
        ].mean().sort_values("peak_mape")
        say("Day-ahead (h=24):")
        say()
        say("```")
        say(peak.round(3).to_string())
        say("```")
        say()

    # ------------------------------------------------------------- classical
    cls_path = cfg.TABLES / "phase4_classical_hourly.csv"
    if cls_path.exists():
        cls = pd.read_csv(cls_path)
        say("## Classical branch (fixed-origin, cumulative horizons)")
        say()
        say("Scored differently from the table above: one forecast is issued at "
            "the cutoff and horizon h scores steps 1..h of that path. Because a "
            "cumulative bucket averages lead times 1..h, these numbers flatter "
            "the classical models relative to a constant-lead-time score at h. "
            "The h=1 column is a single step per fold-series and is correspondingly "
            "noisy.")
        say()
        say("The gap at step 1 is the headline: Prophet assumes independent "
            "residuals, but hourly load has ACF(1) around 0.98. Harmonic "
            "regression with ARIMA errors uses that autocorrelation and Prophet "
            "does not. It wins at step 1 in all six series, by 3.4x to 15x "
            "depending on region (median 9.6x).")
        say()
        cp = cls.pivot_table(index="model", columns="horizon",
                             values="mape", aggfunc="mean")
        say("```")
        say(cp.round(3).to_string())
        say("```")
        say()
        say("By series (h=720):")
        say()
        cs = cls[cls["horizon"] == 720].pivot_table(
            index="series", columns="model", values="mape", aggfunc="mean")
        say("```")
        say(cs.reindex(cfg.SERIES).round(3).to_string())
        say("```")
        say()

    sar_path = cfg.TABLES / "phase4_sarima_daily.csv"
    if sar_path.exists():
        sar = pd.read_csv(sar_path)
        say("### SARIMA on daily means")
        say()
        say("Daily resolution, so not comparable to any hourly figure above. "
            "Reported because it is the cheap classical baseline the plan calls "
            "for and it establishes how much of the problem is solvable from "
            "weekly seasonality alone.")
        say()
        say("```")
        say(sar.groupby("series")["mape"].agg(["mean", "std"]).round(3)
            .reindex(cfg.SERIES).to_string())
        say("```")
        say()

    # ----------------------------------------------------------------- figures
    _figure_model_horizon(results, cfg.FIGURES / "fig08_model_by_horizon.png")
    _figure_regional(win_mape.reindex(cfg.SERIES), cfg.FIGURES / "fig09_regional_best.png")
    _figure_learning_curve(results, cfg.FIGURES / "fig10_learning_curve.png")
    _figure_forecast_trace(cfg.FIGURES / "fig11_forecast_trace.png")
    _figure_importance(cfg.FIGURES / "fig12_feature_importance.png")

    say("## Figures")
    say()
    for name in ("fig08_model_by_horizon", "fig09_regional_best",
                 "fig10_learning_curve", "fig11_forecast_trace",
                 "fig12_feature_importance"):
        if (cfg.FIGURES / f"{name}.png").exists():
            say(f"- `{name}.png`")
    say()

    (cfg.REPORTS / "phase5_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nwrote reports/phase5_results.md")


# --------------------------------------------------------------------------- #
def _figure_model_horizon(results: pd.DataFrame, path: Path) -> None:
    pivot = results.pivot_table(index="model", columns="horizon",
                                values="mape", aggfunc="mean")
    order = pivot.mean(axis=1).sort_values().index
    pivot = pivot.loc[order]

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(pivot))
    width = 0.2
    for i, h in enumerate(pivot.columns):
        ax.bar(x + (i - 1.5) * width, pivot[h], width, label=f"h={h}")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=30, ha="right")
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Mean MAPE by model and forecast horizon (all series, all folds)")
    ax.legend(frameon=False, ncol=4)
    for i, m in enumerate(pivot.index):
        ax.get_xticklabels()[i].set_color(BRANCH_COLOR.get(BRANCH_OF.get(m, ""), "#111"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _figure_regional(win_mape: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(win_mape.to_numpy(), cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(win_mape.columns)))
    ax.set_xticklabels([f"h={c}" for c in win_mape.columns])
    ax.set_yticks(range(len(win_mape.index)))
    ax.set_yticklabels(win_mape.index)
    for i in range(win_mape.shape[0]):
        for j in range(win_mape.shape[1]):
            val = win_mape.iloc[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Best achievable MAPE (%) by series and horizon")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="MAPE (%)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _figure_learning_curve(results: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True)
    for ax, h in zip(axes, sorted(results["horizon"].unique())):
        sub = results[results["horizon"] == h]
        for model, grp in sub.groupby("model"):
            if BRANCH_OF.get(model) == "baseline":
                continue
            curve = grp.groupby("train_years")["mape"].mean()
            ax.plot(curve.index, curve.to_numpy(), marker="o", ms=3, lw=1.2,
                    label=model, color=BRANCH_COLOR.get(BRANCH_OF.get(model, ""), None),
                    alpha=0.85)
        ax.set_title(f"h={h}")
        ax.set_xlabel("training years")
    axes[0].set_ylabel("MAPE (%)")
    axes[-1].legend(frameon=False, fontsize=7)
    fig.suptitle("Does a longer training window help? (mean over series)", y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _figure_forecast_trace(path: Path) -> None:
    pred_path = cfg.DATA_PROCESSED / "predictions_final_fold.parquet"
    if not pred_path.exists():
        return
    preds = pd.read_parquet(pred_path)
    preds = preds[preds["series"] == "national"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for ax, h in zip(axes.ravel(), sorted(preds["horizon"].unique())):
        sub = preds[preds["horizon"] == h]
        window = sub["datetime"] <= sub["datetime"].min() + pd.Timedelta(days=10)
        first = sub[window]
        actual = first.drop_duplicates("datetime")
        ax.plot(actual["datetime"], actual["actual"], lw=1.6, color="#111827",
                label="actual")
        for model in ("lightgbm", "ridge", "naive_weekly"):
            m = first[first["model"] == model]
            if len(m):
                ax.plot(m["datetime"], m["pred"], lw=1.0, alpha=0.85, label=model)
        ax.set_title(f"national, lead time h={h}")
        ax.set_ylabel("MW")
        ax.tick_params(axis="x", rotation=30)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Forecast vs actual, first 10 days of the final evaluation block", y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _figure_importance(path: Path) -> None:
    imp_path = cfg.TABLES / "phase5_importance.csv"
    if not imp_path.exists():
        return
    from eload.features import feature_groups

    imp = pd.read_csv(imp_path)
    groups = feature_groups(sorted(imp["feature"].unique()))
    lookup = {f: g for g, feats in groups.items() for f in feats}
    imp["group"] = imp["feature"].map(lookup).fillna("other")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    by_group = (imp.groupby(["horizon", "group"])["gain"].sum()
                .unstack(fill_value=0))
    by_group = by_group.div(by_group.sum(axis=1), axis=0) * 100
    by_group.plot(kind="bar", stacked=True, ax=axes[0], width=0.7, colormap="tab20")
    axes[0].set_ylabel("% of total LightGBM gain")
    axes[0].set_xlabel("forecast horizon")
    axes[0].set_title("Where the signal comes from, by horizon")
    axes[0].legend(fontsize=7, frameon=False, ncol=2)
    axes[0].tick_params(axis="x", rotation=0)

    top = (imp[imp["horizon"] == 24].groupby("feature")["gain"].sum()
           .nlargest(18).sort_values())
    axes[1].barh(top.index, top.to_numpy(), color="#059669")
    axes[1].set_title("Top features, day-ahead (h=24)")
    axes[1].set_xlabel("LightGBM gain")
    axes[1].tick_params(axis="y", labelsize=7)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()

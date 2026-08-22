"""Generate the three modelling notebooks (Phases 4A/4B/4C).

Run:  python scripts/make_model_notebooks.py

Each notebook demonstrates its method live on one fold - cheap enough to
execute in about a minute - and then loads the full expanding-origin results
from `reports/tables/`, which the pipeline scripts produce. Re-fitting the whole
grid inside a notebook would take 97 minutes and buy nothing.

Requires scripts 05, 05b, 06 and 07 to have run first.
"""
from __future__ import annotations

from _nbbuild import BRANCH_TABLE, PREAMBLE, NotebookBuilder


# =========================================================================== #
# 02 - Feature engineering and the regression branch
# =========================================================================== #
def build_regression() -> None:
    nb = NotebookBuilder("02_regression_ml.ipynb")

    nb.md(f"""
# Regression Branch — Leak-Safe Features, Linear and Gradient Boosting

**Phase 3 + 4B.** Feature construction with a causality guarantee that is
*tested* rather than asserted, then the linear and tree branches evaluated over
nine expanding-origin folds.

The headline from this branch is not that gradient boosting wins. It is that
**gradient boosting wins at exactly one of four horizons**, which is not what the
project plan predicted.

{BRANCH_TABLE}
""")

    nb.md("""
## Phase 3 — Feature Engineering

One invariant governs this module: every feature at time *t* is computable
strictly before *t*. Calendar and holiday fields are exempt because they are
known arbitrarily far ahead; the monthly temperature regressor is treated as a
known covariate, with the coverage caveat from notebook 01.
""")

    nb.code(PREAMBLE + """
from eload import config as cfg
from eload import cv, features, metrics, models

df = pd.read_parquet(cfg.DATA_INTERIM / "load_clean.parquet")
print(f"clean frame: {df.shape[0]:,} hours x {df.shape[1]} columns")
""")

    nb.code("""
X, y = features.build_feature_matrix(df, "national",
                                     lags=cv.lags_for_horizon(24), min_lag=24)
print(f"design matrix: {X.shape[0]:,} rows x {X.shape[1]} features\\n")

for group, names in features.feature_groups(list(X.columns)).items():
    print(f"  {group:12s} {len(names):>2d}  {', '.join(names[:6])}"
          + ("..." if len(names) > 6 else ""))
""")

    nb.md("""
### Horizon-aware lag selection

A direct model at lead time *h* may not reference any observation more recent
than *t − h* — that observation has not happened yet when the forecast is issued.
`lags_for_horizon` enforces this by filtering a shared lag pool.
""")

    nb.code("""
for h in cfg.HORIZONS:
    lags = cv.lags_for_horizon(h)
    print(f"h={h:<4d} {len(lags):>2d} lags  min={min(lags):<5d} "
          f"{list(lags[:8])}{'...' if len(lags) > 8 else ''}")
    assert min(lags) >= h
""")

    nb.md("""
### The leakage test

This is the part worth reading closely. Rather than trusting that the code above
is causal, the guarantee is verified numerically: rebuild the entire design
matrix after replacing **every observation past a cut point with noise**, and
check that nothing at or before the cut moved.

A feature that reads the future would change. Nothing else can.
""")

    nb.code("""
cut = len(df) // 2
X_ref, _ = features.build_feature_matrix(df, "national")

corrupted = df.copy()
rng = np.random.default_rng(1)
for col in cfg.SERIES:
    vals = corrupted[col].to_numpy(copy=True)
    vals[cut:] = rng.normal(1e6, 1e5, len(vals) - cut)   # nonsense, far out of range
    corrupted[col] = vals

X_bad, _ = features.build_feature_matrix(corrupted, "national")

drift = (X_ref.iloc[:cut] - X_bad.iloc[:cut]).abs().max()
offenders = drift[drift.fillna(0) > 1e-9]

print(f"features checked      : {X_ref.shape[1]}")
print(f"rows checked          : {cut:,}")
print(f"future values replaced: {len(df) - cut:,}")
print(f"largest drift observed: {drift.fillna(0).max():.3e}")
assert offenders.empty, f"these features read the future: {offenders.to_dict()}"
print("\\nPASS: no feature at or before the cut moved. The matrix is causal.")
""")

    nb.md("""
The same check runs in `tests/test_leakage.py`, so it guards future edits rather
than just this notebook. The subtlety it catches most often is rolling
statistics: `s.rolling(24).mean()` includes the current observation and hands the
model its own answer, while `s.shift(1).rolling(24).mean()` does not. The two
produce identically-named columns.
""")

    nb.code("""
# Why the shift has to come before the rolling call, not after.
probe = 20_000
s = df["national"]
causal = X_ref["roll_mean_24"].iloc[probe]
leaky  = s.iloc[probe - 23:probe + 1].mean()

print(f"roll_mean_24 as built (t-24..t-1) : {causal:,.2f}")
print(f"if built as rolling(24) (t-23..t) : {leaky:,.2f}")
print(f"difference                        : {abs(causal - leaky):,.2f} MW")
print(f"actual value at t                 : {s.iloc[probe]:,.2f}")
""")

    nb.md("""
## Phase 5 — The evaluation protocol

Two decisions here shaped every number that follows.

**Horizon means constant lead time.** Over each 720-hour block, a forecast for
every hour is issued exactly *h* hours before it occurs — so h=24 is "the
day-ahead forecast", scored 720 times per fold, not "step 24 of one monthly
path", which would rest on a single observation.

**Folds step every six months.** Annual cutoffs would put all evaluation blocks
in January.
""")

    nb.code("""
folds = cv.expanding_origin_folds(df.index)
for f in folds:
    season = "monsoon" if f.cutoff.month == 7 else "winter "
    print(f"{f.name}  {season}  train {f.train_years:.1f}y "
          f"({len(f.train_index):>6,}h)  test {f.test_index[0]:%Y-%m-%d}")

assert len({f.cutoff.month for f in folds}) >= 2, "all blocks in one season"
print(f"\\nPASS: {len(folds)} folds spanning both winter and monsoon test blocks.")
""")

    nb.md("""
That check is not decoration. The original design used yearly cutoffs, which put
all five evaluation blocks in January — measuring winter performance exclusively
in a study whose headline finding lives in the monsoon. The difference is large:
""")

    nb.code("""
dl = pd.read_csv(cfg.TABLES / "phase4_deep_learning.csv")
season_gap = dl[dl.horizon == 720].pivot_table(
    index="series", columns="fold", values="mape").round(2)
season_gap.columns = ["fold6 (monsoon)", "fold9 (winter)"]
season_gap["ratio"] = (season_gap.iloc[:, 0] / season_gap.iloc[:, 1]).round(2)
print("Month-ahead MAPE, monsoon vs winter test block:")
season_gap
""")

    nb.md("""
Monsoon-block errors run 2–3× the winter ones for four of five regions. A
January-only design would have reported every long-horizon number optimistic by
that factor.

## Phase 4B — Fitting the branch

Demonstrated live on one fold; the full grid comes from `05_train_eval.py`.
""")

    nb.code("""
fold = folds[-1]                      # fold9: 5 years of history, winter block
horizon = 24
X, y = features.build_feature_matrix(df, "national",
                                     lags=cv.lags_for_horizon(horizon),
                                     min_lag=horizon)
X_tr, y_tr, X_te, y_te = cv.evaluation_slice(X, y, fold)
cv.sanity_check_fold(fold, horizon)

print(f"{fold.describe()}\\n")

for model in (models.LinearForecaster("ridge", alpha=10.0),
              models.LightGBMForecaster(),
              models.SeasonalNaive(df["national"], horizon, season=168)):
    model.fit(X_tr, y_tr)
    scores = metrics.evaluate(y_te, model.predict(X_te),
                              insample=y_tr.to_numpy(), with_peak=True)
    print(f"{model.name:16s} MAPE={scores['mape']:6.3f}%  "
          f"RMSE={scores['rmse']:8,.0f}  MASE={scores['mase']:.3f}  "
          f"peak-hour MAE={scores['peak_hour_mae']:.2f}h")
""")

    nb.md("""
## Results across the full grid

1,728 scored cells: 6 series × 9 folds × 4 horizons × 8 models.
""")

    nb.code("""
res = pd.read_csv(cfg.TABLES / "phase5_results_ml.csv")
res["branch"] = np.where(res.model.str.startswith("naive_"), "baseline",
                 np.where(res.model.isin(["linear", "ridge", "lasso"]), "linear", "gbm"))
print(f"{len(res):,} rows | {res.model.nunique()} models | "
      f"{res.fold.nunique()} folds | {res.series.nunique()} series")

full = res.pivot_table(index="model", columns="horizon", values="mape")
full.sort_values(24).round(3)
""")

    nb.md("""
The `linear` row is the one to be careful with. Read as a mean it looks
catastrophic; read per fold it is a story about conditioning.
""")

    nb.code("""
ols = res[res.model == "linear"].pivot_table(
    index="train_years", columns="horizon", values="mape")
print("Unregularised OLS by training-window length:")
display(ols.round(2))

# Why fold 1 specifically
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

f1 = folds[0]
Xh, yh = features.build_feature_matrix(df, "national",
                                       lags=cv.lags_for_horizon(720), min_lag=720)
Xtr1, ytr1, _, _ = cv.evaluation_slice(Xh, yh, f1)
Z = StandardScaler().fit_transform(
    SimpleImputer(strategy="median").fit_transform(Xtr1.to_numpy(float)))
print(f"\\nfold1: {Xtr1.shape[0]:,} rows x {Xtr1.shape[1]} features")
print(f"condition number: {np.linalg.cond(Z):.3g}")
""")

    nb.md("""
The design matrix is near-singular throughout — `month` against `dayofyear`
against `month_sin`, `year` against `t_index`, `temp_sq` against `max_temp` are
all near-exact dependencies I introduced deliberately for the tree models. With
8,760 rows against 50 collinear columns that singularity bites; with 30,000+ rows
it does not, and OLS becomes competitive with ridge.

**It is an argument for regularisation, not evidence that OLS cannot fit this
problem.** Ridge is the linear model to deploy.
""")

    nb.md("""
### Where the signal comes from

LightGBM gain by feature family, per horizon.
""")

    nb.code("""
imp = pd.read_csv(cfg.TABLES / "phase5_importance.csv")
groups = features.feature_groups(sorted(imp.feature.unique()))
lookup = {f: g for g, feats in groups.items() for f in feats}
imp["group"] = imp.feature.map(lookup).fillna("other")

share = imp.groupby(["horizon", "group"])["gain"].sum().unstack(fill_value=0)
share = (share.div(share.sum(axis=1), axis=0) * 100).round(1)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
share.plot(kind="bar", stacked=True, ax=axes[0], width=.7, colormap="tab20")
axes[0].set_ylabel("% of total gain"); axes[0].set_xlabel("horizon")
axes[0].set_title("Signal source by forecast horizon")
axes[0].legend(fontsize=7, frameon=False, ncol=2); axes[0].tick_params(axis="x", rotation=0)

top = imp[imp.horizon == 24].groupby("feature")["gain"].sum().nlargest(15).sort_values()
axes[1].barh(top.index, top.to_numpy(), color="#059669")
axes[1].set_title("Top features, day-ahead"); axes[1].tick_params(axis="y", labelsize=8)
plt.tight_layout(); plt.show()

display(share)
""")

    nb.md("""
The shift is exactly what a correct protocol should produce: lag features carry
~61% of gain at h=1 and ~28% at h=720, while calendar rises from 8% to 19%. The
model leans on autocorrelation when it has it and on the calendar when it does
not.

**Temperature contributes ~2% even at month-ahead lead** — the cost of a monthly,
44%-imputed regressor.
""")

    nb.md("""
### Skill against the benchmark

MASE scales MAE by the **in-sample** one-week-naive MAE.
""")

    nb.code("""
mase = res.pivot_table(index="model", columns="horizon", values="mase")
display(mase.sort_values(24).round(3))

h720 = res[res.horizon == 720].groupby("model")["mape"].mean().sort_values()
print("\\nBut at h=720, compare against a naive at the SAME horizon:")
print(h720.round(3).to_string())
""")

    nb.md("""
Every model exceeds MASE 1.0 at h=720, and that does **not** mean none has skill.
The denominator is a one-week reach-back scored in-sample — a far easier task
than forecasting a month out. Against a same-horizon naive the fitted models are
clearly ahead: XGBoost at 5.77% against 8.16% for the daily naive.

**MASE above 1 at long leads measures how much harder the horizon is, not an
absence of skill.** Reading it the other way is an easy mistake to make.

## Conclusions for this branch

- Gradient boosting wins **one horizon of four** (h=720), not the dominance the
  plan expected from a richer feature set.
- Regularised linear regression is the best short-lead model and is far cheaper
  than either alternative — worth knowing before reaching for a GPU.
- The signal migrates from autocorrelation to calendar as lead time grows, which
  is the protocol working correctly.
- Temperature is near-inert at monthly resolution.

Next: `03_rnn_lstm.ipynb`.
""")

    nb.write()


# =========================================================================== #
# 03 - Deep learning
# =========================================================================== #
def build_rnn() -> None:
    nb = NotebookBuilder("03_rnn_lstm.ipynb")

    nb.md(f"""
# Deep Learning Branch — Multi-Horizon GRU and LSTM

**Phase 4C.** A recurrent encoder over a 168-hour lookback feeding four horizon
heads, trained per series and evaluated under the same constant-lead-time
protocol as the regression branch.

Two findings dominate this branch, and neither is about the architecture:
**how the inputs are normalised mattered enormously**, and **the GRU-vs-LSTM
choice did not matter at all**.

{BRANCH_TABLE}
""")

    nb.md("""
## Architecture

One encoder, four heads. Each head also receives the calendar covariates of *its
own* target hour, which are known arbitrarily far ahead and would otherwise be
unavailable to a model whose only input is past load.

The multi-head design is what keeps this branch comparable to the regression
branch. For a window ending at `i-1`, head *h* predicts `y[i+h-1]`: the encoder
sees data up to exactly `target - h`, matching the information a direct LightGBM
model gets at the same lead. A single-output network would need four separate
fits to achieve that.

The cost is capacity — one encoder serving leads from one hour to one month.
That is a genuine handicap at short leads, and it shows in the results.
""")

    nb.code(PREAMBLE + """
import torch
torch.set_num_threads(6)

from eload import config as cfg
from eload import cv, dl, metrics

df = pd.read_parquet(cfg.DATA_INTERIM / "load_clean.parquet")
folds = {f.name: f for f in cv.expanding_origin_folds(df.index)}
position = {t: i for i, t in enumerate(df.index)}

calendar = dl.build_calendar(df.index)
print(f"calendar covariates: {calendar.shape[1]} channels x {calendar.shape[0]:,} hours")
print(f"  {', '.join(dl.CALENDAR_COLS)}")
""")

    nb.md("""
### Window construction

Verify the lead times are what the protocol claims before trusting any number
that comes out of the model.
""")

    nb.code("""
load = df["national"].to_numpy(float)
probe = np.array([30_000, 30_001, 30_002])
w = dl.make_windows(load, calendar, probe, cfg.SEQ_LOOKBACK, cfg.HORIZONS)

print(f"past      {w['past'].shape}   (batch, lookback, 1 load + {calendar.shape[1]} calendar)")
print(f"future_cal{w['future_cal'].shape}   (batch, horizons, calendar)")
print(f"target    {w['target'].shape}   (batch, horizons)\\n")

i = probe[0]
print(f"window ending at index {i-1} -> {df.index[i-1]}")
for k, h in enumerate(cfg.HORIZONS):
    tgt = i + h - 1
    lead = tgt - (i - 1)
    print(f"  head {k}: target index {tgt} ({df.index[tgt]})  lead = {lead}h")
    assert lead == h
print("\\nPASS: every head sees exactly its own lead time.")
""")

    nb.md("""
## The normalisation finding

The obvious choice — standardise by the training mean and standard deviation —
fails on this series, and fails *quietly*. Demand grows 7–10% a year, so the tail
of any training window sits well above the mean of the window as a whole. A model
trained on globally scaled targets learns the average level and is biased low on
everything recent.

The symptom looks exactly like overfitting.
""")

    nb.code("""
fold = folds["fold9"]
train_end = position[fold.cutoff]
tr = load[:train_end]

split = int(len(tr) * .9)
body, tail = tr[:split], tr[split:]
mu, sd = body.mean(), body.std()

print(f"training body mean  : {body.mean():>10,.0f} MW")
print(f"validation tail mean: {tail.mean():>10,.0f} MW")
print(f"shift               : {(tail.mean() - body.mean()) / body.mean() * 100:>9.1f} %")
print(f"in units of sd      : {(tail.mean() - body.mean()) / sd:>9.2f}")
print("\\nA model calibrated on the body is biased low on the tail by "
      f"{(tail.mean() - body.mean()) / sd:.2f} sd before it learns anything.")
""")

    nb.md("""
Normalising **each window by its own mean and standard deviation** removes this
entirely: the network predicts a deviation from the local level, so it learns
*shape* rather than *level*. That is both the right inductive bias for a trending
series and what lets one architecture serve regions whose scales differ by 20×.

Measured effect on national, fold9 — the same model, the same epochs, only the
scaling changed:

| horizon | global scaling | per-window | change |
|---|---|---|---|
| h=1 | 2.651% | 0.923% | −65% |
| h=24 | 2.398% | 1.610% | −33% |
| h=168 | 3.038% | 1.958% | −36% |
| h=720 | 7.349% | 3.708% | −50% |

Roughly half the error, from a change that touches no layer of the network.
""")

    nb.md("""
## Training

A short run here to show the mechanics and the validation curve; the full sweep
comes from `07_deep_learning.py`.
""")

    nb.code("""
import time
t0 = time.time()
result = dl.train_rnn(load, calendar, train_end, cfg.HORIZONS,
                      cell="gru", epochs=6, stride=8, verbose=True)
print(f"\\n{result.epochs_run} epochs in {time.time()-t0:.0f}s "
      f"(stride 8 — thinned for notebook speed)")
""")

    nb.code("""
hist = pd.DataFrame(result.history)
plt.figure(figsize=(7, 3.6))
plt.plot(hist.epoch, hist.train, marker="o", ms=4, label="train")
plt.plot(hist.epoch, hist.val, marker="s", ms=4, label="validation")
plt.xlabel("epoch"); plt.ylabel("MSE (per-window scaled)")
plt.title("Validation loss falls — the level shift is gone")
plt.legend(frameon=False); plt.tight_layout(); plt.show()
""")

    nb.md("""
Validation loss decreases. Under global scaling it rose monotonically from the
first epoch while training loss fell — the signature that reads as overfitting
and is actually a distribution shift.
""")

    nb.code("""
target_positions = np.array([position[t] for t in fold.test_index])
actual = df.loc[fold.test_index, "national"]

for k, h in enumerate(cfg.HORIZONS):
    pred = dl.predict_at_horizon(result, load, calendar,
                                 target_positions, k, cfg.HORIZONS)
    print(f"  h={h:<4d} MAPE={metrics.mape(actual, pred):6.3f}%  "
          f"RMSE={metrics.rmse(actual, pred):8,.0f}")
print("\\n(6 epochs at stride 8 — the full run reaches better numbers)")
""")

    nb.md("""
## Full results

24 fits: 6 series × 2 folds × 2 architectures. The deep branch runs on a fold
subset because a full 9-fold sweep is ~108 fits at five minutes each on CPU —
nine hours, to characterise a history-length trend the regression branch already
covers.
""")

    nb.code("""
res = pd.read_csv(cfg.TABLES / "phase4_deep_learning.csv")
print(f"{len(res)} scored cells | {res.model.nunique()} architectures | "
      f"{res.series.nunique()} series | folds {sorted(res.fold.unique())}")
res.pivot_table(index="model", columns="horizon", values="mape").round(3)
""")

    nb.md("""
### GRU versus LSTM

The plan treats "LSTM/GRU" as a choice. On this data it is not one.
""")

    nb.code("""
p = res.pivot_table(index=["series", "fold", "horizon"], columns="model", values="mape")
wins = (p.gru < p.lstm).groupby(level="horizon").agg(["sum", "count"])
wins.columns = ["gru_wins", "of"]
display(wins)

diff = (p.gru - p.lstm).abs()
print(f"median |GRU - LSTM| MAPE gap: {diff.median():.3f} pp")
print(f"overall GRU wins: {int((p.gru < p.lstm).sum())}/{len(p)}")
""")

    nb.md("""
Six of twelve, seven of twelve, five of twelve, six of twelve. A coin flip, with
a median absolute gap far below the spread between folds. **The architecture
decision is not where the performance lives** — the inputs are.

### Season, not history length, drives difficulty
""")

    nb.code("""
gap = res[res.horizon == 720].pivot_table(index="series", columns="fold", values="mape")
gap.columns = ["fold6 monsoon (3.5y)", "fold9 winter (5.0y)"]
gap["ratio"] = (gap.iloc[:, 0] / gap.iloc[:, 1]).round(2)
gap.round(2)
""")

    nb.md("""
Note what this rules out. Fold6 has *less* training history than fold9 and is
harder — but the ordering is not about history length, because the regression
branch shows performance improving smoothly with history. It is the monsoon test
block. Western goes from 5.6% to 16.2%.

### Where the deep branch stands
""")

    nb.code("""
ml = pd.read_csv(cfg.TABLES / "phase5_results_ml.csv")
both = pd.concat([ml, res], ignore_index=True)
common = both[both.fold.isin(["fold6", "fold9"])]
common.pivot_table(index="model", columns="horizon", values="mape").round(3).sort_values(168)
""")

    nb.md("""
On identical folds the sequence models win **h=168 only** — LSTM at 4.53%
against 4.77% for a daily naive lookup, a 5% margin. They are the weakest fitted
branch at h=1 (2.0–2.2% against 0.90% for ridge) and at h=720.

The h=1 weakness is the multi-head trade showing up: one encoder serving four
leads cannot specialise, and at one hour ahead a linear model on explicit lag
features is very hard to beat.

## Conclusions for this branch

- **Per-window normalisation roughly halved error at every horizon.** The single
  highest-impact change in the branch, and it touches no layer.
- **GRU vs LSTM is a coin flip** — 24 of 48 head-to-heads.
- The sequence models win one horizon, narrowly, and lose the rest.
- Monsoon test blocks are 2–3× harder than winter ones at long lead.

Next: `04_classical.ipynb`.
""")

    nb.write()


# =========================================================================== #
# 04 - Classical
# =========================================================================== #
def build_classical() -> None:
    nb = NotebookBuilder("04_classical.ipynb")

    nb.md(f"""
# Classical Branch — SARIMA, Prophet and Dynamic Harmonic Regression

**Phase 4A.** Three models answering three different questions, plus the
cleanest single result in the whole study: **what it costs to assume independent
residuals when ACF(1) is 0.98.**

{BRANCH_TABLE}
""")

    nb.md("""
## Protocol note — read before the numbers

These are fixed-origin forecasters: fit once at the cutoff, forecast the next 720
hours. Horizon buckets are therefore **cumulative** (h=24 scores steps 1–24), not
the constant-lead-time protocol used for the other two branches.

The two are not interchangeable, and the bias runs in a known direction: a
cumulative bucket averages lead times 1..h, so it flatters these models relative
to a constant-lead-time score at h. The h=1 column is a single step per
fold-series and is correspondingly noisy.
""")

    nb.code(PREAMBLE + """
from eload import classical, config as cfg, cv, metrics

df = pd.read_parquet(cfg.DATA_INTERIM / "load_clean.parquet")
folds = cv.expanding_origin_folds(df.index)

fold = folds[0]                       # 1 year of history — keeps this notebook quick
train = df.loc[fold.train_index, "national"]
actual = df.loc[fold.test_index, "national"]
print(fold.describe())
""")

    nb.md("""
## SARIMA on daily means

The plan's cheap baseline: aggregate to daily, one weekly seasonality, a few
thousand observations. It cannot produce an hourly forecast, so it is scored on
its own daily-resolution track rather than mixed into the hourly table.
""")

    nb.code("""
fc = classical.fit_sarima_daily(train, cfg.EVAL_BLOCK_HOURS)
daily_actual = actual.resample("D").mean()
pred = fc.predictions.reindex(daily_actual.index)

print(f"fit in {fc.fit_seconds:.1f}s | order {fc.info['order']} x "
      f"{fc.info['seasonal_order']} | AIC {fc.info['aic']:,.0f}")
print(f"daily-resolution MAPE: {metrics.mape(daily_actual, pred):.3f}%")

plt.figure(figsize=(11, 3.6))
plt.plot(daily_actual.index, daily_actual, lw=1.6, color="#111827", label="actual")
plt.plot(pred.index, pred, lw=1.4, color="#dc2626", ls="--", label="SARIMA")
plt.ylabel("MW"); plt.title("SARIMA(1,1,1)(1,1,1,7) on daily means, 30-day forecast")
plt.legend(frameon=False); plt.tight_layout(); plt.show()
""")

    nb.code("""
sar = pd.read_csv(cfg.TABLES / "phase4_sarima_daily.csv")
print("Daily-resolution MAPE across all 6 series x 9 folds:")
sar.groupby("series")["mape"].agg(["mean", "std", "max"]).round(2)
""")

    nb.md("""
Northern is worst by a wide margin (10.4% mean, 21.2% at its worst fold) and
eastern best (4.0%). That ordering is not arbitrary — it is the seasonality
finding from notebook 01 reappearing. A model whose only seasonal term is weekly
does badly precisely where the load is monsoon-driven and weekly structure is
weakest.

## Prophet

All three seasonalities plus an Indian holiday calendar. Prophet is a pure
function of time: no lagged observation enters the model.
""")

    nb.code("""
fc_p = classical.fit_prophet(train, fold.test_index)
print(f"fit in {fc_p.fit_seconds:.0f}s | {fc_p.info['n_changepoints']} changepoints")

for row in classical.score_cumulative_horizons(actual, fc_p.predictions):
    print(f"  h={row['horizon']:<4d} MAPE={row['mape']:6.3f}%  "
          f"RMSE={row['rmse']:8,.0f}")
""")

    nb.md("""
## Dynamic harmonic regression

Fourier terms for all three periods with **ARIMA errors**. This exists because of
what Prophet gets structurally wrong here: Prophet assumes residuals are
independent, and hourly load has ACF(1) ≈ 0.98.

It is also the tractable member of the TBATS family. TBATS itself estimates a
trigonometric state-space model whose parameter count scales with the seasonal
harmonics; on 40k+ hourly points with three periods that runs to hours per fit,
which is why the plan's "TBATS or Prophet" resolved to Prophet plus this.
""")

    nb.code("""
X_demo = classical.build_fourier_design(train.index[:500])
print(f"Fourier basis: {X_demo.shape[1]} columns "
      f"(daily 10 harmonics, weekly 5, annual 3)\\n")

fig, axes = plt.subplots(3, 1, figsize=(11, 5), sharex=True)
for ax, (label, cols) in zip(axes, [
        ("daily",  ["daily_sin1", "daily_cos1", "daily_sin3"]),
        ("weekly", ["weekly_sin1", "weekly_cos1"]),
        ("annual", ["annual_sin1", "annual_cos1"])]):
    for c in cols:
        ax.plot(X_demo.index, X_demo[c], lw=1.1, label=c)
    ax.set_ylabel(label); ax.legend(frameon=False, fontsize=7, ncol=3)
plt.suptitle("Fourier basis, first 500 hours"); plt.tight_layout(); plt.show()
""")

    nb.code("""
fc_h = classical.fit_harmonic_arima(train, fold.test_index)
print(f"fit in {fc_h.fit_seconds:.0f}s | {fc_h.info['n_exog']} exog columns | "
      f"ARIMA{fc_h.info['order']} errors | AIC {fc_h.info['aic']:,.0f}\\n")

for row in classical.score_cumulative_horizons(actual, fc_h.predictions):
    print(f"  h={row['horizon']:<4d} MAPE={row['mape']:6.3f}%  "
          f"RMSE={row['rmse']:8,.0f}")
""")

    nb.md("""
### The autocorrelation result

Set the two side by side at step one. This is the cleanest finding in the study.
""")

    nb.code("""
cls = pd.read_csv(cfg.TABLES / "phase4_classical_hourly.csv")
step1 = cls[cls.horizon == 1].pivot_table(index="series", columns="model", values="mape")
step1["ratio"] = (step1.prophet / step1.harmonic_arima).round(1)
display(step1.round(2))

print(f"\\nharmonic-ARIMA beats Prophet at step 1 in "
      f"{int((step1.harmonic_arima < step1.prophet).sum())}/{len(step1)} series")
print(f"median advantage: {step1['ratio'].median():.1f}x")
""")

    nb.md("""
**Every series, by 3.4× to 15×.** Prophet scores 7.15% on national where harmonic
regression scores 0.50%.

The two models carry the same seasonal structure and the same holiday calendar.
The only material difference is that one models the residual as an ARIMA process
and the other assumes it is white noise. On a series with ACF(1) = 0.98, that
assumption discards the single strongest signal available.

It reverses at long lead for three of six series, where Prophet's smoother trend
extrapolation helps:
""")

    nb.code("""
h720 = cls[cls.horizon == 720].pivot_table(index="series", columns="model", values="mape")
h720["winner"] = np.where(h720.harmonic_arima < h720.prophet, "harmonic", "prophet")
h720.round(2)
""")

    nb.md("""
Prophet is catastrophic on northern at month-ahead (28.3%) — the monsoon region
again, where a smooth trend plus fixed seasonality cannot represent the June–
September surge.

## Prediction intervals

Prophet ships 90% intervals for free. They are worth checking rather than
trusting, and this is Phase 6's "prediction intervals" goal answered as a
by-product.
""")

    nb.code("""
iv = pd.read_parquet(cfg.DATA_PROCESSED / "prophet_intervals.parquet")
iv["covered"] = (iv.actual >= iv.lower) & (iv.actual <= iv.upper)
iv["width_pct"] = (iv.upper - iv.lower) / iv.actual * 100

cover = iv.groupby("series").agg(coverage=("covered", "mean"),
                                 mean_width_pct=("width_pct", "mean"))
cover["coverage"] = (cover.coverage * 100).round(1)
cover["mean_width_pct"] = cover.mean_width_pct.round(1)
display(cover.sort_values("coverage"))
print(f"overall: {iv.covered.mean()*100:.1f}% empirical coverage against a "
      f"90% nominal band")
""")

    nb.code("""
sub = iv[(iv.series == "national") & (iv.fold == "fold9")].head(336)
plt.figure(figsize=(12, 3.8))
plt.fill_between(sub.datetime, sub.lower, sub.upper, alpha=.22,
                 color="#d97706", label="90% interval")
plt.plot(sub.datetime, sub.actual, lw=1.3, color="#111827", label="actual")
plt.plot(sub.datetime, sub.pred, lw=1.1, color="#d97706", label="Prophet")
plt.ylabel("MW"); plt.title("Prophet intervals, national, first 14 days of fold9")
plt.legend(frameon=False, ncol=3); plt.xticks(rotation=30)
plt.tight_layout(); plt.show()
""")

    nb.md("""
**65.8% empirical coverage against a 90% nominal band** — badly miscalibrated,
and worst on northern at 48.0%, which also carries the *widest* bands. Wide and
wrong at once is the tell: the intervals are not merely too narrow, they are the
wrong shape, because iid residual variance cannot price autocorrelated error or
trend-extrapolation uncertainty.

Anyone reporting these bands to a control room would be materially overstating
confidence.

## Full classical results
""")

    nb.code("""
cls.pivot_table(index="model", columns="horizon", values="mape").round(3)
""")

    nb.md("""
## Conclusions for this branch

- **Modelling residual autocorrelation is worth 3–15× at short lead.** The single
  clearest methodological result in the study.
- SARIMA on daily means fails hardest exactly where weekly seasonality is
  weakest — the notebook 01 finding reappearing in model performance.
- Prophet's out-of-the-box intervals achieve 66% coverage at a 90% nominal level
  and should not be reported without recalibration.
- Both hourly classical models are well behind the ML and deep branches at every
  horizon, even with the cumulative-bucket advantage. **Time-only models cannot
  compete with lag-based models on hourly load.**

The plan anticipated a "SARIMA-wins" narrative from the reference retail study.
On hourly Indian load with five years of history, it does not hold: the classical
branch is the weakest of the three.
""")

    nb.write()


if __name__ == "__main__":
    build_regression()
    build_rnn()
    build_classical()

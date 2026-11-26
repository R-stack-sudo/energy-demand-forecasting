# Hourly Electrical Load Forecasting — India

Multi-seasonal load forecasting across India's national grid and its five
regional control areas, 2019-01-01 to 2024-04-30 (46,728 hourly observations).

Three modelling branches — classical, gradient boosting, and recurrent neural
networks — compared under a single expanding-origin protocol at four forecast
horizons (1h, 24h, 168h, 720h), for every region separately.

---

## Data

The source workbooks are not committed — the dataset belongs to its Kaggle
publisher and every artefact in `reports/` is reproducible from it. Fetch it
into `data/raw/` first:

```bash
mkdir -p data/raw
curl -L -o data/raw/archive.zip "https://www.kaggle.com/api/v1/datasets/download/shubhamvashisht/hourly-load-india-electrical-load-forecasting"
unzip data/raw/archive.zip -d data/raw
```

No Kaggle credentials are required — the endpoint redirects to a public signed
URL. You should end up with `hourlyLoadDataIndia.xlsx` (46,728 hourly rows,
2019-01-01 to 2024-04-30) and `monthly_temp.xlsx` (36 monthly observations).

## Environment

```bash
python -m venv C:\venvs\eload
C:\venvs\eload\Scripts\python -m pip install -r requirements.txt
C:\venvs\eload\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The venv lives **outside the project tree deliberately**. Windows caps paths at
260 characters unless `LongPathsEnabled` is set, and torch ships a vendored
license tree (`torch.dist-info/licenses/third_party/kineto/.../googlemock/scripts/generator`)
that exceeds the cap under this project's path, producing a half-installed
package that imports and then fails on `torchgen`. A short venv root avoids it
without touching machine-wide registry settings.

Run everything:

```bash
bash run_all.sh
```

---

## Layout

```
notebooks/       generated, executed, outputs baked in — the narrative read
  01_intake_and_seasonality.ipynb   Phase 0-2: intake, integrity, seasonality
  02_regression_ml.ipynb            Phase 3 + 4B: leak-safe features, linear, GBM
  03_rnn_lstm.ipynb                 Phase 4C: multi-horizon GRU / LSTM
  04_classical.ipynb                Phase 4A: SARIMA, Prophet, harmonic regression
src/eload/
  config.py      paths, column maps, CV grid
  ingest.py      Phase 1 — loading, integrity audit, cleaning
  eda.py         Phase 2 — decomposition, seasonality strength, regional profiles
  features.py    Phase 3 — leak-safe feature construction
  cv.py          Phase 5 — expanding-origin folds, horizon protocol
  metrics.py     RMSE / MAE / MAPE / sMAPE / MASE / peak-tracking
  models.py      Phase 4B — baselines, linear, gradient boosting
  classical.py   Phase 4A — SARIMA, Prophet, dynamic harmonic regression
  dl.py          Phase 4C — multi-horizon LSTM / GRU
scripts/         numbered pipeline stages, 01 → 08
tests/           17 tests, leakage and protocol invariants
reports/         generated markdown, figures/, tables/
```

---

## Phase 1 — what the data actually is

**The hourly index is perfect.** 46,728 rows, zero missing hours, zero
duplicate timestamps, a complete hourly grid across the full span. That is
unusual enough to be worth suspicion rather than relief — real telemetry has
gaps, so a spotless grid suggests the vendor already repaired it. Two
observations support that reading:

- **~189 hours sit in flat runs** across the regional series (eastern 78h in 14
  runs, northern 50h in 10, southern 49h in 9, western 7h, north-eastern 5h).
  Hourly demand does not hold constant to two decimals for nine hours.
- **Several flat runs land on exactly round values** — 59369.00, 62477.00,
  65960.00, 61629.00 — the signature of manual patching rather than a stuck
  meter, which would freeze on an arbitrary reading.

The national series shows no flat runs, but that is an artefact: summing five
regions destroys exact repeats.

**National load is the exact sum of the five regions.** Residuals sit at
floating-point noise (median 0, max 0.02 MW on values around 160,000 MW). The
hierarchy is coherent by construction, so reconciliation is trivially satisfied
— and the national series carries no information the regions do not.

**`monthly_temp.xlsx` contains a leakage trap.** Its `Monthly_load` column
correlates with our own monthly mean of national load at r = 1.0000000000, max
absolute difference 0.000000 MW. It *is* the target, aggregated. It is dropped
at ingestion and never reaches the feature builder.

**Temperature covers 56% of the record.** The file holds 36 monthly
observations (2019-01 to 2021-12) against 64 months of load. The remaining 28
months take a calendar-month climatology, so **43.7% of hourly rows carry an
imputed temperature**, flagged in the data by `temp_is_climatology`. This is a
much larger limitation than coarse resolution alone, and it caps how much the
weather features can be asked to do.

Regenerate: `python scripts/01_profile_data.py` → `reports/phase1_data_audit.md`

---

## Phase 2 — the regional hypothesis was wrong

The project plan expected "south/west AC-driven summer peaks vs north more
winter-sensitive." The data says something different and more interesting.

### Peak season is the monsoon, not summer, for three of five regions

Mean load by IMD season, normalised within each series:

| series | Winter | Summer | **Monsoon** | Post-monsoon |
|---|---|---|---|---|
| northern | 0.904 | 0.915 | **1.207** | 0.893 |
| north_eastern | 0.916 | 0.920 | **1.144** | 0.990 |
| eastern | 0.876 | 1.015 | **1.119** | 0.945 |
| southern | 1.009 | **1.101** | 0.956 | 0.902 |
| western | 1.035 | **1.047** | 0.936 | 0.990 |

Northern peaks in the monsoon at 1.21× its own mean — the strongest seasonal
concentration anywhere in the dataset — while its summer/winter ratio is 1.012,
essentially flat. It is not winter-sensitive; it is *monsoon*-sensitive. A
plausible reading is kharif irrigation pumping plus humidity-driven cooling
across the northern plains, compounded by June (hottest month in the north)
falling inside the IMD monsoon bucket. The dataset cannot confirm the mechanism,
only the pattern.

This is a genuinely India-specific structure with no analogue in the PJM or
Walmart single-series datasets these projects usually benchmark against.

### Western India is weather-insensitive

Western is the only series with a **negative** load–temperature correlation
(r = −0.109), the **flattest profile** (load factor 0.690, highest of any
series), and the weakest annual seasonality (F_s = 0.269 against 0.764 for
north-eastern). It behaves like an industrial base load — the Maharashtra and
Gujarat manufacturing belt — where activity, not weather, sets demand.

### Seasonality strength, quantified

Wang–Smith–Hyndman F_s (share of variance the component explains):

| series | daily | weekly | annual | trend |
|---|---|---|---|---|
| national | 0.939 | 0.506 | 0.371 | 0.976 |
| northern | 0.866 | 0.297 | 0.743 | 0.962 |
| western | 0.911 | 0.355 | 0.269 | 0.973 |
| eastern | 0.792 | 0.194 | 0.645 | 0.953 |
| southern | 0.945 | **0.584** | 0.682 | 0.975 |
| north_eastern | 0.926 | 0.251 | 0.764 | 0.921 |

The daily cycle dominates everywhere. **Weekly seasonality is much weaker than
the multi-seasonal framing assumes, and it is regional rather than universal.**

ACF at lag 168 is 0.87–0.92 and near-identical across all six series, which is
why the weekly period looks essential everywhere. Partial autocorrelation at the
same lag discriminates where ACF cannot: it collapses to −0.01…−0.08, and the
ordering is the informative part. National (−0.078) and southern (−0.066) stay
furthest from zero and are exactly the two series with the highest weekly
variance share (F_s 0.51 and 0.58); eastern (−0.014) and north-eastern (−0.011)
have essentially nothing left once intermediate lags are conditioned on.

The two measures are independent and rank the six series in almost the same
order — 4 of 6 ranks identical, the rest an adjacent swap. So the weekly cycle is
real in the south and the national aggregate and close to illusory in the east
and north-east. A triple-seasonal specification applied uniformly across regions
would be right for two of them, which is why the classical branch uses dynamic
harmonic regression with tunable per-period harmonic counts rather than a fixed
seasonal SARIMA.

### Two structural facts every model has to survive

- **COVID.** April 2020 national load fell to **75.5%** of April 2019; the worst
  week (2020-04-05) hit 76.8% of the 2019 mean. Handled with an explicit
  lockdown indicator plus a linear recovery ramp rather than left to the
  seasonal terms.
- **Growth.** Annual mean national load rose **+10.1% (2021), +8.1% (2022),
  +7.1% (2023)**. Any model without a trend term, or any tree model asked to
  extrapolate past its training range, is structurally biased low.

Regenerate: `python scripts/02_eda.py` → `reports/phase2_eda.md`, figures 01–07

---

## Phase 3 — leak safety

Every feature at time *t* is computable strictly before *t*. Calendar and
holiday fields are exempt (known arbitrarily far ahead); the monthly temperature
regressor is treated as a known covariate, with the caveat above.

The invariant is **tested numerically, not asserted**. `tests/test_leakage.py`
rebuilds the entire design matrix after replacing every observation past a cut
point with noise, and asserts that no feature value at or before the cut moves
by more than 1e-9. That catches leakage introduced by future edits, including in
code paths nobody thought to re-review.

Feature families: calendar (with `is_sunday`/`is_saturday` split, since the
Indian working week treats Saturday as a working day), cyclical sin/cos, Indian
national holidays via `holidays.India` (20 distinct festivals; Diwali widened to
a ±2-day window), COVID terms, temperature with CDD/HDD at a 24 °C base,
horizon-filtered lags, and rolling statistics computed on a *shifted* series.

---

## Phase 4/5 — protocol

**Horizon means constant lead time.** Over each 720-hour evaluation block, a
forecast for every hour is issued exactly *h* hours before that hour occurs.
Horizon 24 is "the day-ahead forecast", scored 720 times per fold — not "step 24
of one monthly path", which would rest on a single observation and conflate lead
time with error accumulation.

Models are therefore **direct**, not recursive: for lead *h*, every feature is
restricted to information at or before *t − h*, and `y[t]` is predicted in one
shot. Recursive one-step feedback was rejected because its error compounding is
a property of the strategy, not the model, and would turn the horizon comparison
into a comparison of recursion depth.

**Folds step every six months, not every year.** Annual cutoffs put all five
evaluation blocks in January — which would have measured winter performance
exclusively, fatal for a project whose headline finding is a monsoon-driven
regional difference. Nine folds alternate winter and monsoon test blocks while
training history expands from 1.0 to 5.0 years.

Classical models are fixed-origin and are scored on **cumulative** horizon
buckets, reported in a separate table. The protocols are not interchangeable and
the bias direction is stated where the numbers appear.

---

## Phase 4/5 — results

### What "ten models" means here

Counting every fitted model across the three branches gives ten, plus three naive baselines:

| Branch | Models | Where scored |
|---|---|---|
| Classical | SARIMA (daily), harmonic regression with ARIMA errors ("Fourier-ARIMA"), Prophet | `phase4_sarima_daily.csv`, `phase4_classical_hourly.csv` (fixed-origin protocol) |
| Linear | linear, ridge, lasso | `phase5_results_ml.csv` |
| Gradient boosting | LightGBM, XGBoost | `phase5_results_ml.csv` |
| Recurrent | GRU, LSTM | `phase4_deep_learning.csv` |
| Naive baselines (not counted in the ten) | `naive_24h`, `naive_weekly`, `naive_weekly_drift` | `phase5_results_ml.csv` |

The **1,824 scored cells** are the model × series × fold × horizon combinations of the expanding-origin protocol: 1,728 from the linear, boosting and naive models plus 96 from the two recurrent models. The classical models are scored separately and are not part of that count. The "ten models" in the common-fold comparison table below are the seven fitted models of the last three branches plus the three naive baselines.

### No branch wins everywhere

Mean MAPE (%) on fold6 + fold9, the folds every model ran, so all models face
identical problems:

| model | h=1 | h=24 | h=168 | h=720 |
|---|---|---|---|---|
| linear | **0.898** | 2.869 | 4.941 | 6.716 |
| ridge | 0.904 | 2.870 | 4.932 | 6.871 |
| lasso | 0.911 | **2.826** | 4.770 | 6.721 |
| lightgbm | 1.102 | 3.100 | 4.840 | 6.774 |
| xgboost | 1.108 | 3.136 | 4.845 | **6.655** |
| gru | 2.011 | 2.886 | 4.604 | 7.694 |
| lstm | 2.152 | 2.962 | **4.531** | 7.530 |
| naive_24h | 3.248 | 3.248 | 4.766 | 9.812 |
| naive_weekly | 4.766 | 4.766 | 4.766 | 10.351 |

Linear models take the short leads, sequence models the week-ahead, gradient
boosting the month-ahead. **The plan expected gradient boosting to dominate
given the richer feature set; it wins only at h=720.**

Read two caveats with it. Plain OLS heads the h=1 column only because both
common folds carry 3.5+ years of data — on one year it collapses to 50% MAPE at
h=24 and 153% at h=720, so ridge is the linear model to deploy. And the h=168
win is narrow: LSTM's 4.53% against 4.77% for a daily naive says more about how
little *anything* adds at week-ahead lead than about architecture.

### The winner changes by region — and twice it is a baseline

| series | h=1 | h=24 | h=168 | h=720 |
|---|---|---|---|---|
| national | linear (0.50%) | xgboost (1.82%) | linear (2.60%) | linear (3.08%) |
| northern | linear (1.11%) | ridge (3.75%) | xgboost (5.95%) | lasso (8.25%) |
| western | linear (0.53%) | xgboost (1.94%) | **naive_weekly_drift (4.04%)** | linear (6.94%) |
| eastern | ridge (0.91%) | lstm (2.10%) | gru (2.87%) | lstm (3.42%) |
| southern | linear (0.86%) | lightgbm (2.37%) | xgboost (4.09%) | xgboost (4.98%) |
| north_eastern | linear (1.49%) | lasso (3.85%) | **naive_weekly_drift (5.62%)** | xgboost (8.20%) |

The plan asked whether the winning model changes across regions. It does, and in
two cells nothing fitted beats a seasonal-naive lookup — western and
north-eastern at week-ahead lead. Northern is hardest everywhere (8.25% at
h=720 against eastern's 3.42%), consistent with its monsoon-dominated,
weakly-weekly structure.

### On MASE above 1

Every model exceeds MASE 1.0 at h=720. That does **not** mean none has skill.
MASE normalises by the *in-sample* one-week-naive MAE, a far easier reference
than forecasting a month out. Against a naive at the *same* horizon the fitted
models are clearly ahead — XGBoost 6.66% versus 9.81% for the daily naive, and
even the weakest fitted branch (GRU, 7.69%) beats it. MASE > 1 at long leads
measures horizon difficulty, not absence of skill.

### Classical: autocorrelation is worth a factor of seven

Prophet assumes independent residuals. Hourly load has ACF(1) ≈ 0.98. Harmonic
regression with ARIMA errors uses that; Prophet does not. It wins at step 1 in
**all six series**, by 3.4× to 15× depending on region (median 9.6×) — and the
two models carry the same seasonal structure and the same holiday calendar, so
the residual assumption is the only material difference between them:

| series | harmonic-ARIMA | Prophet |
|---|---|---|
| national | 0.50% | 7.15% |
| northern | 0.84% | 12.93% |
| western | 0.47% | 5.46% |
| southern | 0.79% | 4.52% |
| eastern | 1.39% | 10.33% |
| north_eastern | 3.04% | 10.23% |

Prophet's 90% prediction intervals achieve **65.8% empirical coverage** — badly
miscalibrated, worst for northern (48.0%), which also has the widest bands.
Same root cause: iid residuals cannot price autocorrelated error.

### Deep learning: the architecture choice isn't one

GRU beats LSTM in 6/12, 7/12, 5/12 and 6/12 head-to-heads across the four
horizons. On this data the LSTM-vs-GRU decision is a coin flip; the *inputs*
(per-window normalisation, calendar covariates at the target hour) mattered far
more — switching from global to per-window scaling roughly halved error at every
horizon.

Regenerate: `python scripts/05_train_eval.py && python scripts/05b_baselines.py
&& python scripts/06_classical.py && python scripts/07_deep_learning.py &&
python scripts/08_report.py` → `reports/phase5_results.md`, figures 08–12

---

## Limitations

1. **Temperature is monthly and 44% imputed.** It can express the annual cycle;
   it cannot explain a heatwave. Fixing this needs daily/hourly data from IMD or
   Open-Meteo.
2. **~189 hours of upstream-patched regional load** are treated as observed.
3. **Deep learning is scoped to 2 of 9 folds** (fold6 monsoon / 3.5y, fold9
   winter / 5.0y) across all six series; the full sweep is 108 fits ≈ 9 CPU-hours
   and the ML branch already characterises the history-length trend.
4. **Prophet and harmonic regression run on 4 of 9 folds** at 85–140s per fit.
5. **TBATS was not run.** Estimating a trigonometric state-space model over 40k+
   hourly points with three seasonal periods runs to hours per fit. Dynamic
   harmonic regression — Fourier terms with ARIMA errors — is the tractable
   member of the same family and is included instead.
6. **Tree models cannot extrapolate the trend.** `t_index` and `year` let them
   separate regimes inside the training window but not beyond it.

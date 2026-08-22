"""Generate notebooks/01_intake_and_seasonality.ipynb.

The notebook is generated rather than hand-edited so it cannot drift from the
package: every cell imports from `eload` instead of restating logic, and
regenerating after a change to `ingest.py` or `eda.py` keeps the narrative and
the code in step.

Structure follows the reference retail-forecasting repo: phase-numbered
sections, integrity assertions that must pass before any modelling, and an
explicit seasonality test rather than an assumed period.

Run:  python scripts/make_eda_notebook.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_intake_and_seasonality.ipynb"

cells: list[dict] = []


def _next_id(kind: str) -> str:
    """Stable, readable cell ids so regenerating produces a clean diff.

    nbformat 4.5+ requires an id per cell; deriving it from position keeps the
    generated file byte-stable across runs, which a random uuid would not.
    """
    return f"{kind}-{len(cells):03d}"


def md(text: str) -> None:
    cells.append({
        "cell_type": "markdown",
        "id": _next_id("md"),
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    })


def code(text: str) -> None:
    cells.append({
        "cell_type": "code",
        "id": _next_id("code"),
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    })


# --------------------------------------------------------------------------- #
md("""
# Hourly Load Forecasting for India — Intake & Seasonality

**Phase 0–2:** data intake, integrity auditing, and the seasonality evidence
that the modelling phases are built on.

This notebook is the front half of the study: it establishes *what the data is*
before any model is fitted. Three of its findings changed how the rest of the
project was built, and two of them contradict assumptions the project plan
started from.

Every computation imports from the `eload` package rather than restating it, so
this notebook and the pipeline scripts cannot disagree. Regenerate it with
`python scripts/make_eda_notebook.py`.

| Notebook | Branch |
|---|---|
| **01_intake_and_seasonality** (this one) | Phase 0–2: intake, integrity, seasonality |
| 02_regression_ml | Phase 4B: linear, ridge, lasso, LightGBM, XGBoost |
| 03_rnn_lstm | Phase 4C: multi-horizon GRU / LSTM |
| 04_classical | Phase 4A: SARIMA, Prophet, harmonic regression |
""")

md("""
## Phase 0 — Data Intake & Integrity

Load both source workbooks and establish the shape of the problem before
touching a single value.
""")

code("""
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")

from eload import config as cfg
from eload import eda, ingest

%matplotlib inline
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": .25,
                     "axes.spines.top": False, "axes.spines.right": False})

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)

# Report the project root by name only. Printing the absolute path would bake a
# local directory layout into a committed notebook.
print(f"eload loaded | project root: {cfg.ROOT.name}/")
print(f"raw workbooks present: {cfg.RAW_LOAD_XLSX.exists()} / {cfg.RAW_TEMP_XLSX.exists()}")
""")

code("""
raw = ingest.load_raw_load()
print(f"The dataset consists of {raw.shape[1]} series & {raw.shape[0]:,} hourly samples.")
print(f"Span: {raw.index.min()}  ->  {raw.index.max()}")
raw.head()
""")

md("""
### Index integrity

Before anything else: is the hourly grid actually complete? India runs a single
timezone and observes no daylight saving, so unlike a US dataset there is no
ambiguous or repeated local hour to reconcile — but that is a claim to verify,
not assume. `audit_index` checks duplicates and gaps independently, because a
series can have both and still show the expected row count.
""")

code("""
audit = ingest.audit_index(raw)
print(audit.summary())

assert audit.n_duplicate_stamps == 0, "duplicate timestamps present"
assert audit.n_missing_hours == 0, "gaps in the hourly grid"
assert audit.is_monotonic, "index is not sorted"
assert not audit.has_dst_artifacts, "DST-like artifacts found in a no-DST country"
print("\\nPASS: complete hourly grid, 46,728 rows, zero gaps, zero duplicates.")
""")

md("""
### A clean index is not the same as clean data

A spotless grid across five and a third years is unusual enough to be
suspicious rather than reassuring. Real telemetry has gaps; a feed with none has
probably already been repaired upstream.

The test for that is **flat runs** — stretches where demand holds at exactly the
same value. Hourly load never holds constant to two decimal places for hours at
a time, so any run of three or more is an artefact.
""")

code("""
values = ingest.audit_values(raw, flat_run_threshold=3)
values.to_frame()[["n_nan", "n_nonpositive", "longest_flat_run",
                   "n_flat_runs_ge_thresh"]]
""")

code("""
# Where are they, and what values do they sit on?
for col in cfg.REGIONS:
    v = raw[col].to_numpy()
    edges = np.concatenate([[True], np.diff(v) != 0, [True]])
    pos = np.flatnonzero(edges)
    runs = np.diff(pos)
    long_runs = np.flatnonzero(runs >= 3)
    if not len(long_runs):
        continue
    total = int(runs[long_runs].sum())
    print(f"{col:14s} {len(long_runs):>2d} runs, {total:>3d} hours")
    for i in long_runs[:3]:
        print(f"    {raw.index[pos[i]]}  len={runs[i]:>2d}  value={v[pos[i]]:,.2f}")
""")

md("""
Several runs land on **exactly round values** — `59369.00`, `62477.00`,
`65960.00`. A frozen meter sticks on whatever arbitrary reading it last took; a
value rounded to the whole megawatt is the signature of a human patching a gap.

About 189 hours across the regional series are affected — 0.08% of regional
cells. Small, but they are treated as observed data throughout, which is a
limitation worth carrying forward rather than forgetting.
""")

md("""
### Structural check: does the hierarchy add up?

The dataset ships a national series alongside five regional ones. If national is
the sum of the regions, then it carries no independent information — and any
model that sees a raw regional series while forecasting national is being handed
the answer.
""")

code("""
residual = raw["national"] - raw[cfg.REGIONS].sum(axis=1)
print(f"max |national - sum(regions)| : {residual.abs().max():.4f} MW")
print(f"on values averaging           : {raw['national'].mean():,.0f} MW")
print(f"relative                      : {(residual.abs() / raw['national']).max() * 100:.8f} %")

assert residual.abs().max() < 0.1, "national is not the sum of the regions"
print("\\nPASS: national is the exact sum of the five regions (float noise only).")
""")

md("""
Confirmed to floating-point noise. Two consequences:

1. The hierarchy is **coherent by construction**, so hierarchical reconciliation
   is trivially satisfied and adds nothing here.
2. Every raw load column must be dropped from the feature matrix — enforced in
   `features.build_feature_matrix` and tested in `tests/test_leakage.py`.
""")

md("""
### The leakage trap in the temperature file

The supplementary workbook holds monthly maximum temperature — and a column
called `Monthly_load`. That name deserves a second look before anyone treats it
as a weather covariate.
""")

code("""
temp = ingest.load_raw_temp()
vendor = temp.attrs["vendor_monthly_load"]

ours = raw["national"].groupby(raw.index.to_period("M")).mean()
joined = pd.concat([vendor.rename("vendor_Monthly_load"),
                    ours.rename("our_monthly_mean")], axis=1).dropna()
joined["abs_diff"] = (joined.iloc[:, 0] - joined.iloc[:, 1]).abs()

print(f"correlation with our own monthly mean of national load : "
      f"{joined.iloc[:, 0].corr(joined.iloc[:, 1]):.10f}")
print(f"max absolute difference                                : "
      f"{joined['abs_diff'].max():.6f} MW")
joined.head()
""")

md("""
**`Monthly_load` is the forecast target, aggregated to monthly means.** r =
1.0000000000, maximum absolute difference 0.000000 MW.

Any pipeline that passes it through as a feature is scoring itself against its
own answer. `ingest.load_raw_temp` drops it at read time and keeps it only as
`.attrs`, so it can be used for exactly this cross-check and nothing else.
""")

md("""
### Temperature coverage

The plan anticipated that monthly temperature would be a *coarse* regressor.
The real problem turns out to be different, and larger.
""")

code("""
load_months = raw.index.to_period("M")
covered = load_months.isin(temp.index)

print(f"temperature record : {temp.index.min()} -> {temp.index.max()} "
      f"({len(temp)} months)")
print(f"load record        : {load_months.min()} -> {load_months.max()} "
      f"({load_months.nunique()} months)")
print(f"months with no measured temperature : {load_months.nunique() - len(temp)}")
print(f"hourly rows needing imputation      : {(~covered).mean() * 100:.1f} %")
""")

md("""
Temperature stops at 2021-12 while load runs to 2024-04. **43.7% of hourly rows
have no measured temperature at all** — they take a calendar-month climatology,
flagged in the data by `temp_is_climatology`.

This caps what the weather channel can contribute, and it shows up later: even
at month-ahead lead, temperature features carry only ~2% of LightGBM gain.
Enriching to daily data (IMD or Open-Meteo) is the single highest-value fix to
this dataset.
""")

md("""
## Phase 1 — Cleaning & Merge

With zero gaps there is nothing to interpolate, but the cleaning path runs
anyway so the pipeline behaves identically on a future extract that *does* have
holes. `clean_load` returns the repaired frame plus a mask of every cell it
touched.
""")

code("""
clean, imputed_mask = ingest.clean_load(raw, audit)
df = ingest.attach_temperature(clean, temp)

print(f"cells reconstructed       : {int(imputed_mask.to_numpy().sum()):,}")
print(f"cells still missing       : {int(clean.isna().to_numpy().sum()):,}")
print(f"rows on climatological T  : {df['temp_is_climatology'].mean() * 100:.1f} %")
print(f"final shape               : {df.shape[0]:,} x {df.shape[1]}")
df.head(3)
""")

md("""
## Phase 2 — Seasonality

Now the evidence the modelling phases rest on. The claim to be tested is that
this series is *multi-seasonal* at 24 / 168 / 8766 hours. That claim is usually
asserted; here it gets measured, and it does not survive intact.
""")

code("""
fig, axes = plt.subplots(2, 1, figsize=(13, 7), height_ratios=[1, 1.2])

axes[0].plot(df.index, df["national"], lw=.2, color="#1f2937")
axes[0].plot(df.index, df["national"].rolling(168, center=True).mean(),
             lw=1.4, color="#f59e0b", label="168h rolling mean")
axes[0].set_title("National hourly demand, 2019-01 to 2024-04")
axes[0].set_ylabel("MW"); axes[0].legend(frameon=False)

for col in cfg.REGIONS:
    axes[1].plot(df.index, df[col].rolling(168, center=True).mean(),
                 lw=.9, color=eda.PALETTE[col], label=col)
axes[1].set_title("Regional demand (168h rolling mean)")
axes[1].set_ylabel("MW"); axes[1].legend(ncol=5, frameon=False)
plt.tight_layout(); plt.show()
""")

md("""
Two structural features jump out of the top panel, and both have to be handled
explicitly rather than left to the seasonal terms.
""")

code("""
monthly = df[cfg.SERIES].groupby(df.index.to_period("M")).mean()
ratio_2020 = (monthly[monthly.index.year == 2020].to_numpy()
              / monthly[monthly.index.year == 2019].to_numpy())
covid = pd.DataFrame(ratio_2020, columns=cfg.SERIES,
                     index=[f"2020-{m:02d}" for m in range(1, 13)])

print("COVID: 2020 monthly load as a fraction of the same month in 2019")
display(covid.loc["2020-03":"2020-07"].round(3))

annual = df["national"].groupby(df.index.year).mean()
print("\\nAnnual mean national load and year-on-year growth")
print(pd.DataFrame({"mean_MW": annual.round(0),
                    "yoy_%": (annual.pct_change() * 100).round(2)}).to_string())
""")

md("""
**COVID.** April 2020 fell to 75.5% of April 2019 — a 24% collapse, far outside
anything a seasonal component can absorb. Modelled with an explicit lockdown
indicator plus a linear recovery ramp (`features.add_covid_features`).

**Growth.** +10.1% (2021), +8.1% (2022), +7.1% (2023). Any model without a trend
term is structurally biased low, and tree models cannot extrapolate past their
training range at all. 2024 is partial (Jan–Apr) so its figure is not comparable.
""")

md("""
### Seasonality check: is the weekly period real?

The standard framing for hourly load is triple seasonality — daily, weekly,
annual. Rather than assume it, test it. ACF at lag 168 is the usual evidence
cited; partial autocorrelation at the same lag is the honest one.
""")

code("""
rows = {name: eda.acf_at_lags(df[name]) for name in cfg.SERIES}
acf_table = pd.DataFrame(rows).T
acf_table[["acf_lag1", "acf_lag24", "acf_lag168", "pacf_lag24",
           "pacf_lag168", "acf_lag8766_via_daily365"]].round(4)
""")

code("""
# ACF alone cannot tell you whether a period carries independent information.
# Set it beside PACF at the same lag and the weekly variance share from MSTL.
weekly_fs = pd.read_csv(cfg.TABLES / "phase2_seasonal_strength.csv",
                        index_col=0)["weekly"]

check = pd.DataFrame({
    "ACF(168)": acf_table["acf_lag168"],
    "PACF(168)": acf_table["pacf_lag168"],
    "weekly F_s": weekly_fs,
}).sort_values("PACF(168)")
check["|PACF| rank"] = check["PACF(168)"].abs().rank(ascending=False).astype(int)
check["F_s rank"] = check["weekly F_s"].rank(ascending=False).astype(int)
check.round(4)
""")

md("""
**This is the first reversal, and it is regional rather than universal.**

ACF at lag 168 looks commanding — 0.87–0.92, and near-identical across all six
series. On that evidence the weekly period looks essential everywhere.

Partial autocorrelation at the same lag discriminates where ACF cannot. It
collapses to between −0.01 and −0.08, and the *ordering* is the informative
part: the two series where it stays furthest from zero, national (−0.078) and
southern (−0.066), are precisely the two with the highest weekly variance share
(F_s 0.51 and 0.58). At the other end, eastern (−0.014) and north-eastern
(−0.011) have essentially nothing left once intermediate lags are conditioned
on — there the apparent weekly signal *is* lag-1 persistence propagating forward.

So the weekly cycle is real in the south and in the national aggregate, and close
to illusory in the east and north-east. A single triple-seasonal specification
applied uniformly across regions would be right for two of them.
""")

code("""
# One MSTL live to show the method; the full table comes from 02_eda.py,
# which runs all six (each decomposition is a couple of minutes).
strength, mstl, stl_annual = eda.seasonal_strength(df["national"], "national")
print(f"national — daily {strength.daily:.3f} | weekly {strength.weekly:.3f} | "
      f"annual {strength.annual:.3f} | trend {strength.trend:.3f}")

full = pd.read_csv(cfg.TABLES / "phase2_seasonal_strength.csv", index_col=0)
print("\\nWang-Smith-Hyndman F_s, all series:")
full.round(3)
""")

md("""
The daily cycle dominates everywhere (0.79–0.95). The weekly component ranges
from **0.19 in the east to 0.58 in the south** — a threefold spread, and it
ranks the series in the same order the PACF check did, which is the corroboration
that matters: two independent measures agreeing that weekly structure is a
southern and national phenomenon, not a property of Indian load in general.

Practical consequence: a triple-seasonal model buys less here than the framing
predicts, which is why the classical branch uses dynamic harmonic regression
(where harmonic counts per period are tunable) rather than a fixed seasonal
SARIMA.
""")

md("""
### Regional comparison

The project plan expected "south/west AC-driven summer peaks vs north more
winter-sensitive." This is where that gets tested.
""")

code("""
profile = eda.seasonal_profile(df)
print("Mean load by IMD season, normalised within each series:")
display(profile.round(3))

print("\\nSummer/Winter ratio (>1 cooling-driven, <1 heating/industrial):")
print(eda.summer_winter_ratio(df).round(4).to_string())
""")

md("""
**This is the second reversal, and the bigger one.**

Northern peaks in the **monsoon** at 1.21× its own mean — the strongest seasonal
concentration anywhere in the dataset — while its summer-to-winter ratio is
1.012, essentially flat. It is not winter-sensitive. Three of five regions
(northern, north-eastern, eastern) peak in the monsoon, not summer.

Only southern and western peak in summer, and western barely (1.047).
""")

code("""
fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
for ax, col in zip(axes.ravel(), cfg.SERIES):
    prof = eda.diurnal_profile(df, col)
    for season in eda.SEASON_ORDER:
        if season in prof.columns:
            ax.plot(prof.index, prof[season], lw=1.4, label=season)
    ax.axhline(1.0, color="grey", lw=.7, ls=":")
    ax.set_title(col); ax.set_xlabel("hour"); ax.set_xticks([0, 6, 12, 18, 23])
axes[0, 0].set_ylabel("load / series mean")
axes[1, 0].set_ylabel("load / series mean")
axes[0, 0].legend(frameon=False, fontsize=8)
plt.suptitle("Diurnal shape by IMD season, normalised within series")
plt.tight_layout(); plt.show()
""")

md("""
The *shape* of northern's monsoon load is the tell. It is not a daytime cooling
bulge: it sits at 1.27 of the series mean at midnight and 1.30 at 23:00 —
elevated **overnight**. That is the profile of agricultural pumping on rural
feeders, not air conditioning.

Compare north-eastern, which spikes to 1.44 at 19:00 — a residential
lighting-driven system, matching its 6.3 peak-to-base ratio. And southern, the
one region with a clean midday summer peak (1.22 at 10:00–12:00): commercial
air conditioning, exactly what the plan predicted — for one region out of five.

The dataset establishes these patterns; it cannot confirm the mechanisms.
""")

code("""
peaks = eda.peak_statistics(df)
peaks[["mean_mw", "peak_mw", "load_factor", "peak_to_base", "cv"]].round(3)
""")

md("""
Load factor separates the regions cleanly. **Western is flattest** (0.690) and
**north-eastern peakiest** (0.560, peak-to-base 6.3). A flat profile is an
industrial signature; a peaky one is residential.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

ldc = eda.load_duration_curve(df["national"])
axes[0].plot(ldc["pct_time"], ldc["load"], lw=1.6, color="#1f2937")
axes[0].fill_between(ldc["pct_time"], ldc["load"], alpha=.12, color="#1f2937")
axes[0].set_title("National load duration curve")
axes[0].set_xlabel("% of hours load is exceeded"); axes[0].set_ylabel("MW")

for col in cfg.REGIONS:
    c = eda.load_duration_curve(df[col])
    axes[1].plot(c["pct_time"], c["load"] / df[col].max(), lw=1.3,
                 color=eda.PALETTE[col], label=col)
axes[1].set_title("Regional LDCs, normalised by each region's peak")
axes[1].set_xlabel("% of hours load is exceeded"); axes[1].set_ylabel("load / peak")
axes[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
""")

md("""
### Temperature response

Only the 36 months with measured temperature can speak here — the climatology
rows would manufacture a correlation with the annual cycle rather than reveal one.
""")

code("""
measured = df.loc[~df["temp_is_climatology"].astype(bool)]
m = measured.groupby(measured.index.to_period("M")).agg(
    {**{c: "mean" for c in cfg.SERIES}, "max_temp": "first"})

corr = pd.Series({c: m[c].corr(m["max_temp"]) for c in cfg.SERIES})
print(f"Pearson r, monthly mean load vs monthly max temperature "
      f"({len(m)} measured months):")
print(corr.sort_values(ascending=False).round(4).to_string())
""")

md("""
**Western India has a negative load–temperature correlation** (r = −0.109) —
the only series that does. Combined with the flattest profile and the weakest
annual seasonality, it reads as industrial base load where activity, not
weather, sets demand.

Eastern is the most temperature-sensitive (0.594). Southern, despite having the
clearest summer peak, sits at only 0.115 — a reminder that a monthly-resolution
regressor cannot resolve what a daily one would.
""")

md("""
## What this changes for the modelling phases

| Finding | Consequence |
|---|---|
| National = exact sum of regions | Every raw load column dropped from features; enforced by test |
| `Monthly_load` = target aggregate | Dropped at ingestion, never reaches the feature builder |
| 43.7% of temperature imputed | Weather channel near-inert; ~2% of LightGBM gain at h=720 |
| Weekly F_s only 0.19–0.58 | Harmonic regression with tunable per-period harmonics over fixed SARIMA |
| Monsoon-peaking regions | CV folds must cross seasons — see below |
| COVID collapse + 7–10% growth | Explicit lockdown indicator, recovery ramp, and trend term |

The seasonal finding has one consequence worth stating on its own. Expanding-origin
cutoffs at yearly intervals would place **every evaluation block in January** —
measuring winter performance exclusively, in a study whose headline finding lives
in the monsoon. `config.CV_CUTOFFS` therefore steps every six months, alternating
winter and monsoon test blocks. Comparing the two: monsoon-block errors run
**2–3× the winter ones** at month-ahead lead. The January-only design would have
been optimistic by that factor.

Next: `02_regression_ml.ipynb` for the gradient-boosting and linear branches.
""")

# --------------------------------------------------------------------------- #
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")

n_md = sum(c["cell_type"] == "markdown" for c in cells)
n_code = sum(c["cell_type"] == "code" for c in cells)
print(f"wrote {OUT.relative_to(ROOT)}  ({len(cells)} cells: {n_md} markdown, {n_code} code)")

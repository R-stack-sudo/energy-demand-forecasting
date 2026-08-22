"""Phase 2 - EDA: quantify the seasonality before any model is fitted.

Run:  python scripts/02_eda.py

Writes reports/figures/*.png, reports/tables/phase2_*.csv and
reports/phase2_eda.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg
from eload import eda


def main() -> None:
    cfg.ensure_dirs()
    df = pd.read_parquet(cfg.DATA_INTERIM / "load_clean.parquet")
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text)
        lines.append(text)

    say("# Phase 2 - Exploratory Data Analysis")
    say()
    say(f"Series: {', '.join(cfg.SERIES)}  |  {len(df):,} hourly observations, "
        f"{df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}")
    say()

    # --- figures ----------------------------------------------------------- #
    say("## Figures")
    say()
    eda.plot_raw_series(df, cfg.FIGURES / "fig01_raw_series.png")
    say("- `fig01_raw_series.png` - national series and regional rolling means")

    eda.plot_regional_profiles(df, cfg.FIGURES / "fig04_diurnal_by_season.png")
    say("- `fig04_diurnal_by_season.png` - diurnal shape per region per IMD season")

    eda.plot_load_duration(df, cfg.FIGURES / "fig05_load_duration.png")
    say("- `fig05_load_duration.png` - load duration curves")

    eda.plot_weekly_heatmap(df, cfg.FIGURES / "fig06_weekly_heatmap.png")
    say("- `fig06_weekly_heatmap.png` - hour x weekday intensity")

    eda.plot_temperature_response(df, cfg.FIGURES / "fig07_temperature_response.png")
    say("- `fig07_temperature_response.png` - load vs temperature, measured months only")
    say()

    # --- seasonal strength -------------------------------------------------- #
    say("## Seasonal strength (Wang-Smith-Hyndman F_s)")
    say()
    say("Share of variance each component explains; >0.6 means the component "
        "dominates. This is the numeric evidence for the multi-seasonality claim.")
    say()

    rows = []
    for name in cfg.SERIES:
        strength, mstl, stl_annual = eda.seasonal_strength(df[name], name)
        rows.append(vars(strength))
        eda.plot_mstl(mstl, stl_annual, name, cfg.FIGURES / f"fig02_mstl_{name}.png")
        eda.plot_acf_pacf(df[name], name, cfg.FIGURES / f"fig03_acf_{name}.png")
        print(f"  decomposed {name}")

    strength_df = pd.DataFrame(rows).set_index("series")
    strength_df.to_csv(cfg.TABLES / "phase2_seasonal_strength.csv")
    say("```")
    say(strength_df.round(4).to_string())
    say("```")
    say()

    # --- autocorrelation ---------------------------------------------------- #
    say("## Autocorrelation at the candidate seasonal periods")
    say()
    acf_rows = {name: eda.acf_at_lags(df[name]) for name in cfg.SERIES}
    acf_df = pd.DataFrame(acf_rows).T
    acf_df.to_csv(cfg.TABLES / "phase2_acf_lags.csv")
    say("```")
    say(acf_df.round(4).to_string())
    say("```")
    say()

    # --- regional character -------------------------------------------------- #
    say("## Regional comparison")
    say()
    prof = eda.seasonal_profile(df)
    prof.to_csv(cfg.TABLES / "phase2_seasonal_profile.csv")
    say("Mean load by IMD season, normalised by each series own mean:")
    say()
    say("```")
    say(prof.round(4).to_string())
    say("```")
    say()

    ratio = eda.summer_winter_ratio(df)
    say("Summer/Winter ratio (>1 = cooling-driven, <1 = heating/industrial-driven):")
    say()
    say("```")
    say(ratio.round(4).to_string())
    say("```")
    say()

    peaks = eda.peak_statistics(df)
    peaks.to_csv(cfg.TABLES / "phase2_peak_statistics.csv")
    say("Peak and shape statistics:")
    say()
    say("```")
    say(peaks.round(4).to_string())
    say("```")
    say()

    # --- temperature correlation -------------------------------------------- #
    measured = df.loc[~df["temp_is_climatology"]]
    monthly = measured.groupby(measured.index.to_period("M")).agg(
        {**{c: "mean" for c in cfg.SERIES}, "max_temp": "first"}
    )
    corr = pd.Series({c: monthly[c].corr(monthly["max_temp"]) for c in cfg.SERIES})
    corr.sort_values(ascending=False).to_csv(cfg.TABLES / "phase2_temp_correlation.csv")
    say("## Temperature sensitivity")
    say()
    say(f"Pearson r between monthly mean load and monthly max temperature, "
        f"computed on the {len(monthly)} months with measured temperature:")
    say()
    say("```")
    say(corr.sort_values(ascending=False).round(4).to_string())
    say("```")
    say()

    (cfg.REPORTS / "phase2_eda.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nwrote reports/phase2_eda.md")


if __name__ == "__main__":
    main()

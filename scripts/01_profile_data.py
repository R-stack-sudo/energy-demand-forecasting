"""Phase 1 - profile the raw workbooks, audit integrity, emit the clean series.

Run:  python scripts/01_profile_data.py

Writes
    data/interim/load_clean.parquet     gap-free hourly load + temperature
    data/interim/imputed_mask.parquet   which cells were reconstructed
    reports/tables/phase1_*.csv         audit tables
    reports/phase1_data_audit.md        the human-readable record
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eload import config as cfg
from eload import ingest


def main() -> None:
    cfg.ensure_dirs()
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text)
        lines.append(text)

    say("# Phase 1 - Data Audit")
    say()

    # --- raw load ---------------------------------------------------------- #
    raw = ingest.load_raw_load()
    say("## Source: hourlyLoadDataIndia.xlsx")
    say()
    say(f"- shape: {raw.shape[0]:,} rows x {raw.shape[1]} series")
    say(f"- series: {', '.join(raw.columns)}")
    say()

    idx_audit = ingest.audit_index(raw)
    say("### Index integrity")
    say()
    say("```")
    say(idx_audit.summary())
    say("```")
    say()

    if idx_audit.missing_gaps:
        gaps = pd.DataFrame(idx_audit.missing_gaps)
        gaps.to_csv(cfg.TABLES / "phase1_gaps.csv", index=False)
        say(f"{len(gaps)} gap(s) logged to reports/tables/phase1_gaps.csv:")
        say()
        say("```")
        say(gaps.head(25).to_string(index=False))
        say("```")
    else:
        say("No missing hours: the index is a complete hourly grid over its span.")
    say()

    if idx_audit.duplicate_stamps:
        say(f"Duplicate timestamps ({idx_audit.n_duplicate_stamps}):")
        say("```")
        for t in idx_audit.duplicate_stamps[:25]:
            say(str(t))
        say("```")
        say()

    # --- values ------------------------------------------------------------ #
    val_audit = ingest.audit_values(raw)
    vframe = val_audit.to_frame()
    vframe.to_csv(cfg.TABLES / "phase1_value_audit.csv")
    say("### Value integrity")
    say()
    say("```")
    say(vframe.to_string())
    say("```")
    say()

    # --- coherence: do the regions sum to the national total? -------------- #
    regional_sum = raw[cfg.REGIONS].sum(axis=1)
    residual = raw["national"] - regional_sum
    rel = (residual / raw["national"]).abs()
    say("### Regional coherence (national vs sum of regions)")
    say()
    say("```")
    say(f"mean abs residual   : {residual.abs().mean():,.2f} MW")
    say(f"max  abs residual   : {residual.abs().max():,.2f} MW")
    say(f"mean rel discrepancy: {rel.mean() * 100:.4f} %")
    say(f"max  rel discrepancy: {rel.max() * 100:.4f} %")
    say("```")
    say()

    # --- cleaning ---------------------------------------------------------- #
    clean, imputed_mask = ingest.clean_load(raw, idx_audit)
    n_imputed = int(imputed_mask.to_numpy().sum())
    still_nan = int(clean.isna().to_numpy().sum())
    say("### Cleaning")
    say()
    say(f"- cells reconstructed: {n_imputed:,}")
    say(f"- cells still missing after both fill passes: {still_nan:,}")
    say(f"- clean shape: {clean.shape[0]:,} x {clean.shape[1]}")
    say()

    # --- temperature ------------------------------------------------------- #
    temp = ingest.load_raw_temp()
    say("## Source: monthly_temp.xlsx")
    say()
    say(f"- {len(temp)} monthly observations, {temp.index.min()} -> {temp.index.max()}")
    say(f"- max_temp range: {temp['max_temp'].min():.2f} - {temp['max_temp'].max():.2f} degC")
    say()

    load_months = clean.index.to_period("M")
    covered = load_months.isin(temp.index)
    say("### Coverage against the load series")
    say()
    say(f"- load spans {load_months.min()} -> {load_months.max()} "
        f"({load_months.nunique()} months)")
    say(f"- temperature covers {len(temp)} of those months "
        f"({covered.mean() * 100:.1f}% of hourly rows)")
    say(f"- **{load_months.nunique() - len(temp)} months have no measured temperature**")
    say()

    # Cross-check the vendor aggregate against our own monthly mean. If these
    # line up, Monthly_load is confirmed as a function of the target and is
    # correctly excluded from the feature set.
    vendor = temp.attrs["vendor_monthly_load"]
    ours = clean["national"].groupby(load_months).mean()
    joined = pd.concat([vendor.rename("vendor"), ours.rename("ours")], axis=1).dropna()
    joined["abs_diff"] = (joined["vendor"] - joined["ours"]).abs()
    say("### Leakage check on `Monthly_load`")
    say()
    say(f"- max abs difference vs our own monthly mean of national load: "
        f"{joined['abs_diff'].max():.6f} MW")
    say(f"- correlation: {joined['vendor'].corr(joined['ours']):.10f}")
    say()
    say("`Monthly_load` is the monthly mean of the target. It is dropped at "
        "ingestion and never reaches the feature builder.")
    say()

    enriched = ingest.attach_temperature(clean, temp)
    clim_share = enriched["temp_is_climatology"].mean()
    say(f"After climatology backfill, {clim_share * 100:.1f}% of hourly rows carry "
        "an imputed (climatological) temperature rather than a measured one.")
    say()

    # --- persist ----------------------------------------------------------- #
    enriched.to_parquet(cfg.DATA_INTERIM / "load_clean.parquet")
    imputed_mask.to_parquet(cfg.DATA_INTERIM / "imputed_mask.parquet")
    say("### Outputs")
    say()
    say("- `data/interim/load_clean.parquet`")
    say("- `data/interim/imputed_mask.parquet`")

    (cfg.REPORTS / "phase1_data_audit.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

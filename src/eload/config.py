"""Central paths, column maps and experiment constants.

Everything that a script might otherwise hard-code lives here so the Phase 1-5
pipeline stays reproducible from a clean checkout.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
MODELS = ROOT / "models"

RAW_LOAD_XLSX = DATA_RAW / "hourlyLoadDataIndia.xlsx"
RAW_TEMP_XLSX = DATA_RAW / "monthly_temp.xlsx"

# Source column -> tidy name. The upstream file misspells "Northern"; keep the
# typo confined to this map so nothing downstream has to know about it.
LOAD_COLUMNS: dict[str, str] = {
    "National Hourly Demand": "national",
    "Northen Region Hourly Demand": "northern",
    "Western Region Hourly Demand": "western",
    "Eastern Region Hourly Demand": "eastern",
    "Southern Region Hourly Demand": "southern",
    "North-Eastern Region Hourly Demand": "north_eastern",
}

SERIES = list(LOAD_COLUMNS.values())
REGIONS = [s for s in SERIES if s != "national"]

# India runs a single timezone and observes no DST, so the raw stamps are naive
# IST and stay that way. Recorded here because the *absence* of a DST fold is a
# real property of the data, not an oversight.
TIMEZONE = "Asia/Kolkata"
FREQ = "h"

HOLIDAY_COUNTRY = "IN"

# --- Phase 5 experiment grid -------------------------------------------------

# Expanding-origin cutoffs. Train is everything before the cutoff; the 720h
# block starting at the cutoff is the evaluation window.
#
# Cutoffs step every six months rather than every year, and that choice is
# load-bearing. Annual cutoffs would place all five evaluation blocks in
# January, so the whole study would measure winter performance only - fatal
# here, because the regional differences this project exists to characterise
# live in the monsoon and summer. Alternating January and July cutoffs buys
# both an expanding history and a seasonally balanced test set.
CV_CUTOFFS = [
    "2020-01-01",  # 1.0 year of history   | winter block
    "2020-07-01",  # 1.5 years             | monsoon block (COVID recovery)
    "2021-01-01",  # 2.0 years             | winter
    "2021-07-01",  # 2.5 years             | monsoon
    "2022-01-01",  # 3.0 years             | winter
    "2022-07-01",  # 3.5 years             | monsoon
    "2023-01-01",  # 4.0 years             | winter
    "2023-07-01",  # 4.5 years             | monsoon
    "2024-01-01",  # 5.0 years             | winter
]

HORIZONS = [1, 24, 168, 720]
EVAL_BLOCK_HOURS = max(HORIZONS)

# Lookback for the sequence models: one full week, so a GRU/LSTM can in
# principle learn the weekday/weekend contrast without help from the features.
SEQ_LOOKBACK = 168

RANDOM_SEED = 42


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes into."""
    for d in (DATA_INTERIM, DATA_PROCESSED, FIGURES, TABLES, MODELS):
        d.mkdir(parents=True, exist_ok=True)

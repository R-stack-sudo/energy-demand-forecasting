#!/usr/bin/env bash
# Full pipeline, phases 1-5. Expects the venv python on PATH as `python`.
set -euo pipefail

python scripts/01_profile_data.py
python scripts/02_eda.py
python scripts/make_eda_notebook.py
python -m pytest tests/ -q
python scripts/05_train_eval.py
python scripts/05b_baselines.py
python scripts/06_classical.py
python scripts/07_deep_learning.py
python scripts/08_report.py
python scripts/make_model_notebooks.py

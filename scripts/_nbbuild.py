"""Shared notebook-assembly helpers.

The notebooks in `notebooks/` are generated, not hand-edited, so that they
cannot drift from the `eload` package: each cell imports from the package
rather than restating its logic, and regenerating after a change to
`features.py` or `dl.py` keeps narrative and code in step.

That is the one deliberate departure from the reference repo this project
follows, where feature engineering is re-implemented inside each of three
notebooks and the three have visibly diverged.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"

BRANCH_TABLE = """
| Notebook | Branch |
|---|---|
| 01_intake_and_seasonality | Phase 0-2: intake, integrity, seasonality |
| 02_regression_ml | Phase 3 + 4B: leak-safe features, linear and gradient boosting |
| 03_rnn_lstm | Phase 4C: multi-horizon GRU / LSTM |
| 04_classical | Phase 4A: SARIMA, Prophet, dynamic harmonic regression |
"""

# Every notebook opens with the same path bootstrap and display settings.
PREAMBLE = """
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")

%matplotlib inline
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": .25,
                     "axes.spines.top": False, "axes.spines.right": False})

pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 40)
"""


class NotebookBuilder:
    """Accumulates cells and writes a valid nbformat 4.5 notebook."""

    def __init__(self, filename: str):
        self.filename = filename
        self.cells: list[dict] = []

    def _next_id(self, kind: str) -> str:
        """Position-derived ids keep the generated file byte-stable across runs,
        which a random uuid would not."""
        return f"{kind}-{len(self.cells):03d}"

    def md(self, text: str) -> "NotebookBuilder":
        self.cells.append({
            "cell_type": "markdown",
            "id": self._next_id("md"),
            "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True),
        })
        return self

    def code(self, text: str) -> "NotebookBuilder":
        self.cells.append({
            "cell_type": "code",
            "id": self._next_id("code"),
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True),
        })
        return self

    def write(self) -> Path:
        notebook = {
            "cells": self.cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python",
                               "name": "python3"},
                "language_info": {"name": "python", "version": "3.12"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        NOTEBOOKS.mkdir(parents=True, exist_ok=True)
        out = NOTEBOOKS / self.filename
        out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")

        n_md = sum(c["cell_type"] == "markdown" for c in self.cells)
        n_code = len(self.cells) - n_md
        print(f"wrote {out.relative_to(ROOT)}  "
              f"({len(self.cells)} cells: {n_md} markdown, {n_code} code)")
        return out

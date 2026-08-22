"""Phase 4 - the three modelling branches behind one interface.

Every forecaster exposes ``fit(X, y)`` / ``predict(X)`` so the evaluation loop
does not care which branch it is scoring. Preprocessing that must be learned
(imputation statistics, scaling) lives inside each forecaster and is fit on the
training split only, which keeps the leak guarantee from `features.py` intact
through the modelling layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as cfg


class Forecaster:
    """Minimal contract shared by every branch."""

    name: str = "base"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Forecaster":
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def importances(self) -> pd.Series | None:
        return None


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
class SeasonalNaive(Forecaster):
    """Predict y[t] from y[t - k*season], k the smallest integer with k*season >= h.

    This is the benchmark a load forecast has to beat to be worth deploying.
    Reaching back a whole number of weeks (or days) keeps the lookup aligned to
    the same hour and weekday, and choosing k by the horizon keeps it causal:
    at lead time 720 the weekly naive quotes five weeks back, not one.
    """

    def __init__(self, series: pd.Series, horizon: int, season: int = 168):
        self.series = series
        self.horizon = horizon
        self.season = season
        k = int(np.ceil(horizon / season))
        self.effective_lag = k * season
        self.name = f"naive_{'weekly' if season == 168 else f'{season}h'}"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SeasonalNaive":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        src = X.index - pd.Timedelta(hours=self.effective_lag)
        return self.series.reindex(src).to_numpy()


class DriftedSeasonalNaive(SeasonalNaive):
    """Seasonal naive plus the level shift observed over the training window.

    Demand here grows 7-10% a year, so a plain seasonal naive is biased low by
    construction at long lead times. Correcting by the trailing year-on-year
    drift costs nothing and makes the baseline honest rather than a straw man.
    """

    def __init__(self, series: pd.Series, horizon: int, season: int = 168):
        super().__init__(series, horizon, season)
        # The parent sets self.name, which would shadow a class attribute here
        # and silently give both baselines the same label in the results table.
        self.name = "naive_weekly_drift"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DriftedSeasonalNaive":
        recent = y.iloc[-self.season * 4:]
        prior = y.iloc[-self.season * 8:-self.season * 4]
        self.drift = float(recent.mean() - prior.mean()) if len(prior) else 0.0
        # Scale the correction to the actual reach-back distance.
        self.drift *= self.effective_lag / (self.season * 4)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return super().predict(X) + getattr(self, "drift", 0.0)


# --------------------------------------------------------------------------- #
# Linear branch
# --------------------------------------------------------------------------- #
class LinearForecaster(Forecaster):
    """Ridge / Lasso / OLS behind median imputation and standardisation.

    The imputer matters more than it looks: the 8766-hour lag is undefined for
    the first year of any training window, and the linear models cannot consume
    NaN. Median statistics are learned from the training split only.
    """

    def __init__(self, kind: str = "ridge", alpha: float = 1.0):
        self.kind = kind
        self.alpha = alpha
        self.name = kind
        estimator = {
            "ridge": Ridge(alpha=alpha, random_state=cfg.RANDOM_SEED),
            "lasso": Lasso(alpha=alpha, max_iter=5000, random_state=cfg.RANDOM_SEED),
            "linear": LinearRegression(),
        }[kind]
        self.pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", estimator),
        ])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearForecaster":
        self.columns_ = list(X.columns)
        self.pipe.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(X[self.columns_].to_numpy(dtype=float))

    def importances(self) -> pd.Series | None:
        coefs = getattr(self.pipe.named_steps["model"], "coef_", None)
        if coefs is None:
            return None
        return pd.Series(np.abs(coefs), index=self.columns_).sort_values(ascending=False)


# --------------------------------------------------------------------------- #
# Gradient boosting branch
# --------------------------------------------------------------------------- #
@dataclass
class GBMParams:
    n_estimators: int = 600
    learning_rate: float = 0.05
    num_leaves: int = 64
    max_depth: int = -1
    min_child_samples: int = 20
    subsample: float = 0.9
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)


class LightGBMForecaster(Forecaster):
    """LightGBM with native NaN handling.

    ``objective`` is exposed so the same class covers the point forecast and the
    quantile fits used for prediction intervals.
    """

    def __init__(self, params: GBMParams | None = None, objective: str = "regression",
                 alpha: float | None = None, name: str | None = None):
        import lightgbm as lgb

        p = params or GBMParams()
        kwargs: dict[str, Any] = dict(
            objective=objective,
            n_estimators=p.n_estimators,
            learning_rate=p.learning_rate,
            num_leaves=p.num_leaves,
            max_depth=p.max_depth,
            min_child_samples=p.min_child_samples,
            subsample=p.subsample,
            subsample_freq=1,
            colsample_bytree=p.colsample_bytree,
            reg_lambda=p.reg_lambda,
            random_state=cfg.RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
            **p.extra,
        )
        if alpha is not None:
            kwargs["alpha"] = alpha
        self.model = lgb.LGBMRegressor(**kwargs)
        self.name = name or ("lightgbm" if objective == "regression" else f"lgbm_{objective}")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMForecaster":
        self.columns_ = list(X.columns)
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.columns_])

    def importances(self) -> pd.Series | None:
        return pd.Series(
            self.model.feature_importances_, index=self.columns_
        ).sort_values(ascending=False)


class XGBoostForecaster(Forecaster):
    name = "xgboost"

    def __init__(self, params: GBMParams | None = None):
        import xgboost as xgb

        p = params or GBMParams()
        self.model = xgb.XGBRegressor(
            n_estimators=p.n_estimators,
            learning_rate=p.learning_rate,
            max_depth=8 if p.max_depth < 0 else p.max_depth,
            min_child_weight=p.min_child_samples,
            subsample=p.subsample,
            colsample_bytree=p.colsample_bytree,
            reg_lambda=p.reg_lambda,
            random_state=cfg.RANDOM_SEED,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostForecaster":
        self.columns_ = list(X.columns)
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.columns_])

    def importances(self) -> pd.Series | None:
        return pd.Series(
            self.model.feature_importances_, index=self.columns_
        ).sort_values(ascending=False)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_model_zoo(series: pd.Series, horizon: int) -> list[Forecaster]:
    """The models scored at every (series, fold, horizon) cell.

    Ridge and Lasso use a large alpha because the design matrix is strongly
    collinear - lag_24, lag_25 and roll_mean_24 carry much the same information -
    and an under-regularised fit on 60 correlated columns produces unstable
    coefficients that swing between folds.
    """
    return [
        SeasonalNaive(series, horizon, season=168),
        SeasonalNaive(series, horizon, season=24),
        DriftedSeasonalNaive(series, horizon, season=168),
        LinearForecaster("linear"),
        LinearForecaster("ridge", alpha=10.0),
        LinearForecaster("lasso", alpha=1.0),
        LightGBMForecaster(),
        XGBoostForecaster(),
    ]

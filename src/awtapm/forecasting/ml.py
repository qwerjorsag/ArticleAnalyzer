from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from awtapm.forecasting.base import BaseForecaster, ForecastingError, ModelSpec
from awtapm.forecasting.frequency import FrequencyInfo


def _resolve_lags(series: pd.Series, frequency: FrequencyInfo, requested_lags: int | None = None) -> int:
    base_lags = requested_lags or max(frequency.seasonal_period or 12, 12)
    max_supported = max(5, min(base_lags, len(series) // 3))
    if len(series) <= max_supported + 4:
        raise ForecastingError("Not enough observations to build lagged ML features.")
    return max_supported


def _build_lag_matrix(values: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    x_rows = []
    y_rows = []
    for index in range(lags, len(values)):
        x_rows.append(values[index - lags:index])
        y_rows.append(values[index])
    return np.asarray(x_rows, dtype=float), np.asarray(y_rows, dtype=float)


@dataclass(slots=True)
class LagRegressorForecaster(BaseForecaster):
    estimator: object
    name: str
    scaled: bool = True
    lags: int | None = None

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "LagRegressorForecaster":
        self.frequency = frequency
        self.resolved_lags = _resolve_lags(series, frequency, self.lags)
        values = series.to_numpy(dtype=float)
        x_train, y_train = _build_lag_matrix(values, self.resolved_lags)
        if len(x_train) < 8:
            raise ForecastingError("Not enough lagged rows for ML forecasting.")
        estimator = clone(self.estimator)
        if self.scaled:
            self.model = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        else:
            self.model = estimator
        self.model.fit(x_train, y_train)
        self.history = values.tolist()
        self.train_rmse = float(np.sqrt(mean_squared_error(y_train, self.model.predict(x_train))))
        return self

    def predict(self, horizon: int) -> list[float]:
        history = self.history[:]
        forecasts: list[float] = []
        for _ in range(horizon):
            window = np.asarray(history[-self.resolved_lags:], dtype=float).reshape(1, -1)
            next_value = float(self.model.predict(window)[0])
            history.append(next_value)
            forecasts.append(next_value)
        return forecasts


def build_ml_model_specs(random_state: int = 42) -> list[ModelSpec]:
    from awtapm.forecasting.model_scripts import load_model_specs

    return load_model_specs("ml", random_state=random_state)

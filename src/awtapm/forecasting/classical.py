from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.api import ExponentialSmoothing, Holt, SimpleExpSmoothing
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents

from awtapm.forecasting.base import BaseForecaster, ForecastingError, ModelSpec
from awtapm.forecasting.frequency import FrequencyInfo


def _seasonal_period(series: pd.Series, frequency: FrequencyInfo, minimum_cycles: int = 2) -> int | None:
    if frequency.seasonal_period is None:
        return None
    if len(series) < frequency.seasonal_period * minimum_cycles:
        return None
    return frequency.seasonal_period


def _to_list(values: pd.Series | np.ndarray | list[float]) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=float)]


class NaiveForecaster(BaseForecaster):
    name = "naive_last"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "NaiveForecaster":
        self.last_value = float(series.iloc[-1])
        return self

    def predict(self, horizon: int) -> list[float]:
        return [self.last_value] * horizon


@dataclass(slots=True)
class MovingAverageForecaster(BaseForecaster):
    window: int = 3
    name = "moving_average"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "MovingAverageForecaster":
        window = min(self.window, len(series))
        self.average = float(series.iloc[-window:].mean())
        return self

    def predict(self, horizon: int) -> list[float]:
        return [self.average] * horizon


class DriftForecaster(BaseForecaster):
    name = "drift"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "DriftForecaster":
        if len(series) < 2:
            raise ForecastingError("Drift forecaster needs at least two observations.")
        self.last_value = float(series.iloc[-1])
        self.drift = float((series.iloc[-1] - series.iloc[0]) / (len(series) - 1))
        return self

    def predict(self, horizon: int) -> list[float]:
        return [self.last_value + self.drift * step for step in range(1, horizon + 1)]


class SimpleExponentialSmoothingForecaster(BaseForecaster):
    name = "simple_exponential_smoothing"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "SimpleExponentialSmoothingForecaster":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = SimpleExpSmoothing(series).fit(optimized=True)
        return self

    def predict(self, horizon: int) -> list[float]:
        return _to_list(self.model.forecast(horizon))


class HoltForecaster(BaseForecaster):
    name = "holt"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "HoltForecaster":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = Holt(series, initialization_method="estimated").fit(optimized=True)
        return self

    def predict(self, horizon: int) -> list[float]:
        return _to_list(self.model.forecast(horizon))


@dataclass(slots=True)
class HoltWintersForecaster(BaseForecaster):
    seasonal: str = "add"
    trend: str = "add"
    name = "holt_winters"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "HoltWintersForecaster":
        seasonal_period = _seasonal_period(series, frequency)
        if seasonal_period is None:
            raise ForecastingError("Holt-Winters requires a detected seasonal period and enough history.")
        if self.seasonal == "mul" and float(series.min()) <= 0:
            raise ForecastingError("Multiplicative Holt-Winters requires positive values only.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = ExponentialSmoothing(
                series,
                trend=self.trend,
                seasonal=self.seasonal,
                seasonal_periods=seasonal_period,
                initialization_method="estimated",
            ).fit(optimized=True)
        return self

    def predict(self, horizon: int) -> list[float]:
        return _to_list(self.model.forecast(horizon))


class AutoRegForecaster(BaseForecaster):
    name = "autoregression"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "AutoRegForecaster":
        lags = min(max(frequency.seasonal_period or 6, 3), max(3, len(series) // 3))
        if lags >= len(series):
            raise ForecastingError("AutoReg does not have enough observations for the requested lag order.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = AutoReg(series, lags=lags, old_names=False).fit()
        self.train_size = len(series)
        return self

    def predict(self, horizon: int) -> list[float]:
        return _to_list(self.model.predict(start=self.train_size, end=self.train_size + horizon - 1))


class ThetaForecaster(BaseForecaster):
    name = "theta"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "ThetaForecaster":
        seasonal_period = _seasonal_period(series, frequency, minimum_cycles=1)
        period = seasonal_period if seasonal_period and seasonal_period <= len(series) // 2 else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = ThetaModel(series, period=period or 1, deseasonalize=period is not None).fit()
        return self

    def predict(self, horizon: int) -> list[float]:
        return _to_list(self.model.forecast(horizon))


class BestArimaForecaster(BaseForecaster):
    name = "best_arima"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "BestArimaForecaster":
        candidates = ((1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1), (2, 1, 2))
        best_aic = None
        best_model = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order in candidates:
                try:
                    fitted = ARIMA(series, order=order, enforce_stationarity=False, enforce_invertibility=False).fit()
                except Exception:
                    continue
                if best_model is None or fitted.aic < best_aic:
                    best_aic = fitted.aic
                    best_model = fitted
        if best_model is None:
            raise ForecastingError("ARIMA grid search failed for all candidate orders.")
        self.model = best_model
        return self

    def predict(self, horizon: int) -> list[float]:
        return _to_list(self.model.forecast(horizon))


class BestSarimaForecaster(BaseForecaster):
    name = "best_sarima"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "BestSarimaForecaster":
        seasonal_period = _seasonal_period(series, frequency)
        if seasonal_period is None:
            raise ForecastingError("SARIMA requires a seasonal period and enough history.")
        orders = ((1, 1, 0), (1, 1, 1))
        seasonal_orders = (
            (0, 1, 1, seasonal_period),
            (1, 1, 0, seasonal_period),
        )
        best_aic = None
        best_model = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order in orders:
                for seasonal_order in seasonal_orders:
                    try:
                        fitted = SARIMAX(
                            series,
                            order=order,
                            seasonal_order=seasonal_order,
                            enforce_stationarity=False,
                            enforce_invertibility=False,
                            simple_differencing=True,
                        ).fit(disp=False, maxiter=50)
                    except Exception:
                        continue
                    if best_model is None or fitted.aic < best_aic:
                        best_aic = fitted.aic
                        best_model = fitted
        if best_model is None:
            raise ForecastingError("SARIMA grid search failed for all candidate orders.")
        self.model = best_model
        return self

    def predict(self, horizon: int) -> list[float]:
        return _to_list(self.model.forecast(horizon))


class UnobservedComponentsForecaster(BaseForecaster):
    name = "unobserved_components"

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "UnobservedComponentsForecaster":
        seasonal_period = _seasonal_period(series, frequency, minimum_cycles=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = UnobservedComponents(
                endog=series,
                level="local linear trend",
                seasonal=seasonal_period,
            ).fit(disp=False)
        return self

    def predict(self, horizon: int) -> list[float]:
        return _to_list(self.model.forecast(horizon))


def build_classical_model_specs() -> list[ModelSpec]:
    from awtapm.forecasting.model_scripts import load_model_specs

    return load_model_specs("classical")

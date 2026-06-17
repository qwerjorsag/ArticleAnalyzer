from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from awtapm.forecasting.frequency import FrequencyInfo


class ForecastingError(RuntimeError):
    """Raised when a forecasting model cannot fit or predict on a series."""


class BaseForecaster(ABC):
    name = "base"

    @abstractmethod
    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "BaseForecaster":
        raise NotImplementedError

    @abstractmethod
    def predict(self, horizon: int) -> list[float]:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    factory: Callable[[], BaseForecaster]
    is_slow: bool = False

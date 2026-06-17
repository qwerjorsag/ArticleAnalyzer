from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pandas.tseries.frequencies import to_offset


@dataclass(frozen=True, slots=True)
class FrequencyInfo:
    alias: str
    label: str
    periods_per_year: int
    seasonal_period: int | None
    offset: str


def infer_frequency_info(index: pd.DatetimeIndex) -> FrequencyInfo:
    if len(index) < 3:
        return FrequencyInfo(alias="M", label="monthly", periods_per_year=12, seasonal_period=12, offset="MS")

    alias = pd.infer_freq(index)
    if alias is None:
        alias = _infer_alias_from_delta(index)
    normalized = alias.upper()

    if normalized.startswith(("B", "D")):
        return FrequencyInfo(alias=normalized, label="daily", periods_per_year=365, seasonal_period=7, offset="D")
    if normalized.startswith("W"):
        return FrequencyInfo(alias=normalized, label="weekly", periods_per_year=52, seasonal_period=52, offset="W")
    if normalized.startswith(("M", "ME", "MS")):
        return FrequencyInfo(alias=normalized, label="monthly", periods_per_year=12, seasonal_period=12, offset="MS")
    if normalized.startswith(("Q", "QE", "QS")):
        return FrequencyInfo(alias=normalized, label="quarterly", periods_per_year=4, seasonal_period=4, offset="QS")
    if normalized.startswith(("A", "Y", "YE", "YS")):
        return FrequencyInfo(alias=normalized, label="yearly", periods_per_year=1, seasonal_period=None, offset="YS")

    return FrequencyInfo(alias=normalized, label="monthly", periods_per_year=12, seasonal_period=12, offset="MS")


def one_year_horizon(frequency: FrequencyInfo) -> int:
    return frequency.periods_per_year


def default_rolling_step(frequency: FrequencyInfo) -> int:
    if frequency.label == "daily":
        return 30
    if frequency.label == "weekly":
        return 4
    return 1


def build_future_index(index: pd.DatetimeIndex, periods: int, frequency: FrequencyInfo) -> pd.DatetimeIndex:
    offset = to_offset(frequency.offset)
    start = index[-1] + offset
    return pd.date_range(start=start, periods=periods, freq=offset)


def _infer_alias_from_delta(index: pd.DatetimeIndex) -> str:
    deltas = index.to_series().diff().dropna().dt.total_seconds() / 86400.0
    median_days = float(deltas.median())
    if median_days <= 2:
        return "D"
    if median_days <= 8:
        return "W"
    if median_days <= 35:
        return "MS"
    if median_days <= 100:
        return "QS"
    return "YS"

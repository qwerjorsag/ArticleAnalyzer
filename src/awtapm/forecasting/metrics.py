from __future__ import annotations

import math

import numpy as np

EPSILON = 1e-8


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return math.sqrt(float(np.mean(np.square(actual - predicted))))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = np.abs(actual) > EPSILON
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100.0)


def smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    mask = denominator > EPSILON
    if not np.any(mask):
        return float("nan")
    return float(np.mean(2.0 * np.abs(actual[mask] - predicted[mask]) / denominator[mask]) * 100.0)


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual).sum()
    if denominator <= EPSILON:
        return float("nan")
    return float(np.abs(actual - predicted).sum() / denominator * 100.0)


def mase(actual: np.ndarray, predicted: np.ndarray, train_values: np.ndarray) -> float:
    if len(train_values) < 2:
        return float("nan")
    naive_errors = np.abs(np.diff(train_values))
    denominator = naive_errors.mean()
    if denominator <= EPSILON:
        return float("nan")
    return float(np.abs(actual - predicted).mean() / denominator)


def median_absolute_error(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.median(np.abs(actual - predicted)))


def directional_accuracy(actual: np.ndarray, predicted: np.ndarray, previous_values: np.ndarray) -> float:
    if len(actual) == 0:
        return float("nan")
    actual_direction = np.sign(actual - previous_values)
    predicted_direction = np.sign(predicted - previous_values)
    return float(np.mean(actual_direction == predicted_direction) * 100.0)


def compute_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    train_values: np.ndarray,
    previous_values: np.ndarray,
) -> dict[str, float]:
    return {
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
        "smape": smape(actual, predicted),
        "wape": wape(actual, predicted),
        "mase": mase(actual, predicted, train_values),
        "median_absolute_error": median_absolute_error(actual, predicted),
        "directional_accuracy": directional_accuracy(actual, predicted, previous_values),
    }

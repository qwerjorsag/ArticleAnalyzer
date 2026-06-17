from __future__ import annotations

import unittest

import numpy as np

from awtapm.forecasting.metrics import compute_metrics


class MetricTests(unittest.TestCase):
    def test_metrics_return_expected_keys(self) -> None:
        actual = np.array([10.0, 11.0, 12.0])
        predicted = np.array([10.0, 10.5, 12.5])
        train = np.array([7.0, 8.0, 9.0, 10.0])
        previous = np.array([10.0, 10.0, 11.0])
        metrics = compute_metrics(actual=actual, predicted=predicted, train_values=train, previous_values=previous)
        self.assertIn("rmse", metrics)
        self.assertIn("smape", metrics)
        self.assertNotIn("mae", metrics)
        self.assertNotIn("mse", metrics)
        self.assertNotIn("mean_error", metrics)


if __name__ == "__main__":
    unittest.main()

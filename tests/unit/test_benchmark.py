from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from awtapm.forecasting.benchmark import BenchmarkRunner
from awtapm.forecasting.classical import build_classical_model_specs
from awtapm.forecasting.frequency import infer_frequency_info


class BenchmarkRunnerTests(unittest.TestCase):
    def test_runner_defaults_to_two_year_test_and_two_year_validation(self) -> None:
        index = pd.date_range("2018-01-01", periods=96, freq="MS")
        values = 50 + np.linspace(0, 10, len(index)) + np.sin(np.arange(len(index)) / 2.0)
        series = pd.Series(values, index=index, name="synthetic_monthly")

        runner = BenchmarkRunner(model_specs=build_classical_model_specs()[:4], primary_metric="smape")
        result = runner.run(
            series_id="synthetic_monthly",
            series=series,
            frequency=infer_frequency_info(series.index),
            rolling_step=1,
        )

        self.assertEqual(result.horizon, 24)
        self.assertEqual(result.validation_horizon, 24)
        self.assertEqual(result.validation_size, 24)
        self.assertEqual(result.test_size, 24)

    def test_runner_produces_whole_year_and_periodic_results(self) -> None:
        index = pd.date_range("2018-01-01", periods=60, freq="MS")
        values = 50 + np.linspace(0, 10, len(index)) + np.sin(np.arange(len(index)) / 2.0)
        series = pd.Series(values, index=index, name="synthetic_monthly")

        runner = BenchmarkRunner(model_specs=build_classical_model_specs()[:4], primary_metric="smape")
        result = runner.run(
            series_id="synthetic_monthly",
            series=series,
            frequency=infer_frequency_info(series.index),
            horizon=12,
            rolling_step=1,
        )

        self.assertEqual(result.series_id, "synthetic_monthly")
        self.assertEqual(result.horizon, 12)
        self.assertEqual(result.validation_horizon, 24)
        self.assertGreater(result.train_size, 0)
        self.assertEqual(result.validation_size, 24)
        self.assertEqual(result.test_size, 12)
        self.assertTrue(any(item.status == "ok" for item in result.validation_direct_results))
        self.assertTrue(any(item.status == "ok" for item in result.validation_rolling_results))
        self.assertTrue(any(item.status == "ok" for item in result.direct_results))
        self.assertTrue(any(item.status == "ok" for item in result.rolling_results))
        self.assertGreaterEqual(len(result.future_forecasts), 1)


if __name__ == "__main__":
    unittest.main()

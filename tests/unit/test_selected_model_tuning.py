from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from awtapm.forecasting.frequency import infer_frequency_info
from awtapm.forecasting.selected_model_tuning import (
    SelectedModelTrialRecord,
    SelectedModelTuningConfig,
    build_selected_model_tuning_candidates,
    save_selected_model_tuning_results,
    tune_selected_models,
)


class SelectedModelTuningTests(unittest.TestCase):
    def test_build_selected_model_tuning_candidates_returns_requested_count(self) -> None:
        candidates = build_selected_model_tuning_candidates(
            model_name="elastic_net_lags",
            seasonal_period=12,
            max_configs=5,
        )

        self.assertEqual(len(candidates), 5)
        self.assertTrue(all(candidate.model_name == "elastic_net_lags" for candidate in candidates))
        self.assertGreater(len({(candidate.lags, candidate.alpha, candidate.l1_ratio) for candidate in candidates}), 1)

    def test_tune_selected_models_returns_records_for_lasso(self) -> None:
        index = pd.date_range("2016-01-01", periods=96, freq="MS")
        values = 80 + np.linspace(0, 12, len(index)) + np.sin(np.arange(len(index)) / 3.0)
        series = pd.Series(values, index=index, name="synthetic_monthly")

        records = tune_selected_models(
            series=series,
            frequency=infer_frequency_info(series.index),
            tuning_config=SelectedModelTuningConfig(tuning_patience=2, tuning_min_improvement=1e-5),
            max_configs_per_model=3,
            model_names=["lasso_lags"],
        )

        self.assertGreaterEqual(len(records), 1)
        self.assertTrue(all(record.model_name == "lasso_lags" for record in records))
        self.assertEqual(records[0].status, "ok")

    def test_save_selected_model_tuning_results_writes_all_and_top_files(self) -> None:
        records = [
            SelectedModelTrialRecord(
                model_name="lasso_lags",
                trial_number=index,
                status="ok",
                primary_metric_name="smape",
                primary_metric_value=float(index),
                smape=float(index),
                rmse=float(index),
                mape=float(index),
                mase=float(index),
                wape=float(index),
                median_absolute_error=float(index),
                directional_accuracy=100.0 - index,
                fit_seconds=0.2 * index,
                predict_seconds=0.05 * index,
                lags=12,
                alpha=0.01,
                l1_ratio=None,
                arima_order="",
                seasonal_order="",
                maxiter=None,
                stop_reason="no_tuning_improvement" if index == 4 else "",
                notes="",
            )
            for index in range(1, 5)
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = save_selected_model_tuning_results(records=records, output_dir=Path(temp_dir), top_n=3)

            all_frame = pd.read_csv(paths["all_trials_csv"])
            self.assertEqual(len(all_frame), 4)

            top_payload = json.loads(paths["top_trials_json"].read_text(encoding="utf-8"))
            self.assertEqual(len(top_payload), 3)

            summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
            self.assertEqual(summary["trial_count"], 4)
            self.assertEqual(summary["stop_triggered_trial_count"], 1)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from awtapm.forecasting.deep_common import DeepModelConfig
from awtapm.forecasting.deep_tuning import DeepTrialRecord, build_deep_tuning_candidates, save_deep_tuning_results


class DeepTuningTests(unittest.TestCase):
    def test_build_deep_tuning_candidates_returns_multiple_configs(self) -> None:
        base_config = DeepModelConfig(hidden_size=16, num_layers=2, dense_units=8, epochs=4, batch_size=8)

        candidates = build_deep_tuning_candidates(base_config=base_config, max_configs=6)

        self.assertEqual(len(candidates), 6)
        self.assertTrue(all(candidate.epochs >= 2 for candidate in candidates))
        signatures = {
            (
                candidate.hidden_size,
                candidate.num_layers,
                candidate.dense_units,
                candidate.dropout,
                candidate.learning_rate,
                candidate.epochs,
            )
            for candidate in candidates
        }
        self.assertGreater(len(signatures), 1)

    def test_save_deep_tuning_results_writes_all_and_top_files(self) -> None:
        records = [
            DeepTrialRecord(
                model_name="lstm",
                trial_number=index,
                primary_metric_name="smape",
                primary_metric_value=float(index),
                smape=float(index),
                rmse=float(index),
                mape=float(index),
                mase=float(index),
                wape=float(index),
                median_absolute_error=float(index),
                directional_accuracy=100.0 - index,
                fit_seconds=0.1 * index,
                best_validation_loss=0.01 * index,
                epochs_trained=10,
                hidden_size=16,
                num_layers=2,
                dense_units=8,
                dropout=0.1,
                epochs=20,
                batch_size=8,
                learning_rate=0.001,
                patience=3,
                validation_fraction=0.2,
                gradient_clip_norm=1.0,
                lags=12,
                weight_decay=1e-4,
                early_stopped=(index % 2 == 0),
                stop_reason="no_validation_improvement" if index % 2 == 0 else "completed_max_epochs",
            )
            for index in range(1, 7)
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = save_deep_tuning_results(records=records, output_dir=Path(temp_dir), top_n=5)

            top_payload = json.loads(paths["top_trials_json"].read_text(encoding="utf-8"))
            self.assertEqual(len(top_payload), 5)

            frame = pd.read_csv(paths["all_trials_csv"])
            self.assertEqual(len(frame), 6)

            summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
            self.assertEqual(summary["trial_count"], 6)
            self.assertEqual(summary["models"], ["lstm"])


if __name__ == "__main__":
    unittest.main()

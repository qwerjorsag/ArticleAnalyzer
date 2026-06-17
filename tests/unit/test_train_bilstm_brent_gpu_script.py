from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "onlyOne" / "onlyOne" / "train_bilstm_brent_gpu.py"
SPEC = importlib.util.spec_from_file_location("train_bilstm_brent_gpu", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class TrainBiLSTMBrentGpuScriptTests(unittest.TestCase):
    def test_build_default_sweep_configs_honors_limit(self) -> None:
        configs = MODULE.build_default_sweep_configs(max_configs=5)

        self.assertEqual(len(configs), 5)
        self.assertTrue(all(config.window in {12, 24, 36} for config in configs))
        self.assertGreater(len({(config.window, config.hidden_size, config.batch_size) for config in configs}), 1)

    def test_build_lag_matrix_shapes(self) -> None:
        x_values, y_values = MODULE.build_lag_matrix(values=MODULE.np.arange(10, dtype=MODULE.np.float32), window=4)

        self.assertEqual(x_values.shape, (6, 4))
        self.assertEqual(y_values.shape, (6,))

    def test_save_outputs_removes_stale_whole_year_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            for stale_name in (
                "test_whole_year_predictions.csv",
                "future_whole_year_predictions.csv",
                "test_whole_year_plot.png",
            ):
                (output_dir / stale_name).write_text("stale", encoding="utf-8")

            trial = MODULE.TrialResult(
                trial_number=1,
                periodic_year_smape=1.0,
                periodic_year_rmse=2.0,
                periodic_year_mase=3.0,
                validation_score=1.0,
                periodic_fit_seconds=0.5,
                device="cpu",
                epochs_trained=4,
                early_stopped=True,
                config={"window": 12, "hidden_size": 32},
            )
            evaluation = MODULE.FinalEvaluation(
                mode="periodic_year",
                metrics={"smape": 1.0, "rmse": 2.0, "mase": 3.0},
                fit_seconds=0.1,
                predict_seconds=0.2,
                predictions=[10.0, 11.0],
                actual=[9.5, 10.5],
                forecast_index=["2025-01-01T00:00:00", "2025-02-01T00:00:00"],
            )

            class DummyRecord:
                series_id = "BRENT"
                title = "Brent"
                slug = "brent"
                source_path = Path("series.csv")
                series = MODULE.pd.Series(
                    [70.0, 71.0, 72.0, 73.0, 74.0, 75.0],
                    index=MODULE.pd.date_range("2024-01-01", periods=6, freq="MS"),
                    name="BRENT",
                )

            class DummySplit:
                train = MODULE.pd.Series(
                    [70.0, 71.0],
                    index=MODULE.pd.date_range("2024-01-01", periods=2, freq="MS"),
                    name="BRENT",
                )
                validation = MODULE.pd.Series(
                    [72.0, 73.0],
                    index=MODULE.pd.date_range("2024-03-01", periods=2, freq="MS"),
                    name="BRENT",
                )
                test = MODULE.pd.Series(
                    [74.0, 75.0],
                    index=MODULE.pd.date_range("2024-05-01", periods=2, freq="MS"),
                    name="BRENT",
                )

            MODULE.save_outputs(
                output_dir=output_dir,
                record=DummyRecord(),
                split=DummySplit(),
                trial_results=[trial],
                best_trial=trial,
                periodic_eval=evaluation,
                future_periodic={"forecast_index": ["2025-03-01T00:00:00"], "predictions": [12.0]},
                device="cpu",
                horizon=24,
                validation_horizon=24,
                rolling_step=1,
            )

            for stale_name in (
                "test_whole_year_predictions.csv",
                "future_whole_year_predictions.csv",
                "test_whole_year_plot.png",
            ):
                self.assertFalse((output_dir / stale_name).exists(), msg=f"{stale_name} should be removed")

            summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertNotIn("test_whole_year", summary)
            self.assertNotIn("future_whole_year", summary)
            self.assertIn("test_periodic_year", summary)
            self.assertIn("future_periodic_year", summary)
            self.assertTrue((output_dir / "full_history_periodic_year_plot.png").exists())


if __name__ == "__main__":
    unittest.main()

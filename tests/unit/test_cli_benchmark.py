from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from awtapm.cli.run_benchmark import (
    _build_average_ranking_frame,
    _default_run_name,
    _find_record_by_id_or_slug,
    _select_model_specs_for_record,
    parse_args,
)
from awtapm.data.loader import LoadedSeries
from awtapm.forecasting.benchmark import BenchmarkRunner, build_default_model_specs
from awtapm.forecasting.frequency import infer_frequency_info
from awtapm.forecasting.plots import export_benchmark_plots


class BenchmarkCliTests(unittest.TestCase):
    def setUp(self) -> None:
        index = pd.date_range("2018-01-01", periods=60, freq="MS")
        values = 50 + np.linspace(0, 10, len(index)) + np.sin(np.arange(len(index)) / 2.0)
        series = pd.Series(values, index=index, name="POILBREUSDM")
        frequency = infer_frequency_info(series.index)
        self.record = LoadedSeries(
            series_id="POILBREUSDM",
            title="Brent Crude Oil",
            slug="brent_crude",
            source_url="https://fred.stlouisfed.org/series/POILBREUSDM",
            source_path=Path("data/raw/time_series/fred/brent_crude/series.csv"),
            metadata_path=None,
            series=series,
            frequency=frequency,
        )

    def test_find_record_by_id_or_slug_supports_slug(self) -> None:
        loaded = {self.record.series_id: self.record}

        by_id = _find_record_by_id_or_slug(loaded, "POILBREUSDM")
        by_slug = _find_record_by_id_or_slug(loaded, "brent_crude")

        self.assertIs(by_id, self.record)
        self.assertIs(by_slug, self.record)

    def test_select_model_specs_enables_slow_only_for_matching_series(self) -> None:
        args = type(
            "Args",
            (),
            {
                "include_slow_models_all": False,
                "slow_model_for": ["brent_crude"],
                "model_name": [],
            },
        )()
        specs = build_default_model_specs(include_deep=False)

        selected = _select_model_specs_for_record(record=self.record, args=args, all_model_specs=specs)

        self.assertTrue(any(spec.is_slow for spec in selected))

        args.slow_model_for = ["copper"]
        selected = _select_model_specs_for_record(record=self.record, args=args, all_model_specs=specs)
        self.assertFalse(any(spec.is_slow for spec in selected))

    def test_select_model_specs_can_restrict_to_single_model(self) -> None:
        args = type(
            "Args",
            (),
            {
                "include_slow_models_all": True,
                "slow_model_for": [],
                "model_name": ["lstm"],
            },
        )()
        specs = build_default_model_specs(include_deep=True)

        selected = _select_model_specs_for_record(record=self.record, args=args, all_model_specs=specs)

        self.assertEqual([spec.name for spec in selected], ["lstm"])

    def test_default_model_specs_are_loaded_from_per_model_scripts(self) -> None:
        specs = build_default_model_specs(include_deep=True)
        names = [spec.name for spec in specs]

        self.assertIn("naive_last", names)
        self.assertIn("lstm", names)
        self.assertNotIn("seasonal_naive", names)
        self.assertNotIn("linear_trend", names)
        self.assertNotIn("svr_lags", names)
        self.assertNotIn("hist_gradient_boosting_lags", names)
        self.assertNotIn("knn_lags", names)

    def test_parse_args_includes_deep_by_default_and_can_disable_it(self) -> None:
        with patch("sys.argv", ["benchmark"]):
            args = parse_args()
        self.assertTrue(args.include_deep)

        with patch("sys.argv", ["benchmark", "--no-deep"]):
            args = parse_args()
        self.assertFalse(args.include_deep)

    def test_default_run_name_is_unique_and_prefixed(self) -> None:
        first = _default_run_name()
        second = _default_run_name()

        self.assertTrue(first.startswith("run_"))
        self.assertTrue(second.startswith("run_"))
        self.assertNotEqual(first, second)

    def test_export_benchmark_plots_creates_pngs(self) -> None:
        runner = BenchmarkRunner(model_specs=build_default_model_specs(include_deep=False)[:2], primary_metric="smape")
        result = runner.run(
            series_id=self.record.series_id,
            series=self.record.series,
            series_title=self.record.title,
            series_slug=self.record.slug,
            source_path=str(self.record.source_path),
            frequency=self.record.frequency,
            horizon=12,
            validation_horizon=12,
            rolling_step=1,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            info = export_benchmark_plots(result=result, full_series=self.record.series, output_dir=Path(temp_dir))

            self.assertGreater(info["plots_created"], 0)
            png_files = list(Path(temp_dir).rglob("*.png"))
            self.assertEqual(info["plots_created"], len(png_files))

    def test_build_average_ranking_frame_computes_mean_ranks(self) -> None:
        rows = [
            {
                "series_id": "A",
                "series_title": "A",
                "series_slug": "a",
                "stage_name": "test_whole_year",
                "split_name": "test",
                "mode": "whole_year",
                "model_name": "model_1",
                "status": "ok",
                "primary_metric_name": "smape",
                "primary_metric_value": 1.0,
                "composite_rank": 1.0,
                "fit_seconds": 0.1,
                "predict_seconds": 0.01,
                "notes": "",
                "rmse": 1.0,
                "mape": 1.0,
                "smape": 1.0,
                "wape": 1.0,
                "mase": 1.0,
                "median_absolute_error": 1.0,
                "directional_accuracy": 100.0,
            },
            {
                "series_id": "A",
                "series_title": "A",
                "series_slug": "a",
                "stage_name": "test_whole_year",
                "split_name": "test",
                "mode": "whole_year",
                "model_name": "model_2",
                "status": "ok",
                "primary_metric_name": "smape",
                "primary_metric_value": 2.0,
                "composite_rank": 2.0,
                "fit_seconds": 0.1,
                "predict_seconds": 0.01,
                "notes": "",
                "rmse": 2.0,
                "mape": 2.0,
                "smape": 2.0,
                "wape": 2.0,
                "mase": 2.0,
                "median_absolute_error": 2.0,
                "directional_accuracy": 50.0,
            },
            {
                "series_id": "B",
                "series_title": "B",
                "series_slug": "b",
                "stage_name": "test_whole_year",
                "split_name": "test",
                "mode": "whole_year",
                "model_name": "model_1",
                "status": "ok",
                "primary_metric_name": "smape",
                "primary_metric_value": 3.0,
                "composite_rank": 2.0,
                "fit_seconds": 0.1,
                "predict_seconds": 0.01,
                "notes": "",
                "rmse": 3.0,
                "mape": 3.0,
                "smape": 3.0,
                "wape": 3.0,
                "mase": 3.0,
                "median_absolute_error": 3.0,
                "directional_accuracy": 50.0,
            },
            {
                "series_id": "B",
                "series_title": "B",
                "series_slug": "b",
                "stage_name": "test_whole_year",
                "split_name": "test",
                "mode": "whole_year",
                "model_name": "model_2",
                "status": "ok",
                "primary_metric_name": "smape",
                "primary_metric_value": 1.0,
                "composite_rank": 1.0,
                "fit_seconds": 0.1,
                "predict_seconds": 0.01,
                "notes": "",
                "rmse": 1.0,
                "mape": 1.0,
                "smape": 1.0,
                "wape": 1.0,
                "mase": 1.0,
                "median_absolute_error": 1.0,
                "directional_accuracy": 100.0,
            },
        ]

        frame = _build_average_ranking_frame(rows=rows, primary_metric="smape")
        stage_rows = frame[(frame["scope"] == "by_stage") & (frame["stage_name"] == "test_whole_year")]

        self.assertEqual(len(stage_rows), 2)
        ranks = dict(zip(stage_rows["model_name"], stage_rows["average_primary_metric_rank"], strict=False))
        self.assertEqual(ranks["model_1"], 1.5)
        self.assertEqual(ranks["model_2"], 1.5)


if __name__ == "__main__":
    unittest.main()

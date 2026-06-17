from __future__ import annotations

import argparse
import json
from datetime import datetime
from uuid import uuid4
from pathlib import Path

import pandas as pd

from awtapm import __version__
from awtapm.common.files import sha256_file
from awtapm.common.logging import configure_logging, get_logger
from awtapm.data.loader import LoadedSeries, load_fred_csv, load_fred_directory
from awtapm.forecasting.benchmark import (
    BenchmarkRunner,
    DeepModelConfig,
    ModelProgressEvent,
    best_result_row,
    best_result_row_from_payload,
    build_default_model_specs,
    leaderboard_lines,
    load_benchmark_payload,
    save_benchmark_result,
)
from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.plots import export_benchmark_plots

DEFAULT_INPUT_DIR = Path("data/raw/time_series/fred")
DEFAULT_OUTPUT_DIR = Path("data/artifacts/benchmarks")
STATE_FILENAME = "run_state.json"
LOGGER = get_logger("awtapm.cli.run_benchmark")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark forecasting models on FRED CSV files with train/validation/test splits."
    )
    parser.set_defaults(include_deep=True)
    parser.add_argument("--series-path", help="Path to a single FRED CSV file.", default=None)
    parser.add_argument(
        "--series-dir",
        help=f"Directory with FRED CSV files. Default: {DEFAULT_INPUT_DIR}",
        default=str(DEFAULT_INPUT_DIR),
    )
    parser.add_argument(
        "--series-id",
        help="Optional filter when using --series-dir. Accepts either a FRED series id or a commodity slug.",
        default=None,
    )
    parser.add_argument("--horizon", type=int, default=None, help="Override test forecast horizon in periods. Default is two years of data.")
    parser.add_argument(
        "--validation-horizon",
        type=int,
        default=None,
        help="Override validation forecast horizon in periods. Default is two years of data.",
    )
    parser.add_argument(
        "--rolling-step",
        type=int,
        default=None,
        help="Override periodic forecast step size. Monthly defaults to 1, weekly to 4, daily to 30.",
    )
    parser.add_argument(
        "--primary-metric",
        default="smape",
        choices=["smape", "mape", "rmse", "mase", "wape"],
        help="Metric used to select the best model.",
    )
    parser.add_argument(
        "--model-name",
        action="append",
        default=[],
        help="Restrict the run to one or more specific model names. Can be used multiple times.",
    )
    deep_group = parser.add_mutually_exclusive_group()
    deep_group.add_argument(
        "--include-deep",
        dest="include_deep",
        action="store_true",
        help="Enable GPU-backed LSTM and BiLSTM models. Enabled by default.",
    )
    deep_group.add_argument(
        "--no-deep",
        dest="include_deep",
        action="store_false",
        help="Disable GPU-backed LSTM and BiLSTM models for a faster run.",
    )
    parser.add_argument(
        "--include-slow-models-all",
        action="store_true",
        help="Enable slow models like best_sarima for all series.",
    )
    parser.add_argument(
        "--slow-model-for",
        action="append",
        default=[],
        help="Enable slow models only for the given series id or commodity slug. Can be used multiple times.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Where benchmark outputs should be written. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run folder name. When omitted, a unique timestamped run folder is created automatically.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute benchmarks even when the source data and benchmark config are unchanged.",
    )
    parser.add_argument(
        "--deep-hidden-size",
        type=int,
        default=64,
        help="Hidden size for LSTM/BiLSTM layers.",
    )
    parser.add_argument(
        "--deep-num-layers",
        type=int,
        default=2,
        help="Number of stacked LSTM layers for deep models.",
    )
    parser.add_argument(
        "--deep-dense-units",
        type=int,
        default=32,
        help="Dense layer width after the recurrent block.",
    )
    parser.add_argument(
        "--deep-dropout",
        type=float,
        default=0.15,
        help="Dropout rate used inside deep models.",
    )
    parser.add_argument(
        "--deep-epochs",
        type=int,
        default=60,
        help="Maximum epochs for deep models.",
    )
    parser.add_argument(
        "--deep-batch-size",
        type=int,
        default=32,
        help="Batch size for deep model training.",
    )
    parser.add_argument(
        "--deep-learning-rate",
        type=float,
        default=5e-4,
        help="Learning rate for deep models.",
    )
    parser.add_argument(
        "--deep-patience",
        type=int,
        default=10,
        help="Early-stopping patience for deep models.",
    )
    parser.add_argument(
        "--deep-validation-fraction",
        type=float,
        default=0.2,
        help="Fraction of the fit series reserved for deep-model validation.",
    )
    parser.add_argument(
        "--deep-gradient-clip-norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm for deep models.",
    )
    parser.add_argument(
        "--deep-early-stopping-min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation-loss improvement required to reset deep-model early stopping.",
    )
    parser.add_argument(
        "--deep-tuning-patience",
        type=int,
        default=4,
        help="How many deep tuning trials can fail to improve before the sweep stops.",
    )
    parser.add_argument(
        "--deep-tuning-min-improvement",
        type=float,
        default=1e-3,
        help="Minimum metric improvement required to keep deep tuning running.",
    )
    parser.add_argument(
        "--deep-lags",
        type=int,
        default=None,
        help="Override the lag window used by deep models.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity. Default: INFO",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    series_records = _load_records(args)
    deep_config = _build_deep_config(args)
    all_model_specs = build_default_model_specs(include_deep=args.include_deep, deep_config=deep_config)
    base_output_dir = Path(args.output_dir)
    run_name = args.run_name or _default_run_name()
    run_output_dir = base_output_dir / run_name
    series_plan = []
    summary_rows: list[dict[str, object]] = []
    aggregate_rows: list[dict[str, object]] = []
    failed_series_rows: list[dict[str, object]] = []
    for record in series_records:
        model_specs = _select_model_specs_for_record(record=record, args=args, all_model_specs=all_model_specs)
        series_output_dir = run_output_dir / record.slug
        signature = _benchmark_signature(record=record, args=args, model_names=[spec.name for spec in model_specs])
        state_path = series_output_dir / STATE_FILENAME
        benchmark_json_path = series_output_dir / "benchmark.json"
        should_skip = not args.force and _can_skip(state_path=state_path, benchmark_json_path=benchmark_json_path, signature=signature)
        series_plan.append(
            {
                "record": record,
                "model_specs": model_specs,
                "signature": signature,
                "state_path": state_path,
                "benchmark_json_path": benchmark_json_path,
                "should_skip": should_skip,
            }
        )

    total_work_units = sum(len(item["model_specs"]) * 4 for item in series_plan if not item["should_skip"])
    completed_work_units = 0

    def _progress_callback(event: ModelProgressEvent) -> None:
        nonlocal completed_work_units
        completed_work_units += 1
        overall_percent = 100.0 if total_work_units == 0 else (completed_work_units / total_work_units) * 100.0
        metric_value = event.metric_value if event.metric_value is not None else float("nan")
        LOGGER.info(
            "%s | %s | %s/%s | %s | %s=%.4f | overall=%.1f%%",
            event.series_slug,
            event.stage_label,
            event.model_position,
            event.model_total,
            event.model_name,
            event.metric_name,
            metric_value,
            overall_percent,
        )

    LOGGER.info(
        "Loaded %s series from '%s'. include_deep=%s, primary_metric=%s, total_work_units=%s",
        len(series_records),
        Path(args.series_dir).resolve() if not args.series_path else Path(args.series_path).resolve(),
        args.include_deep,
        args.primary_metric,
        total_work_units,
    )
    LOGGER.info("Run output directory: '%s'.", run_output_dir.resolve())

    for series_position, item in enumerate(series_plan, start=1):
        record = item["record"]
        model_specs = item["model_specs"]
        signature = item["signature"]
        state_path = item["state_path"]
        benchmark_json_path = item["benchmark_json_path"]
        try:
            runner = BenchmarkRunner(
                model_specs=model_specs,
                primary_metric=args.primary_metric,
                logger=get_logger("awtapm.benchmark"),
            )
            LOGGER.info(
                "[%s/%s] %s (%s) models=%s slow_models=%s",
                series_position,
                len(series_plan),
                record.slug,
                record.series_id,
                len(model_specs),
                any(spec.is_slow for spec in model_specs),
            )

            if item["should_skip"]:
                LOGGER.info(
                    "[%s/%s] %s skipped because source data and benchmark config are unchanged.",
                    series_position,
                    len(series_plan),
                    record.slug,
                )
                print(f"\n=== Skipping {record.slug} ({record.series_id}) - data and config unchanged ===")
                payload = load_benchmark_payload(benchmark_json_path)
                for row in _summary_rows_from_payload(payload=payload, metric=args.primary_metric):
                    summary_rows.append(row)
                aggregate_rows.extend(_aggregate_rows_from_payload(payload=payload, metric=args.primary_metric))
                continue

            LOGGER.info(
                "[%s/%s] Running %s (%s).",
                series_position,
                len(series_plan),
                record.slug,
                record.series_id,
            )
            print(f"\n=== Benchmarking {record.slug} ({record.series_id}, {record.frequency.label}) ===")
            result = runner.run(
                series_id=record.series_id,
                series=record.series,
                series_title=record.title,
                series_slug=record.slug,
                source_path=str(record.source_path),
                frequency=record.frequency,
                horizon=args.horizon,
                validation_horizon=args.validation_horizon,
                rolling_step=args.rolling_step,
                progress_callback=_progress_callback,
            )
            saved = save_benchmark_result(result, series_output_dir)
            plot_info = export_benchmark_plots(result=result, full_series=record.series, output_dir=series_output_dir)
            _write_state_file(state_path=state_path, signature=signature, saved=saved)
            LOGGER.info(
                "[%s/%s] Finished %s (%s). Artifacts saved to '%s'. Plots created=%s.",
                series_position,
                len(series_plan),
                record.slug,
                record.series_id,
                series_output_dir.resolve(),
                plot_info["plots_created"],
            )

            print(
                f"Split sizes: train={result.train_size}, "
                f"validation={result.validation_size}, test={result.test_size}"
            )
            print("Validation whole-year leaderboard:")
            for line in leaderboard_lines(result.validation_direct_results, metric=args.primary_metric):
                print(f"  {line}")
            print("Validation periodic-year leaderboard:")
            for line in leaderboard_lines(result.validation_rolling_results, metric=args.primary_metric):
                print(f"  {line}")
            print("Test whole-year leaderboard:")
            for line in leaderboard_lines(result.direct_results, metric=args.primary_metric):
                print(f"  {line}")
            print("Test periodic-year leaderboard:")
            for line in leaderboard_lines(result.rolling_results, metric=args.primary_metric):
                print(f"  {line}")
            print("Saved artifacts:")
            for label, path in saved.items():
                print(f"  {label}: {path.resolve()}")

            for row in _summary_rows_from_result(result=result, metric=args.primary_metric):
                summary_rows.append(row)
            aggregate_rows.extend(_aggregate_rows_from_result(result=result, metric=args.primary_metric))
        except Exception as exc:
            LOGGER.exception(
                "[%s/%s] Benchmark failed for '%s' (%s). Continuing with remaining series.",
                series_position,
                len(series_records),
                record.slug,
                record.series_id,
            )
            print(f"\n=== Failed {record.slug} ({record.series_id}) - {type(exc).__name__}: {exc} ===")
            failed_series_rows.append(
                {
                    "series_id": record.series_id,
                    "series_slug": record.slug,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

    if summary_rows:
        summary_path = run_output_dir / "summary_best_models.csv"
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
        LOGGER.info("Saved benchmark summary to '%s'.", summary_path.resolve())
        print(f"\nSaved summary: {summary_path.resolve()}")
    if aggregate_rows:
        aggregate_detail_path = run_output_dir / "model_rankings_detailed.csv"
        aggregate_summary_path = run_output_dir / "model_average_rankings.csv"
        aggregate_detail_frame = pd.DataFrame(aggregate_rows)
        aggregate_detail_frame.to_csv(aggregate_detail_path, index=False)
        aggregate_summary_frame = _build_average_ranking_frame(rows=aggregate_rows, primary_metric=args.primary_metric)
        aggregate_summary_frame.to_csv(aggregate_summary_path, index=False)
        validation_rows = [row for row in aggregate_rows if str(row.get("stage_name", "")).startswith("validation")]
        validation_overall_frame = _build_average_ranking_frame(rows=validation_rows, primary_metric=args.primary_metric)
        validation_overall_path = run_output_dir / "model_validation_overall_rankings.csv"
        if not validation_overall_frame.empty and "scope" in validation_overall_frame.columns:
            validation_overall_frame = validation_overall_frame[validation_overall_frame["scope"] == "overall"].copy()
        else:
            validation_overall_frame = pd.DataFrame()
        validation_overall_frame.to_csv(validation_overall_path, index=False)
        LOGGER.info("Saved detailed model rankings to '%s'.", aggregate_detail_path.resolve())
        LOGGER.info("Saved average model rankings to '%s'.", aggregate_summary_path.resolve())
        LOGGER.info("Saved validation overall rankings to '%s'.", validation_overall_path.resolve())
        print(f"Saved detailed model rankings: {aggregate_detail_path.resolve()}")
        print(f"Saved average model rankings: {aggregate_summary_path.resolve()}")
        print(f"Saved validation overall rankings: {validation_overall_path.resolve()}")
        if not validation_overall_frame.empty:
            print("Overall validation leaderboard:")
            for position, row in enumerate(
                validation_overall_frame.sort_values(
                    by=["average_primary_metric_rank", "average_composite_rank", "model_name"],
                    na_position="last",
                ).head(10).itertuples(index=False),
                start=1,
            ):
                metric_name = row.primary_metric_name
                metric_value = getattr(row, "average_primary_metric_value", float("nan"))
                print(
                    f"  {position}. {row.model_name}: "
                    f"avg_{metric_name}={metric_value:.4f}, "
                    f"avg_rank={row.average_primary_metric_rank:.2f}, "
                    f"best_count={int(row.best_count)}, top_3_count={int(row.top_3_count)}"
                )
    if failed_series_rows:
        failed_path = base_output_dir / "failed_series.csv"
        pd.DataFrame(failed_series_rows).to_csv(failed_path, index=False)
        LOGGER.warning("Saved failed series summary to '%s'.", failed_path.resolve())
        print(f"Saved failed series summary: {failed_path.resolve()}")


def _load_records(args: argparse.Namespace) -> list[LoadedSeries]:
    if args.series_path:
        return [load_fred_csv(Path(args.series_path), series_id=args.series_id)]

    loaded = load_fred_directory(Path(args.series_dir))
    if args.series_id:
        record = _find_record_by_id_or_slug(loaded=loaded, value=args.series_id)
        if record is None:
            raise SystemExit(
                f"Series '{args.series_id}' was not found in '{args.series_dir}'. "
                "Use a FRED series id like POILBREUSDM or a commodity slug like brent_crude."
            )
        return [record]
    return list(loaded.values())


def _find_record_by_id_or_slug(loaded: dict[str, LoadedSeries], value: str) -> LoadedSeries | None:
    if value in loaded:
        return loaded[value]
    normalized = value.strip().lower()
    for record in loaded.values():
        if record.slug.lower() == normalized:
            return record
    return None


def _benchmark_signature(record: LoadedSeries, args: argparse.Namespace, model_names: list[str]) -> dict[str, object]:
    return {
        "pipeline_version": __version__,
        "source_hash": sha256_file(record.source_path),
        "source_path": str(record.source_path.resolve()),
        "series_id": record.series_id,
        "series_slug": record.slug,
        "primary_metric": args.primary_metric,
        "horizon": args.horizon,
        "validation_horizon": args.validation_horizon,
        "rolling_step": args.rolling_step,
        "include_deep": bool(args.include_deep),
        "include_slow_models_all": bool(args.include_slow_models_all),
        "slow_model_for": sorted(args.slow_model_for),
        "model_names": model_names,
    }


def _select_model_specs_for_record(record: LoadedSeries, args: argparse.Namespace, all_model_specs: list[ModelSpec]) -> list[ModelSpec]:
    selected_keys = {value.strip().lower() for value in args.slow_model_for}
    allow_slow = args.include_slow_models_all or record.series_id.lower() in selected_keys or record.slug.lower() in selected_keys
    specs = list(all_model_specs) if allow_slow else [spec for spec in all_model_specs if not spec.is_slow]
    requested_names = [value.strip().lower() for value in getattr(args, "model_name", []) if value.strip()]
    if requested_names:
        requested_lookup = set(requested_names)
        selected = [spec for spec in specs if spec.name.lower() in requested_lookup]
        if not selected:
            raise SystemExit(
                f"Requested model(s) {sorted(requested_lookup)} were not found among the available models."
            )
        missing = sorted(requested_lookup - {spec.name.lower() for spec in selected})
        if missing:
            raise SystemExit(
                f"Requested model(s) {missing} were not found for this run. "
                f"Available models: {[spec.name for spec in specs]}"
            )
        return selected
    return specs


def _can_skip(state_path: Path, benchmark_json_path: Path, signature: dict[str, object]) -> bool:
    if not state_path.exists() or not benchmark_json_path.exists():
        return False
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    return payload.get("signature") == signature


def _write_state_file(state_path: Path, signature: dict[str, object], saved: dict[str, Path]) -> None:
    state_path.write_text(
        json.dumps(
            {
                "signature": signature,
                "artifacts": {label: str(path) for label, path in saved.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _summary_rows_from_result(result, metric: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    mappings = [
        (result.validation_direct_results, "validation_whole_year"),
        (result.validation_rolling_results, "validation_periodic_year"),
    ]
    for results, mode in mappings:
        row = best_result_row(
            series_id=result.series_id,
            series_slug=result.series_slug,
            results=results,
            metric=metric,
            mode=mode,
        )
        if row:
            rows.append(row)
    return rows


def _summary_rows_from_payload(payload: dict, metric: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    mappings = [
        ("validation_direct_results", "validation_whole_year"),
        ("validation_rolling_results", "validation_periodic_year"),
    ]
    for key, mode in mappings:
        row = best_result_row_from_payload(payload=payload, key=key, metric=metric, mode=mode)
        if row:
            rows.append(row)
    return rows


def _default_run_name() -> str:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    suffix = uuid4().hex[:8]
    return f"run_{timestamp}_{suffix}"


def _build_deep_config(args: argparse.Namespace) -> DeepModelConfig:
    return DeepModelConfig(
        hidden_size=args.deep_hidden_size,
        num_layers=args.deep_num_layers,
        dense_units=args.deep_dense_units,
        dropout=args.deep_dropout,
        epochs=args.deep_epochs,
        batch_size=args.deep_batch_size,
        learning_rate=args.deep_learning_rate,
        patience=args.deep_patience,
        validation_fraction=args.deep_validation_fraction,
        gradient_clip_norm=args.deep_gradient_clip_norm,
        early_stopping_min_delta=args.deep_early_stopping_min_delta,
        tuning_patience=args.deep_tuning_patience,
        tuning_min_improvement=args.deep_tuning_min_improvement,
        lags=args.deep_lags,
    )


def _aggregate_rows_from_result(result, metric: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    mappings = [
        (result.validation_direct_results, "validation_whole_year"),
        (result.validation_rolling_results, "validation_periodic_year"),
        (result.direct_results, "test_whole_year"),
        (result.rolling_results, "test_periodic_year"),
    ]
    for results, stage_name in mappings:
        for item in results:
            rows.append(
                {
                    "series_id": result.series_id,
                    "series_slug": result.series_slug,
                    "stage_name": stage_name,
                    "split_name": item.split_name,
                    "mode": item.mode,
                    "model_name": item.model_name,
                    "status": item.status,
                    "primary_metric_name": metric,
                    "primary_metric_value": item.metrics.get(metric),
                    "composite_rank": item.composite_rank,
                    "fit_seconds": item.fit_seconds,
                    "predict_seconds": item.predict_seconds,
                    "rmse": item.metrics.get("rmse"),
                    "mape": item.metrics.get("mape"),
                    "smape": item.metrics.get("smape"),
                    "wape": item.metrics.get("wape"),
                    "mase": item.metrics.get("mase"),
                    "median_absolute_error": item.metrics.get("median_absolute_error"),
                    "directional_accuracy": item.metrics.get("directional_accuracy"),
                }
            )
    return rows


def _aggregate_rows_from_payload(payload: dict, metric: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    mappings = [
        ("validation_direct_results", "validation_whole_year"),
        ("validation_rolling_results", "validation_periodic_year"),
        ("direct_results", "test_whole_year"),
        ("rolling_results", "test_periodic_year"),
    ]
    for key, stage_name in mappings:
        for item in payload.get(key, []):
            metrics = item.get("metrics", {})
            rows.append(
                {
                    "series_id": payload["series_id"],
                    "series_slug": payload.get("series_slug", payload["series_id"].lower()),
                    "stage_name": stage_name,
                    "split_name": item.get("split_name", ""),
                    "mode": item.get("mode", ""),
                    "model_name": item["model_name"],
                    "status": item["status"],
                    "primary_metric_name": metric,
                    "primary_metric_value": metrics.get(metric),
                    "composite_rank": item.get("composite_rank"),
                    "fit_seconds": item.get("fit_seconds"),
                    "predict_seconds": item.get("predict_seconds"),
                    "rmse": metrics.get("rmse"),
                    "mape": metrics.get("mape"),
                    "smape": metrics.get("smape"),
                    "wape": metrics.get("wape"),
                    "mase": metrics.get("mase"),
                    "median_absolute_error": metrics.get("median_absolute_error"),
                    "directional_accuracy": metrics.get("directional_accuracy"),
                }
            )
    return rows


def _build_average_ranking_frame(rows: list[dict[str, object]], primary_metric: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    frame["primary_metric_value"] = pd.to_numeric(frame["primary_metric_value"], errors="coerce")
    frame["composite_rank"] = pd.to_numeric(frame["composite_rank"], errors="coerce")
    frame["fit_seconds"] = pd.to_numeric(frame["fit_seconds"], errors="coerce")
    frame["predict_seconds"] = pd.to_numeric(frame["predict_seconds"], errors="coerce")
    for column in [
        "rmse",
        "mape",
        "smape",
        "wape",
        "mase",
        "median_absolute_error",
        "directional_accuracy",
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    successful = frame[(frame["status"] == "ok") & frame["primary_metric_value"].notna()].copy()
    if successful.empty:
        return pd.DataFrame()

    successful["primary_metric_rank"] = successful.groupby(["stage_name", "series_id"])["primary_metric_value"].rank(
        method="average",
        ascending=True,
    )
    successful["best_count_flag"] = (successful["primary_metric_rank"] == 1.0).astype(int)
    successful["top_3_count_flag"] = (successful["primary_metric_rank"] <= 3.0).astype(int)

    detailed = _aggregate_ranking_scope(successful=successful, frame=frame, scope="by_stage")
    overall_successful = successful.copy()
    overall_successful["stage_name"] = "all_stages"
    overall_frame = frame.copy()
    overall_frame["stage_name"] = "all_stages"
    overall = _aggregate_ranking_scope(successful=overall_successful, frame=overall_frame, scope="overall")

    combined = pd.concat([detailed, overall], ignore_index=True)
    return combined.sort_values(
        by=["scope", "stage_name", "average_primary_metric_rank", "average_composite_rank", "model_name"],
        na_position="last",
    )


def _aggregate_ranking_scope(successful: pd.DataFrame, frame: pd.DataFrame, scope: str) -> pd.DataFrame:
    group_cols = ["stage_name", "model_name"]
    successful_grouped = successful.groupby(group_cols, dropna=False)
    summary = successful_grouped.agg(
        average_primary_metric_rank=("primary_metric_rank", "mean"),
        median_primary_metric_rank=("primary_metric_rank", "median"),
        average_composite_rank=("composite_rank", "mean"),
        average_primary_metric_value=("primary_metric_value", "mean"),
        average_fit_seconds=("fit_seconds", "mean"),
        average_predict_seconds=("predict_seconds", "mean"),
        average_rmse=("rmse", "mean"),
        average_mape=("mape", "mean"),
        average_smape=("smape", "mean"),
        average_wape=("wape", "mean"),
        average_mase=("mase", "mean"),
        average_median_absolute_error=("median_absolute_error", "mean"),
        average_directional_accuracy=("directional_accuracy", "mean"),
        successful_series_count=("series_id", "nunique"),
        best_count=("best_count_flag", "sum"),
        top_3_count=("top_3_count_flag", "sum"),
    ).reset_index()

    evaluated = frame.groupby(group_cols, dropna=False).agg(evaluated_series_count=("series_id", "nunique")).reset_index()
    failed = (
        frame[frame["status"] != "ok"]
        .groupby(group_cols, dropna=False)
        .agg(failed_series_count=("series_id", "nunique"))
        .reset_index()
    )

    summary = summary.merge(evaluated, on=group_cols, how="left")
    summary = summary.merge(failed, on=group_cols, how="left")
    summary["failed_series_count"] = summary["failed_series_count"].fillna(0).astype(int)
    summary["scope"] = scope
    summary["primary_metric_name"] = successful["primary_metric_name"].iloc[0]
    return summary


if __name__ == "__main__":
    main()

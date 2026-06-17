from __future__ import annotations

import argparse
import time
import subprocess
import sys
from pathlib import Path

from awtapm.common.logging import configure_logging, get_logger

LOGGER = get_logger("awtapm.cli.run_full_pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download all configured FRED series and run the benchmark pipeline end-to-end."
    )
    parser.set_defaults(include_deep=True)
    parser.add_argument(
        "--output-dir",
        default="data/raw/time_series/fred",
        help="Directory where raw FRED CSV files should be saved.",
    )
    parser.add_argument(
        "--benchmark-dir",
        default="data/artifacts/benchmarks",
        help="Directory where benchmark artifacts should be saved.",
    )
    parser.add_argument(
        "--primary-metric",
        default="smape",
        choices=["smape", "mape", "rmse", "mase", "wape"],
        help="Metric used to choose the best model per series.",
    )
    parser.add_argument(
        "--model-name",
        action="append",
        default=[],
        help="Restrict the benchmark to one or more specific model names. Can be used multiple times.",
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
        help="Enable slow models only for selected series ids or commodity slugs. Can be used multiple times.",
    )
    parser.add_argument("--deep-hidden-size", type=int, default=64, help="Hidden size for LSTM/BiLSTM layers.")
    parser.add_argument("--deep-num-layers", type=int, default=2, help="Number of stacked LSTM layers for deep models.")
    parser.add_argument("--deep-dense-units", type=int, default=32, help="Dense layer width after the recurrent block.")
    parser.add_argument("--deep-dropout", type=float, default=0.15, help="Dropout rate used inside deep models.")
    parser.add_argument("--deep-epochs", type=int, default=60, help="Maximum epochs for deep models.")
    parser.add_argument("--deep-batch-size", type=int, default=32, help="Batch size for deep model training.")
    parser.add_argument("--deep-learning-rate", type=float, default=5e-4, help="Learning rate for deep models.")
    parser.add_argument("--deep-patience", type=int, default=10, help="Early-stopping patience for deep models.")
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
    parser.add_argument("--deep-lags", type=int, default=None, help="Override the lag window used by deep models.")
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
    project_root = Path.cwd()
    python_executable = project_root / ".venv" / "Scripts" / "python.exe"
    if not python_executable.exists():
        raise SystemExit(f"Python executable not found at '{python_executable}'.")

    download_command = [
        str(python_executable),
        "scripts/download_fred_batch.py",
        "--use-default-list",
        "--output-dir",
        args.output_dir,
    ]
    benchmark_command = [
        str(python_executable),
        "scripts/run_forecast_benchmark.py",
        "--series-dir",
        args.output_dir,
        "--output-dir",
        args.benchmark_dir,
        "--primary-metric",
        args.primary_metric,
    ]
    if not args.include_deep:
        benchmark_command.append("--no-deep")
    if args.include_slow_models_all:
        benchmark_command.append("--include-slow-models-all")
    for item in args.model_name:
        benchmark_command.extend(["--model-name", item])
    for item in args.slow_model_for:
        benchmark_command.extend(["--slow-model-for", item])
    benchmark_command.extend(["--deep-hidden-size", str(args.deep_hidden_size)])
    benchmark_command.extend(["--deep-num-layers", str(args.deep_num_layers)])
    benchmark_command.extend(["--deep-dense-units", str(args.deep_dense_units)])
    benchmark_command.extend(["--deep-dropout", str(args.deep_dropout)])
    benchmark_command.extend(["--deep-epochs", str(args.deep_epochs)])
    benchmark_command.extend(["--deep-batch-size", str(args.deep_batch_size)])
    benchmark_command.extend(["--deep-learning-rate", str(args.deep_learning_rate)])
    benchmark_command.extend(["--deep-patience", str(args.deep_patience)])
    benchmark_command.extend(["--deep-validation-fraction", str(args.deep_validation_fraction)])
    benchmark_command.extend(["--deep-gradient-clip-norm", str(args.deep_gradient_clip_norm)])
    benchmark_command.extend(["--deep-early-stopping-min-delta", str(args.deep_early_stopping_min_delta)])
    benchmark_command.extend(["--deep-tuning-patience", str(args.deep_tuning_patience)])
    benchmark_command.extend(["--deep-tuning-min-improvement", str(args.deep_tuning_min_improvement)])
    if args.deep_lags is not None:
        benchmark_command.extend(["--deep-lags", str(args.deep_lags)])
    benchmark_command.extend(["--log-level", args.log_level])
    download_command.extend(["--log-level", args.log_level])

    LOGGER.info("Starting full pipeline.")
    LOGGER.info("Download output directory: '%s'.", Path(args.output_dir).resolve())
    LOGGER.info("Benchmark output directory: '%s'.", Path(args.benchmark_dir).resolve())
    _run(download_command)
    _run(benchmark_command)
    LOGGER.info("Full pipeline finished successfully.")


def _run(command: list[str]) -> None:
    LOGGER.info("Running command: %s", " ".join(command))
    started_at = time.perf_counter()
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        LOGGER.error("Command failed with exit code %s.", completed.returncode)
        raise SystemExit(completed.returncode)
    LOGGER.info("Command finished in %.2f seconds.", time.perf_counter() - started_at)


if __name__ == "__main__":
    main()

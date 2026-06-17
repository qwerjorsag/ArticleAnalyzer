from __future__ import annotations

import argparse
import html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from awtapm.common.logging import configure_logging, get_logger
from awtapm.data.loader import load_fred_csv
from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.benchmark import BenchmarkRunner, best_result_row, build_default_model_specs, save_benchmark_result
from awtapm.forecasting.deep_common import DeepModelConfig
from awtapm.forecasting.deep_tuning import save_deep_tuning_results, tune_deep_models
from awtapm.forecasting.plots import export_benchmark_plots
from awtapm.forecasting.selected_model_tuning import (
    SelectedModelTuningConfig,
    save_selected_model_tuning_results,
    tune_selected_models,
)
from awtapm.ingestion.fred import download_fred_series
from awtapm.ingestion.guardian import fetch_guardian_articles, resolve_guardian_api_key

LOGGER = get_logger("awtapm.testing.only_one")
BRENT_SERIES_ID = "POILBREUSDM"
DEFAULT_ROOT_DIR = Path("onlyOne")
TRUMP_ARCHIVE_SOURCES = {
    "cnn": "https://ix.cnn.io/data/truth-social/truth_archive.json",
    "stiles": "https://stilesdata.com/trump-truth-social-archive/truth_archive.json",
}


@dataclass(frozen=True, slots=True)
class OnlyOnePaths:
    root_dir: Path
    raw_data_dir: Path
    benchmark_dir: Path
    deep_tuning_dir: Path
    selected_tuning_dir: Path
    articles_dir: Path
    trump_posts_dir: Path


@dataclass(frozen=True, slots=True)
class TrumpArchiveResult:
    source_name: str
    source_url: str
    records_saved: int
    json_path: Path
    csv_path: Path
    metadata_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone Brent-only testing pipeline with forecasting outputs and Trump post scraping."
    )
    parser.set_defaults(include_deep=True)
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_ROOT_DIR),
        help=f"Root folder for all Brent and Trump archive outputs. Default: {DEFAULT_ROOT_DIR}",
    )
    parser.add_argument(
        "--primary-metric",
        default="smape",
        choices=["smape", "mape", "rmse", "mase", "wape"],
        help="Metric used to choose the best model.",
    )
    parser.add_argument(
        "--model-name",
        action="append",
        default=[],
        help="Restrict the benchmark to one or more model names. Can be used multiple times.",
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
        "--include-slow-models",
        action="store_true",
        help="Include slow models like best_sarima in the Brent benchmark.",
    )
    parser.add_argument(
        "--skip-deep-tuning",
        action="store_true",
        help="Skip the LSTM/BiLSTM hyperparameter sweep records and top-5 export.",
    )
    parser.add_argument(
        "--deep-tuning-max-configs",
        type=int,
        default=12,
        help="How many hyperparameter configurations to test per deep model.",
    )
    parser.add_argument(
        "--deep-tuning-top-n",
        type=int,
        default=5,
        help="How many best deep-model configurations to export.",
    )
    parser.add_argument(
        "--skip-selected-tuning",
        action="store_true",
        help="Skip the selected classical and lag-model tuning records and top-5 export.",
    )
    parser.add_argument(
        "--selected-tuning-max-configs",
        type=int,
        default=10,
        help="How many configurations to test per selected non-deep model.",
    )
    parser.add_argument(
        "--selected-tuning-top-n",
        type=int,
        default=5,
        help="How many best selected-model configurations to export.",
    )
    parser.add_argument(
        "--selected-tuning-patience",
        type=int,
        default=4,
        help="How many selected-model tuning trials can fail to improve before the sweep stops.",
    )
    parser.add_argument(
        "--selected-tuning-min-improvement",
        type=float,
        default=1e-3,
        help="Minimum metric improvement required to keep selected-model tuning running.",
    )
    parser.add_argument(
        "--trump-source",
        default="cnn",
        choices=sorted(TRUMP_ARCHIVE_SOURCES),
        help="Public archive source for Donald Trump posts.",
    )
    parser.add_argument(
        "--trump-limit",
        type=int,
        default=None,
        help="Optional limit for how many newest Trump posts are saved.",
    )
    parser.add_argument(
        "--skip-guardian-articles",
        action="store_true",
        help="Skip Guardian article download into onlyOne/articles.",
    )
    parser.add_argument(
        "--guardian-api-key",
        default=None,
        help="Guardian Open Platform API key. Falls back to GUARDIAN_API_KEY.",
    )
    parser.add_argument(
        "--guardian-section",
        default="world",
        help="Guardian section to fetch. Default: world",
    )
    parser.add_argument(
        "--guardian-pages",
        type=int,
        default=0,
        help="How many Guardian result pages to fetch. Use 0 for all available history. Default: 0",
    )
    parser.add_argument(
        "--guardian-page-size",
        type=int,
        default=200,
        help="How many Guardian articles per page to fetch. Default: 200",
    )
    parser.add_argument(
        "--guardian-from-date",
        default=None,
        help="Optional Guardian from-date filter in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--guardian-request-delay-seconds",
        type=float,
        default=1.1,
        help="Delay between Guardian API calls. Default: 1.1",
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
    run_only_one(args)


def run_only_one(args: argparse.Namespace) -> dict[str, object]:
    paths = _resolve_paths(Path(args.output_dir))
    LOGGER.info("Standalone onlyOne pipeline output root: '%s'.", paths.root_dir.resolve())

    download_result = download_fred_series(series_id=BRENT_SERIES_ID, output_dir=paths.raw_data_dir)
    record = load_fred_csv(
        download_result.output_path,
        series_id=download_result.metadata.series_id,
        metadata=download_result.metadata,
        metadata_path=download_result.metadata_path,
    )
    deep_config = _build_deep_config(args)
    model_specs = _select_model_specs(
        include_deep=args.include_deep,
        include_slow_models=args.include_slow_models,
        requested_model_names=args.model_name,
        deep_config=deep_config,
    )
    deep_tuning_artifacts: dict[str, str] = {}
    selected_tuning_artifacts: dict[str, str] = {}
    guardian_articles_summary: dict[str, object] | None = None
    if args.include_deep and not args.skip_deep_tuning:
        deep_model_names = [spec.name for spec in model_specs if spec.name in {"lstm", "bilstm"}]
        if deep_model_names:
            LOGGER.info(
                "Running deep tuning for %s model(s) with %s configurations per model.",
                len(deep_model_names),
                args.deep_tuning_max_configs,
            )
            deep_records = tune_deep_models(
                series=record.series,
                frequency=record.frequency,
                base_config=deep_config,
                primary_metric=args.primary_metric,
                max_configs_per_model=args.deep_tuning_max_configs,
                model_names=deep_model_names,
            )
            deep_paths = save_deep_tuning_results(
                records=deep_records,
                output_dir=paths.deep_tuning_dir,
                top_n=args.deep_tuning_top_n,
            )
            deep_tuning_artifacts = {key: str(path.resolve()) for key, path in deep_paths.items()}
    if not args.skip_selected_tuning:
        selected_model_names = _select_tuning_model_names(
            requested_model_names=args.model_name,
            include_slow_models=args.include_slow_models,
        )
        if selected_model_names:
            LOGGER.info(
                "Running selected-model tuning for %s model(s) with %s configurations per model.",
                len(selected_model_names),
                args.selected_tuning_max_configs,
            )
            selected_records = tune_selected_models(
                series=record.series,
                frequency=record.frequency,
                tuning_config=SelectedModelTuningConfig(
                    tuning_patience=args.selected_tuning_patience,
                    tuning_min_improvement=args.selected_tuning_min_improvement,
                ),
                primary_metric=args.primary_metric,
                max_configs_per_model=args.selected_tuning_max_configs,
                model_names=selected_model_names,
            )
            selected_paths = save_selected_model_tuning_results(
                records=selected_records,
                output_dir=paths.selected_tuning_dir,
                top_n=args.selected_tuning_top_n,
            )
            selected_tuning_artifacts = {key: str(path.resolve()) for key, path in selected_paths.items()}
    if not args.skip_guardian_articles:
        try:
            guardian_api_key = resolve_guardian_api_key(args.guardian_api_key)
        except ValueError:
            LOGGER.warning("Guardian API key is not set. Skipping Guardian article download.")
        else:
            LOGGER.info(
                "Fetching Guardian articles for section '%s' into '%s'.",
                args.guardian_section,
                paths.articles_dir.resolve(),
            )
            guardian_result = fetch_guardian_articles(
                output_dir=paths.articles_dir,
                api_key=guardian_api_key,
                section=args.guardian_section,
                pages=args.guardian_pages,
                page_size=args.guardian_page_size,
                from_date=args.guardian_from_date,
                request_delay_seconds=args.guardian_request_delay_seconds,
            )
            guardian_articles_summary = {
                "source_url": guardian_result.source_url,
                "section": guardian_result.section,
                "records_saved": guardian_result.records_saved,
                "total_available": guardian_result.total_available,
                "pages_fetched": guardian_result.pages_fetched,
                "pages_requested": guardian_result.pages_requested,
                "completed": guardian_result.completed,
                "stopped_reason": guardian_result.stopped_reason,
                "json_path": str(guardian_result.json_path.resolve()),
                "csv_path": str(guardian_result.csv_path.resolve()),
                "metadata_path": str(guardian_result.metadata_path.resolve()),
            }

    LOGGER.info(
        "Running Brent benchmark with %s model(s). include_deep=%s include_slow_models=%s",
        len(model_specs),
        args.include_deep,
        args.include_slow_models,
    )

    runner = BenchmarkRunner(model_specs=model_specs, primary_metric=args.primary_metric, logger=get_logger("awtapm.benchmark.onlyone"))
    benchmark_result = runner.run(
        series_id=record.series_id,
        series=record.series,
        series_title=record.title,
        series_slug=record.slug,
        source_path=str(record.source_path),
        frequency=record.frequency,
    )
    benchmark_output_dir = paths.benchmark_dir / record.slug
    benchmark_artifacts = save_benchmark_result(benchmark_result, benchmark_output_dir)
    plot_info = export_benchmark_plots(result=benchmark_result, full_series=record.series, output_dir=benchmark_output_dir)
    summary_frame = pd.DataFrame(_summary_rows_from_result(benchmark_result, metric=args.primary_metric))
    summary_path = paths.benchmark_dir / "summary_best_models.csv"
    summary_frame.to_csv(summary_path, index=False)

    trump_archive_result = fetch_trump_archive(
        output_dir=paths.trump_posts_dir,
        source_name=args.trump_source,
        limit=args.trump_limit,
    )

    run_summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_root": str(paths.root_dir.resolve()),
        "brent_series_id": record.series_id,
        "brent_series_slug": record.slug,
        "model_names": [spec.name for spec in model_specs],
        "include_deep": bool(args.include_deep),
        "include_slow_models": bool(args.include_slow_models),
        "primary_metric": args.primary_metric,
        "benchmark_output_dir": str(benchmark_output_dir.resolve()),
        "benchmark_artifacts": {key: str(path.resolve()) for key, path in benchmark_artifacts.items()},
        "plots_created": int(plot_info["plots_created"]),
        "benchmark_summary_csv": str(summary_path.resolve()),
        "deep_tuning_artifacts": deep_tuning_artifacts,
        "selected_tuning_artifacts": selected_tuning_artifacts,
        "guardian_articles": guardian_articles_summary,
        "trump_archive": {
            "source_name": trump_archive_result.source_name,
            "source_url": trump_archive_result.source_url,
            "records_saved": trump_archive_result.records_saved,
            "json_path": str(trump_archive_result.json_path.resolve()),
            "csv_path": str(trump_archive_result.csv_path.resolve()),
            "metadata_path": str(trump_archive_result.metadata_path.resolve()),
        },
    }
    summary_json_path = paths.root_dir / "run_summary.json"
    summary_json_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    LOGGER.info("Brent raw CSV saved to '%s'.", download_result.output_path.resolve())
    LOGGER.info("Brent benchmark artifacts saved to '%s'.", benchmark_output_dir.resolve())
    if deep_tuning_artifacts:
        LOGGER.info("Deep tuning artifacts saved to '%s'.", paths.deep_tuning_dir.resolve())
    if selected_tuning_artifacts:
        LOGGER.info("Selected tuning artifacts saved to '%s'.", paths.selected_tuning_dir.resolve())
    if guardian_articles_summary:
        LOGGER.info("Guardian articles saved to '%s'.", paths.articles_dir.resolve())
    LOGGER.info("Trump archive saved to '%s'.", paths.trump_posts_dir.resolve())
    LOGGER.info("Run summary saved to '%s'.", summary_json_path.resolve())
    print(f"Brent raw data: {download_result.output_path.resolve()}")
    print(f"Benchmark outputs: {benchmark_output_dir.resolve()}")
    if deep_tuning_artifacts:
        print(f"Deep tuning outputs: {paths.deep_tuning_dir.resolve()}")
    if selected_tuning_artifacts:
        print(f"Selected tuning outputs: {paths.selected_tuning_dir.resolve()}")
    if guardian_articles_summary:
        print(f"Guardian articles: {paths.articles_dir.resolve()}")
    print(f"Trump archive: {paths.trump_posts_dir.resolve()}")
    print(f"Run summary: {summary_json_path.resolve()}")
    return run_summary


def fetch_trump_archive(output_dir: Path, source_name: str = "cnn", limit: int | None = None) -> TrumpArchiveResult:
    if source_name not in TRUMP_ARCHIVE_SOURCES:
        raise ValueError(f"Unknown Trump archive source '{source_name}'. Available: {sorted(TRUMP_ARCHIVE_SOURCES)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_url = TRUMP_ARCHIVE_SOURCES[source_name]
    response = requests.get(source_url, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("Trump archive response must be a JSON list.")

    records = [_normalize_trump_record(item) for item in payload if isinstance(item, dict)]
    if limit is not None:
        if limit < 1:
            raise ValueError("--trump-limit must be greater than zero.")
        records = records[:limit]

    json_path = output_dir / "trump_posts.json"
    csv_path = output_dir / "trump_posts.csv"
    metadata_path = output_dir / "metadata.json"

    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(records).to_csv(csv_path, index=False)

    metadata = {
        "source_name": source_name,
        "source_url": source_url,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "records_saved": len(records),
        "latest_created_at": records[0]["created_at"] if records else None,
        "oldest_created_at": records[-1]["created_at"] if records else None,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return TrumpArchiveResult(
        source_name=source_name,
        source_url=source_url,
        records_saved=len(records),
        json_path=json_path,
        csv_path=csv_path,
        metadata_path=metadata_path,
    )


def _resolve_paths(root_dir: Path) -> OnlyOnePaths:
    root_dir.mkdir(parents=True, exist_ok=True)
    raw_data_dir = root_dir / "raw_data" / "fred"
    benchmark_dir = root_dir / "benchmark"
    deep_tuning_dir = root_dir / "deep_tuning"
    selected_tuning_dir = root_dir / "selected_tuning"
    articles_dir = root_dir / "articles"
    trump_posts_dir = root_dir / "trump_posts"
    raw_data_dir.mkdir(parents=True, exist_ok=True)
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    deep_tuning_dir.mkdir(parents=True, exist_ok=True)
    selected_tuning_dir.mkdir(parents=True, exist_ok=True)
    articles_dir.mkdir(parents=True, exist_ok=True)
    trump_posts_dir.mkdir(parents=True, exist_ok=True)
    return OnlyOnePaths(
        root_dir=root_dir,
        raw_data_dir=raw_data_dir,
        benchmark_dir=benchmark_dir,
        deep_tuning_dir=deep_tuning_dir,
        selected_tuning_dir=selected_tuning_dir,
        articles_dir=articles_dir,
        trump_posts_dir=trump_posts_dir,
    )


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


def _select_model_specs(
    *,
    include_deep: bool,
    include_slow_models: bool,
    requested_model_names: list[str],
    deep_config: DeepModelConfig,
) -> list[ModelSpec]:
    specs = build_default_model_specs(include_deep=include_deep, deep_config=deep_config)
    if not include_slow_models:
        specs = [spec for spec in specs if not spec.is_slow]

    requested_names = [value.strip().lower() for value in requested_model_names if value.strip()]
    if not requested_names:
        return specs

    requested_lookup = set(requested_names)
    selected = [spec for spec in specs if spec.name.lower() in requested_lookup]
    missing = sorted(requested_lookup - {spec.name.lower() for spec in selected})
    if missing:
        available = [spec.name for spec in specs]
        raise SystemExit(f"Requested model(s) {missing} were not found. Available models: {available}")
    return selected


def _select_tuning_model_names(*, requested_model_names: list[str], include_slow_models: bool) -> list[str]:
    tuning_names = ["lasso_lags", "elastic_net_lags", "best_arima"]
    if include_slow_models:
        tuning_names.append("best_sarima")

    requested = [value.strip().lower() for value in requested_model_names if value.strip()]
    if not requested:
        return tuning_names

    requested_lookup = set(requested)
    return [name for name in tuning_names if name in requested_lookup]


def _normalize_trump_record(item: dict[str, object]) -> dict[str, object]:
    content_raw = str(item.get("content") or "")
    media = item.get("media") or []
    if not isinstance(media, list):
        media = []
    return {
        "id": str(item.get("id") or ""),
        "created_at": str(item.get("created_at") or ""),
        "content_raw": content_raw,
        "content_text": _html_to_text(content_raw),
        "url": str(item.get("url") or ""),
        "media": media,
        "media_count": len(media),
        "replies_count": _coerce_int(item.get("replies_count")),
        "reblogs_count": _coerce_int(item.get("reblogs_count")),
        "favourites_count": _coerce_int(item.get("favourites_count")),
        "is_repost": content_raw.strip().startswith("RT:"),
    }


def _html_to_text(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _coerce_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _summary_rows_from_result(result, metric: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    mappings = [
        (result.validation_direct_results, "validation_whole_year"),
        (result.validation_rolling_results, "validation_periodic_year"),
        (result.direct_results, "test_whole_year"),
        (result.rolling_results, "test_periodic_year"),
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

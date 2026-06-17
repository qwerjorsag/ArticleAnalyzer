from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from awtapm.forecasting.base import ForecastingError, ModelSpec
from awtapm.forecasting.classical import build_classical_model_specs
from awtapm.forecasting.deep import DeepModelConfig, build_deep_model_specs
from awtapm.forecasting.frequency import FrequencyInfo, build_future_index, default_rolling_step, infer_frequency_info, one_year_horizon
from awtapm.forecasting.metrics import compute_metrics
from awtapm.forecasting.ml import build_ml_model_specs


@dataclass(slots=True)
class EvaluationResult:
    model_name: str
    mode: str
    split_name: str
    status: str
    metrics: dict[str, float] = field(default_factory=dict)
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    notes: str = ""
    predictions: list[float] = field(default_factory=list)
    actual: list[float] = field(default_factory=list)
    forecast_index: list[str] = field(default_factory=list)
    composite_rank: float | None = None


@dataclass(slots=True)
class FutureForecast:
    mode: str
    model_name: str
    values: list[float]
    forecast_index: list[str]


@dataclass(frozen=True, slots=True)
class ModelProgressEvent:
    series_slug: str
    stage_label: str
    model_name: str
    model_position: int
    model_total: int
    status: str
    metric_name: str
    metric_value: float | None


@dataclass(frozen=True, slots=True)
class SeriesSplit:
    train: pd.Series
    validation: pd.Series
    test: pd.Series


@dataclass(slots=True)
class BenchmarkResult:
    series_id: str
    series_title: str
    series_slug: str
    source_path: str
    frequency: FrequencyInfo
    horizon: int
    validation_horizon: int
    rolling_step: int
    primary_metric: str
    train_size: int
    validation_size: int
    test_size: int
    validation_direct_results: list[EvaluationResult]
    validation_rolling_results: list[EvaluationResult]
    direct_results: list[EvaluationResult]
    rolling_results: list[EvaluationResult]
    future_forecasts: list[FutureForecast]

    def to_dict(self) -> dict:
        return {
            "series_id": self.series_id,
            "series_slug": self.series_slug,
            "source_path": self.source_path,
            "frequency": asdict(self.frequency),
            "horizon": self.horizon,
            "validation_horizon": self.validation_horizon,
            "rolling_step": self.rolling_step,
            "primary_metric": self.primary_metric,
            "train_size": self.train_size,
            "validation_size": self.validation_size,
            "test_size": self.test_size,
            "validation_direct_results": [_evaluation_result_to_dict(result) for result in self.validation_direct_results],
            "validation_rolling_results": [_evaluation_result_to_dict(result) for result in self.validation_rolling_results],
            "direct_results": [_evaluation_result_to_dict(result) for result in self.direct_results],
            "rolling_results": [_evaluation_result_to_dict(result) for result in self.rolling_results],
            "future_forecasts": [asdict(forecast) for forecast in self.future_forecasts],
        }


class BenchmarkRunner:
    def __init__(
        self,
        model_specs: Iterable[ModelSpec],
        primary_metric: str = "smape",
        logger: logging.Logger | None = None,
    ) -> None:
        self.model_specs = list(model_specs)
        self.primary_metric = primary_metric
        self.logger = logger or logging.getLogger("awtapm.forecasting.benchmark")

    def run(
        self,
        series_id: str,
        series: pd.Series,
        series_title: str | None = None,
        series_slug: str | None = None,
        source_path: str | None = None,
        frequency: FrequencyInfo | None = None,
        horizon: int | None = None,
        validation_horizon: int | None = None,
        rolling_step: int | None = None,
        progress_callback: Callable[[ModelProgressEvent], None] | None = None,
    ) -> BenchmarkResult:
        resolved_frequency = frequency or infer_frequency_info(series.index)
        one_year = one_year_horizon(resolved_frequency)
        resolved_horizon = horizon or (one_year * 2)
        resolved_validation_horizon = validation_horizon or (one_year * 2)
        resolved_step = rolling_step or default_rolling_step(resolved_frequency)
        split = build_series_split(
            series=series,
            frequency=resolved_frequency,
            test_horizon=resolved_horizon,
            validation_horizon=resolved_validation_horizon,
        )
        self.logger.info(
            "Split for '%s': train=%s, validation=%s, test=%s, horizon=%s, validation_horizon=%s, rolling_step=%s",
            series_slug or series_id,
            len(split.train),
            len(split.validation),
            len(split.test),
            resolved_horizon,
            resolved_validation_horizon,
            resolved_step,
        )

        validation_direct_results = self._run_stage(
            stage_label="validation whole_year",
            split_name="validation",
            evaluation_mode="whole_year",
            train=split.train,
            holdout=split.validation,
            frequency=resolved_frequency,
            rolling_step=resolved_step,
            series_slug=series_slug or series_id,
            progress_callback=progress_callback,
        )
        validation_rolling_results = self._run_stage(
            stage_label="validation periodic_year",
            split_name="validation",
            evaluation_mode="periodic_year",
            train=split.train,
            holdout=split.validation,
            frequency=resolved_frequency,
            rolling_step=resolved_step,
            series_slug=series_slug or series_id,
            progress_callback=progress_callback,
        )

        train_plus_validation = pd.concat([split.train, split.validation])
        direct_results = self._run_stage(
            stage_label="test whole_year",
            split_name="test",
            evaluation_mode="whole_year",
            train=train_plus_validation,
            holdout=split.test,
            frequency=resolved_frequency,
            rolling_step=resolved_step,
            series_slug=series_slug or series_id,
            progress_callback=progress_callback,
        )
        rolling_results = self._run_stage(
            stage_label="test periodic_year",
            split_name="test",
            evaluation_mode="periodic_year",
            train=train_plus_validation,
            holdout=split.test,
            frequency=resolved_frequency,
            rolling_step=resolved_step,
            series_slug=series_slug or series_id,
            progress_callback=progress_callback,
        )

        _apply_composite_ranks(validation_direct_results)
        _apply_composite_ranks(validation_rolling_results)
        _apply_composite_ranks(direct_results)
        _apply_composite_ranks(rolling_results)

        future_forecasts: list[FutureForecast] = []
        best_validation_direct = _pick_best(validation_direct_results, self.primary_metric)
        best_validation_rolling = _pick_best(validation_rolling_results, self.primary_metric)
        if best_validation_direct is not None:
            future_forecasts.append(
                self._future_direct_forecast(
                    spec=_spec_by_name(self.model_specs, best_validation_direct.model_name),
                    full_series=series,
                    frequency=resolved_frequency,
                    horizon=resolved_horizon,
                )
            )
        if best_validation_rolling is not None:
            future_forecasts.append(
                self._future_rolling_forecast(
                    spec=_spec_by_name(self.model_specs, best_validation_rolling.model_name),
                    full_series=series,
                    frequency=resolved_frequency,
                    horizon=resolved_horizon,
                    rolling_step=resolved_step,
                )
            )

        return BenchmarkResult(
            series_id=series_id,
            series_title=series_title or series_id,
            series_slug=series_slug or series_id.lower(),
            source_path=source_path or "",
            frequency=resolved_frequency,
            horizon=resolved_horizon,
            validation_horizon=resolved_validation_horizon,
            rolling_step=resolved_step,
            primary_metric=self.primary_metric,
            train_size=len(split.train),
            validation_size=len(split.validation),
            test_size=len(split.test),
            validation_direct_results=validation_direct_results,
            validation_rolling_results=validation_rolling_results,
            direct_results=direct_results,
            rolling_results=rolling_results,
            future_forecasts=future_forecasts,
        )

    def _run_stage(
        self,
        stage_label: str,
        split_name: str,
        evaluation_mode: str,
        train: pd.Series,
        holdout: pd.Series,
        frequency: FrequencyInfo,
        rolling_step: int,
        series_slug: str,
        progress_callback: Callable[[ModelProgressEvent], None] | None,
    ) -> list[EvaluationResult]:
        results: list[EvaluationResult] = []
        total_models = len(self.model_specs)
        self.logger.debug("Starting stage '%s' with %s models.", stage_label, total_models)
        for position, spec in enumerate(self.model_specs, start=1):
            if evaluation_mode == "whole_year":
                result = self._evaluate_direct(
                    spec=spec,
                    train=train,
                    holdout=holdout,
                    frequency=frequency,
                    split_name=split_name,
                )
            else:
                result = self._evaluate_rolling(
                    spec=spec,
                    train=train,
                    holdout=holdout,
                    frequency=frequency,
                    rolling_step=rolling_step,
                    split_name=split_name,
                )
            if result.status == "ok":
                self.logger.debug(
                    "Completed model '%s' for %s with %s=%.4f.",
                    spec.name,
                    stage_label,
                    self.primary_metric,
                    result.metrics.get(self.primary_metric, float("nan")),
                )
            else:
                self.logger.warning(
                    "%s | %s | model '%s' failed: %s",
                    series_slug,
                    stage_label,
                    spec.name,
                    result.notes,
                )
            results.append(result)
            if progress_callback is not None:
                progress_callback(
                    ModelProgressEvent(
                        series_slug=series_slug,
                        stage_label=stage_label,
                        model_name=spec.name,
                        model_position=position,
                        model_total=total_models,
                        status=result.status,
                        metric_name=self.primary_metric,
                        metric_value=result.metrics.get(self.primary_metric) if result.status == "ok" else None,
                    )
                )
        self.logger.debug("Finished stage '%s'.", stage_label)
        return results

    def _evaluate_direct(
        self,
        spec: ModelSpec,
        train: pd.Series,
        holdout: pd.Series,
        frequency: FrequencyInfo,
        split_name: str,
    ) -> EvaluationResult:
        fit_start = time.perf_counter()
        try:
            model = spec.factory()
            model.fit(train, frequency)
            fit_seconds = time.perf_counter() - fit_start

            predict_start = time.perf_counter()
            predictions = np.asarray(model.predict(len(holdout)), dtype=float)
            predict_seconds = time.perf_counter() - predict_start
            previous_values = np.concatenate(([float(train.iloc[-1])], holdout.to_numpy(dtype=float)[:-1]))
            metrics = compute_metrics(
                actual=holdout.to_numpy(dtype=float),
                predicted=predictions,
                train_values=train.to_numpy(dtype=float),
                previous_values=previous_values,
            )
            return EvaluationResult(
                model_name=spec.name,
                mode="whole_year",
                split_name=split_name,
                status="ok",
                metrics=metrics,
                fit_seconds=fit_seconds,
                predict_seconds=predict_seconds,
                predictions=predictions.tolist(),
                actual=holdout.to_list(),
                forecast_index=[value.isoformat() for value in holdout.index.to_pydatetime()],
            )
        except Exception as exc:
            notes = str(exc) if isinstance(exc, ForecastingError) else f"{type(exc).__name__}: {exc}"
            return EvaluationResult(
                model_name=spec.name,
                mode="whole_year",
                split_name=split_name,
                status="failed",
                notes=notes,
                fit_seconds=time.perf_counter() - fit_start,
            )

    def _evaluate_rolling(
        self,
        spec: ModelSpec,
        train: pd.Series,
        holdout: pd.Series,
        frequency: FrequencyInfo,
        rolling_step: int,
        split_name: str,
    ) -> EvaluationResult:
        fit_seconds = 0.0
        predict_seconds = 0.0
        history = train.copy()
        predictions: list[float] = []
        actual_values = holdout.to_numpy(dtype=float)

        try:
            for offset in range(0, len(holdout), rolling_step):
                block = holdout.iloc[offset: offset + rolling_step]
                model = spec.factory()
                fit_start = time.perf_counter()
                model.fit(history, frequency)
                fit_seconds += time.perf_counter() - fit_start

                predict_start = time.perf_counter()
                block_forecast = model.predict(len(block))
                predict_seconds += time.perf_counter() - predict_start

                predictions.extend(float(value) for value in block_forecast)
                history = pd.concat([history, block])

            predicted = np.asarray(predictions, dtype=float)
            previous_values = np.concatenate(([float(train.iloc[-1])], actual_values[:-1]))
            metrics = compute_metrics(
                actual=actual_values,
                predicted=predicted,
                train_values=train.to_numpy(dtype=float),
                previous_values=previous_values,
            )
            return EvaluationResult(
                model_name=spec.name,
                mode="periodic_year",
                split_name=split_name,
                status="ok",
                metrics=metrics,
                fit_seconds=fit_seconds,
                predict_seconds=predict_seconds,
                predictions=predicted.tolist(),
                actual=holdout.to_list(),
                forecast_index=[value.isoformat() for value in holdout.index.to_pydatetime()],
            )
        except Exception as exc:
            notes = str(exc) if isinstance(exc, ForecastingError) else f"{type(exc).__name__}: {exc}"
            return EvaluationResult(
                model_name=spec.name,
                mode="periodic_year",
                split_name=split_name,
                status="failed",
                notes=notes,
                fit_seconds=fit_seconds,
                predict_seconds=predict_seconds,
            )

    def _future_direct_forecast(
        self,
        spec: ModelSpec,
        full_series: pd.Series,
        frequency: FrequencyInfo,
        horizon: int,
    ) -> FutureForecast:
        model = spec.factory()
        model.fit(full_series, frequency)
        forecast = model.predict(horizon)
        forecast_index = build_future_index(full_series.index, horizon, frequency)
        return FutureForecast(
            mode="whole_year_future",
            model_name=spec.name,
            values=[float(value) for value in forecast],
            forecast_index=[value.isoformat() for value in forecast_index.to_pydatetime()],
        )

    def _future_rolling_forecast(
        self,
        spec: ModelSpec,
        full_series: pd.Series,
        frequency: FrequencyInfo,
        horizon: int,
        rolling_step: int,
    ) -> FutureForecast:
        history = full_series.copy()
        predictions: list[float] = []
        predicted_index: list[pd.Timestamp] = []

        while len(predictions) < horizon:
            step = min(rolling_step, horizon - len(predictions))
            model = spec.factory()
            model.fit(history, frequency)
            block = model.predict(step)
            block_index = build_future_index(history.index, step, frequency)
            block_series = pd.Series(block, index=block_index, name=history.name)
            history = pd.concat([history, block_series])
            predictions.extend(float(value) for value in block)
            predicted_index.extend(block_index.to_list())

        return FutureForecast(
            mode="periodic_year_future",
            model_name=spec.name,
            values=predictions,
            forecast_index=[value.isoformat() for value in predicted_index],
        )


def build_series_split(
    series: pd.Series,
    frequency: FrequencyInfo,
    test_horizon: int,
    validation_horizon: int,
) -> SeriesSplit:
    minimum_train = max(8, (frequency.seasonal_period or 4) * 2)
    requested_validation = validation_horizon
    available_for_validation = len(series) - test_horizon - minimum_train
    if available_for_validation < 1:
        raise ValueError(
            f"Series '{series.name}' is too short for train/validation/test split with "
            f"test_horizon={test_horizon} and validation_horizon={validation_horizon}."
        )
    resolved_validation = min(requested_validation, available_for_validation)
    train_end = len(series) - test_horizon - resolved_validation
    train = series.iloc[:train_end]
    validation = series.iloc[train_end: train_end + resolved_validation]
    test = series.iloc[-test_horizon:]
    if len(train) < minimum_train:
        raise ValueError(f"Series '{series.name}' does not have enough training observations after splitting.")
    return SeriesSplit(train=train, validation=validation, test=test)


def build_default_model_specs(include_deep: bool = False, deep_config: DeepModelConfig | None = None) -> list[ModelSpec]:
    specs = [*build_classical_model_specs(), *build_ml_model_specs()]
    if include_deep:
        specs.extend(build_deep_model_specs(config=deep_config))
    return specs


def save_benchmark_result(result: BenchmarkResult, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark.json"
    validation_direct_path = output_dir / "validation_direct_scores.csv"
    validation_rolling_path = output_dir / "validation_rolling_scores.csv"
    direct_path = output_dir / "test_direct_scores.csv"
    rolling_path = output_dir / "test_rolling_scores.csv"
    future_path = output_dir / "future_forecasts.csv"

    json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    results_to_frame(result.validation_direct_results).to_csv(validation_direct_path, index=False)
    results_to_frame(result.validation_rolling_results).to_csv(validation_rolling_path, index=False)
    results_to_frame(result.direct_results).to_csv(direct_path, index=False)
    results_to_frame(result.rolling_results).to_csv(rolling_path, index=False)
    future_forecasts_to_frame(result.future_forecasts).to_csv(future_path, index=False)
    return {
        "benchmark_json": json_path,
        "validation_direct_scores_csv": validation_direct_path,
        "validation_rolling_scores_csv": validation_rolling_path,
        "test_direct_scores_csv": direct_path,
        "test_rolling_scores_csv": rolling_path,
        "future_forecasts_csv": future_path,
    }


def results_to_frame(results: list[EvaluationResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        row = {
            "model_name": result.model_name,
            "mode": result.mode,
            "split_name": result.split_name,
            "status": result.status,
            "fit_seconds": result.fit_seconds,
            "predict_seconds": result.predict_seconds,
            "composite_rank": result.composite_rank,
        }
        row.update(result.metrics)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(by=["status", "composite_rank"], na_position="last")


def future_forecasts_to_frame(forecasts: list[FutureForecast]) -> pd.DataFrame:
    rows = []
    for forecast in forecasts:
        for timestamp, value in zip(forecast.forecast_index, forecast.values, strict=False):
            rows.append(
                {
                    "mode": forecast.mode,
                    "model_name": forecast.model_name,
                    "timestamp": timestamp,
                    "forecast": value,
                }
            )
    return pd.DataFrame(rows)


def leaderboard_lines(results: list[EvaluationResult], metric: str, top_n: int = 5) -> list[str]:
    successful = [result for result in results if result.status == "ok" and _valid_metric(result.metrics.get(metric))]
    successful.sort(key=lambda item: item.metrics[metric])
    lines = []
    for position, result in enumerate(successful[:top_n], start=1):
        lines.append(
            f"{position}. {result.model_name}: {metric}={result.metrics[metric]:.4f}, "
            f"rmse={result.metrics.get('rmse', math.nan):.4f}"
        )
    return lines


def best_result_row(
    series_id: str,
    series_slug: str,
    results: list[EvaluationResult],
    metric: str,
    mode: str,
) -> dict[str, float | str] | None:
    best = _pick_best(results, metric)
    if best is None:
        return None
    row: dict[str, float | str] = {
        "series_id": series_id,
        "series_slug": series_slug,
        "mode": mode,
        "split_name": best.split_name,
        "model_name": best.model_name,
        "status": best.status,
        "fit_seconds": best.fit_seconds,
        "predict_seconds": best.predict_seconds,
        "composite_rank": best.composite_rank if best.composite_rank is not None else float("nan"),
    }
    row.update(best.metrics)
    return row


def load_benchmark_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def best_result_row_from_payload(payload: dict, key: str, metric: str, mode: str) -> dict[str, float | str] | None:
    candidates = [
        item
        for item in payload.get(key, [])
        if item.get("status") == "ok" and _valid_metric(item.get("metrics", {}).get(metric))
    ]
    if not candidates:
        return None
    best = min(candidates, key=lambda item: item["metrics"][metric])
    row: dict[str, float | str] = {
        "series_id": payload["series_id"],
        "series_slug": payload.get("series_slug", payload["series_id"].lower()),
        "mode": mode,
        "split_name": best.get("split_name", ""),
        "model_name": best["model_name"],
        "status": best["status"],
        "fit_seconds": best.get("fit_seconds", 0.0),
        "predict_seconds": best.get("predict_seconds", 0.0),
        "composite_rank": best.get("composite_rank"),
    }
    row.update(best["metrics"])
    return row


def _apply_composite_ranks(results: list[EvaluationResult]) -> None:
    metrics_to_rank = ("smape", "mase", "rmse", "wape")
    valid_results = [result for result in results if result.status == "ok"]
    if not valid_results:
        return

    rank_buckets: dict[str, list[tuple[EvaluationResult, float]]] = {}
    for metric in metrics_to_rank:
        metric_results = [
            (result, result.metrics.get(metric, float("nan")))
            for result in valid_results
            if _valid_metric(result.metrics.get(metric))
        ]
        metric_results.sort(key=lambda item: item[1])
        rank_buckets[metric] = metric_results

    for result in valid_results:
        ranks = []
        for metric in metrics_to_rank:
            ordered = rank_buckets.get(metric, [])
            for position, (candidate, _) in enumerate(ordered, start=1):
                if candidate.model_name == result.model_name:
                    ranks.append(position)
                    break
        if ranks:
            result.composite_rank = float(sum(ranks) / len(ranks))

    valid_results.sort(key=lambda item: item.composite_rank or float("inf"))


def _pick_best(results: list[EvaluationResult], metric: str) -> EvaluationResult | None:
    candidates = [result for result in results if result.status == "ok" and _valid_metric(result.metrics.get(metric))]
    if not candidates:
        return None
    return min(candidates, key=lambda item: item.metrics[metric])


def _spec_by_name(specs: Iterable[ModelSpec], model_name: str) -> ModelSpec:
    for spec in specs:
        if spec.name == model_name:
            return spec
    raise KeyError(f"Unknown model spec: {model_name}")


def _evaluation_result_to_dict(result: EvaluationResult) -> dict:
    return {
        "model_name": result.model_name,
        "mode": result.mode,
        "split_name": result.split_name,
        "status": result.status,
        "metrics": result.metrics,
        "fit_seconds": result.fit_seconds,
        "predict_seconds": result.predict_seconds,
        "predictions": result.predictions,
        "actual": result.actual,
        "forecast_index": result.forecast_index,
        "composite_rank": result.composite_rank,
    }


def _valid_metric(value: float | None) -> bool:
    return value is not None and not math.isnan(value) and not math.isinf(value)

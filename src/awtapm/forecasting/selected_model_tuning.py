from __future__ import annotations

import json
import time
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from awtapm.forecasting.base import BaseForecaster, ForecastingError
from awtapm.forecasting.benchmark import build_series_split
from awtapm.forecasting.classical import _seasonal_period
from awtapm.forecasting.frequency import FrequencyInfo, one_year_horizon
from awtapm.forecasting.metrics import compute_metrics
from awtapm.forecasting.ml import LagRegressorForecaster


@dataclass(frozen=True, slots=True)
class SelectedModelTuningConfig:
    tuning_patience: int = 4
    tuning_min_improvement: float = 1e-3


@dataclass(frozen=True, slots=True)
class SelectedModelCandidate:
    model_name: str
    lags: int | None = None
    alpha: float | None = None
    l1_ratio: float | None = None
    arima_order: tuple[int, int, int] | None = None
    seasonal_order: tuple[int, int, int, int] | None = None
    maxiter: int | None = None


@dataclass(frozen=True, slots=True)
class SelectedModelTrialRecord:
    model_name: str
    trial_number: int
    status: str
    primary_metric_name: str
    primary_metric_value: float
    smape: float
    rmse: float
    mape: float
    mase: float
    wape: float
    median_absolute_error: float
    directional_accuracy: float
    fit_seconds: float
    predict_seconds: float
    lags: int | None
    alpha: float | None
    l1_ratio: float | None
    arima_order: str
    seasonal_order: str
    maxiter: int | None
    stop_reason: str
    notes: str


class _ArimaOrderForecaster(BaseForecaster):
    name = "best_arima"

    def __init__(self, order: tuple[int, int, int]) -> None:
        self.order = order

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "_ArimaOrderForecaster":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = ARIMA(
                series,
                order=self.order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit()
        return self

    def predict(self, horizon: int) -> list[float]:
        return [float(value) for value in np.asarray(self.model.forecast(horizon), dtype=float)]


class _SarimaOrderForecaster(BaseForecaster):
    name = "best_sarima"

    def __init__(self, order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int], maxiter: int = 50) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.maxiter = maxiter

    def fit(self, series: pd.Series, frequency: FrequencyInfo) -> "_SarimaOrderForecaster":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = SARIMAX(
                series,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
                simple_differencing=True,
            ).fit(disp=False, maxiter=self.maxiter)
        return self

    def predict(self, horizon: int) -> list[float]:
        return [float(value) for value in np.asarray(self.model.forecast(horizon), dtype=float)]


def tune_selected_models(
    *,
    series: pd.Series,
    frequency: FrequencyInfo,
    tuning_config: SelectedModelTuningConfig | None = None,
    primary_metric: str = "smape",
    max_configs_per_model: int = 12,
    model_names: list[str] | None = None,
) -> list[SelectedModelTrialRecord]:
    resolved_config = tuning_config or SelectedModelTuningConfig()
    resolved_model_names = [name.lower() for name in (model_names or ["lasso_lags", "elastic_net_lags", "best_arima", "best_sarima"])]
    one_year = one_year_horizon(frequency)
    split = build_series_split(
        series=series,
        frequency=frequency,
        test_horizon=one_year * 2,
        validation_horizon=one_year * 2,
    )

    all_records: list[SelectedModelTrialRecord] = []
    seasonal_period = _seasonal_period(split.train, frequency)
    for model_name in resolved_model_names:
        candidates = build_selected_model_tuning_candidates(
            model_name=model_name,
            seasonal_period=seasonal_period,
            max_configs=max_configs_per_model,
        )
        if not candidates:
            continue

        best_metric_value = float("inf")
        trials_without_improvement = 0
        for trial_number, candidate in enumerate(candidates, start=1):
            fit_seconds = 0.0
            predict_seconds = 0.0
            stop_reason = ""
            try:
                model = _build_candidate_model(candidate)
                fit_started = time.perf_counter()
                model.fit(split.train, frequency)
                fit_seconds = time.perf_counter() - fit_started

                predict_started = time.perf_counter()
                predictions = np.asarray(model.predict(len(split.validation)), dtype=float)
                predict_seconds = time.perf_counter() - predict_started

                previous_values = np.concatenate(([float(split.train.iloc[-1])], split.validation.to_numpy(dtype=float)[:-1]))
                metrics = compute_metrics(
                    actual=split.validation.to_numpy(dtype=float),
                    predicted=predictions,
                    train_values=split.train.to_numpy(dtype=float),
                    previous_values=previous_values,
                )
                metric_value = float(metrics[primary_metric])
                record = SelectedModelTrialRecord(
                    model_name=model_name,
                    trial_number=trial_number,
                    status="ok",
                    primary_metric_name=primary_metric,
                    primary_metric_value=metric_value,
                    smape=float(metrics["smape"]),
                    rmse=float(metrics["rmse"]),
                    mape=float(metrics["mape"]),
                    mase=float(metrics["mase"]),
                    wape=float(metrics["wape"]),
                    median_absolute_error=float(metrics["median_absolute_error"]),
                    directional_accuracy=float(metrics["directional_accuracy"]),
                    fit_seconds=fit_seconds,
                    predict_seconds=predict_seconds,
                    lags=candidate.lags,
                    alpha=candidate.alpha,
                    l1_ratio=candidate.l1_ratio,
                    arima_order=_format_tuple(candidate.arima_order),
                    seasonal_order=_format_tuple(candidate.seasonal_order),
                    maxiter=candidate.maxiter,
                    stop_reason=stop_reason,
                    notes="",
                )
                if metric_value < (best_metric_value - resolved_config.tuning_min_improvement):
                    best_metric_value = metric_value
                    trials_without_improvement = 0
                else:
                    trials_without_improvement += 1
            except Exception as exc:
                metric_value = float("inf")
                trials_without_improvement += 1
                notes = str(exc) if isinstance(exc, ForecastingError) else f"{type(exc).__name__}: {exc}"
                record = SelectedModelTrialRecord(
                    model_name=model_name,
                    trial_number=trial_number,
                    status="failed",
                    primary_metric_name=primary_metric,
                    primary_metric_value=metric_value,
                    smape=float("nan"),
                    rmse=float("nan"),
                    mape=float("nan"),
                    mase=float("nan"),
                    wape=float("nan"),
                    median_absolute_error=float("nan"),
                    directional_accuracy=float("nan"),
                    fit_seconds=fit_seconds,
                    predict_seconds=predict_seconds,
                    lags=candidate.lags,
                    alpha=candidate.alpha,
                    l1_ratio=candidate.l1_ratio,
                    arima_order=_format_tuple(candidate.arima_order),
                    seasonal_order=_format_tuple(candidate.seasonal_order),
                    maxiter=candidate.maxiter,
                    stop_reason=stop_reason,
                    notes=notes,
                )

            if trials_without_improvement >= resolved_config.tuning_patience:
                record = replace(record, stop_reason="no_tuning_improvement")
                all_records.append(record)
                break

            all_records.append(record)

    all_records.sort(key=lambda item: (item.primary_metric_value, item.rmse, item.fit_seconds, item.predict_seconds))
    return all_records


def build_selected_model_tuning_candidates(
    *,
    model_name: str,
    seasonal_period: int | None,
    max_configs: int,
) -> list[SelectedModelCandidate]:
    if max_configs < 1:
        raise ValueError("max_configs must be at least 1.")

    resolved_name = model_name.lower()
    candidates: list[SelectedModelCandidate] = []
    if resolved_name == "lasso_lags":
        for lags in range(6, 25, 6):
            for alpha in (0.001, 0.005, 0.01, 0.05, 0.1):
                candidates.append(SelectedModelCandidate(model_name=resolved_name, lags=lags, alpha=alpha))
                if len(candidates) >= max_configs:
                    return candidates
    elif resolved_name == "elastic_net_lags":
        for lags in range(6, 25, 6):
            for alpha in (0.001, 0.01, 0.05):
                for l1_ratio in (0.2, 0.5, 0.8):
                    candidates.append(
                        SelectedModelCandidate(
                            model_name=resolved_name,
                            lags=lags,
                            alpha=alpha,
                            l1_ratio=l1_ratio,
                        )
                    )
                    if len(candidates) >= max_configs:
                        return candidates
    elif resolved_name == "best_arima":
        for p in range(0, 3):
            for d in range(1, 3):
                for q in range(0, 3):
                    candidates.append(
                        SelectedModelCandidate(
                            model_name=resolved_name,
                            arima_order=(p, d, q),
                        )
                    )
                    if len(candidates) >= max_configs:
                        return candidates
    elif resolved_name == "best_sarima":
        if seasonal_period is None:
            return []
        for p in range(0, 2):
            for d in range(1, 2):
                for q in range(0, 2):
                    for seasonal_p in range(0, 2):
                        for seasonal_q in range(0, 2):
                            candidates.append(
                                SelectedModelCandidate(
                                    model_name=resolved_name,
                                    arima_order=(p, d, q),
                                    seasonal_order=(seasonal_p, 1, seasonal_q, seasonal_period),
                                    maxiter=50,
                                )
                            )
                            if len(candidates) >= max_configs:
                                return candidates
    return candidates


def save_selected_model_tuning_results(
    records: list[SelectedModelTrialRecord],
    output_dir: Path,
    top_n: int = 5,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_trials_csv = output_dir / "all_trials.csv"
    all_trials_json = output_dir / "all_trials.json"
    top_trials_csv = output_dir / f"top_{top_n}_trials.csv"
    top_trials_json = output_dir / f"top_{top_n}_trials.json"
    summary_json = output_dir / "tuning_summary.json"

    payload = [asdict(record) for record in records]
    frame = pd.DataFrame(payload)
    frame.to_csv(all_trials_csv, index=False)
    all_trials_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    successful_payload = [item for item in payload if item["status"] == "ok"]
    top_payload = successful_payload[:top_n]
    pd.DataFrame(top_payload).to_csv(top_trials_csv, index=False)
    top_trials_json.write_text(json.dumps(top_payload, indent=2), encoding="utf-8")

    models = sorted({record.model_name for record in records})
    summary_payload = {
        "trial_count": len(records),
        "successful_trial_count": sum(1 for record in records if record.status == "ok"),
        "failed_trial_count": sum(1 for record in records if record.status != "ok"),
        "models": models,
        "stop_triggered_trial_count": sum(1 for record in records if record.stop_reason == "no_tuning_improvement"),
        "best_trials_by_model": {
            model_name: asdict(model_records[0])
            for model_name in models
            for model_records in [[record for record in records if record.model_name == model_name and record.status == "ok"]]
            if model_records
        },
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return {
        "all_trials_csv": all_trials_csv,
        "all_trials_json": all_trials_json,
        "top_trials_csv": top_trials_csv,
        "top_trials_json": top_trials_json,
        "summary_json": summary_json,
    }


def _build_candidate_model(candidate: SelectedModelCandidate) -> BaseForecaster:
    if candidate.model_name == "lasso_lags":
        return LagRegressorForecaster(
            estimator=Lasso(alpha=candidate.alpha or 0.01, max_iter=5000),
            name="lasso_lags",
            scaled=True,
            lags=candidate.lags,
        )
    if candidate.model_name == "elastic_net_lags":
        return LagRegressorForecaster(
            estimator=ElasticNet(
                alpha=candidate.alpha or 0.01,
                l1_ratio=candidate.l1_ratio or 0.5,
                max_iter=5000,
                random_state=42,
            ),
            name="elastic_net_lags",
            scaled=True,
            lags=candidate.lags,
        )
    if candidate.model_name == "best_arima":
        if candidate.arima_order is None:
            raise ValueError("ARIMA candidate is missing arima_order.")
        return _ArimaOrderForecaster(order=candidate.arima_order)
    if candidate.model_name == "best_sarima":
        if candidate.arima_order is None or candidate.seasonal_order is None:
            raise ValueError("SARIMA candidate is missing order or seasonal_order.")
        return _SarimaOrderForecaster(
            order=candidate.arima_order,
            seasonal_order=candidate.seasonal_order,
            maxiter=candidate.maxiter or 50,
        )
    raise KeyError(f"Unsupported selected tuning model: {candidate.model_name}")


def _format_tuple(value: tuple[int, ...] | None) -> str:
    return "" if value is None else str(tuple(int(item) for item in value))

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from awtapm.forecasting.benchmark import build_series_split
from awtapm.forecasting.bilstm import BiLSTMForecaster
from awtapm.forecasting.deep_common import DeepModelConfig
from awtapm.forecasting.frequency import FrequencyInfo, one_year_horizon
from awtapm.forecasting.lstm import LSTMForecaster
from awtapm.forecasting.metrics import compute_metrics


@dataclass(frozen=True, slots=True)
class DeepTrialRecord:
    model_name: str
    trial_number: int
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
    best_validation_loss: float
    epochs_trained: int
    hidden_size: int
    num_layers: int
    dense_units: int
    dropout: float
    epochs: int
    batch_size: int
    learning_rate: float
    patience: int
    validation_fraction: float
    gradient_clip_norm: float
    lags: int | None
    weight_decay: float
    early_stopped: bool
    stop_reason: str


def build_deep_tuning_candidates(base_config: DeepModelConfig, max_configs: int = 12) -> list[DeepModelConfig]:
    if max_configs < 1:
        raise ValueError("max_configs must be at least 1.")

    hidden_sizes = _unique_ints([max(8, base_config.hidden_size // 2), base_config.hidden_size, base_config.hidden_size * 2])
    num_layers_values = _unique_ints([max(1, base_config.num_layers - 1), base_config.num_layers, base_config.num_layers + 1])
    dense_units_values = _unique_ints([max(4, base_config.dense_units // 2), base_config.dense_units, base_config.dense_units * 2])
    dropout_values = _unique_floats([max(0.05, base_config.dropout - 0.1), base_config.dropout, min(0.4, base_config.dropout + 0.1)])
    learning_rates = _unique_floats([base_config.learning_rate / 2.0, base_config.learning_rate, base_config.learning_rate * 2.0])
    epoch_values = _unique_ints([base_config.epochs, int(round(base_config.epochs * 1.5))])

    candidates: list[DeepModelConfig] = []
    for hidden_size in hidden_sizes:
        for num_layers in num_layers_values:
            for dense_units in dense_units_values:
                for dropout in dropout_values:
                    for learning_rate in learning_rates:
                        for epochs in epoch_values:
                            candidates.append(
                                DeepModelConfig(
                                    hidden_size=hidden_size,
                                    num_layers=num_layers,
                                    dense_units=dense_units,
                                    dropout=dropout,
                                    epochs=max(2, epochs),
                                    batch_size=base_config.batch_size,
                                    learning_rate=learning_rate,
                                    patience=base_config.patience,
                                    validation_fraction=base_config.validation_fraction,
                                    gradient_clip_norm=base_config.gradient_clip_norm,
                                    lags=base_config.lags,
                                    weight_decay=base_config.weight_decay,
                                    early_stopping_min_delta=base_config.early_stopping_min_delta,
                                    tuning_patience=base_config.tuning_patience,
                                    tuning_min_improvement=base_config.tuning_min_improvement,
                                )
                            )
                            if len(candidates) >= max_configs:
                                return candidates
    return candidates


def tune_deep_models(
    *,
    series: pd.Series,
    frequency: FrequencyInfo,
    base_config: DeepModelConfig,
    primary_metric: str = "smape",
    max_configs_per_model: int = 12,
    model_names: list[str] | None = None,
) -> list[DeepTrialRecord]:
    resolved_model_names = [name.lower() for name in (model_names or ["lstm", "bilstm"])]
    candidates = build_deep_tuning_candidates(base_config=base_config, max_configs=max_configs_per_model)
    one_year = one_year_horizon(frequency)
    split = build_series_split(
        series=series,
        frequency=frequency,
        test_horizon=one_year * 2,
        validation_horizon=one_year * 2,
    )

    model_map = {
        "lstm": LSTMForecaster,
        "bilstm": BiLSTMForecaster,
    }
    records: list[DeepTrialRecord] = []
    for model_name in resolved_model_names:
        model_cls = model_map.get(model_name)
        if model_cls is None:
            continue
        best_metric_value = float("inf")
        trials_without_improvement = 0
        for trial_number, candidate in enumerate(candidates, start=1):
            fit_started = time.perf_counter()
            model = model_cls(config=candidate, random_state=42 + trial_number)
            model.fit(split.train, frequency)
            fit_seconds = time.perf_counter() - fit_started

            predictions = np.asarray(model.predict(len(split.validation)), dtype=float)
            previous_values = np.concatenate(([float(split.train.iloc[-1])], split.validation.to_numpy(dtype=float)[:-1]))
            metrics = compute_metrics(
                actual=split.validation.to_numpy(dtype=float),
                predicted=predictions,
                train_values=split.train.to_numpy(dtype=float),
                previous_values=previous_values,
            )
            metric_value = float(metrics[primary_metric])
            records.append(
                DeepTrialRecord(
                    model_name=model_name,
                    trial_number=trial_number,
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
                    best_validation_loss=float(getattr(model, "best_validation_loss", float("nan"))),
                    epochs_trained=int(getattr(model, "epochs_trained", 0)),
                    hidden_size=candidate.hidden_size,
                    num_layers=candidate.num_layers,
                    dense_units=candidate.dense_units,
                    dropout=candidate.dropout,
                    epochs=candidate.epochs,
                    batch_size=candidate.batch_size,
                    learning_rate=candidate.learning_rate,
                    patience=candidate.patience,
                    validation_fraction=candidate.validation_fraction,
                    gradient_clip_norm=candidate.gradient_clip_norm,
                    lags=candidate.lags,
                    weight_decay=candidate.weight_decay,
                    early_stopped=bool(getattr(model, "early_stopped", False)),
                    stop_reason=str(getattr(model, "stop_reason", "")),
                )
            )
            if metric_value < (best_metric_value - base_config.tuning_min_improvement):
                best_metric_value = metric_value
                trials_without_improvement = 0
            else:
                trials_without_improvement += 1
                if trials_without_improvement >= base_config.tuning_patience:
                    break

    records.sort(key=lambda item: (item.primary_metric_value, item.rmse, item.best_validation_loss, item.fit_seconds))
    return records


def save_deep_tuning_results(records: list[DeepTrialRecord], output_dir: Path, top_n: int = 5) -> dict[str, Path]:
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

    top_payload = payload[:top_n]
    pd.DataFrame(top_payload).to_csv(top_trials_csv, index=False)
    top_trials_json.write_text(json.dumps(top_payload, indent=2), encoding="utf-8")
    summary_payload = {
        "trial_count": len(records),
        "models": sorted({record.model_name for record in records}),
        "early_stopped_trial_count": sum(1 for record in records if record.early_stopped),
        "best_trials_by_model": {
            model_name: asdict(model_records[0])
            for model_name in sorted({record.model_name for record in records})
            for model_records in [[record for record in records if record.model_name == model_name]]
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


def _unique_ints(values: list[int]) -> list[int]:
    result: list[int] = []
    for value in values:
        normalized = int(value)
        if normalized not in result:
            result.append(normalized)
    return result


def _unique_floats(values: list[float]) -> list[float]:
    result: list[float] = []
    for value in values:
        normalized = round(float(value), 6)
        if normalized not in result:
            result.append(normalized)
    return result

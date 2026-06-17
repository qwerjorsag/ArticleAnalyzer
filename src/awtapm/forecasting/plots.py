from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from awtapm.forecasting.benchmark import BenchmarkResult, EvaluationResult


def export_benchmark_plots(result: BenchmarkResult, full_series: pd.Series, output_dir: Path) -> dict[str, int]:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    created = 0

    plot_groups = [
        ("validation", "whole_year", result.validation_direct_results),
        ("validation", "periodic_year", result.validation_rolling_results),
        ("test", "whole_year", result.direct_results),
        ("test", "periodic_year", result.rolling_results),
    ]

    for split_name, mode, results in plot_groups:
        stage_dir = plots_dir / f"{split_name}_{mode}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        history, holdout = _series_for_stage(result=result, full_series=full_series, split_name=split_name)
        for evaluation in results:
            if evaluation.status != "ok" or not evaluation.predictions:
                continue
            chart_path = stage_dir / f"{evaluation.model_name}.png"
            _plot_single_model(
                chart_path=chart_path,
                result=result,
                evaluation=evaluation,
                history=history,
                actual=holdout,
            )
            created += 1

    return {"plots_created": created}


def _series_for_stage(result: BenchmarkResult, full_series: pd.Series, split_name: str) -> tuple[pd.Series, pd.Series]:
    train = full_series.iloc[: result.train_size]
    validation_start = result.train_size
    validation_end = validation_start + result.validation_size
    validation = full_series.iloc[validation_start:validation_end]
    test = full_series.iloc[validation_end: validation_end + result.test_size]

    if split_name == "validation":
        return train, validation
    return pd.concat([train, validation]), test


def _plot_single_model(
    chart_path: Path,
    result: BenchmarkResult,
    evaluation: EvaluationResult,
    history: pd.Series,
    actual: pd.Series,
) -> None:
    prediction_index = pd.to_datetime(evaluation.forecast_index)
    predicted = pd.Series(evaluation.predictions, index=prediction_index, name="prediction")
    context_tail = history.tail(min(len(history), max(len(actual) * 3, 24)))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(context_tail.index, context_tail.values, label="history", color="#4b5563", linewidth=1.5)
    ax.plot(actual.index, actual.values, label="actual", color="#1d4ed8", linewidth=2.2)
    ax.plot(predicted.index, predicted.values, label="predicted", color="#dc2626", linewidth=2.0, linestyle="--")

    ax.set_title(
        f"{result.series_title}\n{evaluation.split_name} | {evaluation.mode} | {evaluation.model_name}",
        fontsize=12,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Price / Index")
    ax.grid(True, alpha=0.25)
    ax.legend()

    metric_text = (
        f"sMAPE={evaluation.metrics.get('smape', float('nan')):.4f}\n"
        f"RMSE={evaluation.metrics.get('rmse', float('nan')):.4f}"
    )
    ax.text(
        0.99,
        0.02,
        metric_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#d1d5db"},
    )

    fig.tight_layout()
    fig.savefig(chart_path, dpi=160)
    plt.close(fig)

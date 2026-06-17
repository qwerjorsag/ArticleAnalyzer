from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core import (
    DEFAULT_SCORE_FILENAME,
    aggregate_scores_by_target_month,
    monthly_target_months,
    read_jsonl,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from awtapm.data.loader import load_fred_csv
from awtapm.forecasting.benchmark import build_series_split
from awtapm.forecasting.frequency import default_rolling_step, one_year_horizon
from awtapm.forecasting.metrics import compute_metrics


DEFAULT_SERIES_PATH = PROJECT_ROOT / "onlyOne" / "onlyOne" / "raw_data" / "fred" / "brent_crude" / "series.csv"
DEFAULT_BILSTM_SUMMARY = PROJECT_ROOT / "onlyOne" / "onlyOne" / "bilstm_gpu" / "summary.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "onlyOne" / "bilstmandtextpredictioncombination" / "artifacts"
DEFAULT_SCORE_PATH = DEFAULT_OUTPUT_DIR / DEFAULT_SCORE_FILENAME
FEATURE_COLUMNS = [
    "relevant_article_count",
    "weighted_relevance",
    "relevance_mean",
    "relevance_max",
    "direction_mean",
    "direction_abs_mean",
    "bullish_article_count",
    "bearish_article_count",
    "neutral_article_count",
    "avg_confidence",
    "supply_risk_mean",
    "demand_risk_mean",
    "geopolitical_tension_mean",
    "opec_signal_mean",
    "shipping_disruption_mean",
    "sanctions_signal_mean",
    "usd_macro_pressure_mean",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine Brent BiLSTM predictions with Llama-derived headline features.")
    parser.add_argument("--series-path", default=str(DEFAULT_SERIES_PATH), help="Path to Brent FRED CSV.")
    parser.add_argument("--headline-scores-path", default=str(DEFAULT_SCORE_PATH), help="Path to headline score JSONL.")
    parser.add_argument("--bilstm-summary-path", default=str(DEFAULT_BILSTM_SUMMARY), help="Path to the BiLSTM summary.json.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for combination artifacts.")
    parser.add_argument("--horizon", type=int, default=24, help="Test horizon. Default: 24")
    parser.add_argument("--validation-horizon", type=int, default=24, help="Validation horizon. Default: 24")
    parser.add_argument("--rolling-step", type=int, default=1, help="Rolling step for periodic BiLSTM. Default: 1")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback for BiLSTM evaluation.")
    parser.add_argument("--minimum-relevance", type=int, default=1, help="Minimum headline relevance to keep in monthly aggregation.")
    parser.add_argument("--alpha-min-exp", type=float, default=-3.0, help="Lower exponent for Ridge alpha grid. Default: -3")
    parser.add_argument("--alpha-max-exp", type=float, default=3.0, help="Upper exponent for Ridge alpha grid. Default: 3")
    parser.add_argument("--alpha-count", type=int, default=25, help="Number of Ridge alphas. Default: 25")
    return parser.parse_args()


def build_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("combine_bilstm_and_text_predictions")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(output_dir / "combination.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def import_bilstm_module():
    script_path = PROJECT_ROOT / "onlyOne" / "onlyOne" / "train_bilstm_brent_gpu.py"
    spec = importlib.util.spec_from_file_location("train_bilstm_brent_gpu_runtime", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load BiLSTM script from {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_best_bilstm_config(summary_path: Path, bilstm_module):
    if not summary_path.exists():
        raise FileNotFoundError(f"BiLSTM summary file does not exist: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config_payload = summary.get("best_trial", {}).get("config")
    if not isinstance(config_payload, dict):
        raise ValueError(f"Missing best_trial.config in {summary_path}")
    return bilstm_module.SweepConfig(**config_payload)


def build_evaluation_frame(evaluation, *, split_name: str) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(evaluation.forecast_index),
            "actual_value": evaluation.actual,
            "bilstm_prediction": evaluation.predictions,
            "split_name": split_name,
        }
    )
    frame["bilstm_residual"] = frame["actual_value"] - frame["bilstm_prediction"]
    return frame


def fit_residual_model(*, train_frame: pd.DataFrame, logger: logging.Logger, alpha_min_exp: float, alpha_max_exp: float, alpha_count: int):
    alphas = np.logspace(alpha_min_exp, alpha_max_exp, alpha_count)
    logger.info("Training Ridge residual model on %s monthly rows.", len(train_frame))
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=alphas)),
        ]
    )
    model.fit(train_frame[FEATURE_COLUMNS], train_frame["bilstm_residual"])
    return model


def compute_prediction_metrics(frame: pd.DataFrame, prediction_column: str, *, train_values: np.ndarray) -> dict[str, float]:
    actual = frame["actual_value"].to_numpy(dtype=float)
    predicted = frame[prediction_column].to_numpy(dtype=float)
    previous_values = np.concatenate(([float(train_values[-1])], actual[:-1]))
    return compute_metrics(
        actual=actual,
        predicted=predicted,
        train_values=train_values.astype(float),
        previous_values=previous_values,
    )


def ridge_coefficients(model: Pipeline) -> pd.DataFrame:
    ridge = model.named_steps["ridge"]
    coefficients = ridge.coef_
    return pd.DataFrame({"feature": FEATURE_COLUMNS, "coefficient": coefficients}).sort_values(
        "coefficient",
        ascending=False,
    )


def write_summary_markdown(
    *,
    output_path: Path,
    summary_payload: dict[str, Any],
    coefficient_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
) -> None:
    top_positive = coefficient_frame.head(5)
    top_negative = coefficient_frame.tail(5).sort_values("coefficient")
    strongest_months = test_frame.reindex(test_frame["text_correction"].abs().sort_values(ascending=False).index).head(5)

    lines = [
        "# BiLSTM + Text Combination Summary",
        "",
        "## Setup",
        "",
        f"- Series: `{summary_payload['series_id']}`",
        f"- Device: `{summary_payload['device']}`",
        f"- Horizon: `{summary_payload['horizon']}`",
        f"- Validation horizon: `{summary_payload['validation_horizon']}`",
        f"- Rolling step: `{summary_payload['rolling_step']}`",
        f"- Headline scoring model: `{summary_payload['headline_scoring_model']}`",
        "",
        "## Coverage",
        "",
        f"- Scored article records in file: `{summary_payload['article_score_record_count']}`",
        f"- Relevant article rows used in monthly aggregation: `{summary_payload['relevant_article_record_count']}`",
        f"- Validation rows for residual model: `{summary_payload['validation_rows']}`",
        f"- Test rows for evaluation: `{summary_payload['test_rows']}`",
        "",
        "## Metrics",
        "",
        "### Validation",
        "",
        f"- BiLSTM sMAPE: `{summary_payload['validation_metrics_bilstm']['smape']:.4f}`",
        f"- Combined sMAPE: `{summary_payload['validation_metrics_combined']['smape']:.4f}`",
        f"- BiLSTM RMSE: `{summary_payload['validation_metrics_bilstm']['rmse']:.4f}`",
        f"- Combined RMSE: `{summary_payload['validation_metrics_combined']['rmse']:.4f}`",
        "",
        "### Test",
        "",
        f"- BiLSTM sMAPE: `{summary_payload['test_metrics_bilstm']['smape']:.4f}`",
        f"- Combined sMAPE: `{summary_payload['test_metrics_combined']['smape']:.4f}`",
        f"- BiLSTM RMSE: `{summary_payload['test_metrics_bilstm']['rmse']:.4f}`",
        f"- Combined RMSE: `{summary_payload['test_metrics_combined']['rmse']:.4f}`",
        "",
        "## Learned Correction Coefficients",
        "",
        f"- Ridge alpha: `{summary_payload['ridge_alpha']}`",
        "",
        "### Top Positive Drivers",
        "",
    ]
    lines.extend(f"- `{row.feature}`: `{row.coefficient:.6f}`" for row in top_positive.itertuples(index=False))
    lines.extend(["", "### Top Negative Drivers", ""])
    lines.extend(f"- `{row.feature}`: `{row.coefficient:.6f}`" for row in top_negative.itertuples(index=False))
    lines.extend(["", "## Strongest Text Corrections on Test", ""])
    for row in strongest_months.itertuples(index=False):
        lines.extend(
            [
                f"- `{pd.Timestamp(row.date).strftime('%Y-%m-%d')}` correction=`{row.text_correction:.4f}` "
                f"combined=`{row.combined_prediction:.4f}` bilstm=`{row.bilstm_prediction:.4f}`",
                f"  - top_headlines: {row.top_headlines or 'n/a'}",
            ]
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    logger = build_logger(output_dir)
    logger.info("Starting BiLSTM + text combination run.")

    bilstm_module = import_bilstm_module()
    torch = bilstm_module._import_torch()
    device = bilstm_module._resolve_device(torch=torch, allow_cpu=args.allow_cpu)
    logger.info("Resolved torch device=%s", device)

    record = load_fred_csv(Path(args.series_path))
    resolved_horizon = args.horizon or (one_year_horizon(record.frequency) * 2)
    resolved_validation_horizon = args.validation_horizon or (one_year_horizon(record.frequency) * 2)
    resolved_rolling_step = args.rolling_step or default_rolling_step(record.frequency)
    split = build_series_split(
        series=record.series,
        frequency=record.frequency,
        test_horizon=resolved_horizon,
        validation_horizon=resolved_validation_horizon,
    )
    logger.info(
        "Brent split: train=%s validation=%s test=%s",
        len(split.train),
        len(split.validation),
        len(split.test),
    )

    best_config = load_best_bilstm_config(Path(args.bilstm_summary_path), bilstm_module)
    logger.info(
        "Loaded best BiLSTM config: window=%s hidden=%s layers=%s batch=%s lr=%s",
        best_config.window,
        best_config.hidden_size,
        best_config.num_layers,
        best_config.batch_size,
        best_config.learning_rate,
    )

    logger.info("Running BiLSTM periodic validation forecast.")
    validation_eval = bilstm_module.evaluate_periodic_year(
        torch=torch,
        device=device,
        config=best_config,
        train_series=split.train,
        holdout_series=split.validation,
        rolling_step=resolved_rolling_step,
        seed=1042,
    )
    logger.info("Running BiLSTM periodic test forecast.")
    test_eval = bilstm_module.evaluate_periodic_year(
        torch=torch,
        device=device,
        config=best_config,
        train_series=pd.concat([split.train, split.validation]),
        holdout_series=split.test,
        rolling_step=resolved_rolling_step,
        seed=2042,
    )

    score_path = Path(args.headline_scores_path)
    if not score_path.exists():
        raise FileNotFoundError(f"Headline score file does not exist: {score_path}")
    logger.info("Loading headline scores from %s", score_path)
    score_records = read_jsonl(score_path)
    target_months = monthly_target_months(split.validation.index, split.test.index)
    feature_frame = aggregate_scores_by_target_month(
        score_records,
        target_months,
        minimum_relevance=args.minimum_relevance,
    )
    logger.info("Built monthly text feature frame with %s rows.", len(feature_frame))

    validation_frame = build_evaluation_frame(validation_eval, split_name="validation")
    test_frame = build_evaluation_frame(test_eval, split_name="test")
    combined_frame = pd.concat([validation_frame, test_frame], ignore_index=True)
    combined_frame["date"] = pd.to_datetime(combined_frame["date"])
    combined_frame = combined_frame.merge(feature_frame, on="date", how="left")

    validation_model_frame = combined_frame[combined_frame["split_name"] == "validation"].copy()
    test_model_frame = combined_frame[combined_frame["split_name"] == "test"].copy()

    model = fit_residual_model(
        train_frame=validation_model_frame,
        logger=logger,
        alpha_min_exp=args.alpha_min_exp,
        alpha_max_exp=args.alpha_max_exp,
        alpha_count=args.alpha_count,
    )

    validation_model_frame["text_correction"] = model.predict(validation_model_frame[FEATURE_COLUMNS])
    validation_model_frame["combined_prediction"] = (
        validation_model_frame["bilstm_prediction"] + validation_model_frame["text_correction"]
    )
    test_model_frame["text_correction"] = model.predict(test_model_frame[FEATURE_COLUMNS])
    test_model_frame["combined_prediction"] = test_model_frame["bilstm_prediction"] + test_model_frame["text_correction"]

    validation_bilstm_metrics = compute_prediction_metrics(
        validation_model_frame,
        "bilstm_prediction",
        train_values=split.train.to_numpy(dtype=float),
    )
    validation_combined_metrics = compute_prediction_metrics(
        validation_model_frame,
        "combined_prediction",
        train_values=split.train.to_numpy(dtype=float),
    )
    test_bilstm_metrics = compute_prediction_metrics(
        test_model_frame,
        "bilstm_prediction",
        train_values=pd.concat([split.train, split.validation]).to_numpy(dtype=float),
    )
    test_combined_metrics = compute_prediction_metrics(
        test_model_frame,
        "combined_prediction",
        train_values=pd.concat([split.train, split.validation]).to_numpy(dtype=float),
    )

    coefficient_frame = ridge_coefficients(model)
    ridge_alpha = float(model.named_steps["ridge"].alpha_)

    monthly_feature_summary = combined_frame[
        ["date", "split_name", *FEATURE_COLUMNS, "top_headlines"]
    ].copy()
    monthly_feature_summary.to_csv(output_dir / "monthly_text_feature_summary.csv", index=False)

    validation_model_frame[
        ["date", "actual_value", "bilstm_prediction", "combined_prediction"]
    ].to_csv(output_dir / "combined_validation_predictions.csv", index=False)
    test_model_frame[
        ["date", "actual_value", "bilstm_prediction", "combined_prediction"]
    ].to_csv(output_dir / "combined_test_predictions.csv", index=False)
    validation_model_frame.to_csv(output_dir / "combined_validation_diagnostics.csv", index=False)
    test_model_frame.to_csv(output_dir / "combined_test_diagnostics.csv", index=False)
    coefficient_frame.to_csv(output_dir / "text_correction_coefficients.csv", index=False)

    score_summary_path = score_path.with_name("headline_attribute_scores_summary.json")
    score_summary = {}
    if score_summary_path.exists():
        score_summary = json.loads(score_summary_path.read_text(encoding="utf-8"))

    summary_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "series_id": record.series_id,
        "series_title": record.title,
        "device": str(device),
        "horizon": resolved_horizon,
        "validation_horizon": resolved_validation_horizon,
        "rolling_step": resolved_rolling_step,
        "headline_score_path": str(score_path.resolve()),
        "headline_scoring_model": score_summary.get("ollama_model"),
        "article_score_record_count": len(score_records),
        "relevant_article_record_count": int(
            sum(
                1
                for item in score_records
                if item.get("llm_scored") and int(item.get("relevance_to_oil") or 0) >= args.minimum_relevance
            )
        ),
        "validation_rows": int(len(validation_model_frame)),
        "test_rows": int(len(test_model_frame)),
        "ridge_alpha": ridge_alpha,
        "validation_metrics_bilstm": validation_bilstm_metrics,
        "validation_metrics_combined": validation_combined_metrics,
        "test_metrics_bilstm": test_bilstm_metrics,
        "test_metrics_combined": test_combined_metrics,
        "best_bilstm_config": asdict(best_config),
    }
    (output_dir / "combination_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    write_summary_markdown(
        output_path=output_dir / "combination_summary.md",
        summary_payload=summary_payload,
        coefficient_frame=coefficient_frame,
        test_frame=test_model_frame,
    )
    logger.info(
        "Done. Test sMAPE bilstm=%.4f combined=%.4f",
        test_bilstm_metrics["smape"],
        test_combined_metrics["smape"],
    )


if __name__ == "__main__":
    main()

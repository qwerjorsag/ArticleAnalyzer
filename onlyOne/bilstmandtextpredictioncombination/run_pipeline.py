from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from core import DEFAULT_MODEL_NAME, DEFAULT_OLLAMA_URL
from score_headlines_with_llama import build_logger as build_scoring_logger
from score_headlines_with_llama import score_articles


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
import sys

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from awtapm.data.loader import load_fred_csv
from awtapm.forecasting.benchmark import build_series_split
from awtapm.forecasting.frequency import default_rolling_step, one_year_horizon

from combine_bilstm_and_text_predictions import main as run_combiner_main


DEFAULT_SERIES_PATH = PROJECT_ROOT / "onlyOne" / "onlyOne" / "raw_data" / "fred" / "brent_crude" / "series.csv"
DEFAULT_INPUT_PATH = PROJECT_ROOT / "onlyOne" / "articles" / "articles.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "onlyOne" / "bilstmandtextpredictioncombination" / "artifacts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run headline scoring and BiLSTM+text residual correction end to end.")
    parser.add_argument("--series-path", default=str(DEFAULT_SERIES_PATH), help="Path to Brent FRED CSV.")
    parser.add_argument("--input-path", default=str(DEFAULT_INPUT_PATH), help="Path to raw Guardian JSONL.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory for all artifacts.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Base URL for Ollama.")
    parser.add_argument("--ollama-model", default=DEFAULT_MODEL_NAME, help="Local Ollama model name.")
    parser.add_argument("--horizon", type=int, default=24, help="Test horizon. Default: 24")
    parser.add_argument("--validation-horizon", type=int, default=24, help="Validation horizon. Default: 24")
    parser.add_argument("--rolling-step", type=int, default=1, help="Rolling step for periodic BiLSTM. Default: 1")
    parser.add_argument("--resume-scores", action="store_true", help="Resume headline scoring if a score file already exists.")
    parser.add_argument("--disable-keyword-gate", action="store_true", help="Call the LLM for every candidate article in range.")
    parser.add_argument("--max-articles", type=int, default=0, help="Optional cap for new scored articles.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback in the combination step.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    logger = build_scoring_logger(output_dir)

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
    article_start = (pd.Timestamp(split.validation.index[0]) - pd.offsets.MonthBegin(1)).date().isoformat()
    article_end = (pd.Timestamp(split.test.index[-1]) - pd.offsets.MonthBegin(1)).date().isoformat()
    logger.info(
        "Scoring article window start=%s end=%s based on validation/test target months.",
        article_start,
        article_end,
    )
    score_articles(
        input_path=Path(args.input_path),
        output_dir=output_dir,
        ollama_url=args.ollama_url,
        model_name=args.ollama_model,
        start_date=article_start,
        end_date=article_end,
        disable_keyword_gate=args.disable_keyword_gate,
        max_articles=args.max_articles,
        resume=args.resume_scores,
        log_every=50,
        logger=logger,
    )

    argv_backup = sys.argv[:]
    try:
        sys.argv = [
            "combine_bilstm_and_text_predictions.py",
            "--series-path",
            str(args.series_path),
            "--headline-scores-path",
            str(output_dir / "headline_attribute_scores.jsonl"),
            "--output-dir",
            str(output_dir),
            "--horizon",
            str(resolved_horizon),
            "--validation-horizon",
            str(resolved_validation_horizon),
            "--rolling-step",
            str(resolved_rolling_step),
        ]
        if args.allow_cpu:
            sys.argv.append("--allow-cpu")
        run_combiner_main()
    finally:
        sys.argv = argv_backup


if __name__ == "__main__":
    main()

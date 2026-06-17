from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from core import (
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_URL,
    DEFAULT_SCORE_FILENAME,
    EXCLUDED_TYPES,
    article_key,
    iso_month,
    load_scored_article_keys,
    month_start_from_datetime,
    next_month_start,
    parse_iso_datetime,
    passes_keyword_gate,
    validate_attribute_payload,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "onlyOne" / "articles" / "articles.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "onlyOne" / "bilstmandtextpredictioncombination" / "artifacts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score Guardian headlines with a local Llama model served by Ollama.")
    parser.add_argument("--input-path", default=str(DEFAULT_INPUT_PATH), help="Path to raw Guardian articles JSONL.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for score artifacts.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Base URL for Ollama. Default: http://localhost:11434")
    parser.add_argument("--ollama-model", default=DEFAULT_MODEL_NAME, help="Local Ollama model name.")
    parser.add_argument("--start-date", default="", help="Inclusive publication date lower bound in YYYY-MM-DD.")
    parser.add_argument("--end-date", default="", help="Inclusive publication date upper bound in YYYY-MM-DD.")
    parser.add_argument("--disable-keyword-gate", action="store_true", help="Call the LLM for every candidate article in range.")
    parser.add_argument("--max-articles", type=int, default=0, help="Optional cap on how many new records to process.")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing score JSONL if present.")
    parser.add_argument("--log-every", type=int, default=50, help="Progress log interval. Default: 50")
    return parser.parse_args()


def build_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("score_headlines_with_llama")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(output_dir / "headline_scoring.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def build_prompt(*, headline: str, trail_text: str, publication_date: str) -> str:
    return f"""
You score news headlines for whether they are useful for improving a 1-month-ahead Brent crude oil forecast.
Return one JSON object only. No markdown. No extra text.

Use these exact fields and ranges:
- relevance_to_oil: integer 0..3
- supply_risk: integer -2..2
- demand_risk: integer -2..2
- geopolitical_tension: integer 0..2
- opec_signal: integer -2..2
- shipping_disruption: integer 0..2
- sanctions_signal: integer -2..2
- usd_macro_pressure: integer -2..2
- expected_1m_direction_for_brent: integer -1..1
- confidence: float 0..1

Interpretation:
- positive signed values mean upward pressure on Brent
- negative signed values mean downward pressure on Brent
- relevance_to_oil = 0 means unrelated to oil markets
- relevance_to_oil = 3 means directly about oil, crude, OPEC, sanctions on supply, shipping lanes, production, or clear energy-market stress

Score conservatively. If the headline is too generic or unrelated, set relevance_to_oil to 0 and keep the rest near 0.

Publication date: {publication_date}
Headline: {headline}
Supporting context: {trail_text}
""".strip()


def call_ollama(*, ollama_url: str, model_name: str, prompt: str, timeout_seconds: int = 120) -> dict[str, Any]:
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
            },
        },
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    payload = response.json()
    if "response" not in payload:
        raise ValueError("Ollama response does not contain a 'response' field.")
    try:
        parsed = json.loads(payload["response"])
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {payload['response']!r}") from exc
    return validate_attribute_payload(parsed)


def in_requested_range(publication_date: datetime, *, start_date: str, end_date: str) -> bool:
    publication_day = publication_date.date()
    if start_date:
        if publication_day < datetime.fromisoformat(start_date).date():
            return False
    if end_date:
        if publication_day > datetime.fromisoformat(end_date).date():
            return False
    return True


def score_articles(
    *,
    input_path: Path,
    output_dir: Path,
    ollama_url: str,
    model_name: str,
    start_date: str,
    end_date: str,
    disable_keyword_gate: bool,
    max_articles: int,
    resume: bool,
    log_every: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / DEFAULT_SCORE_FILENAME
    summary_path = output_dir / "headline_attribute_scores_summary.json"
    already_scored = load_scored_article_keys(score_path) if resume else set()
    write_mode = "a" if resume and score_path.exists() else "w"

    total_records = 0
    in_range_records = 0
    filtered_by_type = 0
    duplicate_urls_removed = 0
    skipped_by_keyword_gate = 0
    resumed_records = 0
    llm_calls = 0
    llm_relevance_zero = 0
    kept_records = 0
    seen_urls: set[str] = set()
    new_records_written = 0

    with input_path.open("r", encoding="utf-8") as source_handle, score_path.open(write_mode, encoding="utf-8") as target_handle:
        for line_number, raw_line in enumerate(source_handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            article = json.loads(line)
            total_records += 1

            article_type = str(article.get("type") or "").strip()
            web_url = str(article.get("web_url") or "").strip()
            publication_raw = str(article.get("web_publication_date") or "").strip()
            if article_type in EXCLUDED_TYPES:
                filtered_by_type += 1
                continue
            if web_url:
                if web_url in seen_urls:
                    duplicate_urls_removed += 1
                    continue
                seen_urls.add(web_url)
            if not publication_raw:
                continue

            publication_date = parse_iso_datetime(publication_raw)
            if not in_requested_range(publication_date, start_date=start_date, end_date=end_date):
                continue
            in_range_records += 1

            key = article_key(article)
            if key in already_scored:
                resumed_records += 1
                continue

            headline = str(article.get("headline") or article.get("web_title") or "").strip()
            trail_text = str(article.get("trail_text") or "").strip()
            gate_passed = disable_keyword_gate or passes_keyword_gate(headline, trail_text)
            if not gate_passed:
                skipped_by_keyword_gate += 1
                record = {
                    "article_key": key,
                    "web_publication_date": publication_raw,
                    "publication_month": iso_month(month_start_from_datetime(publication_date)),
                    "target_month": iso_month(next_month_start(month_start_from_datetime(publication_date))),
                    "headline": headline,
                    "trail_text": trail_text,
                    "web_title": str(article.get("web_title") or "").strip(),
                    "web_url": web_url,
                    "article_type": article_type,
                    "keyword_gate_passed": False,
                    "llm_scored": False,
                    "skip_reason": "keyword_gate",
                    "scoring_model": None,
                    "relevance_to_oil": None,
                    "supply_risk": None,
                    "demand_risk": None,
                    "geopolitical_tension": None,
                    "opec_signal": None,
                    "shipping_disruption": None,
                    "sanctions_signal": None,
                    "usd_macro_pressure": None,
                    "expected_1m_direction_for_brent": None,
                    "confidence": None,
                }
            else:
                llm_calls += 1
                payload = call_ollama(
                    ollama_url=ollama_url,
                    model_name=model_name,
                    prompt=build_prompt(
                        headline=headline,
                        trail_text=trail_text,
                        publication_date=publication_raw,
                    ),
                )
                if int(payload["relevance_to_oil"]) <= 0:
                    llm_relevance_zero += 1
                    skip_reason = "llm_relevance_zero"
                else:
                    kept_records += 1
                    skip_reason = None
                record = {
                    "article_key": key,
                    "web_publication_date": publication_raw,
                    "publication_month": iso_month(month_start_from_datetime(publication_date)),
                    "target_month": iso_month(next_month_start(month_start_from_datetime(publication_date))),
                    "headline": headline,
                    "trail_text": trail_text,
                    "web_title": str(article.get("web_title") or "").strip(),
                    "web_url": web_url,
                    "article_type": article_type,
                    "keyword_gate_passed": True,
                    "llm_scored": True,
                    "skip_reason": skip_reason,
                    "scoring_model": model_name,
                    **payload,
                }

            target_handle.write(json.dumps(record, ensure_ascii=False))
            target_handle.write("\n")
            new_records_written += 1
            if max_articles and new_records_written >= max_articles:
                logger.info("Reached max_articles=%s, stopping early.", max_articles)
                break
            if log_every > 0 and new_records_written % log_every == 0:
                logger.info(
                    "processed_new=%s in_range=%s llm_calls=%s kept=%s skipped_keyword=%s resumed=%s",
                    new_records_written,
                    in_range_records,
                    llm_calls,
                    kept_records,
                    skipped_by_keyword_gate,
                    resumed_records,
                )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path.resolve()),
        "score_path": str(score_path.resolve()),
        "ollama_url": ollama_url,
        "ollama_model": model_name,
        "start_date": start_date or None,
        "end_date": end_date or None,
        "resume": resume,
        "disable_keyword_gate": disable_keyword_gate,
        "total_records": total_records,
        "in_range_records": in_range_records,
        "filtered_by_type": filtered_by_type,
        "duplicate_urls_removed": duplicate_urls_removed,
        "skipped_by_keyword_gate": skipped_by_keyword_gate,
        "resumed_records": resumed_records,
        "llm_calls": llm_calls,
        "llm_relevance_zero": llm_relevance_zero,
        "kept_records": kept_records,
        "new_records_written": new_records_written,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    logger = build_logger(output_dir)
    logger.info("Starting headline scoring with model=%s", args.ollama_model)
    summary = score_articles(
        input_path=Path(args.input_path),
        output_dir=output_dir,
        ollama_url=args.ollama_url,
        model_name=args.ollama_model,
        start_date=args.start_date,
        end_date=args.end_date,
        disable_keyword_gate=args.disable_keyword_gate,
        max_articles=args.max_articles,
        resume=args.resume,
        log_every=args.log_every,
        logger=logger,
    )
    logger.info(
        "Done. kept_records=%s llm_calls=%s score_path=%s",
        summary["kept_records"],
        summary["llm_calls"],
        summary["score_path"],
    )


if __name__ == "__main__":
    main()

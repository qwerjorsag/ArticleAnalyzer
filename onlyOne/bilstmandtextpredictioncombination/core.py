from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


EXCLUDED_TYPES = {"video", "liveblog", "gallery", "picture", "audio", "interactive"}
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL_NAME = "llama3.2:3b"
DEFAULT_SCORE_FILENAME = "headline_attribute_scores.jsonl"

DIRECT_OIL_KEYWORDS = {
    "barrel",
    "barrels",
    "brent",
    "crude",
    "diesel",
    "drilling",
    "energy market",
    "fuel",
    "gas price",
    "gas prices",
    "gasoline",
    "lng",
    "natural gas",
    "opec",
    "opec+",
    "oil",
    "petrol",
    "pipeline",
    "refiner",
    "refinery",
    "refineries",
    "rig",
    "rigs",
    "shipping lane",
    "storage",
    "tanker",
    "tankers",
}
GEO_CONTEXT_KEYWORDS = {
    "attack",
    "attacks",
    "blockade",
    "conflict",
    "embargo",
    "export",
    "exports",
    "fed",
    "hormuz",
    "houthis",
    "inflation",
    "iran",
    "iraq",
    "israel",
    "macro",
    "middle east",
    "output",
    "production",
    "red sea",
    "russia",
    "saudi",
    "sanction",
    "sanctions",
    "shipping",
    "strait",
    "supply",
    "tariff",
    "ukraine",
    "usd",
    "venezuela",
}
TOKEN_PATTERN = re.compile(r"\S+")

ATTRIBUTE_SCHEMA = {
    "relevance_to_oil": (0, 3, int),
    "supply_risk": (-2, 2, int),
    "demand_risk": (-2, 2, int),
    "geopolitical_tension": (0, 2, int),
    "opec_signal": (-2, 2, int),
    "shipping_disruption": (0, 2, int),
    "sanctions_signal": (-2, 2, int),
    "usd_macro_pressure": (-2, 2, int),
    "expected_1m_direction_for_brent": (-1, 1, int),
    "confidence": (0.0, 1.0, float),
}


@dataclass(frozen=True, slots=True)
class ArticleScoreRecord:
    article_key: str
    web_publication_date: str
    publication_month: str
    target_month: str
    headline: str
    trail_text: str
    web_title: str
    web_url: str
    article_type: str
    keyword_gate_passed: bool
    llm_scored: bool
    skip_reason: str | None
    scoring_model: str | None
    relevance_to_oil: int | None
    supply_risk: int | None
    demand_risk: int | None
    geopolitical_tension: int | None
    opec_signal: int | None
    shipping_disruption: int | None
    sanctions_signal: int | None
    usd_macro_pressure: int | None
    expected_1m_direction_for_brent: int | None
    confidence: float | None


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def parse_iso_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def month_start_from_datetime(value: datetime) -> pd.Timestamp:
    return pd.Timestamp(year=value.year, month=value.month, day=1)


def next_month_start(value: pd.Timestamp) -> pd.Timestamp:
    return value + pd.offsets.MonthBegin(1)


def iso_month(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d")


def count_words(text: str) -> int:
    return len(TOKEN_PATTERN.findall(text))


def passes_keyword_gate(headline: str, trail_text: str = "") -> bool:
    combined = normalize_text(f"{headline} {trail_text}")
    if not combined:
        return False
    if any(keyword in combined for keyword in DIRECT_OIL_KEYWORDS):
        return True
    geo_hits = sum(1 for keyword in GEO_CONTEXT_KEYWORDS if keyword in combined)
    return geo_hits >= 2


def article_key(article: dict[str, Any]) -> str:
    web_url = str(article.get("web_url") or "").strip()
    if web_url:
        return web_url
    publication_date = str(article.get("web_publication_date") or "").strip()
    headline = str(article.get("headline") or article.get("web_title") or "").strip()
    return f"{publication_date}|{headline}"


def validate_attribute_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for field_name, (lower_bound, upper_bound, expected_type) in ATTRIBUTE_SCHEMA.items():
        if field_name not in payload:
            raise ValueError(f"Missing field in LLM response: {field_name}")
        value = payload[field_name]
        if expected_type is int:
            try:
                value = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Field {field_name} must be an int-compatible value.") from exc
        else:
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Field {field_name} must be a float-compatible value.") from exc
            if not math.isfinite(value):
                raise ValueError(f"Field {field_name} must be finite.")
        if value < lower_bound:
            value = lower_bound
        elif value > upper_bound:
            value = upper_bound
        normalized[field_name] = int(value) if expected_type is int else float(value)
    return normalized


def load_scored_article_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            for record in _iter_json_objects_from_line(line):
                key = str(record.get("article_key") or "")
                if key:
                    seen.add(key)
    return seen


def weighted_mean(values: list[float], weights: list[float]) -> float:
    if not values or not weights:
        return 0.0
    denominator = sum(weights)
    if denominator <= 0:
        return 0.0
    return float(sum(value * weight for value, weight in zip(values, weights)) / denominator)


def aggregate_scores_by_target_month(
    records: list[dict[str, Any]],
    target_months: list[pd.Timestamp],
    *,
    minimum_relevance: int = 1,
) -> pd.DataFrame:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if not record.get("llm_scored"):
            continue
        relevance = int(record.get("relevance_to_oil") or 0)
        if relevance < minimum_relevance:
            continue
        target_month = str(record.get("target_month") or "")
        if target_month:
            grouped[target_month].append(record)

    rows: list[dict[str, Any]] = []
    for month in target_months:
        month_key = iso_month(month)
        month_records = grouped.get(month_key, [])
        weights = [
            max(1.0, float(record.get("relevance_to_oil") or 0.0)) * max(0.05, float(record.get("confidence") or 0.0))
            for record in month_records
        ]
        directions = [float(record.get("expected_1m_direction_for_brent") or 0.0) for record in month_records]
        rows.append(
            {
                "date": month_key,
                "relevant_article_count": len(month_records),
                "weighted_relevance": float(sum(weights)),
                "relevance_mean": weighted_mean(
                    [float(record.get("relevance_to_oil") or 0.0) for record in month_records],
                    weights,
                ),
                "relevance_max": float(
                    max(((record.get("relevance_to_oil") or 0) for record in month_records), default=0)
                ),
                "direction_mean": weighted_mean(directions, weights),
                "direction_abs_mean": weighted_mean([abs(value) for value in directions], weights),
                "bullish_article_count": sum(1 for value in directions if value > 0),
                "bearish_article_count": sum(1 for value in directions if value < 0),
                "neutral_article_count": sum(1 for value in directions if value == 0),
                "avg_confidence": weighted_mean(
                    [float(record.get("confidence") or 0.0) for record in month_records],
                    [1.0 for _ in month_records],
                ),
                "supply_risk_mean": weighted_mean(
                    [float(record.get("supply_risk") or 0.0) for record in month_records],
                    weights,
                ),
                "demand_risk_mean": weighted_mean(
                    [float(record.get("demand_risk") or 0.0) for record in month_records],
                    weights,
                ),
                "geopolitical_tension_mean": weighted_mean(
                    [float(record.get("geopolitical_tension") or 0.0) for record in month_records],
                    weights,
                ),
                "opec_signal_mean": weighted_mean(
                    [float(record.get("opec_signal") or 0.0) for record in month_records],
                    weights,
                ),
                "shipping_disruption_mean": weighted_mean(
                    [float(record.get("shipping_disruption") or 0.0) for record in month_records],
                    weights,
                ),
                "sanctions_signal_mean": weighted_mean(
                    [float(record.get("sanctions_signal") or 0.0) for record in month_records],
                    weights,
                ),
                "usd_macro_pressure_mean": weighted_mean(
                    [float(record.get("usd_macro_pressure") or 0.0) for record in month_records],
                    weights,
                ),
                "top_headlines": " | ".join(
                    record.get("headline") or ""
                    for record in sorted(
                        month_records,
                        key=lambda item: (
                            max(1.0, float(item.get("relevance_to_oil") or 0.0))
                            * max(0.05, float(item.get("confidence") or 0.0))
                        ),
                        reverse=True,
                    )[:3]
                ),
            }
        )

    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


def monthly_target_months(validation_index: pd.Index, test_index: pd.Index) -> list[pd.Timestamp]:
    combined = list(validation_index) + list(test_index)
    return [pd.Timestamp(value).normalize().replace(day=1) for value in combined]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.extend(_iter_json_objects_from_line(line))
    return rows


def _iter_json_objects_from_line(line: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    position = 0
    line_length = len(line)

    while position < line_length:
        while position < line_length and line[position].isspace():
            position += 1
        if position >= line_length:
            break
        try:
            value, next_position = decoder.raw_decode(line, position)
        except json.JSONDecodeError:
            if objects:
                break
            raise
        if isinstance(value, dict):
            objects.append(value)
        position = next_position

    return objects

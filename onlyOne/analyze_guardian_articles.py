from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Guardian JSONL articles and export summary statistics.")
    parser.add_argument(
        "--input-path",
        default=str(PROJECT_ROOT / "onlyOne" / "articles" / "articles.jsonl"),
        help="Path to Guardian JSONL file. Default: onlyOne/articles/articles.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "onlyOne" / "articles_analysis"),
        help="Directory for analysis outputs. Default: onlyOne/articles_analysis",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Top-N rows for categorical leaderboards. Default: 20",
    )
    parser.add_argument(
        "--length-bins",
        type=int,
        default=5,
        help="How many equal-width bins to create for article-length intervals. Default: 5",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    analysis = analyze_articles_jsonl(input_path=input_path, top_n=args.top_n, length_bins=args.length_bins)
    save_analysis_outputs(analysis=analysis, output_dir=output_dir, top_n=args.top_n)

    print(f"Input: {input_path.resolve()}")
    print(f"Output: {output_dir.resolve()}")
    print(f"Articles analyzed: {analysis['summary']['article_count']}")
    print(f"Avg body chars: {analysis['summary']['body_char_length']['mean']:.2f}")
    print(f"Avg body words: {analysis['summary']['body_word_length']['mean']:.2f}")
    print(f"Year range: {analysis['summary']['publication_range']['earliest']} -> {analysis['summary']['publication_range']['latest']}")


def analyze_articles_jsonl(*, input_path: Path, top_n: int, length_bins: int) -> dict[str, object]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if length_bins < 1:
        raise ValueError("length_bins must be at least 1.")

    body_char_lengths: list[int] = []
    body_word_lengths: list[int] = []
    headline_char_lengths: list[int] = []
    headline_word_lengths: list[int] = []
    declared_wordcounts: list[int] = []
    declared_minus_computed_wordcounts: list[int] = []
    publication_datetimes: list[datetime] = []

    year_counts: Counter[int] = Counter()
    month_counts: Counter[str] = Counter()
    weekday_counts: Counter[str] = Counter()
    hour_counts: Counter[int] = Counter()
    section_counts: Counter[str] = Counter()
    pillar_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    byline_counts: Counter[str] = Counter()

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    duplicate_id_count = 0
    duplicate_url_count = 0
    missing_body_count = 0
    missing_headline_count = 0
    missing_byline_count = 0
    missing_declared_wordcount_count = 0

    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                article = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL record on line {line_number}: {exc}") from exc

            article_id = str(article.get("id") or "")
            article_url = str(article.get("web_url") or "")
            body_text = str(article.get("body_text") or "")
            headline = str(article.get("headline") or article.get("web_title") or "")
            byline = str(article.get("byline") or "").strip()
            section_name = str(article.get("section_name") or article.get("section_id") or "").strip()
            pillar_name = str(article.get("pillar_name") or "").strip()
            article_type = str(article.get("type") or "").strip()
            publication_raw = str(article.get("web_publication_date") or "").strip()
            declared_wordcount = _to_int(article.get("wordcount"))

            if article_id:
                if article_id in seen_ids:
                    duplicate_id_count += 1
                else:
                    seen_ids.add(article_id)
            if article_url:
                if article_url in seen_urls:
                    duplicate_url_count += 1
                else:
                    seen_urls.add(article_url)

            if not body_text:
                missing_body_count += 1
            if not headline:
                missing_headline_count += 1
            if not byline:
                missing_byline_count += 1
            if declared_wordcount is None:
                missing_declared_wordcount_count += 1
            else:
                declared_wordcounts.append(declared_wordcount)

            body_chars = len(body_text)
            body_words = _word_count(body_text)
            headline_chars = len(headline)
            headline_words = _word_count(headline)

            body_char_lengths.append(body_chars)
            body_word_lengths.append(body_words)
            headline_char_lengths.append(headline_chars)
            headline_word_lengths.append(headline_words)
            if declared_wordcount is not None:
                declared_minus_computed_wordcounts.append(declared_wordcount - body_words)

            if section_name:
                section_counts[section_name] += 1
            if pillar_name:
                pillar_counts[pillar_name] += 1
            if article_type:
                type_counts[article_type] += 1
            if byline:
                byline_counts[byline] += 1

            publication_dt = _parse_datetime(publication_raw)
            if publication_dt is not None:
                publication_datetimes.append(publication_dt)
                year_counts[publication_dt.year] += 1
                month_counts[publication_dt.strftime("%Y-%m")] += 1
                weekday_counts[publication_dt.strftime("%A")] += 1
                hour_counts[publication_dt.hour] += 1

    article_count = len(body_char_lengths)
    if article_count == 0:
        raise ValueError(f"No article records found in {input_path}")

    body_char_bins = build_length_bins(body_char_lengths, length_bins)
    body_word_bins = build_length_bins(body_word_lengths, length_bins)

    earliest = min(publication_datetimes).isoformat() if publication_datetimes else None
    latest = max(publication_datetimes).isoformat() if publication_datetimes else None

    summary = {
        "input_path": str(input_path.resolve()),
        "article_count": article_count,
        "unique_id_count": len(seen_ids),
        "unique_url_count": len(seen_urls),
        "duplicate_id_count": duplicate_id_count,
        "duplicate_url_count": duplicate_url_count,
        "missing_body_count": missing_body_count,
        "missing_headline_count": missing_headline_count,
        "missing_byline_count": missing_byline_count,
        "missing_declared_wordcount_count": missing_declared_wordcount_count,
        "body_char_length": summarize_numeric_series(body_char_lengths),
        "body_word_length": summarize_numeric_series(body_word_lengths),
        "headline_char_length": summarize_numeric_series(headline_char_lengths),
        "headline_word_length": summarize_numeric_series(headline_word_lengths),
        "declared_wordcount": summarize_numeric_series(declared_wordcounts) if declared_wordcounts else None,
        "declared_minus_computed_wordcount": (
            summarize_numeric_series(declared_minus_computed_wordcounts)
            if declared_minus_computed_wordcounts
            else None
        ),
        "publication_range": {
            "earliest": earliest,
            "latest": latest,
            "year_count": len(year_counts),
        },
        "coverage_ratios": {
            "body_present_ratio": _ratio(article_count - missing_body_count, article_count),
            "headline_present_ratio": _ratio(article_count - missing_headline_count, article_count),
            "byline_present_ratio": _ratio(article_count - missing_byline_count, article_count),
            "declared_wordcount_present_ratio": _ratio(article_count - missing_declared_wordcount_count, article_count),
            "unique_id_ratio": _ratio(len(seen_ids), article_count),
            "unique_url_ratio": _ratio(len(seen_urls), article_count),
        },
    }

    return {
        "summary": summary,
        "body_char_bins": body_char_bins,
        "body_word_bins": body_word_bins,
        "year_counts": sorted_counter_items(year_counts),
        "month_counts": sorted_counter_items(month_counts),
        "weekday_counts": sorted_counter_items(weekday_counts, preferred_order=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]),
        "hour_counts": sorted_counter_items(hour_counts),
        "section_counts_top": top_counter_items(section_counts, top_n),
        "pillar_counts_top": top_counter_items(pillar_counts, top_n),
        "type_counts_top": top_counter_items(type_counts, top_n),
        "byline_counts_top": top_counter_items(byline_counts, top_n),
        "histogram_body_chars": body_char_lengths,
        "histogram_body_words": body_word_lengths,
    }


def save_analysis_outputs(*, analysis: dict[str, object], output_dir: Path, top_n: int) -> None:
    summary_json_path = output_dir / "summary.json"
    body_char_bins_csv = output_dir / "body_char_length_bins.csv"
    body_word_bins_csv = output_dir / "body_word_length_bins.csv"
    year_counts_csv = output_dir / "publication_year_counts.csv"
    month_counts_csv = output_dir / "publication_month_counts.csv"
    weekday_counts_csv = output_dir / "publication_weekday_counts.csv"
    hour_counts_csv = output_dir / "publication_hour_counts.csv"
    section_counts_csv = output_dir / f"section_counts_top_{top_n}.csv"
    pillar_counts_csv = output_dir / f"pillar_counts_top_{top_n}.csv"
    type_counts_csv = output_dir / f"type_counts_top_{top_n}.csv"
    byline_counts_csv = output_dir / f"byline_counts_top_{top_n}.csv"
    histogram_body_chars_png = output_dir / "histogram_body_char_length.png"
    histogram_body_words_png = output_dir / "histogram_body_word_length.png"
    year_counts_png = output_dir / "publication_year_counts.png"

    summary_json_path.write_text(json.dumps(analysis["summary"], indent=2), encoding="utf-8")
    pd.DataFrame(analysis["body_char_bins"]).to_csv(body_char_bins_csv, index=False)
    pd.DataFrame(analysis["body_word_bins"]).to_csv(body_word_bins_csv, index=False)
    pd.DataFrame(analysis["year_counts"], columns=["year", "count"]).to_csv(year_counts_csv, index=False)
    pd.DataFrame(analysis["month_counts"], columns=["year_month", "count"]).to_csv(month_counts_csv, index=False)
    pd.DataFrame(analysis["weekday_counts"], columns=["weekday", "count"]).to_csv(weekday_counts_csv, index=False)
    pd.DataFrame(analysis["hour_counts"], columns=["hour", "count"]).to_csv(hour_counts_csv, index=False)
    pd.DataFrame(analysis["section_counts_top"], columns=["section_name", "count"]).to_csv(section_counts_csv, index=False)
    pd.DataFrame(analysis["pillar_counts_top"], columns=["pillar_name", "count"]).to_csv(pillar_counts_csv, index=False)
    pd.DataFrame(analysis["type_counts_top"], columns=["article_type", "count"]).to_csv(type_counts_csv, index=False)
    pd.DataFrame(analysis["byline_counts_top"], columns=["byline", "count"]).to_csv(byline_counts_csv, index=False)

    plot_histogram(
        values=analysis["histogram_body_chars"],
        output_path=histogram_body_chars_png,
        title="Guardian Article Body Length Distribution",
        x_label="Body length (characters)",
        bins=50,
    )
    plot_histogram(
        values=analysis["histogram_body_words"],
        output_path=histogram_body_words_png,
        title="Guardian Article Word Count Distribution",
        x_label="Body length (words)",
        bins=50,
    )
    plot_year_counts(
        rows=analysis["year_counts"],
        output_path=year_counts_png,
        title="Guardian Articles Per Year",
    )


def summarize_numeric_series(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "std": None,
            "p05": None,
            "p25": None,
            "p75": None,
            "p95": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": int(array.min()),
        "max": int(array.max()),
        "std": float(array.std()),
        "p05": float(np.percentile(array, 5)),
        "p25": float(np.percentile(array, 25)),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
    }


def build_length_bins(values: list[int], bin_count: int) -> list[dict[str, object]]:
    if not values:
        return []
    minimum = min(values)
    maximum = max(values)
    if minimum == maximum:
        return [{"bin_label": f"{minimum}-{maximum}", "lower": minimum, "upper": maximum, "count": len(values)}]

    edges = np.linspace(minimum, maximum, num=bin_count + 1)
    counts, _ = np.histogram(values, bins=edges)
    bins: list[dict[str, object]] = []
    for index, count in enumerate(counts):
        lower = int(math.floor(edges[index]))
        upper = int(math.ceil(edges[index + 1]))
        if index == len(counts) - 1:
            label = f"{lower}-{upper}"
        else:
            label = f"{lower}-{max(lower, upper - 1)}"
        bins.append(
            {
                "bin_label": label,
                "lower": lower,
                "upper": upper,
                "count": int(count),
            }
        )
    return bins


def sorted_counter_items(counter: Counter, preferred_order: list[str] | None = None) -> list[tuple[object, int]]:
    if preferred_order is not None:
        return [(key, int(counter.get(key, 0))) for key in preferred_order if key in counter]
    return [(key, int(counter[key])) for key in sorted(counter)]


def top_counter_items(counter: Counter, top_n: int) -> list[tuple[object, int]]:
    return [(key, int(value)) for key, value in counter.most_common(top_n)]


def plot_histogram(*, values: list[int], output_path: Path, title: str, x_label: str, bins: int) -> None:
    plt.figure(figsize=(12, 7))
    plt.hist(values, bins=bins, color="#3a6ea5", edgecolor="black", alpha=0.85)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel("Article count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_year_counts(*, rows: list[tuple[object, int]], output_path: Path, title: str) -> None:
    if not rows:
        return
    labels = [str(key) for key, _ in rows]
    values = [count for _, count in rows]
    plt.figure(figsize=(14, 7))
    plt.bar(labels, values, color="#5b8c5a")
    plt.title(title)
    plt.xlabel("Publication year")
    plt.ylabel("Article count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _parse_datetime(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _to_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


if __name__ == "__main__":
    main()

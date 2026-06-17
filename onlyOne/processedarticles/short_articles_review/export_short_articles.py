from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSING_DIR = PROJECT_ROOT / "onlyOne" / "processedarticles"

if str(PROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PROCESSING_DIR))

from process_articles import EXCLUDED_TYPES, apply_stopword_removal  # type: ignore


WORD_PATTERN = re.compile(r"\S+")
DEFAULT_INPUT_PATH = PROJECT_ROOT / "onlyOne" / "articles" / "articles.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "short_articles_review"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export short Guardian articles after applying the same filtering logic as processedarticles."
    )
    parser.add_argument(
        "--input-path",
        default=str(DEFAULT_INPUT_PATH),
        help="Path to raw Guardian JSONL file. Default: onlyOne/articles/articles.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for exported short articles. Default: short_articles_review",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=50,
        help="Strict upper bound for processed body word count. Default: 50",
    )
    return parser.parse_args()


def count_words(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def build_export_record(original: dict[str, object], processed: dict[str, object]) -> dict[str, object]:
    body_original = str(original.get("body_text") or "")
    body_processed = str(processed.get("body_text_processed") or "")
    headline_original = str(original.get("headline") or original.get("web_title") or "")
    headline_processed = str(processed.get("headline") or "")
    trail_original = str(original.get("trail_text") or "")
    trail_processed = str(processed.get("trail_text") or "")

    return {
        "id": str(original.get("id") or ""),
        "web_title": str(original.get("web_title") or ""),
        "headline_original": headline_original,
        "headline_processed": headline_processed,
        "trail_text_original": trail_original,
        "trail_text_processed": trail_processed,
        "web_url": str(original.get("web_url") or ""),
        "web_publication_date": str(original.get("web_publication_date") or ""),
        "type": str(original.get("type") or ""),
        "section_name": str(original.get("section_name") or original.get("section_id") or ""),
        "pillar_name": str(original.get("pillar_name") or ""),
        "byline": str(original.get("byline") or ""),
        "declared_wordcount": original.get("wordcount"),
        "body_word_count_original": count_words(body_original),
        "body_word_count_processed": count_words(body_processed),
        "body_text_original": body_original,
        "body_text_processed": body_processed,
    }


def write_readable_report(records: list[dict[str, object]], output_path: Path) -> None:
    lines: list[str] = []
    for index, record in enumerate(records, start=1):
        lines.extend(
            [
                f"ARTICLE {index}",
                f"web_title: {record['web_title']}",
                f"headline_original: {record['headline_original']}",
                f"headline_processed: {record['headline_processed']}",
                f"web_url: {record['web_url']}",
                f"web_publication_date: {record['web_publication_date']}",
                f"type: {record['type']}",
                f"section_name: {record['section_name']}",
                f"pillar_name: {record['pillar_name']}",
                f"byline: {record['byline']}",
                f"declared_wordcount: {record['declared_wordcount']}",
                f"body_word_count_original: {record['body_word_count_original']}",
                f"body_word_count_processed: {record['body_word_count_processed']}",
                "trail_text_original:",
                str(record["trail_text_original"]),
                "trail_text_processed:",
                str(record["trail_text_processed"]),
                "body_text_original:",
                str(record["body_text_original"]),
                "body_text_processed:",
                str(record["body_text_processed"]),
                "-" * 120,
            ]
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def export_short_articles(*, input_path: Path, output_dir: Path, threshold: int) -> dict[str, object]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if threshold < 0:
        raise ValueError("threshold must be non-negative")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / f"articles_under_{threshold}_words.jsonl"
    output_csv = output_dir / f"articles_under_{threshold}_words.csv"
    output_txt = output_dir / f"articles_under_{threshold}_words_readable.txt"
    output_summary = output_dir / f"articles_under_{threshold}_words_summary.json"

    total_records = 0
    filtered_by_type = 0
    duplicate_urls_removed = 0
    matched_records = 0
    seen_urls: set[str] = set()
    exported_records: list[dict[str, object]] = []

    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                article = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL record on line {line_number}: {exc}") from exc

            total_records += 1
            article_type = str(article.get("type") or "").strip()
            article_url = str(article.get("web_url") or "").strip()

            if article_type in EXCLUDED_TYPES:
                filtered_by_type += 1
                continue
            if article_url and article_url in seen_urls:
                duplicate_urls_removed += 1
                continue
            if article_url:
                seen_urls.add(article_url)

            processed_article, _ = apply_stopword_removal(article)
            processed_word_count = count_words(str(processed_article.get("body_text_processed") or ""))
            if processed_word_count >= threshold:
                continue

            exported_records.append(build_export_record(article, processed_article))
            matched_records += 1

    fieldnames = list(exported_records[0].keys()) if exported_records else [
        "id",
        "web_title",
        "headline_original",
        "headline_processed",
        "trail_text_original",
        "trail_text_processed",
        "web_url",
        "web_publication_date",
        "type",
        "section_name",
        "pillar_name",
        "byline",
        "declared_wordcount",
        "body_word_count_original",
        "body_word_count_processed",
        "body_text_original",
        "body_text_processed",
    ]

    with output_jsonl.open("w", encoding="utf-8") as jsonl_handle:
        for record in exported_records:
            jsonl_handle.write(json.dumps(record, ensure_ascii=False))
            jsonl_handle.write("\n")

    with output_csv.open("w", encoding="utf-8", newline="") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in exported_records:
            writer.writerow(record)

    write_readable_report(exported_records, output_txt)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path.resolve()),
        "threshold": threshold,
        "total_records": total_records,
        "filtered_by_type": filtered_by_type,
        "duplicate_urls_removed": duplicate_urls_removed,
        "matched_records": matched_records,
        "output_jsonl": str(output_jsonl.resolve()),
        "output_csv": str(output_csv.resolve()),
        "output_txt": str(output_txt.resolve()),
    }
    output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    summary = export_short_articles(
        input_path=Path(args.input_path),
        output_dir=Path(args.output_dir),
        threshold=args.threshold,
    )
    print(f"output_dir={Path(args.output_dir).resolve()}")
    print(f"threshold={summary['threshold']}")
    print(f"matched_records={summary['matched_records']}")
    print(f"output_jsonl={summary['output_jsonl']}")
    print(f"output_csv={summary['output_csv']}")
    print(f"output_txt={summary['output_txt']}")


if __name__ == "__main__":
    main()

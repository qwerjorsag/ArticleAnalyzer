from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

EXCLUDED_TYPES = {"video", "liveblog", "gallery", "picture", "audio", "interactive"}
REMOVED_FIELDS = {
    "id",
    "web_url",
    "web_title",
    "thumbnail",
    "type",
    "section_id",
    "section_name",
    "api_url",
    "pillar_name",
    "body_text",
    "headline_original",
    "trail_text_original",
    "body_text_original",
}
TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Filter Guardian articles and remove duplicates by URL.")
    parser.add_argument(
        "--input-path",
        default=str(project_root / "onlyOne" / "articles" / "articles.jsonl"),
        help="Path to source Guardian JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(project_root / "onlyOne" / "processedarticles"),
        help="Directory for processed article outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = process_articles_jsonl(input_path=Path(args.input_path), output_dir=Path(args.output_dir))
    print(f"Input: {Path(args.input_path).resolve()}")
    print(f"Output JSONL: {result['output_jsonl'].resolve()}")
    print(f"Output CSV: {result['output_csv'].resolve()}")
    print(f"Summary: {result['summary_json'].resolve()}")
    print(f"Records kept: {result['records_kept']}")
    print(f"Filtered by type: {result['filtered_by_type']}")
    print(f"Removed duplicate URLs: {result['duplicate_urls_removed']}")


def process_articles_jsonl(*, input_path: Path, output_dir: Path) -> dict[str, object]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "articles.jsonl"
    output_csv = output_dir / "articles.csv"
    summary_json = output_dir / "processing_summary.json"

    type_counts_before: Counter[str] = Counter()
    type_counts_after: Counter[str] = Counter()
    seen_urls: set[str] = set()
    total_records = 0
    filtered_by_type = 0
    duplicate_urls_removed = 0
    records_kept = 0
    stopword_tokens_before = 0
    stopword_tokens_after = 0
    stopword_tokens_removed = 0
    fieldnames: list[str] | None = None

    with (
        input_path.open("r", encoding="utf-8") as source_handle,
        output_jsonl.open("w", encoding="utf-8") as jsonl_handle,
        output_csv.open("w", encoding="utf-8", newline="") as csv_handle,
    ):
        writer = None
        for line_number, raw_line in enumerate(source_handle, start=1):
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
            type_counts_before[article_type] += 1

            if article_type in EXCLUDED_TYPES:
                filtered_by_type += 1
                continue
            if article_url and article_url in seen_urls:
                duplicate_urls_removed += 1
                continue
            if article_url:
                seen_urls.add(article_url)

            article, token_stats = apply_stopword_removal(article)
            article = remove_fields(article)
            stopword_tokens_before += token_stats["before"]
            stopword_tokens_after += token_stats["after"]
            stopword_tokens_removed += token_stats["removed"]

            if fieldnames is None:
                fieldnames = list(article.keys())
                writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
                writer.writeheader()
            if writer is None:
                raise RuntimeError("CSV writer was not initialized.")

            writer.writerow(article)
            jsonl_handle.write(json.dumps(article, ensure_ascii=False))
            jsonl_handle.write("\n")
            records_kept += 1
            type_counts_after[article_type] += 1

    summary_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path.resolve()),
        "output_jsonl": str(output_jsonl.resolve()),
        "output_csv": str(output_csv.resolve()),
        "excluded_types": sorted(EXCLUDED_TYPES),
        "removed_fields": sorted(REMOVED_FIELDS),
        "total_records": total_records,
        "records_kept": records_kept,
        "filtered_by_type": filtered_by_type,
        "duplicate_urls_removed": duplicate_urls_removed,
        "unique_urls_kept": len(seen_urls),
        "stopword_tokens_before": stopword_tokens_before,
        "stopword_tokens_after": stopword_tokens_after,
        "stopword_tokens_removed": stopword_tokens_removed,
        "type_counts_before": dict(sorted(type_counts_before.items())),
        "type_counts_after": dict(sorted(type_counts_after.items())),
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return {
        "output_jsonl": output_jsonl,
        "output_csv": output_csv,
        "summary_json": summary_json,
        "records_kept": records_kept,
        "filtered_by_type": filtered_by_type,
        "duplicate_urls_removed": duplicate_urls_removed,
    }


def apply_stopword_removal(article: dict[str, object]) -> tuple[dict[str, object], dict[str, int]]:
    processed = dict(article)
    total_before = 0
    total_after = 0
    text_fields = ("headline", "trail_text", "body_text")
    for field_name in text_fields:
        original_value = str(processed.get(field_name) or "")
        cleaned_value, token_before, token_after = remove_stopwords_from_text(original_value)
        if field_name == "body_text":
            processed["body_text_processed"] = cleaned_value
        else:
            processed[field_name] = cleaned_value
        total_before += token_before
        total_after += token_after
    return processed, {
        "before": total_before,
        "after": total_after,
        "removed": total_before - total_after,
    }


def remove_fields(article: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in article.items() if key not in REMOVED_FIELDS}


def remove_stopwords_from_text(text: str) -> tuple[str, int, int]:
    tokens = TOKEN_PATTERN.findall(text)
    token_before = len(tokens)
    if token_before == 0:
        return "", 0, 0
    filtered_tokens = [token for token in tokens if token.lower() not in ENGLISH_STOP_WORDS]
    return " ".join(filtered_tokens), token_before, len(filtered_tokens)


if __name__ == "__main__":
    main()

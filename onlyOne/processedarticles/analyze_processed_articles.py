from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYZER_DIR = PROJECT_ROOT / "onlyOne"

if str(ANALYZER_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYZER_DIR))

from analyze_guardian_articles import analyze_articles_jsonl, save_analysis_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze processed Guardian articles.")
    parser.add_argument(
        "--input-path",
        default=str(PROJECT_ROOT / "onlyOne" / "processedarticles" / "articles.jsonl"),
        help="Path to processed Guardian JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "onlyOne" / "processedarticles" / "analysis"),
        help="Directory for processed article analysis outputs.",
    )
    parser.add_argument("--top-n", type=int, default=20, help="Top-N rows for categorical leaderboards.")
    parser.add_argument("--length-bins", type=int, default=5, help="How many equal-width bins to create.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis = analyze_processed_articles_jsonl(input_path=input_path, top_n=args.top_n, length_bins=args.length_bins)
    save_analysis_outputs(analysis=analysis, output_dir=output_dir, top_n=args.top_n)
    cleanup_processed_analysis_outputs(output_dir=output_dir, top_n=args.top_n)
    print(f"Input: {input_path.resolve()}")
    print(f"Output: {output_dir.resolve()}")
    print(f"Articles analyzed: {analysis['summary']['article_count']}")


def analyze_processed_articles_jsonl(*, input_path: Path, top_n: int, length_bins: int) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as temp_dir:
        normalized_path = Path(temp_dir) / "normalized_processed_articles.jsonl"
        with input_path.open("r", encoding="utf-8") as source_handle, normalized_path.open("w", encoding="utf-8") as target_handle:
            for line_number, raw_line in enumerate(source_handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                article = json.loads(line)
                normalized_article = {
                    "headline": article.get("headline") or "",
                    "trail_text": article.get("trail_text") or "",
                    "byline": article.get("byline") or "",
                    "wordcount": article.get("wordcount"),
                    "web_publication_date": article.get("web_publication_date") or "",
                    "last_modified": article.get("last_modified") or "",
                    "body_text": article.get("body_text_processed") or "",
                }
                target_handle.write(json.dumps(normalized_article, ensure_ascii=False))
                target_handle.write("\n")

        analysis = analyze_articles_jsonl(input_path=normalized_path, top_n=top_n, length_bins=length_bins)

    summary = dict(analysis["summary"])
    summary["input_path"] = str(input_path.resolve())
    summary["analysis_basis"] = "processed text after type filtering, URL deduplication, field removal, and English stop-word removal"
    summary["processed_body_text_field"] = "body_text_processed"
    summary.pop("unique_id_count", None)
    summary.pop("unique_url_count", None)
    summary.pop("duplicate_id_count", None)
    summary.pop("duplicate_url_count", None)
    summary.pop("declared_minus_computed_wordcount", None)
    coverage = dict(summary.get("coverage_ratios") or {})
    coverage.pop("unique_id_ratio", None)
    coverage.pop("unique_url_ratio", None)
    summary["coverage_ratios"] = coverage

    analysis["summary"] = summary
    analysis["section_counts_top"] = []
    analysis["pillar_counts_top"] = []
    analysis["type_counts_top"] = []
    return analysis


def cleanup_processed_analysis_outputs(*, output_dir: Path, top_n: int) -> None:
    for filename in (
        "publication_month_counts.csv",
        "publication_weekday_counts.csv",
        "publication_hour_counts.csv",
        f"byline_counts_top_{top_n}.csv",
        f"section_counts_top_{top_n}.csv",
        f"pillar_counts_top_{top_n}.csv",
        f"type_counts_top_{top_n}.csv",
    ):
        path = output_dir / filename
        if path.exists():
            path.unlink()


if __name__ == "__main__":
    main()

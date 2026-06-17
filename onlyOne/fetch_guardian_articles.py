from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from awtapm.common.logging import configure_logging
from awtapm.ingestion.guardian import fetch_guardian_articles, resolve_guardian_api_key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Guardian articles into onlyOne/articles.")
    parser.add_argument("--guardian-api-key", default=None, help="Guardian API key. Falls back to GUARDIAN_API_KEY.")
    parser.add_argument("--section", default="world", help="Guardian section to fetch. Default: world")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "onlyOne" / "articles"),
        help="Destination directory. Default: onlyOne/articles",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=0,
        help="How many pages to fetch. Use 0 for full available history. Default: 0",
    )
    parser.add_argument("--page-size", type=int, default=200, help="Guardian page size. Default: 200")
    parser.add_argument("--from-date", default=None, help="Optional from-date in YYYY-MM-DD format.")
    parser.add_argument("--to-date", default=None, help="Optional to-date in YYYY-MM-DD format.")
    parser.add_argument(
        "--request-delay-seconds",
        type=float,
        default=1.1,
        help="Delay between API calls. Default: 1.1",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity. Default: INFO",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    result = fetch_guardian_articles(
        output_dir=Path(args.output_dir),
        api_key=resolve_guardian_api_key(args.guardian_api_key),
        section=args.section,
        pages=args.pages,
        page_size=args.page_size,
        from_date=args.from_date,
        to_date=args.to_date,
        request_delay_seconds=args.request_delay_seconds,
    )
    print(f"Guardian articles: {result.json_path.resolve()}")
    print(f"Guardian csv: {result.csv_path.resolve()}")
    print(f"Guardian metadata: {result.metadata_path.resolve()}")
    print(f"Records saved: {result.records_saved}")
    print(f"Pages fetched: {result.pages_fetched}")
    print(f"Completed: {result.completed}")
    print(f"Stopped reason: {result.stopped_reason}")


if __name__ == "__main__":
    main()

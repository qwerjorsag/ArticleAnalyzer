"""Fetch Guardian articles matching cocoa/cacao keywords.

Writes same JSONL shape as onlyOne/articles/articles.jsonl so downstream
scoring (allArticlesCocoaDirectionValueHorizon/) can consume it unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

GUARDIAN_SEARCH_URL = "https://content.guardianapis.com/search"
SHOW_FIELDS = "headline,trailText,bodyText,byline,thumbnail,wordcount,lastModified"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_API_KEY_FILE = PROJECT_ROOT / "api.key"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "cocoaArticles"
DEFAULT_QUERY = "cocoa OR cacao"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Guardian articles that mention cocoa/cacao.")
    parser.add_argument("--query", default=DEFAULT_QUERY, help=f"Guardian q= search. Default: {DEFAULT_QUERY!r}")
    parser.add_argument("--api-key", default=None, help="Guardian API key (defaults to GUARDIAN_API_KEY env or api.key file).")
    parser.add_argument("--api-key-file", default=str(DEFAULT_API_KEY_FILE), help="Path to a file containing the API key.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory where articles.jsonl / articles.csv / metadata.json are written.")
    parser.add_argument("--page-size", type=int, default=200, help="Guardian page-size (max 200). Default: 200")
    parser.add_argument("--max-pages", type=int, default=0, help="Optional cap. 0 = all pages. Default: 0")
    parser.add_argument("--request-delay-seconds", type=float, default=1.1, help="Sleep between requests to respect rate limit.")
    parser.add_argument("--from-date", default=None, help="Optional YYYY-MM-DD lower bound.")
    parser.add_argument("--to-date", default=None, help="Optional YYYY-MM-DD upper bound.")
    return parser.parse_args()


def resolve_api_key(cli_value: str | None, key_file: Path) -> str:
    for candidate in (cli_value, os.environ.get("GUARDIAN_API_KEY")):
        if candidate and candidate.strip():
            return candidate.strip()
    if key_file.is_file():
        content = key_file.read_text(encoding="utf-8").strip()
        if content:
            return content
    raise SystemExit(f"No Guardian API key: pass --api-key, set GUARDIAN_API_KEY, or put the key in {key_file}.")


def normalise_article(item: dict[str, Any]) -> dict[str, Any]:
    fields = item.get("fields") or {}
    return {
        "id": item.get("id"),
        "type": item.get("type"),
        "section_id": item.get("sectionId"),
        "section_name": item.get("sectionName"),
        "web_publication_date": item.get("webPublicationDate"),
        "web_title": item.get("webTitle"),
        "web_url": item.get("webUrl"),
        "api_url": item.get("apiUrl"),
        "pillar_name": item.get("pillarName"),
        "headline": fields.get("headline") or item.get("webTitle"),
        "trail_text": fields.get("trailText"),
        "body_text": fields.get("bodyText"),
        "byline": fields.get("byline"),
        "thumbnail": fields.get("thumbnail"),
        "wordcount": _coerce_int(fields.get("wordcount")),
        "last_modified": fields.get("lastModified"),
    }


def _coerce_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def main() -> None:
    args = parse_args()
    api_key = resolve_api_key(args.api_key, Path(args.api_key_file))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "articles.jsonl"
    csv_path = output_dir / "articles.csv"
    metadata_path = output_dir / "metadata.json"

    base_params: dict[str, object] = {
        "q": args.query,
        "api-key": api_key,
        "page-size": args.page_size,
        "order-by": "newest",
        "show-fields": SHOW_FIELDS,
    }
    if args.from_date:
        base_params["from-date"] = args.from_date
    if args.to_date:
        base_params["to-date"] = args.to_date

    total_available: int | None = None
    pages_total: int | None = None
    records_saved = 0
    oldest_date: str | None = None
    newest_date: str | None = None
    seen_urls: set[str] = set()

    csv_writer = None
    csv_file = csv_path.open("w", encoding="utf-8", newline="")
    jsonl_file = jsonl_path.open("w", encoding="utf-8")
    columns = list(normalise_article({}).keys())
    csv_writer = csv.DictWriter(csv_file, fieldnames=columns)
    csv_writer.writeheader()

    started_at = datetime.now(timezone.utc).isoformat()
    stopped_reason = ""
    completed = True

    try:
        page = 1
        while True:
            params = dict(base_params)
            params["page"] = page
            response = requests.get(GUARDIAN_SEARCH_URL, params=params, timeout=30)
            if response.status_code == 429:
                print(f"[page {page}] rate-limited, sleeping 60s and retrying...", flush=True)
                time.sleep(60)
                continue
            response.raise_for_status()
            payload = response.json().get("response") or {}

            if total_available is None:
                total_available = int(payload.get("total") or 0)
                pages_total = int(payload.get("pages") or 0)
                print(f"total matches: {total_available}, pages: {pages_total}", flush=True)

            results = payload.get("results") or []
            for item in results:
                article = normalise_article(item)
                url = article.get("web_url") or ""
                if url and url in seen_urls:
                    continue
                if url:
                    seen_urls.add(url)
                jsonl_file.write(json.dumps(article, ensure_ascii=False) + "\n")
                csv_writer.writerow(article)
                records_saved += 1
                pub = article.get("web_publication_date") or ""
                if pub:
                    if newest_date is None or pub > newest_date:
                        newest_date = pub
                    if oldest_date is None or pub < oldest_date:
                        oldest_date = pub

            print(f"page {page}/{pages_total}  cumulative={records_saved}", flush=True)
            if pages_total and page >= pages_total:
                break
            if args.max_pages and page >= args.max_pages:
                stopped_reason = f"max-pages={args.max_pages}"
                completed = False
                break
            page += 1
            time.sleep(args.request_delay_seconds)
    except KeyboardInterrupt:
        stopped_reason = "keyboard_interrupt"
        completed = False
    finally:
        jsonl_file.close()
        csv_file.close()

    metadata = {
        "source_url": GUARDIAN_SEARCH_URL,
        "query": args.query,
        "fetched_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "records_saved": records_saved,
        "total_available": total_available,
        "pages_total": pages_total,
        "page_size": args.page_size,
        "order_by": "newest",
        "from_date": args.from_date,
        "to_date": args.to_date,
        "oldest_publication_date": oldest_date,
        "newest_publication_date": newest_date,
        "completed": completed,
        "stopped_reason": stopped_reason,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved {records_saved} articles to {jsonl_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()

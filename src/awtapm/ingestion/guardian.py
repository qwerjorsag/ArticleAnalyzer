from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from awtapm.common.logging import get_logger

GUARDIAN_CONTENT_API_URL = "https://content.guardianapis.com/search"
DEFAULT_SECTION = "world"
DEFAULT_PAGE_SIZE = 200
DEFAULT_PAGES = 0
DEFAULT_ORDER_BY = "newest"
DEFAULT_SHOW_FIELDS = "headline,trailText,bodyText,byline,thumbnail,wordcount,lastModified"
DEFAULT_REQUEST_DELAY_SECONDS = 1.1
MAX_SUPPORTED_PAGES_PER_WINDOW = 190
JSONL_FILENAME = "articles.jsonl"
CSV_FILENAME = "articles.csv"
METADATA_FILENAME = "metadata.json"
LOGGER = get_logger("awtapm.ingestion.guardian")


@dataclass(frozen=True, slots=True)
class GuardianFetchResult:
    source_url: str
    section: str
    records_saved: int
    total_available: int
    pages_fetched: int
    pages_requested: int | None
    completed: bool
    stopped_reason: str
    json_path: Path
    csv_path: Path
    metadata_path: Path


def resolve_guardian_api_key(explicit_api_key: str | None = None) -> str:
    api_key = (explicit_api_key or os.environ.get("GUARDIAN_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Guardian API key is missing. Pass --guardian-api-key or set GUARDIAN_API_KEY.")
    return api_key


def fetch_guardian_articles(
    *,
    output_dir: Path,
    api_key: str,
    section: str = DEFAULT_SECTION,
    pages: int = DEFAULT_PAGES,
    page_size: int = DEFAULT_PAGE_SIZE,
    order_by: str = DEFAULT_ORDER_BY,
    from_date: str | None = None,
    to_date: str | None = None,
    resume: bool = True,
    request_delay_seconds: float = DEFAULT_REQUEST_DELAY_SECONDS,
) -> GuardianFetchResult:
    if pages < 0:
        raise ValueError("Guardian pages must be zero or greater. Use 0 for full history.")
    if page_size < 1:
        raise ValueError("Guardian page size must be at least 1.")
    if request_delay_seconds < 0:
        raise ValueError("Guardian request delay must be zero or greater.")

    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_key = resolve_guardian_api_key(api_key)
    json_path = output_dir / JSONL_FILENAME
    csv_path = output_dir / CSV_FILENAME
    metadata_path = output_dir / METADATA_FILENAME
    requested_pages = None if pages == 0 else pages
    effective_to_date = to_date

    state = _load_resume_state(
        metadata_path=metadata_path,
        section=section,
        page_size=page_size,
        order_by=order_by,
        from_date=from_date,
        requested_pages=requested_pages,
        initial_to_date=effective_to_date,
        resume=resume,
    )
    if not state["resume_in_place"]:
        _reset_output_files(json_path=json_path, csv_path=csv_path, metadata_path=metadata_path)

    records_saved = int(state["records_saved"])
    total_available = int(state["total_available"])
    pages_fetched = int(state["pages_fetched"])
    start_page = int(state["start_page"])
    last_completed_page = int(state["last_completed_page"])
    completed = True
    stopped_reason = ""
    resume_to_date = state["resume_to_date"]
    total_pages_reported = state["total_pages_reported"]
    oldest_publication_date = state["oldest_publication_date"]
    query_signature = {
        "section": section,
        "page_size": page_size,
        "order_by": order_by,
        "from_date": from_date,
        "pages_requested": requested_pages,
        "initial_to_date": effective_to_date,
    }

    session = requests.Session()
    try:
        current_to_date = resume_to_date
        page = start_page
        while True:
            if requested_pages is not None and page > requested_pages:
                break

            response = session.get(
                GUARDIAN_CONTENT_API_URL,
                timeout=30,
                params={
                    "api-key": normalized_key,
                    "section": section,
                    "page-size": page_size,
                    "page": page,
                    "order-by": order_by,
                    "show-fields": DEFAULT_SHOW_FIELDS,
                    **({"from-date": from_date} if from_date else {}),
                    **({"to-date": current_to_date} if current_to_date else {}),
                },
                headers={"User-Agent": "AWTAPM/1.0"},
            )
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                completed = False
                status_code = exc.response.status_code if exc.response is not None else None
                stopped_reason = f"http_{status_code}" if status_code else "http_error"
                if status_code == 429:
                    stopped_reason = "rate_limited"
                break

            payload = response.json()
            api_response = payload.get("response", {})
            results = api_response.get("results", [])
            if total_available == 0:
                total_available = int(api_response.get("total", 0))
            reported_pages_raw = api_response.get("pages")
            total_pages_reported = int(reported_pages_raw) if reported_pages_raw is not None else None
            if not results:
                break

            normalized_records = []
            for item in results:
                if not isinstance(item, dict):
                    continue
                try:
                    normalized_records.append(_normalize_guardian_article(item))
                except Exception:
                    LOGGER.exception(
                        "Failed to normalize Guardian article '%s' on page %s. Writing null values and continuing.",
                        item.get("id"),
                        page,
                    )
                    normalized_records.append(_empty_guardian_article())
            _append_guardian_records(json_path=json_path, csv_path=csv_path, records=normalized_records)
            records_saved += len(normalized_records)
            pages_fetched += 1
            last_completed_page = page
            oldest_publication_date = _min_iso_date(oldest_publication_date, _extract_oldest_publication_date(normalized_records))
            _write_metadata(
                metadata_path=metadata_path,
                section=section,
                source_url=GUARDIAN_CONTENT_API_URL,
                records_saved=records_saved,
                total_available=total_available,
                pages_requested=requested_pages,
                pages_fetched=pages_fetched,
                page_size=page_size,
                order_by=order_by,
                from_date=from_date,
                initial_to_date=effective_to_date,
                resume_to_date=current_to_date,
                completed=False,
                stopped_reason="in_progress",
                last_completed_page=last_completed_page,
                total_pages_reported=total_pages_reported,
                oldest_publication_date=oldest_publication_date,
                query_signature=query_signature,
            )

            if requested_pages is not None:
                if page >= requested_pages:
                    break
                if total_pages_reported is not None and page >= total_pages_reported:
                    break
                page += 1
                _maybe_sleep(request_delay_seconds)
                continue

            if total_pages_reported is not None and total_pages_reported > MAX_SUPPORTED_PAGES_PER_WINDOW and page >= MAX_SUPPORTED_PAGES_PER_WINDOW:
                if not oldest_publication_date:
                    completed = False
                    stopped_reason = "missing_oldest_publication_date"
                    break
                next_to_date = _day_before(oldest_publication_date)
                if next_to_date is None or (from_date is not None and next_to_date < from_date):
                    break
                current_to_date = next_to_date
                page = 1
                last_completed_page = 0
                total_pages_reported = None
                oldest_publication_date = None
                _write_metadata(
                    metadata_path=metadata_path,
                    section=section,
                    source_url=GUARDIAN_CONTENT_API_URL,
                    records_saved=records_saved,
                    total_available=total_available,
                    pages_requested=requested_pages,
                    pages_fetched=pages_fetched,
                    page_size=page_size,
                    order_by=order_by,
                    from_date=from_date,
                    initial_to_date=effective_to_date,
                    resume_to_date=current_to_date,
                    completed=False,
                    stopped_reason="window_advanced",
                    last_completed_page=last_completed_page,
                    total_pages_reported=total_pages_reported,
                    oldest_publication_date=oldest_publication_date,
                    query_signature=query_signature,
                )
                _maybe_sleep(request_delay_seconds)
                continue

            if total_pages_reported is not None and page >= total_pages_reported:
                break

            page += 1
            _maybe_sleep(request_delay_seconds)
    finally:
        session.close()

    if not stopped_reason:
        stopped_reason = "completed"
    if requested_pages is None:
        if completed and total_pages_reported is not None and total_pages_reported > MAX_SUPPORTED_PAGES_PER_WINDOW:
            completed = False
    else:
        completed = completed and last_completed_page >= min(requested_pages, total_pages_reported or requested_pages)

    _write_metadata(
        metadata_path=metadata_path,
        section=section,
        source_url=GUARDIAN_CONTENT_API_URL,
        records_saved=records_saved,
        total_available=total_available,
        pages_requested=requested_pages,
        pages_fetched=pages_fetched,
        page_size=page_size,
        order_by=order_by,
        from_date=from_date,
        initial_to_date=effective_to_date,
        resume_to_date=current_to_date,
        completed=completed,
        stopped_reason=stopped_reason,
        last_completed_page=last_completed_page,
        total_pages_reported=total_pages_reported,
        oldest_publication_date=oldest_publication_date,
        query_signature=query_signature,
    )

    return GuardianFetchResult(
        source_url=GUARDIAN_CONTENT_API_URL,
        section=section,
        records_saved=records_saved,
        total_available=total_available,
        pages_fetched=pages_fetched,
        pages_requested=requested_pages,
        completed=completed,
        stopped_reason=stopped_reason,
        json_path=json_path,
        csv_path=csv_path,
        metadata_path=metadata_path,
    )


def _load_resume_state(
    *,
    metadata_path: Path,
    section: str,
    page_size: int,
    order_by: str,
    from_date: str | None,
    requested_pages: int | None,
    initial_to_date: str | None,
    resume: bool,
) -> dict[str, object]:
    if not resume or not metadata_path.exists():
        return {
            "resume_in_place": False,
            "records_saved": 0,
            "total_available": 0,
            "pages_fetched": 0,
            "start_page": 1,
            "last_completed_page": 0,
            "resume_to_date": initial_to_date,
            "total_pages_reported": None,
            "oldest_publication_date": None,
        }

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    stored_signature = metadata.get("query_signature") or {}
    expected_signature = {
        "section": section,
        "page_size": page_size,
        "order_by": order_by,
        "from_date": from_date,
        "pages_requested": requested_pages,
        "initial_to_date": initial_to_date,
    }
    if stored_signature != expected_signature:
        return {
            "resume_in_place": False,
            "records_saved": 0,
            "total_available": 0,
            "pages_fetched": 0,
            "start_page": 1,
            "last_completed_page": 0,
            "resume_to_date": initial_to_date,
            "total_pages_reported": None,
            "oldest_publication_date": None,
        }

    last_completed_page = int(metadata.get("last_completed_page", 0))
    return {
        "resume_in_place": True,
        "records_saved": int(metadata.get("records_saved", 0)),
        "total_available": int(metadata.get("total_available", 0)),
        "pages_fetched": int(metadata.get("pages_fetched", 0)),
        "start_page": last_completed_page + 1 if last_completed_page > 0 else 1,
        "last_completed_page": last_completed_page,
        "resume_to_date": metadata.get("resume_to_date", initial_to_date),
        "total_pages_reported": metadata.get("total_pages_reported"),
        "oldest_publication_date": metadata.get("oldest_publication_date"),
    }


def _reset_output_files(*, json_path: Path, csv_path: Path, metadata_path: Path) -> None:
    for path in (json_path, csv_path, metadata_path):
        if path.exists():
            path.unlink()


def _append_guardian_records(*, json_path: Path, csv_path: Path, records: list[dict[str, object]]) -> None:
    if not records:
        return
    with json_path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")
    pd.DataFrame(records).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)


def _write_metadata(
    *,
    metadata_path: Path,
    section: str,
    source_url: str,
    records_saved: int,
    total_available: int,
    pages_requested: int | None,
    pages_fetched: int,
    page_size: int,
    order_by: str,
    from_date: str | None,
    initial_to_date: str | None,
    resume_to_date: str | None,
    completed: bool,
    stopped_reason: str,
    last_completed_page: int,
    total_pages_reported: int | None,
    oldest_publication_date: str | None,
    query_signature: dict[str, object],
) -> None:
    metadata_path.write_text(
        json.dumps(
            {
                "source_url": source_url,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "section": section,
                "records_saved": records_saved,
                "total_available": total_available,
                "pages_requested": pages_requested,
                "pages_fetched": pages_fetched,
                "page_size": page_size,
                "order_by": order_by,
                "from_date": from_date,
                "initial_to_date": initial_to_date,
                "resume_to_date": resume_to_date,
                "completed": completed,
                "stopped_reason": stopped_reason,
                "last_completed_page": last_completed_page,
                "total_pages_reported": total_pages_reported,
                "oldest_publication_date": oldest_publication_date,
                "query_signature": query_signature,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _extract_oldest_publication_date(records: list[dict[str, object]]) -> str | None:
    dates = [record["web_publication_date"] for record in records if record.get("web_publication_date")]
    if not dates:
        return None
    return min(dates)


def _min_iso_date(left: str | None, right: str | None) -> str | None:
    if not left:
        return right
    if not right:
        return left
    return min(left, right)


def _day_before(iso_datetime: str) -> str | None:
    try:
        base = datetime.fromisoformat(iso_datetime.replace("Z", "+00:00")).date()
    except ValueError:
        return None
    previous = base - timedelta(days=1)
    return previous.isoformat()


def _maybe_sleep(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def _normalize_guardian_article(item: dict[str, object]) -> dict[str, object]:
    fields = item.get("fields") or {}
    if not isinstance(fields, dict):
        fields = {}
    return {
        "id": _text_or_none(item.get("id")),
        "type": _text_or_none(item.get("type")),
        "section_id": _text_or_none(item.get("sectionId")),
        "section_name": _text_or_none(item.get("sectionName")),
        "web_publication_date": _text_or_none(item.get("webPublicationDate")),
        "web_title": _text_or_none(item.get("webTitle")),
        "web_url": _text_or_none(item.get("webUrl")),
        "api_url": _text_or_none(item.get("apiUrl")),
        "pillar_name": _text_or_none(item.get("pillarName")),
        "headline": _text_or_none(fields.get("headline") or item.get("webTitle")),
        "trail_text": _text_or_none(fields.get("trailText")),
        "byline": _text_or_none(fields.get("byline")),
        "thumbnail": _text_or_none(fields.get("thumbnail")),
        "wordcount": _coerce_int(fields.get("wordcount")),
        "last_modified": _text_or_none(fields.get("lastModified")),
        "body_text": _text_or_none(fields.get("bodyText")),
    }


def _empty_guardian_article() -> dict[str, object]:
    return {
        "id": None,
        "type": None,
        "section_id": None,
        "section_name": None,
        "web_publication_date": None,
        "web_title": None,
        "web_url": None,
        "api_url": None,
        "pillar_name": None,
        "headline": None,
        "trail_text": None,
        "byline": None,
        "thumbnail": None,
        "wordcount": None,
        "last_modified": None,
        "body_text": None,
    }


def _text_or_none(value: object) -> str | None:
    if value in (None, ""):
        return None
    return str(value)


def _coerce_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

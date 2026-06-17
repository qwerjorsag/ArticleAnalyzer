from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from urllib.parse import urlparse
from pathlib import Path
from typing import Any

import requests
from requests import exceptions as requests_exceptions


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "onlyOne" / "articles" / "articles.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "allArticlesDirectionValueHorizon"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL_NAME = "llama3.1:8b"
DEFAULT_SCORE_FILENAME = "article_direction_value_horizon_scores.jsonl"
DEFAULT_SUMMARY_FILENAME = "article_direction_value_horizon_summary.json"
DEFAULT_LOG_FILENAME = "article_direction_value_horizon.log"

EXCLUDED_TYPES = {"video", "liveblog", "gallery", "picture", "audio", "interactive"}

INT_FIELDS = {
    "direction_of_influence": (-1, 1),
    "value_of_influence": (0, 5),
    "horizon_months": (0, 24),
}

FIELD_ALIASES = {
    "direction_of_influence": ("direction_of_influence", "direction", "influence_direction", "direction_of_effect"),
    "value_of_influence": ("value_of_influence", "value", "influence_value", "impact_value"),
    "horizon_months": ("horizon_months", "horizon", "lag_months", "delay_months"),
}

FIELD_VALUE_PATTERNS = {
    field_name: re.compile(rf"(?is)\b{re.escape(field_name)}\b\s*[:=]\s*(-?\d+)")
    for field_name in INT_FIELDS
}

OLLAMA_SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        "direction_of_influence": {"type": "integer", "enum": [-1, 0, 1]},
        "value_of_influence": {"type": "integer", "minimum": 0, "maximum": 5},
        "horizon_months": {"type": "integer", "minimum": 0, "maximum": 24},
    },
    "required": ["direction_of_influence", "value_of_influence", "horizon_months"],
    "additionalProperties": False,
}

RELEVANCE_HINT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "energy": ("oil", "brent", "crude", "opec", "refinery", "pipeline", "tanker", "shipping lane", "lng", "gas", "diesel", "petrol", "commodity"),
    "geopolitics": ("war", "conflict", "russia", "ukraine", "iran", "israel", "gaza", "middle east", "sanction", "missile", "military", "terror", "nuclear"),
    "macro": ("inflation", "fed", "central bank", "interest rate", "gdp", "recession", "growth", "currency", "dollar", "euro", "yuan", "tariff", "trade"),
    "supply": ("strike", "port", "shipping", "export", "import", "production", "output", "drilling", "supply chain", "blockade", "embargo"),
}


class OllamaConnectionError(RuntimeError):
    """Raised when the local Ollama server cannot be reached."""


class InvalidOllamaUrlError(ValueError):
    """Raised when the Ollama URL is missing, malformed, or still a placeholder."""


def _default_windows_ollama_path() -> Path | None:
    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe",
        Path.home() / "AppData" / "Local" / "Ollama" / "ollama.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def resolve_ollama_executable() -> str | None:
    system_ollama = shutil.which("ollama")
    if system_ollama:
        return system_ollama

    if sys.platform.startswith("win"):
        default_windows = _default_windows_ollama_path()
        if default_windows is not None:
            return str(default_windows)

    return None


def is_port_open(host: str, port: int, timeout_seconds: float = 0.25) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_seconds)
        return sock.connect_ex((host, port)) == 0


def parse_ollama_base_url(ollama_url: str) -> tuple[str, int]:
    parsed = urlparse(validate_ollama_url(ollama_url))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, port


def ensure_local_ollama_running(ollama_url: str, logger: logging.Logger | None = None) -> str:
    cleaned = validate_ollama_url(ollama_url)
    parsed = urlparse(cleaned)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434

    if host not in {"127.0.0.1", "localhost"}:
        return cleaned

    if is_port_open("127.0.0.1", port):
        return cleaned

    ollama_executable = resolve_ollama_executable()
    if not ollama_executable:
        raise OllamaConnectionError(
            f"Ollama is not listening on {cleaned} and the ollama executable was not found."
        )

    if logger is not None:
        logger.info("Ollama is not running on %s. Starting %s serve...", cleaned, ollama_executable)

    creationflags = 0
    if sys.platform.startswith("win"):
        creationflags = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

    subprocess.Popen(
        [ollama_executable, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
    )

    deadline = time.time() + 15
    while time.time() < deadline:
        if is_port_open("127.0.0.1", port):
            return cleaned
        time.sleep(0.25)

    raise OllamaConnectionError(
        f"Started Ollama but {cleaned} is still not accepting connections."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score every Guardian article in the full source JSONL for direction, influence value, and horizon."
    )
    parser.add_argument("--input-path", default=str(DEFAULT_INPUT_PATH), help="Path to the raw Guardian JSONL input.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for output artifacts.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Base URL for Ollama.")
    parser.add_argument("--ollama-model", default=DEFAULT_MODEL_NAME, help="Ollama model name.")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing score JSONL if present.")
    parser.add_argument("--max-articles", type=int, default=0, help="Optional cap on how many new records to process.")
    parser.add_argument("--log-every", type=int, default=50, help="Progress log interval.")
    parser.add_argument("--timeout-seconds", type=int, default=120, help="Timeout for a single Ollama request.")
    parser.add_argument("--allow-excluded-types", action="store_true", help="Score video/liveblog/gallery items too.")
    return parser.parse_args()


def build_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("allArticlesDirectionValueHorizon")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(output_dir / DEFAULT_LOG_FILENAME, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def validate_ollama_url(ollama_url: str) -> str:
    cleaned = str(ollama_url or "").strip()
    if not cleaned:
        raise InvalidOllamaUrlError("Provide a real Ollama URL, for example http://127.0.0.1:11434.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise InvalidOllamaUrlError(
            f"Invalid Ollama URL {cleaned!r}. Use a full URL like http://127.0.0.1:11434."
        )

    host = (parsed.hostname or "").strip().lower()
    if host in {"host", "port", "localhost", "127.0.0.1"} and any(token in cleaned for token in {"HOST", "PORT"}):
        raise InvalidOllamaUrlError(
            f"{cleaned!r} is a placeholder, not a real server address. Replace HOST:PORT with the actual host and port."
        )

    return cleaned.rstrip("/")


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def parse_iso_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def month_start_string(value: datetime) -> str:
    return f"{value.year:04d}-{value.month:02d}-01"


def article_key(article: dict[str, Any]) -> str:
    web_url = str(article.get("web_url") or "").strip()
    if web_url:
        return web_url
    publication_date = str(article.get("web_publication_date") or "").strip()
    headline = str(article.get("headline") or article.get("web_title") or "").strip()
    return f"{publication_date}|{headline}"


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for field_name, (lower_bound, upper_bound) in INT_FIELDS.items():
        value_source = None
        for candidate_name in FIELD_ALIASES[field_name]:
            if candidate_name in payload:
                value_source = payload[candidate_name]
                break
        if value_source is None:
            value_source = 0
        try:
            value = int(value_source)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field {field_name} must be int-compatible.") from exc
        if value < lower_bound:
            value = lower_bound
        elif value > upper_bound:
            value = upper_bound
        normalized[field_name] = value
    return normalized


def _neutral_payload() -> dict[str, Any]:
    return {field_name: 0 for field_name in INT_FIELDS}


def infer_relevance_hints(*, headline: str, trail_text: str, body_text: str) -> list[str]:
    text = normalize_text(" ".join([headline, trail_text, body_text]))
    hints: list[str] = []
    for hint_name, keywords in RELEVANCE_HINT_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            hints.append(hint_name)
    return hints


def _extract_int_from_text(text: str, field_name: str) -> int | None:
    patterns = (
        FIELD_VALUE_PATTERNS[field_name],
        *(
            re.compile(rf"(?is)\b{re.escape(alias)}\b\s*[:=]\s*(-?\d+)")
            for alias in FIELD_ALIASES[field_name]
        ),
    )
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                continue
    return None


def parse_ollama_response_text(response_text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(response_text)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        return validate_payload(parsed)

    extracted: dict[str, Any] = {}
    for field_name in INT_FIELDS:
        value = _extract_int_from_text(response_text, field_name)
        if value is not None:
            extracted[field_name] = value

    if extracted:
        return validate_payload(extracted)

    return _neutral_payload()


def _iter_json_objects_from_line(line: str, *, allow_partial_tail: bool = True) -> list[dict[str, Any]]:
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
            if allow_partial_tail:
                return objects
            raise
        if isinstance(value, dict):
            objects.append(value)
        position = next_position

    return objects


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.extend(_iter_json_objects_from_line(line))
    return rows


def build_prompt(
    *,
    headline: str,
    trail_text: str,
    body_text: str,
    publication_date: str,
    article_type: str,
    relevance_hints: list[str] | None = None,
    force_non_neutral: bool = False,
) -> str:
    hints_text = ", ".join(relevance_hints or []) if relevance_hints else "none"
    neutral_instruction = (
        "Do not default to all zeros if any plausible market transmission channel exists."
        if force_non_neutral
        else "Use 0/0/0 only when there is truly no plausible transmission channel to Brent."
    )
    return f"""
Score the article's likely impact on Brent crude oil.
Return ONLY the JSON object matching the schema. No prose, no markdown, no explanation.
{neutral_instruction}
Relevance hints: {hints_text}
If hints include energy, geopolitics, macro, or supply, prefer a directional non-zero score when the article plausibly affects oil prices.

Publication date: {publication_date}
Article type: {article_type}
Headline: {headline}
Trail: {trail_text}
Body: {body_text}
""".strip()


def call_ollama(
    *,
    ollama_url: str,
    model_name: str,
    prompt: str,
    timeout_seconds: int,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    endpoint = f"{validate_ollama_url(ollama_url)}/api/generate"
    try:
        response = requests.post(
            endpoint,
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "format": OLLAMA_SCORE_SCHEMA,
                "options": {"temperature": 0},
            },
            timeout=timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if "response" not in payload:
            raise ValueError("Ollama response does not contain a 'response' field.")

        parsed = parse_ollama_response_text(str(payload["response"]))
        return parsed
    except requests_exceptions.RequestException as exc:
        return _neutral_payload()
    except (ValueError, json.JSONDecodeError) as exc:
        return _neutral_payload()


def score_articles(
    *,
    input_path: Path,
    output_dir: Path,
    ollama_url: str,
    model_name: str,
    resume: bool,
    max_articles: int,
    log_every: int,
    timeout_seconds: int,
    allow_excluded_types: bool,
    logger: logging.Logger,
) -> dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    ollama_url = ensure_local_ollama_running(ollama_url, logger=logger)

    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / DEFAULT_SCORE_FILENAME
    summary_path = output_dir / DEFAULT_SUMMARY_FILENAME

    already_scored = load_scored_article_keys(score_path) if resume else set()
    write_mode = "a" if resume and score_path.exists() else "w"

    total_records = 0
    scored_records = 0
    skipped_missing_date = 0
    skipped_by_type = 0
    duplicate_urls_removed = 0
    resumed_records = 0
    llm_calls = 0
    new_records_written = 0
    seen_urls: set[str] = set()
    direction_counts: Counter[int] = Counter()
    value_counts: Counter[int] = Counter()
    horizon_counts: Counter[int] = Counter()
    year_month_counts: Counter[str] = Counter()
    parse_failures = 0
    relevance_retries = 0

    with input_path.open("r", encoding="utf-8") as source_handle, score_path.open(write_mode, encoding="utf-8") as target_handle:
        for line_number, raw_line in enumerate(source_handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            article_candidates = _iter_json_objects_from_line(line)
            if not article_candidates:
                continue

            for article in article_candidates:
                total_records += 1

                article_type = str(article.get("type") or "").strip()
                if not allow_excluded_types and article_type in EXCLUDED_TYPES:
                    skipped_by_type += 1
                    continue

                web_url = str(article.get("web_url") or "").strip()
                if web_url:
                    if web_url in seen_urls:
                        duplicate_urls_removed += 1
                        continue
                    seen_urls.add(web_url)

                publication_raw = str(article.get("web_publication_date") or "").strip()
                if not publication_raw:
                    skipped_missing_date += 1
                    continue

                publication_date = parse_iso_datetime(publication_raw)
                key = article_key(article)
                if key in already_scored:
                    resumed_records += 1
                    continue

                headline = str(article.get("headline") or article.get("web_title") or "").strip()
                trail_text = str(article.get("trail_text") or "").strip()
                body_text = str(article.get("body_text") or "").strip()
                relevance_hints = infer_relevance_hints(headline=headline, trail_text=trail_text, body_text=body_text)
                prompt = build_prompt(
                    headline=headline,
                    trail_text=trail_text,
                    body_text=body_text,
                    publication_date=publication_raw,
                    article_type=article_type,
                    relevance_hints=relevance_hints,
                )
                llm_calls += 1
                payload = call_ollama(
                    ollama_url=ollama_url,
                    model_name=model_name,
                    prompt=prompt,
                    timeout_seconds=timeout_seconds,
                    logger=logger,
                )
                if payload == _neutral_payload() and relevance_hints:
                    relevance_retries += 1
                    payload = call_ollama(
                        ollama_url=ollama_url,
                        model_name=model_name,
                        prompt=build_prompt(
                            headline=headline,
                            trail_text=trail_text,
                            body_text=body_text,
                            publication_date=publication_raw,
                            article_type=article_type,
                            relevance_hints=relevance_hints,
                            force_non_neutral=True,
                        ),
                        timeout_seconds=timeout_seconds,
                        logger=logger,
                    )
                if payload == _neutral_payload():
                    parse_failures += 1
                    if logger is not None:
                        logger.info(
                            "progress new=%s llm_calls=%s parse_failures=%s relevance_retries=%s resumed=%s total=%s",
                            new_records_written,
                            llm_calls,
                            parse_failures,
                            relevance_retries,
                            resumed_records,
                            total_records,
                        )

                record = {
                    "article_key": key,
                    "web_publication_date": publication_raw,
                    "publication_month": month_start_string(publication_date),
                    "headline": headline,
                    "trail_text": trail_text,
                    "web_title": str(article.get("web_title") or "").strip(),
                    "web_url": web_url,
                    "article_type": article_type,
                    "model_name": model_name,
                    "direction_of_influence": payload["direction_of_influence"],
                    "value_of_influence": payload["value_of_influence"],
                    "horizon_months": payload["horizon_months"],
                }

                target_handle.write(json.dumps(record, ensure_ascii=False))
                target_handle.write("\n")
                new_records_written += 1
                scored_records += 1
                direction_counts[payload["direction_of_influence"]] += 1
                value_counts[payload["value_of_influence"]] += 1
                horizon_counts[payload["horizon_months"]] += 1
                year_month_counts[record["publication_month"]] += 1

                if max_articles and new_records_written >= max_articles:
                    logger.info("Reached max_articles=%s, stopping early.", max_articles)
                    break
                if log_every > 0 and new_records_written % log_every == 0:
                    logger.info(
                        "processed_new=%s scored=%s llm_calls=%s resumed=%s skipped_type=%s skipped_missing_date=%s",
                        new_records_written,
                        scored_records,
                        llm_calls,
                        resumed_records,
                        skipped_by_type,
                        skipped_missing_date,
                    )

            if max_articles and new_records_written >= max_articles:
                break

    summary = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "input_path": str(input_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "score_path": str(score_path.resolve()),
        "ollama_url": ollama_url,
        "ollama_model": model_name,
        "resume": resume,
        "allow_excluded_types": allow_excluded_types,
        "total_records": total_records,
        "scored_records": scored_records,
        "skipped_missing_date": skipped_missing_date,
        "skipped_by_type": skipped_by_type,
        "duplicate_urls_removed": duplicate_urls_removed,
        "resumed_records": resumed_records,
        "llm_calls": llm_calls,
        "parse_failures": parse_failures,
        "relevance_retries": relevance_retries,
        "new_records_written": new_records_written,
        "direction_counts": dict(sorted(direction_counts.items())),
        "value_counts": dict(sorted(value_counts.items())),
        "horizon_counts": dict(sorted(horizon_counts.items())),
        "publication_month_counts_top": dict(year_month_counts.most_common(20)),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    logger = build_logger(output_dir)
    logger.info("Starting full-time-series direction/value/horizon scoring with model=%s", args.ollama_model)
    try:
        ollama_url = validate_ollama_url(args.ollama_url)
        summary = score_articles(
            input_path=Path(args.input_path),
            output_dir=output_dir,
            ollama_url=ollama_url,
            model_name=args.ollama_model,
            resume=args.resume,
            max_articles=args.max_articles,
            log_every=args.log_every,
            timeout_seconds=args.timeout_seconds,
            allow_excluded_types=args.allow_excluded_types,
            logger=logger,
        )
    except InvalidOllamaUrlError as exc:
        logger.error("%s", exc)
        raise SystemExit(2) from exc
    except OllamaConnectionError as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc
    logger.info(
        "Done. scored_records=%s llm_calls=%s score_path=%s",
        summary["scored_records"],
        summary["llm_calls"],
        summary["score_path"],
    )


if __name__ == "__main__":
    main()

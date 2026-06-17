from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from awtapm.common.files import sha256_bytes, sha256_file
from awtapm.common.logging import configure_logging, get_logger
from awtapm.config.fred_series import DEFAULT_FRED_SERIES_IDS
from awtapm.config.series_catalog import SeriesMetadata, get_series_metadata

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
DEFAULT_OUTPUT_DIR = Path("data/raw/time_series/fred")
SERIES_FILENAME = "series.csv"
METADATA_FILENAME = "metadata.json"
LOGGER = get_logger("awtapm.ingestion.fred")


@dataclass(frozen=True, slots=True)
class DownloadResult:
    metadata: SeriesMetadata
    output_path: Path
    metadata_path: Path
    changed: bool
    content_hash: str


def series_id_from_reference(reference: str) -> str:
    """Accept either a raw series id or an https://fred.../series/<id> URL."""

    cleaned = reference.strip()
    if cleaned.startswith("http://") or cleaned.startswith("https://"):
        parsed = urlparse(cleaned)
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 2 and parts[-2].lower() == "series":
            return parts[-1].upper()
        raise ValueError(f"Unsupported FRED URL format: {reference}")
    return cleaned.upper()


def series_storage_dir(output_dir: Path, metadata: SeriesMetadata) -> Path:
    return output_dir / metadata.slug


def download_fred_series(series_id: str, output_dir: Path, output_name: str | None = None) -> DownloadResult:
    metadata = get_series_metadata(series_id)
    storage_dir = series_storage_dir(output_dir=output_dir, metadata=metadata)
    storage_dir.mkdir(parents=True, exist_ok=True)

    file_name = output_name or SERIES_FILENAME
    output_path = storage_dir / file_name
    metadata_path = storage_dir / METADATA_FILENAME
    url = FRED_CSV_URL.format(series_id=series_id)

    try:
        with urlopen(url, timeout=30) as response:
            csv_bytes = response.read()
    except HTTPError as exc:
        raise SystemExit(f"FRED returned HTTP {exc.code} for series '{series_id}'.") from exc
    except URLError as exc:
        raise SystemExit(f"Unable to reach FRED: {exc.reason}") from exc

    if not csv_bytes.startswith(b"observation_date,"):
        raise SystemExit("Downloaded content does not look like a FRED CSV file.")

    new_hash = sha256_bytes(csv_bytes)
    changed = True
    if output_path.exists() and sha256_file(output_path) == new_hash:
        changed = False
    else:
        output_path.write_bytes(csv_bytes)

    metadata_payload = {
        **metadata.to_dict(),
        "raw_csv_url": url,
        "storage_dir": str(storage_dir),
        "content_hash": new_hash,
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return DownloadResult(
        metadata=metadata,
        output_path=output_path,
        metadata_path=metadata_path,
        changed=changed,
        content_hash=new_hash,
    )


def download_many_fred_series(
    series_references: list[str] | tuple[str, ...],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, DownloadResult]:
    downloaded: dict[str, DownloadResult] = {}
    for reference in series_references:
        series_id = series_id_from_reference(reference)
        downloaded[series_id] = download_fred_series(series_id=series_id, output_dir=output_dir)
    return downloaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download one or more FRED time series as CSV and save them locally."
    )
    parser.add_argument(
        "--series-id",
        action="append",
        default=[],
        help="Raw FRED series ID. Can be passed multiple times.",
    )
    parser.add_argument(
        "--series-url",
        action="append",
        default=[],
        help="Full FRED series URL. Can be passed multiple times.",
    )
    parser.add_argument(
        "--use-default-list",
        action="store_true",
        help="Download the full default list configured for the project.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory where CSV files will be saved. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help="Optional CSV filename inside the commodity folder. Default: series.csv",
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
    references = [*args.series_id, *args.series_url]
    if args.use_default_list:
        references.extend(DEFAULT_FRED_SERIES_IDS)
    if not references:
        references = ["DCOILBRENTEU"]

    LOGGER.info("Preparing to download %s FRED series into '%s'.", len(references), Path(args.output_dir).resolve())
    results = {}
    for position, reference in enumerate(references, start=1):
        series_id = series_id_from_reference(reference)
        LOGGER.info("[%s/%s] Downloading '%s'.", position, len(references), series_id)
        results[series_id] = download_fred_series(
            series_id=series_id,
            output_dir=Path(args.output_dir),
            output_name=args.output_name,
        )

    for series_id, result in results.items():
        status = "updated" if result.changed else "unchanged"
        LOGGER.info(
            "Finished '%s' -> '%s' (%s).",
            series_id,
            result.metadata.slug,
            status,
        )
        print(
            f"Saved FRED series '{series_id}' as '{result.metadata.slug}' "
            f"({status}) to: {result.output_path.resolve()}"
        )


if __name__ == "__main__":
    main()

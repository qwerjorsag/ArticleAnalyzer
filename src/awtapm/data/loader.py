from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from awtapm.config.series_catalog import SeriesMetadata, get_series_metadata
from awtapm.forecasting.frequency import FrequencyInfo, infer_frequency_info

FRED_DATE_COLUMN = "observation_date"
SERIES_FILENAME = "series.csv"
METADATA_FILENAME = "metadata.json"


@dataclass(slots=True)
class LoadedSeries:
    series_id: str
    title: str
    slug: str
    source_url: str
    source_path: Path
    metadata_path: Path | None
    series: pd.Series
    frequency: FrequencyInfo


def load_fred_csv(
    path: Path,
    series_id: str | None = None,
    metadata: SeriesMetadata | None = None,
    metadata_path: Path | None = None,
) -> LoadedSeries:
    resolved_metadata = metadata
    resolved_metadata_path = metadata_path
    if resolved_metadata is None and (path.parent / METADATA_FILENAME).exists():
        resolved_metadata_path = path.parent / METADATA_FILENAME
        payload = json.loads(resolved_metadata_path.read_text(encoding="utf-8"))
        resolved_metadata = SeriesMetadata(
            series_id=payload["series_id"],
            title=payload["title"],
            slug=payload["slug"],
            source_url=payload["source_url"],
        )
    if resolved_metadata is None:
        resolved_metadata = get_series_metadata(series_id or path.stem)
    frame = pd.read_csv(path)
    if FRED_DATE_COLUMN not in frame.columns:
        raise ValueError(f"'{path}' is missing the '{FRED_DATE_COLUMN}' column.")
    if len(frame.columns) < 2:
        raise ValueError(f"'{path}' does not contain a value column.")

    value_column = frame.columns[1]
    resolved_series_id = resolved_metadata.series_id or series_id or value_column
    datetime_index = pd.to_datetime(frame[FRED_DATE_COLUMN], errors="coerce")
    values = pd.to_numeric(frame[value_column], errors="coerce")
    series = pd.Series(values.to_numpy(), index=datetime_index, name=resolved_series_id)
    series = series.dropna().sort_index()
    series = series[~series.index.duplicated(keep="last")]
    if series.empty:
        raise ValueError(f"'{path}' does not contain any numeric observations after cleaning.")
    frequency = infer_frequency_info(series.index)
    try:
        series.index = pd.DatetimeIndex(series.index, freq=frequency.offset)
    except ValueError:
        pass
    return LoadedSeries(
        series_id=resolved_series_id,
        title=resolved_metadata.title,
        slug=resolved_metadata.slug,
        source_url=resolved_metadata.source_url,
        source_path=path,
        metadata_path=resolved_metadata_path,
        series=series.astype(float),
        frequency=frequency,
    )


def load_fred_directory(directory: Path) -> dict[str, LoadedSeries]:
    loaded: dict[str, LoadedSeries] = {}

    for metadata_path in sorted(directory.rglob(METADATA_FILENAME)):
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata = SeriesMetadata(
            series_id=payload["series_id"],
            title=payload["title"],
            slug=payload["slug"],
            source_url=payload["source_url"],
        )
        series_path = metadata_path.parent / SERIES_FILENAME
        if not series_path.exists():
            continue
        record = load_fred_csv(series_path, series_id=metadata.series_id, metadata=metadata, metadata_path=metadata_path)
        loaded[record.series_id] = record

    for csv_path in sorted(directory.glob("*.csv")):
        record = load_fred_csv(csv_path)
        loaded.setdefault(record.series_id, record)

    if not loaded:
        raise FileNotFoundError(f"No CSV files were found in '{directory}'.")
    return loaded

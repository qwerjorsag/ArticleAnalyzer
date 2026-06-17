from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import requests


@dataclass(frozen=True, slots=True)
class SeriesMetadata:
    series_id: str
    title: str
    slug: str
    source_url: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


SERIES_CATALOG: dict[str, SeriesMetadata] = {
    "APU0000703112": SeriesMetadata(
        series_id="APU0000703112",
        title="Average Price: Ground Beef, 100% Beef (Cost per Pound/453.6 Grams) in U.S. City Average",
        slug="ground_beef",
        source_url="https://fred.stlouisfed.org/series/APU0000703112",
    ),
    "APU0000708111": SeriesMetadata(
        series_id="APU0000708111",
        title="Average Price: Eggs, Grade A, Large (Cost per Dozen) in U.S. City Average",
        slug="eggs_grade_a_large",
        source_url="https://fred.stlouisfed.org/series/APU0000708111",
    ),
    "GASREGW": SeriesMetadata(
        series_id="GASREGW",
        title="US Regular All Formulations Gas Price",
        slug="us_regular_gasoline",
        source_url="https://fred.stlouisfed.org/series/GASREGW",
    ),
    "POILBREUSDM": SeriesMetadata(
        series_id="POILBREUSDM",
        title="Global price of Brent Crude",
        slug="brent_crude",
        source_url="https://fred.stlouisfed.org/series/POILBREUSDM",
    ),
    "PCOPPUSDM": SeriesMetadata(
        series_id="PCOPPUSDM",
        title="Global price of Copper",
        slug="copper",
        source_url="https://fred.stlouisfed.org/series/PCOPPUSDM",
    ),
    "PNGASJPUSDM": SeriesMetadata(
        series_id="PNGASJPUSDM",
        title="Global price of LNG, Asia",
        slug="lng_asia",
        source_url="https://fred.stlouisfed.org/series/PNGASJPUSDM",
    ),
    "PALUMUSDM": SeriesMetadata(
        series_id="PALUMUSDM",
        title="Global price of Aluminum",
        slug="aluminum",
        source_url="https://fred.stlouisfed.org/series/PALUMUSDM",
    ),
    "PCOCOUSDM": SeriesMetadata(
        series_id="PCOCOUSDM",
        title="Global price of Cocoa",
        slug="cocoa",
        source_url="https://fred.stlouisfed.org/series/PCOCOUSDM",
    ),
    "PALLFNFINDEXQ": SeriesMetadata(
        series_id="PALLFNFINDEXQ",
        title="Global Price Index of All Commodities",
        slug="all_commodities_index",
        source_url="https://fred.stlouisfed.org/series/PALLFNFINDEXQ",
    ),
    "PNRGINDEXM": SeriesMetadata(
        series_id="PNRGINDEXM",
        title="Global price of Energy index",
        slug="energy_index",
        source_url="https://fred.stlouisfed.org/series/PNRGINDEXM",
    ),
    "APU0000702111": SeriesMetadata(
        series_id="APU0000702111",
        title="Average Price: Bread, White, Pan (Cost per Pound/453.6 Grams) in U.S. City Average",
        slug="bread_white_pan",
        source_url="https://fred.stlouisfed.org/series/APU0000702111",
    ),
    "APU0000717311": SeriesMetadata(
        series_id="APU0000717311",
        title="Average Price: Coffee, 100%, Ground Roast, All Sizes (Cost per Pound/453.6 Grams) in U.S. City Average",
        slug="coffee_ground_roast",
        source_url="https://fred.stlouisfed.org/series/APU0000717311",
    ),
    "PIORECRUSDM": SeriesMetadata(
        series_id="PIORECRUSDM",
        title="Global price of Iron Ore",
        slug="iron_ore",
        source_url="https://fred.stlouisfed.org/series/PIORECRUSDM",
    ),
    "PURANUSDM": SeriesMetadata(
        series_id="PURANUSDM",
        title="Global price of Uranium",
        slug="uranium",
        source_url="https://fred.stlouisfed.org/series/PURANUSDM",
    ),
    "PWHEAMTUSDM": SeriesMetadata(
        series_id="PWHEAMTUSDM",
        title="Global price of Wheat",
        slug="wheat",
        source_url="https://fred.stlouisfed.org/series/PWHEAMTUSDM",
    ),
    "POLVOILUSDM": SeriesMetadata(
        series_id="POLVOILUSDM",
        title="Global price of Olive Oil",
        slug="olive_oil",
        source_url="https://fred.stlouisfed.org/series/POLVOILUSDM",
    ),
    "PMAIZMTUSDM": SeriesMetadata(
        series_id="PMAIZMTUSDM",
        title="Global price of Corn",
        slug="corn",
        source_url="https://fred.stlouisfed.org/series/PMAIZMTUSDM",
    ),
    "PPOILUSDM": SeriesMetadata(
        series_id="PPOILUSDM",
        title="Global price of Palm Oil",
        slug="palm_oil",
        source_url="https://fred.stlouisfed.org/series/PPOILUSDM",
    ),
    "APU0000706111": SeriesMetadata(
        series_id="APU0000706111",
        title="Average Price: Chicken, Fresh, Whole (Cost per Pound/453.6 Grams) in U.S. City Average",
        slug="chicken_whole",
        source_url="https://fred.stlouisfed.org/series/APU0000706111",
    ),
    "APU0000712311": SeriesMetadata(
        series_id="APU0000712311",
        title="Average Price: Tomatoes, Field Grown (Cost per Pound/453.6 Grams) in U.S. City Average",
        slug="tomatoes_field_grown",
        source_url="https://fred.stlouisfed.org/series/APU0000712311",
    ),
}


def get_series_metadata(series_id: str) -> SeriesMetadata:
    return SERIES_CATALOG.get(series_id, fetch_series_metadata_from_fred(series_id))


def fetch_series_metadata_from_fred(series_id: str) -> SeriesMetadata:
    source_url = f"https://fred.stlouisfed.org/series/{series_id}"
    response = requests.get(source_url, timeout=30)
    response.raise_for_status()
    match = re.search(r"<title>\s*(.*?)\s*\|\s*FRED", response.text, flags=re.IGNORECASE | re.DOTALL)
    raw_title = match.group(1).strip() if match else series_id
    title = re.sub(r"\s+", " ", re.sub(rf"\s*\({re.escape(series_id)}\)\s*$", "", raw_title)).strip()
    return SeriesMetadata(
        series_id=series_id,
        title=title,
        slug=slugify_title(title or series_id),
        source_url=source_url,
    )


def slugify_title(title: str) -> str:
    value = title.strip().lower()
    value = re.sub(r"\([^)]*\)", "", value)
    value = value.replace("%", " percent ")
    value = value.replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "series"

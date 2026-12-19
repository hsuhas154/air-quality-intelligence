import argparse
import os
from datetime import UTC, date, datetime, time, timedelta

import pandas as pd
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Engine

from air_quality_intelligence.config.cities import CITIES
from air_quality_intelligence.config.datasets import DATASETS, STUDY, Dataset
from air_quality_intelligence.db.engine import get_engine
from air_quality_intelligence.db.weather import WEATHER_COLUMNS, insert_weather
from air_quality_intelligence.ingestion.open_meteo import (
    HISTORICAL_FORECAST_URL,
    fetch_hourly_weather,
)

DEFAULT_HISTORY_DAYS = int(os.environ.get("AQI_HISTORY_DAYS", "90"))

# The Open-Meteo forecast endpoint serves roughly 92 days of past data.
# Older dates need --source historical.
MAX_FORECAST_ENDPOINT_DAYS = 92


def missing_weather_report(weather: pd.DataFrame) -> list[str]:
    """Name every variable the endpoint left empty, with the span it covers.

    The endpoint answers a request it cannot fully serve with nulls rather
    than an error. A September run stored the first 31 days of a 90-day
    window that way, for every variable in every city, and printed only a
    row count, which was correct.
    """

    lines = []

    for column in WEATHER_COLUMNS:
        if column not in weather.columns:
            continue

        missing = weather[weather[column].isna()]

        if missing.empty:
            continue

        lines.append(
            f"  WARNING: {column} missing for {len(missing)} of {len(weather)} "
            f"hours, {missing['ts'].min()} to {missing['ts'].max()}"
        )

    return lines


def resolve_window(
    history_days: int,
    start: date | None,
    end: date | None,
    source: str,
    today: date | None = None,
) -> tuple[date, date]:
    """The dates to fetch, and a refusal for windows the source cannot serve.

    --days counts back from yesterday, so the same command run months apart
    fetches two windows that may not overlap at all. A fixed --start and
    --end is how an existing record is repaired without moving it.
    """

    today = today or date.today()

    if (start is None) != (end is None):
        raise ValueError("Give both --start and --end, or neither.")

    if start is None:
        end = today - timedelta(days=1)
        start = end - timedelta(days=history_days - 1)

    if start > end:
        raise ValueError(f"--start {start} is after --end {end}.")

    if source == "forecast" and (today - start).days > MAX_FORECAST_ENDPOINT_DAYS:
        raise ValueError(
            f"The Open-Meteo forecast endpoint serves about "
            f"{MAX_FORECAST_ENDPOINT_DAYS} days of history, and {start} is "
            f"{(today - start).days} days ago. Use --source historical."
        )

    return start, end


def holds_study_weather(engine: Engine) -> bool:
    """Whether the study's own cities and days already have all their weather."""

    first, last = STUDY.weather_days
    query = text(
        "SELECT COUNT(*) FROM weather WHERE city IN :cities "
        "AND ts >= :first AND ts < :after AND temp_c IS NOT NULL"
    ).bindparams(bindparam("cities", expanding=True))
    window = {
        "cities": list(STUDY.cities),
        "first": datetime.combine(first, time(), UTC),
        "after": datetime.combine(last + timedelta(days=1), time(), UTC),
    }

    with engine.connect() as connection:
        stored = connection.execute(query, window).scalar_one()

    return stored >= len(STUDY.cities) * ((last - first).days + 1) * 24


def main(
    history_days: int = DEFAULT_HISTORY_DAYS,
    start: date | None = None,
    end: date | None = None,
    source: str = "forecast",
    dataset: Dataset | None = None,
) -> None:
    cities = CITIES

    if dataset is not None:
        (start, end), source, cities = dataset.weather_days, "historical", dataset.coordinates

    start_date, end_date = resolve_window(history_days, start, end, source)
    base_url = HISTORICAL_FORECAST_URL if source == "historical" else None

    print(
        f"Weather window: {start_date} -> {end_date} "
        f"({(end_date - start_date).days + 1} days), source: {source}"
    )

    engine = get_engine(dataset.database_url if dataset else None)
    study_first, study_last = STUDY.weather_days
    in_study = (
        dataset in (None, STUDY) and start_date <= study_last and end_date >= study_first
    )

    if in_study and holds_study_weather(engine):
        raise RuntimeError(
            "The study database already holds its weather, and the study is frozen: "
            "this would overwrite it and could change published numbers."
        )

    for city, (latitude, longitude) in cities.items():
        print(f"Ingesting weather for {city}...")

        weather = fetch_hourly_weather(
            latitude=latitude,
            longitude=longitude,
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
            base_url=base_url,
        )

        # insert_weather upserts, so every hour in the window is replaced by
        # what this fetch returned, and hours outside it are left alone.
        inserted = insert_weather(engine, city, weather)
        print(f"  {inserted} rows processed")

        for line in missing_weather_report(weather):
            print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Open-Meteo weather.")
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_HISTORY_DAYS,
        help="Days of hourly weather history to request per city, ending "
             "yesterday. Ignored when --start and --end are given.",
    )
    parser.add_argument("--start", type=date.fromisoformat, default=None,
                        help="First day to fetch, YYYY-MM-DD. Use with --end.")
    parser.add_argument("--end", type=date.fromisoformat, default=None,
                        help="Last day to fetch, YYYY-MM-DD. Use with --start.")
    parser.add_argument("--source", choices=("forecast", "historical"),
                        default="forecast",
                        help="forecast: the live endpoint, about 92 days back. "
                             "historical: Open-Meteo's archive of past model "
                             "runs, for older dates.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=None,
                        help="Fetch exactly this dataset's cities and days from "
                             "the historical source, into its own database. "
                             "Overrides every other option.")
    args = parser.parse_args()
    main(args.days, args.start, args.end, args.source, DATASETS.get(args.dataset))

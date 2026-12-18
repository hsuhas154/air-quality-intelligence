import argparse
import os
from datetime import date, timedelta

import pandas as pd

from air_quality_intelligence.config.cities import CITIES
from air_quality_intelligence.db.engine import get_engine
from air_quality_intelligence.db.weather import WEATHER_COLUMNS, insert_weather
from air_quality_intelligence.ingestion.open_meteo import fetch_hourly_weather

DEFAULT_HISTORY_DAYS = int(os.environ.get("AQI_HISTORY_DAYS", "90"))

# The Open-Meteo forecast endpoint serves roughly 92 days of past data.
# Anything longer needs the archive endpoint, which this script does not use.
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


def main(history_days: int = DEFAULT_HISTORY_DAYS) -> None:
    if history_days > MAX_FORECAST_ENDPOINT_DAYS:
        raise ValueError(
            f"The Open-Meteo forecast endpoint serves about "
            f"{MAX_FORECAST_ENDPOINT_DAYS} days of history; "
            f"{history_days} was requested. Use the archive endpoint instead."
        )

    end_date = date.today() - timedelta(days=1)
    start_date = end_date - timedelta(days=history_days - 1)

    print(f"Weather window: {start_date} -> {end_date} ({history_days} days)")

    engine = get_engine()

    for city, (latitude, longitude) in CITIES.items():
        print(f"Ingesting weather for {city}...")

        weather = fetch_hourly_weather(
            latitude=latitude,
            longitude=longitude,
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
        )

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
        help="Days of hourly weather history to request per city.",
    )
    main(parser.parse_args().days)

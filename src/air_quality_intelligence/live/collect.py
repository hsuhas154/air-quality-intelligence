"""Keep a rolling record of each city's hourly pollutant concentrations.

The live forecast runs on a machine that starts empty every day, so there is
no database. What it needs to remember is small: for each city, hour and
pollutant, the mean over stations and how many stations stood behind it. That
is the same quantity the study builds from raw readings, by the same steps:
convert units, drop the impossible, average within a station and hour, then
average the stations.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from air_quality_intelligence.config.cities import CITIES
from air_quality_intelligence.ingestion.openaq import (
    fetch_locations_near,
    fetch_sensor_measurements,
    run_all,
    sensors_of,
)
from air_quality_intelligence.transform.units import UnitConversionError, normalize_concentration
from air_quality_intelligence.transform.validation import PLAUSIBLE_RANGES

CITY_HOUR_COLUMNS = ["city", "hour", "pollutant", "value", "station_count"]
SENSOR_COLUMNS = ["city", "station_id", "sensor_id", "pollutant"]

# How much history the record keeps. The study trained on one to nine weeks.
HISTORY_DAYS = 60

# Readings go on arriving for a day or two, so recent hours are read again.
OVERLAP_DAYS = 3


def find_sensors(
    cities: Iterable[str], start: datetime, end: datetime
) -> tuple[pd.DataFrame, dict]:
    """Every sensor near each city that was alive in the window, and failures."""

    stations = {
        location["id"]: city
        for city in cities
        for location in fetch_locations_near(*CITIES[city])
        if location.get("datetimeLast")
    }
    rows: list[tuple] = []

    def keep(station: int, sensors: list[dict]) -> None:
        for sensor in sensors:
            rows.append((stations[station], station, sensor["id"], sensor["parameter"]["name"]))

    failed = run_all(
        dict.fromkeys(stations), lambda station: sensors_of(station, start, end), keep
    )

    return pd.DataFrame(sorted(rows), columns=SENSOR_COLUMNS), failed


def station_hours(readings: pd.DataFrame, pollutant: str) -> pd.DataFrame:
    """One sensor's readings as a sum and a count per hour, in AQI units.

    A sum and a count rather than a mean, so that two sensors of one station
    combine into exactly the mean of all their readings.
    """

    empty = pd.DataFrame({"hour": pd.to_datetime([], utc=True), "total": [], "count": []})

    if readings.empty:
        return empty

    values = pd.to_numeric(readings["value"], errors="coerce").astype("float64")
    factor = pd.Series(np.nan, index=readings.index)

    for unit in readings["unit"].unique():
        try:
            # Every conversion is a multiplication, so one value shows it.
            scale = normalize_concentration(pollutant, 1.0, unit)[0]
        except UnitConversionError:
            continue

        factor[readings["unit"] == unit] = scale

    converted = values * factor
    low, high = PLAUSIBLE_RANGES[pollutant]
    usable = np.isfinite(converted) & converted.between(low, high)

    if not usable.any():
        return empty

    hours = pd.to_datetime(readings.loc[usable, "ts"], utc=True).dt.floor("h")

    return (
        pd.DataFrame({"hour": hours, "value": converted[usable]})
        .groupby("hour")["value"]
        .agg(total="sum", count="count")
        .reset_index()
    )


def city_hours(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """City means from station sums, every station counting once."""

    if not parts:
        return pd.DataFrame(columns=CITY_HOUR_COLUMNS)

    keys = ["city", "hour", "pollutant"]
    stations = (
        pd.concat(parts, ignore_index=True)
        .groupby([*keys, "station_id"], as_index=False)[["total", "count"]]
        .sum()
    )
    stations["value"] = stations["total"] / stations["count"]

    return stations.groupby(keys, as_index=False).agg(
        value=("value", "mean"), station_count=("station_id", "nunique")
    )


def collect(
    sensors: pd.DataFrame, start: datetime, end: datetime, progress=print
) -> tuple[pd.DataFrame, dict]:
    """Read every sensor over the window and reduce it to city hours."""

    tasks = {
        (row.city, row.station_id, row.sensor_id, row.pollutant): None
        for row in sensors.itertuples(index=False)
    }
    parts: list[pd.DataFrame] = []
    done = 0

    def keep(key: tuple, hours: pd.DataFrame) -> None:
        nonlocal done
        city, station, _, pollutant = key
        done += 1

        if not hours.empty:
            parts.append(hours.assign(city=city, station_id=station, pollutant=pollutant))

        if done % 50 == 0 or done == len(tasks):
            progress(f"  {done}/{len(tasks)} sensors")

    failed = run_all(
        tasks,
        lambda key: station_hours(fetch_sensor_measurements(key[2], start, end), key[3]),
        keep,
    )

    return city_hours(parts), failed


def merge(stored: pd.DataFrame, fresh: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Add fresh hours to the record, and drop what is older than it keeps.

    An hour already stored is replaced only if at least as many stations are
    behind the new value. Late readings therefore improve it, and a run in
    which some requests failed cannot make it worse.
    """

    parts = [f.assign(_new=i) for i, f in enumerate((stored, fresh)) if not f.empty]

    if not parts:
        return pd.DataFrame(columns=CITY_HOUR_COLUMNS)

    both = pd.concat(parts, ignore_index=True)

    both["hour"] = pd.to_datetime(both["hour"], utc=True)
    oldest = pd.Timestamp(now) - timedelta(days=HISTORY_DAYS)

    return (
        both[both["hour"] >= oldest]
        .sort_values(["city", "pollutant", "hour", "station_count", "_new"])
        .drop_duplicates(["city", "pollutant", "hour"], keep="last")
        .sort_values(["city", "hour", "pollutant"])
        .reset_index(drop=True)[CITY_HOUR_COLUMNS]
    )

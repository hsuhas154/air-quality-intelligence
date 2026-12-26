"""One day of the live forecast: collect, settle, forecast, save.

Needs no database. Everything it remembers is in the record directory, which
on GitHub is the `live-record` branch:

    forecasts.csv        every forecast ever issued, never changed
    outcomes.csv         what the AQI turned out to be
    runs.csv             when the job ran and what it could not fetch
    sensors.csv          which sensors to read, refreshed weekly
    city_hours/          the last 60 days of concentrations, a file a day

    python scripts/run_live_forecast.py --record path/to/record
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from air_quality_intelligence.config.datasets import LIVE_CITIES
from air_quality_intelligence.config.settings import settings
from air_quality_intelligence.ingestion.openaq import usage
from air_quality_intelligence.live.collect import (
    CITY_HOUR_COLUMNS,
    HISTORY_DAYS,
    OVERLAP_DAYS,
    SENSOR_COLUMNS,
    collect,
    find_sensors,
    merge,
)
from air_quality_intelligence.live.forecast import (
    FORECAST_COLUMNS,
    OUTCOME_COLUMNS,
    append_only,
    forecast_today,
    issue,
    settle,
)

SENSORS_VALID_DAYS = 7
RUN_COLUMNS = ["ran_at", "read_from", "sensors", "failed", "issued", "settled", "code"]


def read(path: Path, columns: list[str], dates: tuple[str, ...] = ()) -> pd.DataFrame:
    """A record file, or an empty one with the right columns."""

    if not path.exists():
        return pd.DataFrame(columns=columns)

    return pd.read_csv(path, parse_dates=list(dates), keep_default_na=True)


def read_hours(record: Path) -> pd.DataFrame:
    files = sorted((record / "city_hours").glob("*.csv"))

    if not files:
        return pd.DataFrame(columns=CITY_HOUR_COLUMNS)

    return pd.concat([pd.read_csv(f, parse_dates=["hour"]) for f in files], ignore_index=True)


def write_hours(record: Path, hours: pd.DataFrame) -> None:
    """One file a day, so that a run changes a few small files and no more."""

    folder = record / "city_hours"
    folder.mkdir(parents=True, exist_ok=True)
    kept = set()

    for day, rows in hours.groupby(hours["hour"].dt.strftime("%Y-%m-%d")):
        rows.to_csv(folder / f"{day}.csv", index=False, float_format="%.6f")
        kept.add(f"{day}.csv")

    for old in folder.glob("*.csv"):
        if old.name not in kept:
            old.unlink()


def extend(path: Path, columns: list[str], new: pd.DataFrame) -> pd.DataFrame:
    """Append to a file that is never rewritten, and return all of it."""

    if not new.empty:
        new[columns].to_csv(path, mode="a", header=not path.exists(), index=False)

    return read(path, columns)


def refresh_sensors(known: pd.DataFrame, start: datetime, now: datetime) -> pd.DataFrame:
    """Look for sensors again, forgetting none because a request failed.

    The list is used for a week. A station whose sensors could not be listed
    keeps the ones it had, and a search that fails altogether changes nothing,
    so it is tried again the next day.
    """

    # A station that has been quiet for less than the life of the list is still
    # asked, or it would be missing for up to a week after it came back.
    since = min(start, now - timedelta(days=SENSORS_VALID_DAYS))

    try:
        found, failed = find_sensors(LIVE_CITIES, since, now)
    except Exception as error:
        if known.empty:
            raise

        print(f"Sensor search failed, using the list of {known['found_at'].max()}: {error}")
        return known

    kept = known[known["station_id"].isin(failed)]
    print(f"Found {len(found)} sensors; {len(failed)} station lists failed, {len(kept)} kept.")

    return append_only(kept, found.assign(found_at=pd.Timestamp(now)))


def main(record: Path, now: datetime) -> int:
    if not settings.openaq_api_key:
        raise RuntimeError("OPENAQ_API_KEY is required.")

    record.mkdir(parents=True, exist_ok=True)
    past = read(record / "forecasts.csv", FORECAST_COLUMNS)

    # The schedule starts the job more than once a day, in case GitHub starts
    # one late or not at all. Only the first that forecasts every city works.
    if set(LIVE_CITIES) <= forecast_today(past, now):
        print("Every city already has today's forecast. Nothing to do.")
        return 0

    stored = read_hours(record)
    start = now - timedelta(days=HISTORY_DAYS)

    if not stored.empty:
        # From the last stored hour, so that missed days are filled in too.
        start = max(start, stored["hour"].max() - timedelta(days=OVERLAP_DAYS))

    start = pd.Timestamp(start).floor("h").to_pydatetime()
    sensors = read(record / "sensors.csv", [*SENSOR_COLUMNS, "found_at"], ("found_at",))
    stale = sensors.empty or now - sensors["found_at"].max() > timedelta(days=SENSORS_VALID_DAYS)

    if stale:
        sensors = refresh_sensors(sensors, start, now)
        sensors.to_csv(record / "sensors.csv", index=False)

    print(f"Reading {len(sensors)} sensors from {start:%Y-%m-%d %H:%M} UTC.", flush=True)
    fresh, failed = collect(sensors, start, now, progress=lambda line: print(line, flush=True))

    print(usage())

    for key, reason in failed.items():
        print(f"  could not read {key}: {reason[:160]}")

    # Lines starting "::" become notes on the run's page and in GitHub's email.
    nothing_read = not sensors.empty and len(failed) == len(sensors)

    if nothing_read:
        first = next(iter(failed.values()))
        print(f"::error::No sensor could be read. OpenAQ's first answer: {first[:200]}")
    elif len(failed) > len(sensors) / 2:
        print(f"::warning::{len(failed)} of {len(sensors)} sensors could not be read.")

    hours = merge(stored, fresh, now)
    write_hours(record, hours)

    outcomes = read(record / "outcomes.csv", OUTCOME_COLUMNS)
    settled = settle(hours, past, outcomes, now)
    new = issue(hours, past, LIVE_CITIES, now)
    everything = extend(record / "forecasts.csv", FORECAST_COLUMNS, new)
    extend(record / "outcomes.csv", OUTCOME_COLUMNS, settled)
    assert len(everything) == len(append_only(past, new))

    made = int(new["sarima"].notna().sum())
    run = (now, start, len(sensors), len(failed), made, len(settled), os.environ.get("GITHUB_SHA"))
    extend(record / "runs.csv", RUN_COLUMNS, pd.DataFrame([run], columns=RUN_COLUMNS))

    print(f"\nIssued {made} forecasts, settled {len(settled)} outcomes.")

    if not new.empty:
        shown = ["city", "origin", "horizon", "persistence", "sarima", "low", "high", "note"]
        print(new[shown].to_string(index=False))

    # A run that read nothing, or could forecast nothing, should show as failed.
    return 1 if nothing_read or (not made and not new.empty) else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True, help="The record directory.")
    sys.exit(main(parser.parse_args().record, datetime.now(UTC)))

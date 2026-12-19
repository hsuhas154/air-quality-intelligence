"""Download one dataset's OpenAQ measurements.

A dataset is a fixed set of cities over a fixed window, so running this months
later fetches the same hours. A run that is interrupted can simply be started
again: sensors already stored are skipped.

    python scripts/ingest_openaq.py --dataset replication
"""

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
from sqlalchemy import text
from sqlalchemy.engine import Engine

from air_quality_intelligence.config.datasets import DATASETS, STUDY, Dataset
from air_quality_intelligence.config.settings import settings
from air_quality_intelligence.db.engine import get_engine
from air_quality_intelligence.db.measurements import insert_measurements
from air_quality_intelligence.db.stations import insert_station
from air_quality_intelligence.ingestion.openaq import (
    POLLUTANTS,
    fetch_active_sensors,
    fetch_location,
    fetch_locations_near,
    fetch_sensor_measurements,
)

# Enough to use the sixty requests a minute OpenAQ allows when pages are slow to
# come back. They share one clock, so they never exceed it.
WORKERS = 15


def stored_feeds(engine: Engine) -> set[tuple[int, str]]:
    """Station and pollutant pairs that already hold measurements.

    A sensor is written in one transaction, so a pair is either complete or
    absent, never half done.
    """

    with engine.connect() as connection:
        rows = connection.execute(
            text("SELECT DISTINCT station_id, pollutant FROM measurements")
        ).all()

    return {(int(station_id), pollutant) for station_id, pollutant in rows}


def register_stations(engine: Engine, dataset: Dataset) -> list[tuple[str, dict]]:
    """Store every usable station near each city, and return them."""

    stations = []

    for city, (latitude, longitude) in dataset.coordinates.items():
        for location in fetch_locations_near(latitude, longitude):
            coordinates = location.get("coordinates") or {}

            if not location.get("datetimeLast") or None in (
                coordinates.get("latitude"),
                coordinates.get("longitude"),
            ):
                continue

            insert_station(
                engine=engine,
                station_id=location["id"],
                name=location["name"],
                city=city,
                state=None,
                latitude=coordinates["latitude"],
                longitude=coordinates["longitude"],
            )
            stations.append((city, location))

    return stations


def sensors_of(location_id: int, dataset: Dataset) -> list[dict]:
    """The station's sensors that could hold readings from the window.

    One station's sensor list fails on OpenAQ's side every time, while its own
    record lists the same sensors without saying when they were alive. Those
    are then all asked, and a retired one simply returns nothing.
    """

    try:
        return fetch_active_sensors(location_id, dataset.start, dataset.end)
    except httpx.HTTPStatusError:
        return [
            sensor
            for sensor in fetch_location(location_id).get("sensors", [])
            if (sensor.get("parameter") or {}).get("name") in POLLUTANTS
        ]


def run_all(tasks: dict, worker, on_result) -> dict:
    """Run worker(task) for every task, then retry the failures once.

    A server error often clears within minutes, by which time the first pass
    has finished. Returns what still failed, with the reason.
    """

    failed: dict = {}

    for _ in range(2):
        pending, failed = (failed or tasks), {}

        with ThreadPoolExecutor(WORKERS) as pool:
            futures = {pool.submit(worker, task): task for task in pending}

            for future in as_completed(futures):
                task = futures[future]

                try:
                    result = future.result()
                except Exception as error:
                    failed[task] = f"{type(error).__name__}: {error}"
                    continue

                on_result(task, result)

        if not failed:
            break

    return failed


def main(dataset: Dataset) -> int:
    """Download everything missing. Returns how many fetches failed for good."""

    if not settings.openaq_api_key:
        raise RuntimeError("OPENAQ_API_KEY is required.")

    engine = get_engine(dataset.database_url)
    stored = stored_feeds(engine)

    if dataset is STUDY and stored:
        raise RuntimeError(
            "The study database already holds its measurements, and the study is "
            "frozen: late-arriving readings would change published numbers."
        )

    print(f"Dataset {dataset.name}: {', '.join(dataset.cities)}")
    print(f"Window: {dataset.start:%Y-%m-%d %H:%M} to {dataset.end:%Y-%m-%d %H:%M} UTC")

    stations = register_stations(engine, dataset)
    names = {location["id"]: (city, location["name"]) for city, location in stations}
    sensors: dict[tuple[int, int, str], None] = {}

    def keep(location_id: int, found: list[dict]) -> None:
        for sensor in found:
            sensors[(location_id, sensor["id"], sensor["parameter"]["name"])] = None

    failures = {
        f"sensor list of station {task}": reason
        for task, reason in run_all(
            dict.fromkeys(names),
            lambda location_id: sensors_of(location_id, dataset),
            keep,
        ).items()
    }

    # Two sensors for one pollutant cannot be told apart in the table, so such
    # a pair is fetched again rather than assumed complete.
    per_feed = Counter((station, pollutant) for station, _, pollutant in sensors)
    wanted = {
        key: None
        for key in sensors
        if (key[0], key[2]) not in stored or per_feed[(key[0], key[2])] > 1
    }
    print(
        f"Stations: {len(stations)}. Sensors in the window: {len(sensors)}, "
        f"of which {len(sensors) - len(wanted)} are already stored."
    )

    done = Counter()
    empty: list[str] = []

    def store(key: tuple[int, int, str], frame) -> None:
        station, sensor, pollutant = key
        city, name = names[station]
        rows = insert_measurements(engine=engine, station_id=station, df=frame)
        done["sensors"] += 1
        done["rows"] += rows
        done[city] += rows

        if not len(frame):
            empty.append(f"{city} | {name} | sensor {sensor} | {pollutant}")

        if done["sensors"] % 20 == 0 or done["sensors"] == len(wanted):
            print(
                f"  {done['sensors']}/{len(wanted)} sensors, {done['rows']:,} measurements",
                flush=True,
            )

    if wanted:
        for key, reason in run_all(
            wanted,
            lambda key: fetch_sensor_measurements(
                sensor_id=key[1], start=dataset.start, end=dataset.end
            ),
            store,
        ).items():
            city, name = names[key[0]]
            failures[f"{city} | {name} | sensor {key[1]} | {key[2]}"] = reason

    print("\n=== INGESTION COMPLETE ===")

    for city in dataset.cities:
        print(f"  {city}: {done[city]:,} measurements stored")

    print(f"Sensors that returned nothing: {len(empty)}")

    for line in empty:
        print(f"  {line}")

    print(f"Fetches failed: {len(failures)}")

    if failures:
        print(
            "\n  WARNING: these failed twice. They are not stations without data. "
            "Run the same command again to fetch only what is missing."
        )

        for what, reason in failures.items():
            print(f"  {what}: {reason}")

    return len(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    sys.exit(1 if main(DATASETS[parser.parse_args().dataset]) else 0)

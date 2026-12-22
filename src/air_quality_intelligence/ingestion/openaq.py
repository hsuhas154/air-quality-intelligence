from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd

from air_quality_intelligence.config.settings import settings

MAX_PAGE_SIZE = 1000
POLLUTANTS = frozenset({"pm25", "pm10", "no2", "so2", "o3", "co"})

# A request that fails on the server or in transit is tried this many times.
MAX_ATTEMPTS = 5

# Client-error codes that mean "try again" rather than "this is wrong". OpenAQ
# answers 408 when its own query runs too long.
TRANSIENT_CODES = frozenset({408, 425})

# A sensor is read this many days at a time. The further into a result a page
# lies, the longer OpenAQ takes to reach it, until it times out: a 90-day
# request began failing from its fourth page on. At a reading every quarter of
# an hour ten days fit on the first page.
CHUNK_DAYS = 10

# Enough to use the sixty requests a minute OpenAQ allows when pages are slow to
# come back. They share one clock, so they never exceed it.
WORKERS = 15

# OpenAQ's free tier allows 60 requests a minute and 2,000 an hour for each
# key, and going over again and again can get the account suspended. Pacing to
# the minute alone ran at about 2,900 an hour on 19 December 2026, and the
# account was suspended the next day. Every request this process sends is now
# counted against both limits, with a margin, before it is sent.
LIMITS = ((55, 60.0), (1800, 3600.0))

# OpenAQ also says in each response how many requests are left. Every thread
# waits on the same clock, so running several at once never turns into a
# burst of refusals.
_pause_lock = threading.Lock()
_pause_until = 0.0
_sent: deque[float] = deque()


def _wait_for_quota() -> None:
    """Wait until one more request stays inside every limit, and count it."""

    while True:
        with _pause_lock:
            now = time.monotonic()
            longest = max(seconds for _, seconds in LIMITS)

            while _sent and now - _sent[0] >= longest:
                _sent.popleft()

            wait = _pause_until - now

            for count, seconds in LIMITS:
                recent = [moment for moment in _sent if now - moment < seconds]

                if len(recent) >= count:
                    wait = max(wait, recent[len(recent) - count] + seconds - now)

            if wait <= 0:
                _sent.append(now)
                return

        time.sleep(wait)


def _pause(seconds: float) -> None:
    global _pause_until

    with _pause_lock:
        _pause_until = max(_pause_until, time.monotonic() + seconds)


def _get_results(path: str, params: dict | None = None) -> list[dict]:
    """GET one page of results, within the rate limit and with retries.

    Being told to wait is not a failure and does not use up an attempt. The
    earlier version retried a refusal after at most eight seconds and then
    gave up, inside a limit that resets every sixty.
    """

    headers = {"X-API-Key": settings.openaq_api_key}
    attempt = 0

    while True:
        _wait_for_quota()

        try:
            with httpx.Client(timeout=60, headers=headers) as client:
                response = client.get(f"{settings.openaq_base_url}{path}", params=params)

            refused = response.status_code == 429

            if refused or response.headers.get("x-ratelimit-remaining") == "0":
                _pause(float(response.headers.get("x-ratelimit-reset", 10)) + 1)

            if refused:
                continue

            response.raise_for_status()

            return response.json().get("results", [])
        except httpx.HTTPError as error:
            attempt += 1
            permanent = (
                isinstance(error, httpx.HTTPStatusError)
                and error.response.status_code < 500
                and error.response.status_code not in TRANSIENT_CODES
            )

            if permanent or attempt >= MAX_ATTEMPTS:
                raise

            time.sleep(2**attempt)


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _fetch_measurement_page(
    sensor_id: int,
    start: datetime,
    end: datetime,
    page: int,
    limit: int,
) -> list[dict]:
    """Fetch one page of raw measurements for an OpenAQ sensor."""

    return _get_results(
        f"/sensors/{sensor_id}/measurements",
        {"datetime_from": _utc(start), "datetime_to": _utc(end), "limit": limit, "page": page},
    )


def fetch_sensor_measurements(
    sensor_id: int,
    start: datetime,
    end: datetime,
    limit: int = MAX_PAGE_SIZE,
    max_pages: int = 100,
) -> pd.DataFrame:
    """Fetch every raw measurement for one OpenAQ sensor in a time window.

    OpenAQ caps a single response at MAX_PAGE_SIZE results. A request that
    spans more observations than that is silently truncated to one page, so
    this walks the pages until the window is exhausted.

    At quarter-hourly resolution one page covers only about 10 days, which is
    why a multi-week window must be paginated rather than requested in one
    call.
    """

    if limit > MAX_PAGE_SIZE:
        raise ValueError(
            f"OpenAQ allows at most {MAX_PAGE_SIZE} results per page."
        )

    records: list[dict] = []
    seen: set[str] = set()
    chunk_start = start

    while chunk_start < end:
        chunk_end = min(chunk_start + timedelta(days=CHUNK_DAYS), end)

        for page in range(1, max_pages + 1):
            rows = _fetch_measurement_page(
                sensor_id=sensor_id,
                start=chunk_start,
                end=chunk_end,
                page=page,
                limit=limit,
            )

            for row in rows:
                period = row.get("period") or {}
                datetime_from = period.get("datetimeFrom") or {}
                timestamp = datetime_from.get("utc")

                # A reading with no timestamp cannot be placed in time, and
                # measurements.ts is NOT NULL, so storing it would abort the
                # whole insert for this sensor. It is not a measurement, so it
                # is dropped here, at the boundary.
                if not timestamp:
                    continue

                # The same observation must never be counted twice, whether
                # pages overlap or a reading falls on the edge of two chunks.
                if timestamp in seen:
                    continue

                seen.add(timestamp)

                records.append(
                    {
                        "sensor_id": sensor_id,
                        "ts": timestamp,
                        "pollutant": row.get("parameter", {}).get("name"),
                        "value": row.get("value"),
                        "unit": row.get("parameter", {}).get("units", ""),
                        "source": "openaq",
                    }
                )

            # A short page means this chunk is exhausted.
            if len(rows) < limit:
                break

        chunk_start = chunk_end

    return pd.DataFrame.from_records(records)


# OpenAQ caps the coordinate search radius at 25 km server-side.
MAX_LOCATION_RADIUS_M = 25000


def _fetch_location_page(
    latitude: float,
    longitude: float,
    radius: int,
    page: int,
    limit: int,
) -> list[dict]:
    """Fetch one page of OpenAQ locations around a point."""

    return _get_results(
        "/locations",
        {
            "coordinates": f"{latitude},{longitude}",
            "radius": radius,
            "limit": limit,
            "page": page,
        },
    )


def fetch_active_sensors(location_id: int, start: datetime, end: datetime) -> list[dict]:
    """A location's sensors that measure an AQI pollutant and lived in a window.

    Most CPCB stations also list retired sensors. Asking each of those for its
    measurements spends the rate limit on pages that come back empty.
    """

    active = []

    for sensor in _get_results(f"/locations/{location_id}/sensors", {"limit": MAX_PAGE_SIZE}):
        first = (sensor.get("datetimeFirst") or {}).get("utc")
        last = (sensor.get("datetimeLast") or {}).get("utc")

        if (sensor.get("parameter") or {}).get("name") not in POLLUTANTS or not first or not last:
            continue

        if pd.Timestamp(first) < end and pd.Timestamp(last) >= start:
            active.append(sensor)

    return active


def fetch_locations_near(
    latitude: float,
    longitude: float,
    radius: int = MAX_LOCATION_RADIUS_M,
    limit: int = MAX_PAGE_SIZE,
    max_pages: int = 100,
) -> list[dict]:
    """Every OpenAQ location within `radius` metres of a point.

    The search used to make one request with a limit of 100 and no page
    parameter, so anything past the hundredth result was never seen. In
    December 2026 the 25 km search around Delhi returns 101 locations, so
    that cap was cutting one off. This walks the pages the same way
    fetch_sensor_measurements does, and drops a location that appears on two
    pages.
    """

    if limit > MAX_PAGE_SIZE:
        raise ValueError(f"OpenAQ allows at most {MAX_PAGE_SIZE} results per page.")

    locations: list[dict] = []
    seen: set[int] = set()

    for page in range(1, max_pages + 1):
        rows = _fetch_location_page(latitude, longitude, radius, page, limit)

        for row in rows:
            if row.get("id") in seen:
                continue

            seen.add(row.get("id"))
            locations.append(row)

        if len(rows) < limit:
            break

    return locations


def fetch_recent_sensor_measurements(
    sensor_id: int,
    hours: int = 24,
) -> pd.DataFrame:
    """Fetch recent measurements for a sensor."""

    end = datetime.now(UTC)
    start = end - timedelta(hours=hours)

    return fetch_sensor_measurements(
        sensor_id=sensor_id,
        start=start,
        end=end,
    )


def fetch_location(location_id: int) -> dict:
    """Fetch metadata for one OpenAQ monitoring location."""

    results = _get_results(f"/locations/{location_id}")

    if not results:
        raise ValueError(f"OpenAQ location {location_id} was not found.")

    return results[0]


def sensors_of(location_id: int, start: datetime, end: datetime) -> list[dict]:
    """The station's sensors that could hold readings from the window.

    One station's sensor list fails on OpenAQ's side every time, while its own
    record lists the same sensors without saying when they were alive. Those
    are then all asked, and a retired one simply returns nothing.
    """

    try:
        return fetch_active_sensors(location_id, start, end)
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

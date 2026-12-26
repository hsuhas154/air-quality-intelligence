from __future__ import annotations

import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd

from air_quality_intelligence.config.settings import settings

MAX_PAGE_SIZE = 1000
POLLUTANTS = frozenset({"pm25", "pm10", "no2", "so2", "o3", "co"})

# A request that fails on the server or in transit is tried this many times.
MAX_ATTEMPTS = 3

# A sensor is read this many days at a time. The further into a result a page
# lies, the longer OpenAQ takes to reach it, until it times out: a 90-day
# request began failing from its fourth page on. At a reading every quarter of
# an hour ten days fit on the first page.
CHUNK_DAYS = 10

# Requests under way at once. They share one clock, so they never exceed it.
WORKERS = 4

# OpenAQ's free tier allows 60 requests a minute and 2,000 an hour for each
# key. Pacing to the minute alone ran at about 2,900 an hour on 19 December
# 2026, and the account was suspended the next day. Every request is counted
# against both limits before it is sent. The hour is held to half of what is
# allowed because another process using the same key keeps its own count.
LIMITS = ((40, 60.0), (1000, 3600.0))

# OpenAQ suspends accounts that repeatedly go over the limits (429) or
# repeatedly send queries too heavy to finish (408). After this many of either,
# the process sends nothing more: something is wrong that waiting will not fix.
MAX_REFUSALS = 3
MAX_TIMEOUTS = 5

_lock = threading.Lock()
_pause_until = 0.0
_sent: deque[float] = deque()
_counts: Counter = Counter()
_stopped: str | None = None


class OpenAQStopped(RuntimeError):
    """Nothing more may be sent to OpenAQ by this process."""


class QueryTooSlow(RuntimeError):
    """OpenAQ could not finish this query. Sending it again would not help."""


def usage() -> str:
    """What this process has asked of OpenAQ, for the end of a run's log."""

    return (
        f"OpenAQ requests: {_counts['requests']}. Refused for rate (429): "
        f"{_counts['refused']}. Timed out (408): {_counts['timed out']}."
    )


def _wait_for_quota() -> None:
    """Wait until one more request stays inside every limit, and count it."""

    while True:
        with _lock:
            if _stopped:
                raise OpenAQStopped(_stopped)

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
                _counts["requests"] += 1
                return

        time.sleep(wait)


def _pause(seconds: float) -> None:
    global _pause_until

    with _lock:
        _pause_until = max(_pause_until, time.monotonic() + seconds)


def _count(what: str, most: int, reason: str) -> None:
    """Count something OpenAQ objected to, and stop the process at `most`."""

    global _stopped

    with _lock:
        _counts[what] += 1

        if _counts[what] >= most and not _stopped:
            _stopped = f"Stopped asking OpenAQ: {reason}"


def _get_results(path: str, params: dict | None = None) -> list[dict]:
    """GET one page of results, following what OpenAQ's documentation asks.

    429: wait for the limit to reset, then ask again.
    408: never send the same query again; the caller may ask for less.
    401 and 403: the key is not accepted, so nothing more is sent at all.
    A server error or a lost connection is tried again a few times.
    """

    headers = {"X-API-Key": settings.openaq_api_key}
    attempt = 0

    while True:
        _wait_for_quota()

        try:
            with httpx.Client(timeout=60, headers=headers) as client:
                response = client.get(f"{settings.openaq_base_url}{path}", params=params)

            code = response.status_code

            if code == 429 or response.headers.get("x-ratelimit-remaining") == "0":
                _pause(float(response.headers.get("x-ratelimit-reset", 60)) + 1)

            if code == 429:
                _count("refused", MAX_REFUSALS, f"{MAX_REFUSALS} were over the limit (429)")
                continue

            if code in (401, 403):
                _count("not accepted", 1, f"it did not accept the key ({code})")
                raise OpenAQStopped(_stopped)

            if code == 408:
                raise httpx.ReadTimeout("408 Request Timeout")

            response.raise_for_status()

            return response.json().get("results", [])
        except httpx.ReadTimeout as error:
            _count("timed out", MAX_TIMEOUTS, f"{MAX_TIMEOUTS} queries took too long (408)")
            raise QueryTooSlow(f"{error} for {path} {params}") from error
        except httpx.HTTPError as error:
            attempt += 1

            if not _may_pass(error) or attempt >= MAX_ATTEMPTS:
                raise

            time.sleep(2**attempt)


def _may_pass(error: Exception) -> bool:
    """Whether the same request could succeed if it were sent again."""

    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code >= 500

    return isinstance(error, httpx.TransportError)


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


def _fetch_chunk(
    sensor_id: int, start: datetime, end: datetime, limit: int, max_pages: int
) -> list[dict]:
    """Every page of one short window."""

    found: list[dict] = []

    for page in range(1, max_pages + 1):
        rows = _fetch_measurement_page(
            sensor_id=sensor_id, start=start, end=end, page=page, limit=limit
        )
        found += rows

        # A short page means this window is exhausted.
        if len(rows) < limit:
            break

    return found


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
    call. A window that OpenAQ cannot finish in time is asked for once more as
    two halves, and never again as it was.
    """

    if limit > MAX_PAGE_SIZE:
        raise ValueError(
            f"OpenAQ allows at most {MAX_PAGE_SIZE} results per page."
        )

    records: list[dict] = []
    seen: set[str] = set()
    chunks: deque[tuple[datetime, datetime, bool]] = deque()

    while start < end:
        chunk_end = min(start + timedelta(days=CHUNK_DAYS), end)
        chunks.append((start, chunk_end, True))
        start = chunk_end

    while chunks:
        chunk_start, chunk_end, may_halve = chunks.popleft()

        try:
            rows = _fetch_chunk(sensor_id, chunk_start, chunk_end, limit, max_pages)
        except QueryTooSlow:
            if not may_halve:
                raise

            middle = chunk_start + (chunk_end - chunk_start) / 2
            chunks.appendleft((middle, chunk_end, False))
            chunks.appendleft((chunk_start, middle, False))
            continue

        for row in rows:
            period = row.get("period") or {}
            datetime_from = period.get("datetimeFrom") or {}
            timestamp = datetime_from.get("utc")

            # A reading with no timestamp cannot be placed in time, and
            # measurements.ts is NOT NULL, so storing it would abort the whole
            # insert for this sensor. It is not a measurement, so it is
            # dropped here, at the boundary.
            if not timestamp:
                continue

            # The same observation must never be counted twice, whether pages
            # overlap or a reading falls on the edge of two chunks.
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
    except (httpx.HTTPStatusError, QueryTooSlow):
        return [
            sensor
            for sensor in fetch_location(location_id).get("sensors", [])
            if (sensor.get("parameter") or {}).get("name") in POLLUTANTS
        ]


def run_all(tasks: dict, worker, on_result) -> dict:
    """Run worker(task) for every task, then retry once what may still pass.

    A server error often clears within minutes, by which time the first pass
    has finished. A query that was too slow, or that OpenAQ rejected, is not
    sent again. Returns what failed, with the reason.
    """

    failed: dict = {}
    pending = list(tasks)

    for _ in range(2):
        again = []

        with ThreadPoolExecutor(WORKERS) as pool:
            futures = {pool.submit(worker, task): task for task in pending}

            for future in as_completed(futures):
                task = futures[future]

                try:
                    result = future.result()
                except Exception as error:
                    failed[task] = f"{type(error).__name__}: {error}"

                    if _may_pass(error):
                        again.append(task)

                    continue

                failed.pop(task, None)
                on_result(task, result)

        pending = again

        if not pending:
            break

    return failed

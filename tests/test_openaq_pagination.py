from collections import Counter, deque
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest

from air_quality_intelligence.ingestion import openaq
from air_quality_intelligence.ingestion.openaq import (
    MAX_PAGE_SIZE,
    fetch_active_sensors,
    fetch_locations_near,
    fetch_sensor_measurements,
)


def _observations(count):
    base = datetime(2026, 7, 1, tzinfo=UTC)
    return [
        {
            "period": {"datetimeFrom": {"utc": (base + timedelta(minutes=15 * i)).isoformat()}},
            "parameter": {"name": "pm25", "units": "µg/m³"},
            "value": float(i),
        }
        for i in range(count)
    ]


def _install(monkeypatch, pages):
    class FakeResponse:
        status_code = 200
        headers = {}

        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            return FakeResponse({"results": pages(params or {})})

    monkeypatch.setattr(httpx, "Client", FakeClient)


def test_a_window_longer_than_one_page_is_fully_retrieved(monkeypatch):
    total = MAX_PAGE_SIZE * 2 + 137
    data = _observations(total)

    def pages(params):
        limit, page = params["limit"], params["page"]
        return data[(page - 1) * limit: page * limit]

    _install(monkeypatch, pages)

    df = fetch_sensor_measurements(
        1, datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 8, 1, tzinfo=UTC)
    )

    assert len(df) == total
    assert df["ts"].nunique() == total


def test_overlapping_pages_are_not_double_counted(monkeypatch):
    data = _observations(MAX_PAGE_SIZE + 500)

    def pages(params):
        limit, page = params["limit"], params["page"]
        start = max(0, (page - 1) * limit - 50)
        return data[start: start + limit]

    _install(monkeypatch, pages)

    df = fetch_sensor_measurements(
        1, datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 8, 1, tzinfo=UTC)
    )

    assert len(df) == df["ts"].nunique()


def test_a_short_page_ends_pagination(monkeypatch):
    data = _observations(17)
    calls = []

    def pages(params):
        calls.append(params["page"])
        return data

    _install(monkeypatch, pages)

    df = fetch_sensor_measurements(
        1, datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 2, tzinfo=UTC)
    )

    assert len(df) == 17
    assert calls == [1]


def test_a_reading_without_a_timestamp_is_dropped(monkeypatch):
    """measurements.ts is NOT NULL, so one such row would abort the insert.

    The deduplication also used to record the missing timestamp as seen, so
    the first undated reading was kept and only later ones were dropped.
    """
    data = _observations(5)
    data[1] = {**data[1], "period": {}}
    data[3] = {**data[3], "period": {"datetimeFrom": {}}}

    _install(monkeypatch, lambda params: data)
    df = fetch_sensor_measurements(
        1, datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 2, tzinfo=UTC)
    )

    assert len(df) == 3
    assert df["ts"].notna().all()


def _locations(count):
    return [{"id": 1000 + i, "name": f"Location {i}"} for i in range(count)]


def test_the_location_search_returns_every_page(monkeypatch):
    """Delhi has 101 locations in range; one request of 100 lost the last."""
    data = _locations(101)

    def pages(params):
        limit, page = params["limit"], params["page"]
        return data[(page - 1) * limit: page * limit]

    _install(monkeypatch, pages)
    found = fetch_locations_near(28.6, 77.2, limit=100)

    assert len(found) == 101
    assert {row["id"] for row in found} == {row["id"] for row in data}


def test_a_location_on_two_pages_is_kept_once(monkeypatch):
    data = _locations(150)

    def pages(params):
        limit, page = params["limit"], params["page"]
        start = max(0, (page - 1) * limit - 10)
        return data[start: start + limit]

    _install(monkeypatch, pages)
    found = fetch_locations_near(28.6, 77.2, limit=100)

    assert len(found) == len({row["id"] for row in found}) == 150


def test_the_location_search_asks_for_the_full_radius_and_page_size(monkeypatch):
    calls = []

    def pages(params):
        calls.append(params)
        return _locations(3)

    _install(monkeypatch, pages)
    fetch_locations_near(28.6, 77.2)

    assert calls[0]["radius"] == 25000
    assert calls[0]["limit"] == MAX_PAGE_SIZE
    assert calls[0]["page"] == 1
    assert len(calls) == 1


def _serve(monkeypatch, responses):
    """Answer each request with the next (status, headers, results)."""
    slept, queue = [], list(responses)

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            status, headers, results = queue.pop(0)
            request = httpx.Request("GET", url)
            return httpx.Response(
                status, headers=headers, json={"results": results}, request=request
            )

    monkeypatch.setattr(httpx, "Client", FakeClient)
    clock = [0.0]

    def sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(openaq, "_pause_until", 0.0)
    monkeypatch.setattr(openaq, "_sent", deque())
    monkeypatch.setattr(openaq, "_counts", Counter())
    monkeypatch.setattr(openaq, "_stopped", None)
    monkeypatch.setattr(openaq.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(openaq.time, "sleep", sleep)
    return slept, queue


def test_being_rate_limited_waits_for_the_reset_and_is_not_a_failure(monkeypatch):
    """Sixty a minute: giving up after eight seconds lost whole sensors."""
    refused = (429, {"x-ratelimit-reset": "40"}, [])
    slept, queue = _serve(monkeypatch, [refused, (200, {}, [{"id": 1}])])

    assert openaq._get_results("/locations") == [{"id": 1}]
    assert not queue
    assert max(slept) > 35


def test_a_server_error_is_retried_and_then_raised(monkeypatch):
    _serve(monkeypatch, [(500, {}, []), (200, {}, [{"id": 1}])])
    assert openaq._get_results("/locations") == [{"id": 1}]

    _, queue = _serve(monkeypatch, [(500, {}, [])] * openaq.MAX_ATTEMPTS)
    with pytest.raises(httpx.HTTPStatusError):
        openaq._get_results("/locations")
    assert not queue


def test_a_bad_request_is_not_retried(monkeypatch):
    _, queue = _serve(monkeypatch, [(404, {}, []), (200, {}, [])])
    with pytest.raises(httpx.HTTPStatusError):
        openaq._get_results("/locations/0")
    assert len(queue) == 1


def test_only_sensors_alive_in_the_window_are_asked_for(monkeypatch):
    def sensor(number, name, first, last):
        return {
            "id": number, "parameter": {"name": name},
            "datetimeFirst": {"utc": first}, "datetimeLast": {"utc": last},
        }

    sensors = [
        sensor(1, "pm25", "2025-01-01T00:00:00Z", "2026-12-01T00:00:00Z"),
        sensor(2, "pm25", "2017-01-01T00:00:00Z", "2018-02-22T00:00:00Z"),
        sensor(3, "pm25", "2026-10-01T00:00:00Z", "2026-12-01T00:00:00Z"),
        sensor(4, "temperature", "2025-01-01T00:00:00Z", "2026-12-01T00:00:00Z"),
        {"id": 5, "parameter": {"name": "no2"}},
    ]
    _install(monkeypatch, lambda params: sensors)
    found = fetch_active_sensors(
        1, datetime(2026, 6, 26, tzinfo=UTC), datetime(2026, 9, 24, tzinfo=UTC)
    )
    assert [s["id"] for s in found] == [1]


def test_repeated_refusals_stop_the_run(monkeypatch):
    """OpenAQ suspends accounts that go over the limit again and again."""
    _, queue = _serve(monkeypatch, [(429, {"x-ratelimit-reset": "40"}, [])] * 10)
    with pytest.raises(openaq.OpenAQStopped, match="429"):
        openaq._get_results("/locations")
    assert len(queue) == 10 - openaq.MAX_REFUSALS

    with pytest.raises(openaq.OpenAQStopped):
        openaq._get_results("/locations")
    assert len(queue) == 10 - openaq.MAX_REFUSALS


@pytest.mark.parametrize("code", [401, 403])
def test_a_key_that_is_not_accepted_ends_the_whole_run_at_one_request(monkeypatch, code):
    """After the suspension each run still asked for all 852 sensors."""
    monkeypatch.setattr(openaq, "WORKERS", 1)
    _, queue = _serve(monkeypatch, [(code, {}, [])] * 60)
    failed = openaq.run_all(
        dict.fromkeys(range(50)), lambda n: openaq._get_results(f"/sensors/{n}"), print
    )
    assert len(failed) == 50
    assert len(queue) == 59


def test_a_query_that_timed_out_is_never_sent_again(monkeypatch):
    _, queue = _serve(monkeypatch, [(408, {}, [])] * 4)
    failed = openaq.run_all({"a": None}, lambda _: openaq._get_results("/locations"), print)
    assert "QueryTooSlow" in failed["a"]
    assert len(queue) == 3


def test_repeated_timeouts_stop_the_run(monkeypatch):
    monkeypatch.setattr(openaq, "WORKERS", 1)
    _, queue = _serve(monkeypatch, [(408, {}, [])] * 60)
    failed = openaq.run_all(
        dict.fromkeys(range(50)), lambda n: openaq._get_results(f"/sensors/{n}"), print
    )
    assert len(failed) == 50
    assert len(queue) == 60 - openaq.MAX_TIMEOUTS


def _sensor_behind_a_slow_server(monkeypatch, longest):
    """Serve one sensor, timing out on any window longer than `longest`."""
    data = _observations(10 * 96)
    asked = []

    def page(sensor_id, start, end, page, limit):
        asked.append((start, end))

        if end - start > longest:
            raise openaq.QueryTooSlow("408")

        return [
            row for row in data
            if start <= pd.Timestamp(row["period"]["datetimeFrom"]["utc"]) <= end
        ]

    monkeypatch.setattr(openaq, "_fetch_measurement_page", page)
    return data, asked


def test_a_window_that_timed_out_is_asked_for_once_more_as_two_halves(monkeypatch):
    data, asked = _sensor_behind_a_slow_server(monkeypatch, timedelta(days=5))
    start = datetime(2026, 7, 1, tzinfo=UTC)
    df = fetch_sensor_measurements(1, start, start + timedelta(days=10))
    assert len(df) == df["ts"].nunique() == len(data)
    assert len(asked) == len(set(asked)) == 3


def test_a_window_whose_half_times_out_too_is_given_up(monkeypatch):
    _, asked = _sensor_behind_a_slow_server(monkeypatch, timedelta(days=1))
    start = datetime(2026, 7, 1, tzinfo=UTC)
    with pytest.raises(openaq.QueryTooSlow):
        fetch_sensor_measurements(1, start, start + timedelta(days=10))
    assert len(asked) == 2


def test_only_what_may_still_pass_is_tried_again(monkeypatch):
    tried = Counter()

    def worker(name):
        tried[name] += 1
        if name == "server" and tried[name] == 1:
            raise httpx.ConnectError("lost")
        if name == "broken":
            raise ValueError("not a network matter")
        return name

    kept = []
    failed = openaq.run_all(
        dict.fromkeys(["fine", "server", "broken"]), worker, lambda task, result: kept.append(task)
    )
    assert sorted(kept) == ["fine", "server"]
    assert list(failed) == ["broken"]
    assert tried == {"fine": 1, "server": 2, "broken": 1}


def test_the_limits_stay_well_inside_what_openaq_allows():
    source = (Path(openaq.__file__)).read_text()
    assert "LIMITS = ((40, 60.0), (1000, 3600.0))" in source


def test_a_long_window_is_read_in_short_chunks_with_nothing_lost_or_doubled(monkeypatch):
    """Deep pages time out, so no request may reach far into a result."""
    start = datetime(2026, 7, 1, tzinfo=UTC)
    end = start + timedelta(days=34)
    data = _observations(34 * 96)
    asked = []

    def pages(params):
        asked.append(params)
        low, high = (pd.Timestamp(params[k]) for k in ("datetime_from", "datetime_to"))
        rows = [r for r in data if low <= pd.Timestamp(r["period"]["datetimeFrom"]["utc"]) <= high]
        offset = (params["page"] - 1) * params["limit"]
        return rows[offset : offset + params["limit"]]

    _install(monkeypatch, pages)
    df = fetch_sensor_measurements(1, start, end)

    assert len(df) == df["ts"].nunique() == len(data)
    assert max(params["page"] for params in asked) == 1
    assert len(asked) == 4


def test_a_station_whose_sensor_list_fails_is_read_from_its_own_record(monkeypatch):
    def broken(location_id, start, end):
        request = httpx.Request("GET", "https://example.test")
        raise httpx.HTTPStatusError(
            "500", request=request, response=httpx.Response(500, request=request)
        )

    monkeypatch.setattr(openaq, "fetch_active_sensors", broken)
    monkeypatch.setattr(
        openaq,
        "fetch_location",
        lambda location_id: {
            "sensors": [
                {"id": 10, "parameter": {"name": "pm10"}},
                {"id": 11, "parameter": {"name": "temperature"}},
            ]
        },
    )
    window = datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 2, tzinfo=UTC)
    assert [sensor["id"] for sensor in openaq.sensors_of(1, *window)] == [10]


def test_requests_stay_under_the_hourly_limit_not_only_the_minute(monkeypatch):
    """Pacing to the minute alone sent about 2,900 an hour, and OpenAQ allows 2,000."""
    clock = [0.0]
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(openaq, "LIMITS", ((3, 60.0), (5, 3600.0)))
    monkeypatch.setattr(openaq, "_pause_until", 0.0)
    monkeypatch.setattr(openaq, "_sent", deque())
    monkeypatch.setattr(openaq.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(openaq.time, "sleep", sleep)
    sent_at = []

    for _ in range(6):
        openaq._wait_for_quota()
        sent_at.append(clock[0])

    assert sent_at[:3] == [0.0, 0.0, 0.0]
    assert sent_at[3:5] == [60.0, 60.0]
    assert sent_at[5] == 3600.0
    assert all(sum(0 <= sent_at[j] - sent_at[i] < 3600 for j in range(6)) <= 5 for i in range(6))

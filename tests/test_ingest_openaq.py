"""The OpenAQ ingestion script, exercised without the network or a database."""

import importlib.util
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from air_quality_intelligence.config.datasets import REPLICATION, STUDY

_spec = importlib.util.spec_from_file_location(
    "ingest_openaq", Path(__file__).resolve().parents[1] / "scripts" / "ingest_openaq.py"
)
ingest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ingest)


@pytest.fixture
def offline(monkeypatch):
    """One station with two sensors per city, and recorders for the database."""

    state = {"inserted": [], "stored": set(), "attempts": Counter(), "fails": {}}
    city_of = {c: i for i, c in enumerate(REPLICATION.coordinates.values(), start=1)}

    def locations(latitude, longitude):
        number = city_of[(latitude, longitude)]
        return [
            {
                "id": number, "name": f"Station {number}", "datetimeLast": {"utc": "x"},
                "coordinates": {"latitude": latitude, "longitude": longitude},
            }
        ]

    def sensors(location_id, start, end):
        return [
            {"id": location_id * 10 + i, "parameter": {"name": name}}
            for i, name in enumerate(("pm25", "no2"))
        ]

    def measurements(sensor_id, start, end):
        state["attempts"][sensor_id] += 1
        if state["attempts"][sensor_id] <= state["fails"].get(sensor_id, 0):
            raise RuntimeError("HTTP 503")
        return pd.DataFrame({"ts": ["2026-09-01T00:00:00Z"], "value": [20.0]})

    def insert(engine, station_id, df):
        state["inserted"].append(station_id)
        return len(df)

    monkeypatch.setattr(ingest.settings, "openaq_api_key", "test-key")
    monkeypatch.setattr(ingest, "get_engine", lambda url: None)
    monkeypatch.setattr(ingest, "stored_feeds", lambda engine: state["stored"])
    monkeypatch.setattr(ingest, "insert_station", lambda **kwargs: None)
    monkeypatch.setattr(ingest, "insert_measurements", insert)
    monkeypatch.setattr(ingest, "fetch_locations_near", locations)
    monkeypatch.setattr(ingest, "fetch_active_sensors", sensors)
    monkeypatch.setattr(ingest, "fetch_sensor_measurements", measurements)
    return state


def test_every_sensor_is_stored(offline, capsys):
    assert ingest.main(REPLICATION) == 0
    assert len(offline["inserted"]) == 2 * len(REPLICATION.cities)
    assert "Fetches failed: 0" in capsys.readouterr().out


def test_a_failure_that_clears_is_recovered_in_the_same_run(offline):
    offline["fails"] = {10: 1}
    assert ingest.main(REPLICATION) == 0
    assert offline["attempts"][10] == 2


def test_a_lasting_failure_is_named_and_the_rest_still_stored(offline, capsys):
    """A failed fetch used to be skipped silently, leaving a hole nobody saw."""
    offline["fails"] = {10: 9}
    assert ingest.main(REPLICATION) == 1

    report = capsys.readouterr().out
    assert len(offline["inserted"]) == 2 * len(REPLICATION.cities) - 1
    assert "WARNING" in report and "sensor 10" in report and "HTTP 503" in report


def test_a_second_run_fetches_only_what_is_missing(offline):
    offline["stored"] = {(1, "pm25"), (2, "no2")}
    ingest.main(REPLICATION)
    assert 10 not in offline["attempts"] and 21 not in offline["attempts"]
    assert len(offline["inserted"]) == 2 * len(REPLICATION.cities) - 2


def test_the_stored_study_cannot_be_added_to(offline):
    """Readings that arrived late would change numbers already published."""
    offline["stored"] = {(17, "pm25")}
    with pytest.raises(RuntimeError, match="frozen"):
        ingest.main(STUDY)
    assert not offline["inserted"]


def test_a_station_whose_sensor_list_fails_is_read_from_its_own_record(offline, monkeypatch):
    def broken(location_id, start, end):
        request = ingest.httpx.Request("GET", "https://example.test")
        response = ingest.httpx.Response(500, request=request)
        raise ingest.httpx.HTTPStatusError("500", request=request, response=response)

    monkeypatch.setattr(ingest, "fetch_active_sensors", broken)
    monkeypatch.setattr(
        ingest,
        "fetch_location",
        lambda location_id: {
            "sensors": [
                {"id": location_id * 10, "parameter": {"name": "pm10"}},
                {"id": location_id * 10 + 1, "parameter": {"name": "temperature"}},
            ]
        },
    )
    assert ingest.main(REPLICATION) == 0
    assert len(offline["inserted"]) == len(REPLICATION.cities)

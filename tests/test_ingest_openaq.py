"""The OpenAQ ingestion script, exercised without the network or a database."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "ingest_openaq", Path(__file__).resolve().parents[1] / "scripts" / "ingest_openaq.py"
)
ingest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ingest)


def location(location_id, sensors):
    return {
        "id": location_id,
        "name": f"Station {location_id}",
        "datetimeLast": {"utc": "2026-09-24T00:00:00Z"},
        "coordinates": {"latitude": 28.6, "longitude": 77.2},
        "sensors": [
            {"id": sensor_id, "parameter": {"name": pollutant}}
            for sensor_id, pollutant in sensors
        ],
    }


@pytest.fixture
def offline(monkeypatch):
    """Replace the network and the database with recorders."""

    inserted = []
    monkeypatch.setattr(ingest.settings, "openaq_api_key", "test-key")
    monkeypatch.setattr(ingest, "TARGET_CITIES", {"Delhi": (28.6, 77.2)})
    monkeypatch.setattr(ingest, "get_engine", lambda: None)
    monkeypatch.setattr(ingest, "insert_station", lambda **kwargs: None)
    monkeypatch.setattr(
        ingest,
        "fetch_city_locations",
        lambda city, latitude, longitude: [location(1, [(11, "pm25"), (12, "no2")])],
    )

    def insert_measurements(engine, station_id, df):
        inserted.append((station_id, len(df)))
        return len(df)

    monkeypatch.setattr(ingest, "insert_measurements", insert_measurements)
    return inserted


def test_a_failed_sensor_fetch_is_reported_and_the_run_continues(
    offline, monkeypatch, capsys
):
    """A failed fetch used to be skipped silently, leaving a hole nobody saw."""

    def fetch(sensor_id, start, end):
        if sensor_id == 11:
            raise RuntimeError("HTTP 503 after 3 attempts")
        return pd.DataFrame({"ts": ["2026-09-01T00:00:00Z"], "value": [20.0]})

    monkeypatch.setattr(ingest, "fetch_sensor_measurements", fetch)
    ingest.main(history_days=1)

    report = capsys.readouterr().out
    assert offline == [(1, 1)], "the healthy sensor must still be ingested"
    assert "Sensor fetches failed: 1" in report
    assert "sensor 11" in report
    assert "HTTP 503" in report


def test_a_clean_run_reports_no_failures(offline, monkeypatch, capsys):
    monkeypatch.setattr(
        ingest,
        "fetch_sensor_measurements",
        lambda sensor_id, start, end: pd.DataFrame(
            {"ts": ["2026-09-01T00:00:00Z"], "value": [20.0]}
        ),
    )
    ingest.main(history_days=1)

    report = capsys.readouterr().out
    assert "Sensor fetches failed: 0" in report
    assert "WARNING" not in report

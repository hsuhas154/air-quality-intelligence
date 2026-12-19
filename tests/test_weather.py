"""Weather storage and the ingestion report, without a database or network."""

import importlib.util
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from air_quality_intelligence.db.weather import insert_weather

_spec = importlib.util.spec_from_file_location(
    "ingest_weather", Path(__file__).resolve().parents[1] / "scripts" / "ingest_weather.py"
)
ingest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ingest)


class RecordingEngine:
    def __init__(self):
        self.rows = []

    def begin(self):
        rows = self.rows

        class Connection:
            def execute(self, query, params):
                rows.append(params)

        class Transaction:
            def __enter__(self):
                return Connection()

            def __exit__(self, *exc):
                return False

        return Transaction()


def weather(temps):
    return pd.DataFrame(
        {
            "ts": pd.date_range("2026-06-26", periods=len(temps), freq="h", tz="UTC"),
            "temp_c": temps,
            "humidity": [60.0] * len(temps),
            "wind_speed": [2.0] * len(temps),
            "wind_dir": [180.0] * len(temps),
            "blh": [np.nan] * len(temps),
        }
    )


def test_missing_weather_is_stored_as_null_not_nan():
    """IS NULL does not match NaN, so a NaN reading hides from every audit."""
    engine = RecordingEngine()
    insert_weather(engine, "Delhi", weather([np.nan, 28.4]))

    first, second = engine.rows
    assert first["temp_c"] is None
    assert first["blh"] is None
    assert second["temp_c"] == 28.4
    assert first["humidity"] == 60.0


def test_the_ingestion_report_names_every_empty_variable_and_its_span():
    frame = weather([np.nan, np.nan, 28.4])
    report = ingest.missing_weather_report(frame)

    assert len(report) == 2
    assert any("temp_c missing for 2 of 3 hours" in line for line in report)
    assert any("blh missing for 3 of 3 hours" in line for line in report)


def test_a_complete_frame_reports_nothing():
    frame = weather([27.0, 28.4])
    frame["blh"] = 900.0
    assert ingest.missing_weather_report(frame) == []


TODAY = date(2026, 12, 18)


def test_days_count_back_from_yesterday_as_before():
    start, end = ingest.resolve_window(90, None, None, "forecast", today=TODAY)
    assert end == date(2026, 12, 17)
    assert (end - start).days + 1 == 90


def test_fixed_dates_fetch_exactly_that_window():
    """--days moves with the calendar; repairing a record must not."""
    start, end = ingest.resolve_window(
        90, date(2026, 6, 26), date(2026, 9, 23), "historical", today=TODAY
    )
    assert (start, end) == (date(2026, 6, 26), date(2026, 9, 23))


def test_the_forecast_endpoint_is_refused_for_dates_it_cannot_serve():
    with pytest.raises(ValueError, match="--source historical"):
        ingest.resolve_window(
            90, date(2026, 6, 26), date(2026, 9, 23), "forecast", today=TODAY
        )


@pytest.mark.parametrize(
    "start, end",
    [(date(2026, 6, 26), None), (None, date(2026, 9, 23)), (date(2026, 9, 23), date(2026, 6, 26))],
)
def test_an_incomplete_or_reversed_window_is_refused(start, end):
    with pytest.raises(ValueError):
        ingest.resolve_window(90, start, end, "historical", today=TODAY)


def test_the_historical_source_reaches_the_fetch(monkeypatch):
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs)
        return weather([27.0])

    monkeypatch.setattr(ingest, "CITIES", {"Delhi": (28.6, 77.2)})
    monkeypatch.setattr(ingest, "get_engine", lambda url=None: None)
    monkeypatch.setattr(ingest, "holds_study_weather", lambda engine: False)
    monkeypatch.setattr(ingest, "insert_weather", lambda engine, city, frame: len(frame))
    monkeypatch.setattr(ingest, "fetch_hourly_weather", fetch)

    ingest.main(start=date(2026, 6, 26), end=date(2026, 9, 23), source="historical")

    assert calls[0]["base_url"] == ingest.HISTORICAL_FORECAST_URL
    assert calls[0]["start_date"] == "2026-06-26"
    assert calls[0]["end_date"] == "2026-09-23"


def test_a_dataset_fixes_the_cities_the_days_the_source_and_the_database(monkeypatch):
    calls, engines = [], []
    monkeypatch.setattr(ingest, "get_engine", engines.append)
    monkeypatch.setattr(ingest, "insert_weather", lambda engine, city, frame: len(frame))
    monkeypatch.setattr(
        ingest, "fetch_hourly_weather", lambda **kwargs: calls.append(kwargs) or weather([27.0])
    )
    dataset = ingest.DATASETS["replication"]
    ingest.main(dataset=dataset)

    assert engines == [dataset.database_url]
    assert len(calls) == len(dataset.cities)
    assert {(c["start_date"], c["end_date"], c["base_url"]) for c in calls} == {
        ("2026-06-26", "2026-09-23", ingest.HISTORICAL_FORECAST_URL)
    }


@pytest.mark.parametrize(
    "asked",
    [
        {"dataset": ingest.STUDY},
        {"start": date(2026, 9, 20), "end": date(2026, 9, 30), "source": "historical"},
    ],
)
def test_the_studys_weather_is_never_fetched_over(monkeypatch, asked):
    """insert_weather replaces what is there, and published numbers rest on it."""
    written = []
    monkeypatch.setattr(ingest, "get_engine", lambda url=None: None)
    monkeypatch.setattr(ingest, "holds_study_weather", lambda engine: True)
    monkeypatch.setattr(ingest, "insert_weather", lambda *args: written.append(args))
    monkeypatch.setattr(ingest, "fetch_hourly_weather", lambda **kwargs: weather([27.0]))

    with pytest.raises(RuntimeError, match="frozen"):
        ingest.main(**asked)

    assert not written

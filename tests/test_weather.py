"""Weather storage and the ingestion report, without a database or network."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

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

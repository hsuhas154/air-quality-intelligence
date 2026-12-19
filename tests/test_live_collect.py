"""The live record must hold the same quantity the study was built from."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from air_quality_intelligence.analysis.features import (
    _city_hourly_concentrations,
    _normalize_measurement_units,
)
from air_quality_intelligence.live import collect as live

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)


def raw(rows):
    frame = pd.DataFrame(rows, columns=["station_id", "ts", "pollutant", "value", "unit"])
    return frame.assign(city="Delhi")


def test_live_city_hours_equal_the_studys(capsys):
    """Every step that differs is a forecast made from something else."""
    noise = np.random.default_rng(0)
    rows = []
    for station in (1, 2, 3):
        for pollutant, unit in (("pm10", "µg/m³"), ("co", "µg/m³"), ("no2", "ppb")):
            for minute in range(0, 180, 15 * station):
                value = float(noise.uniform(50, 900 if pollutant == "co" else 150))
                ts = f"2026-12-19T{minute // 60:02d}:{minute % 60:02d}:00Z"
                rows.append((station, ts, pollutant, value, unit))
    rows += [
        (1, "2026-12-19T00:05:00Z", "pm10", 99999.0, "µg/m³"),
        (1, "2026-12-19T00:06:00Z", "pm10", np.nan, "µg/m³"),
        (2, "2026-12-19T00:07:00Z", "co", 0.0, "µg/m³"),
    ]
    frame = raw(rows)
    hour = pd.to_datetime(frame["ts"], utc=True).dt.floor("h")
    study = _city_hourly_concentrations(_normalize_measurement_units(frame.assign(hour=hour)))
    parts = [
        live.station_hours(group, pollutant).assign(
            city="Delhi", station_id=station, pollutant=pollutant
        )
        for (station, pollutant), group in frame.groupby(["station_id", "pollutant"])
    ]
    both = study.merge(
        live.city_hours(parts), on=["city", "hour", "pollutant"], how="outer", suffixes=("", "_l")
    )

    assert len(both) == len(study) == 9
    assert both["value_l"].tolist() == pytest.approx(both["value"].tolist())
    assert both["station_count_l"].tolist() == both["station_count"].tolist()


def hours(value, stations, hour="2026-12-19T06:00:00Z"):
    return pd.DataFrame(
        [("Delhi", pd.Timestamp(hour), "pm10", value, stations)], columns=live.CITY_HOUR_COLUMNS
    )


def test_late_readings_improve_an_hour_and_a_failed_run_cannot_spoil_it():
    better = live.merge(hours(100.0, 10), hours(110.0, 12), NOW)
    assert better["value"].tolist() == [110.0]

    kept = live.merge(hours(100.0, 10), hours(300.0, 1), NOW)
    assert kept["value"].tolist() == [100.0]


def test_the_record_forgets_what_is_older_than_it_keeps():
    merged = live.merge(hours(100.0, 10, "2026-10-01T06:00:00Z"), hours(1.0, 1), NOW)
    assert merged["value"].tolist() == [1.0]


def test_a_sensor_with_an_unknown_unit_contributes_nothing():
    frame = raw([(1, "2026-12-19T06:00:00Z", "pm10", 50.0, "furlongs")])
    assert live.station_hours(frame, "pm10").empty

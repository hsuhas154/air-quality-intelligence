"""The live record is only evidence if its rules cannot be broken by accident."""

import importlib.util
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from air_quality_intelligence.live import forecast as live
from air_quality_intelligence.live.collect import SENSOR_COLUMNS

_spec = importlib.util.spec_from_file_location(
    "run_live_forecast", Path(__file__).resolve().parents[1] / "scripts" / "run_live_forecast.py"
)
job = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(job)

NOW = datetime(2026, 12, 19, 12, 20, tzinfo=UTC)
NONE_YET = pd.DataFrame(columns=live.FORECAST_COLUMNS)
NO_OUTCOMES = pd.DataFrame(columns=live.OUTCOME_COLUMNS)


def record(days=20, last="2026-12-19T09:00:00Z", pm10=150.0, cities=("Delhi",)):
    """A city's hourly concentrations, PM10 setting the AQI and drifting."""
    hours = pd.date_range(end=last, periods=24 * days, freq="h")
    drift = np.cumsum(np.random.default_rng(0).normal(0, 2, len(hours)))
    levels = {"pm10": pm10 + drift, "pm25": 40, "no2": 20, "so2": 10, "o3": 20, "co": 0.6}
    return pd.concat(
        [
            pd.DataFrame(
                {"city": c, "hour": hours, "pollutant": p, "value": v, "station_count": 10}
            )
            for c in cities
            for p, v in levels.items()
        ],
        ignore_index=True,
    )


def test_a_forecast_knows_only_what_was_known_when_it_was_issued():
    """Hours after the moment of issue may be in the file; they must not count."""
    known = record()
    future = record(last="2026-12-21T09:00:00Z", pm10=900.0)
    future = future[future["hour"] > known["hour"].max()]
    moment = datetime(2026, 12, 19, 9, 30, tzinfo=UTC)

    honest = live.issue(known, NONE_YET, ("Delhi",), moment)
    tempted = live.issue(pd.concat([known, future]), NONE_YET, ("Delhi",), moment)

    assert honest["sarima"].notna().all()
    pd.testing.assert_frame_equal(honest, tempted)


def test_each_forecast_says_when_it_looks_to_and_how_sure_it_is():
    made = live.issue(record(), NONE_YET, ("Delhi",), NOW)
    origin = pd.Timestamp("2026-12-19T09:00:00Z")

    assert made["target"].tolist() == [origin + timedelta(hours=h) for h in (18, 24)]
    assert (made["low"] <= made["sarima"]).all() and (made["sarima"] <= made["high"]).all()
    assert (made["persistence"] == live.city_aqi(record())["Delhi"].loc[origin]).all()


def test_an_hour_missing_every_night_does_not_stop_the_forecast():
    """OpenAQ has had no 18:00 UTC readings since late October 2026."""
    nightly = record().query("hour.dt.hour != 18")
    made = live.issue(nightly, NONE_YET, ("Delhi",), NOW)

    assert made["sarima"].notna().all()
    assert (made["origin"] == pd.Timestamp("2026-12-19T09:00:00Z")).all()


def test_a_mean_still_needs_sixteen_of_its_hours_and_ozone_all_eight():
    hours = record(days=3)
    last = hours["hour"].max()
    ago = (last - hours["hour"]) / pd.Timedelta(hours=1)

    def newest(gone):
        return live.city_aqi(hours[~gone])["Delhi"].get(last, np.nan)

    pm10, ozone = hours["pollutant"] == "pm10", hours["pollutant"] == "o3"

    assert np.isfinite(newest(pm10 & ago.between(1, 8)))
    assert np.isnan(newest(pm10 & ago.between(1, 9)))
    assert np.isnan(newest(ozone & (ago == 3)))


def test_a_city_is_forecast_once_a_day_however_often_the_job_runs():
    """A second run could otherwise quietly replace a forecast that looked bad."""
    first = live.issue(record(), NONE_YET, ("Delhi",), NOW)
    again = live.issue(record(pm10=300.0), first, ("Delhi",), NOW + timedelta(hours=2))
    tomorrow = live.issue(
        record(last="2026-12-20T09:00:00Z"), first, ("Delhi",), NOW + timedelta(days=1)
    )
    assert again.empty
    assert len(tomorrow) == 2


def test_a_city_missed_by_one_run_can_still_be_forecast_later_that_day():
    """The missed row stays; only a real forecast closes the day."""
    missed = live.issue(record(last="2026-12-18T20:00:00Z"), NONE_YET, ("Delhi",), NOW)
    later = live.issue(record(), missed, ("Delhi",), NOW + timedelta(hours=2))

    assert missed["sarima"].isna().all()
    assert later["sarima"].notna().all()
    assert live.issue(record(), live.append_only(missed, later), ("Delhi",), NOW).empty


def test_a_city_without_a_recent_aqi_is_recorded_as_missed():
    made = live.issue(record(last="2026-12-18T20:00:00Z"), NONE_YET, ("Delhi", "Pune"), NOW)

    assert len(made) == 4
    assert made["sarima"].isna().all()
    assert made.set_index("city")["note"].str.contains("last AQI|no AQI").all()


def test_one_city_failing_costs_only_that_city_and_says_why(monkeypatch):
    real = live.fit

    def fit(training):
        if len(training) < 24 * 15:
            raise np.linalg.LinAlgError("singular matrix")
        return real(training)

    monkeypatch.setattr(live, "fit", fit)
    hours = pd.concat([record(), record(days=10, cities=("Pune",))])
    made = live.issue(hours, NONE_YET, ("Pune", "Delhi"), NOW).set_index("city")

    assert made.loc["Delhi", "sarima"].notna().all()
    assert made.loc["Pune", "sarima"].isna().all()
    assert (made.loc["Pune", "note"] == "failed with LinAlgError: singular matrix").all()


def test_a_horizon_without_a_forecast_still_has_a_row(monkeypatch):
    """A row that is simply absent cannot be told from one that was removed."""
    real = live.walk
    monkeypatch.setattr(live, "walk", lambda *a: real(*a).query("horizon == 18"))
    made = live.issue(record(), NONE_YET, ("Delhi",), NOW).set_index("horizon")

    assert list(made.index) == [18, 24]
    assert made.loc[18, "note"] == "" and "no usable" in made.loc[24, "note"]


def test_an_aqi_above_500_is_forecast_and_not_refused():
    """A Delhi winter passes 500, and those are the days that matter."""
    made = live.issue(record(pm10=700.0), NONE_YET, ("Delhi",), NOW)
    assert (made["persistence"] > 500).all()
    assert made["sarima"].notna().all()


def test_an_outcome_waits_two_days_is_written_once_and_is_never_revised():
    made = live.issue(record(), NONE_YET, ("Delhi",), NOW)
    later = record(last="2026-12-24T09:00:00Z")

    assert live.settle(later, made, NO_OUTCOMES, NOW + timedelta(days=1)).empty

    settled = live.settle(later, made, NO_OUTCOMES, NOW + timedelta(days=4))
    assert len(settled) == 2 and settled["observed"].notna().all()
    assert live.settle(record(pm10=10.0), made, settled, NOW + timedelta(days=5)).empty


def test_an_hour_that_never_got_an_aqi_is_given_up_on_after_a_week_of_data():
    made = live.issue(record(), NONE_YET, ("Delhi",), NOW)
    later = record(last="2026-12-29T09:00:00Z")
    no_ozone = (later["pollutant"] == "o3") & later["hour"].isin(made["target"])
    later = later[~no_ozone]

    six_days = later[later["hour"] < pd.Timestamp("2026-12-25", tz="UTC")]

    assert live.settle(six_days, made, NO_OUTCOMES, NOW + timedelta(days=9)).empty
    given_up = live.settle(later, made, NO_OUTCOMES, NOW + timedelta(days=10))
    assert len(given_up) == 2 and given_up["observed"].isna().all()
    assert live.scored(made, given_up).empty


def test_an_outage_never_gives_up_an_outcome_the_readings_will_bring():
    """OpenAQ refused every request from 20 December, the day of the first forecasts."""
    made = live.issue(record(), NONE_YET, ("Delhi",), NOW)
    during = live.settle(record(), made, NO_OUTCOMES, NOW + timedelta(days=30))
    restored = record(days=40, last="2027-01-18T09:00:00Z")
    after = live.settle(restored, made, during, NOW + timedelta(days=30))

    assert during.empty
    assert len(after) == 2 and after["observed"].notna().all()


def test_the_track_record_counts_days_and_not_cities():
    """Seven cities on one day share one sky."""
    days = [NOW + timedelta(days=d) for d in range(20)]
    rows = [
        {
            "issue_date": f"{day:%Y-%m-%d}", "city": city, "horizon": 18, "method": live.METHOD,
            "target": pd.Timestamp(day) + timedelta(hours=18),
            "persistence": 110.0, "sarima": 104.0 + (i % 3), "low": 95.0, "high": 105.0,
        }
        for i, day in enumerate(days)
        for city in ("Delhi", "Pune")
    ]
    made = pd.DataFrame(rows).reindex(columns=live.FORECAST_COLUMNS)
    outcomes = made[["city", "target"]].assign(observed=100.0, settled_at=NOW)
    result = live.track_record(live.scored(made, outcomes), 18)

    assert (result["days"], result["forecasts"], result["blocks"]) == (20, 40, 10)
    assert result["gain"] == pytest.approx(10.0 - np.mean([4 + (i % 3) for i in range(20)]))
    assert result["low"] < result["gain"] < result["high"]
    assert result["inside"] == 1.0


@pytest.mark.parametrize(
    "aqi, name",
    [(50, "Good"), (50.4, "Good"), (51, "Satisfactory"), (200, "Moderate"), (401, "Severe"),
     (712, "Severe")],
)
def test_categories_follow_cpcb(aqi, name):
    assert live.category(aqi) == name


def test_a_forecast_the_job_has_not_replaced_is_called_old():
    issued = pd.Timestamp(NOW)
    assert live.days_stale(issued, NOW + timedelta(hours=30)) == 0
    assert live.days_stale(issued, NOW + timedelta(days=5)) == 5


@pytest.fixture
def offline(monkeypatch):
    """The whole job, with only the network replaced."""
    seen = {"starts": [], "searches": 0}
    sensors = pd.DataFrame([("Delhi", 1, 10, "pm10")], columns=SENSOR_COLUMNS)

    def find(cities, start, end):
        seen["searches"] += 1
        return sensors.copy(), {}

    def collect(sensors, start, end, progress=print):
        seen["starts"].append(pd.Timestamp(start))
        last = pd.Timestamp(end).floor("h") - timedelta(hours=3)
        hours = record(days=80, last=last, cities=job.LIVE_CITIES)
        return hours[hours["hour"] >= start], {}

    monkeypatch.setattr(job.settings, "openaq_api_key", "test-key")
    monkeypatch.setattr(job, "find_sensors", find)
    monkeypatch.setattr(job, "collect", collect)
    return seen


def test_four_days_of_the_job_from_an_empty_record(offline, tmp_path):
    """First run reads sixty days, later ones a few; nothing issued ever changes."""
    contents = []

    for day in range(4):
        assert job.main(tmp_path, NOW + timedelta(days=day)) == 0
        contents.append((tmp_path / "forecasts.csv").read_text())

    assert offline["searches"] == 1
    assert (NOW - offline["starts"][0]).days >= 59
    assert all((NOW + timedelta(days=d) - s).days <= 4 for d, s in
               enumerate(offline["starts"][1:], start=1))
    for before, after in zip(contents, contents[1:], strict=False):
        assert after.startswith(before) and len(after) > len(before)

    forecasts = pd.read_csv(tmp_path / "forecasts.csv")
    outcomes = pd.read_csv(tmp_path / "outcomes.csv")
    assert len(forecasts) == 4 * len(job.LIVE_CITIES) * 2
    assert forecasts["sarima"].notna().all()
    assert len(outcomes) == len(job.LIVE_CITIES) * 2
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 4
    assert len(live.scored(forecasts, outcomes)) == len(outcomes)
    assert 60 <= len(list((tmp_path / "city_hours").glob("*.csv"))) <= 62


def test_a_failed_request_never_makes_the_job_forget_a_sensor(monkeypatch):
    """The list lasts a week, so one bad minute would hide a station for seven days."""
    week_ago = pd.Timestamp(NOW) - timedelta(days=8)
    known = pd.DataFrame(
        [("Delhi", 1, 10, "pm10"), ("Delhi", 2, 20, "pm10"), ("Pune", 3, 30, "pm10")],
        columns=SENSOR_COLUMNS,
    ).assign(found_at=week_ago)
    found = pd.DataFrame([("Delhi", 1, 11, "pm10")], columns=SENSOR_COLUMNS)

    # Station 2's list failed. Station 3 answered, and has no live sensor now.
    monkeypatch.setattr(job, "find_sensors", lambda *_: (found, {2: "HTTPStatusError: 500"}))
    after = job.refresh_sensors(known, NOW - timedelta(days=3), NOW)
    assert sorted(after["sensor_id"]) == [11, 20]
    assert after["found_at"].max() == pd.Timestamp(NOW)

    def unreachable(*_):
        raise ConnectionError("no route")

    monkeypatch.setattr(job, "find_sensors", unreachable)
    pd.testing.assert_frame_equal(job.refresh_sensors(known, NOW, NOW), known)
    with pytest.raises(ConnectionError):
        job.refresh_sensors(known.iloc[:0], NOW, NOW)


def test_a_reader_sees_whole_numbers_and_why_a_city_is_missing():
    made = live.issue(record(pm10=700.0), NONE_YET, ("Delhi", "Pune"), NOW)
    table = live.latest_table(made).set_index("City")

    assert table.loc["Delhi", "Last AQI"] == "500+"
    assert table.loc["Delhi", "Category, 18h"] == "Severe"
    assert "no AQI" in table.loc["Pune", "Note"]


def test_a_run_that_reads_nothing_fails_and_says_why(offline, monkeypatch, tmp_path, capsys):
    """The 20 December evening run read nothing and still showed as passed."""
    assert job.main(tmp_path, NOW) == 0

    def refused(sensors, start, end, progress=print):
        reason = "HTTPStatusError: Client error '401 Unauthorized'"
        nothing = pd.DataFrame(columns=job.CITY_HOUR_COLUMNS)
        return nothing, dict.fromkeys(range(len(sensors)), reason)

    monkeypatch.setattr(job, "collect", refused)

    assert job.main(tmp_path, NOW + timedelta(days=1)) == 1
    assert "::error::No sensor could be read" in capsys.readouterr().out
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 2


def test_a_backup_run_after_every_city_is_forecast_reads_nothing(offline, tmp_path):
    assert job.main(tmp_path, NOW) == 0
    before = (tmp_path / "forecasts.csv").read_text()

    assert job.main(tmp_path, NOW + timedelta(hours=2)) == 0
    assert len(offline["starts"]) == 1
    assert (tmp_path / "forecasts.csv").read_text() == before
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 1

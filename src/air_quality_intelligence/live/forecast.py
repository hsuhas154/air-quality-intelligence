"""Issue forecasts, settle them against what happened, and score them.

The rules are in docs/live-forecast.md. The two that matter most are enforced
here: a forecast is written once and never changed, and a day is forecast once
however often the job runs.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from air_quality_intelligence.analysis.daily_aqi import MINIMUM_HOURS_FOR_DAILY_MEAN
from air_quality_intelligence.analysis.features import (
    _build_temporal_aqi_table,
    _pm25_station_thresholds,
)
from air_quality_intelligence.analysis.significance import clock_block_interval
from air_quality_intelligence.analysis.temporal import AVERAGING_HOURS
from air_quality_intelligence.forecast.sarima import (
    MINIMUM_TRAINING_OBSERVATIONS,
    to_regular_hourly,
)
from air_quality_intelligence.live.ranges import RANGE_REACH, fit, walk

# Changing how forecasts are made means a new name here. Its record then
# starts from nothing, beside the old one.
METHOD = "sarima-v1"

HORIZONS = (18, 24)

# CPCB's minimum for a 24-hour mean. The study asks for all 24, but since
# late October 2026 OpenAQ has had no readings from 18:00 to 19:00 UTC, and
# one hour missing every night leaves no complete 24-hour window at all.
MINIMUM_HOURS = {p: MINIMUM_HOURS_FOR_DAILY_MEAN for p, h in AVERAGING_HOURS.items() if h == 24}

# A city whose last valid AQI is older than this gets no forecast that day.
MAXIMUM_AGE_HOURS = 6

# Readings settle for two days before an outcome is taken from them, and an
# hour that still has no AQI when the record holds a week of the city's
# readings after it is recorded as having none.
SETTLE_HOURS = 48
GIVE_UP_HOURS = 24 * 7

# One day's forecast is replaced by the next after about 24 hours. Past this
# many the job has stopped, and a reader must not take the page for today's.
STALE_HOURS = 36

FORECAST_COLUMNS = [
    "issue_date", "issued_at", "city", "origin", "horizon", "target",
    "persistence", "sarima", "low", "high", "order", "method", "note",
]
OUTCOME_COLUMNS = ["city", "target", "observed", "settled_at"]

CATEGORIES = (
    (50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
    (300, "Poor"), (400, "Very poor"), (float("inf"), "Severe"),
)


def category(aqi: float) -> str:
    """CPCB's name for an AQI, judged on the whole number that is published."""

    return next(name for top, name in CATEGORIES if round(aqi) <= top)


def city_aqi(hours: pd.DataFrame) -> dict[str, pd.Series]:
    """Each city's hourly AQI from the record, close to the study's definition.

    All six pollutants and enough PM2.5 stations, as in the study. A 24-hour
    mean needs MINIMUM_HOURS of its hours instead of all of them; an 8-hour
    mean still needs all eight.
    Unlike the study's table this does not stop at 500: a Delhi winter passes
    it, and those are the days a forecast matters most. The value stays
    uncapped, as CPCB's calculator computes it.
    """

    table = _build_temporal_aqi_table(
        hours[["city", "hour", "pollutant", "value"]], MINIMUM_HOURS
    )

    if table.empty:
        return {}

    pm25 = hours[hours["pollutant"] == "pm25"][["city", "hour", "station_count"]].rename(
        columns={"station_count": "pm25_station_count"}
    )
    table = table.merge(pm25, on=["city", "hour"], how="left")
    covered = table["pm25_station_count"] >= _pm25_station_thresholds(table)
    table["aqi"] = pd.to_numeric(table["hourly_aqi"]).where(covered)

    return {str(city): to_regular_hourly(group) for city, group in table.groupby("city")}


NOT_USABLE = "the model gave no usable forecast"


def _forecast_city(city: str, series: pd.Series | None, now: pd.Timestamp) -> list[dict]:
    """Both horizons for one city, or one row each saying why there is none."""

    def without(note: str, horizons: tuple[int, ...] = HORIZONS) -> list[dict]:
        return [{"city": city, "horizon": horizon, "note": note} for horizon in horizons]

    series = None if series is None else series.loc[:now]
    origin = None if series is None else series.last_valid_index()

    if origin is None:
        return without("no AQI in the record")

    if now - origin > timedelta(hours=MAXIMUM_AGE_HOURS):
        return without(f"last AQI is from {origin:%Y-%m-%d %H:%M} UTC")

    training = series.loc[:origin]

    if training.notna().sum() < MINIMUM_TRAINING_OBSERVATIONS:
        return without("too little history")

    fitted = fit(training)
    made = walk(fitted, training, origin - timedelta(hours=1), HORIZONS) if fitted else None

    if made is None or made.empty:
        return without(NOT_USABLE)

    rows = []

    for row in made.itertuples(index=False):
        reach = RANGE_REACH * row.spread
        rows.append(
            {
                "city": city,
                "origin": origin,
                "horizon": row.horizon,
                "target": origin + timedelta(hours=row.horizon),
                "persistence": float(training.loc[origin]),
                "sarima": round(row.mean, 2),
                "low": round(max(row.mean - reach, 0.0), 2),
                "high": round(row.mean + reach, 2),
                "order": "-".join(map(str, fitted.order)),
                "note": "",
            }
        )

    given = {row["horizon"] for row in rows}

    return rows + without(NOT_USABLE, tuple(h for h in HORIZONS if h not in given))


def _forecast_or_reason(city: str, series: pd.Series | None, now: pd.Timestamp) -> list[dict]:
    """One city's rows. Its failure is recorded, and is not the others' problem."""

    try:
        return _forecast_city(city, series, now)
    except Exception as error:
        note = " ".join(f"failed with {type(error).__name__}: {error}".split())[:200]
        return [{"city": city, "horizon": horizon, "note": note} for horizon in HORIZONS]


def forecast_today(past: pd.DataFrame, now: datetime) -> set[str]:
    """Cities that already have a forecast for the day of `now`, in UTC.

    A row that only records why a city was missed does not count: a later run
    that day may still forecast it, before anything about the outcome is known.
    """

    today = f"{pd.Timestamp(now):%Y-%m-%d}"
    made = (past["issue_date"].astype(str) == today) & past["sarima"].notna()

    return set(past.loc[made, "city"])


def issue(
    hours: pd.DataFrame, past: pd.DataFrame, cities: tuple[str, ...], now: datetime
) -> pd.DataFrame:
    """Today's forecasts, for every city not already forecast today."""

    moment = pd.Timestamp(now)
    today = f"{moment:%Y-%m-%d}"
    already = forecast_today(past, moment)
    series = city_aqi(hours)
    rows = [
        row
        for city in cities
        if city not in already
        for row in _forecast_or_reason(city, series.get(city), moment)
    ]
    table = pd.DataFrame(rows).reindex(columns=FORECAST_COLUMNS)
    table["issue_date"], table["issued_at"], table["method"] = today, moment.floor("s"), METHOD

    return table


def settle(
    hours: pd.DataFrame, forecasts: pd.DataFrame, outcomes: pd.DataFrame, now: datetime
) -> pd.DataFrame:
    """Outcomes for target hours old enough to be settled. Existing ones stay.

    The week before giving up on an hour is counted in the city's own data, not
    on the calendar: while no readings can be fetched, nothing is given up, and
    the hours are scored once the readings arrive.
    """

    moment = pd.Timestamp(now)
    newest = pd.to_datetime(hours["hour"], utc=True).groupby(hours["city"]).max()
    known = set(zip(outcomes["city"], pd.to_datetime(outcomes["target"], utc=True), strict=True))
    due = forecasts.dropna(subset=["target"])[["city", "target"]].drop_duplicates()
    due["target"] = pd.to_datetime(due["target"], utc=True)
    series = city_aqi(hours)
    rows = []

    for city, target in due.itertuples(index=False):
        age = (moment - target) / pd.Timedelta(hours=1)

        if (city, target) in known or age < SETTLE_HOURS:
            continue

        observed = series[city].get(target, np.nan) if city in series else np.nan

        covered = (newest.get(city, target) - target) / pd.Timedelta(hours=1)

        if np.isnan(observed) and covered < GIVE_UP_HOURS:
            continue

        rows.append((city, target, observed, moment.floor("s")))

    return pd.DataFrame(rows, columns=OUTCOME_COLUMNS)


def append_only(past: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """The past with new rows after it, every earlier row untouched."""

    return new if past.empty else past if new.empty else pd.concat([past, new], ignore_index=True)


def scored(forecasts: pd.DataFrame, outcomes: pd.DataFrame, method: str = METHOD) -> pd.DataFrame:
    """Forecasts whose outcome is known, with each model's absolute error."""

    if forecasts.empty or outcomes.empty:
        return pd.DataFrame()

    left, right = forecasts[forecasts["method"] == method].copy(), outcomes.copy()
    left["target"] = pd.to_datetime(left["target"], utc=True)
    right["target"] = pd.to_datetime(right["target"], utc=True)
    table = left.merge(right, on=["city", "target"]).dropna(subset=["sarima", "observed"])
    table["sarima_error"] = (table["observed"] - table["sarima"]).abs()
    table["persistence_error"] = (table["observed"] - table["persistence"]).abs()
    table["inside"] = table["observed"].between(table["low"], table["high"])

    return table


def track_record(table: pd.DataFrame, horizon: int) -> dict | None:
    """How the forecasts at one horizon have done so far.

    One forecast a day, so the interval resamples days: two at a time, which
    covers the horizon + 24 hours over which errors share observations, with
    all cities of a day together.
    """

    if table.empty:
        return None

    rows = table[table["horizon"] == horizon]

    if rows.empty:
        return None

    gain = (rows["persistence_error"] - rows["sarima_error"]).to_numpy()
    days = pd.to_datetime(rows["issue_date"])
    start = pd.Timestamp("2026-01-01", tz="UTC")
    as_hours = start + pd.to_timedelta((days - days.min()).dt.days.to_numpy(), unit="h")
    low, high, blocks = clock_block_interval(gain, as_hours, block_hours=2)

    return {
        "days": int(days.nunique()),
        "forecasts": len(rows),
        "sarima_mae": float(rows["sarima_error"].mean()),
        "persistence_mae": float(rows["persistence_error"].mean()),
        "gain": float(gain.mean()),
        "low": low,
        "high": high,
        "blocks": blocks,
        "inside": float(rows["inside"].mean()),
    }


def days_stale(issued: pd.Timestamp, now: datetime) -> int:
    """Whole days since the last forecast, or 0 while it is still current."""

    age = pd.Timestamp(now) - issued

    return 0 if age <= timedelta(hours=STALE_HOURS) else round(age / timedelta(days=1))


def latest_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """The most recent day's forecasts, one row per city, for a reader."""

    if forecasts.empty:
        return pd.DataFrame()

    day = forecasts[forecasts["issue_date"] == forecasts["issue_date"].max()]
    rows = []

    for city, group in day.groupby("city"):
        made = group.dropna(subset=["sarima"]).sort_values("horizon")

        if made.empty:
            rows.append({"City": city, "Note": group["note"].iloc[0]})
            continue

        row = {"City": city, "Last AQI": shown(made["persistence"].iloc[0])}

        for item in made.itertuples(index=False):
            row[f"In {item.horizon} hours"] = (
                f"{shown(item.sarima)} ({shown(item.low)} to {shown(item.high)})"
            )
            row[f"Category, {item.horizon}h"] = category(item.sarima)

        rows.append(row)

    return pd.DataFrame(rows)


def shown(aqi: float) -> str:
    """An AQI as CPCB would publish it: whole, and not above 500."""

    return "500+" if aqi > 500 else f"{aqi:.0f}"

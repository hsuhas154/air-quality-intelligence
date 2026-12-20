"""Which likely range contains the outcome as often as it says?

Two candidates for the live forecast's 80 percent range:

  M  the model's own Gaussian range
  R  the same, rescaled by how large the last fortnight's errors were

The rule, fixed before this was first run: take M if it contains between 75
and 85 percent of outcomes at both horizons, over all seven cities together.
Otherwise take whichever candidate's worse horizon is closer to 80 percent.
The range does not move the forecast itself.

Uses the June to September forecasts' own folds at 24 hours, in all seven
cities. Each model is fitted before the hours it is checked on.

    python scripts/check_range_coverage.py

With --live-rule the same folds and the same rule are applied to the AQI the
live job computes: 18:00 UTC hidden, and 16 of 24 hours accepted.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from check_window_rule import aqi, concentrations, enough_stations, hidden

from air_quality_intelligence.analysis.horizon import (
    AQI_COLUMN,
    build_horizon_dataset,
    create_expanding_folds,
)
from air_quality_intelligence.config.datasets import REPLICATION, STUDY
from air_quality_intelligence.forecast.sarima import to_regular_hourly
from air_quality_intelligence.live.forecast import MINIMUM_HOURS
from air_quality_intelligence.live.ranges import RANGE_LEVEL, RANGE_REACH, Fitted, fit, walk

HORIZONS = (18, 24)
ACCEPTABLE = (0.75, 0.85)

# Recent origins the spread is checked on, and how many are needed to trust it.
CALIBRATION_HOURS = 24 * 14
MINIMUM_CALIBRATION = 48


def recent_scale(fitted: Fitted, horizons: tuple[int, ...]) -> dict[int, float]:
    """How many stated standard deviations hold RANGE_LEVEL of recent errors.

    Measured inside the training data only. Falls back to the Gaussian value
    where too few recent forecasts can be checked.
    """

    series = fitted.training
    span = CALIBRATION_HOURS + max(horizons)

    if len(series) <= span + 1:
        return dict.fromkeys(horizons, RANGE_REACH)

    made = walk(fitted, series, series.index[-span - 1], horizons)
    scales = {}

    for horizon in horizons:
        rows = made[made["horizon"] == horizon]
        outcome = series.reindex(rows["origin"] + pd.Timedelta(hours=horizon)).to_numpy()
        errors = np.abs(outcome - rows["mean"].to_numpy()) / rows["spread"].to_numpy()
        errors = errors[np.isfinite(errors)]
        enough = errors.size >= MINIMUM_CALIBRATION
        scales[horizon] = float(np.quantile(errors, RANGE_LEVEL)) if enough else RANGE_REACH

    return scales


def live_series(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Each city's AQI as the live job would have had it."""

    made = enough_stations(table, aqi(hidden(concentrations(table)), MINIMUM_HOURS))

    return {
        c: to_regular_hourly(g) for c, g in made.rename("aqi").reset_index().groupby("city")
    }


def folds_of(path: str, per_city: int, live_rule: bool) -> list[tuple]:
    """City, series, training cutoff and last test hour for every fold."""

    table = pd.read_csv(path, parse_dates=["hour"])
    data = build_horizon_dataset(table, horizons=HORIZONS)
    evaluable = data.dropna(subset=[AQI_COLUMN, "target_aqi_24h"])
    folds = create_expanding_folds(
        data, evaluable, test_observations_per_city=per_city, number_of_folds=10
    )
    series = {c: to_regular_hourly(g, value_column=AQI_COLUMN) for c, g in data.groupby("city")}

    if live_rule:
        series = live_series(table)

    return [
        (city, series[city], cutoff, group["hour"].max())
        for cutoff, test in folds
        for city, group in test.groupby("city")
    ]


def check(job: tuple) -> pd.DataFrame:
    city, series, cutoff, last = job
    fitted = fit(series.loc[:cutoff])
    scales = recent_scale(fitted, HORIZONS)
    rows = walk(fitted, series.loc[:last], cutoff, HORIZONS)
    outcome = series.reindex(rows["origin"] + pd.to_timedelta(rows["horizon"], unit="h"))
    rows = rows.assign(city=city, outcome=outcome.to_numpy()).dropna(subset=["outcome"])
    miss = (rows["outcome"] - rows["mean"]).abs() / rows["spread"]
    rows["M"] = miss <= RANGE_REACH
    rows["R"] = miss <= rows["horizon"].map(scales)
    rows["width_M"] = 2 * rows["spread"] * RANGE_REACH
    rows["width_R"] = 2 * rows["spread"] * rows["horizon"].map(scales)

    return rows


def choose(coverage: pd.DataFrame) -> str:
    """The rule in the module docstring."""

    if coverage["M"].between(*ACCEPTABLE).all():
        return "M"

    return str((coverage[["M", "R"]] - RANGE_LEVEL).abs().max().idxmin())


def main(live_rule: bool) -> None:
    jobs = folds_of(f"{STUDY.output_dir}/feature_table.csv", 67, live_rule)
    jobs += folds_of(f"{REPLICATION.output_dir}/feature_table.csv.gz", 66, live_rule)

    with ProcessPoolExecutor(8) as pool:
        rows = pd.concat(pool.map(check, jobs), ignore_index=True)

    overall = rows.groupby("horizon")[["M", "R", "width_M", "width_R"]].mean()
    print(f"Forecasts checked: {len(rows):,}. Share of outcomes inside an 80 percent range:\n")
    print(overall.round(3).to_string())
    print()
    print(rows.groupby(["city", "horizon"])[["M", "R", "width_M", "width_R"]].mean().round(3))
    print(f"\nChosen by the rule above: {choose(overall)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-rule", action="store_true", help="Use the live job's AQI.")
    main(parser.parse_args().live_rule)

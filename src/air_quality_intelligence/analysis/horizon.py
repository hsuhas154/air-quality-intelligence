"""Multi-horizon CPCB AQI forecasting.

The hourly AQI is built from 24-hour rolling pollutant averages. Two windows
less than 24 hours apart therefore share most of their observations, which
makes the persistence baseline extremely strong at short horizons for
arithmetic rather than atmospheric reasons.

corr(AQI_t, AQI_t+h) within each city, on the 91-day corrected dataset:

    horizon   Bengaluru   Delhi   window overlap
    1h        0.998       0.999   96%
    6h        0.974       0.964   75%
    12h       0.920       0.887   50%
    18h       0.845       0.792   25%
    24h       0.760       0.693    0%

Until December 2026 this table pooled the two cities and read 0.793 at 24h,
higher than either. Delhi's AQI sits well above Bengaluru's, and pooling two
levels adds correlation that has nothing to do with time.

An earlier version of this docstring recorded 0.783 at 12h, 0.459 at 18h and
**-0.085 at 24h**, and concluded that the autocorrelation tracked the overlap
and vanished with it. Those figures came from the 30-day dataset and from an
AQI that was wrong in several ways at once: the sub-index was anchored on the
wrong breakpoint, every reading above the top band collapsed to 401, and CO
was a thousand times too low. On the corrected data the conclusion does not
hold, so it is withdrawn here rather than left standing.

What the corrected numbers say is more interesting. Overlap does inflate the
apparent skill at short horizons, which is why beating persistence below 24
hours proves nothing. But at 24 hours the windows share no observations at
all and the AQI is still autocorrelated at 0.69 to 0.76. Air quality changes
over days rather than hours, which is why persistence is a serious baseline
at 24 hours rather than a straw man.

This module targets horizons at or beyond 18 hours. The 24-hour horizon also
matches what CPCB publishes operationally.

The table is reproduced by `dashboard.data.window_overlap_table`, which
computes it from the feature table rather than restating it, so it cannot go
stale the way this docstring did.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from air_quality_intelligence.analysis.aqi import calculate_aqi
from air_quality_intelligence.analysis.temporal import calculate_strict_averages

POLLUTANTS = ["pm25", "pm10", "no2", "so2", "o3", "co"]

# Horizons in hours. Below 18 the persistence baseline wins because the
# CPCB averaging windows still overlap.
DEFAULT_HORIZONS = (18, 24)

AQI_COLUMN = "aqi"
TARGET_TEMPLATE = "target_aqi_{horizon}h"


def add_strict_averages(features: pd.DataFrame) -> pd.DataFrame:
    """Attach the CPCB temporal average of each pollutant as avg_<pollutant>.

    These averages, not the raw hourly concentrations, are what the AQI is
    calculated from.
    """

    long = features.melt(
        id_vars=["city", "hour"],
        value_vars=POLLUTANTS,
        var_name="pollutant",
        value_name="value",
    ).dropna(subset=["value"])

    averages = calculate_strict_averages(
        long.rename(columns={"hour": "ts"}),
        group_cols=("city",),
    )

    wide = averages.pivot_table(
        index=["city", "ts"],
        columns="pollutant",
        values="value",
        aggfunc="first",
    ).reset_index()

    wide.columns.name = None

    wide = wide.rename(
        columns={"ts": "hour", **{p: f"avg_{p}" for p in POLLUTANTS}}
    )

    return features.merge(wide, on=["city", "hour"], how="left")


def calculate_row_aqi(row: pd.Series) -> float:
    """Return the CPCB AQI for one row, or NaN if any pollutant is missing."""

    if not all(pd.notna(row.get(f"avg_{p}")) for p in POLLUTANTS):
        return np.nan

    aqi, _ = calculate_aqi({p: row[f"avg_{p}"] for p in POLLUTANTS})

    return float(aqi)


def build_horizon_dataset(
    features: pd.DataFrame,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Build the AQI column and one forecast target per horizon.

    Targets are taken from the real future timestamp rather than a positional
    shift, so a gap in the hourly series produces a missing target instead of
    a silently mislabelled one.
    """

    data = features.copy()
    data["hour"] = pd.to_datetime(data["hour"], utc=True)

    data = add_strict_averages(data)
    data[AQI_COLUMN] = data.apply(calculate_row_aqi, axis=1)

    # Honour the existing PM2.5 station-coverage gate.
    if "pm25_coverage_valid" in data.columns:
        data.loc[data["pm25_coverage_valid"] != True, AQI_COLUMN] = np.nan  # noqa: E712

    parts = []

    for _, group in data.groupby("city"):
        group = group.set_index("hour").sort_index()

        for horizon in horizons:
            group[TARGET_TEMPLATE.format(horizon=horizon)] = (
                group[AQI_COLUMN].shift(-horizon, freq="h").reindex(group.index)
            )

        parts.append(group.reset_index())

    return (
        pd.concat(parts)
        .sort_values(["city", "hour"])
        .reset_index(drop=True)
    )


def model_feature_names(data: pd.DataFrame) -> list[str]:
    """Return the model features, excluding anything derived from the future."""

    candidates = (
        POLLUTANTS
        + [f"avg_{p}" for p in POLLUTANTS]
        + [f"{p}_station_count" for p in POLLUTANTS]
        + [
            "total_station_count",
            "pm25_coverage_valid",
            "temp_c",
            "humidity",
            "wind_speed",
            "wind_dir",
            "blh",
            "hour_of_day",
            "day_of_week",
        ]
        + [f"{p}_lag{lag}" for p in POLLUTANTS for lag in (1, 3, 6)]
    )

    forbidden = {AQI_COLUMN} | {
        column for column in data.columns if column.startswith("target_")
    }

    selected = [
        column
        for column in candidates
        if column in data.columns and column not in forbidden
    ]

    leaked = forbidden.intersection(selected)
    if leaked:
        raise ValueError(f"Future information in model features: {sorted(leaked)}")

    return selected


def build_matrices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build leakage-safe numeric matrices using training-only imputation."""

    X_train = train[features].copy()
    X_test = test[features].copy()

    for frame in (X_train, X_test):
        for column in frame.columns:
            if frame[column].dtype == bool:
                frame[column] = frame[column].astype(int)

    X_train = X_train.apply(pd.to_numeric, errors="coerce")
    X_test = X_test.apply(pd.to_numeric, errors="coerce")

    all_missing = [c for c in X_train.columns if X_train[c].isna().all()]

    if all_missing:
        X_train = X_train.drop(columns=all_missing)
        X_test = X_test.drop(columns=all_missing)

    medians = X_train.median(numeric_only=True)

    return X_train.fillna(medians), X_test.fillna(medians)


def embargo_training_rows(
    train: pd.DataFrame,
    cutoff: pd.Timestamp,
    horizon: int,
) -> pd.DataFrame:
    """Keep only training rows whose target was already observed at the cutoff.

    A row at hour t carries its target at t + horizon. Requiring t to be at or
    before the cutoff is not enough: a row in the last `horizon` hours before
    the cutoff is labelled with an AQI from after it, inside the period the
    fold then tests. The first test hours sit only an hour or two from those
    labels, and a 24-hour rolling mean barely moves in an hour, so a model
    trained on them has been shown answers it could not have had.

    The rule is the one the final holdout applies at its boundary: a training
    target must fall at or before the last hour the model is allowed to know.
    """

    horizon_delta = pd.Timedelta(hours=horizon)

    return train[(train["hour"] <= cutoff) & (train["hour"] + horizon_delta <= cutoff)]


def create_expanding_folds(
    data: pd.DataFrame,
    evaluable: pd.DataFrame,
    minimum_training_days: int = 7,
    test_observations_per_city: int = 16,
    number_of_folds: int = 10,
) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    """Strict calendar-time expanding-window folds with a leakage assertion."""

    start = max(group["hour"].min() for _, group in data.groupby("city"))
    cutoff = start + pd.Timedelta(days=minimum_training_days)

    folds = []

    for _ in range(number_of_folds):
        future = evaluable[evaluable["hour"] > cutoff]

        test_parts = [
            group.sort_values("hour").head(test_observations_per_city)
            for _, group in future.groupby("city")
        ]

        if not test_parts:
            break

        test = pd.concat(test_parts)

        if any(
            len(group) < test_observations_per_city
            for _, group in test.groupby("city")
        ):
            break

        if cutoff >= test["hour"].min():
            raise ValueError("Temporal leakage: training cutoff is not before the test window.")

        folds.append((cutoff, test))
        cutoff = test["hour"].max()

    return folds

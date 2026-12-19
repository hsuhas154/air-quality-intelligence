"""SARIMA forecasts with a spread, and a check of that spread on recent days.

The model states how uncertain it is, assuming Gaussian errors and a correct
model. Air quality gives neither, so the stated spread can be rescaled by how
large recent errors were next to it. scripts/check_range_coverage.py decides
whether that is worth doing.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from air_quality_intelligence.forecast.sarima import (
    DEFAULT_ORDERS,
    DIVERGENCE_FLOOR,
    DIVERGENCE_MULTIPLE,
    _advance,
    select_order,
)

# The share of outcomes the likely range is meant to contain.
RANGE_LEVEL = 0.80

# Recent origins the spread is checked on, and how many are needed to trust it.
CALIBRATION_HOURS = 24 * 14
MINIMUM_CALIBRATION = 48


@dataclass(frozen=True)
class Fitted:
    """A model fitted on one city's history, able to forecast from any hour."""

    order: tuple[int, int, int]
    results: object
    training: pd.Series
    bound: float


def fit(training: pd.Series) -> Fitted | None:
    """Choose the order by AIC and fit it, exactly as the evaluation does."""

    order, results, _, _ = select_order(training, DEFAULT_ORDERS, None)

    if results is None:
        return None

    bound = max(DIVERGENCE_MULTIPLE * float(training.max()), DIVERGENCE_FLOOR)

    return Fitted(order, results, training, bound)


def walk(
    fitted: Fitted, series: pd.Series, start: pd.Timestamp, horizons: tuple[int, ...]
) -> pd.DataFrame:
    """Forecast every horizon from each observed hour after `start`.

    Parameters stay fixed; the filter sees observations up to each origin and
    no further. Returns one row per origin and horizon, with the model's own
    standard deviation. Forecasts that diverge are dropped, as in the study.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = fitted.results.model.clone(series.loc[:start]).filter(fitted.results.params)
        rows = []

        for origin in series.index[series.index > start]:
            state = _advance(state, series.loc[[origin]])

            if not np.isfinite(series.loc[origin]):
                continue

            ahead = state.get_forecast(max(horizons))
            means = np.asarray(ahead.predicted_mean, dtype="float64")
            spreads = np.sqrt(np.asarray(ahead.var_pred_mean, dtype="float64"))

            for horizon in horizons:
                mean, spread = means[horizon - 1], spreads[horizon - 1]

                if np.isfinite(mean) and np.isfinite(spread) and 0.0 <= mean <= fitted.bound:
                    rows.append((origin, horizon, mean, spread))

    return pd.DataFrame(rows, columns=["origin", "horizon", "mean", "spread"])


def recent_scale(fitted: Fitted, horizons: tuple[int, ...]) -> dict[int, float]:
    """How many stated standard deviations hold RANGE_LEVEL of recent errors.

    Measured inside the training data only. Falls back to the Gaussian value
    where too few recent forecasts can be checked.
    """

    series = fitted.training
    gaussian = float(stats.norm.ppf(0.5 + RANGE_LEVEL / 2))
    span = CALIBRATION_HOURS + max(horizons)

    if len(series) <= span + 1:
        return dict.fromkeys(horizons, gaussian)

    made = walk(fitted, series, series.index[-span - 1], horizons)
    scales = {}

    for horizon in horizons:
        rows = made[made["horizon"] == horizon]
        outcome = series.reindex(rows["origin"] + pd.Timedelta(hours=horizon)).to_numpy()
        errors = np.abs(outcome - rows["mean"].to_numpy()) / rows["spread"].to_numpy()
        errors = errors[np.isfinite(errors)]
        enough = errors.size >= MINIMUM_CALIBRATION
        scales[horizon] = float(np.quantile(errors, RANGE_LEVEL)) if enough else gaussian

    return scales

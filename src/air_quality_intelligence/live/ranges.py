"""SARIMA forecasts with a likely range.

The range is the model's own: its forecast, plus and minus a Gaussian multiple
of the standard deviation it states. That assumes more than air quality grants,
so it was checked on 9,510 June to September forecasts in seven cities, where
an 80 percent range held 81 percent of outcomes at both horizons. Rescaling it
by recent errors did worse. See scripts/check_range_coverage.py.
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

# Half the width of that range, in the model's own standard deviations.
RANGE_REACH = float(stats.norm.ppf(0.5 + RANGE_LEVEL / 2))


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

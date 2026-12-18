# Retired one-hour scripts

These six scripts evaluated a forecast of the AQI **one hour ahead**
(`target_aqi_next_hour`). They were retired on 18 December 2026 and are kept
here as a record of how the project got to its current question, not as
tools. They are not maintained, not linted and not tested.

## Why they were retired

The AQI at any hour is a mean over the previous 24 hours, so the AQI now and
the AQI one hour from now share 23 of their 24 hourly observations. A
one-hour forecast is predicting a number that is 96 percent measured already,
and any model looks excellent doing it. The project's evaluation moved to 18
and 24 hours, where the overlap is 25 percent and zero; see
`scripts/evaluate_horizon_forecast.py` and the README.

Left in `scripts/`, they invited a reviewer to run one and get a number that
contradicts the README. Some still do: on the corrected data,
`evaluate_temporal_reduction.py` reports the Random Forest about 20 percent
better than persistence at one hour. That figure is the window overlap, not
forecasting skill, and must not be quoted as a result.

## What each one was

| Script | Question it asked | State when retired |
| --- | --- | --- |
| `compare_forecast_models.py` | Random Forest, HistGradientBoosting and XGBoost against persistence, 5 folds | Crashed: its first fold had no weather at all, because the weather table was empty before 27 July until the December 2026 backfill, and it requires the weather columns |
| `evaluate_delta_baseline.py` | A mean-change baseline on the last 24 hours | Runs |
| `evaluate_feature_ablation.py` | Which feature groups help a one-hour forest | Runs; before the weather backfill its with-weather and without-weather results came out identical, which fits the missing month of weather |
| `evaluate_final_holdout.py` | The one-hour holdout, superseded by `scripts/evaluate_horizon_holdout.py` | Runs |
| `evaluate_rolling_forecast.py` | Expanding-window evaluation of the one-hour forest | Runs |
| `evaluate_temporal_reduction.py` | Which lag and rolling features help a one-hour forest | Runs |

"Runs" means it ran to completion against the database on 18 December 2026,
from the project root, before being moved. Three of them import
`air_quality_intelligence.analysis.forecast`, the one-hour pipeline module,
which still exists in `src/`. Run from here they would also need the project
root as the working directory, since they write to `outputs/`.

`scripts/check_missing_gaps.py` was reviewed with these and kept: it is a
data-coverage diagnostic, not a one-hour evaluation, and it still runs.

The outputs these scripts once wrote, and the checkpoints that describe
them, are in `results/checkpoints/`.

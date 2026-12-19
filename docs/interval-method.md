# How a gain over persistence is judged

Written on 19 December 2026, before the method below was run on the project's
results. The commit history shows the order.

## Why the method is being replaced

The published intervals resample 24-hour blocks of rows. Three things about
that are wrong, and all three make an interval narrower than the data earns.

1. **Both cities are scored at the same hours.** The 1,340 cross-validation
   rows are only about 735 distinct hours. A weather system over north India
   is one event however many cities report it, and rows treat it as two.
2. **Rows are not clock time.** They are sorted by fold, then city, so a block
   can run from the end of one city's fold into the start of another's, and
   can step over a gap as if it were not there.
3. **24 hours is too short.** A forecast made at hour t is judged with the AQI
   at t, a mean over (t-24, t], and the AQI at t+h, a mean over
   (t+h-24, t+h]. Between them its error draws on hours t-24 to t+h. Two
   errors share observations whenever they are less than **h + 24** hours
   apart: 42 hours at the 18-hour horizon, 48 at the 24-hour one.

## What was already known when this was written

This is not a blind choice, and saying so matters more than pretending. A
read-only check earlier the same day resampled clock time with both cities
together. At 18 hours it gave SARIMA's gain an interval of [0.15, 3.09] with
24-hour blocks, [0.09, 3.26] with 48, and [0.03, 3.15] with 96, against the
published [0.34, 2.83]. It also showed the gain is mostly in Delhi and mostly
in two folds. So the direction of the change was known. To keep the choice
honest anyway, the method is picked on simulated data where the right answer
is known, by a rule fixed here.

## The candidates

| | Resampled unit | Block | Interval |
| --- | --- | --- | --- |
| A | rows, as published | 24h | percentile |
| B | clock hours, all cities together | 24h | percentile |
| C | clock hours, all cities together | h + 24 | percentile |
| D | clock hours, all cities together | h + 24 | bootstrap standard error with a t quantile |

D exists because a percentile interval is known to be too narrow when there
are few independent blocks, and here there are about 18 at 18 hours and 6 on
the holdout.

## The rule for choosing

Simulate gains whose true mean is zero, on the exact test hours each
evaluation used, with the dependence described above. A 95 percent interval
should contain zero in about 95 percent of simulations.

- Take the first of A, B, C, D whose coverage is at least 93 percent in every
  window-dependence scenario, on both cross-validation layouts.
- If none reaches that, take the one whose worst coverage is closest to 95.
- A scenario with weather regimes lasting longer than the block is reported
  as a stress test and does not decide the choice.
- Coverage on the holdout layout is reported whatever it is.

Only the test hours are read from the project's outputs. No error, no
prediction and no AQI value enters the simulation.

## The rule for claims

Fixed before the chosen method is run on the results.

- "Beats persistence" is written only where the 95 percent interval excludes
  zero. Otherwise the result is "not resolved".
- Every comparison is also given per city, by the same method. If the overall
  interval excludes zero but a city's does not, the claim names the city it
  holds in and does not speak for the other.
- Gains per fold are shown, because an average can come from a few days.
- The models, the predictions and the folds are not touched. The holdout is
  not rerun; only the intervals on its saved predictions are recomputed.

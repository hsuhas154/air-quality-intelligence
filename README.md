# Air Quality Intelligence Platform

Hourly CPCB air quality index forecasting for Indian cities, built on OpenAQ
observations and Open-Meteo weather, with the forecasting question treated as
something to test rather than assume.

Two findings, and the second one is the point of the project.

**A SARIMA with at most four coefficients beats a forty-five-feature Random
Forest, and forecasting no change is very hard to beat.** In Delhi and
Bengaluru neither model is shown to beat persistence. In five cities nobody
had looked at, under rules written first, SARIMA does at 18 hours, by 0.26 AQI
points, and that rests on Kolkata alone
([below](#does-it-hold-in-cities-nobody-had-looked-at)). In the study's
cross-validation at 24 hours SARIMA's error is 28 percent below the forest's, +6.56 AQI points
[+2.27, +10.85]. The forest was given weather, lags, station counts and six
pollutants, and is clearly worse than forecasting no change at all. SARIMA
sees nothing but the AQI's own history. AIC chose order (2,1,2) in 37 of its
40 fits and (1,1,1) in the other three, all of them Bengaluru folds
(`results/experiments/cv_after_unit_fix_2026-12-19.txt`). The seasonal term is
off by default, so strictly it is an ARIMA fitted through statsmodels'
SARIMAX.

**Most apparent wins in this project turned out to be artifacts, and finding
that out is the work.** A 22 percent improvement came from folds covering 13
percent of the record. A later run reported a mean absolute error of 2.6e54,
because an unconstrained optimiser had found an explosive AR root. And the
claim that SARIMA beats persistence at 18 hours, published here until
December 2026, rested on intervals that were too narrow; judged properly it
is not resolved. All of them are documented here rather than quietly removed
from the history.

### Why persistence is hard to beat, and why it is not a straw man

The AQI at any hour is a mean over the previous 24 hours, so the AQI now and
the AQI h hours from now are built from windows sharing `(24-h)/24` of their
observations. Persistence gets that for free, which is why beating it below
24 hours proves nothing.

| Horizon | Window overlap | Autocorrelation, Bengaluru | Autocorrelation, Delhi |
| --- | --- | --- | --- |
| 1h | 96% | 0.998 | 0.999 |
| 6h | 75% | 0.964 | 0.965 |
| 12h | 50% | 0.899 | 0.889 |
| 18h | 25% | 0.822 | 0.795 |
| 24h | **0%** | **0.755** | **0.696** |

The second column is the arithmetic. The others are not. **At 24 hours the
windows share nothing and the AQI is still correlated at 0.70 to 0.76**,
because air quality changes over days rather than hours. Persistence at 24
hours is therefore a serious baseline rather than an artifact, which is what
makes a model that beats it worth something and a model that loses to it
worth reporting.

Until December 2026 this table pooled the two cities and read 0.793 at 24
hours, higher than either. Delhi's AQI sits well above Bengaluru's, and
pooling two levels adds correlation that has nothing to do with time.

A still earlier claim was worse. `analysis/horizon.py` used to document an
autocorrelation of **-0.085** at 24 hours and conclude that the correlation
was nothing but overlap. Those figures came from the 30-day dataset and from
an AQI that was wrong in several ways at once, and they do not survive the
corrected data. The table above is recomputed from the feature table by
`dashboard.data.window_overlap_table` rather than restated, so it cannot go
stale the same way.

## Results

Mean gain in MAE against persistence, in AQI points, with 95 percent
intervals. Positive is better than persistence.

| Model | Cross-validation, 18h | Cross-validation, 24h | Embargoed holdout, 24h |
| --- | --- | --- | --- |
| SARIMA | +1.48 [-0.33, +3.28] | +0.67 [-1.19, +2.54] | +1.53 [-0.92, +3.99] |
| Random Forest | **-3.37 [-5.33, -1.41]** | **-5.89 [-9.64, -2.14]** | -1.03 [-5.65, +3.59] |
| Climatology | **-23.95 [-30.29, -17.60]** | **-20.24 [-27.05, -13.44]** | -4.98 [-18.07, +8.11] |

SARIMA within each city:

| City | Cross-validation, 18h | Cross-validation, 24h | Embargoed holdout, 24h |
| --- | --- | --- | --- |
| Bengaluru | +0.06 [-0.15, +0.27] | -0.12 [-0.35, +0.12] | +0.24 [-0.15, +0.63] |
| Delhi | +2.89 [-0.68, +6.46] | +1.46 [-2.22, +5.14] | +2.66 [-1.74, +7.07] |

SARIMA against the Random Forest:

| | Cross-validation, 18h | Cross-validation, 24h | Embargoed holdout, 24h |
| --- | --- | --- | --- |
| Gain | **+4.85 [+2.46, +7.23]** | **+6.56 [+2.27, +10.85]** | +2.56 [-1.74, +6.87] |

Bold means the interval excludes zero. What that supports, and what it does
not:

- **SARIMA beats the Random Forest** in cross-validation at both horizons.
- **The Random Forest is worse than persistence** in cross-validation at both
  horizons.
- **SARIMA is not shown to beat persistence**, at either horizon, in either
  city. Every overall estimate is positive, which is consistent with a gain
  and does not demonstrate one.
- **Most of SARIMA's 18-hour gain is one event.** Two of the ten folds, 7 to
  14 July around Delhi's dust storm, average +6.10. The other eight average
  +0.32.
- **The holdout resolves almost nothing**, and that is a property of its size
  rather than of the models. Its 451 forecasts were made at 245 different
  hours, about six independent blocks. Climatology's 31 percent deficit does
  not clear the interval either, which is why a non-significant result here
  is reported as "not resolved" with its block count attached, never as
  "indistinguishable".

Reproduce with `python scripts/evaluate_horizon_forecast.py --sarima` and
`python scripts/evaluate_horizon_holdout.py --sarima`.

## Does it hold in cities nobody had looked at?

The method was fixed on Delhi and Bengaluru, and the holdout has been read
three times. So the same code was run, unchanged, on the same hours in Mumbai,
Pune, Hyderabad, Chennai and Kolkata. Which cities count, the question and
what counts as a yes were committed in `docs/replication.md` before any
forecast for them existed. All five had an AQI in at least half the hours.

**Does SARIMA beat persistence at 18 hours there? Yes, barely: +0.26
[+0.03, +0.49].**

| | 18h | 24h |
| --- | --- | --- |
| SARIMA over persistence | **+0.26 [+0.03, +0.49]** | +0.11 [-0.14, +0.36] |
| Random Forest over persistence | -0.87 [-1.90, +0.17] | -1.12 [-2.51, +0.26] |
| SARIMA over the Random Forest | **+1.13 [+0.19, +2.06]** | +1.23 [-0.07, +2.53] |

| SARIMA over persistence | 18h | 24h |
| --- | --- | --- |
| Chennai | -0.20 [-0.73, +0.34] | -0.64 [-1.38, +0.11] |
| Hyderabad | -0.03 [-0.12, +0.07] | -0.06 [-0.16, +0.04] |
| Kolkata | **+1.22 [+0.10, +2.34]** | +0.99 [-0.19, +2.16] |
| Mumbai | +0.24 [-0.04, +0.51] | +0.27 [-0.04, +0.59] |
| Pune | +0.06 [-0.03, +0.16] | -0.04 [-0.17, +0.10] |

How to read that yes:

- **It is one city.** On its own the gain holds only in Kolkata. The other
  four together average +0.02 [-0.11, +0.15].
- **It is small.** Persistence is off by 5.3 AQI points on average there, and
  SARIMA takes a quarter of a point off that. The AQI is published in whole
  points.
- **It is a narrow pass** for intervals known to be slightly too narrow. It
  does not depend on the resampling seed or the block length.
- **Two of my three expectations were wrong.** I expected the gain not to
  resolve and the forest to be worse than persistence. The gain resolved, and
  the forest did not.

## The live forecast

A backtest can always be suspected of having been fitted to its answers. So
once a day a scheduled job forecasts the AQI 18 and 24 hours ahead in all seven
cities, and commits the forecasts to the `live-record` branch before the
outcome exists. A forecast is never changed, a missed day stays missed, and
outcomes are taken once, two days later. Its AQI accepts 24-hour means with 16
of their hours, CPCB's minimum, because OpenAQ has lacked one hour a night since
late October 2026; the study still requires all 24.

Whether SARIMA beats persistence there is judged once, when 90 days have
settled, by a rule written before the first forecast: `docs/live-forecast.md`.
Until then the dashboard's running count is only that. Each forecast carries a
likely range meant to hold 80 percent of outcomes; on 9,510 June to September
forecasts it held 81, and 82 under the live rule
(`scripts/check_range_coverage.py --live-rule`).

To run a day by hand, into any directory:

```bash
python scripts/run_live_forecast.py --record /tmp/record
```

The first run reads 60 days of history, about 5,000 requests, which takes
about five hours at the pace the client keeps. Later ones read three days,
about 850 requests in 20 minutes to an hour, depending on how fast OpenAQ
answers. Once a week the job also looks for new sensors, which adds about 250.

## What is built

| Area | Status |
| --- | --- |
| OpenAQ ingestion, paginated, with station metadata | working |
| Open-Meteo hourly weather ingestion | working |
| PostgreSQL and PostGIS storage | working |
| Unit normalization with a provider-error correction and a plausibility guard | working |
| CPCB AQI calculator, checked against the published worked examples | working |
| Strict CPCB temporal averaging, 24-hour and 8-hour | working |
| Daily station AQI under the published minimum-data rules | working |
| Hourly feature table with exact time-based lags and weather covariates | working |
| EDA: city AQI summary, mean AQI by city and station-level AQI plots | working, `scripts/run_eda.py` |
| EDA: diurnal and weekday profiles, correlations | helpers in `analysis/metrics.py`, not wired into any script |
| Persistence, climatology and Random Forest evaluation with chronological CV | working |
| Embargoed final holdout | working |
| Streamlit dashboard | working, reads the committed outputs, no database needed |
| SARIMA, walk-forward, on the same folds as the other models | working, `--sarima` |
| Mumbai, Pune, Hyderabad, Chennai and Kolkata, same window and method | working, in a separate database, `--dataset replication` |
| Daily live forecast for all seven cities, on GitHub Actions | `.github/workflows/live-forecast.yml`, record on the `live-record` branch |
| One-hour evaluation scripts and `analysis/forecast.py` | retired to `results/retired_scripts/`, with the reasons there; the one-hour horizon is 96 percent window overlap |

## Data

### Sources

- **Air quality:** the Central Pollution Control Board's (CPCB) continuous
  monitoring network, whose stations are run by CPCB, state pollution control
  boards and partner institutes such as IITM, through
  [OpenAQ](https://openaq.org), which collects and serves them. The live
  forecast reads them through OpenAQ every day.
- **Weather:** [Open-Meteo](https://open-meteo.com), licensed CC BY 4.0.
- **AQI definition:** CPCB, as traced in `docs/aqi-references.md`.

OpenAQ's free tier allows 60 requests a minute and 2,000 an hour, and OpenAQ
suspends accounts that repeatedly exceed them or repeatedly send queries that
time out. The client therefore:

- sends at most 40 requests a minute and 1,000 an hour, four at a time;
- reads a sensor at most ten days at a time, so that no query needs deep pages;
- after a 429, waits for the limit to reset, and after three stops the run;
- after a 408, never sends the same query again: it asks once for the two
  halves, and after five timeouts sends nothing new;
- stops at the first 401 or 403;
- prints how many requests, 429s and 408s each run had.

Run only one job at a time with a key. Large historical downloads belong in
[OpenAQ's archive on AWS](https://docs.openaq.org/aws/about), not the API.

### What was used

Two cities, Delhi and Bengaluru. 2.39 million pollutant measurements from 77
reporting stations, plus hourly weather, over a 91-day ingestion window.
The weather for the whole window comes from Open-Meteo's archive of past model
runs, refetched in December 2026 after the first month was found missing; see
Known gaps.

| | Delhi | Bengaluru |
| --- | --- | --- |
| Stations publishing a daily AQI | 55 | 13 |
| Days with a published AQI | 85 | 85 |
| Mean daily AQI | 114.6 | 65.2 |
| Range | 22 to 712 | 20 to 354 |

Some numbers here are smaller than the raw counts, and the gaps are the
point:

- **77 stations report, 68 publish.** The other nine measure PM alone, so
  they never reach the three pollutants CPCB requires. A station that cannot
  produce a valid AQI is not a station this project can use.
- **85 days of 91.** Three days at the tail of the window are partial, which
  is expected. Three more, 27 to 29 August, hold measurements but no
  publishable AQI in either city: an ingestion gap deep enough that no
  station reached three pollutants with sixteen hours each. The pipeline is
  handling it correctly by publishing nothing, and the hole is real.
- **Delhi carries 27 to 31 reporting PM2.5 stations** against 55 publishing
  overall, which is why the PM2.5 coverage gate is expressed as a fraction of
  the median rather than a fixed count.

The window is the main limitation on the modelling: it holds one season, the
monsoon, so the model cannot learn seasonality and the evaluation cannot test
across seasons. The five further cities add 2.82 million measurements from 78
stations over the same window.

### Known bad sensors

Peenya, Bengaluru (the CPCB station) reports NO2 between 10 and 23 times its
own city's median on four days, 18 August and 6, 7 and 8 September, and at 5
to 8 times on six more in August. It peaks at a 24-hour mean of 345 ug/m3 on
8 September while every other pollutant at that station sits at ordinary
levels. A genuine NO2 episode of that size raises the other combustion
tracers with it. Nothing else moved on any of those days. That analyser is
not measuring NO2.

It is reported by `scripts/diagnose_aqi_extremes.py` and **not** excluded from
any result. Dropping a station is a decision with its own bias, and the
report exists so that the decision is visible rather than buried in a filter.

## The AQI calculator

`analysis/aqi.py` is the authoritative implementation, and it is checked
against CPCB's own calculator spreadsheet cell by cell:
`tests/test_aqi.py` carries a transcription of those formulas and compares
the two across a dense grid for every pollutant, including the sample inputs
the spreadsheet ships with. `docs/aqi-references.md` names the source for
every constant and records one retraction, where a government table that
prints closed top bands turned out to contradict the official calculator.

Three properties worth knowing before reading the code:

- The sub-index anchors on the previous category's upper limit, not on the
  band's displayed lower bound. The difference is up to one point on every
  value in the dataset.
- The top band is open and the arithmetic has no ceiling, so a sub-index can
  exceed 500. The 500 cap is a reporting convention applied separately, via
  `SubIndex.reported_value`. `SubIndex.extrapolated` and
  `daily_aqi.extrapolated` mark the readings that sit past the highest
  published breakpoint.
- A concentration of zero counts as missing, not as clean air, when deciding
  whether three pollutants are present. That is CPCB's rule, not ours.
- The AQI the model is trained on requires all six pollutants to be present,
  which is stricter than CPCB requires. That is a deliberate project choice,
  recorded in `analysis/features.py`, and it costs rows.

## Architecture

```text
OpenAQ ─────┐
            ├──> ingestion ──> PostgreSQL/PostGIS ──> features ──> AQI ──> evaluation
Open-Meteo ─┘         │              │                   │
                      │              │                   └── strict 24h/8h averaging
                      │              └── stations, measurements, weather, daily_aqi
                      └── retries, pagination, unit normalization
```

## Quick start

```bash
cp .env.example .env
# Add OPENAQ_API_KEY to .env

docker compose up -d db
docker compose exec -T db psql -U aqi -d air_quality < sql/schema.sql
```

Then, in order:

```bash
python scripts/ingest_openaq.py --dataset study
python scripts/ingest_weather.py --dataset study
python scripts/calculate_daily_aqi.py
python scripts/run_eda.py
python scripts/evaluate_horizon_forecast.py
python scripts/evaluate_horizon_holdout.py
```

The five further cities live in a database of their own, so that they cannot
change the study's numbers:

```bash
docker compose exec -T db createdb -U aqi air_quality_extension
docker compose exec -T db psql -U aqi -d air_quality_extension < sql/schema.sql
python scripts/ingest_openaq.py --dataset replication
python scripts/ingest_weather.py --dataset replication
python scripts/evaluate_horizon_forecast.py --sarima --dataset replication
```

`python scripts/check_study_frozen.py` rebuilds the study's feature table and
confirms that nothing has moved.

The dashboard needs none of that. It reads the committed CSVs in `outputs/`,
so a fresh clone can start it straight away:

```bash
streamlit run app/streamlit_app.py
```

That is deliberate. Requiring the database would mean requiring ninety days
of ingestion first, and a dashboard nobody can start is not a dashboard. It
shows the model comparison with its intervals, overall and per city, the gain
in each fold, the overlap finding, the AQI
history, and a section on what the data does not cover. Its numbers go
through `analysis.significance`, the same code the command-line evaluation
uses, so it cannot quietly disagree with the run that produced its inputs.

Tests and linting:

```bash
pip install -e ".[dev]"
pytest -q
ruff check .
```

## Evaluation design

The things that make the numbers trustworthy, and the reasons each is there:

- **Chronological expanding-window folds**, never a random split, with
  assertions that no fold's training set reaches past its test set.
- **An embargo** at each split boundary equal to the forecast horizon, in
  every cross-validation fold and at the holdout, so a training row's target
  cannot fall inside the test period. Cross-validation lacked it until
  December 2026, while the holdout had it. Adding it made the Random Forest
  about one MAE point worse, almost all of it in the first `horizon` hours of
  each fold, the hours whose targets sat next to the leaked labels.
- **A fold coverage guard.** An earlier run reported a 22 percent improvement
  from folds that between them covered 13 percent of the rows and none of the
  final month. The guard makes that failure loud instead of flattering.
- **Training-only imputation**, fitted on the training fold and applied to the
  test fold.
- **A leakage guard on the feature list**, so a target column cannot reach the
  model by being renamed.
- **A final holdout** that was embargoed and left untouched until the model
  design was fixed. It has since been read twice more, each time after a data
  repair and with no model change; see Known gaps.

### On benchmarking SARIMA

`python scripts/evaluate_horizon_forecast.py --sarima` scores it beside
persistence, climatology and the Random Forest, on the same folds and the same
target. The training embargo does not touch it: it is fitted on the AQI up to
the cutoff, never on a target. Three things make that comparison honest rather
than decorative:

- **The series keeps its gaps.** The AQI has holes, including three days at
  the end of August. The previous implementation called `dropna()` before
  fitting, which closes the holes and shifts every later observation earlier,
  so a 24-hour seasonal term was being estimated against a series that was no
  longer hourly.
- **Parameters come from the training window only.** The order is chosen by
  AIC over a small candidate set, refitted per fold. At each test hour the
  filter is advanced with the observations that existed then, and asked for a
  forecast; the coefficients never see the test period.
- **A failed fit is reported, not replaced.** The previous implementation
  fell back to the naive forecast below 48 points, which would have published
  persistence's score under SARIMA's name. Rows SARIMA cannot predict are
  counted, and if it covers fewer rows than the other models, every model is
  scored again on exactly the rows it managed.

It is off by default because it fits every candidate order per fold per city
and then steps a Kalman filter through every hour.

The first run of it reported a mean absolute error of 2.6e54. That was not a
bad forecast, it was a divergent one: `enforce_stationarity` was off, so the
optimiser was free to settle on an AR root inside the unit circle, and an
explosive process compounds like phi to the power of the walk. The AQI makes
that trap easy to fall into, because a 24-hour rolling mean has a nearly flat
differenced series and therefore a nearly flat likelihood surface for an
unconstrained optimiser to wander across. The fit is now constrained, and a
forecast outside `[0, 5x the training maximum]` is discarded and counted
rather than scored. It is never clamped: clamping a divergent forecast to a
plausible number hides the divergence inside a respectable-looking error.

## Is a difference real?

Every model is also reported against persistence as a paired comparison, with
a 95 percent interval on the mean gain, overall and within each city.

The interval resamples whole blocks of clock time, `horizon + 24` hours long,
with both cities together. Two forecasts closer than that share some of the
observations they are judged on, and one weather system can move both cities,
so neither nearby hours nor a second city is independent evidence.

That method was chosen by a rule written before it was run on any result,
using simulated data where the true gain is zero. A 95 percent interval made
the old way, from 24-hour blocks of rows, contained zero only 67 to 81
percent of the time. The current one manages about 89, so it is still
slightly too narrow and a narrow pass is weak evidence. The candidates, the
rule and the table are in `docs/interval-method.md`, and
`python scripts/check_interval_coverage.py` reproduces it.

The win rate is printed alongside, because the two answer different
questions: the interval says whether the average gain is real, the win rate
says how often you would actually prefer the model. A model can win on the
mean while losing most hours, if its wins are larger.

## Known gaps

- **The holdout has been read three times.** Both later readings followed a
  repair to the data, with no change to any model, feature or parameter, and
  neither changed a conclusion. The earlier numbers are in the git history.
  - *Weather, 18 December 2026.* The first month of weather was missing in
    every city: Open-Meteo had answered the September request with nulls, and
    they were stored as NaN, which hid them from SQL checks. The window was
    refetched from Open-Meteo's archive of past model runs. Only the Random
    Forest uses weather, and its holdout MAE went from 16.75 to 17.88.
  - *Units, 19 December 2026.* NO2 and SO2 had been converted as ppb and CO
    as ppm, following OpenAQ's labels and a guess from their magnitudes.
    OpenAQ has since relabelled the sensors, and the readings turn out to
    have been ug/m3 and mg/m3 all along, so the three were 1.88, 2.62 and
    1.145 times too high. PM10 usually sets the AQI, so it changed in 10
    percent of Delhi's hours and 5 percent of Bengaluru's, always downward,
    but in 31 percent of station days. The evidence is in
    `results/experiments/openaq_unit_labels_2026-12-19.txt`.
- **A day in the daily station AQI is a UTC day,** 05:30 to 05:30 in India. On
  Indian calendar days 88 percent of station days would have a different AQI,
  by 8.1 points on average and 5 in the median, while the city means barely
  move: 113.9 instead of 114.6 in Delhi, 64.9 instead of 65.2 in Bengaluru.
  Only the daily table under Data is affected. Every forecast uses the hourly
  AQI, which has no day boundary.
- The PM2.5 coverage gate takes a city's usual station count from the whole
  window, which includes hours after the one being judged. Using only the past
  would change the verdict in one hour of the study's 4,321.
- The raw-concentration results at 6 and 12 hours were produced on the earlier
  30-day dataset and have not been regenerated.
- **In the study's two cities SARIMA's gain over persistence is unresolved,
  and the holdout cannot settle it.** Six blocks is too few. Five more cities
  resolved it at 18 hours only through Kolkata. Other seasons, and forecasts
  made before the outcome is known, are the tests still missing.
- The SARIMA order is chosen from three candidates. A wider search, or a
  seasonal term, might do better; `--seasonal` exists and has not been run.
- The dashboard's figures are tested for structure, not appearance.
  `tests/test_dashboard_charts.py` checks axes, legends, palette, line widths
  and hover layers. The layout was last reviewed by eye in light mode, in
  December 2026; dark mode has not been.
- CPCB's own calculator has a transcription error in the O3 top band that
  would make the sub-index jump 65 points across one unit of ozone. This
  project uses the consistent form instead; see `docs/aqi-references.md`.

## Licence

See `LICENSE`.

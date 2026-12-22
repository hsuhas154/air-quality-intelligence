# The live forecast, and how it will be judged

Written on 19 December 2026, before the first live forecast was issued. The
16-hour rule below was added on 20 December, also before the first one. On 22
December the backup runs and the same-day retry in rules 2 and 3 were added,
and rule 4 now counts its week in the city's data rather than on the calendar,
after OpenAQ suspended access; none of these changes how a forecast is made.

## Why

Everything else in this project was judged on data that already existed. The
holdout has been read three times, and even the five unseen cities belong to
one monsoon. A forecast saved before its outcome exists cannot have been
fitted to it.

## What happens every day

At 12:17 UTC, 17:47 in India, a scheduled job reads the last few days of
measurements for Delhi, Bengaluru, Mumbai, Pune, Hyderabad, Chennai and
Kolkata, and forecasts the AQI 18 and 24 hours after each city's last valid
hour. It commits the forecasts to the `live-record` branch. GitHub's own log
of that run and that push is the evidence of when they were made.

GitHub starts scheduled jobs late, by five and nine hours on the first two
days, so the job is also started at 14:17 and 16:17 UTC. Once every city has
the day's forecast, those runs do nothing.

- **Two forecasts are recorded:** persistence, which is the AQI at that last
  hour, and SARIMA, fitted on the last 60 days with the study's three orders
  and AIC. The Random Forest is left out: it never beat persistence.
- **A likely range** comes with SARIMA's, meant to hold 80 percent of outcomes.
  It is the model's own range, chosen by `scripts/check_range_coverage.py`.
  On June to September data it held 81 percent overall, but only 68 to 69
  percent in Bengaluru. Checked again with the 16-hour rule below (`--live-rule`)
  it held 83 percent at 18 hours and 81 at 24, and least in Bengaluru and
  Hyderabad, 74 to 77.
- **The AQI is the study's, with one difference:** all six pollutants and
  enough PM2.5 stations, but a 24-hour mean needs 16 of its hours, not all 24.
  Above 500 the AQI is kept as computed and shown as "500+".

### Why 16 hours and not 24

Since late October 2026 OpenAQ has had no CPCB readings from 18:00 to 19:00
UTC, every night and in every city. The study's rule needs all 24 hours, so one
hour missing a night leaves no AQI at all: a first run on real data, on 19
December, issued nothing. Sixteen hours is CPCB's own minimum
(`docs/aqi-references.md`), and the daily AQI here already used it. The 8-hour
means for CO and O3 still need all eight hours, so there is no AQI from 18:00
to 01:00 UTC. A forecast normally starts from about 09:00 or 10:00 and ends
outside those hours. One that starts from 07:00 or earlier, because readings
came in late, has an 18-hour target inside them and is recorded as having no
outcome.

What it costs was measured by hiding that hour from the June to September data
(`scripts/check_window_rule.py`): the AQI is off by 0.43 points on average and
0.21 too low, at most 9. Filling the hour in from its neighbours came closer,
0.20, but is a rule of our own making and, in the 60 days to 19 December, gave
an AQI around forecast time on 75 percent of days against 82.

The study keeps its stricter rule and none of its numbers change. The two are
therefore not exactly the same quantity, and live scores should not be pooled
with the study's.

## Rules that cannot bend

1. **A forecast is never changed or removed.** The file is only added to.
2. **One forecast per city per day.** Running the job again does nothing for a
   city already forecast that day. A run that could not forecast a city records
   why; a later run on the same UTC day may still forecast it, since nothing
   about the outcome is known yet. The row saying why stays.
3. **Missed days stay missed.** If no run forecast a city on a day, because the
   job did not run, or the city had no AQI in the last six hours, or its model
   failed, that is recorded with the reason and never filled in afterwards.
   A run that could read no measurement at all is marked as failed on GitHub.
4. **An outcome is taken once,** two days after the target hour, when late
   readings have arrived. An hour still without an AQI once the record holds a
   week of that city's readings after it is recorded as having none. While no
   readings can be fetched, no outcome is given up.
5. **A change of method gets a new name** in the `method` column and starts its
   record from zero. The present one is `sarima-v1`. The libraries that do the
   arithmetic are pinned in `constraints-live.txt`, because a new version of
   one can change a forecast as surely as a new model.

## The question, asked once

When 90 different days have settled: over the seven cities together, does
SARIMA beat persistence at 18 hours?

"Yes" only if the 95 percent interval on the mean gain lies above zero, "no"
if it lies below, otherwise "not resolved". The interval resamples two-day
blocks, which cover the horizon plus 24 hours, with all cities of a day
together. Where the answer is yes, the cities it holds in on their own are
named.

Until then the dashboard shows a running count and calls it that. Nothing is
decided from it, and it is not a reason to stop early or to change the method.

Reported alongside, whatever they show: 24 hours, each city, and how often the
outcome fell inside the likely range.

## What I expect

A gain under one AQI point, not resolved at 90 days. The range holding a little
fewer than 80 percent, because winter in the north is rougher than the monsoon
it was checked on.

## Known limits

- The 18 and 24 hours count from the last measured hour, two or three hours
  before the forecast is issued.
- Scheduled jobs on GitHub can start late or be skipped, and are switched off
  in a repository left without activity for 60 days.
- A city's AQI is a mean over the stations that answered. If some requests fail,
  fewer stand behind the newest hours; under three quarters of the usual PM2.5
  stations, the hour has no AQI.
- The inputs are what OpenAQ had at that moment. Late readings are used for
  outcomes and never to redo a forecast.

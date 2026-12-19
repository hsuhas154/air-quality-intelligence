# The live forecast, and how it will be judged

Written on 19 December 2026, before the first live forecast was issued.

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

- **Two forecasts are recorded:** persistence, which is the AQI at that last
  hour, and SARIMA, fitted on the last 60 days with the study's three orders
  and AIC. The Random Forest is left out: it never beat persistence.
- **A likely range** comes with SARIMA's, meant to hold 80 percent of outcomes.
  It is the model's own range, chosen by `scripts/check_range_coverage.py`.
  On June to September data it held 81 percent overall, but only 68 to 69
  percent in Bengaluru.
- **The AQI is the study's:** all six pollutants, complete averaging windows,
  enough PM2.5 stations. Above 500 it is kept as computed and shown as "500+".

## Rules that cannot bend

1. **A forecast is never changed or removed.** The file is only added to.
2. **One forecast per city per day.** Running the job again does nothing for a
   city already forecast that day.
3. **Missed days stay missed.** If the job did not run, or a city had no AQI in
   the last six hours, or its model failed, that is recorded with the reason
   and never filled in afterwards.
4. **An outcome is taken once,** two days after the target hour, when late
   readings have arrived. An hour still without an AQI after a week is
   recorded as having none.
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

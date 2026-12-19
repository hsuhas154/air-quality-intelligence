# Does it hold in cities nobody has looked at?

Written on 19 December 2026, while the data was downloading and before any
forecast for these cities had been made. The commit history shows the order.

## Why

The study found that SARIMA's gain over persistence is not resolved in Delhi
or Bengaluru, and that most of its 18-hour gain came from one dust storm. The
holdout has been read twice and cannot settle anything. Cities whose results
nobody has seen can: nothing about the method was chosen with them in mind.

## What is fixed

- **Cities:** Mumbai, Pune, Hyderabad, Chennai and Kolkata. Every OpenAQ
  station within 25 km of the centre, as in the study.
- **Hours:** the study's window, 26 June 07:00 to 24 September 2026 08:00 UTC.
- **Method:** `scripts/evaluate_horizon_forecast.py --sarima`, unchanged. The
  same features, the same three SARIMA orders chosen by AIC, the same forest
  parameters, the same ten expanding folds with the same embargo, the same
  18 and 24 hour horizons. The forest is trained on the new cities together,
  as it was on the study's two.
- **Interval:** the one in `docs/interval-method.md`, all cities together.
- **Weather:** the same Open-Meteo archive the study uses.

## Which cities count

Decided on coverage alone, before any forecast is scored. A city is included
if at least half of the window's hours have a valid AQI. The study's cities
had 66 and 72 percent. A city below that is listed with its coverage and left
out of every score. Nothing else can remove a city.

## The question and the rule

**Primary:** over the included cities together, does SARIMA beat persistence
at 18 hours? "Yes" only if the 95 percent interval on the mean gain lies above
zero. "No" if it lies below. Otherwise "not resolved", and that is what will
be written.

**Secondary,** reported whatever they show and not used to rescue the
primary: 24 hours, each city, each fold, the forest against persistence, and
SARIMA against the forest.

## What I expect

SARIMA's gain at 18 hours is positive but under one AQI point, and not
resolved. The forest is worse than persistence. SARIMA beats the forest.

## What was already known

- Which stations report, and how often, from a coverage check.
- That the late August outage affects these cities too.
- Nothing about their AQI, and nothing about any forecast.

## One open problem

While preparing this, OpenAQ turned out to have corrected its unit labels.
NO2 and SO2 from CPCB stations are in ug/m3 and CO in mg/m3; the study had
converted them as ppb and ppm. The new cities are downloaded with the correct
labels. The study is not corrected by this document, so the two are not yet
measured on the same scale.

**Added later the same day, still before any forecast for these cities:** the
study has been corrected. Its feature table, results and holdout were rebuilt
with the true units, so both are now on the same scale.

## What happened

Run once, on 19 December 2026, after every sensor had been downloaded. The
first download had lost 53 sensors to server timeouts; they were fetched
before anything was scored. Everything above this line was written first.

**Coverage:** Mumbai 72.8, Pune 68.3, Hyderabad 69.3, Chennai 62.0 and Kolkata
73.4 percent. All five are included.

**Primary answer: yes.** SARIMA's 18-hour gain over persistence is +0.26
[+0.03, +0.49], from 21 blocks. Under the claim rule in
`docs/interval-method.md` the claim names where it holds: on its own, only
Kolkata, +1.22 [+0.10, +2.34].

**Secondary.** At 24 hours SARIMA is not resolved, +0.11 [-0.14, +0.36]. The
forest is not resolved against persistence at either horizon. SARIMA beats the
forest at 18 hours, +1.13 [+0.19, +2.06], and not at 24, +1.23 [-0.07, +2.53].

**Against what I expected.** The gain was positive and under a point, as
expected. It resolved, which I did not expect. The forest was not shown to be
worse than persistence, which I did expect. SARIMA beat the forest at one
horizon of two.

**Exploratory, after the result was known,** and unable to change the answer:
without Kolkata the other four average +0.02 [-0.11, +0.15]. Leaving out
Mumbai instead also crosses zero. The lower bound stays above zero for 50
different seeds and for blocks of 24 to 96 hours.

"""Air Quality Intelligence: what the data supports, and what it does not.

Reads the committed run artifacts in outputs/, so a fresh clone can start it
without a database or ninety days of ingestion:

    streamlit run app/streamlit_app.py

The page only lays things out. Every number on it comes from
air_quality_intelligence.dashboard.data, which is tested, and through it from
analysis.significance, the same code the command-line evaluation uses.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from air_quality_intelligence.config.datasets import REPLICATION, STUDY
from air_quality_intelligence.config.settings import settings
from air_quality_intelligence.dashboard.charts import (
    comparison_figure,
    fold_gain_figure,
    history_figure,
    window_overlap_figure,
)
from air_quality_intelligence.dashboard.data import (
    city_comparison_table,
    comparison_frame,
    comparisons,
    coverage_summary,
    daily_city_aqi,
    display_comparison_table,
    display_coverage_table,
    fold_gains,
    headline_figures,
    load_artifacts,
    load_live,
    primary_answer,
    result_panels,
    window_overlap_table,
)
from air_quality_intelligence.live.forecast import (
    HORIZONS,
    days_stale,
    latest_table,
    scored,
    track_record,
)

st.set_page_config(
    page_title="Air Quality Intelligence",
    page_icon=":material/air:",
    layout="wide",
)

DARK = str(st.get_option("theme.base") or "light").lower() == "dark"
CHART = {"width": "stretch", "config": {"displayModeBar": False}}


@st.cache_data(show_spinner=False)
def artifacts(directory: str):
    return load_artifacts(directory)


@st.cache_data(show_spinner=False, ttl=1800)
def live_record(source: str):
    return load_live(source)


data = artifacts(STUDY.output_dir)
unseen = artifacts(REPLICATION.output_dir)

st.title("Air Quality Intelligence")
st.caption(
    "Forecasting the CPCB air quality index 18 and 24 hours ahead, June to "
    "September 2026. The tiles are for Delhi and Bengaluru, the cities of the "
    "study; five more cities tested it afterwards. Apart from the live forecast, "
    "every result in the tiles, charts and tables is computed from the committed "
    "run outputs by the same code the command-line evaluation uses."
)
st.caption(
    "Air quality data: CPCB's monitoring network, through "
    "[OpenAQ](https://openaq.org). Weather: [Open-Meteo](https://open-meteo.com), "
    "CC BY 4.0."
)

if data.missing:
    st.warning(
        "Missing run outputs: "
        + ", ".join(data.missing)
        + ". Produce them with `python scripts/evaluate_horizon_forecast.py "
        "--sarima` and `python scripts/evaluate_horizon_holdout.py --sarima`."
    )

# ---------------------------------------------------------------------------
# Headline figures
# ---------------------------------------------------------------------------

headlines = headline_figures(data)

if headlines:
    for column, headline in zip(st.columns(len(headlines)), headlines, strict=True):
        with column, st.container(border=True, height="stretch"):
            st.metric(headline.label, headline.value)
            st.caption(headline.detail)

live_tab, results_tab, unseen_tab, horizon_tab, data_tab, limits_tab = st.tabs(
    [
        "Live forecast",
        "Results",
        "Five unseen cities",
        "Why 24 hours",
        "The data",
        "Method and limits",
    ]
)

# ---------------------------------------------------------------------------
# Live forecast
# ---------------------------------------------------------------------------

with live_tab:
    forecasts, outcomes = live_record(settings.live_record)

    if forecasts.empty:
        st.info(
            "The daily forecast has not started yet, or its record cannot be "
            "reached from here. Its rules are in `docs/live-forecast.md`."
        )
    else:
        issued = pd.to_datetime(forecasts["issued_at"].iloc[-1], utc=True)
        st.subheader(f"Issued {issued.tz_convert('Asia/Kolkata'):%d %B %Y, %H:%M} IST")
        late = days_stale(issued, datetime.now(UTC))

        if late:
            st.warning(
                f"This forecast is {late} days old. The daily job has not recorded a "
                "newer one, so it says nothing about today."
            )

        st.dataframe(latest_table(forecasts), width="stretch", hide_index=True)
        st.caption(
            "SARIMA's forecast, with the range meant to hold the outcome 80 percent "
            "of the time. Hours count from the last measured AQI, usually two or "
            "three hours before the forecast was issued."
        )

        st.subheader("How the forecasts have done")
        history = scored(forecasts, outcomes)
        records = {horizon: track_record(history, horizon) for horizon in HORIZONS}
        rows = [
            {
                "Horizon": f"{horizon} hours",
                "Days settled": record["days"],
                "Forecasts": record["forecasts"],
                "SARIMA MAE": record["sarima_mae"],
                "Persistence MAE": record["persistence_mae"],
                "Gain": record["gain"],
                "95% interval": f"[{record['low']:+.2f}, {record['high']:+.2f}]"
                if record["blocks"] >= 2
                else "too few days",
                "Inside the range": record["inside"] * 100,
            }
            for horizon, record in records.items()
            if record
        ]

        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "SARIMA MAE": st.column_config.NumberColumn(format="%.2f"),
                    "Persistence MAE": st.column_config.NumberColumn(format="%.2f"),
                    "Gain": st.column_config.NumberColumn(format="%+.2f"),
                    "Inside the range": st.column_config.NumberColumn(format="%.0f%%"),
                },
            )
            st.caption(
                "A running count, not a verdict. The question is judged once, when 90 "
                "days have settled, by the rule in `docs/live-forecast.md`."
            )
        else:
            st.info("No forecast has settled yet. The first do two days after their target hour.")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

TABLE_FORMATS = {
    "MAE": st.column_config.NumberColumn(format="%.2f"),
    "Gain": st.column_config.NumberColumn(format="%+.2f"),
    "Win rate": st.column_config.NumberColumn(
        format="%.1f%%", help="Share of hours the model was closer than persistence"
    ),
}



def choose_panel(panels: dict, key: str):
    """One selector above everything it changes."""

    names = list(panels)
    chosen = st.segmented_control(
        "Evaluation", names, default=names[0], label_visibility="collapsed", key=key
    )

    return panels[chosen or names[0]]


def show_comparison(panel, note: str) -> None:
    """The gain of every model over persistence, as a chart and a table."""

    frame = comparison_frame(comparisons(panel.rows, panel.target))
    first = frame.iloc[0]

    st.plotly_chart(comparison_figure(frame, DARK), **CHART, key=f"comparison {note} {panel.title}")
    st.caption(
        f"All models scored on the same {int(first['n']):,} forecasts, made at "
        f"{panel.hours:,} different hours. Persistence MAE on them: "
        f"{first['baseline_mae']:.2f} AQI points. {note}"
    )
    st.dataframe(
        display_comparison_table(frame),
        width="stretch",
        hide_index=True,
        column_config=TABLE_FORMATS,
    )


def show_cities(panel) -> None:
    st.subheader("City by city")
    st.dataframe(
        city_comparison_table(panel),
        width="stretch",
        hide_index=True,
        column_config=TABLE_FORMATS,
    )


def show_fold_table(folds) -> None:
    shown = folds.assign(
        start=folds["start"].dt.strftime("%d %b %Y"),
        end=folds["end"].dt.strftime("%d %b %Y"),
    ).rename(columns={"fold": "Fold", "start": "From", "end": "To", "overall": "Gain, all cities"})
    st.dataframe(
        shown,
        width="stretch",
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%+.2f") for column in shown.columns[3:]
        },
    )


FOLDS_NOTE = "Ten expanding-window folds, embargoed at each boundary."

with results_tab:
    st.markdown(
        "Each model's mean gain in absolute error over **persistence**, which "
        "forecasts that the AQI will stay where it is now. A dot right of the "
        "dashed line is better than persistence, and the line through it is a "
        "95 percent interval. Errors that are close in time share "
        "observations, and one weather system can move both cities, so the "
        "interval resamples whole **blocks of time with both cities "
        "together**. An interval that crosses the dashed line is **not "
        "resolved**, which is not the same as no difference."
    )

    panels = {panel.title: panel for panel in result_panels(data)}

    if panels:
        panel = choose_panel(panels, "study")
        show_comparison(
            panel,
            "The holdout is the latest 20 percent of each city's record, embargoed from "
            "training. It has been read three times: once in September, and twice in "
            "December after the data repairs described under Method and limits, with no "
            "model change."
            if panel.title.startswith("Holdout")
            else FOLDS_NOTE,
        )

        st.info(
            "**What this supports.** In cross-validation a SARIMA with at most "
            "four coefficients, which sees nothing but the AQI's own history, "
            "beats a Random Forest given weather, lags, station counts and six "
            "pollutants. The forest is clearly worse than persistence, which is "
            "to say worse than doing nothing. **In these two cities no model is "
            "shown to beat persistence.**"
        )

        show_cities(panel)

        folds = fold_gains(panel)

        if not folds.empty:
            st.subheader("Where SARIMA's gain comes from")
            st.markdown(
                "SARIMA's gain over persistence in each of the ten test periods. "
                "Most of it comes from Delhi between 7 and 14 July, around the "
                "dust storm of 11 and 12 July. A gain that rests on one event is "
                "a reason for caution, not a general result."
            )
            st.plotly_chart(fold_gain_figure(folds, DARK), **CHART)

            with st.expander("Table view"):
                show_fold_table(folds)

# ---------------------------------------------------------------------------
# Five unseen cities
# ---------------------------------------------------------------------------

with unseen_tab:
    st.markdown(
        f"The same method, unchanged, on the same hours in cities whose results "
        f"nobody had seen when it was fixed: {', '.join(REPLICATION.cities)}. "
        "Which cities count, the question, and what counts as a yes were written "
        "down in `docs/replication.md` before any forecast for them existed."
    )

    answer = primary_answer(unseen)

    if answer is None:
        st.info("This evaluation has not been run yet.")
    else:
        with st.container(border=True):
            st.metric("Does SARIMA beat persistence at 18 hours here?", answer.word)
            st.caption(answer.detail)
            st.markdown(f"**Where it holds.** {answer.reach}")

        panel = choose_panel({p.title: p for p in result_panels(unseen)}, "unseen")
        included = sorted(panel.rows["city"].unique())
        left_out = [city for city in REPLICATION.cities if city not in included]
        show_comparison(
            panel,
            FOLDS_NOTE
            + (
                f" Left out for having an AQI in under half the hours: {', '.join(left_out)}."
                if left_out
                else " Every city had an AQI in at least half the hours."
            ),
        )
        show_cities(panel)

        with st.expander("SARIMA's gain over persistence in each fold"):
            show_fold_table(fold_gains(panel))

# ---------------------------------------------------------------------------
# Why 24 hours
# ---------------------------------------------------------------------------

with horizon_tab:
    st.markdown(
        "The AQI at any hour is a mean over the previous 24 hours, so the AQI "
        "now and the AQI **h** hours from now are computed from windows that "
        "share `(24-h)/24` of their observations. One hour ahead, 96 percent of "
        "the answer has already been measured, and any model looks excellent "
        "producing it. That is why this project forecasts 18 and 24 hours ahead."
    )

    if data.features is not None and not data.features.empty:
        overlap = window_overlap_table(data.features, range(1, 49))

        st.plotly_chart(window_overlap_figure(overlap, DARK), **CHART)

        prefix = "autocorrelation_"
        cities = {
            column: column.removeprefix(prefix)
            for column in overlap.columns
            if column.startswith(prefix)
        }
        at_24 = overlap.loc[overlap["horizon"] == 24].iloc[0]
        remaining = " and ".join(
            f"**{at_24[column]:.2f}** in {city}" for column, city in cities.items()
        )

        st.markdown(
            f"**Overlap is only half of it.** At 24 hours the windows share "
            f"nothing, and the AQI is still autocorrelated: {remaining}. Air "
            "quality changes slowly, over days rather than hours. That makes "
            "persistence a genuinely strong baseline at 24 hours rather than a "
            "straw man."
        )

        with st.expander("Table view"):
            labels = {column: f"Autocorrelation, {city}" for column, city in cities.items()}
            number = st.column_config.NumberColumn(format="%.3f")
            st.dataframe(
                overlap[["horizon", "window_overlap", *cities, "n"]].rename(
                    columns={
                        "horizon": "Horizon (h)",
                        "window_overlap": "Window overlap",
                        "n": "Paired hours",
                        **labels,
                    }
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "Window overlap": number,
                    **dict.fromkeys(labels.values(), number),
                },
            )

# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------

with data_tab:
    if data.features is not None and not data.features.empty:
        st.markdown(
            "Daily mean of the hourly city AQI. Gaps are days without a valid "
            "AQI, and a dot is a single day between two gaps. The model's AQI "
            "needs all six pollutants and a full averaging window, and the "
            "network did not always provide one."
        )
        st.plotly_chart(history_figure(daily_city_aqi(data.features), DARK), **CHART)

        st.dataframe(
            display_coverage_table(coverage_summary(data.features)),
            width="stretch",
            hide_index=True,
            column_config={
                "Coverage": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

# ---------------------------------------------------------------------------
# Method and limits
# ---------------------------------------------------------------------------

with limits_tab:
    st.markdown(
        """
**How the numbers are made.** The AQI follows CPCB's own calculator
spreadsheet cell by cell. Cross-validation uses ten chronological
expanding-window folds; training rows whose target falls after a fold's
cutoff are dropped, so no model learns from the period it is scored on.
SARIMA is refitted per fold and city on training data only, then stepped
forward hour by hour.

**Known limitations, stated rather than hidden.**

- **The holdout has been read three times.** Twice in December a fault in the
  data was repaired and the holdout read again, with no model change: first a
  missing month of weather, then NO2, SO2 and CO, which had been converted
  from the wrong units and were too high. No conclusion changed either time.
- **The intervals are still a little too narrow.** In simulations where the
  true gain is zero, a 95 percent interval made this way contains zero about
  89 percent of the time. The method used until December 2026 managed 67 to
  81 percent, and an earlier claim that SARIMA beats persistence at 18 hours
  did not survive the correction. See `docs/interval-method.md`.
- **The holdout resolves almost nothing.** Its 451 forecasts were made at 245
  different hours, about six independent blocks. At that size not even
  climatology's 31 percent deficit clears the interval. That is a limit on
  the test, not a finding about the models.
- **Some days have no AQI.** The largest hole is an ingestion gap on 27 to 29
  August, when no station in either city met CPCB's minimum for a daily AQI.
  The hourly city AQI used for forecasting is stricter, so it has further
  gaps, all visible under The data. None of them is filled in.
- **Peenya, Bengaluru reports NO2** at 10 to 23 times its city's median on
  four days, and 5 to 8 times on six more, while its other pollutants sit at
  ordinary levels. That analyser is not measuring NO2. It is reported by
  `scripts/diagnose_aqi_extremes.py` and **not** excluded from any result.
- **Ninety days is one season.** The model cannot learn seasonality and the
  evaluation cannot test across seasons.
"""
    )

    st.caption(
        "Sources for every AQI constant are in docs/aqi-references.md, traced to "
        "CPCB's own calculator spreadsheet."
    )

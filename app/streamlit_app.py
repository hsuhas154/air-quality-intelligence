"""Air Quality Intelligence: what the data supports, and what it does not.

Reads the committed run artifacts in outputs/, so a fresh clone can start it
without a database or ninety days of ingestion:

    streamlit run app/streamlit_app.py

The page only lays things out. Every number on it comes from
air_quality_intelligence.dashboard.data, which is tested, and through it from
analysis.significance, the same code the command-line evaluation uses.
"""

from __future__ import annotations

import streamlit as st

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
    result_panels,
    window_overlap_table,
)

st.set_page_config(
    page_title="Air Quality Intelligence",
    page_icon=":material/air:",
    layout="wide",
)

DARK = str(st.get_option("theme.base") or "light").lower() == "dark"
CHART = {"width": "stretch", "config": {"displayModeBar": False}}


@st.cache_data(show_spinner=False)
def artifacts():
    return load_artifacts("outputs")


data = artifacts()

st.title("Air Quality Intelligence")
st.caption(
    "Forecasting the CPCB air quality index 18 and 24 hours ahead for Delhi and "
    "Bengaluru, June to September 2026. Every result in the tiles, charts and "
    "tables is computed from the committed run outputs by the same code the "
    "command-line evaluation uses."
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

results_tab, horizon_tab, data_tab, limits_tab = st.tabs(
    ["Results", "Why 24 hours", "The data", "Method and limits"]
)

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
        names = list(panels)
        chosen = st.segmented_control(
            "Evaluation", names, default=names[0], label_visibility="collapsed"
        ) or names[0]
        panel = panels[chosen]
        frame = comparison_frame(comparisons(panel.rows, panel.target))

        st.plotly_chart(comparison_figure(frame, DARK), **CHART)

        first = frame.iloc[0]
        st.caption(
            f"All models scored on the same {int(first['n']):,} forecasts, made at "
            f"{panel.hours:,} different hours. Persistence MAE on them: "
            f"{first['baseline_mae']:.2f} AQI points."
            + (
                " The holdout is the latest 20 percent of each city's record, "
                "embargoed from training. It has been read twice: once in "
                "September, and once in December after the weather repair "
                "described under Method and limits, with no model change."
                if chosen.startswith("Holdout")
                else " Ten expanding-window folds, embargoed at each boundary."
            )
        )

        st.dataframe(
            display_comparison_table(frame),
            width="stretch",
            hide_index=True,
            column_config=TABLE_FORMATS,
        )

        st.info(
            "**What this supports.** In cross-validation a SARIMA with at most "
            "four coefficients, which sees nothing but the AQI's own history, "
            "beats a Random Forest given weather, lags, station counts and six "
            "pollutants. The forest is clearly worse than persistence, which is "
            "to say worse than doing nothing. **No model is shown to beat "
            "persistence.**"
        )

        st.subheader("City by city")
        st.dataframe(
            city_comparison_table(panel),
            width="stretch",
            hide_index=True,
            column_config=TABLE_FORMATS,
        )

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
                shown = folds.assign(
                    start=folds["start"].dt.strftime("%d %b %Y"),
                    end=folds["end"].dt.strftime("%d %b %Y"),
                ).rename(
                    columns={
                        "fold": "Fold",
                        "start": "From",
                        "end": "To",
                        "overall": "Gain, both cities",
                    }
                )
                st.dataframe(
                    shown,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        column: st.column_config.NumberColumn(format="%+.2f")
                        for column in shown.columns[3:]
                    },
                )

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

- **The holdout has been read twice.** The first month of weather was
  missing when the holdout was first read in September. It was refetched in
  December and the holdout read again, with no model change. Persistence,
  SARIMA and climatology came out identical; the Random Forest's holdout MAE
  moved from 16.75 to 17.88.
- **The intervals are still a little too narrow.** In simulations where the
  true gain is zero, a 95 percent interval made this way contains zero about
  89 percent of the time. The method used until December 2026 managed 67 to
  81 percent, and an earlier claim that SARIMA beats persistence at 18 hours
  did not survive the correction. See `docs/interval-method.md`.
- **The holdout resolves almost nothing.** Its 451 forecasts were made at 245
  different hours, about six independent blocks. At that size not even
  climatology's 29 percent deficit clears the interval. That is a limit on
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

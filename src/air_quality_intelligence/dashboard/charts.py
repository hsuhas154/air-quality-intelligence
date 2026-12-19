"""Figures for the dashboard.

Colours come from a validated categorical palette: the first three slots of
the reference set, which clear the colourblind-separation and
normal-vision floors on all pairs in both light and dark modes. Dark is a
separate set of steps chosen for the dark surface, not an automatic flip of
the light one.

Two rules shape the forms here. Identity never rests on colour alone: every
figure with more than one series carries a legend, and the dashboard prints
the same numbers as a table underneath. And there is never a second y-axis:
where two measures share a figure they share a scale, and where they cannot,
they get separate figures.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

LIGHT = {
    "surface": "#fcfcfb",
    "text": "#0b0b0b",
    "muted": "#52514e",
    "grid": "#e6e5e1",
    "series": ("#2a78d6", "#eb6834", "#1baf7a"),
    "good": "#0ca30c",
    "critical": "#d03b3b",
    "neutral": "#52514e",
}

DARK = {
    "surface": "#1a1a19",
    "text": "#ffffff",
    "muted": "#c3c2b7",
    "grid": "#33322f",
    "series": ("#3987e5", "#d95926", "#199e70"),
    "good": "#0ca30c",
    "critical": "#d03b3b",
    "neutral": "#c3c2b7",
}


# Where each CPCB AQI category begins, and the category that begins there.
AQI_CATEGORY_BOUNDARIES = (
    (50, "Satisfactory from 51"),
    (100, "Moderate from 101"),
    (200, "Poor from 201"),
    (300, "Very poor from 301"),
    (400, "Severe from 401"),
)


def theme(dark: bool) -> dict:
    return DARK if dark else LIGHT


def _base(figure: go.Figure, palette: dict, height: int = 380) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": palette["text"], "size": 13},
        hoverlabel={"font_size": 13},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
        },
    )
    figure.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=palette["grid"],
        tickfont={"color": palette["muted"]},
        title_font={"color": palette["muted"], "size": 12},
    )
    figure.update_yaxes(
        gridcolor=palette["grid"],
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont={"color": palette["muted"]},
        title_font={"color": palette["muted"], "size": 12},
    )

    return figure


def window_overlap_figure(table: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Autocorrelation against window overlap, on one shared 0 to 1 scale.

    Every series is a fraction, so they belong on the same axis. Giving them
    separate scales would let any pair of curves be made to look aligned,
    which is exactly the claim the figure is supposed to test. The cities
    take the same colours as in the history chart, and the overlap, which is
    arithmetic rather than a measurement, is neutral.
    """

    palette = theme(dark)
    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=table["horizon"],
            y=table["window_overlap"],
            name="Window overlap",
            mode="lines",
            line={"width": 2, "color": palette["neutral"], "dash": "dot"},
            hovertemplate="%{x}h ahead<br>windows share %{y:.0%}<extra></extra>",
        )
    )

    prefix = "autocorrelation_"
    columns = sorted(column for column in table.columns if column.startswith(prefix))

    for index, column in enumerate(columns):
        city = column.removeprefix(prefix)
        figure.add_trace(
            go.Scatter(
                x=table["horizon"],
                y=table[column],
                name=f"AQI autocorrelation, {city}",
                mode="lines",
                line={
                    "width": 2,
                    "color": palette["series"][index % len(palette["series"])],
                },
                hovertemplate="correlation %{y:.3f}<extra>" + city + "</extra>",
            )
        )

    figure.add_vline(
        x=24,
        line={"width": 1, "color": palette["muted"], "dash": "dash"},
        annotation_text="24h: windows share nothing",
        annotation_position="top",
        annotation_font={"color": palette["muted"], "size": 11},
    )

    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(title="Forecast horizon, hours")
    figure.update_yaxes(title="Fraction", range=[-0.05, 1.05], tickformat=".0%")

    figure = _base(figure, palette, height=420)

    # The 24h label sits above the plot, clear of the gridlines.
    figure.update_layout(margin={"l": 8, "r": 8, "t": 32, "b": 8})

    return figure


def comparison_figure(frame: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Mean gain against persistence, with its bootstrap interval.

    A dot and interval rather than bars, because the quantity is an effect
    size with uncertainty and a bar chart would draw the eye to a length
    that the interval says is not established. Model identity sits on the
    axis, so colour is free to carry the verdict, and the verdict is written
    out in the hover and in the table beneath rather than left to hue.
    """

    palette = theme(dark)
    figure = go.Figure()

    if frame.empty:
        return _base(figure, palette, height=240)

    ordered = frame.iloc[::-1].reset_index(drop=True)

    for row in ordered.itertuples():
        if not row.resolved:
            colour = palette["neutral"]
        elif row.gain > 0:
            colour = palette["good"]
        else:
            colour = palette["critical"]

        figure.add_trace(
            go.Scatter(
                x=[row.ci_low, row.ci_high],
                y=[row.model, row.model],
                mode="lines",
                line={"width": 2, "color": colour},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=[row.gain],
                y=[row.model],
                mode="markers",
                marker={
                    "size": 11,
                    "color": colour,
                    "line": {"width": 2, "color": palette["surface"]},
                },
                showlegend=False,
                customdata=[[row.mae, row.baseline_mae, row.win_rate, row.verdict]],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "gain %{x:+.3f} MAE points<br>"
                    "MAE %{customdata[0]:.3f} vs %{customdata[1]:.3f}<br>"
                    "wins %{customdata[2]:.1%} of hours<br>"
                    "%{customdata[3]}<extra></extra>"
                ),
            )
        )

    figure.add_vline(
        x=0,
        line={"width": 1, "color": palette["muted"], "dash": "dash"},
        annotation_text="persistence",
        annotation_position="top",
        annotation_font={"color": palette["muted"], "size": 11},
    )

    # Padded so that an interval ends visibly inside the plot. Flush against
    # the edge it reads as cut off, as if it went on further.
    low = min(float(frame["ci_low"].min()), 0.0)
    high = max(float(frame["ci_high"].max()), 0.0)
    padding = 0.04 * (high - low)

    figure.update_xaxes(
        title="Mean gain in MAE against persistence, AQI points",
        range=[low - padding, high + padding],
    )
    figure.update_yaxes(title=None)

    figure = _base(figure, palette, height=90 + 56 * len(ordered))

    # The "persistence" label sits above the plot area, so the top margin
    # has to leave room for it or it is clipped.
    figure.update_layout(margin={"l": 8, "r": 8, "t": 32, "b": 8})

    return figure


def fold_gain_figure(table: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Gain over persistence in each fold, one bar per city.

    Bars, because each is an amount measured from zero and no interval is
    claimed for a single fold.
    """

    palette = theme(dark)
    figure = go.Figure()
    cities = sorted(set(table.columns) - {"fold", "start", "end", "overall"})
    periods = [
        f"{row.start:%d %b} to<br>{row.end:%d %b}" for row in table.itertuples()
    ]

    for index, city in enumerate(cities):
        figure.add_trace(
            go.Bar(
                x=periods,
                y=table[city],
                name=city,
                marker={
                    "color": palette["series"][index % len(palette["series"])],
                    "cornerradius": 4,
                },
                hovertemplate="%{x}<br>gain %{y:+.2f} AQI points<extra>" + city + "</extra>",
            )
        )

    figure.add_hline(y=0, line={"width": 1, "color": palette["muted"]})
    figure.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    figure.update_xaxes(title=None, type="category")
    figure.update_yaxes(title="Gain in MAE, AQI points")

    return _base(figure, palette, height=340)


def history_figure(daily: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Daily mean AQI per city."""

    palette = theme(dark)
    figure = go.Figure()

    for index, (city, group) in enumerate(daily.groupby("city")):
        figure.add_trace(
            go.Scatter(
                x=group["day"],
                y=group["aqi"],
                name=str(city),
                mode="lines",
                connectgaps=False,
                line={
                    "width": 2,
                    "color": palette["series"][index % len(palette["series"])],
                },
                hovertemplate="%{x|%d %b}<br>AQI %{y:.0f}<extra>" + str(city) + "</extra>",
            )
        )

        # A line needs two neighbouring points, so a day with a gap on both
        # sides would draw nothing at all. Those days get a marker.
        present = group["aqi"].notna()
        isolated = group[
            present
            & ~present.shift(1, fill_value=False)
            & ~present.shift(-1, fill_value=False)
        ]

        if not isolated.empty:
            figure.add_trace(
                go.Scatter(
                    x=isolated["day"],
                    y=isolated["aqi"],
                    mode="markers",
                    marker={
                        "size": 8,
                        "color": palette["series"][index % len(palette["series"])],
                    },
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    # CPCB category boundaries, as thin reference lines with the category
    # that begins there named in the right margin, outside the plot, where
    # no data line can run through the label. Only boundaries inside the
    # plotted range are drawn, so the axis is not stretched to show empty
    # categories.
    top = float(daily["aqi"].max()) if not daily.empty else 0.0

    for boundary, category in AQI_CATEGORY_BOUNDARIES:
        if boundary > top:
            break

        figure.add_hline(
            y=boundary,
            line={"width": 1, "color": palette["muted"], "dash": "dot"},
        )
        figure.add_annotation(
            x=1,
            xref="paper",
            xanchor="left",
            xshift=8,
            y=boundary,
            yref="y",
            text=category,
            showarrow=False,
            font={"color": palette["muted"], "size": 11},
        )

    figure.update_layout(hovermode="x unified")
    figure.update_xaxes(title=None)
    figure.update_yaxes(title="Daily mean of the hourly city AQI", rangemode="tozero")

    figure = _base(figure, palette, height=380)
    figure.update_layout(margin={"l": 8, "r": 150, "t": 8, "b": 8})

    return figure

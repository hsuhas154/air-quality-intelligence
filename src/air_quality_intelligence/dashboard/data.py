"""What the dashboard shows, computed from the committed run artifacts.

The dashboard reads CSVs from `outputs/`, not the database. That is a
deliberate choice: those files are committed, so anyone who clones the
repository can run the dashboard immediately. Requiring the database would
mean requiring ninety days of ingestion first, and a dashboard nobody can
start is not a dashboard.

The numbers are not recomputed a second way, either. The model comparison
goes through `analysis.significance`, the same code the command-line
evaluation uses, so the dashboard cannot quietly disagree with the run that
produced its inputs. A dashboard with its own arithmetic is a second
implementation waiting to drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from air_quality_intelligence.analysis.significance import (
    PairedComparison,
    compare_to_baseline,
)

# The AQI is a mean over this many hours, which is what makes two nearby
# forecast windows share observations.
AVERAGING_HOURS = 24

MODEL_LABELS = {
    "sarima": "SARIMA",
    "persistence": "Persistence",
    "random_forest": "Random Forest",
    "climatology": "Climatology",
}

MODEL_ORDER = ("sarima", "persistence", "random_forest", "climatology")


@dataclass(frozen=True)
class Artifacts:
    """Whatever run output was found on disk.

    Every frame may be None. The dashboard renders what it has and says what
    is missing, rather than failing on a clone that has not been run yet.
    """

    features: pd.DataFrame | None = None
    forecast_results: pd.DataFrame | None = None
    forecast_predictions: pd.DataFrame | None = None
    holdout_results: pd.DataFrame | None = None
    holdout_predictions: pd.DataFrame | None = None

    @property
    def missing(self) -> list[str]:
        return [
            name
            for name, frame in (
                ("features", self.features),
                ("forecast_results", self.forecast_results),
                ("forecast_predictions", self.forecast_predictions),
                ("holdout_results", self.holdout_results),
                ("holdout_predictions", self.holdout_predictions),
            )
            if frame is None or frame.empty
        ]


def _read(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None

    try:
        return pd.read_csv(path, parse_dates=parse_dates or [])
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def load_artifacts(directory: str | Path = "outputs") -> Artifacts:
    """Load the run outputs, tolerating any of them being absent."""

    root = Path(directory)

    return Artifacts(
        features=_read(root / "feature_table.csv", ["hour"]),
        forecast_results=_read(root / "horizon_forecast_results.csv"),
        forecast_predictions=_read(
            root / "horizon_forecast_predictions.csv", ["hour"]
        ),
        holdout_results=_read(root / "horizon_holdout_results.csv"),
        holdout_predictions=_read(
            root / "horizon_holdout_predictions.csv", ["hour"]
        ),
    )


def hourly_aqi_series(features: pd.DataFrame, city: str) -> pd.Series:
    """One city's hourly AQI on a regular index, gaps left as NaN.

    Reindexing matters for the same reason it matters in the SARIMA module:
    a correlation at lag h is only a correlation at lag h if the spacing is
    real. Dropping missing hours would close the gaps and quietly compare
    observations that are not h hours apart.
    """

    column = "hourly_aqi" if "hourly_aqi" in features.columns else "aqi"

    city_rows = features.loc[features["city"] == city, ["hour", column]].dropna(
        subset=["hour"]
    )

    if city_rows.empty:
        return pd.Series(dtype="float64")

    series = (
        city_rows.drop_duplicates(subset=["hour"], keep="last")
        .set_index("hour")[column]
        .sort_index()
        .astype("float64")
    )

    full = pd.date_range(
        series.index.min(), series.index.max(), freq="h", tz=series.index.tz
    )

    return series.reindex(full)


def window_overlap_table(
    features: pd.DataFrame,
    horizons: range | list[int] | None = None,
) -> pd.DataFrame:
    """Autocorrelation of the AQI against how much its windows overlap.

    This is the project's central finding in one table. The AQI at hour t is
    a mean over the previous 24 hours, so the AQI at t and the AQI at t+h
    are computed from windows that share (24-h)/24 of their observations.
    A forecast at h=1 is therefore predicting a number that is already 96
    percent determined by what has been measured, and any model will look
    excellent doing it.

    Overlap is not the whole story, and the table shows where it stops. At
    h=24 the windows share nothing, yet within each city the AQI is still
    autocorrelated: 0.76 in Bengaluru and 0.70 in Delhi on the 91-day data.
    That is why persistence is a serious baseline at 24 hours.

    Each city has its own column and there is no pooled one. Until December
    2026 the two were pooled, which gave 0.79, higher than either city.
    Delhi's AQI sits well above Bengaluru's, and mixing two levels makes any
    pair of hours look related just by coming from the same city.
    """

    horizons = list(horizons) if horizons is not None else list(range(1, 49))
    cities = sorted(features["city"].dropna().unique())
    series_by_city = {city: hourly_aqi_series(features, city) for city in cities}

    rows = []

    for horizon in horizons:
        paired = 0
        row: dict[str, object] = {
            "horizon": horizon,
            "window_overlap": max(0.0, (AVERAGING_HOURS - horizon) / AVERAGING_HOURS),
        }

        for city, series in series_by_city.items():
            if series.empty:
                row[f"autocorrelation_{city}"] = np.nan
                continue

            later = series.shift(-horizon, freq="h").reindex(series.index)
            pair = pd.DataFrame({"now": series, "later": later}).dropna()

            if len(pair) < 3:
                row[f"autocorrelation_{city}"] = np.nan
                continue

            row[f"autocorrelation_{city}"] = float(
                pair["now"].corr(pair["later"])
            )
            paired += len(pair)

        row["n"] = paired
        rows.append(row)

    return pd.DataFrame(rows)


def comparisons(
    predictions: pd.DataFrame,
    target: str,
    baseline: str = "persistence",
) -> list[PairedComparison]:
    """Every model in the frame, paired against the baseline.

    Uses analysis.significance, so these are the same numbers the
    command-line run prints rather than a second calculation of them.
    """

    if predictions is None or predictions.empty or target not in predictions:
        return []

    if baseline not in predictions.columns:
        return []

    horizon = int(target.removeprefix("target_aqi_").removesuffix("h"))
    results = []

    for name in MODEL_ORDER:
        if name == baseline or name not in predictions.columns:
            continue

        comparison = compare_to_baseline(
            predictions[target].to_numpy(),
            predictions[name].to_numpy(),
            predictions[baseline].to_numpy(),
            hours=predictions["hour"],
            horizon=horizon,
            model_name=name,
            baseline_name=baseline,
        )

        if comparison is not None:
            results.append(comparison)

    return results


def comparison_frame(results: list[PairedComparison]) -> pd.DataFrame:
    """The comparisons as a table, for display and for the table view."""

    if not results:
        return pd.DataFrame(
            columns=[
                "model",
                "n",
                "mae",
                "baseline_mae",
                "gain",
                "ci_low",
                "ci_high",
                "win_rate",
                "verdict",
                "resolved",
            ]
        )

    return pd.DataFrame(
        [
            {
                "model": MODEL_LABELS.get(r.model, r.model),
                "n": r.n,
                "mae": r.model_mae,
                "baseline_mae": r.baseline_mae,
                "gain": r.mae_difference,
                "ci_low": r.ci_low,
                "ci_high": r.ci_high,
                "win_rate": r.win_rate,
                "verdict": r.verdict,
                "resolved": r.significant,
            }
            for r in results
        ]
    )


def daily_city_aqi(features: pd.DataFrame) -> pd.DataFrame:
    """Daily mean AQI per city, for the history chart, missing days kept."""

    column = "hourly_aqi" if "hourly_aqi" in features.columns else "aqi"
    usable = features[["city", "hour", column]].dropna()

    if usable.empty:
        return pd.DataFrame(columns=["city", "day", "aqi"])

    daily = (
        usable.assign(day=usable["hour"].dt.floor("D"))
        .groupby(["city", "day"], as_index=False)[column]
        .mean()
        .rename(columns={column: "aqi"})
    )

    # A day with no AQI has no row, and a line drawn through the rows that
    # exist joins straight across the gap, which hides it. Each city gets a
    # row for every day in its span, empty where there was no AQI, so the
    # chart breaks where the data does.
    full = []

    for city, group in daily.groupby("city"):
        days = pd.date_range(group["day"].min(), group["day"].max(), freq="D")
        full.append(
            group.set_index("day")
            .reindex(days)
            .rename_axis("day")
            .reset_index()
            .assign(city=city)
        )

    return (
        pd.concat(full, ignore_index=True)[["city", "day", "aqi"]]
        .sort_values(["city", "day"])
        .reset_index(drop=True)
    )


def coverage_summary(features: pd.DataFrame) -> pd.DataFrame:
    """What the data actually covers, per city, gaps included.

    The gap columns are the point. A coverage figure that reports only what
    is present invites the reader to assume the rest.
    """

    column = "hourly_aqi" if "hourly_aqi" in features.columns else "aqi"
    rows = []

    for city, group in features.groupby("city"):
        series = hourly_aqi_series(features, str(city))
        observed = int(group[column].notna().sum())
        span_hours = int(len(series))

        rows.append(
            {
                "city": city,
                "feature_rows": int(len(group)),
                "hours_with_aqi": observed,
                "hours_in_span": span_hours,
                "coverage": observed / span_hours if span_hours else np.nan,
                "first_hour": group["hour"].min(),
                "last_hour": group["hour"].max(),
                "days_with_aqi": int(
                    group.loc[group[column].notna(), "hour"].dt.floor("D").nunique()
                ),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# What the page shows, shaped for display
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Panel:
    """One evaluation: its scored rows and what they were scored against."""

    title: str
    rows: pd.DataFrame
    target: str

    @property
    def hours(self) -> int:
        """Distinct hours scored. Cities share hours, so this is below n."""

        return int(self.rows["hour"].nunique())


def result_panels(artifacts: Artifacts) -> list[Panel]:
    """Each evaluation, in the order the page offers them.

    Cross-validation comes first because it carries the most observations;
    the holdout last, because it has been read three times and resolves least.
    """

    panels: list[Panel] = []
    predictions = artifacts.forecast_predictions

    if predictions is not None and not predictions.empty:
        for horizon in sorted(predictions["horizon"].dropna().unique()):
            rows = predictions[predictions["horizon"] == horizon]
            panels.append(
                Panel(
                    f"Cross-validation, {int(horizon)}h", rows, f"target_aqi_{int(horizon)}h"
                )
            )

    holdout = artifacts.holdout_predictions

    if holdout is not None and not holdout.empty:
        panels.append(Panel("Holdout, 24h", holdout, "target_aqi_24h"))

    return [panel for panel in panels if comparisons(panel.rows, panel.target)]


def city_comparison_table(panel: Panel) -> pd.DataFrame:
    """Every model within each city, for the claim an average cannot make."""

    parts = []

    for city, rows in panel.rows.groupby("city"):
        table = display_comparison_table(comparison_frame(comparisons(rows, panel.target)))
        table.insert(0, "City", city)
        parts.append(table)

    return pd.concat(parts, ignore_index=True)


@dataclass(frozen=True)
class Answer:
    """The replication's primary question, answered by its own rule."""

    word: str
    detail: str
    reach: str


def _where_it_holds(panel: Panel, model: str = "sarima") -> str:
    """Which cities carry the gain, and what is left without them.

    The claim rule in docs/interval-method.md: where the overall interval
    excludes zero but a city's does not, the claim names the city it holds in.
    """

    def gain(rows: pd.DataFrame) -> PairedComparison | None:
        return next((r for r in comparisons(rows, panel.target) if r.model == model), None)

    by_city = {str(city): gain(rows) for city, rows in panel.rows.groupby("city")}
    holds = [city for city, result in by_city.items() if result and result.ci_low > 0]

    if len(holds) == len(by_city):
        return "It holds in every city on its own."

    if not holds:
        return "It does not hold in any single city on its own."

    rest = gain(panel.rows[~panel.rows["city"].isin(holds)])

    return (
        f"On its own it holds only in {' and '.join(holds)}. The other "
        f"{len(by_city) - len(holds)} together average {rest.mae_difference:+.2f} "
        f"[{rest.ci_low:+.2f}, {rest.ci_high:+.2f}]."
    )


def primary_answer(artifacts: Artifacts) -> Answer | None:
    """Does SARIMA beat persistence at 18 hours in the unseen cities?

    The rule was fixed in docs/replication.md before any forecast for them
    existed: yes only if the whole interval is above zero, no only if it is
    below, otherwise not resolved. None until the evaluation has been run.
    """

    panel = next(
        (p for p in result_panels(artifacts) if p.title == "Cross-validation, 18h"), None
    )

    if panel is None:
        return None

    result = next((r for r in comparisons(panel.rows, panel.target) if r.model == "sarima"), None)

    if result is None:
        return None

    if result.ci_low > 0:
        word = "Yes"
    elif result.ci_high < 0:
        word = "No"
    else:
        word = "Not resolved"

    return Answer(
        word=word,
        detail=f"SARIMA's mean gain is {result.mae_difference:+.2f} AQI points, 95% interval "
        f"[{result.ci_low:+.2f}, {result.ci_high:+.2f}], from {result.effective_blocks} blocks.",
        reach=_where_it_holds(panel),
    )


def fold_gains(panel: Panel, model: str = "sarima") -> pd.DataFrame:
    """The model's mean gain over persistence in each fold and city.

    An average over the record can come from a few days. Empty for the
    holdout, which has no folds.
    """

    rows = panel.rows

    if "fold" not in rows.columns or model not in rows.columns:
        return pd.DataFrame()

    gain = (rows[panel.target] - rows["persistence"]).abs() - (
        rows[panel.target] - rows[model]
    ).abs()
    scored = rows.assign(gain=gain)
    table = scored.groupby("fold").agg(
        start=("hour", "min"), end=("hour", "max"), overall=("gain", "mean")
    )

    return table.join(scored.pivot_table(index="fold", columns="city", values="gain")).reset_index()


@dataclass(frozen=True)
class Headline:
    """One headline figure: a label, the value, and what it supports."""

    label: str
    value: str
    detail: str


def plain_verdict(verdict: str, baseline: str = "persistence") -> str:
    """The verdict with the baseline named, for a reader who sees one line.

    PairedComparison.verdict says "better than the baseline" and plain
    "worse"; on a page that shows them away from their table, both should
    say what they are measured against. "not resolved" keeps its block count.
    """

    name = MODEL_LABELS.get(baseline, baseline) if baseline != "persistence" else baseline

    if verdict == "worse":
        return f"worse than {name}"

    return verdict.replace("the baseline", name)


def _gain_headline(panel: Panel, model: str, baseline: str) -> Headline | None:
    if baseline not in panel.rows or model not in panel.rows:
        return None

    horizon = panel.title.split()[-1]
    result = next(
        (r for r in comparisons(panel.rows, panel.target, baseline) if r.model == model), None
    )

    if result is None:
        return None

    against = "persistence" if baseline == "persistence" else MODEL_LABELS[baseline]

    return Headline(
        label=f"{MODEL_LABELS[model]} against {against}, {horizon}",
        value=f"{result.mae_difference:+.2f} AQI points",
        detail=f"95% interval [{result.ci_low:+.2f}, {result.ci_high:+.2f}]: "
        f"{plain_verdict(result.verdict, baseline)}",
    )


def headline_figures(artifacts: Artifacts) -> list[Headline]:
    """The numbers the page leads with, computed rather than typed in.

    Every value comes from the committed outputs through the same code as the
    tables, so a rerun that moves a number moves it here too.
    """

    panels = {panel.title: panel for panel in result_panels(artifacts)}
    wanted = (
        ("Cross-validation, 18h", "sarima", "persistence"),
        ("Cross-validation, 24h", "sarima", "persistence"),
        ("Cross-validation, 24h", "sarima", "random_forest"),
        ("Cross-validation, 24h", "random_forest", "persistence"),
    )
    headlines = [
        _gain_headline(panels[title], model, baseline)
        for title, model, baseline in wanted
        if title in panels
    ]

    return [headline for headline in headlines if headline is not None]


def display_comparison_table(frame: pd.DataFrame) -> pd.DataFrame:
    """A comparison table as a reader needs it.

    The persistence MAE and n are the same on every row, so they go in the
    caption rather than repeating down a column. Win rate is converted to a
    percentage here, once, rather than by a column format.
    """

    if frame.empty:
        return pd.DataFrame(columns=["Model", "MAE", "Gain", "95% interval", "Win rate", "Verdict"])

    return pd.DataFrame(
        {
            "Model": frame["model"],
            "MAE": frame["mae"],
            "Gain": frame["gain"],
            "95% interval": [
                f"[{low:+.2f}, {high:+.2f}]"
                for low, high in zip(frame["ci_low"], frame["ci_high"], strict=True)
            ],
            "Win rate": frame["win_rate"] * 100,
            "Verdict": [plain_verdict(verdict) for verdict in frame["verdict"]],
        }
    ).reset_index(drop=True)


def display_coverage_table(summary: pd.DataFrame) -> pd.DataFrame:
    """The coverage summary with percentages and plain timestamps."""

    if summary.empty:
        return pd.DataFrame()

    def stamp(value: object) -> str:
        return pd.Timestamp(value).strftime("%d %b %Y, %H:%M UTC")

    return pd.DataFrame(
        {
            "City": summary["city"],
            "Hours with an AQI": summary["hours_with_aqi"],
            "Hours in span": summary["hours_in_span"],
            "Coverage": summary["coverage"] * 100,
            "Days with an AQI": summary["days_with_aqi"],
            "First hour": [stamp(value) for value in summary["first_hour"]],
            "Last hour": [stamp(value) for value in summary["last_hour"]],
        }
    )


# The page waits this long for the live record before it opens without it.
LIVE_TIMEOUT_SECONDS = 10


def _read_live(address: str) -> pd.DataFrame:
    if not address.startswith(("http://", "https://")):
        return pd.read_csv(address)

    # pandas would fetch an address itself, but with no time limit, so a
    # server that never answers would hold the whole page.
    response = httpx.get(address, timeout=LIVE_TIMEOUT_SECONDS, follow_redirects=True)
    response.raise_for_status()

    return pd.read_csv(StringIO(response.text))


def load_live(source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The live forecasts and outcomes, empty when there are none to read.

    source is a directory or an address. The page has to open without a
    network and before the first forecast, so a record that cannot be read is
    simply absent.
    """

    frames = []

    for name in ("forecasts.csv", "outcomes.csv"):
        try:
            frames.append(_read_live(f"{source.rstrip('/')}/{name}"))
        except (OSError, ValueError, httpx.HTTPError):
            frames.append(pd.DataFrame())

    return frames[0], frames[1]

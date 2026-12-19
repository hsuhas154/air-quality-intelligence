"""The dashboard's data layer.

The Streamlit page is a thin shell: it loads artifacts, calls these
functions, and draws. Everything that could be wrong in a way a reader would
not notice lives here, so this is where the tests are.
"""

import numpy as np
import pandas as pd
import pytest

from air_quality_intelligence.dashboard.data import (
    AVERAGING_HOURS,
    comparison_frame,
    comparisons,
    coverage_summary,
    daily_city_aqi,
    hourly_aqi_series,
    load_artifacts,
    window_overlap_table,
)

START = pd.Timestamp("2026-07-01T00:00:00Z")


def features(hours=480, cities=("Delhi", "Bengaluru"), gap=None):
    rows = []

    for offset, city in enumerate(cities):
        index = pd.date_range(START, periods=hours, freq="h", tz="UTC")
        base = 100.0 + offset * 30

        for i, ts in enumerate(index):
            aqi = base + 30.0 * np.sin(i / 36.0)

            if gap and gap[0] <= i < gap[1]:
                aqi = np.nan

            rows.append({"city": city, "hour": ts, "hourly_aqi": aqi})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_a_directory_with_no_artifacts_loads_and_reports_what_is_missing(tmp_path):
    """A fresh clone that has not been run should show an explanation, not a
    traceback."""
    loaded = load_artifacts(tmp_path)

    assert loaded.features is None
    assert set(loaded.missing) == {
        "features",
        "forecast_results",
        "forecast_predictions",
        "holdout_results",
        "holdout_predictions",
    }


def test_an_unreadable_artifact_is_treated_as_absent(tmp_path):
    (tmp_path / "feature_table.csv").write_bytes(b"\x00\x01\x02 not a csv")

    assert "features" in load_artifacts(tmp_path).missing


def test_present_artifacts_are_loaded_with_parsed_timestamps(tmp_path):
    features(hours=48).to_csv(tmp_path / "feature_table.csv", index=False)

    loaded = load_artifacts(tmp_path)

    assert loaded.features is not None
    assert pd.api.types.is_datetime64_any_dtype(loaded.features["hour"])
    assert "features" not in loaded.missing


# ---------------------------------------------------------------------------
# The series, and the gaps in it
# ---------------------------------------------------------------------------


def test_missing_hours_stay_missing_rather_than_closing_up():
    """A correlation at lag h is only a correlation at lag h if the spacing
    is real. Dropping absent hours would compare observations that are not h
    apart and report the result as an autocorrelation."""
    frame = features(hours=200, cities=("Delhi",), gap=(50, 80))

    series = hourly_aqi_series(frame, "Delhi")

    assert len(series) == 200
    assert series.isna().sum() == 30


def test_an_unknown_city_gives_an_empty_series():
    assert hourly_aqi_series(features(hours=24), "Mumbai").empty


# ---------------------------------------------------------------------------
# The window-overlap finding
# ---------------------------------------------------------------------------


def test_window_overlap_is_the_share_of_hours_two_windows_have_in_common():
    table = window_overlap_table(features(), [1, 6, 12, 18, 24, 36])
    overlap = dict(zip(table["horizon"], table["window_overlap"], strict=True))

    assert overlap[1] == pytest.approx(23 / 24)
    assert overlap[6] == pytest.approx(0.75)
    assert overlap[12] == pytest.approx(0.5)
    assert overlap[24] == 0.0
    assert overlap[36] == 0.0, "past the averaging window there is nothing to share"


def test_the_averaging_window_matches_the_aqi_definition():
    assert AVERAGING_HOURS == 24


def test_autocorrelation_is_measured_at_the_true_time_offset():
    """A positional shift would step over gaps and mislabel the lag.

    A pure sine sampled hourly correlates with itself at exactly one period,
    so a correct lag-h correlation returns 1.0 there and a shifted one does
    not.
    """
    period = 48
    index = pd.date_range(START, periods=600, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "city": "Delhi",
            "hour": index,
            "hourly_aqi": 100 + 20 * np.sin(2 * np.pi * np.arange(600) / period),
        }
    ).drop(index=range(100, 160))  # a gap a positional shift would close

    table = window_overlap_table(frame, [period])

    assert table["autocorrelation_Delhi"].iloc[0] == pytest.approx(1.0, abs=1e-6)


def test_autocorrelation_falls_away_as_the_horizon_grows():
    table = window_overlap_table(features(), [1, 12, 24, 48])
    values = table["autocorrelation_Delhi"].to_numpy()

    assert np.all(np.diff(values) <= 1e-9)


def test_cities_are_never_pooled_into_one_correlation():
    """Two unrelated series at different levels look correlated when pooled.

    Each city here is pure noise, so nothing at one hour says anything about
    the next day. Pooled, the gap between the cities alone gives a correlation
    near 0.9, which is how 0.79 came to be quoted when neither city was above
    0.76.
    """
    noise = np.random.default_rng(0)
    frame = features(hours=600)
    level = frame["city"].map({"Delhi": 200.0, "Bengaluru": 100.0})
    frame["hourly_aqi"] = level + noise.normal(0, 15, len(frame))
    row = window_overlap_table(frame, [24]).iloc[0]

    assert "autocorrelation" not in row.index
    assert abs(row["autocorrelation_Delhi"]) < 0.15
    assert abs(row["autocorrelation_Bengaluru"]) < 0.15
    assert row["n"] == 2 * (600 - 24)


def test_a_city_too_short_to_correlate_is_nan_not_an_error():
    frame = features(hours=2, cities=("Delhi",))

    table = window_overlap_table(frame, [24])

    assert np.isnan(table["autocorrelation_Delhi"].iloc[0])


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------


def predictions(n=480):
    index = pd.date_range(START, periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    truth = 100 + rng.normal(0, 20, n)

    return pd.DataFrame(
        {
            "city": "Delhi",
            "hour": index,
            "target_aqi_24h": truth,
            "persistence": truth + rng.normal(0, 10, n),
            "sarima": truth + rng.normal(0, 4, n),
            "random_forest": truth + rng.normal(0, 16, n),
        }
    )


def test_every_model_present_is_compared_against_persistence():
    results = comparisons(predictions(), "target_aqi_24h")

    assert {r.model for r in results} == {"sarima", "random_forest"}
    assert all(r.baseline == "persistence" for r in results)


def test_models_appear_in_a_fixed_order():
    frame = comparison_frame(comparisons(predictions(), "target_aqi_24h"))

    assert list(frame["model"]) == ["SARIMA", "Random Forest"]


def test_a_missing_baseline_yields_nothing_rather_than_a_wrong_baseline():
    frame = predictions().drop(columns=["persistence"])

    assert comparisons(frame, "target_aqi_24h") == []


def test_a_missing_target_yields_nothing():
    assert comparisons(predictions(), "target_aqi_18h") == []


def test_an_empty_frame_yields_nothing():
    assert comparisons(pd.DataFrame(), "target_aqi_24h") == []


def test_the_comparison_frame_carries_the_interval_and_the_verdict():
    frame = comparison_frame(comparisons(predictions(), "target_aqi_24h"))

    for column in ("gain", "ci_low", "ci_high", "win_rate", "verdict", "resolved"):
        assert column in frame.columns

    assert (frame["ci_low"] <= frame["gain"]).all()
    assert (frame["gain"] <= frame["ci_high"]).all()


def test_an_empty_comparison_still_gives_a_shaped_frame():
    """The page renders the table before it knows whether there is one."""
    frame = comparison_frame([])

    assert frame.empty
    assert "verdict" in frame.columns


# ---------------------------------------------------------------------------
# Coverage and history
# ---------------------------------------------------------------------------


def test_coverage_counts_the_gap_rather_than_reporting_only_what_is_present():
    frame = features(hours=240, cities=("Delhi",), gap=(60, 120))

    summary = coverage_summary(frame).iloc[0]

    assert summary["hours_in_span"] == 240
    assert summary["hours_with_aqi"] == 180
    assert summary["coverage"] == pytest.approx(0.75)


def test_daily_history_averages_each_city_by_day():
    frame = features(hours=48, cities=("Delhi",))

    daily = daily_city_aqi(frame)

    assert len(daily) == 2
    assert set(daily.columns) == {"city", "day", "aqi"}


def test_daily_history_survives_a_frame_with_no_usable_aqi():
    frame = features(hours=24, cities=("Delhi",))
    frame["hourly_aqi"] = np.nan

    assert daily_city_aqi(frame).empty


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

from air_quality_intelligence.dashboard.data import (  # noqa: E402
    Artifacts,
    city_comparison_table,
    display_comparison_table,
    display_coverage_table,
    fold_gains,
    headline_figures,
    plain_verdict,
    primary_answer,
    result_panels,
)


def artifacts_with_results():
    rows = predictions().assign(horizon=24, fold=1)
    return Artifacts(
        features=features(), forecast_predictions=rows, holdout_predictions=predictions()
    )


def test_panels_come_in_a_fixed_order_with_the_holdout_last():
    titles = [panel.title for panel in result_panels(artifacts_with_results())]
    assert titles == ["Cross-validation, 24h", "Holdout, 24h"]


def test_headline_figures_are_computed_from_the_outputs():
    """The tiles must move when a rerun moves a number, so nothing is typed in."""
    artifacts = artifacts_with_results()
    headlines = {h.label: h for h in headline_figures(artifacts)}
    panel = result_panels(artifacts)[0]
    frame = comparison_frame(comparisons(panel.rows, panel.target))
    sarima = frame[frame["model"] == "SARIMA"].iloc[0]

    assert headlines["SARIMA against persistence, 24h"].value == f"{sarima['gain']:+.2f} AQI points"
    assert f"{sarima['ci_low']:+.2f}" in headlines["SARIMA against persistence, 24h"].detail


def test_headlines_skip_what_the_outputs_do_not_have():
    assert headline_figures(Artifacts()) == []


def test_verdicts_name_the_baseline():
    assert plain_verdict("worse") == "worse than persistence"
    assert plain_verdict("better than the baseline") == "better than persistence"
    assert plain_verdict("not resolved, 19 blocks") == "not resolved, 19 blocks"
    assert (
        plain_verdict("better than the baseline", "random_forest") == "better than Random Forest"
    )


def test_the_display_table_shows_win_rate_as_a_percentage_and_the_interval_as_text():
    frame = comparison_frame(comparisons(predictions(), "target_aqi_24h"))
    table = display_comparison_table(frame)

    assert list(table.columns) == ["Model", "MAE", "Gain", "95% interval", "Win rate", "Verdict"]
    assert table["Win rate"].tolist() == pytest.approx((frame["win_rate"] * 100).tolist())
    assert table["95% interval"].iloc[0].startswith("[")
    assert not any(v == "worse" for v in table["Verdict"])


def test_the_coverage_table_shows_percentages_and_plain_timestamps():
    frame = features(hours=240, cities=("Delhi",), gap=(60, 120))
    table = display_coverage_table(coverage_summary(frame))
    assert table["Coverage"].iloc[0] == pytest.approx(75.0)
    assert table["First hour"].iloc[0] == "01 Jul 2026, 00:00 UTC"


def test_days_without_an_aqi_stay_in_the_history_as_gaps():
    """A line joined across missing days hides the gap it is meant to show."""
    frame = features(hours=24 * 6, cities=("Delhi",), gap=(48, 96))
    daily = daily_city_aqi(frame)

    assert len(daily) == 6
    assert daily["aqi"].isna().sum() == 2


def two_city_panel():
    """Delhi gains 10 in one fold and nothing elsewhere; Bengaluru never gains."""
    rows = []
    for city in ("Bengaluru", "Delhi"):
        for fold in (1, 2):
            start = START + pd.Timedelta(days=10 * fold)
            for hour in pd.date_range(start, periods=96, freq="h"):
                error = 10.0 if city == "Delhi" and fold == 1 else 0.0
                rows.append((city, hour, fold, 24, 100.0, 100.0 + 20.0, 100.0 + 20.0 - error))
    columns = ["city", "hour", "fold", "horizon", "target_aqi_24h", "persistence", "sarima"]
    frame = pd.DataFrame(rows, columns=columns)
    return result_panels(Artifacts(forecast_predictions=frame))[0]


def test_a_gain_that_belongs_to_one_city_and_one_fold_is_visible():
    """An average hides both. SARIMA's 18-hour gain was mostly one storm."""
    panel = two_city_panel()
    folds = fold_gains(panel).set_index("fold")

    assert folds.loc[1, "Delhi"] == pytest.approx(10.0)
    assert folds.loc[2, "Delhi"] == pytest.approx(0.0)
    assert folds["Bengaluru"].tolist() == pytest.approx([0.0, 0.0])
    assert folds.loc[1, "overall"] == pytest.approx(5.0)

    cities = city_comparison_table(panel).set_index("City")["Gain"]
    assert cities["Delhi"] == pytest.approx(5.0)
    assert cities["Bengaluru"] == pytest.approx(0.0)


def test_hours_counts_each_hour_once_however_many_cities_share_it():
    panel = two_city_panel()
    assert len(panel.rows) == 2 * panel.hours


def test_the_holdout_has_no_folds_to_show():
    panel = result_panels(Artifacts(holdout_predictions=predictions()))[0]
    assert fold_gains(panel).empty


@pytest.mark.parametrize("gain, word", [(8.0, "Yes"), (-8.0, "No"), (0.0, "Not resolved")])
def test_the_primary_question_is_answered_by_the_rule_written_first(gain, word):
    """Yes and no each need the whole interval on one side of zero."""
    noise = np.random.default_rng(1)
    hours = pd.date_range(START, periods=600, freq="h")
    frame = pd.DataFrame(
        {
            "city": "Mumbai",
            "hour": hours,
            "fold": 1,
            "horizon": 18,
            "target_aqi_18h": 100.0,
            "persistence": 120.0,
            "sarima": 120.0 - gain + noise.normal(0, 1, 600) * (4 if gain == 0 else 1),
        }
    )
    assert primary_answer(Artifacts(forecast_predictions=frame)).word == word


def test_there_is_no_answer_before_the_evaluation_is_run():
    assert primary_answer(Artifacts()) is None


def test_the_answer_names_the_city_it_rests_on():
    """An overall yes carried by one city must not speak for the others."""
    noise = np.random.default_rng(2)
    hours = pd.date_range(START, periods=600, freq="h")

    def city(name, gain):
        # Centred, so that a city given no gain has exactly none.
        wobble = noise.normal(0, 2, 600)
        wobble -= wobble.mean()
        return pd.DataFrame(
            {
                "city": name, "hour": hours, "fold": 1, "horizon": 18,
                "target_aqi_18h": 100.0, "persistence": 120.0,
                "sarima": 120.0 - gain + wobble,
            }
        )

    def reach(*cities):
        frame = pd.concat(cities, ignore_index=True)
        return primary_answer(Artifacts(forecast_predictions=frame)).reach

    one = reach(city("Kolkata", 6.0), city("Mumbai", 0.0), city("Pune", 0.0))
    assert "only in Kolkata" in one and "The other 2 together" in one
    assert "every city" in reach(city("Kolkata", 6.0), city("Mumbai", 6.0))
    assert "not hold in any" in reach(city("Kolkata", 0.0), city("Mumbai", 0.0))

"""The paired comparison, and the dependence it is built to respect."""

import numpy as np
import pandas as pd
import pytest

from air_quality_intelligence.analysis.significance import (
    clock_block_interval,
    compare_to_baseline,
    comparison_report,
    format_comparison,
)


def hourly(count):
    return pd.date_range("2026-07-01", periods=count, freq="h", tz="UTC")


def interval(differences, block_hours=24, hours=None, **kwargs):
    """The interval alone, on consecutive hours unless told otherwise."""
    hours = hourly(len(differences)) if hours is None else hours
    return clock_block_interval(differences, hours, block_hours=block_hours, **kwargs)[:2]


def compare(actual, model, baseline, model_name, hours=None, horizon=0):
    """One city on consecutive hours. Horizon 0 makes a block 24 hours."""
    hours = hourly(len(actual)) if hours is None else hours
    return compare_to_baseline(
        actual, model, baseline, hours=hours, horizon=horizon, model_name=model_name
    )


def rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# The bootstrap
# ---------------------------------------------------------------------------


def test_a_clear_gain_gives_an_interval_above_zero():
    differences = np.full(500, 2.0) + rng().normal(0, 0.1, 500)

    low, high = interval(differences)

    assert low > 0
    assert low < 2.0 < high


def test_no_gain_gives_an_interval_spanning_zero():
    differences = rng().normal(0, 1.0, 500)

    low, high = interval(differences)

    assert low < 0 < high


def test_a_loss_gives_an_interval_below_zero():
    differences = np.full(500, -3.0) + rng().normal(0, 0.1, 500)

    _, high = interval(differences)

    assert high < 0


def test_block_resampling_is_wider_than_treating_hours_as_independent():
    """The reason blocks are used at all.

    A strongly autocorrelated series carries less information than its length
    suggests. Resampling single observations pretends otherwise and returns
    an interval narrower than the data earns.
    """
    noise = rng(1).normal(0, 1.0, 2000)
    autocorrelated = np.convolve(noise, np.ones(48) / 48, mode="same")

    blocked = interval(autocorrelated, block_hours=48)
    independent = interval(autocorrelated, block_hours=1)

    assert (blocked[1] - blocked[0]) > (independent[1] - independent[0])


def test_the_interval_is_deterministic_for_a_given_seed():
    differences = rng(2).normal(0.5, 1.0, 400)

    assert interval(differences, seed=7) == interval(
        differences, seed=7
    )


def test_non_finite_differences_are_dropped():
    differences = np.array([1.0, np.nan, 1.0, np.inf, 1.0] * 50)

    low, high = interval(differences)

    assert low == pytest.approx(1.0)
    assert high == pytest.approx(1.0)


def test_too_little_data_gives_no_interval_rather_than_a_confident_one():
    """One block has no spread to measure. A number there would be invented."""
    assert clock_block_interval(np.array([]), hourly(0), block_hours=24)[2] == 0
    assert np.isnan(interval(np.array([]))[0])
    assert np.isnan(interval(np.array([3.0]))[0])
    assert np.isnan(interval(np.full(10, 1.0), block_hours=1000)[0])

    result = compare(np.zeros(10), np.zeros(10), np.ones(10), model_name="tiny")
    assert not result.significant
    assert result.verdict.startswith("not resolved")


def test_a_second_city_at_the_same_hours_adds_no_blocks():
    """Two cities reporting one weather system are one event, not two.

    The published method counted rows, so copying a city halved the evidence
    needed. Here the copy changes nothing.
    """
    noise = rng(1).normal(0.3, 1.0, 600)
    one = clock_block_interval(noise, hourly(600), block_hours=42)
    both = clock_block_interval(
        np.concatenate([noise, noise]), hourly(600).append(hourly(600)), block_hours=42
    )

    assert both == pytest.approx(one)


def test_blocks_follow_the_clock_and_not_the_order_of_rows():
    noise = np.convolve(rng(3).normal(0, 1, 600), np.ones(24) / 24, mode="same")
    order = rng(4).permutation(600)

    assert interval(noise[order], hours=hourly(600)[order]) == pytest.approx(interval(noise))


def test_each_difference_needs_its_hour():
    with pytest.raises(ValueError, match="hour"):
        clock_block_interval(np.ones(10), hourly(9), block_hours=24)


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def test_a_better_model_is_reported_as_better():
    actual = rng(3).normal(100, 20, 600)
    baseline = actual + rng(4).normal(0, 10, 600)
    model = actual + rng(5).normal(0, 3, 600)

    result = compare(actual, model, baseline, model_name="sarima")

    assert result.mae_difference > 0
    assert result.significant
    assert result.verdict == "better than the baseline"
    assert result.win_rate > 0.5


def test_an_identical_model_is_not_resolved_rather_than_declared_equal():
    actual = rng(6).normal(100, 20, 600)
    baseline = actual + rng(7).normal(0, 8, 600)

    result = compare(actual, baseline.copy(), baseline, model_name="copy")

    assert result.mae_difference == pytest.approx(0.0)
    assert not result.significant
    assert result.verdict.startswith("not resolved")


def test_a_real_gap_can_go_unresolved_when_blocks_are_few():
    """Failing to reject is not evidence of equivalence.

    Four 24-hour blocks whose gains alternate in sign: the model is worse on
    average, but no four blocks can establish it. This is the holdout's
    situation: its 451 rows are about six blocks, and at that size even
    climatology's 31 percent deficit does not clear the interval. Reporting
    that as "indistinguishable from persistence" would be a false claim
    about climatology rather than a true one about the test.
    """
    gains = np.repeat([20.0, -25.0, 18.0, -23.0], 24)
    baseline_error = np.full(96, 30.0)
    model_error = baseline_error - gains

    result = compare(
        np.zeros(96), model_error, baseline_error, model_name="weak"
    )

    assert result.model_mae > result.baseline_mae
    assert not result.significant
    assert result.effective_blocks == 4
    assert result.verdict == "not resolved, 4 blocks"


def test_the_effective_block_count_is_reported():
    actual = rng(23).normal(100, 20, 451)
    baseline = actual + rng(24).normal(0, 8, 451)

    result = compare(actual, baseline.copy(), baseline, model_name="copy")

    assert result.block_hours == 24
    assert result.effective_blocks == 19


def test_a_worse_model_is_reported_as_worse():
    actual = rng(8).normal(100, 20, 600)
    baseline = actual + rng(9).normal(0, 3, 600)
    model = actual + rng(10).normal(0, 12, 600)

    result = compare(actual, model, baseline, model_name="noisy")

    assert result.mae_difference < 0
    assert result.verdict == "worse"


def test_winning_on_average_while_losing_more_often_is_visible():
    """A model can win on the mean and lose most hours, if its wins are big.

    Reporting only the mean would call that a win outright, which is why the
    win rate is carried alongside it.
    """
    # Nine hours in ten the model is slightly worse; the tenth it is much
    # better. Mean: 0.9 * -0.1 + 0.1 * +4.5 = +0.36, on a 10% win rate.
    baseline_error = np.full(400, 1.0)
    model_error = np.full(400, 1.1)
    baseline_error[::10] = 5.0
    model_error[::10] = 0.5

    actual = np.zeros(400)
    result = compare(
        actual, model_error, baseline_error, model_name="spiky"
    )

    assert result.win_rate < 0.5
    assert result.mae_difference > 0


def test_rows_either_model_could_not_predict_are_dropped_from_both():
    """Scoring one model on rows the other missed changes the test set."""
    actual = np.arange(100, dtype="float64")
    baseline = actual + 1.0
    model = actual + 0.5
    model[:50] = np.nan

    result = compare(actual, model, baseline, model_name="partial")

    assert result.n == 50
    assert result.baseline_mae == pytest.approx(1.0)
    assert result.model_mae == pytest.approx(0.5)


def test_nothing_usable_returns_none():
    actual = np.full(10, np.nan)

    assert compare(actual, actual, actual, model_name="empty") is None


def test_the_block_spans_the_averaging_window_and_the_horizon():
    """Errors less than h + 24 hours apart share observations."""
    actual = rng(14).normal(100, 20, 600)
    baseline = actual + rng(15).normal(0, 8, 600)

    for horizon, blocks in ((18, 15), (24, 13)):
        result = compare(actual, actual, baseline, model_name="m", horizon=horizon)
        assert result.block_hours == horizon + 24
        assert result.effective_blocks == blocks


def test_the_formatted_line_carries_the_interval_and_the_win_rate():
    actual = rng(11).normal(100, 20, 300)
    baseline = actual + rng(12).normal(0, 10, 300)
    model = actual + rng(13).normal(0, 4, 300)

    line = format_comparison(
        compare(actual, model, baseline, model_name="sarima")
    )

    assert "sarima" in line
    assert "wins" in line
    assert "[" in line and "]" in line


def test_the_report_always_shows_each_city():
    """An overall gain can belong to one city, and the output has to show it."""
    actual = np.full(400, 100.0)
    frame = pd.DataFrame(
        {
            "city": ["Delhi"] * 200 + ["Bengaluru"] * 200,
            "hour": hourly(200).append(hourly(200)),
            "target": actual,
            "persistence": actual + 10.0,
            "sarima": actual + np.r_[rng(1).normal(2, 0.5, 200), np.full(200, 10.0)],
        }
    )
    report = "\n".join(comparison_report(frame, "target", 24, ("persistence", "sarima")))

    assert report.index("All cities") < report.index("Bengaluru") < report.index("Delhi")
    assert report.count("sarima") == 3

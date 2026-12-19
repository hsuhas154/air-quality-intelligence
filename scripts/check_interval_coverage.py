"""Does a 95 percent interval contain the truth 95 percent of the time?

Compares the candidate interval methods in docs/interval-method.md on
simulated gains whose true mean is zero, and applies the rule written there.

Only the test hours are read from outputs/, so that the gaps, the folds and
the overlap between cities are the real ones. No prediction or AQI value is
used.

    python scripts/check_interval_coverage.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

NOMINAL = 0.95
ACCEPTABLE = 0.93
RESAMPLES = 1000

# (innovations, correlation between cities, hours of extra weather regime)
WINDOW_SCENARIOS = {
    "gaussian, cities independent": ("normal", 0.0, 0),
    "gaussian, cities correlated": ("normal", 0.6, 0),
    "heavy tails, cities independent": ("t", 0.0, 0),
    "heavy tails, cities correlated": ("t", 0.6, 0),
}
STRESS_SCENARIOS = {"heavy tails, correlated, 96h regimes": ("t", 0.6, 96)}
METHODS = ("A", "B", "C", "D")


def layouts() -> dict[str, tuple[pd.DataFrame, int]]:
    """City and hour of every scored row, in file order, with the horizon."""

    forecast = pd.read_csv("outputs/horizon_forecast_predictions.csv", parse_dates=["hour"],
                           usecols=["city", "hour", "horizon"])
    holdout = pd.read_csv("outputs/horizon_holdout_predictions.csv", parse_dates=["hour"],
                          usecols=["city", "hour"])
    found = {
        f"cross-validation {h}h": (forecast.loc[forecast["horizon"] == h, ["city", "hour"]], int(h))
        for h in sorted(forecast["horizon"].unique())
    }
    found["holdout 24h"] = (holdout, 24)

    return found


def simulate(rng, span: int, cities: int, width: int, scenario: tuple) -> np.ndarray:
    """Zero-mean gains, one column per city, dependent over `width` hours."""

    innovations, correlation, regime = scenario
    width = max(width, regime)
    shape = (span + width - 1, cities + 1)
    draws = rng.standard_normal(shape) if innovations == "normal" else rng.standard_t(4, shape)
    mixed = np.sqrt(correlation) * draws[:, :1] + np.sqrt(1 - correlation) * draws[:, 1:]
    total = np.vstack([np.zeros((1, cities)), np.cumsum(mixed, axis=0)])

    return (total[width:] - total[:-width]) / np.sqrt(width)


def row_interval(gains: np.ndarray, block: int, rng) -> tuple[float, float]:
    """Candidate A: blocks of rows, as published until December 2026."""

    needed = int(np.ceil(gains.size / block))
    starts = rng.integers(0, gains.size - block + 1, (RESAMPLES, needed))
    index = (starts[:, :, None] + np.arange(block)).reshape(RESAMPLES, -1)[:, : gains.size]

    return tuple(np.quantile(gains[index].mean(axis=1), [0.025, 0.975]))


def clock_interval(sums, counts, block: int, rng, student: bool) -> tuple[float, float]:
    """Candidates B to D: blocks of clock hours, every city together."""

    span = sums.size
    needed = int(np.ceil(span / block))
    wrap = np.arange(span + block) % span
    total = np.concatenate([[0.0], np.cumsum(sums[wrap])])
    number = np.concatenate([[0.0], np.cumsum(counts[wrap])])
    block_sum = total[block : block + span] - total[:span]
    block_count = number[block : block + span] - number[:span]
    starts = rng.integers(0, span, (RESAMPLES, needed))
    drawn = block_count[starts].sum(axis=1)
    means = (block_sum[starts].sum(axis=1) / np.where(drawn > 0, drawn, np.nan))
    means = means[np.isfinite(means)]

    if not student:
        return tuple(np.quantile(means, [0.025, 0.975]))

    blocks = int(np.ceil((counts > 0).sum() / block))
    reach = stats.t.ppf(0.975, max(blocks - 1, 1)) * means.std(ddof=1)
    centre = sums.sum() / counts.sum()

    return centre - reach, centre + reach


def coverage(job: tuple) -> dict:
    """Share of simulations in which each method's interval contains zero."""

    layout_name, scenario_name, scenario, frame, horizon, runs, seed = job
    rng = np.random.default_rng(seed)
    cities, city = np.unique(frame["city"], return_inverse=True)
    first = frame["hour"].min()
    position = ((frame["hour"] - first) / pd.Timedelta(hours=1)).astype(int).to_numpy()
    span = int(position.max()) + 1
    counts = np.bincount(position, minlength=span).astype(float)
    hits = dict.fromkeys(METHODS, 0)

    for _ in range(runs):
        gains = simulate(rng, span, cities.size, horizon + 24, scenario)[position, city]
        sums = np.bincount(position, weights=gains, minlength=span)
        intervals = {
            "A": row_interval(gains, 24, rng),
            "B": clock_interval(sums, counts, 24, rng, student=False),
            "C": clock_interval(sums, counts, horizon + 24, rng, student=False),
            "D": clock_interval(sums, counts, horizon + 24, rng, student=True),
        }

        for name, (low, high) in intervals.items():
            hits[name] += low <= 0.0 <= high

    return {"layout": layout_name, "scenario": scenario_name,
            **{name: hits[name] / runs for name in METHODS}}


def choose(table: pd.DataFrame) -> str:
    """The rule in docs/interval-method.md, applied as written."""

    deciding = table[
        table["layout"].str.startswith("cross-validation")
        & table["scenario"].isin(list(WINDOW_SCENARIOS))
    ]
    worst = deciding[list(METHODS)].min()

    for name in METHODS:
        if worst[name] >= ACCEPTABLE:
            return name

    return str((worst - NOMINAL).abs().idxmin())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=2000, help="Simulations per cell.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    scenarios = {**WINDOW_SCENARIOS, **STRESS_SCENARIOS}
    jobs = [
        (layout, scenario, scenarios[scenario], frame, horizon, args.runs, 1000 + number)
        for number, ((layout, (frame, horizon)), scenario) in enumerate(
            product(layouts().items(), scenarios)
        )
    ]

    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(pool.map(coverage, jobs))

    print(f"Coverage of a nominal 95 percent interval, {args.runs} simulations per cell.")
    print(f"Monte Carlo error is about {np.sqrt(0.95 * 0.05 / args.runs):.1%}.\n")
    print(table.to_string(index=False, formatters={m: "{:.1%}".format for m in METHODS}))
    print(f"\nChosen by the rule in docs/interval-method.md: {choose(table)}")


if __name__ == "__main__":
    main()

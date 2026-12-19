"""Is a difference in forecast error real, or is it noise?

A model that scores better than persistence on 1,340 hourly observations has
not necessarily beaten it. Two things make the naive reading wrong:

Forecast errors are not independent.
    An error made at hour t with horizon h draws on observations from t-24 to
    t+h, so two errors less than h + 24 hours apart share some of them. The
    cities are scored at the same hours, and one weather system can move
    both. So whole blocks of clock time are resampled, h + 24 hours long,
    carrying every city's rows together.

A mean difference hides its own distribution.
    A model can win on average while losing more often than it wins, if its
    wins are larger. Both numbers are reported, because they answer different
    questions: the interval says whether the average gain is real, the win
    rate says how often you would actually prefer it.

The method was chosen on simulated data, by a rule written before it was run
on any result: see docs/interval-method.md. In those simulations a nominal 95
percent interval contained the truth about 89 percent of the time, against
about 70 to 80 for the method it replaced, so a narrow pass is still weak
evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# The AQI is a mean over this many hours. A block spans it plus the forecast
# horizon, which is how far apart two errors can be and still share data.
AVERAGING_HOURS = 24

DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 42


@dataclass(frozen=True)
class PairedComparison:
    """One model measured against a baseline on the same observations."""

    model: str
    baseline: str
    n: int
    model_mae: float
    baseline_mae: float
    mae_difference: float
    ci_low: float
    ci_high: float
    win_rate: float
    block_hours: int
    effective_blocks: int

    @property
    def significant(self) -> bool:
        """True when the interval excludes zero in either direction."""

        return self.ci_low > 0.0 or self.ci_high < 0.0

    @property
    def verdict(self) -> str:
        """What the interval supports, and nothing beyond it.

        A non-significant result is reported as "not resolved", never as
        "indistinguishable" or "no difference". Failing to reject is not
        evidence of equivalence, and here the distinction is not academic:
        the holdout's 451 rows are 245 distinct hours, about six blocks, and
        at that size even climatology's 31 percent deficit does not clear
        the interval. Calling that "indistinguishable from persistence"
        would be a false statement about climatology rather than a true one
        about the test.

        The block count travels with the verdict so that a wide interval
        reads as what it is: too few independent units to resolve the
        question, rather than an answer of no.
        """

        if self.significant:
            return "better than the baseline" if self.mae_difference > 0 else "worse"

        return f"not resolved, {self.effective_blocks} blocks"


def clock_block_means(
    sums: np.ndarray,
    counts: np.ndarray,
    block_hours: int,
    resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resampled means from blocks of consecutive clock hours.

    sums and counts give the total gain and the number of rows at every hour
    of the span, zero where nothing was scored. Blocks wrap around the end,
    so every hour is equally likely to be drawn, and each resample is a ratio
    of totals because blocks differ in how many rows they hold.
    """

    span = sums.size
    needed = int(np.ceil(span / block_hours))
    wrap = np.arange(span + block_hours) % span
    total = np.concatenate([[0.0], np.cumsum(sums[wrap])])
    number = np.concatenate([[0.0], np.cumsum(counts[wrap])])
    block_sum = total[block_hours : block_hours + span] - total[:span]
    block_count = number[block_hours : block_hours + span] - number[:span]

    starts = rng.integers(0, span, (resamples, needed))
    drawn = block_count[starts].sum(axis=1)
    means = block_sum[starts].sum(axis=1) / np.where(drawn > 0, drawn, np.nan)

    return means[np.isfinite(means)]


def clock_block_interval(
    differences: np.ndarray,
    hours: pd.DatetimeIndex | pd.Series | np.ndarray,
    *,
    block_hours: int,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> tuple[float, float, int]:
    """Interval for the mean gain, and how many blocks stand behind it.

    differences are per row, baseline error minus model error, so a positive
    mean means the model is better. Rows sharing an hour, one per city, are
    always drawn together.

    The half-width is the bootstrap standard error times a Student t value
    with one degree of freedom fewer than there are blocks, because the plain
    percentile interval is too narrow when blocks are few. With fewer than
    two blocks there is nothing to estimate a spread from, and the interval
    is NaN rather than a confident-looking number.
    """

    values = np.asarray(differences, dtype="float64")
    times = pd.DatetimeIndex(pd.to_datetime(np.asarray(hours), utc=True))

    if len(times) != values.size:
        raise ValueError("Each difference needs the hour it belongs to.")

    usable = np.isfinite(values)
    values, times = values[usable], times[usable]

    if values.size == 0:
        return float("nan"), float("nan"), 0

    position = np.asarray((times - times.min()) // pd.Timedelta(hours=1), dtype="int64")
    span = int(position.max()) + 1
    sums = np.bincount(position, weights=values, minlength=span)
    counts = np.bincount(position, minlength=span).astype("float64")
    blocks = int(np.ceil((counts > 0).sum() / block_hours))

    if blocks < 2:
        return float("nan"), float("nan"), blocks

    means = clock_block_means(
        sums, counts, block_hours, resamples, np.random.default_rng(seed)
    )
    reach = float(stats.t.ppf(1.0 - alpha / 2.0, blocks - 1) * means.std(ddof=1))
    centre = float(values.mean())

    return centre - reach, centre + reach, blocks


def compare_to_baseline(
    actual: np.ndarray,
    model: np.ndarray,
    baseline: np.ndarray,
    *,
    hours: pd.DatetimeIndex | pd.Series | np.ndarray,
    horizon: int,
    model_name: str,
    baseline_name: str = "persistence",
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> PairedComparison | None:
    """Compare a model against a baseline on the observations both predicted.

    Rows where either prediction is missing are dropped from both, so the
    comparison stays paired. Scoring one model on rows the other could not
    predict is the arithmetic equivalent of changing the test set.

    hours is when each forecast was made and horizon how many hours ahead it
    looked. Both are required: together they decide which rows belong to the
    same block, and leaving that to a default is how the cities came to be
    counted as independent.
    """

    actual = np.asarray(actual, dtype="float64")
    model = np.asarray(model, dtype="float64")
    baseline = np.asarray(baseline, dtype="float64")

    usable = np.isfinite(actual) & np.isfinite(model) & np.isfinite(baseline)

    if not usable.any():
        return None

    actual, model, baseline = actual[usable], model[usable], baseline[usable]
    times = pd.DatetimeIndex(pd.to_datetime(np.asarray(hours), utc=True))[usable]
    block = horizon + AVERAGING_HOURS
    model_error = np.abs(actual - model)
    baseline_error = np.abs(actual - baseline)
    differences = baseline_error - model_error

    low, high, blocks = clock_block_interval(
        differences, times, block_hours=block, resamples=resamples, seed=seed
    )

    return PairedComparison(
        model=model_name,
        baseline=baseline_name,
        n=int(usable.sum()),
        model_mae=float(model_error.mean()),
        baseline_mae=float(baseline_error.mean()),
        mae_difference=float(differences.mean()),
        ci_low=low,
        ci_high=high,
        win_rate=float((differences > 0).mean()),
        block_hours=block,
        effective_blocks=blocks,
    )


def format_comparison(comparison: PairedComparison, indent: str = "    ") -> str:
    """One line per model, in the terms the comparison actually supports."""

    return (
        f"{indent}{comparison.model:14s} MAE {comparison.model_mae:7.3f} vs "
        f"{comparison.baseline_mae:7.3f}  "
        f"gain {comparison.mae_difference:+6.3f} "
        f"[{comparison.ci_low:+6.3f}, {comparison.ci_high:+6.3f}]  "
        f"wins {comparison.win_rate:5.1%}  "
        f"{comparison.verdict}"
    )


def comparison_report(
    predictions: pd.DataFrame,
    target: str,
    horizon: int,
    models: tuple[str, ...],
    indent: str = "    ",
) -> list[str]:
    """Every model against persistence, overall and then within each city.

    The cities are always shown. An overall gain can belong to one of them,
    and the claim then has to name the city it holds in.
    """

    lines = []
    groups = [("All cities", predictions), *predictions.groupby("city")]

    for label, rows in groups:
        lines.append(f"{indent}{label}")

        for name in models:
            if name == "persistence" or name not in rows.columns:
                continue

            comparison = compare_to_baseline(
                rows[target].to_numpy(),
                rows[name].to_numpy(),
                rows["persistence"].to_numpy(),
                hours=rows["hour"],
                horizon=horizon,
                model_name=name,
            )

            if comparison is not None:
                lines.append(format_comparison(comparison, indent=indent + "  "))

    return lines

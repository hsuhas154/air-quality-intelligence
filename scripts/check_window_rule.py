"""What does the live forecast's AQI lose by accepting 16 of 24 hours?

Since late October 2026 OpenAQ has had no readings from 18:00 to 19:00 UTC.
The June to September data has that hour, so it is hidden here and each way of
living without it is compared with the AQI that had every hour.

    python scripts/check_window_rule.py
"""

from __future__ import annotations

import pandas as pd

from air_quality_intelligence.analysis.features import POLLUTANTS, _build_temporal_aqi_table
from air_quality_intelligence.config.datasets import REPLICATION, STUDY
from air_quality_intelligence.live.forecast import MINIMUM_HOURS

TABLES = (
    f"{STUDY.output_dir}/feature_table.csv",
    f"{REPLICATION.output_dir}/feature_table.csv.gz",
)
MISSING_HOUR = 18
COLUMNS = ["city", "hour", "pollutant", "value"]


def concentrations(table: pd.DataFrame) -> pd.DataFrame:
    return table.melt(["city", "hour"], list(POLLUTANTS), "pollutant", "value").dropna()


def enough_stations(table: pd.DataFrame, made: pd.Series) -> pd.Series:
    """Only the hours the study keeps: those with enough PM2.5 stations."""

    kept = table[table["pm25_coverage_valid"].astype(bool)].set_index(["city", "hour"]).index

    return made[made.index.isin(kept)]


def hidden(hours: pd.DataFrame) -> pd.DataFrame:
    return hours[hours["hour"].dt.hour != MISSING_HOUR]


def filled(hours: pd.DataFrame) -> pd.DataFrame:
    """Each single missing hour put halfway between its two neighbours."""

    wide = hours.pivot(index="hour", columns=["city", "pollutant"], values="value").asfreq("h")
    halfway = (wide.shift(1) + wide.shift(-1)) / 2

    return (
        wide.fillna(halfway).melt(ignore_index=False).dropna().reset_index()[COLUMNS]
    )


def aqi(hours: pd.DataFrame, minimum_hours: dict[str, int] | None = None) -> pd.Series:
    table = _build_temporal_aqi_table(hours[COLUMNS], minimum_hours)

    return table.set_index(["city", "hour"])["hourly_aqi"].astype(float).dropna()


def main() -> None:
    table = pd.concat([pd.read_csv(p, parse_dates=["hour"]) for p in TABLES], ignore_index=True)
    hours = concentrations(table)
    truth = enough_stations(table, aqi(hours))
    stored = table.set_index(["city", "hour"])["hourly_aqi"].dropna()
    assert truth.sort_index().equals(stored.astype(float).sort_index()), "the study's AQI moved"

    rules = {
        "all 24 hours": aqi(hidden(hours)),
        "16 of 24 hours": aqi(hidden(hours), MINIMUM_HOURS),
        "missing hour filled in": aqi(filled(hidden(hours))),
    }
    print(f"{len(truth):,} city hours with every reading; {MISSING_HOUR}:00 UTC then hidden.\n")

    for name, made in rules.items():
        gap = (made - truth).dropna()
        print(
            f"{name:24} AQI in {len(gap) / len(truth):4.0%} of them"
            + (f", error {gap.abs().mean():.2f}, bias {gap.mean():+.2f}, "
               f"largest {gap.abs().max():.0f}" if len(gap) else "")
        )


if __name__ == "__main__":
    main()

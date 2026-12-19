"""Which cities, hours and database each body of evidence is made of.

The June to September study is finished. Its numbers are published, so they
must not move because somebody ingested another city or another week. Every
query that feeds an evaluation is therefore bounded by one of these, and
data collected after the study goes into a database of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime

from air_quality_intelligence.config.cities import CITIES
from air_quality_intelligence.config.settings import settings

# The study's own extent: its first and last stored hour, the end exclusive.
STUDY_START = datetime(2026, 6, 26, 7, tzinfo=UTC)
STUDY_END = datetime(2026, 9, 24, 8, tzinfo=UTC)


@dataclass(frozen=True)
class Dataset:
    """One fixed set of cities over one fixed window."""

    name: str
    cities: tuple[str, ...]
    start: datetime
    end: datetime
    database_url: str
    output_dir: str

    @property
    def coordinates(self) -> dict[str, tuple[float, float]]:
        return {city: CITIES[city] for city in self.cities}

    @property
    def weather_days(self) -> tuple[date, date]:
        """First and last whole day of weather, as the study used."""

        return self.start.date(), date(2026, 9, 23)


STUDY = Dataset(
    name="study",
    cities=("Delhi", "Bengaluru"),
    start=STUDY_START,
    end=STUDY_END,
    database_url=settings.database_url,
    output_dir="outputs",
)

# The same hours and the same method in cities whose results nobody had seen
# when the method was fixed. See docs/replication.md.
REPLICATION = Dataset(
    name="replication",
    cities=("Mumbai", "Pune", "Hyderabad", "Chennai", "Kolkata"),
    start=STUDY_START,
    end=STUDY_END,
    database_url=settings.extension_database_url,
    output_dir="outputs/replication",
)

DATASETS = {dataset.name: dataset for dataset in (STUDY, REPLICATION)}

# The cities of the daily forecast: every city evaluated so far, and no more.
LIVE_CITIES = STUDY.cities + REPLICATION.cities

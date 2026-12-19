"""The study's numbers must not depend on what is ingested later."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from air_quality_intelligence.analysis import features as features_module
from air_quality_intelligence.config.datasets import DATASETS, REPLICATION, STUDY

_spec = importlib.util.spec_from_file_location(
    "check_study_frozen",
    Path(__file__).resolve().parents[1] / "scripts" / "check_study_frozen.py",
)
frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frozen)


_spec = importlib.util.spec_from_file_location(
    "evaluate_for_datasets",
    Path(__file__).resolve().parents[1] / "scripts" / "evaluate_horizon_forecast.py",
)
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)


class NoConnection:
    def connect(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_every_feature_query_is_bounded_by_cities_and_hours(monkeypatch):
    """An unbounded query is how a new city would change an old result."""
    seen = []

    def read_sql(query, connection, params=None):
        seen.append((str(query), params))
        return pd.DataFrame()

    monkeypatch.setattr(features_module.pd, "read_sql", read_sql)

    for dataset in (STUDY, REPLICATION):
        seen.clear()
        features_module.load_hourly_features(NoConnection(), dataset)
        assert len(seen) == 3

        for query, params in seen:
            assert ":start" in query and ":end" in query and "cities" in query
            assert params == {
                "cities": list(dataset.cities), "start": dataset.start, "end": dataset.end
            }


def test_new_cities_share_neither_database_nor_outputs_with_the_study():
    assert STUDY.database_url != REPLICATION.database_url
    assert STUDY.output_dir != REPLICATION.output_dir
    assert not set(STUDY.cities) & set(REPLICATION.cities)
    assert (STUDY.start, STUDY.end) == (REPLICATION.start, REPLICATION.end)


def test_every_dataset_city_has_coordinates():
    for dataset in DATASETS.values():
        assert set(dataset.coordinates) == set(dataset.cities)


def test_the_freeze_check_ignores_last_bits_and_catches_a_real_change():
    table = pd.DataFrame({"city": ["Delhi"] * 3, "pm25": [40.0, np.nan, 60.0]})
    noise = table.assign(pm25=table["pm25"] * (1 + 1e-15))

    assert frozen.differences(table, noise) == []
    assert "pm25: 1 of 3" in frozen.differences(table, table.assign(pm25=[40.0, np.nan, 61.0]))[0]
    assert frozen.differences(table, table.assign(pm25=[40.0, 50.0, 60.0]))
    assert frozen.differences(table, table.head(2))


def test_a_city_counts_on_its_coverage_alone_and_a_silent_one_is_named(capsys):
    """A city that returned nothing has to appear as left out, not vanish."""
    hours = pd.date_range(STUDY.start, STUDY.end, freq="h", inclusive="left")
    half = len(hours) // 2 + 1
    rows = [("Mumbai", hour, 80.0) for hour in hours[:half]]
    rows += [("Pune", hour, 80.0 if i < half - 2 else np.nan) for i, hour in enumerate(hours)]
    table = pd.DataFrame(rows, columns=["city", "hour", "hourly_aqi"])

    kept = evaluate.keep_covered_cities(table, REPLICATION)
    report = capsys.readouterr().out

    assert set(kept["city"]) == {"Mumbai"}
    for city in ("Pune", "Hyderabad", "Chennai", "Kolkata"):
        assert "LEFT OUT" in next(line for line in report.splitlines() if city in line)


def test_the_study_passes_its_own_coverage_rule():
    table = pd.read_csv(
        Path(__file__).resolve().parents[1] / "outputs" / "feature_table.csv",
        usecols=["city", "hour", "hourly_aqi"],
    )
    assert (evaluate.city_coverage(table, STUDY) >= evaluate.MINIMUM_CITY_COVERAGE).all()

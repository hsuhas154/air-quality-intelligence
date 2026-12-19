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

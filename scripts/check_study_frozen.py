"""Rebuild the study's feature table and compare it with the committed one.

Every published number comes from outputs/feature_table.csv. If the database,
the query or the feature code has drifted, this says which columns moved.
Values are compared to one part in a billion, because the order in which
readings are summed can change the last bits.

    python scripts/check_study_frozen.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from air_quality_intelligence.config.datasets import STUDY

RELATIVE_TOLERANCE = 1e-9


def differences(committed: pd.DataFrame, rebuilt: pd.DataFrame) -> list[str]:
    """What no longer matches, as one line each. Empty means frozen."""

    if committed.shape != rebuilt.shape or list(committed.columns) != list(rebuilt.columns):
        return [
            f"shape or columns changed: {committed.shape} committed, {rebuilt.shape} rebuilt"
        ]

    found = []

    for column in committed.columns:
        before, after = committed[column], rebuilt[column]

        if pd.api.types.is_float_dtype(before) or pd.api.types.is_float_dtype(after):
            same = np.isclose(
                before.astype(float), after.astype(float),
                rtol=RELATIVE_TOLERANCE, atol=1e-12, equal_nan=True,
            )
        else:
            same = (before == after) | (before.isna() & after.isna())

        if not same.all():
            found.append(f"{column}: {int((~same).sum())} of {len(same)} rows differ")

    return found


def main() -> int:
    from io import StringIO

    from air_quality_intelligence.analysis.features import load_hourly_features
    from air_quality_intelligence.db.engine import get_engine

    rebuilt = load_hourly_features(get_engine(STUDY.database_url), STUDY)
    # Through CSV, so that both sides have been written and read the same way.
    rebuilt = pd.read_csv(StringIO(rebuilt.to_csv(index=False)))
    found = differences(pd.read_csv(Path(STUDY.output_dir) / "feature_table.csv"), rebuilt)

    if found:
        print("The study is NOT frozen. Its published numbers would change:")
        print("\n".join(f"  {line}" for line in found))
        return 1

    print(f"The study is frozen: {len(rebuilt)} rows, {rebuilt.shape[1]} columns, all identical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

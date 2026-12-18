import math

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

WEATHER_COLUMNS = ("temp_c", "humidity", "wind_speed", "wind_dir", "blh")


def _sql_value(value: object) -> object:
    """A missing reading as SQL NULL, never as NaN.

    Open-Meteo sends null for an hour it has no value for, pandas turns that
    into NaN, and DOUBLE PRECISION stores NaN as a number. The weather table
    held 760 hours of NaN per city that way, the first month of the window,
    and every SQL audit of it read clean: IS NULL does not match NaN, and
    AVG over a NaN is NaN. The same trap caught the measurements table.
    """

    if value is None:
        return None

    try:
        if math.isnan(value):  # type: ignore[arg-type]
            return None
    except TypeError:
        return value

    return value


def insert_weather(
    engine: Engine,
    city: str,
    weather: pd.DataFrame,
) -> int:
    """Insert hourly weather observations for a city, missing values as NULL."""
    query = text(
        """
        INSERT INTO weather (
            city,
            ts,
            temp_c,
            humidity,
            wind_speed,
            wind_dir,
            blh
        )
        VALUES (
            :city,
            :ts,
            :temp_c,
            :humidity,
            :wind_speed,
            :wind_dir,
            :blh
        )
        ON CONFLICT (city, ts)
        DO UPDATE SET
            temp_c = EXCLUDED.temp_c,
            humidity = EXCLUDED.humidity,
            wind_speed = EXCLUDED.wind_speed,
            wind_dir = EXCLUDED.wind_dir,
            blh = EXCLUDED.blh
        """
    )

    records = weather.to_dict(orient="records")

    with engine.begin() as connection:
        for record in records:
            connection.execute(
                query,
                {
                    "city": city,
                    "ts": record["ts"].to_pydatetime(),
                    **{column: _sql_value(record[column]) for column in WEATHER_COLUMNS},
                },
            )

    return len(records)

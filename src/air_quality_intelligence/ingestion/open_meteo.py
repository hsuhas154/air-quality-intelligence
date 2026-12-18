from __future__ import annotations

import httpx
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from air_quality_intelligence.config.settings import settings

# Open-Meteo's archive of past model runs. For a past date it returns the same
# high-resolution model output that the forecast endpoint served while that
# date was still inside its window, which the forecast endpoint stops serving
# after about three months. Checked in December 2026 against the weather the
# forecast endpoint had stored for August and September: temperature within
# 0.14 C on average, correlation 0.97 to 0.999 across the five variables.
# Open-Meteo's ERA5 reanalysis is a different, coarser product and is not
# used, since mixing it in would put a step into the series where it starts.
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def fetch_hourly_weather(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    base_url: str | None = None,
) -> pd.DataFrame:
    """Hourly weather for one point, from the forecast endpoint by default.

    Pass HISTORICAL_FORECAST_URL as base_url for dates the forecast endpoint
    no longer serves.
    """

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": (
            "temperature_2m,relative_humidity_2m,wind_speed_10m,"
            "wind_direction_10m,boundary_layer_height"
        ),
        "timezone": "UTC",
    }
    with httpx.Client(timeout=30) as client:
        response = client.get(base_url or settings.open_meteo_base_url, params=params)
        response.raise_for_status()
    hourly = response.json()["hourly"]
    return pd.DataFrame(
        {
            "ts": pd.to_datetime(hourly["time"], utc=True),
            "temp_c": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "wind_speed": hourly["wind_speed_10m"],
            "wind_dir": hourly["wind_direction_10m"],
            "blh": hourly["boundary_layer_height"],
        }
    )

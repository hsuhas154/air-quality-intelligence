from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://aqi:aqi@localhost:5432/air_quality"
    # Everything collected after the June to September 2026 study. Kept apart so
    # that new data cannot change the study's published numbers.
    extension_database_url: str = (
        "postgresql+psycopg://aqi:aqi@localhost:5432/air_quality_extension"
    )
    openaq_api_key: str = ""
    openaq_base_url: str = "https://api.openaq.org/v3"
    # Where the dashboard reads the live record: a directory or an address. The
    # daily job commits it to the live-record branch, not to main.
    live_record: str = (
        "https://raw.githubusercontent.com/hsuhas154/air-quality-intelligence/live-record"
    )
    open_meteo_base_url: str = "https://api.open-meteo.com/v1/forecast"


settings = Settings()

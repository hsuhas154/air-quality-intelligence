from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from air_quality_intelligence.config.settings import settings


def get_engine(database_url: str | None = None) -> Engine:
    """Create and return the SQLAlchemy engine, for the study by default."""
    return create_engine(
        database_url or settings.database_url,
        pool_pre_ping=True,
    )

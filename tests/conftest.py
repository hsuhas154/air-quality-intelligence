import pytest

from air_quality_intelligence.ingestion import openaq


@pytest.fixture(autouse=True)
def no_openaq_pacing(monkeypatch):
    """Tests that stand in for OpenAQ send requests by the hundred in a moment.

    Pacing them to OpenAQ's limits would make each wait for real minutes. The
    test of the pacing sets its own limits and its own clock.
    """
    monkeypatch.setattr(openaq, "LIMITS", ((10**9, 60.0),))
    monkeypatch.setattr(openaq, "_pause_until", 0.0)
    monkeypatch.setattr(openaq, "_sent", openaq.deque())
    monkeypatch.setattr(openaq, "_counts", openaq.Counter())
    monkeypatch.setattr(openaq, "_stopped", None)

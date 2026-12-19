"""The dashboard page itself, run headless against the committed outputs.

The data layer is tested in test_dashboard.py. This covers what only the page
does: what it puts in front of a reader. A win rate of 55.8 percent was shown
as 0.6 percent because the page formatted a fraction as a percentage.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def page():
    import os

    from air_quality_intelligence.config.settings import settings

    previous, source = os.getcwd(), settings.live_record
    os.chdir(ROOT)
    # A directory that does not exist: no test may depend on the network.
    settings.live_record = "no-such-record"

    try:
        app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
        app.run()
        yield app
    finally:
        os.chdir(previous)
        settings.live_record = source


def test_the_page_renders_without_an_exception(page):
    assert not page.exception


def test_win_rates_are_shown_as_percentages_not_fractions(page):
    tables = [t.value for t in page.dataframe if "Win rate" in t.value.columns]

    assert tables
    for table in tables:
        assert (table["Win rate"] > 1).all(), table["Win rate"].tolist()
        assert (table["Win rate"] <= 100).all()


def test_coverage_is_shown_as_a_percentage(page):
    tables = [t.value for t in page.dataframe if "Coverage" in t.value.columns]

    assert len(tables) == 1
    coverage = tables[0]["Coverage"]
    assert ((coverage > 1) & (coverage <= 100)).all(), coverage.tolist()


def test_the_page_leads_with_computed_headline_figures(page):
    labels = [metric.label for metric in page.metric]
    assert labels[:4] == [
        "SARIMA against persistence, 18h",
        "SARIMA against persistence, 24h",
        "SARIMA against Random Forest, 24h",
        "Random Forest against persistence, 24h",
    ]


def test_the_unseen_cities_answer_comes_with_where_it_holds(page):
    """A bare Yes would speak for five cities when one carries it."""
    answer = page.metric[4]
    assert answer.label == "Does SARIMA beat persistence at 18 hours here?"
    assert answer.value in {"Yes", "No", "Not resolved"}
    assert any("Where it holds" in text.value for text in page.markdown)


def test_the_page_is_organised_into_tabs(page):
    assert [tab.label for tab in page.tabs] == [
        "Live forecast",
        "Results",
        "Five unseen cities",
        "Why 24 hours",
        "The data",
        "Method and limits",
    ]


def test_the_page_opens_before_the_first_live_forecast(page):
    assert any("has not started yet" in box.value for box in page.info)

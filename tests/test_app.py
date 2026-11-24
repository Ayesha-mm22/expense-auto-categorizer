"""Headless smoke tests of the Streamlit dashboard."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture(autouse=True)
def isolated_user_dir(tmp_path, monkeypatch):
    # Never touch the real data/user folder from tests.
    monkeypatch.setenv("SPENDSENSE_USER_DIR", str(tmp_path))
    return tmp_path


def test_empty_database_shows_welcome_and_loads_demo(isolated_user_dir):
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception, at.exception
    assert "Welcome" in at.header[0].value
    at.button(key="load_demo").click().run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 6
    metric = next(m for m in at.sidebar.metric if m.label == "Transactions")
    assert int(metric.value.replace(",", "")) > 5000
    assert (isolated_user_dir / "spendsense.db").exists()


def test_sample_mode_renders():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.sidebar.radio[0].set_value("Sample data (demo)").run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 6

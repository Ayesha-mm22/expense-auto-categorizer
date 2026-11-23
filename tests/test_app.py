"""Headless smoke test of the Streamlit dashboard."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_app_renders_with_sample_data():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 5
    assert any(m.label == "Transactions" for m in at.sidebar.metric)

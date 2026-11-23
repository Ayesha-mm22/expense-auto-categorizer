import spendsense


def test_version():
    assert spendsense.__version__ == "0.1.0"


def test_categories():
    assert len(spendsense.CATEGORIES) == 13
    assert "Other" in spendsense.CATEGORIES

import pytest

from spendsense.preprocess import amount_tokens, model_text, normalize


@pytest.mark.parametrize("raw, expected", [
    ("POS 4421 CARREFOUR MOE 12/03", "carrefour moe"),
    ("UBER *TRIP HELP.UBER.COM", "uber trip uber"),
    ("NETFLIX.COM 866-579-7172", "netflix"),
    ("TRF TO AHMED K REF 88231", "trf to ahmed"),
    ("PURCHASE H&M DUBAI CARD XXXX1234", "h&m dubai"),
    ("CONTACTLESS STARBUCKS 14:32 2024-03-12", "starbucks"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalize_handles_missing():
    assert normalize(None) == ""
    assert normalize(float("nan")) == ""


def test_amount_tokens():
    assert amount_tokens(-5) == "__debit__ __amt_xs__"
    assert amount_tokens(18500) == "__credit__ __amt_xl__"
    assert amount_tokens(None) == ""


def test_model_text_combines():
    assert model_text("SPINNEYS 1234", -50) == "spinneys __debit__ __amt_s__"

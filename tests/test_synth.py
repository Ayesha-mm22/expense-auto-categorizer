from spendsense import CATEGORIES
from spendsense.synth import generate


def test_generate_shape_and_labels():
    df = generate(500, seed=1)
    assert len(df) >= 500
    assert set(df.columns) == {"date", "description", "amount", "category", "merchant"}
    assert set(df["category"]) <= set(CATEGORIES)
    assert (df.loc[df["category"] == "Income", "amount"] > 0).all()


def test_generate_is_deterministic():
    assert generate(100, seed=7).equals(generate(100, seed=7))

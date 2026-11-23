import pandas as pd

from spendsense.budget import alerts, check_budgets, load_budgets, monthly_spend, save_budgets


def _df():
    return pd.DataFrame({
        "date": ["2025-03-01", "2025-03-05", "2025-03-09", "2025-03-10", "2025-02-01"],
        "amount": [-300.0, -250.0, -90.0, 5000.0, -999.0],
        "category": ["Dining", "Dining", "Transport", "Income", "Dining"],
    })


def test_monthly_spend_excludes_income():
    s = monthly_spend(_df())
    assert "Income" not in set(s["category"])
    mar_dining = s[(s["month"] == "2025-03") & (s["category"] == "Dining")]["spent"].item()
    assert mar_dining == 550


def test_levels():
    status = {s.category: s for s in check_budgets(_df(), {"Dining": 500, "Transport": 100, "Health": 200})}
    assert status["Dining"].level == "over"
    assert status["Transport"].level == "warning"
    assert status["Health"].level == "ok"
    assert [a.category for a in alerts(_df(), {"Dining": 500, "Transport": 100})] == ["Dining", "Transport"]


def test_roundtrip(tmp_path):
    p = tmp_path / "b.json"
    save_budgets({"Dining": 500, "Health": 0}, p)
    assert load_budgets(p) == {"Dining": 500.0}

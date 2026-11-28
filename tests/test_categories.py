import io

import pandas as pd
import pytest

from spendsense.budget import monthly_spend
from spendsense.categories import CategoryRegistry, parse_keywords
from spendsense.corrections import load_corrections, reassign_category, save_corrections
from spendsense.ingest import load_transactions
from spendsense.predict import Categorizer
from spendsense.store import Store
from spendsense.synth import generate
from spendsense.train import train_final


@pytest.fixture
def reg(tmp_path):
    return CategoryRegistry(tmp_path / "categories.json")


def _df(*descs, amount=-20.0):
    return pd.DataFrame({"date": ["2025-03-01"] * len(descs), "description": list(descs),
                         "amount": [amount] * len(descs)})


def test_add_and_persist(reg, tmp_path):
    reg.add("Coffee", "Starbucks, COSTA COFFEE, starbucks")
    reloaded = CategoryRegistry(tmp_path / "categories.json")
    assert reloaded.get("Coffee").keywords == ["starbucks", "costa coffee"]
    assert reloaded.all()[-2:] == ["Coffee", "Other"]  # custom before Other


@pytest.mark.parametrize("name", ["", "   ", "dining", "Groceries", "x" * 41])
def test_invalid_names(reg, name):
    with pytest.raises(ValueError):
        reg.add(name)


def test_duplicate_custom_name(reg):
    reg.add("Pets")
    with pytest.raises(ValueError, match="already exists"):
        reg.add("pets")


def test_builtins_cannot_be_edited_or_removed(reg):
    with pytest.raises(ValueError):
        reg.remove("Dining")
    with pytest.raises(ValueError):
        reg.update("Dining", "x")


def test_keywords_normalized_like_descriptions():
    assert parse_keywords("PETZONE.COM, Vet 24/7\nvet") == ["petzone", "vet"]


def test_user_keywords_beat_builtin_rules(reg):
    reg.add("Coffee", "starbucks")
    cat = Categorizer(user_rules=reg.rules(), allowed=set(reg.all()))
    out = cat.predict(_df("POS 1234 STARBUCKS DUBAI 01/03", "CARREFOUR MOE"))
    assert out["category"].tolist() == ["Coffee", "Groceries"]
    assert out["source"].tolist() == ["user_rule", "rule"]


def test_non_spending_custom_category(reg):
    reg.add("Savings", "sweep to savings", is_spending=False)
    assert "Savings" in reg.non_spending() and "Savings" not in reg.spending()
    df = pd.DataFrame({"date": ["2025-03-01", "2025-03-02"], "amount": [-1000.0, -50.0],
                       "category": ["Savings", "Dining"]})
    assert set(monthly_spend(df, reg.non_spending())["category"]) == {"Dining"}


def test_model_learns_custom_category_from_corrections_then_forgets_it(tmp_path):
    base = generate(1500, seed=5)
    corrections = pd.DataFrame({
        "date": "2025-01-01", "amount": -60.0, "category": "Pets",
        "description": [f"{n} PET SUPPLIES" for n in ["HAPPY PAWS", "FURRY FRIENDS", "BARK & MEOW",
                                                     "TAIL WAGGERS", "PAW PATROL", "KITTY CORNER"]],
    })
    model = train_final(pd.concat([base, corrections, corrections, corrections]), out=tmp_path / "m.joblib")
    reg = CategoryRegistry(tmp_path / "cats.json")
    reg.add("Pets")
    cat = Categorizer.load(model, None, tmp_path / "cats.json")
    assert cat.predict(_df("WAGGING TAILS PET SUPPLIES"))["category"].item() == "Pets"
    # After the category is deleted the model must not predict it, even before retraining.
    reg.remove("Pets")
    cat = Categorizer.load(model, None, tmp_path / "cats.json")
    assert cat.predict(_df("WAGGING TAILS PET SUPPLIES"))["category"].item() != "Pets"
    assert all(c != "Pets" for c, _ in cat.top_k(_df("WAGGING TAILS PET SUPPLIES"))[0])


def test_delete_reassigns_store_and_corrections(reg, tmp_path):
    store = Store(tmp_path / "db.sqlite")
    acct = store.get_or_create_account("A")
    reg.add("Coffee", "starbucks")
    cat = Categorizer(user_rules=reg.rules(), allowed=set(reg.all()))
    csv = "Date,Description,Amount\n2025-01-01,STARBUCKS,-15\n2025-01-02,TIM HORTONS,-12\n"
    store.import_transactions(cat.predict(load_transactions(io.StringIO(csv))), acct)
    tid = int(store.transactions().query("description == 'TIM HORTONS'")["id"].item())
    store.set_categories({tid: "Coffee"})  # hand-corrected into the custom category
    save_corrections(pd.DataFrame({"date": ["2025-01-02"], "description": ["TIM HORTONS"],
                                   "amount": [-12.0], "category": ["Coffee"]}), tmp_path / "c.csv")
    assert store.category_counts()["Coffee"] == 2

    store.reassign_category("Coffee", "Dining")
    reassign_category("Coffee", "Dining", tmp_path / "c.csv")
    reg.remove("Coffee")
    store.recategorize(Categorizer(user_rules=reg.rules(), allowed=set(reg.all())))

    tx = store.transactions().set_index("description")
    assert "Coffee" not in store.category_counts()
    assert tx.loc["TIM HORTONS", "category"] == "Dining" and tx.loc["TIM HORTONS", "user_corrected"]
    assert tx.loc["STARBUCKS", "category"] == "Dining" and tx.loc["STARBUCKS", "source"] == "rule"
    assert load_corrections(tmp_path / "c.csv")["category"].tolist() == ["Dining"]

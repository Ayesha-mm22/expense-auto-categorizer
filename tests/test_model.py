import pandas as pd
import pytest

from spendsense.corrections import load_corrections, save_corrections
from spendsense.predict import Categorizer
from spendsense.synth import generate
from spendsense.train import evaluate, train_final


@pytest.fixture(scope="module")
def data():
    return generate(1500, seed=3)


@pytest.fixture(scope="module")
def model_path(data, tmp_path_factory):
    return train_final(data, out=tmp_path_factory.mktemp("m") / "model.joblib")


def test_evaluate_runs(data):
    res = evaluate(data, kinds=("logreg",))
    for split in ("random", "unseen_merchant"):
        models = res["splits"][split]["models"]
        assert {"Keyword rules", "TF-IDF + LogReg", "Hybrid (rules + LogReg)"} <= set(models)
        assert 0 <= models["TF-IDF + LogReg"]["macro_f1"] <= 1
    # When merchants are seen in training, the ML model should clearly beat rules.
    rnd = res["splits"]["random"]["models"]
    assert rnd["TF-IDF + LogReg"]["macro_f1"] > rnd["Keyword rules"]["macro_f1"]


def test_hybrid_prediction(model_path, tmp_path):
    cat = Categorizer.load(model_path, tmp_path / "none.csv", tmp_path / "cats.json")
    df = pd.DataFrame({
        "date": ["2025-01-01"] * 3,
        "description": ["POS 1234 CARREFOUR DUBAI", "SUNSET LAGOON CAFE 12/03", "QWXZ PLORB"],
        "amount": [-120.0, -35.0, -10.0],
    })
    out = cat.predict(df)
    assert out.loc[0, "source"] == "rule" and out.loc[0, "category"] == "Groceries"
    # "cafe" is also a rule keyword; use a model-only word to test generalization.
    out2 = cat.predict(pd.DataFrame({"date": ["2025-01-01"], "description": ["SUNSET LAGOON BISTRO"],
                                     "amount": [-35.0]}))
    assert out2.loc[0, "source"] == "model" and out2.loc[0, "category"] == "Dining"
    assert set(out.columns) >= {"category", "confidence", "source", "needs_review"}
    assert len(cat.top_k(df, k=3)[0]) == 3


def test_corrections_override(model_path, tmp_path):
    corr = tmp_path / "corrections.csv"
    row = pd.DataFrame({"date": ["2025-01-01"], "description": ["POS 9 CARREFOUR DUBAI"],
                        "amount": [-500.0], "category": ["Shopping"]})
    save_corrections(row, corr)
    save_corrections(row, corr)  # duplicates collapse
    assert len(load_corrections(corr)) == 1
    out = Categorizer.load(model_path, corr, tmp_path / "cats.json").predict(
        pd.DataFrame({"date": ["2025-02-01"], "description": ["POS 77 CARREFOUR DUBAI 01/02"], "amount": [-40.0]}))
    assert out.loc[0, "category"] == "Shopping" and out.loc[0, "source"] == "correction"


def test_no_model_falls_back():
    out = Categorizer(pipeline=None).predict(
        pd.DataFrame({"date": [None], "description": ["QWXZ PLORB"], "amount": [-1.0]}))
    assert out.loc[0, "category"] == "Other" and out.loc[0, "needs_review"]

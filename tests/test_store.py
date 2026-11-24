import io

import pandas as pd
import pytest

from spendsense.ingest import load_transactions
from spendsense.predict import Categorizer
from spendsense.store import Store, assign_dedup_keys

# No ML model needed: rules + fallback are enough to exercise the store.
CAT = Categorizer(pipeline=None)


def frame(csv: str) -> pd.DataFrame:
    return CAT.predict(load_transactions(io.StringIO(csv)))


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


@pytest.fixture
def acct(store):
    return store.get_or_create_account("Current")


JAN_FEB = """Date,Description,Amount
2025-01-10,CARREFOUR MOE,-100
2025-01-15,STARBUCKS,-15
2025-02-03,STARBUCKS,-15
2025-02-03,STARBUCKS,-15
2025-02-20,DEWA BILL,-400
"""

FEB_MAR = """Date,Description,Amount
2025-02-03,STARBUCKS,-15
2025-02-03,STARBUCKS,-15
2025-02-03,STARBUCKS,-15
2025-02-20,DEWA BILL,-400
2025-03-01,SALARY ACME,18500
"""


def test_overlapping_statements_dedup(store, acct):
    r1 = store.import_transactions(frame(JAN_FEB), acct, "jan_feb.csv", JAN_FEB.encode())
    assert (r1.added, r1.skipped) == (5, 0)
    r2 = store.import_transactions(frame(FEB_MAR), acct, "feb_mar.csv", FEB_MAR.encode())
    # Feb 3 has 2 coffees stored and 3 in the new file -> 1 new; DEWA is a dup; salary is new.
    assert (r2.added, r2.skipped) == (2, 3)
    assert store.count() == 7


def test_same_file_twice_is_detected(store, acct):
    store.import_transactions(frame(JAN_FEB), acct, "a.csv", JAN_FEB.encode())
    r = store.import_transactions(frame(JAN_FEB), acct, "a-copy.csv", JAN_FEB.encode())
    assert r.already_imported and r.added == 0
    assert len(store.imports()) == 1


def test_accounts_are_independent(store, acct):
    other = store.get_or_create_account("Credit card")
    store.import_transactions(frame(JAN_FEB), acct)
    r = store.import_transactions(frame(JAN_FEB), other)
    assert r.added == 5
    assert len(store.transactions(account_ids=[other])) == 5


def test_bank_ids_used_when_valid():
    df = frame("TransferWise ID,Date,Amount,Description\nTW-1,2025-01-01,-15,CAFE\nTW-2,2025-01-01,-15,CAFE\n")
    keyed, method = assign_dedup_keys(df)
    assert method == "bank transaction ID"
    assert keyed["dedup_key"].tolist() == ["id:TW-1", "id:TW-2"]


def test_bad_bank_ids_fall_back_to_hash():
    df = frame("Transaction ID,Date,Amount,Description\n0,2025-01-01,-15,CAFE\n0,2025-01-02,-9,BUS\n")
    _, method = assign_dedup_keys(df)
    assert method.startswith("date + amount + description")


def test_balance_distinguishes_identical_rows(store, acct):
    a = "Date,Description,Amount,Balance\n2025-01-01,CAFE,-15,485\n2025-01-01,CAFE,-15,470\n"
    b = "Date,Description,Amount,Balance\n2025-01-01,CAFE,-15,470\n2025-01-01,CAFE,-15,455\n"
    store.import_transactions(frame(a), acct)
    r = store.import_transactions(frame(b), acct)
    assert "balance" in r.dedup_method
    assert (r.added, r.skipped) == (1, 1)


def test_time_from_timestamp_column(store, acct):
    csv = ("Type,Started Date,Description,Amount,Balance\n"
           "CARD_PAYMENT,2025-01-05 09:10:11,CAFE,-15,100\n"
           "CARD_PAYMENT,2025-01-05 17:45:00,CAFE,-15,85\n")
    df = frame(csv)
    assert df["time"].tolist() == ["09:10:11", "17:45:00"]
    store.import_transactions(df, acct)
    assert store.transactions()["time"].tolist() == ["09:10:11", "17:45:00"]


def test_date_range_query(store, acct):
    store.import_transactions(frame(JAN_FEB), acct)
    assert len(store.transactions("2025-02-01", "2025-02-28")) == 3
    assert store.date_bounds() == (pd.Timestamp("2025-01-10").date(), pd.Timestamp("2025-02-20").date())


def test_delete_import(store, acct):
    r1 = store.import_transactions(frame(JAN_FEB), acct)
    store.import_transactions(frame(FEB_MAR), acct)
    assert store.delete_import(r1.import_id) == 5
    assert store.count() == 2
    assert len(store.imports()) == 1


def test_corrections_survive_recategorize(store, acct):
    store.import_transactions(frame(JAN_FEB), acct)
    tx = store.transactions()
    carrefour = int(tx.loc[tx["description"] == "CARREFOUR MOE", "id"].item())
    store.set_categories({carrefour: "Shopping"})
    store.recategorize(CAT)
    tx = store.transactions()
    row = tx.loc[tx["id"] == carrefour].iloc[0]
    assert row["category"] == "Shopping" and row["user_corrected"] and row["source"] == "correction"


def test_missing_dates_rejected(store, acct):
    df = frame("Date,Description,Amount\nnot-a-date,CAFE,-15\n")
    with pytest.raises(ValueError, match="no valid date"):
        store.import_transactions(df, acct)

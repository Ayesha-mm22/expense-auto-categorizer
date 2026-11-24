import io

import pytest

from spendsense.ingest import detect_mapping, load_transactions, parse_amount


@pytest.mark.parametrize("raw, expected", [
    ("-1,234.50", -1234.50),
    ("(45.00)", -45.0),
    ("AED 32.00", 32.0),
    ("12.50 DR", -12.5),
    ("12.50 CR", 12.5),
    ("1.234,56", 1234.56),
    (10, 10.0),
])
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == pytest.approx(expected)


def test_signed_amount_csv():
    csv = "Transaction Date,Narrative,Amount\n13/03/2025,CARREFOUR MOE,-245.50\n14/03/2025,SALARY,18500\n"
    df = load_transactions(io.StringIO(csv))
    assert list(df.columns[:3]) == ["date", "description", "amount"]
    assert df["amount"].tolist() == [-245.5, 18500.0]
    assert df["date"].iloc[0].day == 13  # day-first format detected


def test_debit_credit_columns():
    csv = "Date;Details;Withdrawal;Deposit\n2025-03-01;NETFLIX;39.99;\n2025-03-02;REFUND;;20\n"
    df = load_transactions(io.BytesIO(csv.encode()))
    assert df["amount"].tolist() == [-39.99, 20.0]


def test_explicit_mapping_and_missing_columns():
    csv = "when,what,how much\n2025-01-01,UBER,-10\n"
    df = load_transactions(io.StringIO(csv), {"date": "when", "description": "what", "amount": "how much"})
    assert df["amount"].iloc[0] == -10
    with pytest.raises(ValueError):
        load_transactions(io.StringIO("a,b\n1,2\n"))


def test_optional_fields_detected():
    wise = ('"TransferWise ID",Date,Amount,Currency,Description,"Running Balance"\n'
            "TRANSFER-1,05-01-2025,-15.00,AED,Card transaction CAFE,485.00\n")
    df = load_transactions(io.StringIO(wise))
    assert df.loc[0, "txn_id"] == "TRANSFER-1" and df.loc[0, "balance"] == 485.0
    monzo = "Transaction ID,Date,Time,Name,Amount\ntx_1,05/01/2025,14:32:05,Cafe,-15\n"
    df = load_transactions(io.StringIO(monzo))
    assert df.loc[0, "time"] == "14:32:05" and df.loc[0, "txn_id"] == "tx_1"


def test_real_bank_layouts():
    starling = ("Date,Counter Party,Reference,Type,Amount (GBP),Balance (GBP)\n"
                "05/01/2025,Citybus,TICKET,CONTACTLESS,-15.5,480.1\n")
    df = load_transactions(io.StringIO(starling), dayfirst=True)
    assert df.loc[0, "description"] == "Citybus"
    assert df.loc[0, "date"].month == 1 and df.loc[0, "balance"] == 480.1
    barclays = ("Number,Date,Account,Amount,Subcategory,Memo\n"
                "0,01/08/2025,20-00-00 1234,-12,Contactless,TESCO STORES\n")
    df = load_transactions(io.StringIO(barclays), dayfirst=True)
    assert df.loc[0, "description"] == "TESCO STORES"
    assert "category" not in df.columns  # "Subcategory" is a payment type, not ours
    assert df.loc[0, "date"].month == 8


def test_mapping_none_disables_field():
    csv = "Date,Description,Amount,Balance\n2025-01-01,CAFE,-15,485\n"
    assert "balance" not in load_transactions(io.StringIO(csv), {"balance": None}).columns


def test_detect_mapping():
    m = detect_mapping(["Posting Date", "Description", "Debit", "Credit", "Balance"])
    assert m == {"date": "Posting Date", "description": "Description", "debit": "Debit", "credit": "Credit",
                 "balance": "Balance"}

"""CSV loading with flexible column mapping.

Every bank exports CSVs differently. `load_transactions` produces a standard
frame with columns ``date`` (datetime), ``description`` (str) and ``amount``
(float, negative = money out, positive = money in), plus ``category`` if the
file already has labels.

Column names are auto-detected; pass an explicit ``mapping`` to override, e.g.
``{"date": "Txn Date", "description": "Narrative", "amount": "Value"}`` or, for
banks with separate debit/credit columns,
``{"date": "Date", "description": "Details", "debit": "Withdrawal", "credit": "Deposit"}``.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import IO

import pandas as pd

STANDARD_COLUMNS = ["date", "description", "amount"]

_CANDIDATES: dict[str, list[str]] = {
    "date": ["date", "transaction date", "txn date", "posting date", "posted date",
             "value date", "booking date", "trans date", "started date", "completed date",
             "created"],
    "description": ["description", "details", "narrative", "narration", "memo",
                   "transaction details", "particulars", "counter party", "counterparty",
                   "merchant", "payee", "name", "transaction description", "reference"],
    "amount": ["amount", "value", "transaction amount", "amt", "amount (aed)",
               "amount (usd)", "amount (eur)", "amount (gbp)"],
    "debit": ["debit", "withdrawal", "withdrawals", "money out", "paid out", "debit amount", "dr"],
    "credit": ["credit", "deposit", "deposits", "money in", "paid in", "credit amount", "cr"],
    "category": ["category", "label"],
    # Optional fields used for duplicate detection when importing into the database.
    "txn_id": ["transaction id", "transferwise id", "fitid", "txn id", "transaction ref",
               "transaction reference", "id"],
    "time": ["time", "transaction time", "txn time"],
    "balance": ["balance", "running balance", "running bal.", "running bal", "balance (aed)",
                "balance (usd)", "balance (eur)", "balance (gbp)", "available balance"],
}

OPTIONAL_FIELDS = ("txn_id", "time", "balance")
# Fields matched by exact column name only (substring matching causes false hits,
# e.g. Barclays' "Subcategory" is a payment type, not a spending category).
_EXACT_ONLY = {"category", "txn_id"}
_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")


def _norm_col(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def detect_mapping(columns: list[str]) -> dict[str, str]:
    """Guess which source column maps to each standard field."""
    normed = {_norm_col(c): c for c in columns}
    mapping: dict[str, str] = {}
    for field, candidates in _CANDIDATES.items():
        for cand in candidates:
            if cand in normed and normed[cand] not in mapping.values():
                mapping[field] = normed[cand]
                break
    # Fallback: substring match for anything still missing.
    for field, candidates in _CANDIDATES.items():
        if field in mapping or field in _EXACT_ONLY:
            continue
        for norm, orig in normed.items():
            if orig in mapping.values():
                continue
            if any(cand in norm for cand in candidates if len(cand) > 3):
                mapping[field] = orig
                break
    return mapping


def parse_amount(value: object) -> float:
    """Parse amounts like '-1,234.50', '(45.00)', 'AED 32.00', '12.5 CR'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return float("nan")
    negative = s.startswith("(") and s.endswith(")")
    upper = s.upper()
    if upper.endswith("DR") or upper.startswith("-") or "-" in s[:3]:
        negative = True
    credit_marker = upper.endswith("CR")
    digits = re.sub(r"[^\d.,]", "", s)
    # Handle European "1.234,56" vs "1,234.56".
    if digits.count(",") and digits.count(".") and digits.rfind(",") > digits.rfind("."):
        digits = digits.replace(".", "").replace(",", ".")
    elif digits.count(",") == 1 and not digits.count(".") and len(digits.split(",")[1]) == 2:
        digits = digits.replace(",", ".")
    else:
        digits = digits.replace(",", "")
    if not digits:
        return float("nan")
    num = float(digits)
    if credit_marker:
        return num
    return -num if negative else num


def standardize(df: pd.DataFrame, mapping: dict[str, str | None] | None = None,
                dayfirst: bool | None = None) -> pd.DataFrame:
    """Convert a raw bank frame into the standard schema.

    ``dayfirst``: True for DD/MM/YYYY, False for MM/DD/YYYY, None to auto-detect
    (only possible when some day is > 12; otherwise month-first is assumed).

    A ``None`` value in ``mapping`` disables a field that auto-detection would
    otherwise pick up (e.g. ``{"balance": None}``).

    Optional output columns, present only when the file has them:
    ``time`` ("HH:MM:SS"), ``balance`` (float) and ``txn_id`` (str).
    """
    merged = {**detect_mapping(list(df.columns)), **(mapping or {})}
    mapping = {k: v for k, v in merged.items() if v}
    if "description" not in mapping:
        raise ValueError(
            f"Could not find a description column in {list(df.columns)}. "
            "Pass mapping={'description': '<column name>'}."
        )
    out = pd.DataFrame(index=df.index)
    time_from_date = None
    if "date" in mapping:
        if dayfirst is None:
            dayfirst = _looks_dayfirst(df[mapping["date"]])
        parsed = pd.to_datetime(df[mapping["date"]], errors="coerce", dayfirst=dayfirst)
        # Some banks (e.g. Revolut) put a full timestamp in the date column.
        if parsed.notna().any() and (parsed.dropna() != parsed.dropna().dt.normalize()).any():
            time_from_date = parsed.dt.strftime("%H:%M:%S").where(parsed.notna(), None)
        out["date"] = parsed.dt.normalize()
    else:
        out["date"] = pd.NaT
    out["description"] = df[mapping["description"]].astype(str).str.strip()

    if "time" in mapping:
        out["time"] = df[mapping["time"]].map(parse_time)
    elif time_from_date is not None:
        out["time"] = time_from_date
    if "balance" in mapping:
        out["balance"] = df[mapping["balance"]].map(parse_amount)
    if "txn_id" in mapping:
        ids = df[mapping["txn_id"]].astype(str).str.strip()
        out["txn_id"] = ids.where(~ids.isin(["", "nan", "None"]), None)

    if "amount" in mapping:
        out["amount"] = df[mapping["amount"]].map(parse_amount)
    elif "debit" in mapping or "credit" in mapping:
        debit = df[mapping["debit"]].map(parse_amount).abs().fillna(0) if "debit" in mapping else 0
        credit = df[mapping["credit"]].map(parse_amount).abs().fillna(0) if "credit" in mapping else 0
        out["amount"] = credit - debit
    else:
        raise ValueError(
            "Could not find an amount column (or debit/credit columns). "
            "Pass mapping={'amount': '<column name>'}."
        )

    if "category" in mapping:
        out["category"] = df[mapping["category"]]
    for extra in ("merchant",):
        if extra in df.columns and extra not in out.columns:
            out[extra] = df[extra]

    out = out[out["description"].ne("") & out["description"].ne("nan")]
    return out.reset_index(drop=True)


def parse_time(value: object) -> str | None:
    """Parse '14:32', '14:32:05' or '2024-03-12T14:32:05Z' into 'HH:MM:SS'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    m = _TIME_RE.search(str(value))
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    return f"{h:02d}:{mi:02d}:{s:02d}" if h < 24 and mi < 60 and s < 60 else None


def _looks_dayfirst(series: pd.Series) -> bool:
    """Heuristic: if any 'a/b/...' date has a > 12, the format is day-first."""
    for s in series.dropna().astype(str):
        m = re.match(r"^\s*(\d{1,2})[/\-.](\d{1,2})[/\-.]\d{2,4}", s)
        if m:
            if int(m.group(1)) > 12:
                return True
            if int(m.group(2)) > 12:
                return False
    return False


def load_transactions(
    source: str | Path | IO[bytes] | IO[str],
    mapping: dict[str, str | None] | None = None,
    dayfirst: bool | None = None,
) -> pd.DataFrame:
    """Load a bank CSV (path or file-like object) into the standard schema."""
    if isinstance(source, (str, Path)):
        raw = pd.read_csv(source, sep=None, engine="python")
    else:
        data = source.read()
        if isinstance(data, bytes):
            data = data.decode("utf-8-sig", errors="replace")
        raw = pd.read_csv(io.StringIO(data), sep=None, engine="python")
    raw.columns = [str(c).strip() for c in raw.columns]
    return standardize(raw, mapping, dayfirst)

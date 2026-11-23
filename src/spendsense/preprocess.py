"""Text normalization for noisy bank transaction descriptions.

Bank descriptions mix the merchant name with noise: terminal IDs, masked card
numbers, dates, reference codes, phone numbers and URLs. We strip the noise so
that both the rules and the ML model see something close to the merchant name.

Example:
    >>> normalize("POS 4421 CARREFOUR MOE 12/03")
    'carrefour moe'
    >>> normalize("NETFLIX.COM 866-579-7172")
    'netflix'
"""

from __future__ import annotations

import re

import pandas as pd

# Transaction-type prefixes and boilerplate words that carry no merchant info.
_NOISE_WORDS = {
    "pos", "purchase", "debit", "credit", "card", "visa", "mastercard", "mc",
    "contactless", "cnp", "atm", "online", "payment", "pmt", "txn", "trx",
    "ref", "refno", "auth", "id", "no", "nr", "www", "com", "net", "org",
    "ae", "uk", "co", "inc", "ltd", "llc", "help", "dd", "ach", "eft",
    "recurring", "intl", "international", "fx", "aed", "usd", "eur", "gbp",
}

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # URLs and e-mail addresses -> keep the main domain word only.
    (re.compile(r"https?://", re.I), " "),
    (re.compile(r"\S+@\S+"), " "),
    # Masked card numbers: XXXX1234, ****1234, 4421********1234.
    (re.compile(r"[x*#]{2,}\d*|\d+[x*#]{2,}\d*", re.I), " "),
    # Dates: 12/03, 12-03-2024, 2024-03-12, 12.03.24.
    (re.compile(r"\b\d{1,4}[/\-.]\d{1,2}(?:[/\-.]\d{2,4})?\b"), " "),
    # Times: 14:32, 14:32:05.
    (re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"), " "),
    # Phone numbers: 866-579-7172, +971 4 123 4567.
    (re.compile(r"\+?\d[\d\- ]{6,}\d"), " "),
    # Asterisk-separated processor codes: "UBER *TRIP", "SQ *COFFEE".
    (re.compile(r"\*"), " "),
    # Any token containing a digit (reference codes, store numbers, terminal IDs).
    (re.compile(r"\b\w*\d\w*\b"), " "),
    # Punctuation -> space.
    (re.compile(r"[^\w\s&]"), " "),
    (re.compile(r"_"), " "),
]

_WS = re.compile(r"\s+")


def normalize(text: object) -> str:
    """Return a lowercase, noise-free version of a transaction description."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text).lower()
    for pattern, repl in _PATTERNS:
        s = pattern.sub(repl, s)
    tokens = [t for t in _WS.split(s) if t and t not in _NOISE_WORDS and len(t) > 1]
    return " ".join(tokens)


def amount_tokens(amount: float | None) -> str:
    """Encode amount sign and magnitude as pseudo-words the model can learn from.

    Income is almost always a credit (positive), rent is large, coffee is small.
    Feeding this as text keeps the model a single text pipeline.
    """
    if amount is None or pd.isna(amount):
        return ""
    sign = "__credit__" if amount > 0 else "__debit__"
    a = abs(float(amount))
    if a < 20:
        size = "__amt_xs__"
    elif a < 100:
        size = "__amt_s__"
    elif a < 500:
        size = "__amt_m__"
    elif a < 2000:
        size = "__amt_l__"
    else:
        size = "__amt_xl__"
    return f"{sign} {size}"


def model_text(description: object, amount: float | None = None) -> str:
    """Build the string fed to the ML model: normalized text + amount tokens."""
    return f"{normalize(description)} {amount_tokens(amount)}".strip()


def add_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add `clean_description` and `model_text` columns to a standardized frame."""
    out = df.copy()
    out["clean_description"] = out["description"].map(normalize)
    amounts = out["amount"] if "amount" in out else pd.Series([None] * len(out), index=out.index)
    out["model_text"] = [model_text(d, a) for d, a in zip(out["description"], amounts)]
    return out

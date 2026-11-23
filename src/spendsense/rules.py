"""Keyword/regex rules: the baseline categorizer.

Rules are precise but brittle: they only know the merchants and words listed
here. In the hybrid pipeline they run first, and the ML model handles anything
they don't match.
"""

from __future__ import annotations

import re

import pandas as pd

from .preprocess import normalize

# Order matters: the first matching category wins. Keywords match whole words
# (or word prefixes when they end with "*") in the *normalized* description.
RULES: dict[str, list[str]] = {
    "Income": ["salary", "payroll", "wages", "wps", "dividend", "interest credit", "refund",
               "cashback", "bonus"],
    "Transfers": ["trf", "transfer", "tfr", "remittance", "western union", "wise", "zelle",
                  "venmo", "paypal transfer", "own account", "neft", "imps"],
    "Rent/Housing": ["rent", "landlord", "ejari", "property management", "real estate",
                     "maintenance fee", "service charge", "mortgage", "dubizzle property"],
    "Utilities": ["dewa", "sewa", "addc", "etisalat", "e&", "du", "electricity", "water bill",
                  "gas bill", "internet", "broadband", "mobile bill", "telecom", "empower",
                  "virgin mobile"],
    "Groceries": ["carrefour", "lulu", "spinneys", "waitrose", "choithrams", "union coop",
                  "grandiose", "supermarket", "hypermarket", "grocery", "groceries", "aldi",
                  "lidl", "tesco", "kroger", "walmart", "costco", "instashop"],
    "Dining": ["restaurant", "cafe", "coffee", "starbucks", "costa", "mcdonald*", "kfc",
               "burger", "pizza", "shawarma", "talabat", "deliveroo", "zomato", "noon food",
               "subway", "tim hortons", "dominos", "bakery"],
    "Transport": ["uber", "careem", "rta", "salik", "nol", "taxi", "metro", "parking",
                  "petrol", "fuel", "enoc", "adnoc", "eppco", "shell", "lyft", "bolt"],
    "Travel": ["emirates", "etihad", "flydubai", "air arabia", "airline*", "airways", "hotel",
               "booking", "airbnb", "expedia", "marriott", "hilton", "agoda", "skyscanner"],
    "Entertainment & Subscriptions": ["netflix", "spotify", "youtube", "disney", "osn",
                                      "shahid", "apple com bill", "itunes", "playstation",
                                      "xbox", "steam", "cinema", "vox", "reel", "anghami",
                                      "prime video", "chatgpt", "openai"],
    "Health": ["pharmacy", "aster", "boots", "life pharmacy", "clinic", "hospital", "medical",
               "dental", "dentist", "mediclinic", "nmc", "gym", "fitness"],
    "Education": ["school", "university", "college", "tuition", "udemy", "coursera",
                  "academy", "books", "kinokuniya", "magrudy*", "edx"],
    "Shopping": ["amazon", "noon", "namshi", "ikea", "zara", "h&m", "sharaf dg", "jumbo",
                 "centrepoint", "max fashion", "shein", "ace hardware", "virgin megastore",
                 "mall", "electronics"],
}


def _compile(keyword: str) -> re.Pattern[str]:
    if keyword.endswith("*"):
        return re.compile(r"\b" + re.escape(keyword[:-1]))
    return re.compile(r"(?<![\w&])" + re.escape(keyword) + r"(?![\w&])")


_COMPILED: list[tuple[str, list[re.Pattern[str]]]] = [
    (cat, [_compile(k) for k in kws]) for cat, kws in RULES.items()
]


def match_rule(description: str, already_clean: bool = False) -> str | None:
    """Return the category of the first matching rule, or None."""
    text = description if already_clean else normalize(description)
    if not text:
        return None
    for category, patterns in _COMPILED:
        if any(p.search(text) for p in patterns):
            return category
    return None


def predict_rules(descriptions: pd.Series | list[str], fallback: str | None = "Other") -> list[str | None]:
    """Categorize descriptions with rules only. Unmatched rows get ``fallback``."""
    return [match_rule(d) or fallback for d in descriptions]

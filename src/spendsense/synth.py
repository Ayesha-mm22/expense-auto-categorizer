"""Synthetic transaction generator.

Produces realistic-looking, noisy bank descriptions with ground-truth labels so
anyone can try SpendSense without real data. Each category has a few well-known
"brand" merchants plus many procedurally generated local merchants
("GOLDEN PALM CAFE", "AL NOOR MINI MART", ...). The generated merchants are
what make the unseen-merchant evaluation meaningful: a model has to generalize
from words like "cafe" or "mart" instead of memorizing names.

Usage:
    python -m spendsense.synth --rows 5000 --out data/sample/transactions.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CategorySpec:
    brands: list[str]
    suffixes: list[str]          # generic words used to generate local merchants
    amount_range: tuple[float, float]
    weight: float                # relative frequency
    sign: int = -1               # -1 = money out, +1 = money in
    n_generated: int = 25


SPECS: dict[str, CategorySpec] = {
    "Groceries": CategorySpec(
        ["CARREFOUR", "LULU HYPERMARKET", "SPINNEYS", "WAITROSE", "CHOITHRAMS",
         "UNION COOP", "GRANDIOSE", "VIVA SUPERMARKET", "WEST ZONE", "ALDI"],
        ["SUPERMARKET", "MINI MART", "GROCERY", "FRESH MARKET", "BAQALA", "HYPERMARKET",
         "FOODSTUFF TRDG", "VEGETABLES & FRUITS", "BUTCHERY", "ORGANIC FOODS"],
        (8, 450), 18),
    "Dining": CategorySpec(
        ["STARBUCKS", "COSTA COFFEE", "MCDONALDS", "KFC", "TALABAT", "DELIVEROO",
         "SHAKE SHACK", "TIM HORTONS", "PIZZA HUT", "ZOMATO"],
        ["CAFE", "RESTAURANT", "GRILL", "SHAWARMA", "PIZZERIA", "BISTRO", "KITCHEN",
         "COFFEE ROASTERS", "BURGER", "SWEETS", "BAKERY", "TEA HOUSE", "DINER"],
        (12, 320), 20),
    "Transport": CategorySpec(
        ["UBER *TRIP", "CAREEM RIDE", "RTA NOL TOPUP", "SALIK", "ENOC", "ADNOC",
         "EPPCO", "RTA PARKING", "BOLT RIDE", "HALA TAXI"],
        ["PETROL STATION", "FUEL", "CAR WASH", "AUTO SERVICE", "TAXI LLC", "PARKING",
         "TYRES", "GARAGE", "LIMOUSINE", "CAR RENTAL"],
        (5, 280), 14),
    "Utilities": CategorySpec(
        ["DEWA", "ETISALAT", "DU TELECOM", "SEWA", "ADDC", "EMPOWER", "VIRGIN MOBILE",
         "LOOTAH GAS"],
        ["ELECTRICITY", "WATER AUTHORITY", "TELECOM", "INTERNET SERVICES", "GAS SUPPLY",
         "DISTRICT COOLING", "UTILITY BILLS"],
        (80, 900), 6, n_generated=12),
    "Rent/Housing": CategorySpec(
        ["EJARI", "EMAAR COMMUNITY", "NAKHEEL", "BETTERHOMES", "ALLSOPP"],
        ["REAL ESTATE", "PROPERTIES", "PROPERTY MGMT", "HOLIDAY HOMES", "MOVERS",
         "FACILITY MANAGEMENT", "HOME MAINTENANCE", "LANDLORD"],
        (1500, 9000), 3, n_generated=15),
    "Shopping": CategorySpec(
        ["AMAZON.AE", "NOON.COM", "NAMSHI", "IKEA", "ZARA", "H&M", "SHARAF DG",
         "CENTREPOINT", "MAX FASHION", "SHEIN", "ACE HARDWARE", "JUMBO ELECTRONICS"],
        ["FASHION", "BOUTIQUE", "ELECTRONICS", "TRADING LLC", "FURNITURE", "GIFTS",
         "PERFUMES", "FOOTWEAR", "MOBILE PHONES", "HOME CENTRE", "OPTICS", "TOYS"],
        (15, 1500), 14),
    "Entertainment & Subscriptions": CategorySpec(
        ["NETFLIX.COM", "SPOTIFY", "YOUTUBE PREMIUM", "DISNEY PLUS", "OSN+", "SHAHID",
         "APPLE.COM/BILL", "PLAYSTATION NETWORK", "STEAM GAMES", "VOX CINEMAS",
         "ANGHAMI", "PRIME VIDEO", "OPENAI *CHATGPT"],
        ["CINEMAS", "GAMING", "BOWLING", "ENTERTAINMENT", "THEME PARK", "KARAOKE",
         "ESCAPE ROOM", "STREAMING", "TICKETS", "AMUSEMENT"],
        (10, 250), 9),
    "Health": CategorySpec(
        ["ASTER PHARMACY", "LIFE PHARMACY", "BOOTS", "MEDICLINIC", "NMC HOSPITAL",
         "FITNESS FIRST", "GOLDS GYM"],
        ["PHARMACY", "MEDICAL CENTRE", "CLINIC", "DENTAL", "HOSPITAL", "OPTICIANS",
         "PHYSIOTHERAPY", "DIAGNOSTICS", "GYM", "FITNESS", "YOGA STUDIO", "LAB"],
        (20, 900), 6),
    "Education": CategorySpec(
        ["UDEMY", "COURSERA", "KINOKUNIYA", "MAGRUDYS", "EDX", "GEMS EDUCATION",
         "DUOLINGO"],
        ["SCHOOL", "ACADEMY", "INSTITUTE", "TRAINING CENTRE", "LEARNING", "TUITION",
         "BOOKSHOP", "UNIVERSITY", "NURSERY", "LANGUAGE CENTER"],
        (30, 6000), 4),
    "Travel": CategorySpec(
        ["EMIRATES AIRLINE", "ETIHAD AIRWAYS", "FLYDUBAI", "AIR ARABIA", "BOOKING.COM",
         "AIRBNB", "EXPEDIA", "MARRIOTT", "HILTON", "AGODA"],
        ["HOTEL", "RESORT", "TRAVEL & TOURS", "AIRWAYS", "TOURISM", "SUITES",
         "TRAVEL AGENCY", "HOSTEL", "DESERT SAFARI", "HOTEL APARTMENTS"],
        (150, 4500), 4),
    "Transfers": CategorySpec(
        [], [], (50, 5000), 6, n_generated=0),
    "Income": CategorySpec(
        [], [], (3000, 25000), 3, sign=+1, n_generated=0),
    "Other": CategorySpec(
        ["ATM WITHDRAWAL", "BANK CHARGES", "ANNUAL FEE", "LATE PAYMENT FEE",
         "VAT ON CHARGES", "GOVT SERVICES", "AMER CENTRE", "TASHEEL", "POST OFFICE"],
        ["LAUNDRY", "TAILORING", "SALON", "BARBERSHOP", "CHARITY", "DRY CLEANING",
         "TYPING CENTRE", "KEY CUTTING", "PET CARE"],
        (5, 800), 5, n_generated=15),
}

_NAME_A = ["AL NOOR", "GOLDEN", "BLUE", "SILVER", "ROYAL", "GREEN", "SUNRISE", "AL MADINA",
           "DESERT", "OCEAN", "PEARL", "CITY", "STAR", "AL BARSHA", "MARINA", "PALM", "CEDAR",
           "LOTUS", "ORCHID", "AL WAHA", "CRYSTAL", "URBAN", "HAPPY", "PRIME", "NEW",
           "AL SAFA", "OASIS", "FALCON", "JADE", "EMERALD", "MAPLE", "ATLAS", "NOVA",
           "BRIGHT", "AL KHAIL", "HARBOUR", "SKYLINE", "AL FAJR", "TULIP", "SAPPHIRE"]
_NAME_B = ["", "", "", "STAR", "LEAF", "TREE", "GATE", "WAY", "POINT", "STONE", "BAY",
           "HILLS", "LIGHT", "MOON", "WAVE", "ROSE", "SPRING", "BRIDGE", "CORNER", "VALLEY"]
_EMIRATES = ["DUBAI", "ABU DHABI", "SHARJAH", "AJMAN", "AE", "DXB", "AUH", ""]
_PEOPLE = ["AHMED K", "SARA M", "JOHN D", "FATIMA A", "RAVI P", "MARIA L", "OMAR H",
           "PRIYA S", "ALI R", "LINA B", "JAMES T", "AISHA N", "MOHAMMED S", "NOOR F",
           "DAVID W", "HASSAN Y", "ELENA V", "ZAINAB Q", "ARJUN N", "CHEN L"]
_EMPLOYERS = ["ACME TECH FZ LLC", "GULF TRADING CO", "EMIRATES NBD", "DUBAI HOLDING",
              "NOVA SOLUTIONS", "AL FUTTAIM", "MAJID AL FUTTAIM", "BRIGHT MEDIA FZE"]


def _generated_names(rng: np.random.Generator, spec: CategorySpec, used: set[str]) -> list[str]:
    names: list[str] = []
    tries = 0
    while len(names) < spec.n_generated and tries < 5000:
        tries += 1
        b = rng.choice(_NAME_B)
        base = f"{rng.choice(_NAME_A)} {b}".strip()
        name = f"{base} {rng.choice(spec.suffixes)}"
        if name not in used:
            used.add(name)
            names.append(name)
    return names


def build_merchant_pool(seed: int = 42) -> dict[str, list[str]]:
    """Return {category: [merchant names]} — brands plus generated local merchants."""
    rng = np.random.default_rng(seed)
    used: set[str] = set()
    pool: dict[str, list[str]] = {}
    for cat, spec in SPECS.items():
        pool[cat] = list(spec.brands) + _generated_names(rng, spec, used)
    pool["Transfers"] = [f"TRF TO {p}" for p in _PEOPLE] + [
        "OWN ACCOUNT TRANSFER", "WISE TRANSFER", "WESTERN UNION", "AL ANSARI EXCHANGE",
        "LULU EXCHANGE", "IPP TRANSFER", "CC PAYMENT THANK YOU"]
    pool["Income"] = [f"SALARY {e}" for e in _EMPLOYERS] + [
        f"PAYROLL {e}" for e in _EMPLOYERS[:4]] + [
        f"TRF FROM {p}" for p in _PEOPLE[:8]] + ["INTEREST CREDIT", "DIVIDEND PAYMENT",
                                                 "CASHBACK REWARD", "REFUND AMAZON.AE"]
    return pool


def _noisy_description(rng: np.random.Generator, merchant: str, cat: str, date: pd.Timestamp) -> str:
    """Wrap a merchant name in bank-statement noise."""
    city = rng.choice(_EMIRATES)
    style = rng.integers(0, 8)
    term = rng.integers(1000, 9999)
    card = f"XXXX{rng.integers(1000, 9999)}"
    ref = rng.integers(10000, 999999)
    d = date.strftime(rng.choice(["%d/%m", "%d-%m-%Y", "%d%b%y"])).upper()
    if cat in ("Transfers", "Income"):
        return f"{merchant} REF {ref}" if rng.random() < 0.7 else f"{merchant} {d}"
    templates = [
        f"POS {term} {merchant} {city} {d}",
        f"PURCHASE {merchant} {city} CARD {card}",
        f"{merchant} {city}",
        f"{merchant} {term} {d}",
        f"CARD TRANSACTION {merchant} {city} {d}",
        f"CONTACTLESS {merchant} {card}",
        f"{merchant}*{rng.integers(100, 999)} {city}",
        f"ONLINE PMT {merchant} REF {ref}",
    ]
    desc = templates[style]
    # Occasional truncation, like real banks cutting at ~25 chars.
    if rng.random() < 0.1 and len(desc) > 22:
        desc = desc[: rng.integers(18, len(desc))]
    return " ".join(desc.split())


def generate(rows: int = 5000, seed: int = 42, start: str = "2025-01-01",
             months: int = 12, ambiguity: float = 0.02) -> pd.DataFrame:
    """Generate a labeled synthetic transaction frame.

    Columns: date, description, amount, category, merchant.
    ``ambiguity`` is the fraction of rows whose label is deliberately swapped to a
    plausible alternative (e.g. a hypermarket purchase that was really electronics),
    mimicking real-world label noise.
    """
    rng = np.random.default_rng(seed)
    pool = build_merchant_pool(seed)
    cats = list(SPECS)
    weights = np.array([SPECS[c].weight for c in cats], dtype=float)
    weights /= weights.sum()

    start_ts = pd.Timestamp(start)
    span_days = int((start_ts + pd.DateOffset(months=months) - start_ts).days)

    # Zipf-ish popularity: a few merchants get most transactions.
    merchant_probs = {}
    for c in cats:
        n = len(pool[c])
        p = 1.0 / np.arange(1, n + 1) ** 0.8
        merchant_probs[c] = p / p.sum()

    records = []
    for _ in range(rows):
        cat = rng.choice(cats, p=weights)
        spec = SPECS[cat]
        merchant = pool[cat][rng.choice(len(pool[cat]), p=merchant_probs[cat])]
        date = start_ts + pd.Timedelta(days=int(rng.integers(0, span_days)))
        lo, hi = spec.amount_range
        amount = float(np.round(np.exp(rng.uniform(np.log(lo), np.log(hi))), 2))
        sign = spec.sign
        if merchant.startswith("REFUND") or merchant.startswith("CASHBACK"):
            amount = float(np.round(rng.uniform(5, 400), 2))
        if merchant.startswith("TRF FROM"):
            amount = float(np.round(rng.uniform(50, 3000), 2))
        label = cat
        if rng.random() < ambiguity:
            label = {"Groceries": "Shopping", "Shopping": "Groceries", "Dining": "Groceries",
                     "Transport": "Travel", "Travel": "Transport", "Health": "Shopping"}.get(cat, cat)
        records.append({
            "date": date.date().isoformat(),
            "description": _noisy_description(rng, merchant, cat, date),
            "amount": sign * amount,
            "category": label,
            "merchant": merchant,
        })

    # Monthly salary and rent, so the dashboard looks like a real person's account.
    for m in range(months):
        month_start = start_ts + pd.DateOffset(months=m)
        records.append({
            "date": (month_start + pd.Timedelta(days=24)).date().isoformat(),
            "description": f"SALARY {_EMPLOYERS[0]} REF {rng.integers(10000, 99999)}",
            "amount": 18500.0, "category": "Income", "merchant": f"SALARY {_EMPLOYERS[0]}",
        })
        records.append({
            "date": (month_start + pd.Timedelta(days=1)).date().isoformat(),
            "description": f"STANDING ORDER BETTERHOMES RENT {rng.integers(100, 999)}",
            "amount": -6250.0, "category": "Rent/Housing", "merchant": "BETTERHOMES",
        })

    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic bank transactions.")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--out", default="data/sample/transactions.csv")
    args = parser.parse_args(argv)

    df = generate(args.rows, args.seed, args.start, args.months)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} transactions to {out}")
    print(df["category"].value_counts().to_string())


if __name__ == "__main__":
    main()

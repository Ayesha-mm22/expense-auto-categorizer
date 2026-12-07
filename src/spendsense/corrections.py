"""Storage for user corrections (the human-in-the-loop part).

Corrections are appended to a local CSV and merged into the training data on the
next retrain. Later corrections for the same description override earlier ones.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .preprocess import normalize

DEFAULT_PATH = Path("data/user/corrections.csv")
COLUMNS = ["date", "description", "amount", "category"]


def load_corrections(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    return df[[c for c in COLUMNS if c in df.columns]]


def save_corrections(rows: pd.DataFrame, path: str | Path = DEFAULT_PATH) -> int:
    """Append corrected rows (must contain description, amount, category). Returns count."""
    if rows.empty:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = rows.reindex(columns=COLUMNS).copy()
    existing = load_corrections(path)
    combined = pd.concat([existing, new], ignore_index=True)
    combined["_key"] = combined["description"].map(normalize)
    combined = combined.drop_duplicates("_key", keep="last").drop(columns="_key")
    combined.to_csv(path, index=False)
    return len(new)


def reassign_category(old: str, new: str, path: str | Path = DEFAULT_PATH) -> int:
    """Change saved corrections from category ``old`` to ``new``. Returns rows changed."""
    path = Path(path)
    df = load_corrections(path)
    mask = df["category"] == old
    if mask.any():
        df.loc[mask, "category"] = new
        df.to_csv(path, index=False)
    return int(mask.sum())


def correction_lookup(path: str | Path = DEFAULT_PATH) -> dict[str, str]:
    """Map normalized description -> user-chosen category (exact-match memory)."""
    df = load_corrections(path)
    return {normalize(d): c for d, c in zip(df["description"], df["category"])}

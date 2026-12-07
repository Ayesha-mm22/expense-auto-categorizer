"""Local SQLite store for imported transactions.

Lets a user import several bank statements over time (even overlapping ones)
and browse their whole history by date range. Everything stays in one local
file, ``data/user/spendsense.db`` by default.

Duplicate detection
-------------------
Banks rarely give a reliable unique ID, so each row gets a ``dedup_key`` built
from the strongest information the file has:

1. The bank's transaction ID (Wise, Monzo, OFX FITID), if every row in the file
   has one and they are unique within the file. Files whose "IDs" repeat or are
   all zeros fall through to step 2.
2. Otherwise a hash of date + amount + description, plus the time and running
   balance when the file has them. The balance after each row tells two
   identical same-day purchases apart.

On top of the key, ``occurrence`` numbers identical rows within one file
(0, 1, 2, ...). ``UNIQUE(account_id, dedup_key, occurrence)`` then means that
re-importing an overlapping statement adds only rows the database doesn't
already have: if the database holds two identical "CAFE 15.00 on 3 March"
rows and the new file has three, exactly one is added.
"""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

from .preprocess import normalize

DEFAULT_PATH = Path("data/user/spendsense.db")
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS imports (
    id            INTEGER PRIMARY KEY,
    account_id    INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    filename      TEXT,
    file_hash     TEXT,
    imported_at   TEXT NOT NULL,
    rows_in_file  INTEGER NOT NULL,
    rows_added    INTEGER NOT NULL,
    rows_skipped  INTEGER NOT NULL,
    dedup_method  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transactions (
    id              INTEGER PRIMARY KEY,
    account_id      INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    import_id       INTEGER REFERENCES imports(id) ON DELETE CASCADE,
    date            TEXT NOT NULL,            -- YYYY-MM-DD
    time            TEXT,                     -- HH:MM:SS, if the bank provides it
    description     TEXT NOT NULL,
    amount          REAL NOT NULL,
    balance         REAL,
    bank_txn_id     TEXT,
    dedup_key       TEXT NOT NULL,
    occurrence      INTEGER NOT NULL DEFAULT 0,
    category        TEXT,
    confidence      REAL,
    source          TEXT,
    needs_review    INTEGER NOT NULL DEFAULT 0,
    user_corrected  INTEGER NOT NULL DEFAULT 0,
    UNIQUE (account_id, dedup_key, occurrence)
);
CREATE INDEX IF NOT EXISTS ix_transactions_date ON transactions(date);
CREATE INDEX IF NOT EXISTS ix_transactions_import ON transactions(import_id);
"""


@dataclass
class ImportResult:
    import_id: int | None
    rows_in_file: int
    added: int
    skipped: int
    dedup_method: str
    already_imported: bool = False

    @property
    def message(self) -> str:
        if self.already_imported:
            return "This exact file was already imported into this account; nothing added."
        return (f"Imported {self.added:,} new transaction(s); skipped {self.skipped:,} "
                f"duplicate(s). Duplicate check used: {self.dedup_method}.")


# ----------------------------------------------------------------------------- dedup
def _canon_text(s: object) -> str:
    return " ".join(str(s).upper().split())


def _valid_ids(df: pd.DataFrame) -> bool:
    if "txn_id" not in df.columns:
        return False
    ids = df["txn_id"]
    if ids.isna().any():
        return False
    ids = ids.astype(str).str.strip()
    if ids.eq("").any() or ids.str.fullmatch(r"0+").any():
        return False
    return ids.is_unique


def assign_dedup_keys(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Add ``dedup_key`` and ``occurrence`` columns. Returns (frame, method description)."""
    out = df.copy()
    if _valid_ids(out):
        out["dedup_key"] = "id:" + out["txn_id"].astype(str).str.strip()
        method = "bank transaction ID"
    else:
        parts = (pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
                 + "|" + out["amount"].round(2).map(lambda a: f"{a:.2f}")
                 + "|" + out["description"].map(_canon_text))
        used = ["date", "amount", "description"]
        if "time" in out.columns and out["time"].notna().any():
            parts = parts + "|" + out["time"].fillna("")
            used.append("time")
        if "balance" in out.columns and out["balance"].notna().any():
            parts = parts + "|" + out["balance"].map(lambda b: "" if pd.isna(b) else f"{b:.2f}")
            used.append("balance")
        out["dedup_key"] = "h:" + parts.map(lambda s: hashlib.sha1(s.encode()).hexdigest()[:24])
        method = " + ".join(used)
    out["occurrence"] = out.groupby("dedup_key").cumcount()
    return out, method


# ----------------------------------------------------------------------------- store
class Store:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)
            c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:  # commit on success, roll back on error
                yield conn

    # --- accounts -------------------------------------------------------------
    def accounts(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query(
                "SELECT a.id, a.name, COUNT(t.id) AS transactions, MIN(t.date) AS first_date, "
                "MAX(t.date) AS last_date FROM accounts a LEFT JOIN transactions t "
                "ON t.account_id = a.id GROUP BY a.id ORDER BY a.name", c)

    def get_or_create_account(self, name: str) -> int:
        name = name.strip()
        if not name:
            raise ValueError("Account name can't be empty.")
        with self._conn() as c:
            row = c.execute("SELECT id FROM accounts WHERE name = ?", (name,)).fetchone()
            if row:
                return row[0]
            return c.execute("INSERT INTO accounts (name, created_at) VALUES (?, ?)",
                             (name, _now())).lastrowid

    def delete_account(self, account_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM accounts WHERE id = ?", (account_id,))

    # --- imports --------------------------------------------------------------
    def import_transactions(self, df: pd.DataFrame, account_id: int, filename: str = "",
                            file_bytes: bytes | None = None) -> ImportResult:
        """Insert categorized transactions, skipping ones already stored.

        ``df`` is the output of :meth:`spendsense.predict.Categorizer.predict`
        (needs date, description, amount, category, confidence, source, needs_review;
        time, balance and txn_id are used if present).
        """
        file_hash = hashlib.sha256(file_bytes).hexdigest() if file_bytes else None
        if df["date"].isna().any():
            raise ValueError(f"{int(df['date'].isna().sum())} row(s) have no valid date. "
                             "Check the Date column mapping.")
        keyed, method = assign_dedup_keys(df)

        with self._conn() as c:
            if file_hash and c.execute("SELECT 1 FROM imports WHERE account_id = ? AND file_hash = ?",
                                       (account_id, file_hash)).fetchone():
                return ImportResult(None, len(df), 0, len(df), method, already_imported=True)
            import_id = c.execute(
                "INSERT INTO imports (account_id, filename, file_hash, imported_at, rows_in_file, "
                "rows_added, rows_skipped, dedup_method) VALUES (?, ?, ?, ?, ?, 0, 0, ?)",
                (account_id, filename, file_hash, _now(), len(df), method)).lastrowid
            before = c.total_changes
            c.executemany(
                "INSERT OR IGNORE INTO transactions (account_id, import_id, date, time, description, "
                "amount, balance, bank_txn_id, dedup_key, occurrence, category, confidence, source, "
                "needs_review) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(account_id, import_id, pd.Timestamp(r.date).strftime("%Y-%m-%d"),
                  _opt(getattr(r, "time", None)), r.description, round(float(r.amount), 2),
                  _opt_float(getattr(r, "balance", None)), _opt(getattr(r, "txn_id", None)),
                  r.dedup_key, int(r.occurrence), r.category, float(r.confidence), r.source,
                  int(bool(r.needs_review)))
                 for r in keyed.itertuples(index=False)])
            added = c.total_changes - before
            skipped = len(df) - added
            c.execute("UPDATE imports SET rows_added = ?, rows_skipped = ? WHERE id = ?",
                      (added, skipped, import_id))
        return ImportResult(import_id, len(df), added, skipped, method)

    def imports(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query(
                "SELECT i.id, a.name AS account, i.filename, i.imported_at, i.rows_in_file, "
                "i.rows_added, i.rows_skipped, i.dedup_method, "
                "(SELECT MIN(date) FROM transactions t WHERE t.import_id = i.id) AS first_date, "
                "(SELECT MAX(date) FROM transactions t WHERE t.import_id = i.id) AS last_date "
                "FROM imports i JOIN accounts a ON a.id = i.account_id ORDER BY i.id DESC", c)

    def delete_import(self, import_id: int) -> int:
        """Delete an import and the transactions it added. Returns rows deleted."""
        with self._conn() as c:
            n = c.execute("SELECT COUNT(*) FROM transactions WHERE import_id = ?", (import_id,)).fetchone()[0]
            c.execute("DELETE FROM imports WHERE id = ?", (import_id,))
            return n

    # --- queries --------------------------------------------------------------
    def date_bounds(self) -> tuple[date, date] | None:
        with self._conn() as c:
            lo, hi = c.execute("SELECT MIN(date), MAX(date) FROM transactions").fetchone()
        return (date.fromisoformat(lo), date.fromisoformat(hi)) if lo else None

    def count(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]

    def transactions(self, start: date | str | None = None, end: date | str | None = None,
                     account_ids: list[int] | None = None) -> pd.DataFrame:
        """Transactions in [start, end] (inclusive), optionally for some accounts only."""
        sql = ("SELECT t.id, a.name AS account, t.account_id, t.import_id, t.date, t.time, "
               "t.description, t.amount, t.balance, t.bank_txn_id, t.category, t.confidence, "
               "t.source, t.needs_review, t.user_corrected FROM transactions t "
               "JOIN accounts a ON a.id = t.account_id WHERE 1=1")
        params: list = []
        if start:
            sql += " AND t.date >= ?"
            params.append(str(start))
        if end:
            sql += " AND t.date <= ?"
            params.append(str(end))
        if account_ids:
            sql += f" AND t.account_id IN ({','.join('?' * len(account_ids))})"
            params.extend(account_ids)
        sql += " ORDER BY t.date, t.time, t.id"
        with self._conn() as c:
            df = pd.read_sql_query(sql, c, params=params)
        df["date"] = pd.to_datetime(df["date"])
        df["needs_review"] = df["needs_review"].astype(bool)
        df["user_corrected"] = df["user_corrected"].astype(bool)
        df["clean_description"] = df["description"].map(normalize)
        return df

    # --- categories -----------------------------------------------------------
    def set_categories(self, updates: dict[int, str]) -> int:
        """Apply user corrections {transaction id: category}. They are never overwritten."""
        with self._conn() as c:
            c.executemany(
                "UPDATE transactions SET category = ?, confidence = 1.0, source = 'correction', "
                "needs_review = 0, user_corrected = 1 WHERE id = ?",
                [(cat, int(tid)) for tid, cat in updates.items()])
        return len(updates)

    def reassign_category(self, old: str, new: str) -> int:
        """Move every transaction in category ``old`` to ``new``. Returns rows changed."""
        with self._conn() as c:
            return c.execute("UPDATE transactions SET category = ? WHERE category = ?", (new, old)).rowcount

    def category_counts(self) -> dict[str, int]:
        with self._conn() as c:
            return dict(c.execute("SELECT category, COUNT(*) FROM transactions GROUP BY category").fetchall())

    def recategorize(self, categorizer) -> int:
        """Re-run the categorizer on all rows the user hasn't corrected. Returns rows changed."""
        with self._conn() as c:
            df = pd.read_sql_query(
                "SELECT id, date, description, amount, category FROM transactions "
                "WHERE user_corrected = 0", c)
        if df.empty:
            return 0
        pred = categorizer.predict(df[["date", "description", "amount"]])
        changed = int((pred["category"].to_numpy() != df["category"].to_numpy()).sum())
        with self._conn() as c:
            c.executemany(
                "UPDATE transactions SET category = ?, confidence = ?, source = ?, needs_review = ? "
                "WHERE id = ?",
                [(cat, float(conf), src, int(bool(nr)), int(tid)) for tid, cat, conf, src, nr in
                 zip(df["id"], pred["category"], pred["confidence"], pred["source"], pred["needs_review"])])
        return changed


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _opt(v: object) -> str | None:
    return None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)


def _opt_float(v: object) -> float | None:
    return None if v is None or pd.isna(v) else round(float(v), 2)

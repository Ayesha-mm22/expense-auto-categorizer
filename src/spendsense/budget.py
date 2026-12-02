"""Monthly budget tracking and alerts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path("data/user/budgets.json")
WARN_RATIO = 0.8


@dataclass
class BudgetStatus:
    month: str
    category: str
    spent: float
    limit: float
    ratio: float
    level: str  # "ok" | "warning" | "over"

    @property
    def message(self) -> str:
        if self.level == "over":
            return (f"{self.category}: spent {self.spent:,.2f} of {self.limit:,.2f} "
                    f"({self.ratio:.0%}), over budget by {self.spent - self.limit:,.2f}")
        if self.level == "warning":
            return f"{self.category}: {self.ratio:.0%} of monthly budget used ({self.spent:,.2f} / {self.limit:,.2f})"
        return f"{self.category}: {self.spent:,.2f} / {self.limit:,.2f}"


NON_SPENDING = frozenset({"Income", "Transfers"})


def monthly_spend(df: pd.DataFrame, non_spending: set[str] | frozenset[str] = NON_SPENDING) -> pd.DataFrame:
    """Spending (positive numbers) per month and category, excluding ``non_spending``."""
    d = df[(df["amount"] < 0) & ~df["category"].isin(list(non_spending))].copy()
    d["month"] = pd.to_datetime(d["date"]).dt.to_period("M").astype(str)
    d["spent"] = -d["amount"]
    return d.groupby(["month", "category"], as_index=False)["spent"].sum()


def check_budgets(df: pd.DataFrame, budgets: dict[str, float], month: str | None = None,
                  warn_ratio: float = WARN_RATIO,
                  non_spending: set[str] | frozenset[str] = NON_SPENDING) -> list[BudgetStatus]:
    """Compare a month's spend against limits. Defaults to the latest month in the data."""
    spend = monthly_spend(df, non_spending)
    if spend.empty:
        return []
    month = month or spend["month"].max()
    this_month = spend[spend["month"] == month].set_index("category")["spent"]
    statuses = []
    for cat, limit in budgets.items():
        if not limit or limit <= 0:
            continue
        spent = float(this_month.get(cat, 0.0))
        ratio = spent / limit
        level = "over" if ratio > 1 else "warning" if ratio >= warn_ratio else "ok"
        statuses.append(BudgetStatus(month, cat, round(spent, 2), float(limit), ratio, level))
    order = {"over": 0, "warning": 1, "ok": 2}
    return sorted(statuses, key=lambda s: (order[s.level], -s.ratio))


def alerts(df: pd.DataFrame, budgets: dict[str, float], month: str | None = None) -> list[BudgetStatus]:
    """Only the statuses that need attention (warning or over)."""
    return [s for s in check_budgets(df, budgets, month) if s.level != "ok"]


def load_budgets(path: str | Path = DEFAULT_PATH) -> dict[str, float]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_budgets(budgets: dict[str, float], path: str | Path = DEFAULT_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: float(v) for k, v in budgets.items() if v}, indent=2), encoding="utf-8")


__all__ = ["BudgetStatus", "monthly_spend", "check_budgets", "alerts", "load_budgets",
           "save_budgets"]

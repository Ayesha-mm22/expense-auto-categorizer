"""User-defined categories.

The 13 built-in categories are fixed. Users can add their own (e.g. "Kids",
"Pets", "Coffee") with optional keywords. Custom categories get predicted in
three ways:

1. **Keywords** act as the user's own rules and are checked *before* the
   built-in rules, so "starbucks" -> "Coffee" beats the built-in Dining rule.
2. **Corrections** into a custom category apply immediately to identical
   transactions (the corrections memory).
3. **Retraining** teaches the ML model the new category from those corrections.

Stored in ``data/user/categories.json``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import CATEGORIES
from .preprocess import normalize

DEFAULT_PATH = Path("data/user/categories.json")
BUILTIN_NON_SPENDING = frozenset({"Income", "Transfers"})
MAX_NAME_LEN = 40


@dataclass
class CustomCategory:
    name: str
    keywords: list[str] = field(default_factory=list)
    is_spending: bool = True


def parse_keywords(text: str | list[str]) -> list[str]:
    """Split a comma/newline-separated keyword string; normalize like descriptions."""
    items = text if isinstance(text, list) else re.split(r"[,\n]", text)
    out: list[str] = []
    for k in items:
        k = normalize(k)
        if k and k not in out:
            out.append(k)
    return out


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w&])" + re.escape(keyword) + r"(?![\w&])")


class CategoryRegistry:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = Path(path)
        self._custom: list[CustomCategory] = []
        self.reload()

    # --- persistence ----------------------------------------------------------
    def reload(self) -> None:
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._custom = [CustomCategory(**c) for c in data.get("custom", [])]
        else:
            self._custom = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"custom": [asdict(c) for c in self._custom]}, indent=2),
                             encoding="utf-8")

    # --- queries --------------------------------------------------------------
    @property
    def custom(self) -> list[CustomCategory]:
        return list(self._custom)

    def all(self) -> list[str]:
        """Built-ins (with 'Other' kept last) followed by custom categories."""
        builtins = [c for c in CATEGORIES if c != "Other"]
        return builtins + [c.name for c in self._custom] + ["Other"]

    def get(self, name: str) -> CustomCategory | None:
        return next((c for c in self._custom if c.name == name), None)

    def is_custom(self, name: str) -> bool:
        return self.get(name) is not None

    def non_spending(self) -> set[str]:
        """Categories excluded from spending totals and budgets."""
        return set(BUILTIN_NON_SPENDING) | {c.name for c in self._custom if not c.is_spending}

    def spending(self) -> list[str]:
        ns = self.non_spending()
        return [c for c in self.all() if c not in ns]

    def rules(self) -> list[tuple[str, list[re.Pattern[str]]]]:
        """User keyword rules, in creation order, for :class:`spendsense.predict.Categorizer`."""
        return [(c.name, [_keyword_pattern(k) for k in c.keywords]) for c in self._custom if c.keywords]

    # --- changes --------------------------------------------------------------
    def _validate_name(self, name: str) -> str:
        name = " ".join(name.split())
        if not name:
            raise ValueError("Category name can't be empty.")
        if len(name) > MAX_NAME_LEN:
            raise ValueError(f"Category name must be at most {MAX_NAME_LEN} characters.")
        if name.lower() in {c.lower() for c in self.all()}:
            raise ValueError(f"A category called '{name}' already exists.")
        return name

    def add(self, name: str, keywords: str | list[str] = "", is_spending: bool = True) -> CustomCategory:
        cat = CustomCategory(self._validate_name(name), parse_keywords(keywords), is_spending)
        self._custom.append(cat)
        self._save()
        return cat

    def update(self, name: str, keywords: str | list[str] | None = None,
               is_spending: bool | None = None) -> CustomCategory:
        cat = self.get(name)
        if cat is None:
            raise ValueError(f"'{name}' is not a custom category (built-in categories can't be edited).")
        if keywords is not None:
            cat.keywords = parse_keywords(keywords)
        if is_spending is not None:
            cat.is_spending = is_spending
        self._save()
        return cat

    def remove(self, name: str) -> None:
        if not self.is_custom(name):
            raise ValueError(f"'{name}' is not a custom category (built-in categories can't be deleted).")
        self._custom = [c for c in self._custom if c.name != name]
        self._save()

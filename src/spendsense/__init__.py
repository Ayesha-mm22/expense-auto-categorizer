"""SpendSense: smart personal expense auto-categorizer."""

__version__ = "0.1.0"

CATEGORIES: list[str] = [
    "Groceries",
    "Dining",
    "Transport",
    "Utilities",
    "Rent/Housing",
    "Shopping",
    "Entertainment & Subscriptions",
    "Health",
    "Education",
    "Travel",
    "Transfers",
    "Income",
    "Other",
]

__all__ = ["CATEGORIES", "__version__"]

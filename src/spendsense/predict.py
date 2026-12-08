"""Hybrid inference: corrections -> your keywords -> built-in rules -> ML model.

Every prediction carries a ``source`` (correction / user_rule / rule / model /
fallback) and a ``confidence``. Rows below ``threshold`` are flagged ``needs_review``.
"""

from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .categories import DEFAULT_PATH as CATEGORIES_PATH
from .categories import CategoryRegistry
from .corrections import DEFAULT_PATH as CORRECTIONS_PATH
from .corrections import correction_lookup
from .preprocess import add_clean_columns
from .rules import match_rule

DEFAULT_MODEL_PATH = Path("models/categorizer.joblib")
DEFAULT_THRESHOLD = 0.6
RULE_CONFIDENCE = 0.95
USER_RULE_CONFIDENCE = 0.97


class Categorizer:
    def __init__(self, pipeline=None, threshold: float = DEFAULT_THRESHOLD,
                 use_rules: bool = True, corrections: dict[str, str] | None = None,
                 user_rules: list[tuple[str, list[re.Pattern[str]]]] | None = None,
                 allowed: set[str] | None = None):
        """
        user_rules: [(category, [compiled keyword patterns])], checked before built-in rules.
        allowed:    if given, the model never predicts a category outside this set
                    (e.g. a custom category deleted after the model was trained).
        """
        self.pipeline = pipeline
        self.threshold = threshold
        self.use_rules = use_rules
        self.allowed = allowed
        self.corrections = {k: v for k, v in (corrections or {}).items() if allowed is None or v in allowed}
        self.user_rules = user_rules or []

    @classmethod
    def load(cls, model_path: str | Path = DEFAULT_MODEL_PATH,
             corrections_path: str | Path | None = CORRECTIONS_PATH,
             categories_path: str | Path | None = CATEGORIES_PATH, **kwargs) -> "Categorizer":
        """Load a trained model (if present), the user's corrections and custom categories."""
        model_path = Path(model_path)
        pipeline = joblib.load(model_path)["pipeline"] if model_path.exists() else None
        corrections = correction_lookup(corrections_path) if corrections_path else {}
        registry = CategoryRegistry(categories_path) if categories_path else None
        return cls(pipeline=pipeline, corrections=corrections,
                   user_rules=registry.rules() if registry else None,
                   allowed=set(registry.all()) if registry else None, **kwargs)

    def _model_proba(self, texts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        proba = self.pipeline.predict_proba(texts)
        classes = self.pipeline.classes_
        if self.allowed is not None:
            mask = np.array([c in self.allowed for c in classes])
            if mask.any():
                proba = proba * mask
                proba = proba / proba.sum(axis=1, keepdims=True).clip(min=1e-12)
        return proba, classes

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add category, confidence, source and needs_review columns."""
        out = add_clean_columns(df)
        n = len(out)
        category = np.full(n, None, dtype=object)
        confidence = np.zeros(n)
        source = np.full(n, "", dtype=object)
        cleaned = out["clean_description"].tolist()

        # 1. The user's own corrections always win.
        for i, clean in enumerate(cleaned):
            if clean in self.corrections:
                category[i], confidence[i], source[i] = self.corrections[clean], 1.0, "correction"

        # 2. The user's keywords for custom categories.
        if self.user_rules:
            for i, clean in enumerate(cleaned):
                if category[i] is None and clean:
                    for cat, patterns in self.user_rules:
                        if any(p.search(clean) for p in patterns):
                            category[i], confidence[i], source[i] = cat, USER_RULE_CONFIDENCE, "user_rule"
                            break

        # 3. Built-in keyword rules.
        if self.use_rules:
            for i, clean in enumerate(cleaned):
                if category[i] is None:
                    cat = match_rule(clean, already_clean=True)
                    if cat:
                        category[i], confidence[i], source[i] = cat, RULE_CONFIDENCE, "rule"

        # 4. ML model for everything else.
        todo = np.array([c is None for c in category])
        if todo.any() and self.pipeline is not None:
            proba, classes = self._model_proba(out.loc[todo, "model_text"])
            best = proba.argmax(axis=1)
            category[todo] = classes[best]
            confidence[todo] = proba[np.arange(len(best)), best]
            source[todo] = "model"

        # 5. Nothing matched and no model: fall back to Other.
        still = np.array([c is None for c in category])
        category[still], confidence[still], source[still] = "Other", 0.0, "fallback"

        out["category"] = category
        out["confidence"] = np.round(confidence, 3)
        out["source"] = source
        out["needs_review"] = out["confidence"] < self.threshold
        return out.drop(columns=["model_text"])

    def top_k(self, df: pd.DataFrame, k: int = 3) -> list[list[tuple[str, float]]]:
        """Top-k model suggestions per row (used in the review queue)."""
        if self.pipeline is None:
            return [[] for _ in range(len(df))]
        proba, classes = self._model_proba(add_clean_columns(df)["model_text"])
        idx = np.argsort(-proba, axis=1)[:, :k]
        return [[(classes[j], float(proba[i, j])) for j in row if proba[i, j] > 0]
                for i, row in enumerate(idx)]

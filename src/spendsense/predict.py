"""Hybrid inference: corrections memory -> keyword rules -> ML model -> confidence.

Every prediction carries a ``source`` (correction / rule / model / fallback) and a
``confidence``. Rows below ``threshold`` are flagged ``needs_review``.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .corrections import DEFAULT_PATH as CORRECTIONS_PATH
from .corrections import correction_lookup
from .preprocess import add_clean_columns
from .rules import match_rule

DEFAULT_MODEL_PATH = Path("models/categorizer.joblib")
DEFAULT_THRESHOLD = 0.6
RULE_CONFIDENCE = 0.95


class Categorizer:
    def __init__(self, pipeline=None, threshold: float = DEFAULT_THRESHOLD,
                 use_rules: bool = True, corrections: dict[str, str] | None = None):
        self.pipeline = pipeline
        self.threshold = threshold
        self.use_rules = use_rules
        self.corrections = corrections or {}

    @classmethod
    def load(cls, model_path: str | Path = DEFAULT_MODEL_PATH,
             corrections_path: str | Path | None = CORRECTIONS_PATH, **kwargs) -> "Categorizer":
        """Load a trained model (if present) and the user's corrections."""
        model_path = Path(model_path)
        pipeline = joblib.load(model_path)["pipeline"] if model_path.exists() else None
        corrections = correction_lookup(corrections_path) if corrections_path else {}
        return cls(pipeline=pipeline, corrections=corrections, **kwargs)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add category, confidence, source and needs_review columns."""
        out = add_clean_columns(df)
        n = len(out)
        category = np.full(n, None, dtype=object)
        confidence = np.zeros(n)
        source = np.full(n, "", dtype=object)

        # 1. The user's own corrections always win.
        for i, clean in enumerate(out["clean_description"]):
            if clean in self.corrections:
                category[i], confidence[i], source[i] = self.corrections[clean], 1.0, "correction"

        # 2. Keyword rules.
        if self.use_rules:
            for i, clean in enumerate(out["clean_description"]):
                if category[i] is None:
                    cat = match_rule(clean, already_clean=True)
                    if cat:
                        category[i], confidence[i], source[i] = cat, RULE_CONFIDENCE, "rule"

        # 3. ML model for everything else.
        todo = np.array([c is None for c in category])
        if todo.any() and self.pipeline is not None:
            proba = self.pipeline.predict_proba(out.loc[todo, "model_text"])
            classes = self.pipeline.classes_
            best = proba.argmax(axis=1)
            category[todo] = classes[best]
            confidence[todo] = proba[np.arange(len(best)), best]
            source[todo] = "model"

        # 4. Nothing matched and no model: fall back to Other.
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
        proba = self.pipeline.predict_proba(add_clean_columns(df)["model_text"])
        classes = self.pipeline.classes_
        idx = np.argsort(-proba, axis=1)[:, :k]
        return [[(classes[j], float(proba[i, j])) for j in row] for i, row in enumerate(idx)]

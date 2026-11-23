"""ML pipeline definitions.

All models consume the ``model_text`` column built by
:func:`spendsense.preprocess.model_text` (normalized description + amount tokens).

* ``logreg`` — TF-IDF (character n-grams + word n-grams) + Logistic Regression
* ``svm``    — the same features + Linear SVM, calibrated to give probabilities

Character n-grams are the key to generalizing to unseen merchants: "golden
palm cafe" shares the n-grams " caf", "cafe" with every other café even if
the model never saw that merchant.
"""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

MODEL_KINDS = ("logreg", "svm")


def _features() -> FeatureUnion:
    return FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 sublinear_tf=True, max_features=100_000)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1,
                                 sublinear_tf=True, token_pattern=r"[^\s]+")),
    ])


def build_pipeline(kind: str = "logreg", random_state: int = 42) -> Pipeline:
    """Return an unfitted sklearn Pipeline of the requested kind."""
    if kind == "logreg":
        clf = LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced",
                                 random_state=random_state)
    elif kind == "svm":
        clf = CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", random_state=random_state),
            cv=3, method="sigmoid",
        )
    else:
        raise ValueError(f"Unknown model kind {kind!r}; choose from {MODEL_KINDS}")
    return Pipeline([("features", _features()), ("clf", clf)])

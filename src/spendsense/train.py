"""Training and evaluation.

Compares the keyword baseline, TF-IDF + LogReg, TF-IDF + SVM and the hybrid
(rules first, then model) under two settings:

1. Random split: stratified 80/20.
2. Unseen-merchant split: grouped by merchant, so no test merchant appears in
   training. This is the realistic, harder case.

Then fits the chosen model on all data (plus the user's corrections) and saves it.

Usage:
    python -m spendsense.train --data data/sample/transactions.csv
    python -m spendsense.train --data data/sample/transactions.csv --model svm --no-eval
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import CATEGORIES, __version__
from .corrections import DEFAULT_PATH as CORRECTIONS_PATH
from .corrections import load_corrections
from .ingest import load_transactions
from .model import MODEL_KINDS, build_pipeline
from .predict import DEFAULT_MODEL_PATH, Categorizer
from .preprocess import add_clean_columns
from .rules import predict_rules

REPORTS_DIR = Path("reports")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text, drop unlabeled rows, and make sure a merchant group column exists."""
    if "category" not in df.columns:
        raise ValueError("Training data needs a 'category' column.")
    df = df.dropna(subset=["category"])
    df = df[df["category"].astype(str).str.strip() != ""]
    df = add_clean_columns(df)
    if "merchant" not in df.columns or df["merchant"].isna().all():
        # Real data rarely has a merchant column: the cleaned description is a good proxy.
        df["merchant"] = df["clean_description"]
    df["merchant"] = df["merchant"].fillna(df["clean_description"])
    return df.reset_index(drop=True)


def splits(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(len(df))
    counts = df["category"].value_counts()
    stratify = df["category"] if counts.min() >= 2 else None
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=stratify)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    gtr, gte = next(gss.split(idx, groups=df["merchant"]))
    return {"random": (tr, te), "unseen_merchant": (gtr, gte)}


def _hybrid_predict(pipeline, test: pd.DataFrame) -> np.ndarray:
    cat = Categorizer(pipeline=pipeline, use_rules=True)
    return cat.predict(test[["date", "description", "amount"]])["category"].to_numpy()


def evaluate(df: pd.DataFrame, seed: int = 42, kinds: tuple[str, ...] = MODEL_KINDS,
             figures_dir: Path | None = None) -> dict:
    """Run all models on both splits and return a nested results dict."""
    df = prepare(df)
    labels = [c for c in CATEGORIES if c in set(df["category"])]
    results: dict = {"n_rows": len(df), "n_merchants": int(df["merchant"].nunique()), "splits": {}}

    for split_name, (tr, te) in splits(df, seed=seed).items():
        train, test = df.iloc[tr], df.iloc[te]
        y_true = test["category"].to_numpy()
        preds: dict[str, np.ndarray] = {
            "Keyword rules": np.array(predict_rules(test["description"], fallback="Other")),
        }
        for kind in kinds:
            pipe = build_pipeline(kind, random_state=seed).fit(train["model_text"], train["category"])
            name = {"logreg": "TF-IDF + LogReg", "svm": "TF-IDF + SVM"}[kind]
            preds[name] = pipe.predict(test["model_text"])
            if kind == "logreg":
                preds["Hybrid (rules + LogReg)"] = _hybrid_predict(pipe, test)

        split_res = {"n_train": len(tr), "n_test": len(te), "models": {}}
        for name, y_pred in preds.items():
            split_res["models"][name] = {
                "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "per_category": classification_report(y_true, y_pred, labels=labels, output_dict=True,
                                                      zero_division=0),
            }
        results["splits"][split_name] = split_res

        if figures_dir is not None:
            best = max(split_res["models"], key=lambda m: split_res["models"][m]["macro_f1"])
            _save_confusion(y_true, preds[best], labels, figures_dir / f"confusion_{split_name}.png",
                            f"{best} - {split_name.replace('_', ' ')} split")
            _save_errors(test, y_true, preds[best], figures_dir.parent / f"errors_{split_name}.csv")
    return results


def _save_confusion(y_true, y_pred, labels, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _save_errors(test: pd.DataFrame, y_true, y_pred, path: Path) -> None:
    wrong = test.assign(true=y_true, predicted=y_pred)
    wrong = wrong[wrong["true"] != wrong["predicted"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    wrong[["description", "clean_description", "amount", "true", "predicted"]].to_csv(path, index=False)


def results_markdown(results: dict) -> str:
    rnd, uns = results["splits"]["random"]["models"], results["splits"]["unseen_merchant"]["models"]
    lines = [
        "| Model | Macro-F1 (random split) | Macro-F1 (unseen merchants) |",
        "|-------|------------------------|-----------------------------|",
    ]
    for name in rnd:
        lines.append(f"| {name} | {rnd[name]['macro_f1']:.3f} | {uns[name]['macro_f1']:.3f} |")
    return "\n".join(lines)


def train_final(df: pd.DataFrame, kind: str = "logreg", out: str | Path = DEFAULT_MODEL_PATH,
                seed: int = 42) -> Path:
    df = prepare(df)
    pipe = build_pipeline(kind, random_state=seed).fit(df["model_text"], df["category"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipe,
        "kind": kind,
        "classes": list(pipe.classes_),
        "n_train": len(df),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": __version__,
    }, out)
    return out


def load_training_data(data: str | Path, corrections_path: str | Path | None = CORRECTIONS_PATH) -> pd.DataFrame:
    """Base labeled data + the user's corrections (corrections duplicated to weigh more)."""
    df = load_transactions(data)
    if corrections_path:
        corr = load_corrections(corrections_path)
        if not corr.empty:
            corr = corr.assign(merchant=None)
            df = pd.concat([df, corr, corr, corr], ignore_index=True)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the SpendSense categorizer.")
    parser.add_argument("--data", default="data/sample/transactions.csv")
    parser.add_argument("--model", choices=MODEL_KINDS, default="logreg")
    parser.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--corrections", default=str(CORRECTIONS_PATH),
                        help="CSV of user corrections to include ('' to skip)")
    parser.add_argument("--no-eval", action="store_true", help="Skip the model comparison")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    df = load_training_data(args.data, args.corrections or None)
    print(f"Loaded {len(df):,} labeled transactions")

    if not args.no_eval:
        base = load_transactions(args.data)  # evaluate on the base data only
        results = evaluate(base, seed=args.seed, figures_dir=REPORTS_DIR / "figures")
        REPORTS_DIR.mkdir(exist_ok=True)
        (REPORTS_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        md = results_markdown(results)
        (REPORTS_DIR / "results.md").write_text(md + "\n", encoding="utf-8")
        print("\n" + md + "\n")
        print(f"Saved metrics to {REPORTS_DIR / 'results.json'} and figures to {REPORTS_DIR / 'figures'}")

    path = train_final(df, args.model, args.out, args.seed)
    print(f"Trained final {args.model} model on {len(df):,} rows -> {path}")


if __name__ == "__main__":
    main()

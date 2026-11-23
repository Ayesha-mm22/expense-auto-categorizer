"""SpendSense Streamlit dashboard.

Run with:  streamlit run app/streamlit_app.py
Everything runs locally; uploaded files are processed in memory.
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spendsense import CATEGORIES  # noqa: E402
from spendsense.budget import check_budgets, load_budgets, save_budgets  # noqa: E402
from spendsense.corrections import load_corrections, save_corrections  # noqa: E402
from spendsense.ingest import detect_mapping, load_transactions  # noqa: E402
from spendsense.predict import Categorizer  # noqa: E402
from spendsense.synth import generate  # noqa: E402
from spendsense.train import load_training_data, train_final  # noqa: E402

SAMPLE_PATH = ROOT / "data/sample/transactions.csv"
MODEL_PATH = ROOT / "models/categorizer.joblib"
CORRECTIONS_PATH = ROOT / "data/user/corrections.csv"
BUDGETS_PATH = ROOT / "data/user/budgets.json"
RESULTS_MD = ROOT / "reports/results.md"
FIGURES = ROOT / "reports/figures"

st.set_page_config(page_title="SpendSense", page_icon="💸", layout="wide")


# ----------------------------------------------------------------------------- setup
def ensure_sample_and_model() -> None:
    if not SAMPLE_PATH.exists():
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate(5000).to_csv(SAMPLE_PATH, index=False)
    if not MODEL_PATH.exists():
        with st.spinner("First run: training the model on synthetic data…"):
            train_final(load_training_data(SAMPLE_PATH, CORRECTIONS_PATH), out=MODEL_PATH)


@st.cache_resource
def get_categorizer(model_mtime: float, corrections_mtime: float, threshold: float) -> Categorizer:
    # mtimes are part of the cache key so retraining / new corrections invalidate it.
    return Categorizer.load(MODEL_PATH, CORRECTIONS_PATH, threshold=threshold)


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def retrain() -> None:
    with st.spinner("Retraining with your corrections…"):
        df = load_training_data(SAMPLE_PATH, CORRECTIONS_PATH)
        train_final(df, out=MODEL_PATH)
    get_categorizer.clear()
    st.session_state.pop("result_key", None)
    st.toast(f"Model retrained on {len(df):,} rows", icon="✅")


ensure_sample_and_model()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("💸 SpendSense")
st.sidebar.caption("100% local. Your data never leaves this machine.")

source = st.sidebar.radio("Data", ["Sample (synthetic) data", "Upload bank CSV"])
mapping: dict[str, str] | None = None
raw_bytes: bytes | None = None

if source == "Upload bank CSV":
    upload = st.sidebar.file_uploader("Bank statement CSV", type=["csv", "txt"])
    if upload is None:
        st.info("⬅️ Upload a CSV exported from your bank, or switch to the sample data.")
        st.stop()
    raw_bytes = upload.getvalue()
    try:
        preview = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python", nrows=200)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read that file as CSV: {e}")
        st.stop()
    cols = [str(c).strip() for c in preview.columns]
    guess = detect_mapping(cols)
    with st.sidebar.expander("Column mapping", expanded="description" not in guess):
        none = "—"
        opts = [none, *cols]

        def pick(label: str, field: str) -> str | None:
            default = guess.get(field)
            v = st.selectbox(label, opts, index=opts.index(default) if default in opts else 0, key=f"map_{field}")
            return None if v == none else v

        chosen = {
            "date": pick("Date", "date"),
            "description": pick("Description", "description"),
            "amount": pick("Amount (signed)", "amount"),
            "debit": pick("…or Debit / money out", "debit"),
            "credit": pick("…and Credit / money in", "credit"),
        }
        if chosen["amount"]:
            chosen["debit"] = chosen["credit"] = None
        mapping = {k: v for k, v in chosen.items() if v}
        st.caption("Amounts: negative = spending, positive = income.")
    data_key = hashlib.md5(raw_bytes + repr(sorted(mapping.items())).encode()).hexdigest()
else:
    data_key = f"sample-{_mtime(SAMPLE_PATH)}"

threshold = st.sidebar.slider("Review threshold (confidence)", 0.3, 0.95, 0.6, 0.05,
                              help="Predictions below this confidence go to the 'Needs review' queue.")


# ----------------------------------------------------------------------------- categorize
def load_frame() -> pd.DataFrame:
    if raw_bytes is not None:
        return load_transactions(io.BytesIO(raw_bytes), mapping)
    df = load_transactions(SAMPLE_PATH)
    return df.drop(columns=[c for c in ("category", "merchant") if c in df.columns])


categorizer = get_categorizer(_mtime(MODEL_PATH), _mtime(CORRECTIONS_PATH), threshold)
result_key = f"{data_key}-{_mtime(MODEL_PATH)}-{_mtime(CORRECTIONS_PATH)}-{threshold}"
if st.session_state.get("result_key") != result_key:
    try:
        base = load_frame()
    except ValueError as e:
        st.error(str(e))
        st.stop()
    st.session_state["df"] = categorizer.predict(base)
    st.session_state["result_key"] = result_key

df: pd.DataFrame = st.session_state["df"]
has_dates = df["date"].notna().any()
if has_dates:
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)

n_review = int(df["needs_review"].sum())
st.sidebar.metric("Transactions", f"{len(df):,}")
st.sidebar.metric("Needs review", f"{n_review:,}")
n_corr = len(load_corrections(CORRECTIONS_PATH))
st.sidebar.caption(f"Saved corrections: {n_corr}")
if st.sidebar.button("🔁 Retrain model with corrections", disabled=n_corr == 0, width="stretch"):
    retrain()
    st.rerun()

tab_dash, tab_review, tab_tx, tab_budget, tab_model = st.tabs(
    ["📊 Dashboard", f"🙋 Needs review ({n_review})", "📄 Transactions", "🔔 Budgets", "🧠 Model"]
)

# ----------------------------------------------------------------------------- dashboard
with tab_dash:
    budgets = load_budgets(BUDGETS_PATH)
    months = sorted(df["month"].dropna().unique()) if has_dates else []
    sel_month = st.selectbox("Month", ["All months", *months[::-1]], index=1 if months else 0)
    view = df if sel_month == "All months" else df[df["month"] == sel_month]

    spend = view[(view["amount"] < 0) & ~view["category"].isin(["Transfers", "Income"])]
    income = view.loc[view["amount"] > 0, "amount"].sum()
    total_spend = -spend["amount"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spending", f"{total_spend:,.2f}")
    c2.metric("Income", f"{income:,.2f}")
    c3.metric("Net", f"{income + view.loc[view['amount'] < 0, 'amount'].sum():,.2f}")
    c4.metric("Auto-categorized", f"{(~view['needs_review']).mean():.0%}" if len(view) else "—")

    if budgets and has_dates and sel_month != "All months":
        for s in check_budgets(df, budgets, sel_month):
            if s.level == "over":
                st.error("🚨 " + s.message)
            elif s.level == "warning":
                st.warning("⚠️ " + s.message)

    left, right = st.columns(2)
    by_cat = (-spend.groupby("category")["amount"].sum()).sort_values(ascending=False).reset_index()
    by_cat.columns = ["category", "spent"]
    left.subheader("Spend by category")
    if not by_cat.empty:
        left.plotly_chart(px.pie(by_cat, names="category", values="spent", hole=0.5), width="stretch")

    right.subheader("Top merchants")
    top = (-spend.groupby("clean_description")["amount"].sum()).nlargest(10).reset_index()
    top.columns = ["merchant", "spent"]
    if not top.empty:
        fig = px.bar(top.iloc[::-1], x="spent", y="merchant", orientation="h")
        fig.update_layout(yaxis_title=None)
        right.plotly_chart(fig, width="stretch")

    if has_dates:
        st.subheader("Monthly trend")
        all_spend = df[(df["amount"] < 0) & ~df["category"].isin(["Transfers", "Income"])]
        trend = (-all_spend.groupby(["month", "category"])["amount"].sum()).reset_index(name="spent")
        st.plotly_chart(px.bar(trend, x="month", y="spent", color="category"), width="stretch")

# ----------------------------------------------------------------------------- review queue
with tab_review:
    st.write("These predictions had low confidence. Fix the category, then **Save corrections**. "
             "Saved corrections apply immediately to identical transactions and are used the next time "
             "you retrain.")
    queue = df[df["needs_review"]].sort_values("confidence")
    if queue.empty:
        st.success("Nothing to review 🎉")
    else:
        sugg = categorizer.top_k(queue[["date", "description", "amount"]], k=3)
        editable = queue[["date", "description", "amount", "category", "confidence"]].copy()
        editable["suggestions"] = [", ".join(f"{c} ({p:.0%})" for c, p in s) for s in sugg]
        editable.insert(0, "confirm", False)
        edited = st.data_editor(
            editable,
            hide_index=True,
            width="stretch",
            column_config={
                "confirm": st.column_config.CheckboxColumn("✓", help="Tick to save this row"),
                "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES, required=True),
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                "amount": st.column_config.NumberColumn(format="%.2f"),
            },
            disabled=["date", "description", "amount", "confidence", "suggestions"],
            key=f"editor-{result_key}",
        )
        changed = edited["category"].to_numpy() != queue["category"].to_numpy()
        to_save = edited[changed | edited["confirm"].to_numpy()]
        st.caption(f"{len(to_save)} row(s) will be saved (changed or ticked).")
        if st.button("💾 Save corrections", type="primary", disabled=to_save.empty):
            n = save_corrections(to_save[["date", "description", "amount", "category"]], CORRECTIONS_PATH)
            st.toast(f"Saved {n} correction(s)", icon="💾")
            st.rerun()

# ----------------------------------------------------------------------------- transactions
with tab_tx:
    cats = st.multiselect("Filter categories", CATEGORIES)
    q = st.text_input("Search description")
    t = df if not cats else df[df["category"].isin(cats)]
    if q:
        t = t[t["description"].str.contains(q, case=False, regex=False)]
    show = ["date", "description", "clean_description", "amount", "category", "confidence", "source"]
    st.dataframe(t[show], hide_index=True, width="stretch",
                 column_config={"confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    st.download_button("⬇️ Download categorized CSV", t[show].to_csv(index=False).encode(),
                       "spendsense_categorized.csv", "text/csv")

# ----------------------------------------------------------------------------- budgets
with tab_budget:
    st.write("Set a monthly limit per category (0 = no budget). Alerts show on the dashboard "
             "at 80% and when you go over.")
    budgets = load_budgets(BUDGETS_PATH)
    spend_cats = [c for c in CATEGORIES if c not in ("Income", "Transfers")]
    with st.form("budgets"):
        cols = st.columns(3)
        new = {c: cols[i % 3].number_input(c, min_value=0.0, step=50.0, value=float(budgets.get(c, 0.0)))
               for i, c in enumerate(spend_cats)}
        if st.form_submit_button("Save budgets", type="primary"):
            save_budgets(new, BUDGETS_PATH)
            st.toast("Budgets saved", icon="🔔")
            st.rerun()
    if budgets and has_dates:
        latest = df["month"].max()
        status = check_budgets(df, budgets, latest)
        st.subheader(f"Status for {latest}")
        st.dataframe(pd.DataFrame([{"category": s.category, "spent": s.spent, "limit": s.limit,
                                    "used": min(s.ratio, 1.5) * 100, "status": s.level} for s in status]),
                     hide_index=True, width="stretch",
                     column_config={"used": st.column_config.ProgressColumn(min_value=0, max_value=150, format="%.0f%%")})

# ----------------------------------------------------------------------------- model
with tab_model:
    st.write("How the categorizer decides, in order: **your corrections → keyword rules → ML model**. "
             "Rows below the confidence threshold go to the review queue.")
    st.dataframe(df["source"].value_counts().rename_axis("source").reset_index(name="rows"), hide_index=False)
    if RESULTS_MD.exists():
        st.subheader("Evaluation (synthetic data)")
        st.markdown(RESULTS_MD.read_text(encoding="utf-8"))
        cols = st.columns(2)
        for col, name in zip(cols, ["random", "unseen_merchant"]):
            img = FIGURES / f"confusion_{name}.png"
            if img.exists():
                col.image(str(img), caption=f"Confusion matrix — {name.replace('_', ' ')} split")
    else:
        st.info("Run `python -m spendsense.train` to generate the evaluation report.")

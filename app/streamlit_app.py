"""SpendSense Streamlit dashboard.

Run with:  streamlit run app/streamlit_app.py

Imported statements are stored in a local SQLite file (data/user/spendsense.db by
default; set SPENDSENSE_USER_DIR to change the folder). Nothing leaves this machine.
"""

from __future__ import annotations

import io
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spendsense.budget import check_budgets, load_budgets, save_budgets  # noqa: E402
from spendsense.categories import CategoryRegistry  # noqa: E402
from spendsense.corrections import load_corrections, reassign_category, save_corrections  # noqa: E402
from spendsense.ingest import detect_mapping, load_transactions  # noqa: E402
from spendsense.predict import Categorizer  # noqa: E402
from spendsense.store import Store  # noqa: E402
from spendsense.synth import generate  # noqa: E402
from spendsense.train import load_training_data, train_final  # noqa: E402

USER_DIR = Path(os.environ.get("SPENDSENSE_USER_DIR", ROOT / "data/user"))
DB_PATH = USER_DIR / "spendsense.db"
CORRECTIONS_PATH = USER_DIR / "corrections.csv"
BUDGETS_PATH = USER_DIR / "budgets.json"
CATEGORIES_PATH = USER_DIR / "categories.json"
SAMPLE_PATH = ROOT / "data/sample/transactions.csv"
MODEL_PATH = ROOT / "models/categorizer.joblib"
RESULTS_MD = ROOT / "reports/results.md"
FIGURES = ROOT / "reports/figures"

MODE_DB, MODE_SAMPLE = "My transactions", "Sample data (demo)"
NEW_ACCOUNT = "➕ New account…"

st.set_page_config(page_title="SpendSense", page_icon="💸", layout="wide")


# ----------------------------------------------------------------------------- setup
def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def ensure_sample_and_model() -> None:
    if not SAMPLE_PATH.exists():
        SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate(5000).to_csv(SAMPLE_PATH, index=False)
    if not MODEL_PATH.exists():
        with st.spinner("First run: training the model on synthetic data…"):
            train_final(load_training_data(SAMPLE_PATH, CORRECTIONS_PATH), out=MODEL_PATH)


@st.cache_resource
def get_categorizer(model_mtime: float, corrections_mtime: float, categories_mtime: float,
                    threshold: float) -> Categorizer:
    # mtimes are part of the cache key, so retraining / corrections / category edits invalidate it.
    return Categorizer.load(MODEL_PATH, CORRECTIONS_PATH, CATEGORIES_PATH, threshold=threshold)


def fresh_categorizer(threshold: float) -> Categorizer:
    return get_categorizer(_mtime(MODEL_PATH), _mtime(CORRECTIONS_PATH), _mtime(CATEGORIES_PATH),
                           threshold)


@st.cache_resource
def get_store(path: str) -> Store:
    return Store(path)


def flash(msg: str, kind: str = "success") -> None:
    st.session_state["flash"] = (kind, msg)


ensure_sample_and_model()
store = get_store(str(DB_PATH))
registry = CategoryRegistry(CATEGORIES_PATH)
ALL_CATS = registry.all()
NOT_SPENDING = registry.non_spending()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("💸 SpendSense")
st.sidebar.caption("100% local. Your data never leaves this machine.")
mode = st.sidebar.radio("Data", [MODE_DB, MODE_SAMPLE], horizontal=True)
threshold = st.sidebar.slider("Review threshold (confidence)", 0.3, 0.95, 0.6, 0.05,
                              help="Predictions below this confidence go to the 'Needs review' queue.")
categorizer = fresh_categorizer(threshold)


DATE_FORMATS = {"Auto-detect": None, "Day first (31/12/2025)": True, "Month first (12/31/2025)": False}


def mapping_ui(raw_bytes: bytes) -> tuple[dict[str, str | None], bool | None] | None:
    """Column-mapping widgets for an uploaded file.

    Returns (mapping, dayfirst), or None if the file can't be read or parsed.
    """
    try:
        preview = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python", nrows=200)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read that file as CSV: {e}")
        return None
    cols = [str(c).strip() for c in preview.columns]
    guess = detect_mapping(cols)
    none = "—"
    opts = [none, *cols]

    def pick(label: str, field: str, help: str | None = None) -> str | None:
        default = guess.get(field)
        v = st.selectbox(label, opts, index=opts.index(default) if default in opts else 0,
                         key=f"map_{field}", help=help)
        return None if v == none else v

    st.caption("Required")
    m: dict[str, str | None] = {
        "date": pick("Date", "date"),
        "description": pick("Description", "description"),
        "amount": pick("Amount (signed)", "amount"),
        "debit": pick("…or Debit / money out", "debit"),
        "credit": pick("…and Credit / money in", "credit"),
    }
    if m["amount"]:
        m["debit"] = m["credit"] = None
    st.caption("Optional: improves duplicate detection")
    m["txn_id"] = pick("Transaction ID", "txn_id", "A unique ID per transaction (e.g. Wise, Monzo).")
    m["time"] = pick("Time", "time", "Only if time is in its own column.")
    m["balance"] = pick("Balance after transaction", "balance",
                        "Running balance: tells identical same-day purchases apart.")
    dayfirst = DATE_FORMATS[st.selectbox(
        "Date format", list(DATE_FORMATS), key="map_dayfirst",
        help="Auto-detect only works if some day is above 12. UK/UAE banks are usually day first.")]
    try:
        parsed = load_transactions(io.BytesIO(raw_bytes), m, dayfirst)
    except ValueError as e:
        st.error(str(e))
        return None
    st.caption(f"Parsed {len(parsed):,} rows · "
               f"{parsed['date'].min():%d %b %Y} → {parsed['date'].max():%d %b %Y}"
               if parsed["date"].notna().any() else "⚠️ No valid dates: check the Date column.")
    st.dataframe(parsed.head(5), hide_index=True,
                 column_config={"date": st.column_config.DateColumn(format="YYYY-MM-DD")})
    return m, dayfirst


def do_import(raw_bytes: bytes, filename: str, mapping: dict, dayfirst: bool | None,
              account_name: str) -> None:
    try:
        df = load_transactions(io.BytesIO(raw_bytes), mapping, dayfirst)
        if df.empty:
            raise ValueError("No transactions found in the file.")
        account_id = store.get_or_create_account(account_name)
        result = store.import_transactions(categorizer.predict(df), account_id, filename, raw_bytes)
    except ValueError as e:
        flash(str(e), "error")
        return
    flash(result.message, "info" if result.already_imported else "success")
    st.session_state["upload_n"] = st.session_state.get("upload_n", 0) + 1  # reset uploader


def import_sample_as_demo() -> None:
    raw = SAMPLE_PATH.read_bytes()
    df = load_transactions(io.BytesIO(raw)).drop(columns=["category", "merchant"], errors="ignore")
    account_id = store.get_or_create_account("Demo (synthetic)")
    flash(store.import_transactions(categorizer.predict(df), account_id, SAMPLE_PATH.name, raw).message)


if mode == MODE_DB:
    accounts = store.accounts()
    with st.sidebar.expander("📥 Import a bank statement", expanded=accounts.empty):
        names = accounts["name"].tolist()
        acct = st.selectbox("Account", [*names, NEW_ACCOUNT], key="acct_pick")
        if acct == NEW_ACCOUNT:
            acct = st.text_input("Account name", placeholder="e.g. Emirates NBD current", key="acct_new")
        upload = st.file_uploader("Statement CSV", type=["csv", "txt"],
                                  key=f"upload_{st.session_state.get('upload_n', 0)}")
        if upload is not None:
            raw = upload.getvalue()
            mapped = mapping_ui(raw)
            if mapped is not None and st.button("Import", type="primary", disabled=not acct,
                                                width="stretch"):
                with st.spinner("Categorizing and saving…"):
                    do_import(raw, upload.name, *mapped, acct)
                st.rerun()

    accounts = store.accounts()
    selected_ids: list[int] | None = None
    if len(accounts) > 1:
        picked = st.sidebar.multiselect("Accounts", accounts["name"].tolist(),
                                        placeholder="All accounts")
        selected_ids = accounts.loc[accounts["name"].isin(picked), "id"].tolist() or None
    bounds = store.date_bounds()
else:
    sample_key = (f"sample-{_mtime(SAMPLE_PATH)}-{_mtime(MODEL_PATH)}-{_mtime(CORRECTIONS_PATH)}-"
                  f"{_mtime(CATEGORIES_PATH)}-{threshold}")
    if st.session_state.get("sample_key") != sample_key:
        base = load_transactions(SAMPLE_PATH).drop(columns=["category", "merchant"], errors="ignore")
        st.session_state["sample_df"] = categorizer.predict(base)
        st.session_state["sample_key"] = sample_key
    sample_df: pd.DataFrame = st.session_state["sample_df"]
    bounds = (sample_df["date"].min().date(), sample_df["date"].max().date())


def period_ui(bounds: tuple[date, date]) -> tuple[date, date]:
    lo, hi = bounds
    presets = {
        "All time": lo,
        "Latest month": (pd.Timestamp(hi).replace(day=1)).date(),
        "Last 3 months": (pd.Timestamp(hi) - pd.DateOffset(months=3) + pd.Timedelta(days=1)).date(),
        "Last 12 months": (pd.Timestamp(hi) - pd.DateOffset(months=12) + pd.Timedelta(days=1)).date(),
    }
    choice = st.sidebar.selectbox("Period", [*presets, "Custom range"], key="period",
                                  help="Presets are relative to your latest transaction.")
    if choice == "Custom range":
        picked = st.sidebar.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)
        if isinstance(picked, (tuple, list)) and len(picked) == 2:
            return picked[0], picked[1]
        return (picked[0] if isinstance(picked, (tuple, list)) else picked), hi
    return max(presets[choice], lo), hi


# ----------------------------------------------------------------------------- flash + empty state
if "flash" in st.session_state:
    kind, msg = st.session_state.pop("flash")
    getattr(st, kind)(msg)

if bounds is None:
    st.header("Welcome to SpendSense 💸")
    st.write("Your transaction history is empty. Import a CSV statement from your bank using "
             "**📥 Import a bank statement** in the sidebar. You can import several files over time; "
             "overlapping statements are de-duplicated automatically.")
    if st.button("Or load the synthetic sample as a demo account", key="load_demo"):
        with st.spinner("Importing sample…"):
            import_sample_as_demo()
        st.rerun()
    st.stop()

start, end = period_ui(bounds)
st.sidebar.caption(f"Showing {start:%d %b %Y} → {end:%d %b %Y}")

if mode == MODE_DB:
    df = store.transactions(start, end, selected_ids)
    df["needs_review"] = (df["confidence"] < threshold) & ~df["user_corrected"]
else:
    df = sample_df[(sample_df["date"].dt.date >= start) & (sample_df["date"].dt.date <= end)].copy()
df["month"] = df["date"].dt.to_period("M").astype(str)

n_review = int(df["needs_review"].sum())
st.sidebar.metric("Transactions", f"{len(df):,}")
st.sidebar.metric("Needs review", f"{n_review:,}")
n_corr = len(load_corrections(CORRECTIONS_PATH))
st.sidebar.caption(f"Saved corrections: {n_corr}")
if st.sidebar.button("🔁 Retrain model with corrections", disabled=n_corr == 0, width="stretch"):
    with st.spinner("Retraining with your corrections…"):
        rows = load_training_data(SAMPLE_PATH, CORRECTIONS_PATH)
        train_final(rows, out=MODEL_PATH)
        get_categorizer.clear()
        changed = store.recategorize(fresh_categorizer(threshold))
    flash(f"Model retrained on {len(rows):,} rows; {changed:,} stored transaction(s) re-categorized.")
    st.rerun()

tab_dash, tab_review, tab_tx, tab_budget, tab_cats, tab_imports, tab_model = st.tabs(
    ["📊 Dashboard", f"🙋 Needs review ({n_review})", "📄 Transactions", "🔔 Budgets",
     "🏷️ Categories", "📥 Imports", "🧠 Model"]
)

spend = df[(df["amount"] < 0) & ~df["category"].isin(NOT_SPENDING)]

# ----------------------------------------------------------------------------- dashboard
with tab_dash:
    income = df.loc[df["amount"] > 0, "amount"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spending", f"{-spend['amount'].sum():,.2f}")
    c2.metric("Income", f"{income:,.2f}")
    c3.metric("Net", f"{df['amount'].sum():,.2f}")
    c4.metric("Auto-categorized", f"{(~df['needs_review']).mean():.0%}" if len(df) else "—")

    budgets = load_budgets(BUDGETS_PATH)
    if budgets and len(df):
        latest = df["month"].max()
        for s in check_budgets(df, budgets, latest, non_spending=NOT_SPENDING):
            if s.level == "over":
                st.error(f"🚨 {latest} · " + s.message)
            elif s.level == "warning":
                st.warning(f"⚠️ {latest} · " + s.message)

    if spend.empty:
        st.info("No spending in this period.")
    else:
        left, right = st.columns(2)
        by_cat = (-spend.groupby("category")["amount"].sum()).sort_values(ascending=False).reset_index()
        by_cat.columns = ["category", "spent"]
        left.subheader("Spend by category")
        left.plotly_chart(px.pie(by_cat, names="category", values="spent", hole=0.5), width="stretch")

        right.subheader("Top merchants")
        top = (-spend.groupby("clean_description")["amount"].sum()).nlargest(10).reset_index()
        top.columns = ["merchant", "spent"]
        fig = px.bar(top.iloc[::-1], x="spent", y="merchant", orientation="h")
        fig.update_layout(yaxis_title=None)
        right.plotly_chart(fig, width="stretch")

        st.subheader("Monthly trend")
        trend = (-spend.groupby(["month", "category"])["amount"].sum()).reset_index(name="spent")
        st.plotly_chart(px.bar(trend, x="month", y="spent", color="category"), width="stretch")

# ----------------------------------------------------------------------------- review queue
with tab_review:
    st.write("These predictions had low confidence. Fix the category, then **Save corrections**. "
             "Corrections apply immediately to identical transactions and are used the next time "
             "you retrain.")
    queue = df[df["needs_review"]].sort_values("confidence")
    if queue.empty:
        st.success("Nothing to review 🎉")
    else:
        queue = queue.head(500)
        sugg = categorizer.top_k(queue[["date", "description", "amount"]], k=3)
        cols = (["id"] if mode == MODE_DB else []) + ["date", "description", "amount", "category", "confidence"]
        editable = queue[cols].copy()
        editable["suggestions"] = [", ".join(f"{c} ({p:.0%})" for c, p in s) for s in sugg]
        editable.insert(0, "confirm", False)
        edited = st.data_editor(
            editable,
            hide_index=True,
            width="stretch",
            column_config={
                "id": None,  # hidden
                "confirm": st.column_config.CheckboxColumn("✓", help="Tick to save this row as-is"),
                "date": st.column_config.DateColumn(format="YYYY-MM-DD"),
                "category": st.column_config.SelectboxColumn("Category", options=ALL_CATS, required=True),
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                "amount": st.column_config.NumberColumn(format="%.2f"),
            },
            disabled=["date", "description", "amount", "confidence", "suggestions"],
            key=f"editor-{st.session_state.get('editor_n', 0)}",
        )
        changed = edited["category"].to_numpy() != queue["category"].to_numpy()
        to_save = edited[changed | edited["confirm"].to_numpy()]
        st.caption(f"{len(to_save)} row(s) will be saved (changed or ticked). Showing up to 500 rows.")
        if st.button("💾 Save corrections", type="primary", disabled=to_save.empty):
            save_corrections(to_save[["date", "description", "amount", "category"]], CORRECTIONS_PATH)
            if mode == MODE_DB:
                store.set_categories(dict(zip(to_save["id"], to_save["category"])))
                get_categorizer.clear()
                store.recategorize(fresh_categorizer(threshold))  # spread to identical rows
            st.session_state["editor_n"] = st.session_state.get("editor_n", 0) + 1
            flash(f"Saved {len(to_save)} correction(s).")
            st.rerun()

# ----------------------------------------------------------------------------- transactions
with tab_tx:
    f1, f2 = st.columns([2, 1])
    cats = f1.multiselect("Filter categories", ALL_CATS)
    q = f2.text_input("Search description")
    t = df if not cats else df[df["category"].isin(cats)]
    if q:
        t = t[t["description"].str.contains(q, case=False, regex=False)]
    show = [c for c in ["date", "time", "account", "description", "amount", "balance", "category",
                        "confidence", "source"] if c in t.columns and t[c].notna().any()]
    st.dataframe(t[show], hide_index=True, width="stretch",
                 column_config={"date": st.column_config.DateColumn(format="YYYY-MM-DD"),
                                "confidence": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                              format="%.2f")})
    st.download_button("⬇️ Download as CSV", t[show].to_csv(index=False).encode(),
                       f"spendsense_{start}_{end}.csv", "text/csv")

# ----------------------------------------------------------------------------- budgets
with tab_budget:
    st.write("Set a monthly limit per category (0 = no budget). Alerts show on the dashboard "
             "at 80% and when you go over.")
    budgets = load_budgets(BUDGETS_PATH)
    spend_cats = registry.spending()
    with st.form("budgets"):
        bcols = st.columns(3)
        new = {c: bcols[i % 3].number_input(c, min_value=0.0, step=50.0, value=float(budgets.get(c, 0.0)))
               for i, c in enumerate(spend_cats)}
        if st.form_submit_button("Save budgets", type="primary"):
            save_budgets(new, BUDGETS_PATH)
            flash("Budgets saved.")
            st.rerun()
    if budgets and len(df):
        months = sorted(df["month"].unique(), reverse=True)
        m = st.selectbox("Month", months)
        status = check_budgets(df, budgets, m, non_spending=NOT_SPENDING)
        st.dataframe(pd.DataFrame([{"category": s.category, "spent": s.spent, "limit": s.limit,
                                    "used": min(s.ratio, 1.5) * 100, "status": s.level} for s in status]),
                     hide_index=True, width="stretch",
                     column_config={"used": st.column_config.ProgressColumn(min_value=0, max_value=150,
                                                                            format="%.0f%%")})

# ----------------------------------------------------------------------------- categories
def apply_category_change(msg: str) -> None:
    """Re-run the categorizer over stored history after categories change, then report."""
    get_categorizer.clear()
    changed = store.recategorize(fresh_categorizer(threshold))
    flash(f"{msg} {changed:,} stored transaction(s) re-categorized." if changed else msg)


with tab_cats:
    st.write("Add your own categories on top of the built-in ones. **Keywords** work like your own "
             "rules and are checked before the built-in rules (e.g. `starbucks, costa` → *Coffee*). "
             "You can also just correct transactions into a new category in the review queue; the "
             "model learns it the next time you **Retrain**.")
    st.caption("Built-in: " + " · ".join(c for c in ALL_CATS if not registry.is_custom(c)))

    counts = store.category_counts()
    st.subheader("Your categories")
    if registry.custom:
        st.dataframe(pd.DataFrame([{"category": c.name, "keywords": ", ".join(c.keywords),
                                    "counts as spending": c.is_spending,
                                    "stored transactions": counts.get(c.name, 0)}
                                   for c in registry.custom]), hide_index=True, width="stretch")
    else:
        st.info("No custom categories yet.")

    with st.form("add_category", clear_on_submit=True):
        st.markdown("**Add a category**")
        a1, a2 = st.columns([1, 2])
        new_name = a1.text_input("Name", placeholder="e.g. Kids", key="new_cat_name")
        new_kw = a2.text_input("Keywords (comma-separated, optional)",
                               placeholder="e.g. toys r us, hamleys, nursery", key="new_cat_kw")
        new_spend = st.checkbox("Counts as spending (include in totals and budgets)", value=True,
                                key="new_cat_spend", help="Untick for things like Savings or Investments.")
        if st.form_submit_button("Add category", type="primary"):
            try:
                cat = registry.add(new_name, new_kw, new_spend)
            except ValueError as e:
                st.error(str(e))
            else:
                apply_category_change(f"Added category '{cat.name}'.")
                st.rerun()

    if registry.custom:
        st.markdown("**Edit or delete a category**")
        names = [c.name for c in registry.custom]
        sel = st.selectbox("Category", names, key="edit_cat")
        cur = registry.get(sel)
        with st.form(f"edit_category_{sel}"):
            kw = st.text_input("Keywords", value=", ".join(cur.keywords))
            sp = st.checkbox("Counts as spending", value=cur.is_spending)
            if st.form_submit_button("Save changes"):
                registry.update(sel, kw, sp)
                apply_category_change(f"Updated '{sel}'.")
                st.rerun()
        targets = [c for c in ALL_CATS if c != sel]
        d1, d2 = st.columns([2, 1])
        target = d1.selectbox(f"When deleting '{sel}', move its hand-corrected transactions to",
                              targets, index=targets.index("Other"), key="del_target")
        sure = d1.checkbox(f"Yes, delete '{sel}'", key="del_confirm")
        st.caption("Transactions you corrected by hand move to the chosen category; all others are "
                   "re-categorized automatically. Saved corrections and its budget are updated too.")
        if d2.button("🗑️ Delete category", disabled=not sure, key="del_cat"):
            store.reassign_category(sel, target)
            reassign_category(sel, target, CORRECTIONS_PATH)
            budgets = load_budgets(BUDGETS_PATH)
            if budgets.pop(sel, None) is not None:
                save_budgets(budgets, BUDGETS_PATH)
            registry.remove(sel)
            apply_category_change(f"Deleted '{sel}'.")
            st.rerun()

# ----------------------------------------------------------------------------- imports
with tab_imports:
    if mode != MODE_DB:
        st.info("Switch to **My transactions** to see your import history.")
    else:
        st.subheader("Accounts")
        st.dataframe(store.accounts(), hide_index=True, width="stretch", column_config={"id": None})
        st.subheader("Import history")
        imp = store.imports()
        st.dataframe(imp, hide_index=True, width="stretch", column_config={"id": None})
        if not imp.empty:
            labels = {f"#{r.id} · {r.account} · {r.filename} ({r.rows_added} added)": r.id
                      for r in imp.itertuples()}
            pick = st.selectbox("Undo an import", list(labels))
            sure = st.checkbox("Yes, delete the transactions this import added", key="confirm_delete")
            st.caption("Rows a later import skipped as duplicates of these won't come back on their own: "
                       "re-import that later file if you need them.")
            if st.button("🗑️ Delete import", disabled=not sure, key="delete_import"):
                n = store.delete_import(labels[pick])
                flash(f"Deleted import and {n:,} transaction(s).")
                st.rerun()

# ----------------------------------------------------------------------------- model
with tab_model:
    st.write("How the categorizer decides, in order: **your corrections → keyword rules → ML model**. "
             "Rows below the confidence threshold go to the review queue.")
    st.dataframe(df["source"].value_counts().rename_axis("source").reset_index(name="rows"),
                 hide_index=True)
    if RESULTS_MD.exists():
        st.subheader("Evaluation (synthetic data)")
        st.markdown(RESULTS_MD.read_text(encoding="utf-8"))
        icols = st.columns(2)
        for col, name in zip(icols, ["random", "unseen_merchant"]):
            img = FIGURES / f"confusion_{name}.png"
            if img.exists():
                col.image(str(img), caption=f"Confusion matrix — {name.replace('_', ' ')} split")
    else:
        st.info("Run `python -m spendsense.train` to generate the evaluation report.")

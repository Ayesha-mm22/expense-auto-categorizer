# 💸 SpendSense — Smart Personal Expense Auto-Categorizer

> Automatically turns messy bank transaction descriptions into clean spending categories, learns from your corrections, and shows where your money goes. Runs 100% locally; your financial data never leaves your machine.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![CI](https://github.com/<your-username>/spendsense/actions/workflows/ci.yml/badge.svg)

---

## 📌 The Problem

Bank statements describe transactions like this:

```
POS 4421 CARREFOUR MOE 12/03      -245.50
UBER *TRIP HELP.UBER.COM          -32.00
NETFLIX.COM 866-579-7172          -39.99
TRF TO AHMED K REF 88231          -500.00
```

Most people never categorize these by hand, so they don't know where their money goes. Existing budgeting apps either require linking your bank account (a privacy risk) or rely on rigid keyword rules that break on new merchants.

**Research question:** *How much does a lightweight ML model improve on keyword rules for categorizing noisy transaction text, especially for merchants it has never seen before?*

---

## ✨ Features

- 📥 **CSV import** from any bank, with flexible column mapping (signed amount *or* separate debit/credit columns, day-first dates, `1.234,56` / `(45.00)` / `12.50 DR` amounts)
- 🧹 **Text normalization**: strips card numbers, dates, times, phone numbers, reference codes and boilerplate
- 🧠 **Hybrid categorizer**: your corrections → your keywords → built-in keyword rules → ML model → confidence score
- 🏷️ **Custom categories**: add your own (e.g. Kids, Pets, Coffee) with optional keywords; the model learns them from your corrections
- 🗄️ **Transaction history**: imports are saved to a local SQLite database, so you can import statements over time (from several accounts) and browse any date range. Overlapping statements are de-duplicated automatically.
- 🙋 **Human-in-the-loop**: low-confidence predictions go to a "Needs review" queue; corrections apply immediately and retrain the model
- 📊 **Dashboard**: monthly spend by category, trends, top merchants
- 🔔 **Budget alerts** at 80% and when a category passes its monthly limit
- 🔒 **Privacy first**: no cloud, no bank login, no external API calls (Streamlit telemetry disabled, server bound to `localhost`)
- 🧪 **Synthetic data generator** so anyone can try it without real data

---

## 🏗️ Architecture

```
 CSV upload
     │
     ▼
 ingest.py ──► preprocess.py ──► corrections ──► rules.py ──(no match)──► model.py
                                    │               │                        │
                                    ▼               ▼                        ▼
                               category + confidence + source  ◄─────────────┘
                                    │
                    confidence < threshold? ──yes──► Review queue ──► corrections.py
                                    │                                     │
                                    ▼                                     ▼
                             Streamlit dashboard                   retrain (train.py)
```

---

## 🗂️ Categories

`Groceries` · `Dining` · `Transport` · `Utilities` · `Rent/Housing` · `Shopping` · `Entertainment & Subscriptions` · `Health` · `Education` · `Travel` · `Transfers` · `Income` · `Other`

**Your own categories.** In the **🏷️ Categories** tab you can add categories on top of these (stored in `data/user/categories.json`):

- **Keywords** (optional) act as your own rules and are checked *before* the built-in rules, so `starbucks` → *Coffee* wins over the built-in *Dining* rule. Keywords match whole words in the cleaned description.
- **Corrections** into a custom category apply straight away to identical transactions, and the ML model learns the category the next time you **Retrain**. A handful of examples is usually enough for distinctive merchants.
- **Counts as spending**: untick it for money you move rather than spend (e.g. *Savings*, *Investments*), so it's left out of spending totals and budgets, like *Transfers*.
- **Editing or deleting** re-categorizes your stored history. When you delete a category, transactions you corrected into it by hand move to a category you choose, saved corrections and its budget are updated, and the model stops predicting it immediately, even before retraining.

Built-in categories can't be renamed or deleted.

---

## 🔬 Approach & Evaluation

| Model | Description |
|-------|-------------|
| **Baseline** | Keyword/regex rules (`rules.py`) |
| **Model A** | TF-IDF (character 2–5-grams + word 1–2-grams) + Logistic Regression |
| **Model B** | TF-IDF + Linear SVM (sigmoid-calibrated for probabilities) |
| **Hybrid** | Rules first, Model A for everything the rules don't match (what the app uses) |
| **Model C** *(stretch, not yet implemented)* | Sentence-transformer embeddings + classifier |

The model input is the normalized description plus two amount pseudo-tokens (sign: `__debit__`/`__credit__`; size bucket: `__amt_xs__`…`__amt_xl__`), so it can learn that income is a credit and rent is large.

**Metrics:** macro-F1 (categories are imbalanced), per-category precision/recall, confusion matrix.

**Two test settings:**
1. **Random split**: stratified 80/20 train/test split
2. **Unseen-merchant split**: `GroupShuffleSplit` by merchant, so test merchants never appear in training (the realistic, harder case)

### Results

5,024 synthetic transactions, 385 merchants, seed 42 (`python -m spendsense.train`):

| Model | Macro-F1 (random split) | Macro-F1 (unseen merchants) |
|-------|------------------------|-----------------------------|
| Keyword rules | 0.795 | 0.719 |
| TF-IDF + LogReg | 0.980 | 0.676 |
| TF-IDF + SVM | **0.983** | 0.725 |
| Hybrid (rules + LogReg) | 0.973 | **0.854** |

Full per-category metrics: `reports/results.json`. Confusion matrices: `reports/figures/`.

**Answer to the research question:** on merchants it has seen, the ML model is far better than rules (+0.19 macro-F1). On **unseen** merchants, the ML model alone is *no better* than rules, but the **hybrid beats both by ~0.13–0.18**. The two approaches fail in complementary ways.

### Error analysis

From `reports/errors_unseen_merchant.csv` and the per-category scores:

- **Unseen brand names are the ML model's blind spot.** Almost all of its unseen-merchant errors are brands like `STARBUCKS`, `AMAZON.AE`, `UDEMY`, `DELIVEROO`, `SHAKE SHACK`. Nothing in the characters of "starbucks" says *coffee*; that is world knowledge, which only the rules carry. Dining F1 drops to 0.31 for LogReg alone versus 0.87 for rules.
- **Generic local merchants are the rules' blind spot.** The model generalizes from words like *bistro*, *baqala*, *physiotherapy* or *holiday homes* to merchants it has never seen, while rules only know the keywords someone thought to write (rules score F1 0.15 on `Other`).
- **Multi-purpose stores are inherently ambiguous.** Hypermarkets that also sell electronics (`CHOITHRAMS`, `CARREFOUR`) and food-delivery apps that also deliver groceries cause Groceries ↔ Shopping ↔ Dining confusion. The synthetic data injects 2% label noise of this kind on purpose.
- **Person-to-person transfers vs. income.** `TRF FROM <name>` (money in) is labeled Income, but the rule for `trf` says Transfers. The amount sign token helps the model here, while rules can't see it.
- **Caveat:** the unseen-merchant split is dominated by a few high-volume merchants (one split put most `STARBUCKS` rows in test), so its numbers vary more between seeds than the random split's.

---

## 🚀 Quick Start

```powershell
git clone https://github.com/<your-username>/spendsense.git
cd spendsense
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Generate synthetic data and train (also writes the evaluation report to reports/)
python -m spendsense.synth --rows 5000 --out data/sample/transactions.csv
python -m spendsense.train --data data/sample/transactions.csv

# Launch the dashboard
streamlit run app/streamlit_app.py
```

The dashboard trains a model automatically on first run if none exists.

**Importing your bank statements:** open **📥 Import a bank statement** in the sidebar, pick or create an account (e.g. "Emirates NBD current"), and upload a CSV. Columns are auto-detected; check the parsed preview and fix the mapping or the date format (day-first vs month-first) if needed, then click **Import**. Transactions are categorized and saved to `data/user/spendsense.db`, a local SQLite file (git-ignored, unencrypted). Use **Period** in the sidebar to view any date range, and the **📥 Imports** tab to see or undo past imports. Want to try it without real data? On an empty history, click *Load the synthetic sample as a demo account*, or switch the sidebar to *Sample data (demo)*.

**Duplicate detection.** You can import overlapping statements (say Jan–Mar, then Feb–Apr); rows already stored are skipped. Few banks export a reliable unique ID, so each row is matched on the strongest key the file offers:

1. The bank's **transaction ID** (e.g. Wise, Monzo), if every row has one and they're unique.
2. Otherwise **date + amount + description**, plus the **time** and **running balance** when the file has them. The balance after each transaction tells two identical same-day purchases apart.
3. Identical rows within a file are counted, so if the database already has two "CAFE 15.00 on 3 Mar" rows and a new file has three, exactly one is added.

Re-uploading the exact same file into the same account is recognized and ignored. Duplicates are checked per account, so the same purchase in two different accounts isn't merged.

**Training on your own labeled data:** any CSV with a description, amount and `category` column works:

```bash
python -m spendsense.train --data data/raw/my_labeled.csv --model svm
```

Corrections you save in the app are stored on the transaction in the database and in `data/user/corrections.csv` (git-ignored). They override predictions for identical transactions straight away and are added to the training data (weighted 3×) when you click **Retrain**. Retraining re-categorizes your stored history, except rows you corrected by hand.

Live demo: _<Streamlit Community Cloud / Hugging Face Spaces link>_

---

## 📁 Project Structure

```
spendsense/
├── app/
│   └── streamlit_app.py        # Dashboard UI
├── .streamlit/config.toml      # Telemetry off, localhost only
├── data/
│   ├── raw/                    # Your real data (git-ignored, never committed)
│   ├── user/                   # Your database, corrections + budgets (git-ignored)
│   └── sample/                 # Synthetic sample data
├── models/                     # Trained models (git-ignored)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model_comparison.ipynb
├── reports/
│   ├── figures/                # Confusion matrices
│   ├── results.json / results.md
│   └── errors_*.csv            # Misclassified test rows for error analysis
├── src/spendsense/
│   ├── __init__.py             # Category list
│   ├── ingest.py               # CSV loading + column mapping
│   ├── preprocess.py           # Text cleaning + amount tokens
│   ├── rules.py                # Keyword baseline
│   ├── model.py                # ML pipeline definitions
│   ├── train.py                # Training + evaluation
│   ├── predict.py              # Hybrid inference + confidence
│   ├── corrections.py          # Human-in-the-loop corrections store
│   ├── store.py                # SQLite transaction history + duplicate detection
│   ├── categories.py           # User-defined categories + keyword rules
│   ├── budget.py               # Budget alerts
│   └── synth.py                # Synthetic data generator
├── tests/
├── .github/workflows/ci.yml
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🧪 Running Tests

```bash
pytest -q
```

The suite covers parsing, normalization, rules, budgets, training/evaluation, corrections and a headless smoke test of the dashboard.

---

## ⚠️ Limitations

- Trained mostly on synthetic data; accuracy on real bank formats will vary
- The keyword rules and synthetic merchants are UAE-flavoured (DEWA, Salik, Carrefour…); edit `rules.py` / `synth.py` for your region
- English-language descriptions only (for now)
- Custom categories can't be renamed yet (delete and re-create instead), and the model only learns them from your corrections

## 🛣️ Roadmap

- [ ] Sentence-transformer model (Model C)
- [ ] Encrypted database (SQLCipher) with a passphrase
- [ ] OFX/QFX import
- [x] Custom user-defined categories
- [ ] Multi-language transaction support
- [ ] Receipt photo OCR
- [ ] Recurring subscription detection
- [ ] Spending forecast for next month

---

## 📄 License

MIT © Ayesha Muiz Meer

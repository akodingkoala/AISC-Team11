"""
Week 1 baseline: basic train -> test on job/internship postings (scam or real).

How to run (from the repo root):
    pip install pandas scikit-learn
    python src/baseline_model.py

Expects the Kaggle file at data/fake_job_postings.csv
(the "Real or Fake Job Posting" / EMSCAD dataset: 17,880 rows, target column `fraudulent`).
If you switch to the internship dataset, change DATA_PATH, TARGET and TEXT_COLS below.
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- settings
DATA_PATH = Path("data/fake_job_postings.csv")
TARGET = "fraudulent"  # 1 = scam, 0 = real
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
SEED = 42       # same seed = everyone on the team gets the same split
CUTOFF = 0.5    # score at or above this = predict "scam"

# ---------------------------------------------------------------- 1. load + look at the data
df = pd.read_csv(DATA_PATH)
print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
print("\nClass balance (this matters a LOT):")
print(df[TARGET].value_counts(normalize=True).round(3))
print("\nMissing values per column (top 8):")
print(df.isna().mean().sort_values(ascending=False).head(8).round(3))

# ---------------------------------------------------------------- 2. clean + make features
for c in TEXT_COLS:
    df[c] = df[c].fillna("")  # missing text -> empty string

all_text = df[TEXT_COLS].agg(" ".join, axis=1)
df["n_missing_fields"] = df[TEXT_COLS].eq("").sum(axis=1)
df["desc_length"] = df["description"].str.len()
df["mentions_money"] = all_text.str.contains(
    r"\$|earn|cash|payment|wire|fee", case=False, regex=True
).astype(int)

FEATURES = ["telecommuting", "has_company_logo", "has_questions",
            "n_missing_fields", "desc_length", "mentions_money"]
X = df[FEATURES]   # the clues
y = df[TARGET]     # the answer we want to predict

# ---------------------------------------------------------------- 3. split
# Hide 20% of postings from the model. stratify=y keeps the same % of scams in both halves.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
print(f"\nTrain rows: {len(X_train):,}   Test rows: {len(X_test):,}")

# ---------------------------------------------------------------- 4. train
model = LinearRegression()
model.fit(X_train, y_train)

print("\nCoefficients (+ pushes toward scam, - toward real):")
for name, coef in zip(FEATURES, model.coef_):
    print(f"  {name:18s} {coef:+.4f}")

# ---------------------------------------------------------------- 5. test
scores = model.predict(X_test)                 # a number per posting, not yes/no
y_pred = (scores >= CUTOFF).astype(int)        # turn the number into scam (1) / real (0)

print("\nConfusion matrix [[real->real, real->scam], [scam->real, scam->scam]]:")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["real", "scam"], zero_division=0))

# Why accuracy alone lies: compare with a "model" that always says real.
always_real = accuracy_score(y_test, [0] * len(y_test))
print(f"Our accuracy:          {accuracy_score(y_test, y_pred):.3f}")
print(f"'Always say real' acc: {always_real:.3f}   <- catches zero scams!")
print("So look at the 'scam' row above: recall = % of scams we caught.")

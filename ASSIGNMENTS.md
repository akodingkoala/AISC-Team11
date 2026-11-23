# AISC Team 11 — Assignments (due Tue Nov 24, 11:59 pm)

**Done by Friday means:** (1) your file is on your own branch, (2) it runs on the real Kaggle data, (3) a Pull Request into `main` is open with your printed output pasted in.

Aditi's branch lands on `main` first — everyone else's code imports her `src/data.py`, so start after that.

| Person | Branch | File to create | Turn in |
|---|---|---|---|
| Aditi | `add-aditi` | `src/data.py`, `src/logreg_baseline.py`, `requirements.txt`, `.gitignore` | Merged into main by Thu noon |
| Kelan | `add-kelan` | `src/compare_models.py` | PR + results table |
| Jacob | `add-jacob` | `src/features.py` | PR + red-flag table + both F1 lines |
| Juna | `add-juna` | `src/evaluate.py` | PR + CV scores + the 2 PNGs in `figures/` |
| Mateo | `add-Mateo` | `src/tune.py` (already pushed: pull main and re-run) | PR + best settings + test report |
| Christy | `add-christy` | `app.py` (repo ROOT, not src/) | PR + screenshot of the app |

---

## Everyone: setup + git steps

**One-time setup**
1. `git clone https://github.com/akodingkoala/aisc-team11` then `cd aisc-team11`
2. Mac: `python3 -m venv .venv` then `source .venv/bin/activate`. Windows: `python -m venv .venv` then `.venv\Scripts\activate`. You should see `(.venv)` at the start of the line. Do the activate step every time you open a new terminal.
3. Download ONE CSV, `fake_job_postings.csv`, from https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction (the Download button is on that /datasets/ page, not on notebook pages). No Kaggle account? Same file: https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction → Files and versions. Put it in a `data/` folder in the repo root: `data/fake_job_postings.csv`
   (Never commit `data/` — it's gitignored.)
4. After Aditi's code is on main: `git pull` then `pip install -r requirements.txt`

**Use YOUR existing branch and push** (each of you already has one: `add-kelan`, `add-jacob`, `add-juna`, `add-Mateo` (capital M), `add-christy`. Aditi makes a new `add-aditi`.)
```bash
git fetch origin
git checkout add-kelan            # your branch name
git pull origin main              # bring in Aditi's data.py + latest main
# create your file, paste your code from below, save
python src/compare_models.py      # make sure it runs
git add src/compare_models.py
git commit -m "Add model comparison"
git push origin add-kelan
```
If `git pull origin main` opens a text editor for a merge message, just save and close it. If it says there's a conflict in README.md, keep main's version: `git checkout --theirs README.md && git add README.md && git commit`.

Then on GitHub: **Compare & pull request** (or Pull requests → New → base `main` ← your branch) → into `main` → paste what your script printed in the description.

**Rules:** never push straight to `main`, never commit `data/` or `models/`, always run scripts from the repo root (`python src/...`).

---

## Aditi — shared data loader + logistic regression baseline (merge FIRST)

Branch `add-aditi`. Also: clean up the README (team list + setup steps). Keep everyone's `add-<name>` branches — that's where they push.

**Run:** `python src/logreg_baseline.py`. Uses only the job-postings dataset (17,880 real postings, ~5% scams). The internship loader is still in `data.py` if we add that dataset later.

**`requirements.txt`**

```
pandas
scikit-learn
joblib
matplotlib
seaborn
streamlit
```

**`.gitignore`** — add this line at the bottom:
```
models/
```


**`src/data.py`**

```python
"""
Shared data loading for the whole team. Everyone imports from here:

    from data import load_data, split
    df = load_data("jobs")          # columns: text, label (1 = scam), source
    train, test = split(df)

Put the Kaggle CSVs in data/ (gitignored):
    data/fake_job_postings.csv   (job ads, target `fraudulent`)
    data/internship_scams.csv    (internships)
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

JOBS_PATH = Path("data/fake_job_postings.csv")
INTERN_PATH = Path("data/internship_scams.csv")
INTERN_LABEL = None  # set to the real column name if auto-detect guesses wrong
SEED = 42            # same seed = same split for everyone

JOB_TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
LABEL_GUESSES = ["fraudulent", "is_scam", "scam", "is_fake", "fake", "label", "class", "target"]
SCAM_WORDS = ("scam", "fake", "fraud", "1", "true", "yes")


def to_binary(series: pd.Series) -> pd.Series:
    """Turn labels like 1/0, True/False, 'scam'/'legit' into 1 = scam, 0 = real."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    s = series.astype(str).str.strip().str.lower()
    return s.apply(lambda v: int(any(w in v for w in SCAM_WORDS) and "not" not in v and "non" not in v))


def load_jobs() -> pd.DataFrame:
    df = pd.read_csv(JOBS_PATH)
    text = df[JOB_TEXT_COLS].fillna("").agg(" ".join, axis=1)
    return pd.DataFrame({"text": text, "label": df["fraudulent"].astype(int), "source": "jobs"})


def load_internships() -> pd.DataFrame:
    df = pd.read_csv(INTERN_PATH)
    label_col = INTERN_LABEL or next((c for c in LABEL_GUESSES if c in df.columns), None)
    if label_col is None:
        raise SystemExit(f"Couldn't find the label column. Columns are:\n{list(df.columns)}\n"
                         "Set INTERN_LABEL in src/data.py.")
    text_cols = [c for c in df.columns if c != label_col and df[c].dtype == object]
    text = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1)
    return pd.DataFrame({"text": text, "label": to_binary(df[label_col]), "source": "intern"})


def load_data(which: str = "both") -> pd.DataFrame:
    """which = 'jobs', 'intern', or 'both'."""
    parts = []
    if which in ("jobs", "both"):
        parts.append(load_jobs())
    if which in ("intern", "both"):
        parts.append(load_internships())
    return pd.concat(parts, ignore_index=True)


def split(df: pd.DataFrame, test_size: float = 0.2):
    """80/20 split that keeps the same scam % and dataset mix in both halves."""
    strat = df["source"] + "_" + df["label"].astype(str)
    return train_test_split(df, test_size=test_size, random_state=SEED, stratify=strat)
```


**`src/logreg_baseline.py`**

```python
"""
Baseline logistic regression: scam vs real job/internship postings.

How to run (from the repo root):
    pip install -r requirements.txt
    python src/logreg_baseline.py                  # both datasets combined
    python src/logreg_baseline.py --data jobs      # just job ads
    python src/logreg_baseline.py --data intern    # just internships
"""

import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from data import load_data, split

MODEL_PATH = Path("models/logreg_baseline.joblib")


def build_model():
    return Pipeline([
        # Words -> numbers. Ignore super-rare words and common English filler.
        ("tfidf", TfidfVectorizer(stop_words="english", min_df=2, max_features=50_000,
                                  ngram_range=(1, 2), sublinear_tf=True)),
        # class_weight="balanced" makes missing a scam cost more, since scams are rare.
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["jobs", "intern", "both"], default="jobs")
    args = parser.parse_args()

    df = load_data(args.data)
    print(f"Rows: {len(df):,}")
    print("Scam share by dataset (imbalance matters!):")
    print(df.groupby("source")["label"].agg(["count", "mean"]).round(3))

    train, test = split(df)
    model = build_model()
    model.fit(train["text"], train["label"])

    pred = model.predict(test["text"])
    print("\nConfusion matrix [[real->real, real->scam], [scam->real, scam->scam]]:")
    print(confusion_matrix(test["label"], pred))
    print(classification_report(test["label"], pred, target_names=["real", "scam"], zero_division=0))

    if test["source"].nunique() > 1:
        print("Scam F1 per dataset:")
        for src, g in test.groupby("source"):
            print(f"  {src:7s} {f1_score(g['label'], model.predict(g['text']), zero_division=0):.3f}")

    words = model.named_steps["tfidf"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    top = sorted(zip(coefs, words), reverse=True)[:15]
    print("\nTop scam words:", ", ".join(w for _, w in top))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
```


---

## Kelan — compare classifiers

Branch `add-kelan`. Trains logistic regression, random forest and naive Bayes on the same split and prints scam precision / recall / F1.

**Run:** `python src/compare_models.py`. In the PR, paste the table and say which model wins on scam F1.


**`src/compare_models.py`**

```python
"""
KELAN — Week 2: compare classifiers on the same split.

Logistic regression vs random forest vs naive Bayes, all on TF-IDF text.
Run:  python src/compare_models.py
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from data import load_data, split

MODELS = {
    "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            n_jobs=-1, random_state=42),
    "naive_bayes": MultinomialNB(),
}


def main():
    df = load_data("jobs")
    train, test = split(df)

    rows = []
    for name, clf in MODELS.items():
        model = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", min_df=2, max_features=50_000)),
            ("clf", clf),
        ])
        model.fit(train["text"], train["label"])
        pred = model.predict(test["text"])
        rows.append({
            "model": name,
            "scam_precision": precision_score(test["label"], pred, zero_division=0),
            "scam_recall": recall_score(test["label"], pred, zero_division=0),
            "scam_f1": f1_score(test["label"], pred, zero_division=0),
        })
        print(f"done: {name}")

    results = pd.DataFrame(rows).sort_values("scam_f1", ascending=False).round(3)
    print("\n", results.to_string(index=False))
    print("\nRecall = % of scams we caught. Precision = % of our 'scam' flags that were right.")


if __name__ == "__main__":
    main()
```


---

## Jacob — red-flag features

Branch `add-jacob`. Adds hand-made scam signals (fees, WhatsApp/Telegram, urgency, bank info, ALL CAPS, '!') on top of the words and checks if they help. Feel free to add patterns to `RED_FLAGS`.

**Run:** `python src/features.py`. In the PR, paste the red-flag table and the two F1 lines.


**`src/features.py`**

```python
"""
JACOB — Week 2: feature engineering.

Hand-made "red flag" features (work on BOTH datasets because they only use the text),
combined with TF-IDF words. Then checks whether they beat words alone.
Run:  python src/features.py
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import load_data, split

RED_FLAGS = {
    "mentions_fee": r"\b(?:fee|deposit|registration|pay to|payment required)\b",
    "mentions_money": r"\$|\bcash\b|\bearn\b|per week|per day",
    "off_platform_contact": r"whatsapp|telegram|signal app|text me|gmail\.com|yahoo\.com",
    "urgency": r"\burgent\b|immediate(?:ly)? start|apply now|limited (?:spots|slots)",
    "no_experience": r"no experience|anyone can|no skills",
    "asks_personal_info": r"\bssn\b|social security|bank (?:details|account)|id card",
}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with numeric red-flag columns added."""
    out = df.copy()
    t = out["text"].fillna("")
    for name, pattern in RED_FLAGS.items():
        out[name] = t.str.contains(pattern, case=False, regex=True).astype(int)
    out["text_length"] = t.str.len()
    out["exclamations"] = t.str.count("!")
    out["caps_ratio"] = t.apply(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    return out


NUMERIC = list(RED_FLAGS) + ["text_length", "exclamations", "caps_ratio"]


def build_model(use_flags: bool = True):
    parts = [("words", TfidfVectorizer(stop_words="english", min_df=2, max_features=50_000), "text")]
    if use_flags:
        parts.append(("flags", StandardScaler(), NUMERIC))
    return Pipeline([
        ("features", ColumnTransformer(parts)),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def main():
    df = add_features(load_data("jobs"))
    train, test = split(df)

    print("How often each red flag shows up (scam vs real):")
    print(df.groupby("label")[list(RED_FLAGS)].mean().T.rename(columns={0: "real", 1: "scam"}).round(3))

    for use_flags in (False, True):
        model = build_model(use_flags)
        model.fit(train, train["label"])
        pred = model.predict(test)
        label = "words + red flags" if use_flags else "words only      "
        print(f"{label}  scam F1 = {f1_score(test['label'], pred):.3f}   "
              f"recall = {recall_score(test['label'], pred):.3f}")


if __name__ == "__main__":
    main()
```


---

## Juna — evaluation + charts

Branch `add-juna`. 5-fold cross-validation + confusion-matrix heatmap + precision-recall curve saved to `figures/` (these go in the showcase slides — commit the PNGs).

**Run:** `python src/evaluate.py`. In the PR, paste the cross-validation numbers.


**`src/evaluate.py`**

```python
"""
JUNA — Week 3: evaluation + charts.

5-fold cross-validation, confusion-matrix heatmap, precision-recall curve.
Saves charts to figures/ (use them in the showcase slides).
Run:  python src/evaluate.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to files, no popup windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

from data import load_data, split
from logreg_baseline import build_model

FIG_DIR = Path("figures")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    df = load_data("jobs")

    # 1. K-fold cross-validation: train/test 5 times on different slices -> more honest score.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(build_model(), df["text"], df["label"], cv=cv,
                            scoring=["f1", "recall", "precision", "roc_auc"])
    print("5-fold cross-validation (mean ± std):")
    for m in ["f1", "recall", "precision", "roc_auc"]:
        s = scores[f"test_{m}"]
        print(f"  {m:10s} {s.mean():.3f} ± {s.std():.3f}")

    # 2. One train/test split for the charts.
    train, test = split(df)
    model = build_model().fit(train["text"], train["label"])
    pred = model.predict(test["text"])
    proba = model.predict_proba(test["text"])[:, 1]
    print(f"\nTest ROC-AUC: {roc_auc_score(test['label'], proba):.3f}")

    # Confusion matrix heatmap
    cm = confusion_matrix(test["label"], pred)
    plt.figure(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["real", "scam"], yticklabels=["real", "scam"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix")
    plt.tight_layout(); plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=150); plt.close()

    # Precision-recall curve (better than ROC when scams are rare)
    PrecisionRecallDisplay.from_predictions(test["label"], proba, name="LogReg")
    plt.title("Precision vs recall"); plt.tight_layout()
    plt.savefig(FIG_DIR / "precision_recall.png", dpi=150); plt.close()

    print(f"Saved charts to {FIG_DIR}/")


if __name__ == "__main__":
    main()
```


---

## Mateo — hyperparameter tuning

Branch `add-Mateo`. GridSearchCV over 12 setting combos; saves the best model to `models/best_model.joblib` (Christy's app loads it). Takes a few minutes. Don't commit the .joblib.

**Run:** `python src/tune.py`. In the PR, paste the best settings and the test report.


**`src/tune.py`**

```python
"""
MATEO — Week 4: hyperparameter tuning.

Tries different settings with GridSearchCV and saves the best model
to models/best_model.joblib (Christy's app loads this file).
Run:  python src/tune.py          (takes a few minutes)
"""

from pathlib import Path

import joblib
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from data import load_data, split
from logreg_baseline import build_model

BEST_PATH = Path("models/best_model.joblib")

# Settings to try. Names = "<pipeline step>__<parameter>".
PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],   # single words vs word pairs too
    "tfidf__min_df": [2, 5],                  # ignore words seen in fewer than N postings
    "clf__C": [0.1, 1, 10],                   # smaller C = simpler model (less overfitting)
}


def main():
    df = load_data("jobs")
    train, test = split(df)

    search = GridSearchCV(
        build_model(), PARAM_GRID, scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=-1, verbose=1,
    )
    search.fit(train["text"], train["label"])

    print(f"\nBest settings: {search.best_params_}")
    print(f"Best cross-val F1: {search.best_score_:.3f}")

    pred = search.best_estimator_.predict(test["text"])
    print("\nOn the held-out test set:")
    print(classification_report(test["label"], pred, target_names=["real", "scam"], zero_division=0))

    BEST_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, BEST_PATH)
    print(f"Saved -> {BEST_PATH}")


if __name__ == "__main__":
    main()
```


---

## Christy — Streamlit demo app

Branch `add-christy`. Paste a posting → scam %, red/yellow/green verdict, suspicious words, stale-posting warning (>45 days). Loads Mateo's tuned model if it exists, otherwise the baseline. Style it however you like.

**Run:** first `python src/logreg_baseline.py` (makes a model), then `streamlit run app.py`. In the PR, add a screenshot.


**`app.py`**

```python
"""
CHRISTY — Week 5/6: Streamlit app.

Paste a job/internship posting -> scam probability, the words that drove it,
and a "stale posting" warning if it's been up too long.

Run (from repo root, after someone has run src/logreg_baseline.py or src/tune.py):
    streamlit run app.py
"""

from datetime import date
from pathlib import Path

import joblib
import streamlit as st

MODEL_PATHS = [Path("models/best_model.joblib"), Path("models/logreg_baseline.joblib")]
STALE_DAYS = 45  # postings older than this get a warning


@st.cache_resource
def load_model():
    for p in MODEL_PATHS:
        if p.exists():
            return joblib.load(p), p.name
    return None, None


def top_words(model, text, n=8):
    """Words in THIS posting that pushed the score toward scam."""
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    vec = tfidf.transform([text])
    words = tfidf.get_feature_names_out()
    contrib = vec.multiply(clf.coef_[0]).toarray()[0]
    idx = contrib.argsort()[::-1][:n]
    return [words[i] for i in idx if contrib[i] > 0]


st.set_page_config(page_title="Job Scam Checker", page_icon="🔍")
st.title("🔍 Job & Internship Scam Checker")
st.caption("AISC Team 11 — paste a posting to check if it looks real.")

model, model_name = load_model()
if model is None:
    st.error("No trained model found. Run `python src/logreg_baseline.py` first.")
    st.stop()

text = st.text_area("Paste the posting (title + description)", height=220)
posted = st.date_input("When was it posted? (optional)", value=None)

if st.button("Check posting", type="primary") and text.strip():
    p = model.predict_proba([text])[0, 1]
    st.metric("Scam probability", f"{p:.0%}")
    if p >= 0.7:
        st.error("🚩 Likely a scam. Don't send money or personal info.")
    elif p >= 0.4:
        st.warning("⚠️ Some red flags. Verify the company before applying.")
    else:
        st.success("✅ Looks like a real posting.")

    flags = top_words(model, text)
    if flags:
        st.write("**Words that raised the score:**", ", ".join(flags))

    if posted:
        age = (date.today() - posted).days
        if age > STALE_DAYS:
            st.warning(f"🕒 Stale posting: up for {age} days. It may already be filled.")

st.divider()
st.caption(f"Model: {model_name}")
```


---

## Timeline to the Dec 2 showcase
1. **Sun Nov 22:** Aditi's PR merged. Everyone `git pull origin main` + `pip install -r requirements.txt`.
2. **Tue Nov 24, 11:59 pm:** All five PRs open with output pasted in.
3. **Wed Nov 25:** PRs merged; team picks the final model.
4. **Nov 26–29 (Thanksgiving):** Light — Mateo re-tunes, Christy polishes the app.
5. **Sun Nov 30:** Full demo dry run.
6. **Mon Dec 1:** Pitch practice.
7. **Wed Dec 2:** Showcase.

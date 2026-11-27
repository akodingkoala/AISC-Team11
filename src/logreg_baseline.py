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

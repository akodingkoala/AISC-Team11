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
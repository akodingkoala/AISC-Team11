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

    df = load_data("both")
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
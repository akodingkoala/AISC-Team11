"""
JACOB - Week 2: feature engineering.

Hand-made "red flag" features (work on BOTH datasets because they only use the text),
combined with TF-IDF words. Then checks whether they beat words alone.

Run: python src/features.py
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
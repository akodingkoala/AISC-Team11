"""
Shared data loading for the whole team. Everyone imports from here:

    from data import load_data, split
    df = load_data("jobs")          # columns: text, label (1 = scam), source
    train, test = split(df)

You only need ONE file in data/ (gitignored):
    data/fake_job_postings.csv   (job ads, target `fraudulent`)

The internship loader below is an OPTIONAL extra. If data/internship_scams.csv
isn't there, it's skipped automatically -- you do NOT need to download it.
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


def load_data(which: str = "jobs") -> pd.DataFrame:
    """which = 'jobs' (default), 'intern', or 'both'.

    'both' quietly falls back to job postings only if the optional
    internship CSV isn't in data/, so older copies of scripts still run.
    """
    parts = []
    if which in ("jobs", "both"):
        parts.append(load_jobs())
    if which in ("intern", "both"):
        if INTERN_PATH.exists():
            parts.append(load_internships())
        elif which == "intern":
            raise SystemExit(f"{INTERN_PATH} not found. The internship dataset is optional; "
                             "use load_data('jobs') instead.")
        else:
            print(f"(Skipping optional {INTERN_PATH}: not found. Using job postings only.)")
    return pd.concat(parts, ignore_index=True)


def split(df: pd.DataFrame, test_size: float = 0.2):
    """80/20 split that keeps the same scam % and dataset mix in both halves."""
    strat = df["source"] + "_" + df["label"].astype(str)
    return train_test_split(df, test_size=test_size, random_state=SEED, stratify=strat)

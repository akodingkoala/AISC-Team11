"""
Web API for the scam checker (program week 5: model serving with FastAPI).

Endpoints:
  POST /predict   {"text": "..."}                         -> scam probability + top words
  POST /company   {"company": "...", "website": "...", "email": "..."}  -> company red flags
  POST /check     both at once (what the app or a browser extension would call)

Run (from the repo root, after src/tune.py or src/logreg_baseline.py has saved a model):
    uvicorn src.api:app --reload
Then open http://127.0.0.1:8000/docs to try every endpoint in your browser.
"""

from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:  # works both as `uvicorn src.api:app` and `python src/api.py`
    from src.company_check import check_company
except ImportError:
    from company_check import check_company

MODEL_PATHS = [Path("models/best_model.joblib"), Path("models/logreg_baseline.joblib")]

app = FastAPI(title="Job & Internship Scam Checker API", version="1.0")


def load_model():
    for p in MODEL_PATHS:
        if p.exists():
            return joblib.load(p), p.name
    return None, None


MODEL, MODEL_NAME = load_model()


class Posting(BaseModel):
    text: str


class Company(BaseModel):
    company: str
    website: str = ""
    email: str = ""


class FullCheck(BaseModel):
    text: str
    company: str = ""
    website: str = ""
    email: str = ""


def score_posting(text: str) -> dict:
    if MODEL is None:
        raise HTTPException(503, "No trained model found. Run `python src/tune.py` first.")
    if not text.strip():
        raise HTTPException(400, "Posting text is empty.")
    p = float(MODEL.predict_proba([text])[0, 1])
    verdict = "likely scam" if p >= 0.7 else "some red flags" if p >= 0.4 else "looks real"

    tfidf, clf = MODEL.named_steps["tfidf"], MODEL.named_steps["clf"]
    contrib = tfidf.transform([text]).multiply(clf.coef_[0]).toarray()[0]
    words = tfidf.get_feature_names_out()
    top = [words[i] for i in contrib.argsort()[::-1][:8] if contrib[i] > 0]

    return {"scam_probability": round(p, 3), "verdict": verdict, "suspicious_words": top}


@app.get("/")
def home():
    return {"status": "ok", "model": MODEL_NAME, "docs": "/docs"}


@app.post("/predict")
def predict(posting: Posting):
    return score_posting(posting.text)


@app.post("/company")
def company(info: Company):
    if not info.company.strip():
        raise HTTPException(400, "Company name is empty.")
    return check_company(info.company, info.website, info.email)


@app.post("/check")
def full_check(req: FullCheck):
    result = {"posting": score_posting(req.text)}
    if req.company.strip():
        result["company"] = check_company(req.company, req.website, req.email)
    return result

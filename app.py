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
from src.company_section import show_company_check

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
show_company_check()
st.divider()
st.caption(f"Model: {model_name}")
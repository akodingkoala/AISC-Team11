"""
CHRISTY — Week 5/6: Streamlit app.

Paste a job/internship posting -> scam probability, the words that drove it,
and a "stale posting" warning if it's been up too long.

Run (from repo root):
    streamlit run app.py

Uses models/best_model.joblib (from src/tune.py) or models/logreg_baseline.joblib if one
exists. If neither does (for example on Streamlit Community Cloud), it downloads the
dataset and trains the tuned model on first start (about a minute), then reuses it.
"""

from datetime import date
from pathlib import Path

import html

import joblib
import streamlit as st
from src.company_section import show_company_check

MODEL_PATHS = [Path("models/best_model.joblib"), Path("models/logreg_baseline.joblib")]
STALE_DAYS = 45  # postings older than this get a warning


DATA_URL = ("https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction"
            "/resolve/main/fake_job_postings.csv")


def train_tuned_model():
    """Train the final tuned model (best settings from src/tune.py) on all postings."""
    import urllib.request

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from src.data import JOBS_PATH, load_jobs

    if not JOBS_PATH.exists():
        JOBS_PATH.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, JOBS_PATH)
    df = load_jobs()
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", min_df=2, max_features=50_000,
                                  ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=10)),
    ])
    model.fit(df["text"], df["label"])
    return model


@st.cache_resource(show_spinner="First start: downloading data and training the model (about a minute)...")
def _cached_model():
    # Errors aren't cached, so a failed download is retried on the next visit.
    for p in MODEL_PATHS:
        if p.exists():
            return joblib.load(p), p.name
    return train_tuned_model(), "tuned logistic regression (trained on startup)"


def load_model():
    try:
        return _cached_model()
    except Exception as e:  # no internet, download blocked, etc.
        st.warning(f"Couldn't download the data to train a model: {e}")
        return None, None


def top_words(model, text, n=8):
    """Words in THIS posting that pushed the score toward scam."""
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    vec = tfidf.transform([text])
    words = tfidf.get_feature_names_out()
    contrib = vec.multiply(clf.coef_[0]).toarray()[0]
    idx = contrib.argsort()[::-1][:n]
    return [words[i] for i in idx if contrib[i] > 0]


EXAMPLES = {
    "Real internship": (
        "Software Engineering Intern (Summer 2027). Our product team is looking for a software "
        "engineering intern to help build features for our web platform. You will work with a mentor, "
        "write and review code in Python and JavaScript, join daily standups, and present a project at "
        "the end of the summer. Requirements: pursuing a degree in computer science or a related field, "
        "experience with Git, strong communication skills. Benefits: paid internship, housing stipend, "
        "mentorship program."
    ),
    "Suspicious posting": (
        "Data Entry Clerk - Work From Home. Earn $500 per week from home! No experience needed, anyone "
        "can do it. Flexible hours, immediate start. Administrative assistant and receptionist duties. "
        "Apply using link below and send your details to get started. Limited spots, apply now to earn "
        "money fast."
    ),
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@400;600;700;800&display=swap');
#MainMenu, footer {visibility: hidden;}
html, body, [class*="css"], .stMarkdown, p, label, input, textarea, button {font-family: 'Nunito', sans-serif !important;}
.stApp {background: radial-gradient(circle at 10% 0%, #FFE3F0 0, transparent 40%),
                     radial-gradient(circle at 95% 15%, #E8E3FF 0, transparent 35%),
                     radial-gradient(circle at 50% 100%, #DFF7EE 0, transparent 40%), #FFF6FA;}
.block-container {padding-top: 3.5rem; max-width: 800px;}
.hero {background: linear-gradient(135deg, #FFB3D1 0%, #C9B8FF 55%, #A8E6CF 100%); border-radius: 32px;
       padding: 34px 36px 30px; color: #3D2C5C; margin-bottom: 26px; position: relative; overflow: hidden;
       box-shadow: 0 14px 34px rgba(201, 120, 170, 0.25);}
.hero .mascot {position: absolute; right: 30px; top: 22px; font-size: 64px; transform: rotate(8deg);}
.hero .eyebrow {display: inline-block; background: rgba(255,255,255,0.65); color: #B4407A; font-weight: 800;
                letter-spacing: 1.5px; font-size: 12px; text-transform: uppercase; padding: 5px 12px;
                border-radius: 999px; margin-bottom: 12px;}
.hero h1 {font-family: 'Fredoka', sans-serif !important; color: #3D2C5C; font-size: 40px; line-height: 1.1;
          margin: 0 0 8px 0; padding: 0; font-weight: 700;}
.hero p {color: #4E3F6E; font-size: 17px; margin: 0; max-width: 560px;}
.hero .pills {margin-top: 18px;}
.hero .pill {display: inline-block; background: rgba(255,255,255,0.75); color: #3D2C5C; font-weight: 700;
             border-radius: 999px; padding: 6px 14px; font-size: 13px; margin: 0 6px 6px 0;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: #FFFFFF; border-radius: 28px !important;
       border: 2px solid #FFE0EE !important; box-shadow: 0 10px 28px rgba(201, 120, 170, 0.12);}
.section-title {font-family: 'Fredoka', sans-serif !important; font-size: 24px; font-weight: 600;
                color: #3D2C5C; margin: 4px 0 2px 0;}
.section-sub {color: #7A6A96; font-size: 15px; margin-bottom: 12px;}
.stButton button {border-radius: 999px !important; font-weight: 800 !important; border: 2px solid #FFD1E4 !important;
                  background: #FFF0F7 !important; color: #B4407A !important; transition: transform .1s ease;}
.stButton button:hover {transform: translateY(-1px); border-color: #FF9EC6 !important;}
.stButton button[kind="primary"] {background: linear-gradient(90deg, #FF7EB0, #B99CFF) !important;
                  color: #FFFFFF !important; border: none !important; box-shadow: 0 6px 16px rgba(255,126,176,.35);}
textarea, input {border-radius: 18px !important;}
div[data-baseweb="textarea"], div[data-baseweb="input"], div[data-baseweb="base-input"] {border-radius: 18px !important;
                  background: #FFFAFD !important;}
.result {background: #FFFFFF; border-radius: 28px; padding: 26px 28px; margin: 18px 0 8px 0;
         border: 3px solid var(--c); box-shadow: 0 10px 28px rgba(61, 44, 92, 0.08);}
.result .top {display: flex; align-items: center; justify-content: space-between; gap: 16px;}
.result .label {display: inline-block; font-size: 12px; font-weight: 800; letter-spacing: 1.2px;
                text-transform: uppercase; color: #FFFFFF; background: var(--c); padding: 4px 12px;
                border-radius: 999px;}
.result .verdict {font-family: 'Fredoka', sans-serif !important; font-size: 26px; font-weight: 600;
                  color: #3D2C5C; margin-top: 8px;}
.result .advice {color: #6B5C86; font-size: 15px; margin-top: 4px;}
.result .pct {font-family: 'Fredoka', sans-serif !important; font-size: 54px; font-weight: 700;
              color: var(--c); line-height: 1; text-align: right;}
.result .pct small {display: block; font-family: 'Nunito', sans-serif; font-size: 11px; font-weight: 800;
                    color: #7A6A96; letter-spacing: 1px; text-transform: uppercase; margin-top: 6px;}
.meter {height: 14px; background: #F4EEFA; border-radius: 999px; margin-top: 18px; overflow: hidden;}
.meter div {height: 100%; background: linear-gradient(90deg, #A8E6CF, #FFD38A, var(--c)); border-radius: 999px;}
.meter-scale {display: flex; justify-content: space-between; font-size: 12px; color: #7A6A96;
              margin-top: 6px; font-weight: 700;}
.chips-title {font-size: 14px; font-weight: 800; color: #3D2C5C; margin-top: 18px;}
.chip {display: inline-block; background: #FFE6F1; color: #B4407A; border-radius: 999px;
       padding: 5px 13px; font-size: 14px; font-weight: 700; margin: 8px 6px 0 0;}
.note {background: #FFF4DC; border: 2px solid #FFE0A3; color: #7A5410; border-radius: 20px;
       padding: 12px 16px; font-size: 15px; margin-top: 12px;}
.flag {background: #FFFFFF; border-radius: 18px; padding: 11px 16px; margin-top: 8px; font-size: 15px;
       color: #3D2C5C; border: 2px solid #F4EEFA;}
.flag b {display: inline-block; min-width: 70px; font-size: 12px; letter-spacing: .5px;}
.flag.red {background: #FFF1F4; border-color: #FFD6DF;} .flag.red b {color: #D63E6C;}
.flag.green {background: #EFFBF5; border-color: #C9EFDD;} .flag.green b {color: #23875A;}
.foot {color: #9A8BB3; font-size: 13px; text-align: center; margin-top: 10px; font-weight: 600;}
</style>
"""

RISK = {  # (color, label, verdict, advice)
    "high": ("#E5537A", "🚩 High risk", "Likely a scam",
             "Don't send money, your SSN or bank details. Verify the company another way."),
    "medium": ("#E8961E", "👀 Medium risk", "Some red flags",
               "Check the company's real careers page before you apply."),
    "low": ("#2FA872", "✨ Low risk", "Looks like a real posting",
            "Still never pay a fee to apply or share bank details before you're hired."),
}


def risk_level(p: float) -> str:
    return "high" if p >= 0.7 else "medium" if p >= 0.4 else "low"


def result_card(p: float, words: list[str]) -> str:
    level = risk_level(p)
    color, label, verdict, advice = RISK[level]
    if level == "low":
        words = []  # on a real-looking posting, "words that raised the score" is just noise
    pct = ">99%" if p >= 0.995 else f"{p:.0%}"
    chips = "".join(f'<span class="chip">{html.escape(w)}</span>' for w in words)
    chips_block = (f'<div class="chips-title">Words that raised the score</div>{chips}' if words else "")
    return f"""
<div class="result" style="--c:{color}">
  <div class="top">
    <div><div class="label">{label}</div><div class="verdict">{verdict}</div>
         <div class="advice">{advice}</div></div>
    <div class="pct">{pct}<small>scam probability</small></div>
  </div>
  <div class="meter"><div style="width:{max(p, 0.02):.0%}"></div></div>
  <div class="meter-scale"><span>💚 Real</span><span>Some red flags</span><span>Scam 🚩</span></div>
  {chips_block}
</div>"""


def use_example(name: str):
    st.session_state["posting"] = EXAMPLES[name]
    st.session_state.pop("posting_result", None)


st.set_page_config(page_title="Job & Internship Scam Checker", page_icon="🔍", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown("""
<div class="hero">
  <div class="mascot">🔍</div>
  <div class="eyebrow">✨ AISC Team 11</div>
  <h1>Job &amp; Internship Scam Checker</h1>
  <p>Paste a job or internship posting to see how likely it is to be a scam, and why.</p>
  <div class="pills"><span class="pill">📚 Trained on 17,880 real postings</span><span class="pill">🎯 Catches ~9 in 10 scams</span><span class="pill">💯 Right 92% of the time it flags one</span></div>
</div>""", unsafe_allow_html=True)

model, model_name = load_model()
if model is None:
    st.error("No trained model found. Run `python src/tune.py` (or `python src/logreg_baseline.py`) first.")
    st.stop()

with st.container(border=True):
    st.markdown('<div class="section-title">📝 Check a posting</div>'
                '<div class="section-sub">Paste the title and description. Don\'t have one handy? Try an example.</div>',
                unsafe_allow_html=True)
    ex1, ex2, _ = st.columns([1, 1, 1.4])
    ex1.button("🌷 Real internship", on_click=use_example, args=("Real internship",), use_container_width=True)
    ex2.button("🚩 Suspicious posting", on_click=use_example, args=("Suspicious posting",), use_container_width=True)
    text = st.text_area("Posting text", key="posting", height=200, label_visibility="collapsed",
                        placeholder="e.g. Data Entry Clerk - work from home, earn $500/week...")
    posted = st.date_input("When was it posted? (optional, for the stale-posting check)", value=None)
    check = st.button("✨ Check posting", type="primary", use_container_width=True)

if check and not text.strip():
    st.info("Paste a posting first, or click one of the examples.")
    st.session_state.pop("posting_result", None)
elif check:
    p = float(model.predict_proba([text])[0, 1])
    stale = (date.today() - posted).days if posted else 0
    # Kept in session state so the result stays on screen when the company check runs.
    st.session_state["posting_result"] = (p, top_words(model, text), stale)

if "posting_result" in st.session_state:
    p, words, age = st.session_state["posting_result"]
    st.markdown(result_card(p, words), unsafe_allow_html=True)
    if age > STALE_DAYS:
        st.markdown(f'<div class="note">🕒 <b>Stale posting:</b> it\'s been up for {age} days, '
                    f'so it may already be filled.</div>', unsafe_allow_html=True)

st.write("")
show_company_check()

st.markdown(f'<div class="foot">Model: {html.escape(model_name)} · Made with 💖 by AISC Team 11 · '
            f'Flags risk; it can\'t prove a posting is real or fake.</div>', unsafe_allow_html=True)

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
from src.crowd import CROWD_CSS, crowd_html
from src.pixels import favicon, pixel_svg, writing_svg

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
@import url('https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@400;500;600;700&display=swap');
#MainMenu, footer {visibility: hidden;}
html, body, .stApp, .stApp p, .stApp label, .stApp span:not([data-testid="stIconMaterial"]), .stApp div,
.stApp input, .stApp textarea, .stApp button, .stApp li, .stApp small {font-family: 'Pixelify Sans', monospace !important; letter-spacing: .2px;}
.stApp input, .stApp textarea {font-size: 17px !important;}
.stApp {background-color: #FFF6FA;
        background-image: radial-gradient(#F3D9E8 1.2px, transparent 1.2px); background-size: 22px 22px;}
.block-container {padding-top: 3.5rem; max-width: 800px;}
.stApp .pxf, .stApp h1.pxf, .stApp .pxf span {font-family: 'Pixelify Sans', monospace !important;}
svg.px {image-rendering: pixelated; display: inline-block; vertical-align: middle;}

/* header */
.hero {background: linear-gradient(135deg, #FFC6DD 0%, #D9CCFF 55%, #C4F0DE 100%); border-radius: 28px;
       padding: 32px 36px 28px; color: #3D2C5C; margin-bottom: 26px; position: relative; overflow: hidden;
       border: 3px solid #3D2C5C; box-shadow: 6px 6px 0 #3D2C5C;}
.hero .mascot {position: absolute; right: 34px; top: 26px; animation: bob 2.4s ease-in-out infinite;}
.hero .eyebrow {display: inline-block; background: #FFFFFF; color: #B4407A; font-weight: 700;
                letter-spacing: 1px; font-size: 13px; padding: 4px 12px; border: 2px solid #3D2C5C;
                border-radius: 10px; margin-bottom: 12px;}
.hero h1 {color: #3D2C5C; font-size: 40px; line-height: 1.1; margin: 0 0 8px 0; padding: 0; font-weight: 700;
          max-width: 520px;}
.hero p {color: #4E3F6E; font-size: 17px; margin: 0; max-width: 520px;}
.hero .pills {margin-top: 18px;}
.hero .pill {display: inline-block; background: #FFFFFF; color: #3D2C5C; font-weight: 600;
             border: 2px solid #3D2C5C; border-radius: 10px; padding: 4px 12px; font-size: 14px; margin: 0 6px 6px 0;}
.spark {position: absolute; animation: twinkle 1.8s ease-in-out infinite;}
.spark.s1 {right: 150px; top: 22px;} .spark.s2 {right: 22px; top: 120px; animation-delay: .6s;}
.spark.s3 {right: 128px; top: 118px; animation-delay: 1.2s;}

/* blinking eyes */
svg .blink {transform-box: fill-box; transform-origin: center; animation: blink 4s infinite;}

/* cards */
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"]:has(.section-title) {
       background: #FFFFFF; border-radius: 24px !important; border: 3px solid #3D2C5C !important;
       box-shadow: 5px 5px 0 #FFB3D1;}
.section-title {font-size: 24px; font-weight: 600; color: #3D2C5C; margin: 4px 0 2px 0;
                display: flex; align-items: center; gap: 12px;}
.section-sub {color: #6B5C86; font-size: 16px; margin-bottom: 12px;}
.stButton button {border-radius: 12px !important; font-weight: 600 !important; border: 2px solid #3D2C5C !important;
                  background: #FFF0F7 !important; color: #3D2C5C !important; box-shadow: 3px 3px 0 #3D2C5C;
                  transition: transform .08s ease, box-shadow .08s ease;}
.stButton button:hover {transform: translate(-1px, -1px); box-shadow: 4px 4px 0 #3D2C5C;}
.stButton button:active {transform: translate(2px, 2px); box-shadow: 1px 1px 0 #3D2C5C;}
.stButton button[kind="primary"] {background: #FF7EB0 !important; color: #FFFFFF !important;}
div[data-baseweb="textarea"], div[data-baseweb="input"], div[data-baseweb="base-input"] {
                  border-radius: 12px !important; background: #FFFAFD !important;}

/* result */
.result {background: #FFFFFF; border-radius: 24px; padding: 24px 28px; margin: 18px 0 8px 0;
         border: 3px solid #3D2C5C; box-shadow: 6px 6px 0 var(--c); animation: popin .35s ease-out both;}
.result .top {display: flex; align-items: center; justify-content: space-between; gap: 16px;}
.result .head {display: flex; align-items: center; gap: 16px;}
.result .icon {flex: none;}
.result .icon.high svg {transform-origin: 8% 90%; animation: wave 1.2s ease-in-out infinite;}
.result .icon.medium svg {animation: shake 2.2s ease-in-out infinite;}
.result .icon.low svg {animation: bounce 1.6s ease-in-out infinite;}
.result .label {display: inline-block; font-size: 14px; font-weight: 600; letter-spacing: 1px;
                color: #FFFFFF; background: var(--c); padding: 2px 10px; border-radius: 8px;}
.result .verdict {font-size: 28px; font-weight: 600; color: #3D2C5C; margin-top: 6px; line-height: 1.1;}
.result .advice {color: #6B5C86; font-size: 16px; margin-top: 6px;}
.result .pct {font-size: 54px; font-weight: 700; color: var(--c); line-height: 1; text-align: right;}
.result .pct small {display: block; font-size: 12px; font-weight: 600;
                    color: #7A6A96; letter-spacing: 1px; text-transform: uppercase; margin-top: 6px;}
.meter {height: 18px; background: #F4EEFA; border: 2px solid #3D2C5C; border-radius: 6px; margin-top: 20px;
        overflow: hidden; padding: 2px;}
.meter div {height: 100%; border-radius: 2px; transform-origin: left; animation: grow .8s ease-out both;
            background: repeating-linear-gradient(90deg, var(--c) 0 10px, transparent 10px 12px);}
.meter-scale {display: flex; justify-content: space-between; font-size: 13px; color: #7A6A96;
              margin-top: 6px; font-weight: 600;}
.chips-title {font-size: 16px; font-weight: 600; color: #3D2C5C; margin-top: 18px;}
.chip {display: inline-block; background: #FFE6F1; color: #B4407A; border: 2px solid #3D2C5C; border-radius: 8px;
       padding: 3px 11px; font-size: 14px; font-weight: 600; margin: 8px 6px 0 0;}
.note {background: #FFF4DC; border: 2px solid #3D2C5C; color: #7A5410; border-radius: 14px;
       padding: 12px 16px; font-size: 15px; margin-top: 12px; box-shadow: 3px 3px 0 #FFC857;}
.flag {background: #FFFFFF; border-radius: 14px; padding: 10px 16px; margin-top: 10px; font-size: 16px;
       color: #3D2C5C; border: 2px solid #3D2C5C; display: flex; align-items: center; gap: 14px;
       animation: popin .3s ease-out both;}
.flag.red {background: #FFF1F4;} .flag.green {background: #EFFBF5;}
.flag b {font-size: 13px; min-width: 46px;}
.flag.red b {color: #D63E6C;} .flag.green b {color: #23875A;}
.foot {color: #7A6A96; font-size: 14px; text-align: center; margin-top: 12px; font-weight: 700;
       display: flex; align-items: center; justify-content: center; gap: 8px;}
.foot svg {animation: beat 1.4s ease-in-out infinite;}

svg.writing .ln {transform-box: fill-box; transform-origin: left center;}
svg.writing .ln1 {animation: ln1 3.6s linear infinite;}
svg.writing .ln2 {animation: ln2 3.6s linear infinite;}
svg.writing .ln3 {animation: ln3 3.6s linear infinite;}
svg.writing .pen {animation: pen 3.6s linear infinite;}
@keyframes ln1 {0% {transform: scaleX(0);} 22%,88% {transform: scaleX(1);} 96%,100% {transform: scaleX(0);}}
@keyframes ln2 {0%,25% {transform: scaleX(0);} 47%,88% {transform: scaleX(1);} 96%,100% {transform: scaleX(0);}}
@keyframes ln3 {0%,50% {transform: scaleX(0);} 66%,88% {transform: scaleX(1);} 96%,100% {transform: scaleX(0);}}
@keyframes pen {0% {transform: translate(6px, 0);} 22% {transform: translate(21px, 0);}
  25% {transform: translate(6px, 6px);} 47% {transform: translate(21px, 6px);}
  50% {transform: translate(6px, 12px);} 66% {transform: translate(15px, 12px);}
  70% {transform: translate(15px, 10px);} 74% {transform: translate(15px, 12px);}
  88% {transform: translate(15px, 12px);} 100% {transform: translate(6px, 0);}}
@keyframes bob {0%,100% {transform: translateY(0) rotate(-4deg);} 50% {transform: translateY(-8px) rotate(4deg);}}
@keyframes blink {0%,92%,100% {transform: scaleY(1);} 95% {transform: scaleY(0.1);}}
@keyframes twinkle {0%,100% {opacity: .25; transform: scale(.7);} 50% {opacity: 1; transform: scale(1.15);}}
@keyframes wave {0%,100% {transform: rotate(-6deg);} 50% {transform: rotate(6deg);}}
@keyframes shake {0%,80%,100% {transform: translateX(0);} 85% {transform: translateX(-3px);} 90% {transform: translateX(3px);} 95% {transform: translateX(-2px);}}
@keyframes bounce {0%,100% {transform: translateY(0);} 50% {transform: translateY(-6px);}}
@keyframes beat {0%,100% {transform: scale(1);} 50% {transform: scale(1.2);}}
@keyframes popin {from {opacity: 0; transform: translateY(10px) scale(.98);} to {opacity: 1; transform: none;}}
@keyframes grow {from {transform: scaleX(0);} to {transform: scaleX(1);}}
</style>
"""

RISK = {  # (color, label, verdict, advice, icon)
    "high": ("#E5537A", "HIGH RISK", "Likely a scam",
             "Don't send money, your SSN or bank details. Verify the company another way.", "flag"),
    "medium": ("#E8961E", "MEDIUM RISK", "Some red flags",
               "Check the company's real careers page before you apply.", "warn"),
    "low": ("#2FA872", "LOW RISK", "Looks like a real posting",
            "Still never pay a fee to apply or share bank details before you're hired.", "shield"),
}


def risk_level(p: float) -> str:
    return "high" if p >= 0.7 else "medium" if p >= 0.4 else "low"


def result_card(p: float, words: list[str]) -> str:
    level = risk_level(p)
    color, label, verdict, advice, icon = RISK[level]
    if level == "low":
        words = []  # on a real-looking posting, "words that raised the score" is just noise
    pct = ">99%" if p >= 0.995 else f"{p:.0%}"
    chips = "".join(f'<span class="chip">{html.escape(w)}</span>' for w in words)
    chips_block = (f'<div class="chips-title pxf">Words that raised the score</div>{chips}' if words else "")
    return f"""
<div class="result" style="--c:{color}">
  <div class="top">
    <div class="head"><div class="icon {level}">{pixel_svg(icon, 5)}</div>
      <div><div class="label pxf">{label}</div><div class="verdict pxf">{verdict}</div>
           <div class="advice">{advice}</div></div></div>
    <div class="pct pxf">{pct}<small>scam probability</small></div>
  </div>
  <div class="meter"><div style="width:{max(p, 0.03):.0%}"></div></div>
  <div class="meter-scale pxf"><span>Real</span><span>Some red flags</span><span>Scam</span></div>
  {chips_block}
</div>"""


def use_example(name: str):
    st.session_state["posting"] = EXAMPLES[name]
    st.session_state.pop("posting_result", None)


st.set_page_config(page_title="Job & Internship Scam Checker", page_icon=favicon(), layout="centered")
st.markdown(CSS.replace("</style>", CROWD_CSS + "</style>"), unsafe_allow_html=True)
st.markdown(f"""
<div class="hero">
  <div class="mascot">{pixel_svg("mascot", 7)}</div>
  <div class="spark s1">{pixel_svg("sparkle", 4)}</div>
  <div class="spark s2">{pixel_svg("sparkle", 3)}</div>
  <div class="spark s3">{pixel_svg("sparkle", 3)}</div>
  <h1 class="pxf">Job &amp; Internship Scam Checker</h1>
  <p>Paste a job or internship posting to see how likely it is to be a scam, and why.</p>
  {crowd_html()}
  <div class="pills"><span class="pill">Trained on 17,880 real postings</span><span class="pill">Catches ~9 in 10 scams</span><span class="pill">Right 92% of the time it flags one</span></div>
</div>""", unsafe_allow_html=True)

model, model_name = load_model()
if model is None:
    st.error("No trained model found. Run `python src/tune.py` (or `python src/logreg_baseline.py`) first.")
    st.stop()

with st.container(border=True):
    st.markdown(f'<div class="section-title pxf">{writing_svg(3)} Check a posting</div>'
                '<div class="section-sub">Paste the title and description. Don\'t have one handy? Try an example.</div>',
                unsafe_allow_html=True)
    ex1, ex2, _ = st.columns([1, 1, 1.4])
    ex1.button("Real internship", on_click=use_example, args=("Real internship",), use_container_width=True)
    ex2.button("Suspicious posting", on_click=use_example, args=("Suspicious posting",), use_container_width=True)
    text = st.text_area("Posting text", key="posting", height=200, label_visibility="collapsed",
                        placeholder="e.g. Data Entry Clerk - work from home, earn $500/week...")
    posted = st.date_input("When was it posted? (optional, for the stale-posting check)", value=None)
    check = st.button("Check posting", type="primary", use_container_width=True)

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
        st.markdown(f'<div class="note"><b>Stale posting:</b> it\'s been up for {age} days, '
                    f'so it may already be filled.</div>', unsafe_allow_html=True)

st.write("")
show_company_check()

st.markdown(f'<div class="foot">Model: {html.escape(model_name)} · Made with {pixel_svg("heart", 3)} by AISC Team 11 · '
            f'Flags risk; it can\'t prove a posting is real or fake.</div>', unsafe_allow_html=True)

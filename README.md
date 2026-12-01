# Red Flag

**The job & internship scam checker.** Built for the Beginner AI Project Cycle.

**Try it live:** https://aisc-team11-5rrak5vzewvulgmd3k6mpw.streamlit.app

Fake job and internship postings target students who are eager to land their first role coming out of college or even while they are in college. They ask for "registration fees," move the conversation to WhatsApp or Telegram, or collect personal information. Red Flag lets you paste a posting and tells you how likely it is to be a scam, and why.

## What it does

Paste a job or internship posting into the app and you get:

- **A scam probability** with a red, yellow or green verdict for how likely the posting is to be fake
- **The keywords behind that score**, so you can see which words in the posting pushed it toward "scam"
- **A stale posting warning** if the posting has been up for more than 45 days (it may already be filled)
- **A company check**: enter the company name, website and recruiter email to get low / medium / high risk with red and green flags. Many fake postings borrow real company names, so this checks whether the recruiter's email matches the company (free Gmail address, lookalike domain like `amazon-careers-hiring.net`, website that doesn't load)
- **A red-flag checklist**: fees, moving you to WhatsApp or Telegram, pressure to hurry, asking for your SSN or bank details, easy-money promises and "no experience needed", each shown with the text that triggered it
- **The posting with highlights**: words the model linked to scams in pink, red-flag rule matches in yellow
- **One overall verdict** that combines the model score, the checklist and the company check, with plain-English reasons

## Results

We trained on **17,880 real job postings** (866 of them scams, about 5%) and tested on 3,576 postings the model never saw during training.

| Model | Scam precision | Scam recall | Scam F1 |
|---|---|---|---|
| Logistic regression (baseline) | 0.83 | 0.91 | 0.87 |
| **Logistic regression (tuned)** | **0.92** | **0.89** | **0.90** |

- **Precision:** when the app says "scam," how often it's right
- **Recall:** out of all the real scams, how many it caught

Tuning cut false alarms by more than half while catching almost the same number of scams. We chose logistic regression after comparing it with random forest and naive Bayes on the same data.

Because only about 5% of postings are scams, a model that always says "real" would be 95% accurate and catch zero scams. That's why we report precision, recall and F1 for the scam class instead of overall accuracy.

## How it works

1. **Text → numbers:** each posting's title, company profile, description, requirements and benefits are combined and turned into word and word-pair features with TF-IDF.
2. **Classifier:** logistic regression with balanced class weights, so missing a scam costs more than a false alarm.
3. **Tuning:** GridSearchCV tested 12 setting combinations with 3-fold cross-validation.
4. **Company check:** free lookups only (DNS, website check, Wikipedia search) compare the company name to the recruiter's email and website. No paid API keys needed.
5. **App + API:** a Streamlit page loads the saved model and scores whatever you paste in. A FastAPI web API serves the same model and company check, so a browser extension could call it later.

## You can run it yourself

**1. clone it**
```
git clone https://github.com/akodingkoala/AISC-Team11
cd AISC-Team11
```

**2. Set up Python**

Mac:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**3. Get the data**

Download `fake_job_postings.csv` from the [Real / Fake Job Posting Prediction dataset](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) on Kaggle and put it in a `data/` folder:
```
AISC-Team11/
  data/
    fake_job_postings.csv
```

**4. Train and run**
```
python src/tune.py          # trains the tuned model (5–10 min)
streamlit run app.py        # opens the app in your browser
```

No time to tune? `python src/logreg_baseline.py` trains the baseline model in under a minute, and the app uses it automatically.

**5. (Optional) Run the web API**
```
uvicorn src.api:app --reload
```
Then open http://127.0.0.1:8000/docs to try the endpoints:

| Endpoint | Send | Get back |
|---|---|---|
| `POST /predict` | `{"text": "..."}` | scam probability, verdict, suspicious words |
| `POST /company` | `{"company": "...", "website": "...", "email": "..."}` | risk level, red and green flags |
| `POST /check` | posting text + company info | both at once |

You can also check a company from the terminal:
```
python src/company_check.py "Stripe" --website stripe.com --email jobs@stripe.com
```

The company check needs an internet connection. Everything else works offline.

## Put it online (Streamlit Community Cloud, free)

1. Go to https://share.streamlit.io and sign in with the GitHub account that owns this repo.
2. **Create app** → repository `akodingkoala/AISC-Team11`, branch `main`, main file `app.py` → **Deploy**.
3. The first load downloads the dataset and trains the tuned model (about a minute). After that the app opens instantly.

The app is public to anyone with the link even though the repo is private.

## Project files

| File | What it does |
|---|---|
| `src/data.py` | Loads the dataset and makes the same train/test split for everyone |
| `src/logreg_baseline.py` | Baseline logistic regression model |
| `src/compare_models.py` | Compares logistic regression, random forest and naive Bayes |
| `src/features.py` | Tests hand-made "red flag" features (fees, urgency, off-platform contact) |
| `src/evaluate.py` | 5-fold cross-validation, confusion matrix and precision-recall chart |
| `src/tune.py` | Hyperparameter tuning; saves the final model |
| `src/company_check.py` | Company red-flag check (email vs website, lookalike domains, Wikipedia) |
| `src/red_flags.py` | Red-flag checklist, posting highlights and the combined overall verdict |
| `src/pixels.py`, `src/crowd.py` | Hand-made pixel art and animations for the app |
| `src/company_section.py` | The "Check the company" box in the app |
| `src/api.py` | FastAPI web API (`/predict`, `/company`, `/check`) |
| `src/baseline_model.py` | Week 1 first-pass train/test script |
| `app.py` | The Streamlit demo app |

## Team

| Name | Role |
|---|---|
| Aditi Dantuluri | Project manager · data loading and baseline model, API|
| Kelan | Model comparison |
| Jacob | Red-flag feature engineering |
| Juna | Evaluation and charts |
| Mateo | Hyperparameter tuning |
| Christy | Streamlit app & UI designer|

## Limitations and next steps

- The postings are from 2012–2014. Newer scam styles (crypto, Telegram recruiters, fake remote "task" jobs) may not be caught.
- The model reads only the posting text. The company check covers the website and email, but it gives red flags, not a verdict: finding a company online doesn't prove a posting is real, and small companies may not show up at all.
- Hand-made red-flag features (fees, urgency, WhatsApp/Telegram) didn't improve the model (F1 0.78 vs 0.79 with words alone), so we show them to users as a checklist instead.
- **Next:** newer and internship-specific data, and a browser extension for Handshake / LinkedIn that calls our API to flag postings where students actually apply.

## Data source

[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction), from the Employment Scam Aegean Dataset (EMSCAD) by the University of the Aegean.

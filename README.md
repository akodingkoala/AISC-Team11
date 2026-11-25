# Job & Internship Scam Checker

AISC Team 11 

Fake job and internship postings target students who are eager to land their first role coming out of college or even while they are in college. They ask for "registration fees," move the conversation to WhatsApp or Telegram, or collect personal information. Our app lets you paste a posting and tells you how likely it is to be a scam, and why.

## What it does

Paste a job or internship posting into the app and you get:

- **A scam probability** which will show in either red,yellow or green in measure of how "legit" or "fake" it is
- **The keywords that yeilded that outcome**, filters what keywords made us come to that conclusion
- **A stale posting warning** if the posting has been up for more than 45 days it is considered a stale posting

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
4. **App:** a Streamlit page loads the saved model and scores whatever you paste in.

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

## Project files

| File | What it does |
|---|---|
| `src/data.py` | Loads the dataset and makes the same train/test split for everyone |
| `src/logreg_baseline.py` | Baseline logistic regression model |
| `src/compare_models.py` | Compares logistic regression, random forest and naive Bayes |
| `src/features.py` | Tests hand-made "red flag" features (fees, urgency, off-platform contact) |
| `src/evaluate.py` | 5-fold cross-validation, confusion matrix and precision-recall chart |
| `src/tune.py` | Hyperparameter tuning; saves the final model |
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
- The model reads only the text, not the company website, email domain or salary.
- **Next:** add an internship-specific dataset, a browser extension that checks postings on job sites automatically, and a check that the company's website and email domain match.

## Data source

[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction), from the Employment Scam Aegean Dataset (EMSCAD) by the University of the Aegean.

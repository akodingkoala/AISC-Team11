"""
JUNA — Week 3: evaluation + charts.
5-fold cross-validation, confusion-matrix heatmap, precision-recall curve.
Saves charts to figures/ (use them in the showcase slides).

Run:  python src/evaluate.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # save to files, no popup windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

from data import load_data, split
from logreg_baseline import build_model

FIG_DIR = Path("figures")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    df = load_data("jobs")

    # 1. K-fold cross-validation: train/test 5 times on different slices -> more honest score.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(build_model(), df["text"], df["label"], cv=cv,
                            scoring=["f1", "recall", "precision", "roc_auc"])
    print("5-fold cross-validation (mean ± std):")
    for m in ["f1", "recall", "precision", "roc_auc"]:
        s = scores[f"test_{m}"]
        print(f"  {m:10s} {s.mean():.3f} ± {s.std():.3f}")

    # 2. One train/test split for the charts.
    train, test = split(df)
    model = build_model().fit(train["text"], train["label"])
    pred = model.predict(test["text"])
    proba = model.predict_proba(test["text"])[:, 1]
    print(f"\nTest ROC-AUC: {roc_auc_score(test['label'], proba):.3f}")

    # Confusion matrix heatmap
    cm = confusion_matrix(test["label"], pred)
    plt.figure(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["real", "scam"], yticklabels=["real", "scam"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix")
    plt.tight_layout(); plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=150); plt.close()

    # Precision-recall curve (better than ROC when scams are rare)
    PrecisionRecallDisplay.from_predictions(test["label"], proba, name="LogReg")
    plt.title("Precision vs recall"); plt.tight_layout()
    plt.savefig(FIG_DIR / "precision_recall.png", dpi=150); plt.close()
    print(f"Saved charts to {FIG_DIR}/")


if __name__ == "__main__":
    main()

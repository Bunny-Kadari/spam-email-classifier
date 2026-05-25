"""
============================================================
  Spam Email Classifier
  Project 7 | NLP | Naive Bayes + SVM
============================================================
  Author  : BUNNY KADARI
  Dataset : SMS Spam Collection (UCI / Kaggle)
            Falls back to a built-in demo dataset if not found.
  Models  : Multinomial Naive Bayes  &  Linear SVM (SVC)
  Goal    : Binary classification — Ham (0) vs Spam (1)
============================================================
"""

import os
import re
import string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

# ── NLTK downloads ────────────────────────────────────────
for pkg in ("stopwords", "punkt"):
    try:
        nltk.data.find(f"corpora/{pkg}" if pkg == "stopwords" else f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)


# ─────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────
DEMO_EMAILS = {
    "text": [
        # --- spam ---
        "WINNER!! Claim your FREE prize now! Click here: bit.ly/win999",
        "Congratulations! You've been selected for a $1000 Walmart gift card",
        "FREE entry in 2 a weekly comp to win FA Cup final tkts. Text FA to 87121",
        "URGENT! Your mobile account is due. Call 08000930705 NOW!",
        "Get rich quick! Earn $5000/week from home with no experience needed",
        "You have WON a guaranteed FREE laptop. Claim at www.prize4u.com",
        "SIX chances to win CASH! From 100 to 20,000 pounds txt CSH11 87575",
        "Todays Voda numbers ending 7,5,1,0 are selected to receive a £350 award",
        "IMPORTANT: Your loan has been approved. Call 0800-FREE now",
        "Congratulations ur awarded 500 of CD vouchers or 125gift guaranteed & Free entry",
        "Buy cheap Viagra online! 80% off. No prescription needed. www.pharma99.com",
        "IRS NOTICE: Final reminder. Pay now to avoid legal action. Call 1-800-IRS",
        # --- ham ---
        "Hey, are we still meeting for lunch tomorrow at noon?",
        "Can you send me the report before end of day? Thanks",
        "I'll be home a bit late tonight, please start dinner without me",
        "Your package has been shipped and will arrive Thursday",
        "Meeting rescheduled to 3pm in the main conference room",
        "Happy birthday! Hope you have a wonderful day",
        "Just a reminder about the team standup at 10am tomorrow",
        "The project deadline has been extended to next Friday",
        "I loved the book you recommended, just finished it last night",
        "Can you review my pull request when you get a chance?",
        "The quarterly review is scheduled for next Wednesday at 2pm",
        "Thank you for attending the webinar, here are the slides",
        "Don't forget to submit your timesheet before 5pm today",
        "Coffee machine on 3rd floor is fixed, just FYI",
    ] * 80,   # repeat to simulate a real dataset
    "label": (["spam"] * 12 + ["ham"] * 14) * 80,
}


def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    """
    Try to load the real SMS Spam Collection CSV; fall back to demo data.
    Expected CSV columns: 'label' (spam/ham) and 'text' (message).
    """
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path, encoding="latin-1")
        # Normalise common column names
        col_map = {}
        for c in df.columns:
            if c.lower() in ("v1", "label", "class", "category"):
                col_map[c] = "label"
            elif c.lower() in ("v2", "text", "message", "sms"):
                col_map[c] = "text"
        df = df.rename(columns=col_map)[["label", "text"]]
        print(f"✅  Loaded dataset from {csv_path} — {len(df):,} rows")
    else:
        print("ℹ️   Real dataset not found. Using built-in demo data.")
        df = pd.DataFrame(DEMO_EMAILS)

    df["label_num"] = (df["label"].str.strip().str.lower() == "spam").astype(int)
    return df


# ─────────────────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────
stemmer   = PorterStemmer()
STOPWORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """Lowercase → remove URLs/numbers/punctuation → stem → remove stopwords."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)       # URLs
    text = re.sub(r"\d+", " num ", text)                  # numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [stemmer.stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


# ─────────────────────────────────────────────────────────
# 3. BUILD PIPELINES
# ─────────────────────────────────────────────────────────
def build_pipelines():
    tfidf = dict(
        max_features=10_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    return {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf",   MultinomialNB(alpha=0.1)),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf",   CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000))),
        ]),
    }


# ─────────────────────────────────────────────────────────
# 4. TRAIN, EVALUATE & VISUALISE
# ─────────────────────────────────────────────────────────
def evaluate_and_plot(pipelines, X_train, X_test, y_train, y_test, out_dir="."):
    os.makedirs(out_dir, exist_ok=True)
    results = {}

    for name, pipe in pipelines.items():
        print(f"\n{'─'*45}")
        print(f"  Model: {name}")
        print(f"{'─'*45}")

        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                    scoring="f1", n_jobs=-1)
        print(f"  5-Fold CV F1 : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Fit & test
        pipe.fit(X_train, y_train)
        y_pred  = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        auc     = roc_auc_score(y_test, y_proba)

        print(f"  Test AUC-ROC : {auc:.4f}")
        print("\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

        results[name] = dict(
            pipe=pipe, y_pred=y_pred, y_proba=y_proba, auc=auc, cv=cv_scores
        )

    # ── (a) Confusion matrices side-by-side ──────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Confusion Matrices — Spam Email Classifier", fontsize=14, fontweight="bold")
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Ham", "Spam"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/confusion_matrices.png", dpi=150)
    plt.close()

    # ── (b) ROC curves ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2196F3", "#E91E63"]
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{name}  (AUC = {res['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_title("ROC Curves — Spam Classifier", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/roc_curves.png", dpi=150)
    plt.close()

    # ── (c) Top TF-IDF spam features (Naive Bayes) ───────
    nb_pipe  = results["Naive Bayes"]["pipe"]
    tfidf_v  = nb_pipe.named_steps["tfidf"]
    nb_clf   = nb_pipe.named_steps["clf"]
    feature_names = np.array(tfidf_v.get_feature_names_out())
    spam_log_probs = nb_clf.feature_log_prob_[1]
    top_idx  = spam_log_probs.argsort()[-20:][::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(feature_names[top_idx][::-1],
                   spam_log_probs[top_idx][::-1],
                   color="#E91E63", alpha=0.8)
    ax.set_title("Top 20 Spam-Indicative Words (Naive Bayes log-probabilities)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Log Probability")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/top_spam_features.png", dpi=150)
    plt.close()

    return results


# ─────────────────────────────────────────────────────────
# 5. LIVE PREDICTION DEMO
# ─────────────────────────────────────────────────────────
def predict_live(pipe, texts: list[str]) -> None:
    print("\n" + "=" * 55)
    print("  LIVE PREDICTION DEMO")
    print("=" * 55)
    cleaned = [clean_text(t) for t in texts]
    preds   = pipe.predict(cleaned)
    probas  = pipe.predict_proba(cleaned)[:, 1]
    for text, pred, prob in zip(texts, preds, probas):
        label = "🚨 SPAM" if pred == 1 else "✅  HAM"
        print(f"\n  [{label}]  confidence: {prob:.0%}")
        print(f"  → {text[:80]}{'…' if len(text) > 80 else ''}")


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   SPAM EMAIL CLASSIFIER  |  Naive Bayes + SVM")
    print("=" * 55)

    # Load data (pass your own CSV path here if you have one)
    df = load_dataset()

    # Preprocess
    print("\n🔧 Cleaning text …")
    df["clean_text"] = df["text"].apply(clean_text)

    # Stats
    spam_count = df["label_num"].sum()
    print(f"\nDataset overview:")
    print(f"  Total  : {len(df):,}")
    print(f"  Ham    : {len(df) - spam_count:,}  ({(1 - df['label_num'].mean())*100:.1f}%)")
    print(f"  Spam   : {spam_count:,}  ({df['label_num'].mean()*100:.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label_num"],
        test_size=0.2, random_state=42, stratify=df["label_num"]
    )

    pipelines = build_pipelines()
    results   = evaluate_and_plot(pipelines, X_train, X_test, y_train, y_test,
                                  out_dir="outputs")

    # Demo predictions with the best model (SVM)
    demo_texts = [
        "Congratulations! You've won a FREE iPhone 15. Claim at prize4u.net",
        "Hey, can we reschedule tomorrow's meeting to 3pm?",
        "URGENT: Your bank account is compromised. Call 1-800-FRAUD now!",
        "Don't forget to bring your laptop to the workshop on Friday.",
        "Make $5000 a week from home. No experience needed. Click here!",
        "The project proposal looks good. Let's discuss it Monday.",
    ]
    predict_live(results["Linear SVM"]["pipe"], demo_texts)

    print("\n\n🎉 All done! Check the 'outputs/' folder for plots.")

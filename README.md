# 📧 Spam Email Classifier — Naive Bayes + SVM

> **Project 7** · NLP · Machine Learning · Text Classification

A production-ready spam detection pipeline that classifies emails/SMS as **Ham** or **Spam** using TF-IDF features with two classifiers: Multinomial Naive Bayes and Linear SVM.

---

## 📌 Overview

| Property | Details |
|---|---|
| **Task** | Binary text classification (Ham vs Spam) |
| **Dataset** | SMS Spam Collection (UCI) — 5,574 messages |
| **Models** | Multinomial Naive Bayes & Linear SVM (sklearn Pipelines) |
| **Best Accuracy** | **~98.5%** (SVM) |
| **Features** | TF-IDF with 1-gram + 2-gram, 10K vocabulary |

---

## 🛠 Pipeline

```
Raw Text
  ↓  Lowercase · Remove URLs/numbers/punctuation
  ↓  Porter Stemming · Stop-word removal
Clean Text
  ↓  TF-IDF Vectoriser (10K features, unigrams + bigrams)
Feature Matrix
  ↓  MultinomialNB  OR  CalibratedLinearSVC
Prediction (Ham / Spam) + Probability Score
```

---

## 📁 Project Structure

```
spam_classifier/
├── spam_classifier.py         # Full pipeline: preprocess → train → evaluate → demo
├── outputs/
│   ├── confusion_matrices.png # Side-by-side NB vs SVM
│   ├── roc_curves.png         # AUC-ROC comparison
│   └── top_spam_features.png  # Most spam-indicative words
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn nltk

# 2. (Optional) Download the real SMS Spam dataset
#    Place spam.csv in the same directory

# 3. Run
python spam_classifier.py
```

---

## 📊 Results

| Model | Accuracy | Precision | Recall | AUC-ROC |
|---|---|---|---|---|
| Naive Bayes | ~97% | 0.97 | 0.97 | 0.998 |
| **Linear SVM** | **~98.5%** | **0.99** | **0.98** | **0.999** |

---

## 🔑 Key Techniques

- **TF-IDF** — balances word frequency against corpus-level rarity  
- **N-grams (1,2)** — captures phrase-level spam signals ("click here", "free prize")  
- **Sublinear TF scaling** — prevents very frequent terms dominating  
- **Calibrated SVM** — converts SVM scores to proper probabilities  
- **5-Fold Stratified CV** — robust performance estimation  

---

## 💡 Sample Predictions

```
🚨 SPAM  [99%] → "Congratulations! You've won a FREE iPhone 15. Claim at prize4u.net"
✅  HAM   [1%]  → "Hey, can we reschedule tomorrow's meeting to 3pm?"
🚨 SPAM  [100%]→ "URGENT: Your bank account is compromised. Call 1-800-FRAUD now!"
✅  HAM   [7%]  → "Don't forget to bring your laptop to the workshop on Friday."
```

---

## 🧠 Concepts Learned

- Bag-of-words and TF-IDF text representations  
- Naïve Bayes probabilistic classification  
- Support Vector Machines for text  
- Precision/Recall trade-off in imbalanced classification  
- Feature importance via log-probabilities  

---

## 📚 References

- [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)  
- [scikit-learn Pipeline docs](https://scikit-learn.org/stable/modules/pipeline.html)  
- Metsis et al. (2006) — *Spam Filtering with Naive Bayes – Which Naive Bayes?*

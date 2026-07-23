import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from scipy.sparse import hstack
import warnings
warnings.filterwarnings("ignore")

# ─── paths ──────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FOLDER  = os.path.join(BASE_DIR, "static", "data")
MODEL_FOLDER = os.path.join(BASE_DIR, "models")

train = pd.read_csv(os.path.join(DATA_FOLDER, "train_processed_balanced.csv"))
test  = pd.read_csv(os.path.join(DATA_FOLDER, "test_processed.csv"))

print(f"Train size: {len(train)}  |  Test size: {len(test)}\n")

# ─── sentiment lexicon (inline so this file is self-contained) ──────────────
positive_words = {
    "good","great","excellent","amazing","nice","love","perfect","best",
    "satisfied","worth","beautiful","happy","recommend","awesome","fantastic",
    "liked","like","enjoy","enjoyed","pleasant","pleased","impressive",
    "wonderful","superb","brilliant","smooth","soft","gentle","light",
    "lightweight","effective","works","improved","improvement","difference",
    "clean","fresh","glow","glowing","radiant","nourish","nourishing",
    "hydrated","hydrating","moisturized","moisturizing","soothing","soothe",
    "comfortable","silky","natural","healthy","repaired","replenished",
    "dewy","luminous","refreshing","affordable","value","cheap","inexpensive"
}

negative_words = {
    "bad","terrible","awful","worst","poor","hate","disappointed","waste",
    "ugly","problem","annoying","boring","disappointing","useless","horrible",
    "dreadful","mediocre","inferior","dislike","disliked","regret",
    "breakout","breakouts","acne","pimple","pimples","irritated","irritation",
    "rash","redness","itchy","itching","stinging","burns","burning","flaky",
    "flakiness","greasy","oily","heavy","sticky","thick","clogs","clogged",
    "pores","smell","smells","stinks","strong","scent","overpowering",
    "expensive","overpriced","pricey","costly","tingling","tingly"
}

negation_words = {"not","no","never","didn","doesn","don","cant","can't","barely","hardly","without"}

def count_sentiment_words(text):
    words  = str(text).lower().split()
    pos, neg = 0, 0
    for i, word in enumerate(words):
        prev       = words[i-1] if i > 0 else ""
        is_negated = prev in negation_words
        if word in positive_words:
            neg += 1 if is_negated else 0
            pos += 0 if is_negated else 1
        elif word in negative_words and word not in negation_words:
            pos += 1 if is_negated else 0
            neg += 0 if is_negated else 1
    return [pos, neg]

# ─── feature extraction ──────────────────────────────────────────────────────
word_vec = TfidfVectorizer(
    max_features=8000, ngram_range=(1,3),
    min_df=2, max_df=0.9, sublinear_tf=True, stop_words="english"
)
X_train_w = word_vec.fit_transform(train["clean_review"])
X_test_w  = word_vec.transform(test["clean_review"])

char_vec = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3,5),
    max_features=5000, sublinear_tf=True
)
X_train_c = char_vec.fit_transform(train["clean_review"])
X_test_c  = char_vec.transform(test["clean_review"])

lex_train = [count_sentiment_words(t) for t in train["clean_review"]]
lex_test  = [count_sentiment_words(t) for t in test["clean_review"]]

# combined features for sentiment
X_train_sent = hstack([X_train_w, X_train_c, lex_train])
X_test_sent  = hstack([X_test_w,  X_test_c,  lex_test])

# ─── classifiers ────────────────────────────────────────────────────────────
classifiers = {
    "Naive Bayes":         MultinomialNB(alpha=1.0),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest":       RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
    "SVM (LinearSVC)":     LinearSVC(C=1.5, class_weight="balanced"),
}

sent_classifiers = {
    "Naive Bayes":         MultinomialNB(alpha=1.0),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest":       RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
    "SVM (LinearSVC)":     LinearSVC(C=0.1, class_weight="balanced", max_iter=2000),
}

def evaluate(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "Accuracy":  round(accuracy_score(y_test, pred) * 100, 2),
        "Precision": round(precision_score(y_test, pred, average="macro", zero_division=0) * 100, 2),
        "Recall":    round(recall_score(y_test, pred, average="macro", zero_division=0) * 100, 2),
        "F1 (Macro)": round(f1_score(y_test, pred, average="macro", zero_division=0) * 100, 2),
    }

# ─── ASPECT COMPARISON ───────────────────────────────────────────────────────
print("=" * 65)
print("  ASPECT CLASSIFIER COMPARISON")
print("=" * 65)
print(f"{'Classifier':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1 (Macro)':>12}")
print("-" * 65)

aspect_results = {}
for name, clf in classifiers.items():
    scores = evaluate(clf, X_train_w, train["aspect"], X_test_w, test["aspect"])
    aspect_results[name] = scores
    print(f"{name:<22} {scores['Accuracy']:>9}% {scores['Precision']:>9}% {scores['Recall']:>7}% {scores['F1 (Macro)']:>11}%")

print("-" * 65)
best_aspect = max(aspect_results, key=lambda x: aspect_results[x]["F1 (Macro)"])
print(f"\n  Best model: {best_aspect} (F1 = {aspect_results[best_aspect]['F1 (Macro)']}%)\n")

# ─── SENTIMENT COMPARISON ───────────────────────────────────────────────────
print("=" * 65)
print("  SENTIMENT CLASSIFIER COMPARISON")
print("=" * 65)
print(f"{'Classifier':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1 (Macro)':>12}")
print("-" * 65)

sent_results = {}
for name, clf in sent_classifiers.items():
    scores = evaluate(clf, X_train_sent, train["sentiment"], X_test_sent, test["sentiment"])
    sent_results[name] = scores
    print(f"{name:<22} {scores['Accuracy']:>9}% {scores['Precision']:>9}% {scores['Recall']:>7}% {scores['F1 (Macro)']:>11}%")

print("-" * 65)
best_sent = max(sent_results, key=lambda x: sent_results[x]["F1 (Macro)"])
print(f"\n  Best model: {best_sent} (F1 = {sent_results[best_sent]['F1 (Macro)']}%)\n")

print("Done.")

import json
comparison = {
    "aspect": aspect_results,
    "sentiment": sent_results,
    "best_aspect": best_aspect,
    "best_sentiment": best_sent,
}
with open(os.path.join(MODEL_FOLDER, "comparison.json"), "w") as f:
    json.dump(comparison, f, indent=2)
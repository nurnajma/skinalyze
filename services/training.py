import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
import joblib
from sentiment_lexicon import count_sentiment_words
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack
import sklearn.metrics as sm
import json
from sklearn.preprocessing import OneHotEncoder
import numpy as np


def plot_confusion_matrix(cm, labels, title, filename=None):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.title(title)
    if filename:
        plt.savefig(filename, bbox_inches="tight")
    plt.close()


# =========================
# 1️⃣ LOAD DATA
# =========================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FOLDER = os.path.join(BASE_DIR, "static", "data")
MODELS_FOLDER = os.path.join(BASE_DIR, "models")

train = pd.read_csv(os.path.join(DATA_FOLDER, "train_processed_balanced.csv"))
test = pd.read_csv(os.path.join(DATA_FOLDER, "test_processed.csv"))

print("Train size:", len(train))
print("Test size:", len(test))

# =========================
# 2️⃣ TF-IDF VECTORIZER
# =========================

vectorizer = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1,3),   # include trigrams
    min_df=2,            # ignore rare noise words
    max_df=0.9,          # ignore overly common words
    sublinear_tf=True,
    stop_words="english"
)

X_train = vectorizer.fit_transform(train["clean_review"])
X_test = vectorizer.transform(test["clean_review"])

# =========================
# 3️⃣ ASPECT CLASSIFIER
# =========================

print("\nTraining Aspect Classifier (SVM)...")

aspect_model = LinearSVC(C=1.5, class_weight="balanced", random_state=42)
aspect_model.fit(X_train, train["aspect"])

aspect_pred = aspect_model.predict(X_test)

print("\nAspect Classification Report:")
print(classification_report(test["aspect"], aspect_pred))

print("\nAspect Confusion Matrix:")
print(sm.confusion_matrix(test["aspect"], aspect_pred))
aspect_labels = sorted(train["aspect"].unique())
aspect_cm = sm.confusion_matrix(test["aspect"], aspect_pred, labels=aspect_labels)
plot_confusion_matrix(
    aspect_cm,
    aspect_labels,
    "Aspect Confusion Matrix",
    os.path.join(MODELS_FOLDER, "aspect_confusion.png")
)

print("\nAspect Accuracy:", sm.accuracy_score(test["aspect"], aspect_pred))

# =========================
# 4️⃣ SENTIMENT CLASSIFIER
# =========================

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV

print("\nTraining Sentiment Classifier (Hybrid SVM)...")

# second vectorizer: character n-grams capture word endings, negations
char_vectorizer = TfidfVectorizer(
    analyzer='char_wb',
    ngram_range=(3, 5),
    max_features=5000,
    sublinear_tf=True
)

X_train_char = char_vectorizer.fit_transform(train["clean_review"])
X_test_char  = char_vectorizer.transform(test["clean_review"])

# lexicon features
lexicon_train = [count_sentiment_words(t) for t in train["clean_review"]]
lexicon_test  = [count_sentiment_words(t) for t in test["clean_review"]]

# aspect-aware feature — encode predicted aspect as one-hot
aspect_encoder = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
aspect_train_feat = aspect_encoder.fit_transform(train[["aspect"]])

# for test set use predicted aspect (what the model would see at inference)
aspect_pred_df = pd.DataFrame(aspect_pred, columns=["aspect"])
aspect_test_feat  = aspect_encoder.transform(aspect_pred_df)

# add to combined feature matrix
X_train_sent = hstack([X_train, X_train_char, lexicon_train, aspect_train_feat])
X_test_sent  = hstack([X_test,  X_test_char,  lexicon_test,  aspect_test_feat])

# find best C with cross-validation
param_grid = {'C': [0.1, 0.5, 1.0, 1.5, 2.0]}
grid = GridSearchCV(
    LinearSVC(class_weight="balanced", max_iter=2000, random_state=42),
    param_grid, cv=5, scoring='f1_macro', n_jobs=-1
)
grid.fit(X_train_sent, train["sentiment"])

print("Best C:", grid.best_params_['C'])
sentiment_model = grid.best_estimator_

sentiment_pred = sentiment_model.predict(X_test_sent)

print("\nSentiment Classification Report:")
print(classification_report(test["sentiment"], sentiment_pred))

print("\nSentiment Confusion Matrix:")
print(sm.confusion_matrix(test["sentiment"], sentiment_pred))
sent_labels = ["negative", "neutral", "positive"]
sent_cm = sm.confusion_matrix(test["sentiment"], sentiment_pred, labels=sent_labels)
plot_confusion_matrix(
    sent_cm,
    sent_labels,
    "Sentiment Confusion Matrix",
    os.path.join(MODELS_FOLDER, "sentiment_confusion.png")
)

print("\nSentiment Accuracy:", sm.accuracy_score(test["sentiment"], sentiment_pred))

joblib.dump(char_vectorizer, os.path.join(MODELS_FOLDER, "char_vectorizer.pkl"))

scores = {
    "aspect_accuracy":    round(sm.accuracy_score(test["aspect"], aspect_pred) * 100, 1),
    "sentiment_accuracy": round(sm.accuracy_score(test["sentiment"], sentiment_pred) * 100, 1)
}
with open(os.path.join(MODELS_FOLDER, "scores.json"), "w") as f:
    json.dump(scores, f)

print("\nScores saved to models/scores.json ✅")

# =========================
# 5️⃣ SAVE MODELS
# =========================

joblib.dump(vectorizer, os.path.join(MODELS_FOLDER, "tfidf_vectorizer.pkl"))
joblib.dump(aspect_model, os.path.join(MODELS_FOLDER, "aspect_model.pkl"))
joblib.dump(sentiment_model, os.path.join(MODELS_FOLDER, "sentiment_model.pkl"))
joblib.dump(aspect_encoder, os.path.join(MODELS_FOLDER, "aspect_encoder.pkl"))

print(train["sentiment"].value_counts())
print("\nModels saved ✅")
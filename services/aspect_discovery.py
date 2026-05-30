import os
import pandas as pd
import re
from sklearn.feature_extraction.text import CountVectorizer

# paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FOLDER = os.path.join(BASE_DIR, "static", "data")
file_path = os.path.join(DATA_FOLDER, "raw_reviews.csv")

print("Loading dataset from:", file_path)
data = pd.read_csv(file_path)

# standardize column names
data.columns = data.columns.str.lower()

print("Columns:", data.columns)
print("Total reviews:", len(data))

# keep review text only
data = data[['review_text']].dropna()

# basic cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

data["clean_review"] = data["review_text"].apply(clean_text)

print("Reviews after cleaning:", len(data))

# Bag of Words
vectorizer = CountVectorizer(
    stop_words='english',
    max_features=1000
)

X = vectorizer.fit_transform(data["clean_review"])

# word frequency
word_counts = X.sum(axis=0)
words_freq = [
    (word, word_counts[0, idx])
    for word, idx in vectorizer.vocabulary_.items()
]

freq_df = pd.DataFrame(words_freq, columns=["word", "frequency"])
freq_df = freq_df.sort_values(by="frequency", ascending=False)

print("\nTop 30 words:")
print(freq_df.head(30))

# save results 
freq_df.to_csv(os.path.join(DATA_FOLDER, "bow_top_words.csv"), index=False)

print("Aspect discovery complete ✅")
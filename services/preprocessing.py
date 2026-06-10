import os
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()

# =========================
# 1️⃣ LOAD FINAL DATASET
# =========================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FOLDER = os.path.join(BASE_DIR, "static", "data")

file_path = os.path.join(DATA_FOLDER, "labelled_reviews.csv")

print("Loading:", file_path)
data = pd.read_csv(file_path)

print("\nChecking missing values:")
print(data.isna().sum())

print("Total rows:", len(data))

# =========================
# 2️⃣ CLEAN TEXT
# =========================

def clean_text(text):
    text  = str(text).lower()
    text  = re.sub(r"http\S+", "", text)
    text  = re.sub(r"[^a-z\s]", "", text)
    text  = re.sub(r"\s+", " ", text).strip()
    words = [lemmatizer.lemmatize(w) for w in text.split()]
    return " ".join(words)

data["clean_review"] = data["review_text"].apply(clean_text)
data = data[data["clean_review"].str.len() > 2]

# =========================
# 3️⃣ TRAIN / TEST SPLIT
# =========================

data['stratify_label'] = data['aspect'] + "_" + data['sentiment']

train_data, test_data = train_test_split(
    data,
    test_size=0.2,
    random_state=42,
    stratify=data['stratify_label']
)

train_data = train_data.drop(columns=['stratify_label'])
test_data = test_data.drop(columns=['stratify_label'])

# =========================
# 4️⃣ BALANCE TRAIN DATA
# =========================

balanced_train = []

for aspect in train_data['aspect'].unique():

    df_asp = train_data[train_data['aspect'] == aspect]

    df_pos = df_asp[df_asp['sentiment'] == "positive"]
    df_neg = df_asp[df_asp['sentiment'] == "negative"]
    df_neu = df_asp[df_asp['sentiment'] == "neutral"]

    min_size = min(len(df_pos), len(df_neg), len(df_neu))

    df_pos_bal = resample(df_pos, replace=False, n_samples=min_size, random_state=42)
    df_neg_bal = resample(df_neg, replace=False, n_samples=min_size, random_state=42)
    df_neu_bal = resample(df_neu, replace=False, n_samples=min_size, random_state=42)

    balanced_train.append(pd.concat([df_pos_bal, df_neg_bal, df_neu_bal]))

train_data_balanced = pd.concat(balanced_train)
train_data_balanced = train_data_balanced.sample(frac=1, random_state=42)

# =========================
# 5️⃣ SAVE FINAL FILES
# =========================

train_data_balanced.to_csv(
    os.path.join(DATA_FOLDER, "train_processed_balanced.csv"),
    index=False
)

test_data.to_csv(
    os.path.join(DATA_FOLDER, "test_processed.csv"),
    index=False
)

print("Preprocessing complete ✅")
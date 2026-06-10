import joblib, os, re
from services.sentiment_lexicon import count_sentiment_words
from scipy.sparse import hstack
import pandas as pd
from nltk.stem import WordNetLemmatizer
_lemmatizer = WordNetLemmatizer()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS   = os.path.join(BASE_DIR, "models")

vectorizer      = joblib.load(os.path.join(MODELS, "tfidf_vectorizer.pkl"))
char_vectorizer = joblib.load(os.path.join(MODELS, "char_vectorizer.pkl"))
aspect_model    = joblib.load(os.path.join(MODELS, "aspect_model.pkl"))
sentiment_model = joblib.load(os.path.join(MODELS, "sentiment_model.pkl"))
aspect_encoder  = joblib.load(os.path.join(MODELS, "aspect_encoder.pkl"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(_lemmatizer.lemmatize(w) for w in text.split())

def split_into_clauses(text):
    # split on sentence endings AND contrast words that signal new aspect
    parts = re.split(
        r'[.!?]+|[,;]+(?:\s)|(?:\s+but\s+|\s+however\s+|\s+although\s+|\s+though\s+|\s+while\s+|\s+and\s+)',
        text, flags=re.IGNORECASE
    )
    return [p.strip() for p in parts if len(p.strip()) > 5]

def predict_clause(text):
    cleaned     = clean_text(text)
    tfidf_vec   = vectorizer.transform([cleaned])
    char_vec    = char_vectorizer.transform([cleaned])
    lexicon_vec = count_sentiment_words(cleaned)

    # get aspect first — use it as feature for sentiment
    aspect      = aspect_model.predict(tfidf_vec)[0]
    aspect_feat = aspect_encoder.transform(pd.DataFrame([[aspect]], columns=["aspect"]))

    combined    = hstack([tfidf_vec, char_vec, [lexicon_vec], aspect_feat])
    sentiment   = sentiment_model.predict(combined)[0]

    return aspect, sentiment

def predict(review_text):
    clauses = split_into_clauses(review_text)

    aspect_sentiments = {}

    for clause in clauses:
        if len(clause.split()) < 2:
            continue
        aspect, sentiment = predict_clause(clause)

        # keep first detection per aspect; upgrade neutral to a stronger signal if seen again
        if aspect not in aspect_sentiments:
            aspect_sentiments[aspect] = sentiment
        elif aspect_sentiments[aspect] == "neutral" and sentiment != "neutral":
            aspect_sentiments[aspect] = sentiment

    # fallback — whole review if no clause was long enough
    if not aspect_sentiments:
        aspect, sentiment = predict_clause(review_text)
        aspect_sentiments = {aspect: sentiment}

    primary_aspect    = list(aspect_sentiments.keys())[0]
    primary_sentiment = aspect_sentiments[primary_aspect]

    return {
        "aspect":    primary_aspect,
        "sentiment": primary_sentiment,
        "aspects":   aspect_sentiments
    }
    
    
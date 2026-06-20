from flask import Flask, render_template, request, jsonify
from services.predict import predict
from collections import Counter          
import pandas as pd
import os

app = Flask(__name__)

@app.route("/")
def home():
    import json
    scores_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "scores.json")
    try: 
        with open(scores_path) as f:
            scores = json.load(f)
    except: 
        scores = {"aspect_accuracy": 83.0, "sentiment_accuracy": 64.0}
    
    return render_template("index.html", active="home", scores=scores)

@app.route("/dashboard")
def dashboard():
    import os
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(BASE_DIR, "static", "data", "labelled_reviews.csv"))

    pos    = (df["sentiment"] == "positive").sum()
    total  = len(df)
    aspects = df["aspect"].unique().tolist()

    summary = {
        "total_reviews":   total,
        "sentiment_score": f"{round(pos / total * 100)}%",
        "aspects_tracked": df["aspect"].nunique()
    }

    # ── word cloud ──────────────────────────────────────────────
    all_words = []
    for review in df["review_text"].dropna():
        words = str(review).lower().split()
        all_words.extend([w for w in words if len(w) > 3])

    word_counts = Counter(all_words)
    top_words   = [[word, count] for word, count in word_counts.most_common(80)]
    
    # per-aspect word clouds
    aspect_words = {}
    for aspect in aspects:
        aspect_reviews = df[df["aspect"] == aspect]["review_text"].dropna()
        words = []
        for review in aspect_reviews:
            words.extend([w for w in str(review).lower().split() if len(w) > 3])
        counts = Counter(words)
        aspect_words[aspect] = [[word, count] for word, count in counts.most_common(50)]
    # ────────────────────────────────────────────────────────────

    return render_template("dashboard.html",      
        summary     = summary,
        aspects     = aspects,
        pos_values  = [round(df[df["aspect"]==a]["sentiment"].eq("positive").mean()*100) for a in aspects],
        neg_values  = [round(df[df["aspect"]==a]["sentiment"].eq("negative").mean()*100) for a in aspects],
        neu_values  = [round(df[df["aspect"]==a]["sentiment"].eq("neutral").mean()*100)  for a in aspects],
        dist_labels = df["aspect"].value_counts().index.tolist(),
        dist_values = df["aspect"].value_counts().tolist(),
        top_words   = top_words,
        aspect_words = aspect_words,
        page        = "dashboard",
        active      = "dashboard"
    )

@app.route("/analyzer")
def analyzer():
    return render_template("analyzer.html", active="analyzer")

@app.route("/about")
def about():
    return render_template("about.html", active="about")

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()

    if not data or "review" not in data:
        return jsonify({"error": "No review text provided"}), 400

    review = data["review"].strip()

    if len(review) < 10:
        return jsonify({"error": "Review is too short. Please enter a meaningful review."}), 400

    # reject input with less than 3 words
    if len(review.split()) < 3:
        return jsonify({"error": "Please enter at least 3 words for accurate analysis."}), 400

    # reject input that is mostly non-alphabetic (numbers, symbols, gibberish)
    alpha_chars = sum(c.isalpha() for c in review)
    if alpha_chars / len(review) < 0.5:
        return jsonify({"error": "Invalid input. Please enter a valid skincare product review."}), 400

    result = predict(review)
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)
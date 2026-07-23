from flask import Flask, render_template, request, jsonify
from services.predict import predict
from services.insights import (
    aggregate_aspects, build_insights, headline,
    net_sentiment, ASPECT_LABEL, ASPECT_OWNER,
)
from collections import Counter
import pandas as pd
import io
import os
import json

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Cap batch size so the live demo stays responsive.
MAX_BATCH = 500

# Column names we'll accept as the "review text" field in an uploaded CSV.
TEXT_COLUMN_CANDIDATES = [
    "review_text", "review", "text", "comment", "comments",
    "feedback", "content", "body", "message",
]


# ──────────────────────────────────────────────────────────────────────────
# Pages
# ──────────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    scores_path = os.path.join(BASE_DIR, "models", "scores.json")
    try:
        with open(scores_path) as f:
            scores = json.load(f)
    except Exception:
        scores = {"aspect_accuracy": 83.0, "sentiment_accuracy": 64.0}

    return render_template("index.html", active="home", scores=scores)


@app.route("/dashboard")
def dashboard():
    df = pd.read_csv(os.path.join(BASE_DIR, "static", "data", "labelled_reviews.csv"))

    pos = (df["sentiment"] == "positive").sum()
    total = len(df)
    aspects = df["aspect"].unique().tolist()

    summary = {
        "total_reviews":   total,
        "sentiment_score": f"{round(pos / total * 100)}%",
        "aspects_tracked": df["aspect"].nunique(),
    }

    # ── word cloud ──
    all_words = []
    for review in df["review_text"].dropna():
        all_words.extend([w for w in str(review).lower().split() if len(w) > 3])
    word_counts = Counter(all_words)
    top_words = [[w, c] for w, c in word_counts.most_common(80)]

    aspect_words = {}
    for aspect in aspects:
        words = []
        for review in df[df["aspect"] == aspect]["review_text"].dropna():
            words.extend([w for w in str(review).lower().split() if len(w) > 3])
        counts = Counter(words)
        aspect_words[aspect] = [[w, c] for w, c in counts.most_common(50)]

    return render_template(
        "dashboard.html",
        summary=summary,
        aspects=aspects,
        pos_values=[round(df[df["aspect"] == a]["sentiment"].eq("positive").mean() * 100) for a in aspects],
        neg_values=[round(df[df["aspect"] == a]["sentiment"].eq("negative").mean() * 100) for a in aspects],
        neu_values=[round(df[df["aspect"] == a]["sentiment"].eq("neutral").mean() * 100) for a in aspects],
        dist_labels=df["aspect"].value_counts().index.tolist(),
        dist_values=df["aspect"].value_counts().tolist(),
        top_words=top_words,
        aspect_words=aspect_words,
        page="dashboard",
        active="dashboard",
    )


@app.route("/analyzer")
def analyzer():
    return render_template("analyzer.html", active="analyzer")


@app.route("/about")
def about():
    scores_path = os.path.join(BASE_DIR, "models", "scores.json")
    cmp_path = os.path.join(BASE_DIR, "models", "comparison.json")
    try:
        with open(scores_path) as f:
            scores = json.load(f)
    except Exception:
        scores = {"aspect_accuracy": 82.9, "sentiment_accuracy": 65.7}
    try:
        with open(cmp_path) as f:
            comparison = json.load(f)
    except Exception:
        comparison = None

    metrics = ["Accuracy", "Precision", "Recall", "F1 (Macro)"]
    return render_template("about.html", active="about", scores=scores, comparison=comparison, metrics=metrics)


# ──────────────────────────────────────────────────────────────────────────
# Single-review analysis (Quick Check)
# ──────────────────────────────────────────────────────────────────────────
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()

    if not data or "review" not in data:
        return jsonify({"error": "No review text provided"}), 400

    review = data["review"].strip()

    if len(review) < 10:
        return jsonify({"error": "Review is too short. Please enter a meaningful review."}), 400
    if len(review.split()) < 3:
        return jsonify({"error": "Please enter at least 3 words for accurate analysis."}), 400

    alpha_chars = sum(c.isalpha() for c in review)
    if alpha_chars / len(review) < 0.5:
        return jsonify({"error": "Invalid input. Please enter a valid skincare product review."}), 400

    return jsonify(predict(review))


# ──────────────────────────────────────────────────────────────────────────
# Batch analysis: many reviews -> aggregate brand report
#   JSON  { "reviews": ["...", "..."] }   OR   multipart CSV upload
# ──────────────────────────────────────────────────────────────────────────
@app.route("/analyze-batch", methods=["POST"])
def analyze_batch():
    reviews = _extract_reviews(request)

    if reviews is None:
        return jsonify({"error": "Could not read any reviews. Upload a CSV with a " 
                        "review column, or paste reviews one per line."}), 400

    reviews = [r.strip() for r in reviews if r and isinstance(r, str)]
    reviews = [r for r in reviews if len(r) >= 10 and len(r.split()) >= 3]

    if not reviews:
        return jsonify({"error": "No valid reviews found. Each review needs at least " 
                        "3 words and 10 characters."}), 400

    truncated = len(reviews) > MAX_BATCH
    reviews = reviews[:MAX_BATCH]

    per_review_aspects = []
    details = []
    neg_examples = {}

    for r in reviews:
        result = predict(r)
        aspects = result.get("aspects", {})
        per_review_aspects.append(aspects)
        details.append({"review": r, "aspects": aspects})
        for aspect, sentiment in aspects.items():
            if sentiment == "negative":
                neg_examples.setdefault(aspect, [])
                if len(neg_examples[aspect]) < 3:
                    neg_examples[aspect].append(r if len(r) <= 160 else r[:157] + "…")

    aspect_stats = aggregate_aspects(per_review_aspects)
    insights = build_insights(aspect_stats)
    for row in insights:
        row["examples"] = neg_examples.get(row["aspect"], [])

    overall = {"positive": 0, "negative": 0, "neutral": 0, "total": 0}
    for s in aspect_stats.values():
        for k in overall:
            overall[k] += s[k]

    response = {
        "total_reviews": len(reviews),
        "total_mentions": overall["total"],
        "overall_net": net_sentiment(overall) if overall["total"] else 0,
        "headline": headline(aspect_stats, len(reviews)),
        "aspect_stats": {
            a: {**s,
                "label": ASPECT_LABEL.get(a, a.capitalize()),
                "owner": ASPECT_OWNER.get(a, "Product Team"),
                "net": net_sentiment(s)}
            for a, s in aspect_stats.items()
        },
        "insights": insights,
        "details": details,
        "truncated": truncated,
        "max_batch": MAX_BATCH,
    }
    return jsonify(response)


def _extract_reviews(req):
    """Pull a list of review strings from a JSON body or an uploaded CSV."""
    if "file" in req.files and req.files["file"].filename:
        f = req.files["file"]
        try:
            raw = f.read().decode("utf-8", errors="ignore")
            frame = pd.read_csv(io.StringIO(raw), skipinitialspace=True,
                                on_bad_lines="skip", engine="python")
        except Exception:
            return None
        col = _detect_text_column(frame)
        if col is None:
            return None
        return frame[col].dropna().astype(str).tolist()

    data = req.get_json(silent=True)
    if data and "reviews" in data and isinstance(data["reviews"], list):
        return [str(r) for r in data["reviews"]]

    return None


def _detect_text_column(frame):
    lower_map = {c.lower().strip(): c for c in frame.columns}
    for cand in TEXT_COLUMN_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    best, best_len = None, 0
    for c in frame.columns:
        if frame[c].dtype == object:
            avg = frame[c].dropna().astype(str).str.len().mean() or 0
            if avg > best_len:
                best, best_len = c, avg
    return best if best_len >= 15 else None


if __name__ == "__main__":
    app.run(debug=True)

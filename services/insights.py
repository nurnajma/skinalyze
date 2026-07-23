"""
insights.py
-----------
Turns raw aspect-level sentiment counts into business-facing intelligence
for beauty brands: net sentiment, priority ranking, and owned recommendations.

This is the layer that makes Skinalyze a brand decision tool rather than a
consumer lookup tool. It takes the model's output (aspect -> sentiment) and
answers the question a product team actually asks: "What should we fix first,
and who owns it?"
"""

# Each review aspect maps to the internal team that can act on it.
ASPECT_OWNER = {
    "texture":       "Formulation / R&D",
    "effectiveness": "Product Efficacy / R&D",
    "packaging":     "Packaging / Operations",
    "price":         "Pricing / Marketing",
}

# Display labels for the brand audience (single words only).
ASPECT_LABEL = {
    "texture":       "Texture",
    "effectiveness": "Effectiveness",
    "packaging":     "Packaging",
    "price":         "Price",
}


def _empty_stat():
    return {"positive": 0, "negative": 0, "neutral": 0, "total": 0}


def aggregate_aspects(per_review_aspects):
    """
    per_review_aspects: list of dicts like {"texture": "positive", "price": "negative"}
    returns: {aspect: {positive, negative, neutral, total}}
    """
    stats = {}
    for aspects in per_review_aspects:
        for aspect, sentiment in aspects.items():
            stats.setdefault(aspect, _empty_stat())
            if sentiment in ("positive", "negative", "neutral"):
                stats[aspect][sentiment] += 1
                stats[aspect]["total"] += 1
    return stats


def net_sentiment(stat):
    """Net sentiment score: (positive - negative) / total, as a % from -100 to +100."""
    total = stat["total"] or 1
    return round((stat["positive"] - stat["negative"]) / total * 100)


def _severity(neg_share):
    if neg_share >= 0.45:
        return "critical"
    if neg_share >= 0.30:
        return "watch"
    return "healthy"


def build_insights(aspect_stats):
    """
    Produce a ranked, owned action list from aggregated aspect stats.
    Sorted so the biggest brand risk (highest negative share) comes first.
    """
    rows = []
    for aspect, s in aspect_stats.items():
        total = s["total"] or 1
        neg_share = s["negative"] / total
        pos_share = s["positive"] / total
        rows.append({
            "aspect": aspect,
            "label": ASPECT_LABEL.get(aspect, aspect.capitalize()),
            "owner": ASPECT_OWNER.get(aspect, "Product Team"),
            "mentions": s["total"],
            "positive": s["positive"],
            "negative": s["negative"],
            "neutral": s["neutral"],
            "positive_pct": round(pos_share * 100),
            "negative_pct": round(neg_share * 100),
            "net": net_sentiment(s),
            "severity": _severity(neg_share),
            "recommendation": _recommend(aspect, neg_share, pos_share, s["total"]),
        })

    # Highest negative share first = top priority to fix.
    rows.sort(key=lambda r: (r["negative_pct"], -r["net"]), reverse=True)
    for i, r in enumerate(rows, start=1):
        r["rank"] = i
    return rows


def _recommend(aspect, neg_share, pos_share, mentions):
    label = ASPECT_LABEL.get(aspect, aspect.capitalize())
    owner = ASPECT_OWNER.get(aspect, "the product team")
    neg_pct = round(neg_share * 100)
    pos_pct = round(pos_share * 100)

    if neg_share >= 0.45:
        return (f"{label} is the strongest source of customer dissatisfaction "
                f"({neg_pct}% negative across {mentions} mentions). Escalate to "
                f"{owner} as a priority fix.")
    if neg_share >= 0.30:
        return (f"{label} shows meaningful friction ({neg_pct}% negative). "
                f"Worth a review by {owner} before it grows.")
    if pos_share >= 0.55:
        return (f"{label} is a clear strength ({pos_pct}% positive) — protect it "
                f"and consider leaning on it in messaging.")
    return (f"{label} sentiment is mixed; monitor for any shift, owned by {owner}.")


def headline(aspect_stats, total_reviews):
    """A one-line executive summary for the top of a brand report."""
    if not aspect_stats:
        return "No aspect-level signal detected in this batch."
    insights = build_insights(aspect_stats)
    worst = insights[0]
    best = min(insights, key=lambda r: r["negative_pct"])
    if worst["severity"] == "critical":
        return (f"Across {total_reviews} reviews, {worst['label']} is the top "
                f"priority ({worst['negative_pct']}% negative), while "
                f"{best['label']} is performing best (+{best['net']} net).")
    return (f"Across {total_reviews} reviews, sentiment is broadly stable. "
            f"{best['label']} leads (+{best['net']} net); keep an eye on "
            f"{worst['label']}.")

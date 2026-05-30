positive_words = {
    "good","great","excellent","amazing","nice","love","perfect","best",
    "satisfied","worth","beautiful","happy","recommend","awesome","fantastic",
    "liked","like","enjoy","enjoyed","pleasant","pleased","impressive",
    "wonderful","superb","brilliant","smooth","soft","gentle","light",
    "lightweight","effective","works","improved","improvement","difference",
    "clean","fresh","glow","glowing","radiant","nourish","nourishing",
    "hydrated","hydrating","moisturized","moisturizing","soothing","soothe",
    "comfortable","comfortable","silky","natural","healthy","repaired",
    "replenished","dewy","luminous","refreshing","affordable","value",
    "cheap","inexpensive","reasonable",
}

negative_words = {
    "bad","terrible","awful","worst","poor","hate","disappointed","waste",
    "ugly","problem","annoying","boring","disappointing","useless","horrible",
    "dreadful","mediocre","inferior","dislike","disliked","regret",
    "breakout","breakouts","acne","pimple","pimples","irritated","irritation",
    "rash","redness","itchy","itching","stinging","burns","burning","flaky",
    "flakiness","greasy","oily","heavy","sticky","thick","clogs","clogged",
    "pores","smell","smells","stinks","strong","scent","overpowering",
    "expensive","overpriced","pricey","costly","tingling","tingly",
    "not","never","no","didn","doesn","don","can't","cant","barely","hardly",
}

negation_words = {"not","no","never","didn","doesn","don","cant","can't","barely","hardly","without"}

def count_sentiment_words(text):
    words = text.lower().split()
    pos_count = 0
    neg_count = 0

    for i, word in enumerate(words):
        prev = words[i - 1] if i > 0 else ""
        is_negated = prev in negation_words

        if word in positive_words:
            if is_negated:
                neg_count += 1   # "not good" → negative
            else:
                pos_count += 1

        elif word in negative_words and word not in negation_words:
            if is_negated:
                pos_count += 1   # "not bad" → positive
            else:
                neg_count += 1

    return [pos_count, neg_count]
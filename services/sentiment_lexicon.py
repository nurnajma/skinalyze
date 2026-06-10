positive_words = {
    "good","great","excellent","amazing","nice","love","perfect","best",
    "satisfied","worth","beautiful","happy","recommend","awesome","fantastic",
    "liked","like","enjoy","enjoyed","pleasant","pleased","impressive",
    "wonderful","superb","brilliant","smooth","soft","gentle","light",
    "lightweight","effective","works","improved","improvement","difference",
    "clean","fresh","glow","glowing","radiant","nourish","nourishing",
    "hydrated","hydrating","moisturized","moisturizing","soothing","soothe",
    "comfortable","silky","natural","healthy","repaired","replenished",
    "dewy","luminous","refreshing","affordable","value","cheap","inexpensive",
    "reasonable","fast","quick","absorbs","absorbed","absorbing","nonfragrant",
    "fragrance-free","noncomedogenic","gentle","calming","brightening","firming",
    "plump","plumping","revitalize","revitalizing","restore","restoring",
    "protect","protecting","repair","repairing","clarify","clarifying",
    "balance","balancing","even","evens","clear","cleared","clearing",
    "soft","soften","softening","supple","elastic","elasticity","bouncy",
    "youthful","glassy","dewy","glow","glowing","radiant","luminous",
    "recommend","repurchase","buy","rebuy","reorder","staple","holy grail",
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
    "peeling","peel","dryness","dries","dried","tight","tightness",
    "reaction","allergic","allergy","sensitive","sensitize","inflamed",
    "inflammation","bumps","bump","rough","roughness","dull","duller",
    "ineffective","useless","stopped","none",
    "waste","wasted","regret","return","returned","refund","overrated",
    "misleading","false","fake","synthetic","harsh","stripping","stripped",
}

negation_words = {
    "not","no","never","didn","doesn","don","cant","can't","won't","wont",
    "barely","hardly","without","neither","nor","nothing","nobody","nowhere",
    "isnt","isn't","wasn't","wasnt","aren't","arent","couldn't","couldnt",
    "shouldn't","shouldnt","wouldn't","wouldnt","haven't","havent",
    "hasn't","hasnt","didn't","didnt","doesn't","doesnt","don't","dont",
}

def count_sentiment_words(text):
    words     = str(text).lower().split()
    pos_count = 0
    neg_count = 0

    for i, word in enumerate(words):
        # extended window — check 2 words before (not just 1)
        prev_words = words[max(0, i-2):i]
        is_negated = any(w in negation_words for w in prev_words)

        if word in positive_words:
            if is_negated:
                neg_count += 1
            else:
                pos_count += 1
        elif word in negative_words and word not in negation_words:
            if is_negated:
                pos_count += 1
            else:
                neg_count += 1

    return [pos_count, neg_count]
# Feature extraction. Follows transforming2 and the keyword part of transforming3 in main.ipynb.
import pandas as pd

from .config import (
    KEYWORD_CATEGORIES,
    POS_FEATURES,
    SENTIMENT_MODEL,
    SPACY_MODEL,
)

# Models are loaded on first use, then reused
_nlp = None
_sentiment_pipeline = None


# spaCy model (for word types and lemmas)
def get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load(SPACY_MODEL, disable=["ner"])
    return _nlp


# RoBERTa sentiment model
def get_sentiment_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        _sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model=SENTIMENT_MODEL,
            device=device,
            top_k=3,
            torch_dtype=torch.float16 if device == 0 else torch.float32,
        )
    return _sentiment_pipeline


# Word count and the share of each word type (noun, verb, pronoun...) per text
def calculate_word_count_and_pos_features(texts, prefix, batch_size=1000):
    texts = [t if isinstance(t, str) else "" for t in texts]

    rows = []
    for doc in get_nlp().pipe(texts, batch_size=batch_size):
        alpha = [t for t in doc if t.is_alpha]
        n = len(alpha)
        row = {f"{prefix}_word_count": n}
        for name, tags in POS_FEATURES.items():
            count = sum(t.pos_ in tags for t in alpha)
            row[f"{prefix}_{name}_ratio"] = count / n if n > 0 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


# Sentiment = positive score minus negative score (-1 to 1). Empty text gets 0.
def sentiment_score(texts, batch_size=32):
    texts = list(texts)
    sentiment_scores = [0.0] * len(texts)

    # Record the index of non empty text
    nonempty_idx = [i for i, text in enumerate(texts) if text != ""]
    if not nonempty_idx:
        return sentiment_scores

    # Sort by text length to reduce padding
    order = sorted(nonempty_idx, key=lambda i: len(str(texts[i])))
    results = get_sentiment_pipeline()(
        [str(texts[i]) for i in order],
        truncation=True,
        max_length=512,
        batch_size=batch_size,
    )

    for i, label_list in zip(order, results):
        scores = {item["label"].lower(): item["score"] for item in label_list}
        sentiment_scores[i] = scores.get("positive", 0) - scores.get("negative", 0)

    return sentiment_scores


# Share of words that belong to each keyword group (pay, career, culture...)
def keyword_ratio_features(texts, categories, prefix, batch_size=1000, binary=False):
    # Map each keyword (lemma) to its category
    lookup = {w: cat for cat, words in categories.items() for w in words}
    texts = [t if isinstance(t, str) else "" for t in texts]

    rows = []
    for doc in get_nlp().pipe(texts, batch_size=batch_size):
        lemmas = [t.lemma_.lower() for t in doc if t.is_alpha]
        n = len(lemmas)
        counts = dict.fromkeys(categories, 0)
        for lemma in lemmas:
            cat = lookup.get(lemma)
            if cat:
                counts[cat] += 1

        if binary:
            rows.append({f"{prefix}_kw_{c}": int(counts[c] > 0) for c in categories})
        else:
            rows.append({f"{prefix}_kw_{c}_ratio": counts[c] / n if n > 0 else 0.0 for c in categories})

    return pd.DataFrame(rows)


# Input: cleaned Likes and Dislikes. Output: the frame plus word type, sentiment and keyword features.
# The Swapped column marks rows where Likes and Dislikes were switched.
def extract_text_features(df):
    df = df.copy().reset_index(drop=True)

    # Is a comment given?
    df["Likes_is_provided"] = (df["Likes"].str.strip() != "").astype(int)
    df["Dislikes_is_provided"] = (df["Dislikes"].str.strip() != "").astype(int)

    # Word count and word types
    likes_pos = calculate_word_count_and_pos_features(df["Likes"].tolist(), "Likes")
    dislikes_pos = calculate_word_count_and_pos_features(df["Dislikes"].tolist(), "Dislikes")
    likes_pos.index = df.index
    dislikes_pos.index = df.index
    df = pd.concat([df, likes_pos, dislikes_pos], axis=1)

    # Sentiment
    df["Likes_sentiment"] = sentiment_score(df["Likes"].tolist())
    df["Dislikes_sentiment"] = sentiment_score(df["Dislikes"].tolist())

    # The notebook swaps Likes and Dislikes when they look reversed
    swap_mask = (df["Dislikes_sentiment"] > 0) & (df["Likes_sentiment"] < 0)
    if swap_mask.sum() > 0:
        suffixes = ["", "_is_provided", "_word_count", "_sentiment"] + [f"_{name}_ratio" for name in POS_FEATURES]
        for s in suffixes:
            a, b = f"Likes{s}", f"Dislikes{s}"
            df.loc[swap_mask, [a, b]] = df.loc[swap_mask, [b, a]].values
    df["Swapped"] = swap_mask.values

    # Keyword category features come from the Dislikes text after the swap
    kw = keyword_ratio_features(df["Dislikes"].tolist(), KEYWORD_CATEGORIES, "Dislikes")
    kw.index = df.index
    df = pd.concat([df, kw], axis=1)

    return df

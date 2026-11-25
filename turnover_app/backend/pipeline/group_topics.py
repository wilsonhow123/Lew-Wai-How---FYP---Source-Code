# Common topics of one uploaded group.
# Dislikes comments are grouped with KMeans on their MiniLM embeddings, and each group is named
# by its most typical words (TF-IDF). Only describes the batch; it does not change any prediction.
import numpy as np

# Settings
MIN_COMMENTS = 10        # fewer comments than this give no useful groups
MAX_GROUPS = 10
N_KEYWORDS = 4
NO_COMMENT = {""}          # only an empty comment is skipped. "no dislike" counts as a comment
EXTRA_STOP_WORDS = ["company", "work", "working", "job", "get", "like", "really", "also", "just", "would"]


# Largest number of groups to try. Grows with the number of comments (10 -> 2, 50 -> 5, 200 -> 10).
def candidate_groups(n):
    return int(min(MAX_GROUPS, max(2, round((n / 2) ** 0.5))))


# Try each k and keep the one with the best silhouette score
def _choose_k(embeddings):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = len(embeddings)
    best = None
    for k in range(2, candidate_groups(n) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(embeddings)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(embeddings, labels)
        if best is None or score > best[0]:
            best = (score, k, labels)
    return best


# Return a list of groups (largest first), or None when there are too few comments.
# texts: cleaned Dislikes comments. embeddings: one row per comment.
def find_group_topics(texts, embeddings):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

    # Skip empty comments
    keep = [i for i, t in enumerate(texts) if str(t).strip().lower() not in NO_COMMENT]
    if len(keep) < MIN_COMMENTS:
        return None

    # Cluster the comments
    docs = [str(texts[i]) for i in keep]
    emb = np.asarray(embeddings)[keep]
    best = _choose_k(emb)
    if best is None:
        return None
    _, k, labels = best

    # One document per group, so a word is typical when it is frequent in this group and rare in the others
    group_docs = [" ".join(d for d, lab in zip(docs, labels) if lab == g) for g in range(k)]
    stop = list(ENGLISH_STOP_WORDS.union(EXTRA_STOP_WORDS))
    tfidf = TfidfVectorizer(stop_words=stop, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b")
    matrix = tfidf.fit_transform(group_docs)
    vocab = np.array(tfidf.get_feature_names_out())

    # Build the result for each group: keywords, size and the most typical comment
    groups = []
    for g in range(k):
        members = np.where(labels == g)[0]
        row = matrix[g].toarray().ravel()
        top = [i for i in np.argsort(row)[::-1][:N_KEYWORDS] if row[i] > 0]
        keywords = [str(vocab[i]) for i in top]
        center = emb[members].mean(axis=0)
        nearest = members[int(np.argmin(np.linalg.norm(emb[members] - center, axis=1)))]
        example = docs[nearest]
        groups.append({
            "name": ", ".join(keywords[:3]) if keywords else f"Group {g + 1}",
            "keywords": keywords,
            "count": int(len(members)),
            "total": int(len(docs)),
            "example": example[:160] + ("..." if len(example) > 160 else ""),
        })
    groups.sort(key=lambda x: x["count"], reverse=True)
    return groups

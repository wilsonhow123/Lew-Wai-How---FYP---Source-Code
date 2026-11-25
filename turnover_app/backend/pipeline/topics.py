# Topic probabilities from the saved BERTopic model. Follows fit_topic_flags (test branch) in main.ipynb.
import logging
import re

import joblib
import numpy as np

from .config import BERTOPIC_DIR, EMBEDDING_MODEL, TOPIC_MODELS

log = logging.getLogger("turnover.topics")


# The saved BERTopic model uses the FlatHDBSCAN class defined inside the notebook.
# Pickle looks for it in __main__, so it is defined again here (same code as cell 48).
def register_flat_hdbscan():
    import __main__
    from hdbscan import HDBSCAN
    from hdbscan.flat import HDBSCAN_flat

    class FlatHDBSCAN(HDBSCAN):
        def __init__(self, n_clusters=None, min_cluster_size=30, prediction_data=True):
            super().__init__(min_cluster_size=min_cluster_size, prediction_data=prediction_data)
            self.n_clusters = n_clusters

        def fit(self, X, y=None):
            flat = HDBSCAN_flat(
                X,
                n_clusters=self.n_clusters,
                min_cluster_size=self.min_cluster_size,
                prediction_data=True,
            )

            # Copy the fitted state (labels_, probabilities_, condensed tree, epsilon used for the cut)
            state = dict(flat.__dict__)
            state.pop("n_clusters", None)
            self.__dict__.update(state)

            # approximate_predict and membership_vector need prediction data
            if getattr(self, "prediction_data_", None) is None:
                self.generate_prediction_data()

            return self

    FlatHDBSCAN.__module__ = "__main__"
    FlatHDBSCAN.__qualname__ = "FlatHDBSCAN"
    setattr(__main__, "FlatHDBSCAN", FlatHDBSCAN)


# Load the MiniLM sentence embedding model (GPU if available)
def load_embedding_model():
    import torch
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")


# Column name of one topic
def topic_column_name(prefix, topic_id, labels):
    # Same naming rule as the notebook: <prefix>_topic_<id>_<label>
    label = labels.get(topic_id) or "topic"
    label = re.sub(r"[^a-z0-9_]+", "_", label.lower()).strip("_")
    return f"{prefix}_topic_{topic_id}_{label}"


# 'work_life_balance' -> 'Work life balance'
def readable(label):
    return label.replace("_", " ").capitalize()


# Scores one text column: MiniLM embedding, then UMAP, then BERTopic transform
class TopicScorer:

    def __init__(self, prefix, n_topics, labels, embedder):
        from bertopic import BERTopic

        umap_path = BERTOPIC_DIR / f"{prefix}_umap5.pkl"
        model_path = BERTOPIC_DIR / prefix / f"n_{n_topics}"
        for p in (umap_path, model_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing file: {p}")

        register_flat_hdbscan()
        self.prefix = prefix
        self.labels = labels
        self.embedder = embedder
        self.umap_model = joblib.load(umap_path)
        self.topic_model = BERTopic.load(str(model_path))
        self.topic_ids = [t for t in sorted(set(self.topic_model.topics_)) if t != -1]
        self.columns = [topic_column_name(prefix, tid, labels) for tid in self.topic_ids]

    # Topic probabilities for non empty texts. Shape: (number of texts, number of topics)
    def probabilities(self, texts):
        if not texts:
            return np.zeros((0, len(self.topic_ids)))

        embeddings = self.embedder.encode(texts, batch_size=128, show_progress_bar=False, convert_to_numpy=True)
        reduced = self.umap_model.transform(embeddings)
        _, probabilities = self.topic_model.transform(texts, embeddings=reduced)
        probabilities = np.atleast_2d(np.asarray(probabilities))
        probabilities = np.where(probabilities < 1e-6, 0.0, probabilities)

        if probabilities.shape[1] != len(self.topic_ids):
            raise ValueError(
                f"Probability columns ({probabilities.shape[1]}) do not match non-outlier topics ({len(self.topic_ids)})."
            )
        return probabilities


# Adds the topic columns to the data and finds the common topics of a group
class TopicFeatures:
    def __init__(self, embedder=None, scorers=None):
        self.embedder = embedder
        if scorers is not None:
            self.scorers = scorers
            return

        embedder = embedder or load_embedding_model()
        self.embedder = embedder
        self.scorers = {}
        for prefix, cfg in TOPIC_MODELS.items():
            try:
                self.scorers[prefix] = TopicScorer(prefix, cfg["n_topics"], cfg["labels"], embedder)
            except FileNotFoundError as err:
                if prefix == "Dislikes":
                    raise  # the model needs the Dislikes topics
                log.warning("%s topic model not loaded. %s", prefix, err)

    # Add the topic probability columns and return the main topic of each text.
    # Rows without text keep 0 in every topic column, as in the notebook.
    def add(self, df):
        df = df.copy()
        main_topics = {}

        for prefix, scorer in self.scorers.items():
            mask = (df[prefix] != "").to_numpy()
            probs = np.zeros((len(df), len(scorer.topic_ids)))
            if mask.any():
                texts = df.loc[mask, prefix].tolist()
                probs[mask] = scorer.probabilities(texts)

            for j, col in enumerate(scorer.columns):
                df[col] = probs[:, j]

            names = []
            for row in probs:
                if row.max() > 0:
                    tid = scorer.topic_ids[int(row.argmax())]
                    names.append(readable(scorer.labels.get(tid, f"topic {tid}")))
                else:
                    names.append(None)
            main_topics[prefix] = names

        return df, main_topics

    # Common topics of the uploaded group (KMeans on the Dislikes embeddings). None when not possible.
    def group_topics(self, texts):
        from .group_topics import MIN_COMMENTS, NO_COMMENT, find_group_topics

        if self.embedder is None:
            return None
        usable = [t for t in texts if str(t).strip().lower() not in NO_COMMENT]
        if len(usable) < MIN_COMMENTS:
            return None
        embeddings = self.embedder.encode(list(texts), batch_size=128, show_progress_bar=False, convert_to_numpy=True)
        return find_group_topics(list(texts), embeddings)

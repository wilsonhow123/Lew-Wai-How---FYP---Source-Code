# Full pipeline: clean the text, extract features, run CatBoost with the chosen threshold,
# explain with SHAP and work out the retention priority.
import logging
import threading

import joblib
import numpy as np
import pandas as pd

from .cleaning import PreprocessState, clean_frame
from .config import (
    CATBOOST_PATH,
    CHOSEN_T,
    CLASS_NAMES,
    ENCODE_COLS,
    FEATURE_COLS,
    HIGH_IDX,
    PREPROCESS_STATE_PATH,
)
from .features import extract_text_features
from .priority import LEVEL_NAMES, PriorityScorer
from .summary import build_summary, short_label
from .topics import TopicFeatures

log = logging.getLogger("turnover.predictor")


# Pick the class of each row
def predict_with_threshold(proba, t):
    # Same rule as cell 109 of the notebook: High when P(High) >= t, else the larger of Medium and Low
    other = 1 + np.argmax(proba[:, 1:], axis=1)
    return np.where(proba[:, 0] >= t, 0, other)


# Holds all models and runs the full pipeline
class Predictor:
    def __init__(self, model=None, topics=None, state=None):
        # Typo-fix counts and top 100 lists (preprocess_state.json)
        self.state = state if state is not None else PreprocessState.load(PREPROCESS_STATE_PATH)
        if not self.state.loaded:
            log.warning(
                "preprocess_state.json was not found. Title and Place typo fixing and the top 100 grouping are skipped. "
                "Run export_preprocess_state.py to create the file."
            )

        # CatBoost model
        if model is None:
            if not CATBOOST_PATH.exists():
                raise FileNotFoundError(f"Missing file: {CATBOOST_PATH}")
            model = joblib.load(CATBOOST_PATH)
        self.model = model

        # Topic models, priority scorer and a lock (one prediction at a time)
        self.topics = topics if topics is not None else TopicFeatures()
        self.priority = PriorityScorer()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Clean the input and build the 14 model features
    def _features(self, employees):
        raw = pd.DataFrame({
            "Likes": [e["likes"] for e in employees],
            "Dislikes": [e["dislikes"] for e in employees],
            "Title": [e["title"] for e in employees],
            "Place": [e["place"] for e in employees],
        })
        df = clean_frame(raw, self.state)
        df = extract_text_features(df)
        df, main_topics = self.topics.add(df)

        # Model input. Place and Title are text.
        X = df[FEATURE_COLS].copy()
        for col in ENCODE_COLS:
            X[col] = X[col].astype(str)
        return X, df["Swapped"].to_numpy(), main_topics, {"Dislikes": df["Dislikes"].tolist(), "Likes": df["Likes"].tolist()}, df["Title_full"].tolist()

    # SHAP values for the High class, from CatBoost itself (same method as compute_shap in the notebook)
    def _shap_high(self, X):
        from catboost import Pool

        pre = self.model[:-1]
        cb_model = self.model.named_steps["model"]

        X_t = pre.transform(X)
        cat_cols = [c for c in ENCODE_COLS if c in X_t.columns]
        pool = Pool(X_t, cat_features=cat_cols)
        sv = cb_model.get_feature_importance(pool, type="ShapValues")   # (rows, classes, features + 1)
        return list(X_t.columns), sv[:, HIGH_IDX, :-1]

    # ------------------------------------------------------------------
    # Results only (no group topics)
    def predict(self, employees):
        return self.predict_group(employees)[0]

    # Return the result of every employee and the common topics of the group (None for one employee)
    def predict_group(self, employees):
        with self._lock:
            X, swapped, main_topics, group_texts, titles_full = self._features(employees)
            # Probabilities, group and SHAP
            proba = self.model.predict_proba(X)
            pred = predict_with_threshold(proba, CHOSEN_T)
            feature_names, shap_vals = self._shap_high(X)
            # Common topics of the group (only for more than one employee)
            group_topics = None
            if len(employees) > 1:
                group_topics = {}
                for column, texts in group_texts.items():
                    try:
                        group_topics[column] = self.topics.group_topics(texts)
                    except Exception:
                        log.exception("Group topics failed for %s", column)
                        group_topics[column] = None

        # Build the result of each employee
        results = []
        for i, emp in enumerate(employees):
            probabilities = {name: float(proba[i, k]) for k, name in enumerate(CLASS_NAMES)}
            category = CLASS_NAMES[int(pred[i])]

            # SHAP value of every field
            contributions = []
            for j, feat in enumerate(feature_names):
                value = X.iloc[i][feat]
                if feat not in ENCODE_COLS:
                    value = float(value)
                contributions.append({
                    "feature": feat,
                    "input": value,
                    "value": float(shap_vals[i, j]),
                })

            row_topics = {prefix: names[i] for prefix, names in main_topics.items()}
            topic_list = [f"{prefix}: {name}" for prefix, name in row_topics.items() if name]

            # Retention priority from P(High) and the job level
            level, srpi, priority, level_matched = self.priority.score(probabilities["High"], titles_full[i])
            summary = build_summary(
                emp["title"], category, probabilities, CHOSEN_T, contributions, row_topics, bool(swapped[i])
            )
            # The priority sentence goes before the last sentence (the advice)
            summary.insert(-1, (
                f"The retention priority is {priority}. It looks at the chance of High turnover intention ({round(probabilities['High'] * 100)}%) "
                f"and the job level ({LEVEL_NAMES[level].lower()}{'' if level_matched else ', used because the job title does not show a clear level'})."
            ))

            # Fields sorted by size of effect, then the result sent to the website
            ranked = sorted(contributions, key=lambda c: abs(c["value"]), reverse=True)
            results.append({
                "id": emp["id"],
                "category": category,
                "score": probabilities[category],
                "probabilities": probabilities,
                "threshold": CHOSEN_T,
                "shap": [
                    {
                        "word": short_label(c["feature"], c["input"]),
                        "value": c["value"],
                        "feature": c["feature"],
                        "input": round(c["input"], 4) if isinstance(c["input"], float) else c["input"],
                    }
                    for c in ranked
                ],
                "topics": topic_list,
                "swapped": bool(swapped[i]),
                "priority": priority,
                "srpi": round(srpi, 4),
                "job_level": level,
                "job_level_name": LEVEL_NAMES[level] if level_matched else "Middle level",
                "summary": summary,
            })
        return results, group_topics

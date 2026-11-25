# Settings of the pipeline. Values come from main.ipynb.
import os
import json
import logging
from pathlib import Path

# backend folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Folder with the saved models (copy the models folder of the notebook here)
MODELS_DIR = Path(os.environ.get("MODELS_DIR", BASE_DIR / "models"))
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", BASE_DIR.parent / "frontend"))

# Paths of the saved files
CATBOOST_PATH = MODELS_DIR / "final_CatBoost.joblib"
BERTOPIC_DIR = MODELS_DIR / "bertopic"
PREPROCESS_STATE_PATH = MODELS_DIR / "preprocess_state.json"
SRPI_CUTOFFS_PATH = MODELS_DIR / "srpi_cutoffs.json"

# Limits for one request
MAX_EMPLOYEES = int(os.environ.get("MAX_EMPLOYEES", 500))
MAX_TEXT_CHARS = 5000

# Decision threshold of the final model, read from srpi_cutoffs.json
try:
    with open(SRPI_CUTOFFS_PATH, encoding="utf-8") as f:
        CHOSEN_T = float(json.load(f)["CHOSEN_T"])
except (OSError, KeyError, ValueError, TypeError):
    logging.getLogger("turnover.config").warning(
        "CHOSEN_T could not be read from %s. Copy srpi_cutoffs.json from the notebook to that place.", SRPI_CUTOFFS_PATH
    )

# Model output classes: class 0, 1 and 2
CLASS_NAMES = ["High", "Medium", "Low"]  # class 0, 1 and 2 of the model
HIGH_IDX = 0

# The 14 model inputs, same order as FEATURE_COLS in the notebook (cell 91)
FEATURE_COLS = [
    "Dislikes_sentiment",
    "Likes_sentiment",
    "Dislikes_word_count",
    "Dislikes_kw_compensation_ratio",
    "Dislikes_kw_culture_ratio",
    "Dislikes_kw_career_ratio",
    "Dislikes_kw_management_ratio",
    "Likes_pron_ratio",
    "Dislikes_noun_ratio",
    "Dislikes_pron_ratio",
    "Dislikes_topic_0_culture_and_management",
    "Dislikes_topic_2_work_life_balance",
    "Place",
    "Title",
]
# Text columns the CatBoost pipeline encodes
ENCODE_COLS = ["Place", "Title"]

# Pre-trained models used for feature extraction (cells 43 to 47)
SPACY_MODEL = "en_core_web_sm"
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Part-of-speech groups counted in the comments
POS_FEATURES = {
    "noun": {"NOUN"},
    "propn": {"PROPN"},
    "verb": {"VERB"},
    "aux": {"AUX"},
    "adj": {"ADJ"},
    "adv": {"ADV"},
    "pron": {"PRON"},
}

# Words counted for each keyword feature
KEYWORD_CATEGORIES = {
    "compensation": ["salary", "hike", "increment", "compensation", "pay", "benefit"],
    "career": ["appraisal", "promotion", "growth", "opportunity", "career", "skill", "development", "learn", "learning", "training"],
    "worklife": ["balance", "pressure", "hour", "shift", "timing"],
    "management": ["management", "manager", "hr", "policy"],
    "culture": ["culture", "politic", "team", "environment"],
}

# BERTopic model saved by the notebook (cell 50): models/bertopic/<prefix>/n_<topics>
# Only Dislikes is used. labels = name of each topic id.
TOPIC_MODELS = {
    "Dislikes": {
        "n_topics": 7,
        "labels": {
            0: "culture_and_management",
            1: "appraisal",
            2: "work_life_balance",
            3: "hike_and_promotion",
            4: "job_security",
            5: "project_allocation_and_bench",
            6: "general_company_comment",
        },
    }
}

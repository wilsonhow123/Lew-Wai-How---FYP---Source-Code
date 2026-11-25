# Cleaning step of the pipeline.
# The rules are copied from the cleaning() function in main.ipynb.
# Typo fixing needs counts from the training data, read from models/preprocess_state.json
# (made by export_preprocess_state.py).
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from .dictionaries import (
    COMPANY_RE,
    LEVEL_RE,
    NONE_RE,
    PLACE_ALIAS,
    PLACE_CITY_WORDS,
    PLACE_GROUPS,
    PLACE_MULTI_WORD_CITIES,
    PLACE_NOT_A_PLACE,
    PLACE_NOT_A_PLACE_RE,
    PLACE_STATES,
    PLACE_WORDS,
    PSEUDO_MISSING,
    ROLE_END_RE,
    TITLE_ABBR,
    TITLE_ABBR_END,
    TITLE_ABBR_MID,
    TITLE_PRE_REPLACE,
)

# Hide a pandas notice. The result is the same as in the notebook.
warnings.filterwarnings("ignore", category=FutureWarning, message=".*Downcasting behavior in `replace`.*")

# Settings from the notebook for typo fixing
TITLE_MIN_COUNT = 30
TITLE_CUTOFF = 80
PLACE_MIN_COUNT = 30
PLACE_MAX_TYPO_COUNT = 2
PLACE_MIN_LEN = 7
PLACE_CUTOFF = 80
TOP_N = 100          # group_top_titles keeps the 100 most common values and maps the rest to "other"


# Values learned from the training data that the cleaning step needs
class PreprocessState:

    def __init__(self, title_vocab=None, place_known=None, place_vocab=None,
                 top_titles=None, top_places=None, loaded=False):
        self.title_vocab = list(title_vocab or [])
        self.title_vocab_set = set(self.title_vocab)
        self.place_known = set(place_known or [])
        self.place_vocab = list(place_vocab or [])
        self.top_titles = set(top_titles) if top_titles is not None else None
        self.top_places = set(top_places) if top_places is not None else None
        self.loaded = loaded

    # Read the json file. If it is missing, an empty state is returned (typo fixing and top 100 grouping are skipped).
    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists():
            return cls(loaded=False)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            title_vocab=data["title_vocab"],
            place_known=data["place_known"],
            place_vocab=data["place_vocab"],
            top_titles=data["top_titles"],
            top_places=data["top_places"],
            loaded=True,
        )


# ---------------------------------------------------------------------------
# Likes and Dislikes (clean_text in the notebook)
# ---------------------------------------------------------------------------
# Basic text cleaning for Likes and Dislikes (lower case, remove links, tags, symbols, repeated words)
def _normalise_text(series):
    return (series
        .str.lower()

        .str.strip()

        # Replace newline with space
        .str.replace(r"[\r\n\t]+", " ", regex=True)

        # Remove URLs
        .str.replace(r"https?://\S+|www\.\S+", " ", regex=True)

        # Remove HTML tags and entities
        .str.replace(r"<[^>]+>", " ", regex=True)
        .str.replace(r"&[a-zA-Z]+;|&#\d+;", " ", regex=True)

        # Remove trailing " ... read more" text commonly added by web scrapers
        .str.replace(r"\s*\.{2,}\s*read more\s*$", " ", regex=True)

        # Ignore non ascii character
        .str.encode('ascii', 'ignore').str.decode('ascii')

        # Remove email addresses and username
        .str.replace(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", " ", regex=True)
        .str.replace(r"(?<!\w)@\w+", " ", regex=True)

        # Replace the remaining @ symbol with "at" ("meeting @ 5pm" -> "meeting at 5pm")
        .str.replace(r"\s*@\s*", " at ", regex=True)

        # Remove @ symbol (mentions/handles have no sentiment value)
        .str.replace(r"@", "", regex=True)

        # Remove # symbol but keep the word after it (hashtags often carry meaning)
        .str.replace(r"#", "", regex=True)

        # Replace '&' with 'and'
        .str.replace(r"\s*&\s*", " and ", regex=True)

        # Replace dots between words with a space
        .str.replace(r"(?<=[a-z])\.(?=[a-z])", " ", regex=True)

        # single char repeated more than 1 in a word, and the word is just for the char
        .str.replace(r'\b([a-z])\1{2,}\b', '', regex=True)

        # COLLAPSE CONSECUTIVE DUPLICATE WORDS (e.g., "no no no no" -> "no")
        .str.replace(r'\b(\w+)(?:\s+\1\b)+', r'\1', regex=True)

        .str.replace(r'\s+', ' ', regex=True).str.strip()
    )



# Clean the Likes and Dislikes columns
def clean_text_columns(df):
    df = df.copy()
    for col in ("Likes", "Dislikes"):
        df[col] = _normalise_text(df[col].fillna("").astype(str))

        if col == "Dislikes":
            # Comments like 'nothing' or 'na' become 'no dislike'
            df[col] = df[col].str.replace(NONE_RE, "no dislike", regex=True)

        # Replace pseudo-missing values with empty strings
        df[col] = df[col].replace(list(PSEUDO_MISSING), np.nan).fillna("")
    return df


# ---------------------------------------------------------------------------
# Title (clean_title in the notebook)
# ---------------------------------------------------------------------------
# Clean one job title. Returns NaN when it is not a usable title.
def clean_title(title):
    s = str(title)

    # 1. Remove the scraper suffix "(working remotely)" and any other bracket note
    s = re.sub(r"\(\s*working remotely\s*\)", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)

    # 2. Replace "&" with "and"
    s = s.replace("&", " and ")

    # 2a. Merge dotted letter abbreviations ("i.t." -> "it", "m.b.a" -> "mba", "r.n.d." -> "rnd")
    s = re.sub(r"\b[a-z](?:\.[a-z])+\b\.?", lambda m: m.group(0).replace(".", ""), s)

    # 3. Split words joined by a dot ("sr.engineer" -> "sr. engineer"), then remove all dots
    s = re.sub(r"(?<=[a-z])\.(?=[a-z])", ". ", s)
    s = s.replace(".", " ")

    # 4. Remove grade codes and numbers such as "a4", "l2", "5+"
    s = re.sub(r"\b[a-z]?\d+[a-z]?\b", " ", s)

    # 5. Remove every character except letters, separators (/ , ; | -) and spaces
    s = re.sub(r"[^a-z/,;|\-\s]", " ", s)

    # 6. Put one space around each separator and collapse repeated spaces and dashes
    s = re.sub(r"\s*([/,;|])\s*", r" \1 ", s)
    s = re.sub(r"\s*-+\s*", " - ", s)
    s = re.sub(r"\s+", " ", s).strip(" -/,;|")

    for pat, rep in TITLE_PRE_REPLACE:
        s = re.sub(pat, rep, s)

    # 7. Expand abbreviations word by word. "admin", "eng" and "dev" depend on the position
    s = s.replace("dev ops", "devops")
    words = s.split(" ")
    s = " ".join((TITLE_ABBR_END if i == len(words) - 1 else TITLE_ABBR_MID).get(w) or TITLE_ABBR.get(w, w)
        for i, w in enumerate(words))

    # 8. Keep the first role when a title lists several roles ("manager / senior manager" -> "manager")
    parts = re.split(r"\s[/,;|]\s", s)
    first = parts[0]
    if len(parts) > 1 and not ROLE_END_RE.search(first.split(" - ")[0].strip()):
        # The separator joins two words of one title ("quality assurance/quality control manager"), so keep the whole title
        first = re.sub(r"\s[/,;|]\s", " and ", s)

    # 9. Drop the department note after a dash ("manager - legal" -> "manager")
    if " - " in first:
        head = first.split(" - ")[0]
        if LEVEL_RE.search(head):
            first = head
    s = re.sub(r"\s+", " ", first).strip()

    # 10. Return NaN when the value is empty, only a place name, a company name or a long sentence
    toks = s.split()
    if (not toks or all(t in PLACE_WORDS for t in toks) or COMPANY_RE.search(s) or len(toks) > 8):
        return np.nan

    return s


# Fix spelling in a title: a rare word is replaced by the closest common word (same rule as the notebook)
def fix_title_typos(title, state):
    if pd.isna(title) or not state.title_vocab:
        return title

    def fix_word(w):
        if len(w) < 5 or not w.isalpha() or w in state.title_vocab_set:
            return w
        m = process.extractOne(w, state.title_vocab, scorer=fuzz.ratio, score_cutoff=TITLE_CUTOFF)
        return m[0] if m else w

    return " ".join(fix_word(w) for w in title.split())


# ---------------------------------------------------------------------------
# Place (clean_place in the notebook)
# ---------------------------------------------------------------------------
# Clean one place (input is already lower case). Returns a standard place or NaN.
def clean_place(place):
    s = str(place)

    # 1. Remove the scraper suffix "(working remotely)" and any other bracket note
    s = re.sub(r"\([^)]*\)", " ", s)

    # 2. Remove non-ASCII characters
    s = s.encode("ascii", "ignore").decode("ascii")

    # 3. Split a value that lists several places or a place with its state
    #    ("pune, maharashtra", "bengaluru/bangalore", "mumbai and pune")
    parts = re.split(r"[,/;&|]|\sand\s|\s-\s|\s\+\s", s)

    candidates = []
    for part in parts:
        # 4. Keep letters only (removes digits, pin codes, dots and sector numbers)
        part = re.sub(r"[^a-z\s]", " ", part)
        part = re.sub(r"\s+", " ", part).strip()
        if not part:
            continue

        # 5. Remove a state written after the place ("neemrana rajsthan" -> "neemrana")
        for state in sorted(PLACE_STATES, key=len, reverse=True):
            if part.endswith(" " + state):
                part = part[: -len(state)].strip()
                break

        # 6. Map the part to the standard city name
        words = part.split()
        if part in PLACE_ALIAS:
            part = PLACE_ALIAS[part]
        else:
            std = None
            # 6a. a standard city made of several words appears inside the part ("greater noida phase")
            for city in PLACE_MULTI_WORD_CITIES:
                if re.search(r"\b" + city + r"\b", part):
                    std = city
                    break
            # 6b. the part starts with a long local name ("kandivali east" -> "kandivali")
            if std is None and len(words) > 1 and len(words[0]) >= 5 and words[0] in PLACE_ALIAS:
                std = PLACE_ALIAS[words[0]]
            # 6c. a main city word appears in the part ("hinjewadi pune" -> "pune")
            if std is None and len(words) <= 5:
                hit = [PLACE_ALIAS.get(w, w) for w in words if w in PLACE_CITY_WORDS]
                if hit:
                    std = hit[0]
            if std is not None:
                part = std
        candidates.append(part)

    # 7. Choose one part: the first standard city, then the first part that is not a state
    cities = [c for c in candidates if c in PLACE_GROUPS]
    others = [c for c in candidates if c not in PLACE_STATES]
    if cities:
        s = cities[0]
    elif others:
        s = others[0]
    elif candidates:
        s = candidates[0]
    else:
        return np.nan

    # 8. Return NaN when the value is not a place or is a long sentence
    if (s in PLACE_NOT_A_PLACE or PLACE_NOT_A_PLACE_RE.search(s)
            or len(s.split()) > 4 or len(s) < 2):
        return np.nan
    return s


# Fix spelling in a place: a rare place is replaced by the closest common place (same rule as the notebook)
def fix_place_typos(place, state):
    if pd.isna(place) or not state.place_vocab:
        return place
    if place in state.place_known or len(place) < PLACE_MIN_LEN:
        return place
    m = process.extractOne(place, state.place_vocab, scorer=fuzz.ratio, score_cutoff=PLACE_CUTOFF)
    return m[0] if m else place


# ---------------------------------------------------------------------------
# Title and Place columns (clean_non_ordinal_categorical and group_top_titles in the notebook)
# ---------------------------------------------------------------------------
# First step for Title and Place: lower case, strip, remove line breaks
def basic_categorical(series):
    s = series.fillna("").astype(str).str.lower().str.strip()
    return s.str.replace(r"[\n\t\r]+", " ", regex=True)


# Last step for Title and Place: remove repeated words, empty values become 'unknown'
def finish_categorical(series):
    s = series.astype(object).str.replace(r"\b(\w+)\s+\1\b", r"\1", regex=True)
    s = s.replace(list(PSEUDO_MISSING), np.nan)
    return s.fillna("unknown")


# Clean Title and Place, keep Title_full, then group rare values as 'other'
def clean_categorical_columns(df, state):
    df = df.copy()

    title = basic_categorical(df["Title"]).apply(clean_title).astype(object)
    title = title.map(lambda t: fix_title_typos(t, state))
    title = finish_categorical(title)

    place = basic_categorical(df["Place"]).apply(clean_place).astype(object)
    place = place.map(lambda p: fix_place_typos(p, state))
    place = finish_categorical(place)

    # Full title before grouping (used only for the priority level)
    df["Title_full"] = title.astype(object)

    # Keep the 100 most common values, the rest become "other"
    if state.top_titles is not None:
        title = title.map(lambda v: v if v in state.top_titles else "other")
    if state.top_places is not None:
        place = place.map(lambda v: v if v in state.top_places else "other")

    df["Title"] = title.astype(object)
    df["Place"] = place.astype(object)
    return df


# Input: Likes, Dislikes, Title, Place (raw text). Output: same columns, cleaned (plus Title_full).
def clean_frame(df, state):
    df = clean_text_columns(df)
    df = clean_categorical_columns(df, state)
    return df

# Run this once, in the project folder that holds data/raw.parquet and data/cleaned.parquet.

# The notebook fixes Title and Place typos with counts from the whole training data
# and keeps only the 100 most common Title and Place values. A single employee cannot give
# these counts, so they are saved once into models/preprocess_state.json.

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from turnover_app.backend.pipeline.cleaning import (  # noqa: E402
    PLACE_MAX_TYPO_COUNT,
    PLACE_MIN_COUNT,
    TITLE_MIN_COUNT,
    TOP_N,
    basic_categorical,
    clean_place,
    clean_title,
)
from turnover_app.backend.pipeline.config import PREPROCESS_STATE_PATH  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data", help="folder with raw.parquet and cleaned.parquet")
    parser.add_argument("--out", default=str(PREPROCESS_STATE_PATH))
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    raw = pd.read_parquet(data_dir / "raw.parquet")
    cleaned = pd.read_parquet(data_dir / "cleaned.parquet")

    # Same rows as the notebook: only the year 2023
    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
    raw = raw[raw["Date"].dt.year == 2023]

    # Title: words that appear at least TITLE_MIN_COUNT times after clean_title
    titles = basic_categorical(raw["Title"]).apply(clean_title)
    freq = Counter(w for t in titles.dropna() for w in t.split())
    title_vocab = sorted(w for w, c in freq.items() if c >= TITLE_MIN_COUNT and len(w) >= 5 and w.isalpha())

    # Place: counts after clean_place
    places = basic_categorical(raw["Place"]).apply(clean_place)
    counts = places.dropna().value_counts()
    place_known = counts[counts > PLACE_MAX_TYPO_COUNT].index.tolist()
    place_vocab = counts[counts >= PLACE_MIN_COUNT].index.tolist()

    # The 100 most common cleaned values (group_top_titles in the notebook)
    top_titles = cleaned["Title"].value_counts().head(TOP_N).index.tolist()
    top_places = cleaned["Place"].value_counts().head(TOP_N).index.tolist()

    state = {
        "title_vocab": title_vocab,
        "place_known": place_known,
        "place_vocab": place_vocab,
        "top_titles": top_titles,
        "top_places": top_places,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(state, indent=1), encoding="utf-8")

    print(f"Saved {out}")
    print(f"  title words: {len(title_vocab)} | known places: {len(place_known)} | place vocabulary: {len(place_vocab)}")
    print(f"  top titles: {len(top_titles)} | top places: {len(top_places)}")


if __name__ == "__main__":
    main()

"""Retention priority (SRPI). Follows the SRPI cell of main.ipynb (Sharma et al., 2026).

SRPI = P(High) x J        J = job level / 5, the job level comes from the cleaned job title
Priority is High when SRPI >= q75, Moderate when SRPI >= q50, otherwise Low.
q50 and q75 are the percentiles of the test set. The notebook saves them in srpi_cutoffs.json.
"""
import json
import logging
import re

from .config import SRPI_CUTOFFS_PATH

log = logging.getLogger("turnover.priority")

# Same rules and same order as LEVEL_RULES in the notebook
LEVEL_RULES = [
    (5, r"director|head|vice president|\bvp\b|president|partner|general manager"),
    (4, r"manager|architect|principal|\blead\b|team leader"),
    (3, r"assistant manager|deputy|associate manager|senior|specialist|supervisor"),
    (2, r"consultant|engineer|analyst|developer|executive|officer|"
        r"accountant|administrator|coordinator|technician"),
    (1, r"intern|trainee|apprentice|junior|associate|assistant|fresher"),
]

# The notebook fills a title that matches no rule with the median level of the test set.
# The level is read from the full cleaned title (Title_full), before the top 100 grouping.
# From the level counts printed by the notebook (1: 141, 2: 975, 3: 486, 4: 716, 5: 61) the median is 3.
DEFAULT_LEVEL = 3

# Used only when srpi_cutoffs.json is missing (rounded values printed by the notebook)
FALLBACK_CUTOFFS = {"q50": 0.07461630027537873, "q75": 0.15432009456348664}

LEVEL_NAMES = {1: "Entry level", 2: "Junior level", 3: "Senior level", 4: "Manager level", 5: "Director level"}


def title_to_level(title):
    t = str(title).lower()
    for level, pattern in LEVEL_RULES:
        if re.search(pattern, t):
            return level
    return None


class PriorityScorer:
    def __init__(self, path=SRPI_CUTOFFS_PATH):
        self.loaded = False
        self.q50 = FALLBACK_CUTOFFS["q50"]
        self.q75 = FALLBACK_CUTOFFS["q75"]
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.q50, self.q75 = float(data["q50"]), float(data["q75"])
            self.loaded = True
        except (OSError, KeyError, ValueError):
            log.warning(
                "srpi_cutoffs.json was not found at %s. The rounded values from the notebook are used. "
                "Copy the file from reports/final_test to that place.", path
            )

    def score(self, p_high, title):
        """Return (job level, SRPI, priority). Title is the full cleaned title. The level is the filled level when the title matches no rule."""
        level = title_to_level(title)
        matched = level is not None
        if not matched:
            level = DEFAULT_LEVEL
        srpi = float(p_high) * (level / 5)
        if srpi >= self.q75:
            priority = "High"
        elif srpi >= self.q50:
            priority = "Moderate"
        else:
            priority = "Low"
        return level, srpi, priority, matched

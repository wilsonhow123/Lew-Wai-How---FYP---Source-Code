# Retention priority (SRPI). Follows the SRPI cell of main.ipynb (Sharma et al., 2026).
# SRPI = P(High) x job level / 5
# Priority: High if SRPI >= q75, Moderate if SRPI >= q50, otherwise Low.
# q50 and q75 come from srpi_cutoffs.json (saved by the notebook).
import json
import logging
import re

from .config import SRPI_CUTOFFS_PATH

log = logging.getLogger("turnover.priority")

# Job level rules (regex on the title). The first match wins, checked from level 5 down to 1.
LEVEL_RULES = [
    (5, r"director|head|vice president|\bvp\b|president|partner|general manager"),
    (4, r"manager|architect|principal|\blead\b|team leader"),
    (3, r"assistant manager|deputy|associate manager|senior|specialist|supervisor"),
    (2, r"consultant|engineer|analyst|developer|executive|officer|"
        r"accountant|administrator|coordinator|technician"),
    (1, r"intern|trainee|apprentice|junior|associate|assistant|fresher"),
]

# Level used when no rule matches (median level of the notebook data)
DEFAULT_LEVEL = 3

# Used only when srpi_cutoffs.json is missing
FALLBACK_CUTOFFS = {"q50": 0.07461630027537873, "q75": 0.15432009456348664}

# Level number to the name shown on the website
LEVEL_NAMES = {1: "Entry level", 2: "Junior level", 3: "Senior level", 4: "Manager level", 5: "Director level"}


# Return the job level (1 to 5) of a title, or None when no rule matches
def title_to_level(title):
    t = str(title).lower()
    for level, pattern in LEVEL_RULES:
        if re.search(pattern, t):
            return level
    return None


# Calculates SRPI and priority for one employee
class PriorityScorer:
    def __init__(self, path=SRPI_CUTOFFS_PATH):
        # Read the two cut-offs from the json file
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

    # Return (level, SRPI, priority, matched). Title is the full cleaned title.
    # matched is False when the default level was used.
    def score(self, p_high, title):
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

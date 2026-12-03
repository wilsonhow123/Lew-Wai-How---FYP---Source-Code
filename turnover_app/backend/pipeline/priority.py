# Retention priority (SRPI), based on Sharma et al. (2026).
# SRPI = P(High) x job level / 5
# Priority: High if SRPI >= q75, Moderate if SRPI >= q50, otherwise Low.
# q50 and q75 come from srpi_cutoffs.json (saved after training).
import json
import logging
import re

from .config import SRPI_CUTOFFS_PATH

log = logging.getLogger("turnover.priority")

# Job level rules: seniority keywords in the title. Must be the same as the SRPI cell in main.ipynb.
# Checked from top to bottom. The first rule that matches gives the level.
# Only seniority keywords are used. The job family (engineer, analyst, HR, sales) does not matter.
LEVEL_RULES = [
    # Assistant of a senior person, not the senior person (secretary to vice president)
    (2, r"secretary to|assistant to|\bea to\b|\bpa to\b"),

    # Still in training
    (1, r"trainee|\bintern\b|internship|apprentice|fresher"),

    # One step below a top role
    (4, r"\b(assistant|associate|deputy|joint)\s+(general manager|vice president|director)\b|"
        r"deputy head|chief engineer|chief manager|"
        r"\b(area|branch|territory|zonal|cluster|section|shift|unit|store|plant) head\b"),

    # One step below a manager, and owner or partner words that are not top roles
    (3, r"\b(assistant|associate|deputy|junior)\b.*\bmanager\b|"
        r"product owner|business partner|channel partner|staffing partner"),

    # Top level
    (5, r"\bchief\b|\b(ceo|coo|cfo|cto|cio|cmo|chro|cxo)\b|president|director|\bhead\b|"
        r"general manager|founder|owner|partner|chairman"),

    # Manager or lead
    (4, r"manager|\blead\b|\bleader\b|principal|architect"),

    # Senior staff or supervisor
    (3, r"senior|specialist|supervisor|incharge|expert|\bsme\b"),

    # Below regular staff
    (1, r"junior|associate|assistant"),
]

# A title without any level keyword is a regular staff member (consultant, engineer, analyst, executive)
DEFAULT_LEVEL = 2

# Used only when srpi_cutoffs.json is missing. Replace with the new q50 and q75 printed by the notebook.
FALLBACK_CUTOFFS = {"q50": 0.0656426760720891, "q75": 0.14217217755792594}

# Level number to the name shown on the website
LEVEL_NAMES = {1: "Entry level", 2: "Staff level", 3: "Senior level", 4: "Manager level", 5: "Top management level"}


# Return the job level (1 to 5) of a title, or None when the title has no level keyword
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
                "srpi_cutoffs.json was not found at %s. The fallback cut-offs are used. "
                "Copy the file from reports/final_test to that place.", path
            )

    # Return (level, SRPI, priority, matched). Title is the full cleaned title.
    # matched is False when the title has no level keyword, so DEFAULT_LEVEL (staff level) was used.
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
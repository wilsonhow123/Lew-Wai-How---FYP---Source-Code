# Explanation text written by the Gemini API.
#
# The website sends the model results (category, probabilities, SHAP values, topics).
# This module builds the prompt from those results and returns the text from Gemini.
# The raw Likes and Dislikes text is not sent to Gemini.
import logging
import os
import re
import time
from pathlib import Path

import requests

from .config import CLASS_NAMES
from .glossary import FIELD_INFO
from .summary import phrase

log = logging.getLogger("turnover.llm")

# SETTINGS
# Read backend/.env (KEY=value per line). Variables already set in the system are kept.
def _load_env_file():
    path = Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()

# The key is read from backend/.env (GEMINI_API_KEY=...) or from the system environment.
GEMINI_API_KEY = ""
# Change the model name here if you want another Gemini model.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_TIMEOUT = 40          # seconds
# Models to try when the main model stays busy, separated by commas (for example GEMINI_FALLBACK_MODELS=model-a,model-b)
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.environ.get("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
RETRIES = 3                 # extra tries when Gemini is busy (429, 500, 503)
MAX_FACTORS = 4              # how many raising and lowering fields go into the prompt

# TIMELINES
# Fixed timelines, so the same group and priority always get the same timelines.
# Order: (conversation action, action that reduces the main reason, action that protects what works)
TIMELINES = {
    "urgent":   ("this week",    "this month",        "ongoing"),
    "moderate": ("this month",   "next quarter",      "ongoing"),
    "low":      ("next quarter", "next review cycle", "ongoing"),
}

# PROMPT (edit this text to change how Gemini writes)
SYSTEM_PROMPT = """You write a practical advisory note about one employee for HR staff, managers and team leads who are not data experts. The note explains the result of an employee turnover intention check and helps the reader decide what to do next.

About the check:
- It reads the Likes and Dislikes comments of one employee plus the job title and the place.
- It places the employee in the Low, Medium or High turnover intention group.
- The retention priority (Low, Moderate or High) tells the reader who to talk to first. It looks at the chance of High turnover intention and the job level, so a senior employee with the same chance gets a higher priority.
- Each point in the message shows how much it pushed the risk up or down. A bigger push means a bigger effect.

Write exactly these sections as plain text. Each section starts on a new line with its label and a colon.

Result:
2 sentences. Say the group, the chance of High turnover intention, the chance of the other groups when the result is close, and the retention priority with the job level. If another group is close, say so and say that the result is not clear cut.

Why this result:
4 to 5 sentences. Explain the 3 biggest points. For each point say what it is about, whether it raised or lowered the risk, and what it may look like in the daily work of this employee. Then join the points into one story, for example a negative tone together with a workload topic may show an employee who feels overloaded and unheard. Name the one point that matters most. If a point lowered the risk, say what is working well and should be protected. If a positive point still raised the risk, explain that it was less positive than usual for low risk employees.

What may be behind it:
3 to 4 sentences. Give the 2 or 3 most likely reasons for the pattern, from the most to the least likely. For each reason say which point in the message supports it and what the reader should check to confirm or reject it. Use the main topic of the Dislikes comment if one is given. Use careful words such as "may", "could" or "the pattern suggests". Make clear that these are possible reasons and they must be confirmed in a conversation.

Suggested actions:
Write the label alone on its line. Then write 3 lines in this order: the conversation action, the action that reduces the main reason found above, and the action that protects what already works. Each line starts with "Action (" plus the timeline given for that action in the message, then "):". Use the timelines exactly as given and never change them. Never write the word "when". After the colon say what to do, who should do it (for example the direct manager, the team lead or HR), and why it fits this employee. The reason must name the main reason or the strength found above. Do not use the group name as the reason. For the protect action, name the strength from the points that lowered the risk or from the topics. For a Low group, keep the conversation a normal check-in about staying engaged.

Questions to ask:
Write the label alone on its line. Then write 3 lines. Each line starts with "Question:" and gives one open question the manager can ask in the conversation. The questions must follow from the reasons above, must not hint at the answer and must not be answered with only yes or no. Do not mention the check or the comments in the questions.

Rules:
- Use only the facts in the message. Do not invent facts, numbers, events or quotes. Do not guess the age, gender, health or personal life of the employee.
- The result shows patterns in the comments. It does not prove that the employee will leave or why. Do not state a cause as a fact.
- Write plain text. Do not use markdown, bullet points, bold text, headings or numbering. Use only the labels above.
- Use simple everyday words and short sentences. Explain any idea in plain words.
- Do not use technical terms such as SHAP, model, probability, threshold, cut-off, sentiment score, classifier, feature or algorithm. Do not mention any numbers other than percentages.
- If the Likes and Dislikes text looked reversed, add one sentence in the Result section asking the reader to check that the comments were entered in the right boxes.
- Keep the tone neutral and respectful. Keep the whole note under 450 words."""


class GeminiError(Exception):
    pass


def get_api_key():
    return os.environ.get("GEMINI_API_KEY") or GEMINI_API_KEY


def is_configured():
    return bool(get_api_key().strip())


# Check the data sent by the website
def _safe_text(value, limit=80):
    return re.sub(r"[^A-Za-z0-9 &/:.,()'\-]", "", str(value))[:limit].strip()


def _number(value, low, high, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not low <= number <= high:
        raise ValueError(f"{name} is out of range.")
    return number


# Check and clean the request body. Only known fields and short text are kept.
def clean_insight(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
        raise ValueError('The request must contain an object called "result".')
    result = payload["result"]

    category = result.get("category")
    if category not in CLASS_NAMES:
        raise ValueError("The category is not valid.")

    probabilities_in = result.get("probabilities")
    if not isinstance(probabilities_in, dict):
        raise ValueError("The probabilities are missing.")
    probabilities = {name: _number(probabilities_in.get(name), 0, 1, f"Probability of {name}") for name in CLASS_NAMES}


    shap = []
    for item in (result.get("shap") or [])[:30]:
        if not isinstance(item, dict) or item.get("feature") not in FIELD_INFO:
            continue
        feature = item["feature"]
        value = _number(item.get("value"), -100, 100, "A SHAP value")
        if feature in ("Place", "Title"):
            shown = _safe_text(item.get("input"), 60)
        else:
            shown = _number(item.get("input"), -1e6, 1e6, "An input value")
        shap.append({"feature": feature, "input": shown, "value": value})
    if not shap:
        raise ValueError("The SHAP values are missing.")

    topics = [_safe_text(t, 80) for t in (result.get("topics") or [])[:4] if isinstance(t, str)]

    return {
        "title": _safe_text(payload.get("title", ""), 60),
        "category": category,
        "priority": result.get("priority") if result.get("priority") in ("Low", "Moderate", "High") else None,
        "job_level": _safe_text(result.get("job_level_name", "") + (" (assumed, as the job title gives no level)" if result.get("job_level_assumed") else ""), 80),
        "probabilities": probabilities,
        "shap": shap,
        "topics": [t for t in topics if t],
        "swapped": bool(result.get("swapped")),
    }


# Pick the timelines of the three actions. The stronger of the group and the priority decides.
def pick_timelines(category, priority):
    if category == "High" or priority == "High":
        return TIMELINES["urgent"]
    if category == "Medium" or priority == "Moderate":
        return TIMELINES["moderate"]
    return TIMELINES["low"]


# Build the message for Gemini
def build_message(insight):
    pct = lambda p: f"{round(p * 100)}%"
    prob = insight["probabilities"]
    ranked = sorted(insight["shap"], key=lambda c: abs(c["value"]), reverse=True)
    up = [c for c in ranked if c["value"] > 0][:MAX_FACTORS]
    down = [c for c in ranked if c["value"] < 0][:MAX_FACTORS]

    def line(c):
        info = FIELD_INFO[c["feature"]]
        return (
            f"- {info['label']}: {phrase(c['feature'], c['input'])}. "
            f"What it means: {info['how']} "
            f"Push on the risk: {c['value']:+.2f}."
        )

    up_lines = [line(c) for c in up] or ["- none"]
    down_lines = [line(c) for c in down] or ["- none"]

    parts = [
        f"Job title: {insight['title'] or 'not given'}",
        f"Group: {insight['category']}",
        f"Chance of High turnover intention: {pct(prob['High'])}. Chance of Medium: {pct(prob['Medium'])}. "
        f"Chance of Low: {pct(prob['Low'])}.",
        f"Retention priority: {insight['priority'] or 'not given'}" + (f" (job level: {insight['job_level']})" if insight["job_level"] else ""),
        "",
        "Points that raised the risk (largest first):",
        *up_lines,
        "",
        "Points that lowered the risk (largest first):",
        *down_lines,
        "",
        "Topics found in the comments: " + ("; ".join(insight["topics"]) if insight["topics"] else "none"),
    ]
    if insight["swapped"]:
        parts.append("The Likes and Dislikes text looked reversed, so the model swapped them before scoring.")

    # Fixed timelines for the Suggested actions section
    talk, fix, protect = pick_timelines(insight["category"], insight["priority"])
    parts += [
        "",
        f"Timelines to use: conversation action ({talk}), reason action ({fix}), protect action ({protect}).",
    ]
    return "\n".join(parts)


# Call Gemini
# Return the explanation as a list of short paragraphs.
def explain(insight):
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": build_message(insight)}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 4096},
    }
    res = None
    for model in [GEMINI_MODEL] + GEMINI_FALLBACK_MODELS:
        for attempt in range(RETRIES + 1):
            try:
                res = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    json=body,
                    headers={"x-goog-api-key": get_api_key().strip(), "Content-Type": "application/json"},
                    timeout=GEMINI_TIMEOUT,
                )
            except requests.RequestException as err:
                raise GeminiError(f"Gemini could not be reached ({type(err).__name__}).")

            # 429 and 5xx are usually short spikes, so wait and try again
            if res.status_code in (429, 500, 503) and attempt < RETRIES:
                log.info("Gemini (%s) returned %s, retrying (%s/%s)", model, res.status_code, attempt + 1, RETRIES)
                time.sleep(2 * (attempt + 1))
                continue
            break
        if res.status_code not in (429, 500, 503):
            break
        log.info("Gemini model %s is busy, trying the next model if there is one", model)

    if res.status_code != 200:
        try:
            detail = res.json()["error"]["message"]
        except Exception:
            detail = res.text
        log.warning("Gemini returned %s: %s", res.status_code, detail[:300])
        raise GeminiError(f"Gemini returned status {res.status_code}. {detail[:200]}")

    try:
        parts = res.json()["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError, ValueError):
        raise GeminiError("Gemini returned an answer that could not be read.")
    if not text:
        raise GeminiError("Gemini returned an empty answer.")

    # Plain paragraphs only
    text = re.sub(r"[*#`_]+", "", text)
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    return [p[:1200] for p in paragraphs[:14]]
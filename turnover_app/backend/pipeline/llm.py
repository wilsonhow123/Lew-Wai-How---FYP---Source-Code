# Gemini explanation writer.
# The website sends the model results (group, probabilities, SHAP values, topics).
# This module builds the prompt from them and returns Gemini's text.
# The raw Likes and Dislikes comments are never sent to Gemini.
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
# Backup models to try when the main model stays busy (comma separated)
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.environ.get("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
RETRIES = 3                 # extra tries when Gemini is busy (429, 500, 503)
MAX_FACTORS = 4              # how many raising and lowering fields go into the prompt

# PROMPT
SYSTEM_PROMPT = """You write a short advisory note about one employee for HR staff and managers who are not data experts. The note explains the result of an employee turnover intention check and gives practical advice.

About the check:
- It reads the Likes and Dislikes comments of one employee plus the job title and the place.
- It places the employee in the Low, Medium or High turnover intention group.
- The retention priority (Low, Moderate or High) tells HR who to talk to first. It looks at the chance of High turnover intention and the job level, so a senior employee with the same chance gets a higher priority.
- Each point in the message shows how much it pushed the risk up or down. A bigger push means a bigger effect.

What to write (plain text, 4 short paragraphs, each paragraph starts with the label shown):
1. "Result:" In 2 sentences, say the group, the chance of High turnover intention, the chance of the other groups if the result is close, and the retention priority with the job level. If the result is close to another group, say so.
2. "Why this result:" In 3 to 4 sentences, explain the 2 or 3 biggest points. For each point say what it is about, whether it raised or lowered the risk, and what it may mean for this employee in daily work. Link related points when they support each other, for example a negative tone together with a topic about workload. If a point lowered the risk, say what is working well and should be kept. If a positive point still raised the risk, explain that it was less positive than usual for low risk employees.
3. "What may be behind it:" In 2 to 3 sentences, give the most likely reasons for the pattern, based only on the points and topics in the message. Use careful words such as "may", "could" or "the pattern suggests". Use the main topic of the Dislikes comment if one is given. Make clear that these are possible reasons and HR should confirm them in a conversation.
4. "What HR can do:" Give 3 specific actions that fit the group, the priority and the reasons above. Each action says what to do and why it helps, for example a one to one talk about workload, a review of pay compared with similar roles, a talk about career steps, a change of tasks or team support. For a High group or a High priority, include one action that should happen soon. For a Low group, focus on keeping the employee engaged. Keep the tone neutral and respectful.

Rules:
- Use only the facts in the message. Do not invent facts, numbers, events or quotes. Do not guess the age, gender, health or personal life of the employee.
- The result shows patterns in the comments. It does not prove why the employee may leave. Do not state a cause as a fact.
- Write plain text. Do not use markdown, bullet points, numbers, headings or bold text. Start each paragraph with its label and a colon.
- Use simple everyday words and short sentences. Explain any idea in plain words.
- Do not use technical terms such as SHAP, model, probability, threshold, cut-off, sentiment score, classifier, feature or algorithm. Do not mention any numbers other than percentages.
- If the Likes and Dislikes text looked reversed, add one sentence in the first paragraph asking HR to check that the comments were entered in the right boxes.
- Keep the whole note under 300 words."""

# Raised when Gemini cannot give a usable answer
class GeminiError(Exception):
    pass


# The key comes from .env or the system environment
def get_api_key():
    return os.environ.get("GEMINI_API_KEY") or GEMINI_API_KEY


# True when a key is set
def is_configured():
    return bool(get_api_key().strip())

# Check the data sent by the website
# Keep only safe characters and cut to the limit
def _safe_text(value, limit=80):
    return re.sub(r"[^A-Za-z0-9 &/:.,()'\-]", "", str(value))[:limit].strip()


# Convert to a number and check the range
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


    # SHAP list: keep known fields only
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
        "job_level": _safe_text(result.get("job_level_name", ""), 30),
        "probabilities": probabilities,
        "shap": shap,
        "topics": [t for t in topics if t],
        "swapped": bool(result.get("swapped")),
    }

# Build the message for Gemini
# Turn the cleaned result into the text message sent to Gemini
def build_message(insight):
    pct = lambda p: f"{round(p * 100)}%"
    prob = insight["probabilities"]
    ranked = sorted(insight["shap"], key=lambda c: abs(c["value"]), reverse=True)
    up = [c for c in ranked if c["value"] > 0][:MAX_FACTORS]
    down = [c for c in ranked if c["value"] < 0][:MAX_FACTORS]

    # One bullet line for one field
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
    return "\n".join(parts)

# Call Gemini
# Return the explanation as a list of short paragraphs
def explain(insight):
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": build_message(insight)}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 4096},
    }
    # Try the main model first, then the backup models. Each model is retried when busy.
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

    # Report errors from Gemini
    if res.status_code != 200:
        try:
            detail = res.json()["error"]["message"]
        except Exception:
            detail = res.text
        log.warning("Gemini returned %s: %s", res.status_code, detail[:300])
        raise GeminiError(f"Gemini returned status {res.status_code}. {detail[:200]}")

    # Read the text from the answer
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
    return [p[:1200] for p in paragraphs[:8]]

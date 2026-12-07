#  Short labels for the SHAP chart and the natural language summary of one result.

SHORT_LABELS = {
    "Dislikes_sentiment": "Tone of Dislikes",
    "Likes_sentiment": "Tone of Likes",
    "Dislikes_word_count": "Length of Dislikes",
    "Dislikes_kw_compensation_ratio": "Pay words in Dislikes",
    "Dislikes_kw_culture_ratio": "Culture words in Dislikes",
    "Dislikes_kw_career_ratio": "Career words in Dislikes",
    "Dislikes_kw_management_ratio": "Management in Dislikes",
    "Likes_pron_ratio": "I/we words in Likes",
    "Dislikes_noun_ratio": "Wording of Dislikes",
    "Dislikes_pron_ratio": "I/we words in Dislikes",
    "Dislikes_topic_0_culture_and_management": "Culture & management",
    "Dislikes_topic_2_work_life_balance": "Work-life balance",
}

KEYWORD_PHRASES = {
    "Dislikes_kw_compensation_ratio": "pay and benefit words",
    "Dislikes_kw_culture_ratio": "culture and team words",
    "Dislikes_kw_career_ratio": "career growth words",
    "Dislikes_kw_management_ratio": "management words",
}

# Three actions for each group: (when, text). Used by the standard summary when the AI summary is not shown.
ACTIONS = {
    "Low": [
        ("next quarter", "The direct manager keeps the normal check-in so that this employee stays engaged."),
        ("next quarter", "The direct manager keeps what the employee likes about the work, as it is working well."),
        ("next quarter", "No special step is needed now. The manager or HR watches for a change in the next survey."),
    ],
    "Medium": [
        ("this month", "The direct manager has a short one to one talk to understand any early concerns."),
        ("this month", "The direct manager checks the main concern in the Dislikes comment and removes it if it is small."),
        ("next quarter", "The manager or HR follows up to see if the concern has gone down."),
    ],
    "High": [
        ("this week", "The direct manager or team lead has a one to one talk to listen to the concerns."),
        ("this month", "The manager, team lead or HR work on the main concern in the Dislikes comment, for example workload, pay or career steps."),
        ("next quarter", "The manager or HR follows up with the employee to check if the situation has improved."),
    ],
}


def short_label(feature, value):
    if feature == "Place":
        return f"Location: {value}"
    if feature == "Title":
        return f"Title: {value}"
    return SHORT_LABELS.get(feature, feature)


def _tone(v):
    if v <= -0.5:
        return "strongly negative"
    if v <= -0.15:
        return "negative"
    if v < 0.15:
        return "neutral"
    if v < 0.5:
        return "positive"
    return "strongly positive"


def _topic_name(feature):
    # "Dislikes_topic_0_culture_and_management" -> "culture and management"
    rest = feature.split("_topic_", 1)[1]
    return rest.split("_", 1)[1].replace("_", " ")


def phrase(feature, value):
    # Describe one feature and its input value in a few words.
    if feature == "Dislikes_sentiment":
        return f"a {_tone(value)} Dislikes comment"
    if feature == "Likes_sentiment":
        return f"a {_tone(value)} Likes comment"
    if feature == "Dislikes_word_count":
        return f"a Dislikes comment of {int(value)} words"
    if feature in KEYWORD_PHRASES:
        words = KEYWORD_PHRASES[feature]
        return f"{words} in the Dislikes comment" if value > 0 else f"no {words} in the Dislikes comment"
    if feature == "Likes_pron_ratio":
        return f"how often personal words such as I or we are used in the Likes comment ({value:.0%})"
    if feature == "Dislikes_noun_ratio":
        return f"the wording of the Dislikes comment ({value:.0%} of the words name things or places)"
    if feature == "Dislikes_pron_ratio":
        return f"how often personal words such as I or we are used in the Dislikes comment ({value:.0%})"
    if "_topic_" in feature:
        return f"a {value:.0%} link between the Dislikes comment and {_topic_name(feature)}"
    if feature == "Place":
        if value == "other":
            return "a less common work location"
        if value == "unknown":
            return "a work location that was not recognised"
        return f"the work location ({value})"
    if feature == "Title":
        if value == "other":
            return "a less common job title"
        if value == "unknown":
            return "a job title that was not recognised"
        return f"the job title ({value})"
    return feature


def build_summary(title, category, probabilities, threshold, contributions, main_topics, swapped, priority=None, level_text=None):
    #  Return the summary as labelled lines (same labels as the AI summary, without the reasons and questions).

    pct = lambda p: f"{round(p * 100)}%"
    who = f"This {title}" if title else "This employee"

    # Result
    result = f"{who} is placed in the {category} turnover intention group."
    if category == "High":
        result += f" The chance of High turnover intention is {pct(probabilities['High'])}, which is high enough for the High group."
    else:
        result += (
            f" The chance of High turnover intention is {pct(probabilities['High'])}, which is not high enough for the High group."
            f" The chance of Medium is {pct(probabilities['Medium'])} and the chance of Low is {pct(probabilities['Low'])}, so {category} is the closest group."
        )
    if priority:
        result += f" The retention priority is {priority}. It looks at the chance of High turnover intention and the job level ({level_text})."
    if swapped:
        result += " The Likes and Dislikes text looked reversed, so the two were switched before scoring. Please check that they were entered in the right boxes."
    lines = ["Result: " + result]

    # Why this result
    ranked = sorted(contributions, key=lambda c: abs(c["value"]), reverse=True)
    up = [c for c in ranked if c["value"] > 0][:3]
    down = [c for c in ranked if c["value"] < 0][:3]
    why = []
    if up:
        why.append("What raised the risk most: " + "; ".join(phrase(c["feature"], c["input"]) for c in up) + ".")
    else:
        why.append("Nothing raised the risk in a clear way.")
    if down:
        why.append("What lowered the risk most: " + "; ".join(phrase(c["feature"], c["input"]) for c in down) + ".")
    if main_topics.get("Dislikes"):
        why.append(f"The Dislikes comment is mainly about {main_topics['Dislikes'].lower()}.")
    if main_topics.get("Likes"):
        why.append(f"The Likes comment is mainly about {main_topics['Likes'].lower()}.")
    lines.append("Why this result: " + " ".join(why))

    # Suggested actions. A High priority moves the first action to this week
    lines.append("Suggested actions:")
    for i, (when, text) in enumerate(ACTIONS[category]):
        if i == 0 and priority == "High":
            when = "this week"
        elif i == 0 and priority == "Moderate" and when == "next quarter":
            when = "this month"
        lines.append(f"Action ({when}): {text}")
    return lines

# Short labels for the SHAP chart and the plain-English summary of one result.

# Field name -> label shown in the chart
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

# Wording for the keyword fields
KEYWORD_PHRASES = {
    "Dislikes_kw_compensation_ratio": "pay and benefit words",
    "Dislikes_kw_culture_ratio": "culture and team words",
    "Dislikes_kw_career_ratio": "career growth words",
    "Dislikes_kw_management_ratio": "management words",
}

# Suggested follow-up for each group
ADVICE = {
    "Low": "No action is needed now. Regular check-ins will keep this employee engaged.",
    "Medium": "A short conversation with this employee is a good idea to understand the concerns early.",
    "High": "A prompt follow-up by the manager or HR is recommended to discuss the concerns and possible support.",
}


# Chart label of a field (Place and Title also show the value)
def short_label(feature, value):
    if feature == "Place":
        return f"Location: {value}"
    if feature == "Title":
        return f"Title: {value}"
    return SHORT_LABELS.get(feature, feature)


# Turn a sentiment score (-1 to 1) into a word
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


# Describe one field and its value in a few words
def phrase(feature, value):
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


# Build the summary as a list of short sentences.
# contributions: list of {feature, input, value}, value = SHAP value for the High class.
# threshold is not used here.
def build_summary(title, category, probabilities, threshold, contributions, main_topics, swapped):
    pct = lambda p: f"{round(p * 100)}%"
    who = f"This {title}" if title else "This employee"
    lines = [f"{who} is placed in the {category} turnover intention group."]

    if category == "High":
        lines.append(f"The chance of High turnover intention is {pct(probabilities['High'])}, which is high enough to place this employee in the High group.")
    else:
        lines.append(
            f"The chance of High turnover intention is {pct(probabilities['High'])}, which is not high enough for the High group. "
            f"The chance of Medium is {pct(probabilities['Medium'])} and the chance of Low is {pct(probabilities['Low'])}, "
            f"so {category} is the closest group."
        )

    # Biggest raising and lowering fields (top 3 each)
    ranked = sorted(contributions, key=lambda c: abs(c["value"]), reverse=True)
    up = [c for c in ranked if c["value"] > 0][:3]
    down = [c for c in ranked if c["value"] < 0][:3]

    if up:
        lines.append("What raised the risk most: " + "; ".join(phrase(c["feature"], c["input"]) for c in up) + ".")
    else:
        lines.append("Nothing raised the risk in a clear way.")
    if down:
        lines.append("What lowered the risk most: " + "; ".join(phrase(c["feature"], c["input"]) for c in down) + ".")

    # Main topics
    if main_topics.get("Dislikes"):
        lines.append(f"The Dislikes comment is mainly about {main_topics['Dislikes'].lower()}.")
    if main_topics.get("Likes"):
        lines.append(f"The Likes comment is mainly about {main_topics['Likes'].lower()}.")

    if swapped:
        lines.append("The Likes and Dislikes text looked reversed, so the two were switched before scoring.")

    # Closing advice
    lines.append(ADVICE[category])
    return lines

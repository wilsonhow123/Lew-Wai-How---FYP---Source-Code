# Plain language description of every field in the chart.
# The website shows these under the chart, and the Gemini prompt uses the same texts.
from .summary import SHORT_LABELS

# What each field means
_HOW = {
    "Dislikes_sentiment": "How positive or negative the Dislikes comment sounds. It runs from -1 (very negative) to +1 (very positive).",
    "Likes_sentiment": "How positive or negative the Likes comment sounds. It runs from -1 (very negative) to +1 (very positive).",
    "Dislikes_word_count": "How many words the Dislikes comment has.",
    "Dislikes_kw_compensation_ratio": "How much of the Dislikes comment is about pay. Words such as salary, hike, increment, compensation, pay and benefit are counted.",
    "Dislikes_kw_culture_ratio": "How much of the Dislikes comment is about culture. Words such as culture, politics, team and environment are counted.",
    "Dislikes_kw_career_ratio": "How much of the Dislikes comment is about career growth. Words such as promotion, appraisal, growth, opportunity, skill and training are counted.",
    "Dislikes_kw_management_ratio": "How much of the Dislikes comment is about management. Words such as management, manager, HR and policy are counted.",
    "Likes_pron_ratio": "How often personal words such as I, we or they are used in the Likes comment.",
    "Dislikes_noun_ratio": "How much of the Dislikes comment names things, people or places instead of describing feelings or actions.",
    "Dislikes_pron_ratio": "How often personal words such as I, we or they are used in the Dislikes comment.",
    "Dislikes_topic_0_culture_and_management": "How closely the Dislikes comment is about culture and management. It runs from 0% to 100%. The topic was learned from many employee reviews.",
    "Dislikes_topic_2_work_life_balance": "How closely the Dislikes comment is about work-life balance. It runs from 0% to 100%. The topic was learned from many employee reviews.",
    "Place": "The place you entered. Spelling is corrected, and a place that is rare in the data is grouped as other.",
    "Title": "The job title you entered. Spelling is corrected, and a title that is rare in the data is grouped as other.",
}

# Short names for the chart
_LABELS = dict(SHORT_LABELS, Place="Location", Title="Job title")

# Final dict: field -> {label, how}
FIELD_INFO = {name: {"label": _LABELS[name], "how": how} for name, how in _HOW.items()}

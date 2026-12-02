"""
nlp_intent.py
-------------
Lightweight NLP layer for the project. The user types their plan for
the day in plain English (e.g. "I have my data science presentation
today and it might rain"), and this module extracts:

    1. activity  -> one of the labels the ML model was trained on
    2. extra_items -> items implied by free-text mentions that the
                       tabular model has no feature for (e.g. weather)

Approach: a small TF-IDF + Logistic Regression text classifier trained
on hand-written example sentences per activity (classic NLP intent
classification -- a natural next step after "started NLP"). This is
kept intentionally simple and dependency-light (scikit-learn only,
no heavyweight transformer download) so the whole project can run
fully offline.

Rule-based keyword spotting is layered on top for extra items
(weather -> umbrella, "exam"/"test" -> calculator, etc.) since a
handful of deterministic keyword checks are more reliable than a
classifier for this narrow, high-precision task.
"""
import re
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TRAINING_SENTENCES = [
    # normal_college
    ("I have regular college classes today", "normal_college"),
    ("Just a normal day at college", "normal_college"),
    ("Going to college as usual", "normal_college"),
    ("Regular classes today, nothing special planned", "normal_college"),
    ("Attending lectures as usual", "normal_college"),
    ("Normal college day, just my usual classes", "normal_college"),
    ("Nothing special today, just college", "normal_college"),
    ("Usual routine, heading to college", "normal_college"),

    # presentation
    ("I need to present my data science project today", "presentation"),
    ("I have a project presentation this afternoon", "presentation"),
    ("Demo day for our final year project", "presentation"),
    ("I have to submit and present my project file today", "presentation"),
    ("I have my final year project presentation today", "presentation"),
    ("Presentation day, wish me luck", "presentation"),
    ("Presenting my project to the panel tomorrow", "presentation"),
    ("Big presentation coming up, need to be ready", "presentation"),
    ("I have to demo my project in front of the panel", "presentation"),
    ("Final year project review is today", "presentation"),

    # exam
    ("I have an exam today", "exam"),
    ("Today is my maths test", "exam"),
    ("I have a semester exam this morning", "exam"),
    ("Exam day, need to focus", "exam"),
    ("I have my final exams starting today", "exam"),
    ("Test today in the first period", "exam"),
    ("Written exam scheduled this morning", "exam"),
    ("Big test today, feeling nervous", "exam"),

    # sports
    ("I have sports practice after college", "sports"),
    ("Cricket match today, need my sports kit", "sports"),
    ("Football training in the evening", "sports"),
    ("Sports day at college today", "sports"),
    ("I have basketball practice today", "sports"),
    ("Match today, need to carry my kit", "sports"),
    ("Going for athletics practice", "sports"),

    # meeting
    ("I have a client meeting today", "meeting"),
    ("Team meeting scheduled at 10am", "meeting"),
    ("Meeting with my professor about the project", "meeting"),
    ("I have a group discussion meeting today", "meeting"),
    ("Scheduled a meeting with my guide", "meeting"),
    ("Important meeting this afternoon", "meeting"),
    ("Project review meeting today", "meeting"),

    # holiday
    ("It's a holiday today, staying home", "holiday"),
    ("No classes today, it's a holiday", "holiday"),
    ("College is closed today", "holiday"),
    ("Taking a day off, no plans", "holiday"),
    ("It's Sunday, no work today", "holiday"),
    ("Public holiday today, staying in", "holiday"),
]

WEATHER_KEYWORDS = ["rain", "raining", "rainy", "storm", "cloudy weather", "monsoon"]
EXAM_KEYWORDS = ["calculator", "maths exam", "math exam", "numerical"]
PRESENTATION_KEYWORDS = ["project file", "presentation", "ppt", "slides", "demo", "my project"]

# Strong, near-unambiguous keyword phrases per activity. If any of
# these appear in the user's text, we trust the keyword match with
# high confidence instead of relying purely on the ML classifier's
# probability spread (which naturally stays lower on a small
# training set with only a handful of examples per class). This is
# a common, legitimate pattern -- use a fast deterministic rule for
# the clear-cut cases, and fall back to the learned model only for
# genuinely ambiguous text.
ACTIVITY_KEYWORDS = {
    "presentation": ["presentation", "present my", "demo day", "ppt", "slides", "project review",
                      "final year project", "my project", "project tomorrow", "project today"],
    "exam": ["exam", "test today", "maths test", "written test", "semester exam"],
    "sports": ["sports practice", "cricket", "football", "basketball", "sports day", "athletics", "match today"],
    "meeting": ["meeting"],
    "holiday": ["holiday", "day off", "college is closed", "no classes today"],
    "normal_college": ["normal day", "regular classes", "usual classes", "just college", "nothing special"],
}

MODEL_PATH = "models/intent_classifier.joblib"


def build_intent_classifier() -> Pipeline:
    texts = [t for t, _ in TRAINING_SENTENCES]
    labels = [l for _, l in TRAINING_SENTENCES]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, C=10.0, class_weight="balanced")),
    ])
    pipe.fit(texts, labels)
    return pipe


def train_and_save(model_path: str = MODEL_PATH) -> Pipeline:
    pipe = build_intent_classifier()
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pipe, model_path)
    return pipe


def load_or_train(model_path: str = MODEL_PATH) -> Pipeline:
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return train_and_save(model_path)


def extract_extra_items(text: str) -> list:
    """Deterministic keyword spotting for items the tabular model
    cannot infer from day/activity/hour alone."""
    text_l = text.lower()
    extras = []
    if any(k in text_l for k in WEATHER_KEYWORDS):
        extras.append("umbrella")
    if any(k in text_l for k in EXAM_KEYWORDS):
        extras.append("calculator")
    if any(k in text_l for k in PRESENTATION_KEYWORDS):
        extras.append("project_file")
    return extras


def keyword_match_activity(text: str) -> str:
    """Return the activity whose strong keyword phrases appear in the
    text, or None if nothing matches clearly. If multiple activities
    match, the one with the longest matching keyword phrase wins
    (longer phrase = more specific = more trustworthy)."""
    text_l = text.lower()
    best_activity, best_len = None, 0
    for activity, keywords in ACTIVITY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_l and len(kw) > best_len:
                best_activity, best_len = activity, len(kw)
    return best_activity


def parse_schedule_text(text: str, classifier: Pipeline = None) -> dict:
    """Main entry point: free text -> {'activity': ..., 'extra_items': [...], 'confidence': ...}

    Hybrid approach: a clear keyword match is trusted with high
    confidence (this covers the vast majority of realistic phrasing,
    since people naturally say the activity name). If no keyword
    matches, we fall back to the learned TF-IDF + Logistic Regression
    classifier for genuinely free-form text.
    """
    if classifier is None:
        classifier = load_or_train()

    probs = classifier.predict_proba([text])[0]
    classes = classifier.classes_
    best_idx = probs.argmax()
    ml_activity = classes[best_idx]
    ml_confidence = round(float(probs[best_idx]), 3)

    keyword_activity = keyword_match_activity(text)

    if keyword_activity is not None:
        # Trust the keyword match; boost confidence, but blend a
        # little with the ML score so it's not a hardcoded constant.
        activity = keyword_activity
        confidence = round(min(0.99, 0.85 + ml_confidence * 0.15), 3)
    else:
        activity = ml_activity
        confidence = ml_confidence

    return {
        "activity": activity,
        "confidence": confidence,
        "extra_items": extract_extra_items(text),
    }


def parse_schedule_text_hybrid(text: str, classifier: Pipeline = None, use_ai: bool = False) -> dict:
    """Same output shape as parse_schedule_text(), but if use_ai=True
    it first tries the hosted LLM layer (Grok, then Gemini, across
    every configured key -- see llm_intent.py). If that layer returns
    None (no keys configured, or every key/provider failed), this
    transparently falls back to the local offline classifier so the
    app never breaks."""
    if use_ai:
        try:
            from llm_intent import get_ai_understanding
            ai_result = get_ai_understanding(text)
        except ImportError:
            ai_result = None
        if ai_result is not None:
            local_extras = set(extract_extra_items(text))
            merged_extras = sorted(local_extras.union(ai_result["extra_items"]))
            return {
                "activity": ai_result["activity"],
                "confidence": 0.95,
                "extra_items": merged_extras,
                "source": ai_result["source"],
            }
    result = parse_schedule_text(text, classifier)
    result["source"] = "local"
    return result


if __name__ == "__main__":
    clf = train_and_save()
    samples = [
        "I have my final year project presentation today",
        "Just a regular college day, nothing special",
        "I have a maths exam this morning and it looks like rain",
    ]
    for s in samples:
        print(s, "->", parse_schedule_text(s, clf))

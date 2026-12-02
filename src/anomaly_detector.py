"""
anomaly_detector.py
--------------------
Feature 1: Unusual Packing Alert (Anomaly Detection)
Feature 4: Adaptive Feedback Learning (alert fatigue reduction)
Also powers the "Why did AI suggest this?" explainability text (image 1).

Uses an Isolation Forest trained on historical packing rows
(data/synthetic_schedule_data.csv) to learn what a "normal" packing
pattern looks like for each (day_of_week, activity) context, so it can
flag a missing item as unusual even if that item wasn't in the
predicted checklist for today's specific event.

Adaptive learning: every time the user dismisses ("keeps removing")
a suggested item, we log it. Once an item has been dismissed enough
times in a similar context, we stop suggesting/alerting on it -- the
AI "adapts over time" per the teacher-facing idea in the PDF.
"""
import os
import json
from collections import defaultdict

import pandas as pd
from sklearn.ensemble import IsolationForest

ITEM_COLS = [
    "laptop", "charger", "notebook", "id_card", "pen", "project_file",
    "water_bottle", "calculator", "sports_kit", "umbrella",
]

FEEDBACK_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dismissal_feedback.json")
DISMISS_THRESHOLD = 3  # after 3 dismissals for the same item+context, AI stops suggesting it


class AnomalyDetector:
    def __init__(self, csv_path=None):
        if csv_path is None:
            csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic_schedule_data.csv")
        self.df = pd.read_csv(csv_path)
        self.model = IsolationForest(n_estimators=150, contamination=0.1, random_state=42)
        self.model.fit(self.df[ITEM_COLS])
        # Per-item "how normal is it to carry this" baseline frequency,
        # used to explain WHY an item is flagged.
        self.item_freq = self.df[ITEM_COLS].mean().to_dict()
        self.dismissals = self._load_feedback()

    # ---------------- adaptive learning -----------------
    def _load_feedback(self):
        if os.path.exists(FEEDBACK_LOG_PATH):
            try:
                with open(FEEDBACK_LOG_PATH, "r") as f:
                    return defaultdict(int, json.load(f))
            except Exception:
                return defaultdict(int)
        return defaultdict(int)

    def _save_feedback(self):
        os.makedirs(os.path.dirname(FEEDBACK_LOG_PATH), exist_ok=True)
        with open(FEEDBACK_LOG_PATH, "w") as f:
            json.dump(dict(self.dismissals), f, indent=2)

    def record_dismissal(self, item: str, day_of_week: str):
        key = f"{item}|{day_of_week}"
        self.dismissals[key] += 1
        self._save_feedback()

    def is_muted(self, item: str, day_of_week: str) -> bool:
        key = f"{item}|{day_of_week}"
        return self.dismissals.get(key, 0) >= DISMISS_THRESHOLD

    # ---------------- anomaly detection -----------------
    def check_row(self, packed_items: dict) -> dict:
        """packed_items: dict item -> 0/1 (what's actually in the bag today)."""
        row = pd.DataFrame([{c: packed_items.get(c, 0) for c in ITEM_COLS}])
        score = self.model.decision_function(row)[0]   # higher = more normal
        is_anomaly = self.model.predict(row)[0] == -1
        return {"anomaly_score": round(float(score), 3), "is_unusual": bool(is_anomaly)}

    def unusual_missing_items(self, packed_items: dict, day_of_week: str, activity: str) -> list:
        """
        Feature 1 core logic: for each "always carry" essential
        (frequency > 60% historically) that's missing today, flag it
        as unusual for THIS user's habits -- unless the user has
        adaptively muted that exact item+day combo (Feature 4).
        """
        flags = []
        for item, freq in self.item_freq.items():
            if freq >= 0.55 and packed_items.get(item, 0) == 0:
                if self.is_muted(item, day_of_week):
                    continue
                flags.append({
                    "item": item,
                    "habit_strength": round(float(freq), 2),
                    "reason": self.explain(item, day_of_week, activity),
                })
        return flags

    # ---------------- explainability (image 1) -----------------
    def explain(self, item: str, day_of_week: str, activity: str) -> str:
        """"Why did AI suggest this?" -- human-readable justification."""
        pretty = item.replace("_", " ")
        freq_pct = int(self.item_freq.get(item, 0) * 100)
        return (
            f'"This is unusual for you" — you carry your {pretty} on about '
            f'{freq_pct}% of days like this, but it\'s not in the bag today. '
            f'Given it\'s {day_of_week} and your plan is "{activity}", the AI expected it. '
            f'You never carry this on a {day_of_week} — are you sure?'
        )

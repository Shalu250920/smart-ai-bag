"""
demo_cli.py
-----------
A terminal-only walkthrough of the exact "memorable demo" scenario
described in the project pitch:

    "You set your schedule to a project presentation. The AI knows
    you normally need laptop + charger + ID + project file. You pack
    everything except the project file. The AI detects the missing
    item and alerts you."

Useful for quickly showing the AI pipeline works without needing to
launch Streamlit.
"""
import sys
import os

import joblib
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from nlp_intent import parse_schedule_text, load_or_train  # noqa: E402
from bag_simulator import BagState  # noqa: E402
from location_tracker import Point, bag_disconnected, leaving_without_bag  # noqa: E402
from notification import NotificationCenter  # noqa: E402

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "item_predictor.joblib")


def main():
    print("=== AI Smart Bag — CLI Demo ===\n")

    bundle = joblib.load(MODEL_PATH)
    pipeline, items = bundle["pipeline"], bundle["items"]
    nlp_clf = load_or_train()

    schedule_text = "I have my final year project presentation today."
    day, hour = "Thu", 8
    print(f"User's plan: \"{schedule_text}\"  (day={day}, leaving hour={hour})\n")

    nlp_result = parse_schedule_text(schedule_text, nlp_clf)
    print(f"[NLP] Detected activity: {nlp_result['activity']} "
          f"(confidence {nlp_result['confidence']*100:.1f}%)")

    pred_input = pd.DataFrame([{"day_of_week": day, "activity": nlp_result["activity"], "hour": hour}])
    pred = pipeline.predict(pred_input)[0]
    required = sorted(set([i for i, f in zip(items, pred) if f == 1]) | set(nlp_result["extra_items"]))
    print(f"[ML]  Predicted required items: {required}\n")

    bag = BagState(battery_percent=72)
    packed = {item: True for item in required}
    packed["project_file"] = False  # simulate forgetting it, as in the pitch demo
    bag.bulk_set(packed)

    notif = NotificationCenter()
    missing = bag.missing_items(required)
    notif.missing_items_alert(missing)
    notif.battery_alert(bag.battery_percent, phone_battery=18)

    phone, bag_pos = Point(0, 0), Point(0, 0)
    if leaving_without_bag(phone, bag_pos):
        notif.forgot_bag_alert()
    elif bag_disconnected(phone, bag_pos):
        notif.anti_loss_alert()

    print("[ALERTS]")
    if not notif.alerts:
        print(" - none, everything looks good!")
    for severity, message in notif.as_list():
        print(f" - ({severity}) {message}")


if __name__ == "__main__":
    main()

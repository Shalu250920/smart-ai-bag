"""
generate_data.py
-----------------
Creates a synthetic dataset that simulates a student's real-world
bag-packing habits. Since this project is 100% software-simulated
(no physical RFID/camera hardware), this script stands in for the
"weeks of sensor logs" that a real deployed bag would collect.

Each row = one day/occasion. Columns:
    day_of_week   : Mon..Sun
    activity      : normal_college / presentation / exam / sports / meeting / holiday
    hour          : hour the person usually leaves home (0-23)
    <item columns>: 1 if the item was required/carried that day, else 0

The item-presence columns are what the ML model in train_model.py
learns to predict from (day_of_week, activity, hour).
"""
import random
import pandas as pd

random.seed(42)

ITEMS = [
    "laptop", "charger", "notebook", "id_card", "pen",
    "project_file", "water_bottle", "calculator", "sports_kit", "umbrella"
]

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Ground-truth "habit rules" used ONLY to generate believable synthetic
# data. The ML model never sees these rules directly -- it has to learn
# the underlying pattern purely from examples, the same way it would
# from real sensor logs.
ACTIVITY_BASE_ITEMS = {
    "normal_college": ["laptop", "charger", "notebook", "id_card", "pen", "water_bottle"],
    "presentation":   ["laptop", "charger", "notebook", "id_card", "pen", "project_file", "water_bottle"],
    "exam":           ["id_card", "pen", "calculator", "water_bottle"],
    "sports":         ["id_card", "sports_kit", "water_bottle"],
    "meeting":        ["laptop", "charger", "id_card", "pen", "notebook"],
    "holiday":        [],
}

ACTIVITY_BY_DAY = {
    "Mon": ["normal_college", "meeting"],
    "Tue": ["normal_college", "exam"],
    "Wed": ["normal_college", "sports"],
    "Thu": ["normal_college", "presentation"],
    "Fri": ["presentation", "normal_college", "meeting"],
    "Sat": ["sports", "holiday"],
    "Sun": ["holiday"],
}


def sample_hour(activity: str) -> int:
    if activity == "holiday":
        return random.choice(range(8, 20))
    return random.choice([7, 8, 9]) if random.random() < 0.8 else random.choice(range(6, 12))


def generate_row():
    day = random.choice(DAYS)
    activity = random.choice(ACTIVITY_BY_DAY[day])
    hour = sample_hour(activity)

    base_items = set(ACTIVITY_BASE_ITEMS[activity])

    # simulate small human variability: sometimes people bring an
    # umbrella (weather-dependent) or forget a "should carry" item,
    # or bring something extra. This noise is exactly why the task
    # is a genuine ML problem instead of a fixed lookup table.
    if random.random() < 0.25:
        base_items.add("umbrella")
    if activity != "holiday" and random.random() < 0.08:
        # occasionally the person forgets a normally required item
        # (this is signal for the "anomaly"/model-confidence story,
        # not something the model should be trained to predict as
        # required -- it stays present with reduced probability)
        drop_candidates = list(base_items)
        if drop_candidates:
            base_items.discard(random.choice(drop_candidates))

    row = {"day_of_week": day, "activity": activity, "hour": hour}
    for item in ITEMS:
        row[item] = 1 if item in base_items else 0
    return row


def main(n_rows: int = 1200, out_path: str = "data/synthetic_schedule_data.csv"):
    rows = [generate_row() for _ in range(n_rows)]
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()

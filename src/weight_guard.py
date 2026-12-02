"""
weight_guard.py
----------------
Feature 3: Smart Weight & Posture Guard.
Sums simulated item weights and compares to a safe-load threshold
(10-15% of the user's body weight, per pediatric/back-health
guidance), suggesting optional items to remove if overloaded.
"""
ITEM_WEIGHTS_KG = {
    "laptop": 1.8, "charger": 0.3, "notebook": 0.4, "id_card": 0.02,
    "pen": 0.02, "project_file": 0.5, "water_bottle": 0.6,
    "calculator": 0.15, "sports_kit": 1.5, "umbrella": 0.35,
}

# Items considered "optional / removable" when overloaded, ranked by
# how safely they can be dropped first.
OPTIONAL_PRIORITY = ["umbrella", "sports_kit", "water_bottle", "notebook", "calculator"]

SAFE_LOAD_FRACTION = 0.12  # 12% of body weight, middle of the 10-15% guidance


def bag_weight_kg(packed_items: dict) -> float:
    return round(sum(ITEM_WEIGHTS_KG.get(i, 0.3) for i, present in packed_items.items() if present), 2)


def check_weight(packed_items: dict, body_weight_kg: float) -> dict:
    total = bag_weight_kg(packed_items)
    safe_limit = round(body_weight_kg * SAFE_LOAD_FRACTION, 2)
    overloaded = total > safe_limit

    suggestions = []
    if overloaded:
        for item in OPTIONAL_PRIORITY:
            if packed_items.get(item):
                suggestions.append(item)
        # if nothing "optional" is present, suggest the heaviest item
        if not suggestions:
            present = [(i, ITEM_WEIGHTS_KG.get(i, 0.3)) for i, p in packed_items.items() if p]
            if present:
                suggestions.append(max(present, key=lambda t: t[1])[0])

    return {
        "total_weight_kg": total,
        "safe_limit_kg": safe_limit,
        "overloaded": overloaded,
        "suggest_remove": suggestions[:2],
    }

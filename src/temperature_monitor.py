"""
temperature_monitor.py
-----------------------
Simulates a temperature sensor patch inside a bag compartment for
temperature-sensitive items (food, medicines, etc.).

In a real hardware version, a small sensor (e.g. DS18B20 / DHT22)
placed inside an insulated pocket would report the live temperature.
Here, the user provides the "current temperature" through a slider
to simulate that sensor reading, and this module checks whether it
is within the safe range required for that item.

This is deliberately rule-based (not ML) since safe temperature
ranges are known facts, not something that needs to be learned from
data -- a simple threshold check is more reliable and explainable
than a model here.
"""
from dataclasses import dataclass


@dataclass
class TempRange:
    label: str        # human-readable item name
    min_c: float       # minimum safe temperature (Celsius)
    max_c: float       # maximum safe temperature (Celsius)
    note: str          # short explanation shown to the user


# Safe temperature ranges for common items someone might carry.
# These are illustrative/simulated ranges for demo purposes.
ITEM_TEMP_RANGES = {
    "ice_cream":  TempRange("Ice Cream",        -25.0, -12.0, "Must stay frozen; melts and spoils quickly above -12C."),
    "rice_cooked": TempRange("Cooked Rice",        0.0,   5.0, "Cooked rice should be kept cold to avoid bacterial growth."),
    "medicine_cold": TempRange("Medicine (cold-chain)", 2.0,   8.0, "Many medicines/vaccines require refrigerated storage (2-8C)."),
    "medicine_room": TempRange("Medicine (room temp)", 15.0,  25.0, "Some medicines degrade if exposed to heat or direct sun."),
    "milk":       TempRange("Milk / Dairy",        0.0,   5.0, "Dairy spoils quickly outside refrigeration range."),
    "chocolate":  TempRange("Chocolate",           12.0,  20.0, "Chocolate melts above ~20C and can bloom below freezing."),
}


def check_temperature(item_key: str, current_temp_c: float) -> dict:
    """
    Compare the simulated current temperature reading against the
    safe range for the given item.

    Returns a dict describing the status so app.py can render an
    alert consistently with the rest of the notification system.
    """
    if item_key not in ITEM_TEMP_RANGES:
        raise ValueError(f"Unknown item_key: {item_key}")

    rng = ITEM_TEMP_RANGES[item_key]
    in_range = rng.min_c <= current_temp_c <= rng.max_c

    if in_range:
        status = "ok"
        message = f"{rng.label} temperature is within the safe range ({rng.min_c}C to {rng.max_c}C)."
    else:
        status = "alert"
        direction = "above" if current_temp_c > rng.max_c else "below"
        message = (
            f"Warning: {rng.label} temperature ({current_temp_c}C) is {direction} the "
            f"required range ({rng.min_c}C to {rng.max_c}C). {rng.note}"
        )

    return {
        "item": rng.label,
        "current_temp": current_temp_c,
        "safe_min": rng.min_c,
        "safe_max": rng.max_c,
        "status": status,
        "message": message,
    }


if __name__ == "__main__":
    # quick manual test
    print(check_temperature("ice_cream", -5))
    print(check_temperature("ice_cream", -18))
    print(check_temperature("medicine_cold", 12))

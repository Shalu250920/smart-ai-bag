"""
weather_service.py
--------------------
Feature 7: Live Weather-Smart Packing.
Queries Open-Meteo (no API key needed) for the user's location and
turns the forecast into packing recommendations. Falls back to a
manual simulation slider if there's no internet (important for
offline classroom demos).
"""
import requests

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODE_LABELS = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Snow", 75: "Heavy snow",
    80: "Rain showers", 81: "Rain showers", 82: "Violent rain showers",
    95: "Thunderstorm",
}

RAIN_CODES = {51, 53, 55, 61, 63, 65, 80, 81, 82, 95}
COLD_THRESHOLD_C = 15
HOT_THRESHOLD_C = 33


def fetch_weather(lat: float, lon: float) -> dict:
    """Returns a normalized weather dict. Raises on network failure so
    the caller can fall back to manual simulation."""
    resp = requests.get(
        OPEN_METEO_URL,
        params={"latitude": lat, "longitude": lon, "current_weather": "true"},
        timeout=8,
    )
    resp.raise_for_status()
    data = resp.json()["current_weather"]
    code = data["weathercode"]
    return {
        "temperature_c": data["temperature"],
        "condition": WEATHER_CODE_LABELS.get(code, "Unknown"),
        "code": code,
        "is_rainy": code in RAIN_CODES,
    }


def simulate_weather(condition: str, temperature_c: float) -> dict:
    """Manual/offline fallback used by the Streamlit UI slider."""
    is_rainy = condition.lower() in ("rain", "drizzle", "thunderstorm", "showers")
    return {"temperature_c": temperature_c, "condition": condition, "code": None, "is_rainy": is_rainy}


def weather_recommendations(weather: dict) -> list:
    tips = []
    if weather["is_rainy"]:
        tips.append("Rain expected — pack your umbrella/raincoat.")
    if weather["temperature_c"] <= COLD_THRESHOLD_C:
        tips.append(f"Cold today ({weather['temperature_c']}°C) — consider a jacket.")
    if weather["temperature_c"] >= HOT_THRESHOLD_C:
        tips.append(f"Hot today ({weather['temperature_c']}°C) — pack extra water.")
    if not tips:
        tips.append(f"{weather['condition']}, {weather['temperature_c']}°C — no special gear needed.")
    return tips

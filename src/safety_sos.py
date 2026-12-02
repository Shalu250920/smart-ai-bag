"""
safety_sos.py
--------------
Feature 10: Safety SOS / Fall Detector.
Monitors a simulated accelerometer stream for a sudden impact spike
followed by prolonged immobility -- the classic fall-detection
pattern -- and dispatches a simulated SOS alert.
"""
IMPACT_THRESHOLD_G = 2.5       # sudden spike in G-force = impact
IMMOBILITY_WINDOW_S = 10       # seconds of near-zero movement after impact
IMMOBILITY_THRESHOLD_G = 0.15  # "not moving" cutoff


def detect_fall(accel_stream: list) -> dict:
    """
    accel_stream: list of (timestamp_s, g_force) samples, e.g.
    [(0, 1.0), (1, 1.0), (2, 3.2), (3, 0.05), (4, 0.05), ...]
    Returns whether a fall pattern was detected and at what time.
    """
    impact_idx = None
    for i, (t, g) in enumerate(accel_stream):
        if g >= IMPACT_THRESHOLD_G:
            impact_idx = i
            break

    if impact_idx is None:
        return {"fall_detected": False, "impact_time": None, "sos_sent": False}

    impact_time = accel_stream[impact_idx][0]
    after = [(t, g) for t, g in accel_stream[impact_idx + 1:] if t - impact_time <= IMMOBILITY_WINDOW_S]

    if not after:
        return {"fall_detected": False, "impact_time": impact_time, "sos_sent": False}

    still = all(g <= IMMOBILITY_THRESHOLD_G for _, g in after)
    return {
        "fall_detected": still,
        "impact_time": impact_time,
        "sos_sent": still,
    }


def sos_message(location: str = "last known location") -> str:
    return f"🚨 SOS: Possible fall detected. Emergency contacts notified with {location}. (Simulated alert)"

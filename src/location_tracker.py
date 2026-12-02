"""
location_tracker.py
--------------------
Simulates the GPS/Bluetooth side of the project ("anti-loss" and
"you forgot your bag" detection) purely in software. Real coordinates
are replaced by simple 2D (x, y) points on an imaginary campus/home
map, and Bluetooth range is simulated as a maximum allowed distance
between phone and bag.

Two checks are implemented, mirroring the original idea:
    1. bag_disconnected(): phone and bag have drifted further apart
       than the configured Bluetooth range -> "anti-loss" alert.
    2. leaving_without_bag(): phone location matches a "leaving home"
       zone while the bag's location still matches "home" -> the
       context-aware "you forgot your bag" alert.
"""
import math
from dataclasses import dataclass

BLUETOOTH_RANGE_METERS = 30
HOME_ZONE_RADIUS = 15
HOME_COORDS = (0.0, 0.0)


@dataclass
class Point:
    x: float
    y: float


def distance(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def bag_disconnected(phone: Point, bag: Point, range_m: float = BLUETOOTH_RANGE_METERS) -> bool:
    return distance(phone, bag) > range_m


def is_at_home(point: Point, radius: float = HOME_ZONE_RADIUS) -> bool:
    return distance(point, Point(*HOME_COORDS)) <= radius


def leaving_without_bag(phone: Point, bag: Point) -> bool:
    """True when the phone has left the home zone but the bag has not."""
    return (not is_at_home(phone)) and is_at_home(bag)


def suspicious_movement(bag_prev: Point, bag_now: Point, phone: Point,
                          move_threshold: float = 5.0) -> bool:
    """Simulated anti-theft check: bag moved noticeably while phone
    stayed far away / disconnected (IMU-style movement simulated as a
    position delta)."""
    moved = distance(bag_prev, bag_now) > move_threshold
    disconnected = bag_disconnected(phone, bag_now)
    return moved and disconnected

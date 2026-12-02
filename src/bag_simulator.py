"""
bag_simulator.py
-----------------
Since there is no physical hardware, this module simulates what an
RFID/NFC-tagged bag would report to the app: a simple dict of
item -> present (True/False). In a real deployment this dict would
be populated by tag-reader firmware over Bluetooth/MQTT; here the
user (or a demo script) sets it directly, which is enough to exercise
every downstream AI/notification component identically.
"""
from dataclasses import dataclass, field


@dataclass
class BagState:
    battery_percent: int = 80
    items_present: dict = field(default_factory=dict)

    def set_item(self, item: str, present: bool):
        self.items_present[item] = present

    def bulk_set(self, items: dict):
        self.items_present.update(items)

    def is_present(self, item: str) -> bool:
        return bool(self.items_present.get(item, False))

    def missing_items(self, required_items: list) -> list:
        return [i for i in required_items if not self.is_present(i)]

    def battery_status(self) -> str:
        if self.battery_percent < 20:
            return "critical"
        if self.battery_percent < 45:
            return "low"
        return "ok"

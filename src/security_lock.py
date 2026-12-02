"""
security_lock.py
------------------
Image idea 1: "Security - Lock the bag (your fingerprint idea)".
 - Fingerprint lock: the app just checks "is this fingerprint ID allowed?" -> yes/no.
 - 3 wrong fingerprints -> lockdown + alert ("someone tried to break in").
 - Smart theft check: if the bag is opened while the phone is far away
   (reusing location_tracker's distance check), flag it as suspicious.
 - Backup 4-digit PIN in case the fingerprint sensor fails.

This is intentionally simple / rule-based (matches how a student would
describe it: "the software just checks yes or no") but wired into the
same distance logic used by the anti-theft / anti-loss features so
the whole security story is consistent.
"""
import os
import sys
from dataclasses import dataclass, field

sys.path.append(os.path.dirname(__file__))
from location_tracker import Point, bag_disconnected  # noqa: E402

MAX_WRONG_ATTEMPTS = 3


@dataclass
class SecurityLock:
    allowed_fingerprint_ids: set = field(default_factory=lambda: {"OWNER", "PARENT"})
    backup_pin: str = "1234"
    wrong_attempts: int = 0
    locked_down: bool = False

    def try_fingerprint(self, fingerprint_id: str) -> dict:
        if self.locked_down:
            return {"unlocked": False, "message": "🔒 Bag is in LOCKDOWN. Use backup PIN or wait for reset."}

        allowed = fingerprint_id in self.allowed_fingerprint_ids
        if allowed:
            self.wrong_attempts = 0
            return {"unlocked": True, "message": f"✅ Fingerprint recognized ({fingerprint_id}). Bag unlocked."}

        self.wrong_attempts += 1
        if self.wrong_attempts >= MAX_WRONG_ATTEMPTS:
            self.locked_down = True
            return {
                "unlocked": False,
                "message": "🚨 3 failed attempts — LOCKDOWN activated! Alert sent: \"someone tried to break in.\"",
            }
        remaining = MAX_WRONG_ATTEMPTS - self.wrong_attempts
        return {"unlocked": False, "message": f"❌ Fingerprint not recognized. {remaining} attempt(s) left before lockdown."}

    def try_backup_pin(self, pin: str) -> dict:
        if pin == self.backup_pin:
            self.wrong_attempts = 0
            self.locked_down = False
            return {"unlocked": True, "message": "✅ Backup PIN correct. Bag unlocked, lockdown cleared."}
        return {"unlocked": False, "message": "❌ Incorrect PIN."}

    def reset(self):
        self.wrong_attempts = 0
        self.locked_down = False

    @staticmethod
    def theft_check(phone_point: Point, bag_point: Point, bag_opened: bool) -> dict:
        """"Smart theft check": if the bag is opened while the phone is
        far away, it's suspicious -- reuses the same distance logic as
        the anti-loss Bluetooth-range check."""
        if not bag_opened:
            return {"suspicious": False, "message": ""}
        far = bag_disconnected(phone_point, bag_point)
        if far:
            return {"suspicious": True, "message": "⚠️ This looks suspicious — the bag was opened while your phone is far away."}
        return {"suspicious": False, "message": "Bag opened nearby — looks normal."}

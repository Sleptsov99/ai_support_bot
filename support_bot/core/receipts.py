"""Receipts already seen: the same transaction sent in another chat (an old or someone else's receipt).

Only a hash of the transaction id (or of method + amount + date and time + last 4 digits of the sender, if the
receipt shows no id) is kept, never the receipt itself. In memory by default; with REDIS_URL the keys survive
restarts (support_bot/storage.py RedisReceipts). TTL RECEIPT_TTL_DAYS (default 60).
"""
from __future__ import annotations

import hashlib
import os
import re
import time

_SALT = b"avabot-receipt-v1"


def receipt_key(txn: str | None, fields: dict | None = None) -> str | None:
    """A stable key of one payment: the full transaction id if the reader saw it, else method + amount + date and
    time + sender's last 4 digits (all four are needed: two receipts of 1000 EGP on the same day are different)."""
    if txn:
        norm = re.sub(r"[^0-9A-Z]", "", txn.upper())
        if len(norm) >= 5:
            return hashlib.sha256(_SALT + b"t:" + norm.encode()).hexdigest()[:32]
    f = fields or {}
    amount = re.sub(r"\D", "", str(f.get("amount") or ""))
    when = str(f.get("datetime") or "")
    if amount and re.search(r"\d{1,2}:\d{2}", when) and f.get("sender_last4") and f.get("method"):
        when = re.sub(r"\s+", " ", when)
        raw = f"{f['method']}|{amount}|{when}|{f['sender_last4']}".lower()
        return hashlib.sha256(_SALT + b"f:" + raw.encode()).hexdigest()[:32]
    return None


class InMemoryReceipts:
    def __init__(self, ttl_seconds: float | None = None, clock=time.time):
        self.ttl = ttl_seconds or float(os.environ.get("RECEIPT_TTL_DAYS", "60")) * 86400
        self.clock = clock
        self.items: dict[str, tuple[str, float]] = {}

    async def check(self, key: str, chat_id: str) -> dict | None:
        """{"chat_id", "first_seen"} if this payment was already sent in ANOTHER chat; remembers it otherwise."""
        now = self.clock()
        if len(self.items) > 200000:  # memory guard: drop the expired ones
            self.items = {k: v for k, v in self.items.items() if now - v[1] < self.ttl}
        prev = self.items.get(key)
        if prev is not None and now - prev[1] < self.ttl:
            return None if prev[0] == chat_id else {"chat_id": prev[0], "first_seen": prev[1]}
        self.items[key] = (chat_id, now)
        return None

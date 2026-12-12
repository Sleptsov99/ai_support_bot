"""Redis: dialogues, the escalation budget and the privacy vault survive restarts and updates.

REDIS_URL (e.g. redis://redis:6379/0) switches it on; without it everything stays in memory (tests, local demo).

* dialogues: one key per chat (pickle of the Dialogue dataclass), TTL DIALOGUE_TTL_HOURS (default 72);
* escalation budget (ТЗ 14.6): the events of the sliding window as a list per category;
* privacy vault: token -> original of masked data, TTL PRIVACY_VAULT_TTL_HOURS (default 48), and the HMAC secret,
  so the same card gets the same token after a restart. Redis runs inside the Docker network without a published
  port: the data stays on this server.

Connections (load test 12.12): redis-py 7+ limits a pool to 100 connections and fails at once with "Too many
connections" when they are all busy; 100+ chats opened in the same second got HTTP 500. The pool here waits for a
free connection instead (REDIS_WAIT_SECONDS, default 10) and holds up to REDIS_MAX_CONNECTIONS (default 200).
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import pickle
from typing import Any

from .core.budget import InMemoryBudget
from .core.state import Dialogue

log = logging.getLogger(__name__)

PREFIX = os.environ.get("REDIS_PREFIX", "avabot")


def redis_client(url: str | None = None):
    url = url or os.environ.get("REDIS_URL", "").strip()
    if not url:
        return None
    import redis.asyncio as redis

    pool = redis.BlockingConnectionPool.from_url(
        url, max_connections=int(os.environ.get("REDIS_MAX_CONNECTIONS", "200")),
        timeout=float(os.environ.get("REDIS_WAIT_SECONDS", "10")))
    return redis.Redis(connection_pool=pool)


def _fill_defaults(obj: Any, seen: set[int] | None = None) -> Any:
    """A dialogue saved by an older version lacks the new fields: add their defaults (recursively)."""
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return obj
    seen.add(id(obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if not hasattr(obj, f.name):
                if f.default is not dataclasses.MISSING:
                    object.__setattr__(obj, f.name, f.default)
                elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
                    object.__setattr__(obj, f.name, f.default_factory())  # type: ignore[misc]
            _fill_defaults(getattr(obj, f.name, None), seen)
    elif isinstance(obj, dict):
        for v in obj.values():
            _fill_defaults(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _fill_defaults(v, seen)
    return obj


class RedisStore:
    def __init__(self, redis, ttl_seconds: float | None = None):
        self.r = redis
        self.ttl = int(ttl_seconds or float(os.environ.get("DIALOGUE_TTL_HOURS", "72")) * 3600)

    def _key(self, chat_id: str) -> str:
        return f"{PREFIX}:dlg:{chat_id}"

    async def get(self, chat_id: str) -> Dialogue | None:
        raw = await self.r.get(self._key(chat_id))
        if raw is None:
            return None
        try:
            return _fill_defaults(pickle.loads(raw))
        except Exception as exc:  # noqa: BLE001 - an unreadable old record: start the dialogue again
            log.warning("cannot read dialogue %s from redis: %s", chat_id, exc)
            return None

    async def save(self, d: Dialogue) -> None:
        await self.r.set(self._key(d.chat_id), pickle.dumps(d), ex=self.ttl)

    async def delete(self, chat_id: str) -> None:
        await self.r.delete(self._key(chat_id))


@dataclasses.dataclass
class RedisBudget(InMemoryBudget):
    """The in-memory budget, mirrored to Redis and loaded back at start (one instance)."""
    redis: Any = None
    _tasks: set = dataclasses.field(default_factory=set)

    def _key(self, category: str) -> str:
        return f"{PREFIX}:budget:{category}"

    def record(self, category: str, escalated: bool) -> None:
        super().record(category, escalated)
        if self.redis is None:
            return
        ts = self.clock()  # type: ignore[operator]
        task = asyncio.ensure_future(self._push(category, ts, escalated))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _push(self, category: str, ts: float, escalated: bool) -> None:
        try:
            key = self._key(category)
            await self.redis.rpush(key, json.dumps([ts, escalated]))
            await self.redis.ltrim(key, -20000, -1)
            await self.redis.expire(key, int(self.window_seconds) + 3600)
        except Exception as exc:  # noqa: BLE001
            log.warning("cannot save the escalation budget: %s", exc)

    async def load(self) -> None:
        cutoff = self.clock() - self.window_seconds  # type: ignore[operator]
        async for key in self.redis.scan_iter(match=f"{PREFIX}:budget:*"):
            key = key.decode() if isinstance(key, bytes) else key
            category = key.rsplit(":", 1)[-1]
            q = self._events.setdefault(category, __import__("collections").deque())
            q.clear()
            for raw in await self.redis.lrange(key, 0, -1):
                ts, escalated = json.loads(raw)
                if ts >= cutoff:
                    q.append((ts, bool(escalated)))


class RedisVault:
    """Persists the privacy vault (token -> original) and the HMAC secret of the Redactor."""

    def __init__(self, redis, redactor, ttl_seconds: float | None = None):
        self.r = redis
        self.redactor = redactor
        self.ttl = int(ttl_seconds or float(os.environ.get("PRIVACY_VAULT_TTL_HOURS", "48")) * 3600)
        self._tasks: set = set()

    async def load(self) -> None:
        key = f"{PREFIX}:privacy:secret"
        secret = os.environ.get("PRIVACY_SECRET", "").encode() or None
        if secret is None:
            await self.r.set(key, os.urandom(32).hex(), nx=True)
            secret = bytes.fromhex((await self.r.get(key)).decode())
        self.redactor.set_secret(secret)
        n = 0
        async for k in self.r.scan_iter(match=f"{PREFIX}:vault:*"):
            v = await self.r.get(k)
            if v is not None:
                k = k.decode() if isinstance(k, bytes) else k
                self.redactor.preload(k[len(f"{PREFIX}:vault:"):], v.decode())
                n += 1
        self.redactor.on_new = self._save
        log.info("privacy vault: %d masked values restored from redis", n)

    def _save(self, token: str, value: str) -> None:
        task = asyncio.ensure_future(self.r.set(f"{PREFIX}:vault:{token}", value, ex=self.ttl))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


class RedisReceipts:
    """Receipts already seen (support_bot/core/receipts.py) in Redis: only hashes, TTL RECEIPT_TTL_DAYS."""

    def __init__(self, redis, ttl_seconds: float | None = None):
        self.r = redis
        self.ttl = int(ttl_seconds or float(os.environ.get("RECEIPT_TTL_DAYS", "60")) * 86400)

    async def check(self, key: str, chat_id: str) -> dict | None:
        import time

        k = f"{PREFIX}:receipt:{key}"
        value = json.dumps({"chat_id": chat_id, "first_seen": time.time()})
        if await self.r.set(k, value, ex=self.ttl, nx=True):
            return None
        raw = await self.r.get(k)
        prev = json.loads(raw) if raw else None
        return None if not prev or prev.get("chat_id") == chat_id else prev

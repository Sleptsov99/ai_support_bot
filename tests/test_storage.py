"""Redis: a dialogue, the escalation budget and the privacy vault survive a restart of the bot."""
from __future__ import annotations

import asyncio
import pickle

import fakeredis.aioredis

from support_bot.core.state import Dialogue, PaymentCase
from support_bot.privacy import Redactor
from support_bot.storage import RedisBudget, RedisStore, RedisVault

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat


def _redis():
    return fakeredis.aioredis.FakeRedis()


async def test_dialogue_survives_a_restart():
    r = _redis()
    h1 = Harness()
    h1.engine.store = RedisStore(r)
    await h1.send(set_chat(), msg("deposit not arrived"), msg("3 days already"), msg("Vodafone Cash"))

    h2 = Harness()  # a new process: new engine, same redis
    h2.engine.store = RedisStore(r)
    d = await h2.engine.store.get("chat1")
    assert d.payment.over_threshold and d.payment.details["method"] == "Vodafone Cash" and d.persona
    await h2.send(msg("1000, yesterday at 8:40"))
    assert (await h2.engine.store.get("chat1")).payment.details["paid_at"] == "yesterday at 8:40"


async def test_old_record_without_new_fields_gets_defaults():
    r = _redis()
    d = Dialogue(chat_id="c1")
    d.payment = PaymentCase(kind="deposit")
    del d.payment.__dict__["receipt_asks"], d.__dict__["unknown_prompts"]  # as saved by an older version
    await r.set("avabot:dlg:c1", pickle.dumps(d))
    back = await RedisStore(r).get("c1")
    assert back.payment.receipt_asks == 0 and back.unknown_prompts == 0


async def test_unreadable_record_starts_over():
    r = _redis()
    await r.set("avabot:dlg:c1", b"garbage")
    assert await RedisStore(r).get("c1") is None


async def test_budget_is_loaded_back():
    r = _redis()
    b1 = RedisBudget(redis=r, min_conversations=2)
    b1.record("bonuses", True)
    b1.record("bonuses", True)
    await asyncio.sleep(0.05)
    b2 = RedisBudget(redis=r, min_conversations=2)
    await b2.load()
    assert b2.share("bonuses") == 1.0 and b2.over_target("bonuses")


async def test_privacy_vault_and_secret_survive_a_restart():
    r = _redis()
    red1 = Redactor()
    await RedisVault(r, red1).load()
    token = red1.redact("01001982785")
    await asyncio.sleep(0.05)

    red2 = Redactor()
    await RedisVault(r, red2).load()
    assert red2.redact("01001982785") == token  # same secret -> same token
    assert red2.restore(f"wallet {token}") == "wallet 01001982785"


async def test_engine_warm_up_runs_once_and_survives_errors():
    h = Harness()
    calls = []

    async def ok():
        calls.append("ok")

    async def broken():
        raise ConnectionError("redis down")
    h.engine.warmups += [broken, ok]
    await h.send(set_chat(), msg("hello"), msg("bonus problem"))
    assert calls == ["ok"] and h.consultant.types().count("BotReplyMessage") == 2


def test_redis_pool_waits_instead_of_failing(monkeypatch):
    """Load test 12.12: 100+ chats in one second hit redis-py's default limit of 100 connections -> HTTP 500."""
    import redis.asyncio as redis

    from support_bot.storage import redis_client

    monkeypatch.setenv("REDIS_MAX_CONNECTIONS", "300")
    client = redis_client("redis://127.0.0.1:6399/0")
    pool = client.connection_pool
    assert isinstance(pool, redis.BlockingConnectionPool)
    assert pool.max_connections == 300

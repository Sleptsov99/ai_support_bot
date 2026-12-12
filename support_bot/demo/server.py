"""Local demo: chat widget in the browser on top of the real engine.

    python -m support_bot.demo            # http://127.0.0.1:8000/demo

The page plays the role of the Consultant chat: it sends the same webhook
events (SetChat / ClientMessage / PingActivity / UnsetChat) to the same
Dispatcher and Engine, and shows every reaction the bot sends back, including
those hidden from the client (SupportBotMessage, InvokeOperator, ...).
No network, no API keys: DemoLLM + demo knowledge base.
"""
from __future__ import annotations

import base64
import itertools
import json
import os
import random
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel

from ..app import attach_media_reader, build_app, build_engine, llm_provider
from ..consultant.client import ChatForbidden
from ..consultant.models import InvokeOperator, Reaction, parse_event
from ..core.catalog import BY_KEY, EscalationGroup
from ..core.engine import Engine, EngineConfig
from ..core.kb import InMemoryKB, KBEntry
from ..core.personas import PersonaRegistry
from ..core.state import InMemoryStore
from ..dispatcher import Dispatcher
from .demo_llm import DemoLLM

HERE = Path(__file__).resolve().parent


class RecordingConsultant:
    """Stands in for Consultant: stores reactions per chat, 403 after InvokeOperator like the real one."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []  # last 2000-4000 reactions of all chats (/webhook, tests)
        self.by_chat: dict[str, list[dict[str, Any]]] = {}  # reactions per chat, last 2000 chats
        self.returned: dict[str, int] = {}  # chat -> how many of its reactions were already returned to the page
        self.total = 0  # reactions ever sent
        self.closed: set[str] = set()
        self.uploads: dict[str, bytes] = {}  # demo uploads, kept in memory (last 200)

    async def get_media_bytes(self, media_id: str) -> bytes | None:
        return self.uploads.get(media_id)

    async def send(self, reaction: Reaction) -> None:
        payload = reaction.to_payload()
        chat = payload.get("chatId")
        if chat in self.closed:
            raise ChatForbidden(403, "bot was removed from the chat")
        self.sent.append(payload)
        self.total += 1
        if len(self.sent) > 4000:  # load test 12.12: the list grew forever and every request scanned all of it
            del self.sent[:2000]
        if chat:
            self.by_chat.setdefault(chat, []).append(payload)
            while len(self.by_chat) > 2000:
                old = next(iter(self.by_chat))
                self.by_chat.pop(old)
                self.returned.pop(old, None)
                self.closed.discard(old)
        if isinstance(reaction, InvokeOperator):
            self.closed.add(chat)

    async def get_projects(self, language: str | None = None) -> list[dict[str, Any]]:
        return []

    async def get_download_link(self, media_id: str, image_size: str | None = None) -> dict[str, Any]:
        return {}

    async def get_chat_messages(self, chat_id: str, skip: int = 0, limit: int = 100) -> dict[str, Any]:
        return {"items": [], "total": 0}


def load_demo_kb() -> tuple[InMemoryKB, dict[str, str]]:
    raw = json.loads((HERE / "demo_kb.json").read_text(encoding="utf-8"))
    entries, ru = [], {}
    for e in raw:
        ru[e["id"]] = e.pop("answer_ru")
        entries.append(KBEntry(**{**e, "keywords": tuple(e.get("keywords", ()))}))
    return InMemoryKB(entries), ru


TIMEZONES = {"EG": "Africa/Cairo", "NG": "Africa/Lagos", "KE": "Africa/Nairobi", "KG": "Asia/Bishkek",
             "AR": "America/Argentina/Buenos_Aires", "CI": "Africa/Abidjan", "JO": "Asia/Amman",
             "TZ": "Africa/Dar_es_Salaam", "ET": "Africa/Addis_Ababa", "ZA": "Africa/Johannesburg"}


class NewChat(BaseModel):
    geo: str | None = None
    language: str | None = None
    channel: str | None = None


class ChatMessage(NewChat):
    chat_id: str
    text: str | None = None
    variant_id: str | None = None
    with_file: bool = False
    file_b64: str | None = None
    file_name: str | None = None
    file_mime: str | None = None  # image/jpeg (shrunk in the browser), application/pdf, Word


class ChatRef(BaseModel):
    chat_id: str


def create_demo_app(seed: int | None = None, debounce: float | None = None,
                    fragment_debounce: float | None = None) -> FastAPI:
    kb, ru_answers = load_demo_kb()
    store = InMemoryStore()
    personas = PersonaRegistry.from_file(rng=random.Random(seed))
    if llm_provider() != "fake":  # the same engine on the real model and the real KB from the Q&A sheet
        real_kb = InMemoryKB.from_path(Path(os.environ.get("KB_PATH", HERE.parent / "data" / "kb.md")))
        engine = build_engine(real_kb, personas=personas)
        store = engine.store
    else:
        engine = Engine(DemoLLM(ru_answers), kb, personas, store, EngineConfig())
    consultant = RecordingConsultant()
    if llm_provider() != "fake":
        attach_media_reader(engine, consultant)  # uploaded screenshots are read on this server only
    # Retest п.5: the demo glues messages like the production service ("help me" + "hi" -> one answer).
    # With the keyword stub there is no model latency to hide, so it answers at once unless asked otherwise.
    real = llm_provider() != "fake"
    if debounce is None:
        debounce = float(os.environ.get("DEBOUNCE_SECONDS", "2.0")) if real else 0.0
    if fragment_debounce is None:
        fragment_debounce = float(os.environ.get("FRAGMENT_DEBOUNCE_SECONDS", "5.0")) if real else debounce
    dispatcher = Dispatcher(engine, consultant, debounce_seconds=debounce, fragment_debounce_seconds=fragment_debounce)
    app = build_app(dispatcher)  # /webhook works too, against the recording Consultant
    msg_ids = itertools.count(1)
    returned = consultant.returned

    async def deliver(event: dict, chat_id: str | None) -> dict:
        before = consultant.total
        dispatcher.submit(parse_event(event))
        await dispatcher.drain(chat=chat_id)
        if not chat_id:
            new = consultant.total - before
            return {"event": event, "reactions": consultant.sent[-new:] if new else [], "state": None}
        # Several requests of one chat may wait for the same glued answer: it is returned once, to the request
        # that wakes up first (the page appends it at the end of the chat); the others get nothing new.
        mine = consultant.by_chat.get(chat_id, [])
        new = mine[returned.get(chat_id, 0):]
        returned[chat_id] = len(mine)
        return {"event": event, "reactions": new, "state": await state_of(chat_id)}

    async def state_of(chat_id: str | None) -> dict | None:
        d = await store.get(chat_id) if chat_id else None
        if d is None:
            return None
        cat = BY_KEY.get(d.issue.category or "")
        group = cat.group.value if cat else EscalationGroup.A.value
        p = d.payment
        if p:
            group = ("B (< 24ч, без эскалации)" if p.within_norm else
                     "B (> 24ч, сбор данных для L1)" if p.over_threshold else "B")
        signal_ru = {"progress": "прогресс", "new_request": "новый запрос", "not_helped": "не помогло",
                     "not_understood": "не понял", "repeat": "повтор", "dissatisfied": "недоволен",
                     "closing": "завершение", "noise": "шум"}
        status = ("передан L1" if d.handed_off else "оператор в чате, бот молчит" if d.operator_joined
                  else "закрыт" if d.closed else "активен")
        return {
            "persona": f"{d.persona.name} ({d.persona.pool.geo_name})" if d.persona else None,
            "geo": d.country,
            "language": d.language,
            "device": d.channel,
            "topic": d.issue.category,
            "group": group,
            "signal": signal_ru.get(d.last_signal or "", d.last_signal),
            "attempts": f"{d.issue.failures} из {engine.cfg.max_attempts}" if d.current else "0",
            "issues": ", ".join(f"{k}: {i.failures}" for k, i in d.issues.items()) or None,
            "payment_wait_hours": p.wait_hours if p else None,
            "payment_details": ", ".join(f"{k}={v}" for k, v in p.details.items()) if p and p.details else None,
            "awaiting": d.awaiting,
            "escalation_reason": d.escalation_reason,
            "status": status,
        }

    def client_message(m: ChatMessage) -> dict:
        ev: dict[str, Any] = {
            "$type": "ClientMessage",
            "chatId": m.chat_id,
            "conversationId": f"conv-{m.chat_id}",
            "projectId": 1,
            "messageId": next(msg_ids),
            "client": {"id": f"client-{m.chat_id}"},
        }
        if m.channel:
            ev["channel"] = m.channel
        if m.language:
            ev["languageCode"] = m.language
        if m.geo:
            ev["geo"] = {"country": m.geo, "timezone": TIMEZONES.get(m.geo.upper())}
        if m.text:
            ev["text"] = m.text
        if m.variant_id:
            ev["command"] = {"$type": "SelectVariantCommand", "variantId": m.variant_id}
        if m.with_file:
            media_id, size = uuid.uuid4().hex, 48213
            if m.file_b64:
                try:
                    data = base64.b64decode(m.file_b64, validate=True)
                except ValueError:
                    data = b""
                if data and len(data) <= 8 * 1024 * 1024:
                    consultant.uploads[media_id] = data
                    size = len(data)
                    while len(consultant.uploads) > 200:
                        consultant.uploads.pop(next(iter(consultant.uploads)))
            mime = (m.file_mime or "image/jpeg").lower()[:120]
            ev["medias"] = [{"$type": "MediaDocument", "id": media_id, "mimeType": mime, "size": size,
                             "attributes": [{"$type": "DocumentAttributeFileName",
                                             "name": (m.file_name or "screenshot.jpg")[:100]}]}]
        return ev

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/demo")

    @app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
    async def demo_page() -> str:
        return (HERE / "demo.html").read_text(encoding="utf-8")

    @app.post("/demo/api/new")
    async def new_chat(_: NewChat) -> dict:
        chat_id = uuid.uuid4().hex[:12]
        res = await deliver({"$type": "SetChat", "chatId": chat_id, "conversationId": f"conv-{chat_id}"}, chat_id)
        return {"chat_id": chat_id, **res}

    @app.post("/demo/api/message")
    async def message(m: ChatMessage) -> dict:
        return await deliver(client_message(m), m.chat_id)

    @app.post("/demo/api/ping")
    async def ping() -> dict:
        return await deliver({"$type": "PingActivity"}, None)

    @app.post("/demo/api/close")
    async def close(c: ChatRef) -> dict:
        return await deliver({"$type": "UnsetChat", "chatId": c.chat_id, "conversationId": f"conv-{c.chat_id}",
                              "reasonType": "Timeout"}, c.chat_id)

    return app

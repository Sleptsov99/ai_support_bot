"""Live mode: the API address from .env, required settings, event formats of the test widget."""
from __future__ import annotations

import pytest

from support_bot.app import build_consultant
from support_bot.consultant.client import api_root
from support_bot.consultant.models import parse_event


@pytest.mark.parametrize("address, root", [
    ("https://consdesk.com/stg/chatbot/{token}/messages", "https://consdesk.com/stg/chatbot/T"),
    (" https://host/chatbot/{token}/ ", "https://host/chatbot/T"),
    ("https://cons-suph.top/", "https://cons-suph.top/bot/T"),
])
def test_api_address(address, root):
    assert api_root(address, "T") == root


def test_live_mode_does_not_start_without_token_or_with_a_wrong_address(monkeypatch):
    monkeypatch.delenv("CONSULTANT_BOT_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="CONSULTANT_BOT_TOKEN"):
        build_consultant()
    monkeypatch.setenv("CONSULTANT_BOT_TOKEN", "T")
    monkeypatch.setenv("CONSULTANT_API_URL", "https://host/chatbot/messages")
    with pytest.raises(RuntimeError, match="{token}"):
        build_consultant()


def test_ids_of_any_type_do_not_lose_the_message():
    ev = parse_event({"$type": "ClientMessage", "chatId": 77, "projectId": "811b742efa9d4ac2877f75beee96fbbea",
                      "messageId": "65f0", "client": {"id": 12345}, "text": "hi"})
    assert (ev.chat_id, ev.client.id, ev.message_id, ev.text) == ("77", "12345", "65f0", "hi")


async def test_rejected_webhook_is_logged_without_the_secret(caplog):
    import httpx

    from support_bot.app import build_app

    class Sink:
        events = []

        def submit(self, event):
            self.events.append(event)

    app = build_app(Sink(), "right-secret-0123456789")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://bot") as c:
        assert (await c.post("/webhook/wrong-secret", json={"$type": "PingActivity"})).status_code == 404
        assert (await c.post("/webhook", json={"$type": "PingActivity"})).status_code == 404
        assert (await c.get("/webhook/right-secret-0123456789")).status_code == 405
        assert not Sink.events
        for path in ("/webhook/right-secret-0123456789", "/webhook/right-secret-0123456789/"):
            assert (await c.post(path, json={"$type": "PingActivity"})).status_code == 200
    lines = [r.getMessage() for r in caplog.records if "webhook rejected" in r.getMessage()]
    assert len(lines) == 3 and "wrong secret: 12 characters" in lines[0] and "no secret" in lines[1]
    assert not any("wrong-secret" in line or "right-secret" in line for line in lines)


async def test_webhook_never_answers_5xx():
    import httpx

    from support_bot.app import build_app

    class Broken:
        def submit(self, event):
            raise RuntimeError("boom")

    app = build_app(Broken(), "s" * 20)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://bot") as c:
        for body in (b'{"$type": "PingActivity"}', b"", b"null", b"\xff", b"[" * 100_000):
            assert (await c.post("/webhook/" + "s" * 20, content=body)).status_code == 200

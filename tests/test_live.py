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

"""Smoke tests for the local demo server."""
from __future__ import annotations

import httpx

from support_bot.demo.server import create_demo_app


async def _client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_demo_app(seed=1)), base_url="http://demo")


async def test_demo_page_and_full_payment_escalation():
    async with await _client() as c:
        assert "AvaBet Support" in (await c.get("/demo")).text
        new = (await c.post("/demo/api/new", json={"geo": "EG", "language": "ru"})).json()
        chat = new["chat_id"]
        assert new["reactions"][0]["$type"] == "BotMessage"

        r = (await c.post("/demo/api/message", json={"chat_id": chat, "text": "депозит не пришел", "geo": "EG", "language": "ru"})).json()
        assert "сколько времени прошло" in r["reactions"][-1]["text"]
        assert r["state"]["group"] == "B"

        r = (await c.post("/demo/api/message", json={"chat_id": chat, "text": "уже 3 дня", "geo": "EG", "language": "ru"})).json()
        assert "Каким способом" in r["reactions"][-1]["text"]  # dialogue 4: collect data before L1
        assert r["state"]["group"].startswith("B (> 24ч")
        for text in ["Vodafone Cash", "1000, вчера в 8:40", "01001982785", "чека нет под рукой"]:
            r = (await c.post("/demo/api/message", json={"chat_id": chat, "text": text, "geo": "EG", "language": "ru"})).json()
            assert r["state"]["status"] == "активен"
        # test review п.10: the receipt is asked once more, then the case goes without it
        r = (await c.post("/demo/api/message", json={"chat_id": chat, "text": "нет его", "geo": "EG", "language": "ru"})).json()
        assert [x["$type"] for x in r["reactions"]] == ["SupportBotMessage", "BotReplyMessage", "InvokeOperator"]
        assert "method: Vodafone Cash" in r["reactions"][0]["text"]
        assert r["state"]["status"] == "передан L1"


async def test_demo_russian_kb_answer_and_buttons():
    async with await _client() as c:
        chat = (await c.post("/demo/api/new", json={})).json()["chat_id"]
        r = (await c.post("/demo/api/message", json={"chat_id": chat, "text": "Sport", "variant_id": "cat:sport", "language": "ru"})).json()
        rows = r["reactions"][-1]["replyMarkup"]
        labels = [b["text"] for b in rows["buttons"] + rows["rows"]]
        assert "Как сделать ставку" in labels
        r = (await c.post("/demo/api/message", json={"chat_id": chat, "text": "Как сделать ставку", "variant_id": "q:sport:1", "language": "ru"})).json()
        assert "купон" in r["reactions"][-1]["text"]
        assert "Меня зовут" in r["reactions"][-1]["text"]


async def test_demo_pdf_upload_counts_as_the_receipt():
    import base64

    async with await _client() as c:
        chat = (await c.post("/demo/api/new", json={"geo": "EG", "language": "ru"})).json()["chat_id"]
        for text in ["депозит не пришел", "уже 3 дня", "Vodafone Cash", "1000, вчера в 8:40", "01001982785"]:
            await c.post("/demo/api/message", json={"chat_id": chat, "text": text, "geo": "EG", "language": "ru"})
        pdf = base64.b64encode(b"%PDF-1.4 receipt").decode()
        r = (await c.post("/demo/api/message", json={
            "chat_id": chat, "with_file": True, "file_b64": pdf, "file_name": "receipt.pdf",
            "file_mime": "application/pdf", "geo": "EG", "language": "ru"})).json()
        assert r["reactions"][-1]["$type"] == "InvokeOperator"
        note = next(x["text"] for x in r["reactions"] if x["$type"] == "SupportBotMessage")
        assert "receipt: received (attached in the chat, PDF)" in note

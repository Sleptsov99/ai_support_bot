"""Client of a LOCAL model with an OpenAI-compatible API (vLLM, SGLang, llama.cpp server, Ollama).

Used only for data that must not leave the server: finding personal data that rules cannot catch and reading
screenshots. Env: LOCAL_LLM_URL (e.g. http://local-llm:8000/v1), LOCAL_LLM_MODEL, LOCAL_LLM_KEY (optional),
LOCAL_LLM_TIMEOUT (seconds, default 20).
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from typing import Any

import httpx

from .redact import Found

log = logging.getLogger(__name__)

PII_PROMPT = """You find personal data in a message a player wrote to the support chat of a betting site.
Return JSON only: {"items": [{"kind": "NAME|ADDRESS|DOC|OTHER", "value": "<exact substring>"}]}.
NAME = a person's full name or surname; ADDRESS = a street address; DOC = a passport / ID / tax / driving licence
number or similar written in any form; OTHER = any other personal identifier (date of birth with a name, etc.).
Copy each value EXACTLY as it appears in the message. Do not include payment method names (Vodafone Cash, M-Pesa,
OPay...), the site name, amounts, dates of payments, or the support contacts. If there is nothing, return
{"items": []}. The message can be in any language."""

IMAGE_PROMPT = """You read a screenshot that a player sent to the support chat of a betting site (deposit and
withdrawal problems). Return JSON only:
{"kind": "payment_receipt|withdrawal_request|error_screen|avabet_page|ussd_window|sms_draft|bank_card|id_document|chat_screenshot|photo|other",
 "summary": "<one short sentence in English: what the picture shows, WITHOUT any personal data>",
 "method": "<payment method / wallet name or null>", "amount": "<amount with currency or null>",
 "datetime": "<date and time of the operation as written, or null>", "status": "<status as written or null>",
 "error_text": "<error / notice message as written (without personal data), or null>",
 "direction": "<outgoing (the player sent money to a number) | incoming (the player received money) | null>",
 "sender_last4": "<last 4 digits of the sender's number / card, or null>",
 "transaction_last4": "<last 4 characters of the transaction id, or null>",
 "pii": [{"kind": "NAME|NUMBER|CARD|DOC|ADDRESS|EMAIL", "last4": "<last 4 digits, or null>"}]}
"pii" lists every personal data item written on it (a person's name, phone / wallet / account number, card
number, document number, address, e-mail): only its kind and at most the last 4 digits, [] if there is none.
Never write full card numbers, phone numbers, wallet numbers, names, addresses, document numbers, CVV, codes or
passwords: at most the last 4 digits in the *_last4 fields. kind = "photo" for an ordinary photo or picture with no
payment information (food, a selfie, a meme...).
Kinds: payment_receipt = a receipt in the wallet / bank app or an SMS FROM the wallet about a done operation (with
an amount and a number or a transaction id), also a photo of such a screen taken by another phone;
withdrawal_request = a withdrawal request / the list of requests in the AvaBet history; error_screen = an error or
a rule shown by the AvaBet site or the wallet (put the message into error_text); avabet_page = any other page of the
AvaBet site: the list of methods, the deposit / withdrawal form, a deposit request page with "Pending" and the number
for the transfer; ussd_window = a USSD pop-up (a menu or a confirmation with Cancel / Send buttons); sms_draft = a
message marked as a draft or typed by the player himself (an outgoing message of the player).
Fill amount, method, datetime, status ONLY with what is actually written on a receipt or a request, never guess:
the minimum / maximum hint, amount buttons and fields of a form, a limit or the balance are NOT the amount; the
clock of the phone in the status bar at the top is NOT the time of the operation. If the picture is unreadable,
kind = "other" and summary = "unreadable".
Real screens of the testers (16.12): the timer next to "Refresh status" / "تحديث الحالات" / "Обновить статусы"
(00:09) is NOT a time: the time of a request is the one next to its date, often in brackets ("26.10.2026 (15:48)").
In a list (several SMS, requests, notifications, history lines) take the amount and time of the latest item.
A fee ("رسوم" / "تكلفة المعاملة" / "Frais" / "Ada" / "Комиссия"), the balance ("رصيد" / "Salio" / "bal is" /
"solde"), an advert in the SMS ("بدل 840 جنيه", "Cashout with EGP 5"), a phone number are NOT the amount.
Read Arabic-Indic digits (٤٠٢٠ = 4020, ١٣/١٠/٢٠٢٦ = 13/10/2026) and write them with 0-9.
A payment inquiry of the AvaBet site ("استفسارات الدفع", "Payment queries", "Обращение №"), the history of
operations and the list of notifications of the site are avabet_page: amount and datetime are of the payment the
inquiry is about ("transaction date"), not of the inquiry itself. On a withdrawal page the logos of the methods
(MBank, Wave, Airtel...) are what may be chosen: the method of a request is only the one on its own line."""

TEXT_PROMPT = IMAGE_PROMPT.replace("You read a screenshot", "You read the text of a PDF file (usually a bank or "
                                   "wallet receipt)").replace("the picture", "the text")


class LocalModel:
    def __init__(self, url: str, model: str, api_key: str | None = None, timeout: float = 20.0,
                 http: httpx.AsyncClient | None = None):
        self.url = url.rstrip("/")
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = http or httpx.AsyncClient(timeout=timeout)

    @classmethod
    def from_env(cls) -> "LocalModel | None":
        url = os.environ.get("LOCAL_LLM_URL", "").strip()
        if not url:
            return None
        return cls(url, os.environ.get("LOCAL_LLM_MODEL", "local"), os.environ.get("LOCAL_LLM_KEY") or None,
                   float(os.environ.get("LOCAL_LLM_TIMEOUT", "20")))

    async def _chat(self, messages: list[dict], max_tokens: int = 400) -> dict | None:
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"}}
        t0 = time.monotonic()
        try:
            r = await self.http.post(f"{self.url}/chat/completions", json=body, headers=self.headers)
            if r.status_code == 400:  # some servers do not know response_format
                body.pop("response_format")
                r = await self.http.post(f"{self.url}/chat/completions", json=body, headers=self.headers)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            log.warning("local model failed after %.1fs: %s", time.monotonic() - t0, exc)
            return None
        return _json(content)

    async def find_pii(self, text: str) -> list[Found]:
        """Names, addresses, document numbers the rules did not catch. [] on any failure."""
        if not re.search(r"[^\W\d_]{2,}", text):
            return []
        data = await self._chat([{"role": "system", "content": PII_PROMPT}, {"role": "user", "content": text}])
        items = (data or {}).get("items") or []
        out = []
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict) and isinstance(it.get("value"), str) and it["value"].strip() in text:
                out.append(Found(str(it.get("kind") or "OTHER").upper(), it["value"].strip(), source="local_llm"))
        return out

    async def read_image(self, data: bytes, mime: str) -> dict | None:
        url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
        info = await self._chat([
            {"role": "system", "content": IMAGE_PROMPT},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": "Read this screenshot."}]},
        ], max_tokens=500)
        if info is not None:
            info["_source"] = "local_model"
        return info

    async def read_text(self, text: str) -> dict | None:
        """The text layer of a PDF -> the same fields as read_image (the text stays on this server)."""
        return await self._chat([
            {"role": "system", "content": TEXT_PROMPT},
            {"role": "user", "content": text[:6000]},
        ], max_tokens=500)

    async def aclose(self) -> None:
        await self.http.aclose()


def _json(content: str) -> dict | None:
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()  # reasoning models
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


NOT_A_RECEIPT = ("photo: NOT a receipt or a payment screen - no payment details and no readable text on it "
                 "(an ordinary photo or picture); no amount, method or status can be taken from it")
NOT_DOCUMENT_RECEIPT = ("document: NOT a receipt - a PDF / Word file with text but without payment details; no "
                        "amount, method or status can be taken from it")
UNOPENED = ("file: could NOT be opened (broken or unsupported file) - nothing is known about its content; it is NOT "
            "a received receipt")
UNREAD = ("file: received and it opens, but it could NOT be read right now (the reader was busy) - the file is NOT "
          "broken, do not ask to send it again; nothing is known about its content")
NOT_RECEIPT_KINDS = ("photo", "document")
# Retest 30.11 п.2: only a receipt / SMS from the wallet is the receipt of a deposit; for a withdrawal also the
# request in the AvaBet history. A USSD window, a draft, an AvaBet page, an error, a photo are not.
RECEIPT_KINDS = {"deposit": ("payment_receipt",), "withdrawal": ("payment_receipt", "withdrawal_request")}
_NOT_RECEIPT_NOTE = {
    "ussd_window": "a USSD pop-up window of the wallet - NOT a receipt and NOT an SMS from the wallet (operators do "
                   "not accept it); no amount, time or status of a payment can be taken from it",
    "sms_draft": "an SMS DRAFT or a message sent by the player himself - NOT a message from the wallet and NOT a "
                 "receipt; no amount, time or status of a payment can be taken from it",
    "chat_screenshot": "a screenshot of a chat in a messenger - what is written there ('I sent the money') is NOT a "
                       "receipt from the wallet; no amount, time or status of a payment can be taken from it",
}


def describe_image(info: dict[str, Any] | None) -> str | None:
    """The reading of a screenshot -> a short text for the external model (no personal data)."""
    if not info:
        return None
    kind = str(info.get("kind") or "other")
    if kind == "photo" or (kind == "other" and str(info.get("summary") or "").lower().startswith("unreadable")):
        # said explicitly: with a bare "[file attached]" the external model once invented "the amount is 2 $"
        return NOT_A_RECEIPT
    if kind == "document":
        return NOT_DOCUMENT_RECEIPT
    if kind in ("bank_card", "id_document"):  # the content itself is personal data
        return f"a photo of {'a bank card' if kind == 'bank_card' else 'an identity document'} (details hidden)"
    if kind in _NOT_RECEIPT_NOTE:  # the amount typed in a USSD window / a draft is not a payment: never passed on
        method = info.get("method")
        return f"{kind.replace('_', ' ')}: {_NOT_RECEIPT_NOTE[kind]}" + (f"; wallet: {method}" if method else "")
    parts = [str(info.get("summary") or kind).strip()]
    if kind == "avabet_page":
        parts.append("NOT a receipt from the wallet; do not say you see a request, a payment, an amount, a time or a "
                     "status that is not listed here")
    keys = (("method", "method"), ("amount", "amount"), ("datetime", "date/time"), ("status", "status"),
            ("error_text", "message on the screen" if kind == "error_screen" else "error"),
            ("screen_text", "text on the screen"),
            ("direction", "transfer"), ("sender_last4", "sender ends with"),
            ("transaction_last4", "transaction id ends with"))
    for key, label in keys:
        v = info.get(key)
        if key == "direction":
            v = {"outgoing": "sent from the player's wallet to another number",
                 "incoming": "received by the player"}.get(str(v or "").lower())
        if v not in (None, "", "null"):
            parts.append(f"{label}: {str(v)[:300 if key == 'error_text' else 200 if key == 'screen_text' else 80]}")
    if info.get("several"):  # retest 11.12 п.1: two SMS of the wallet on one screenshot
        parts.append("SEVERAL SMS on the screenshot: the payment is the transfer in the LAST one (its time is given "
                     "above); the balance written in an SMS is NOT the amount" +
                     ("" if info.get("amount") else "; the amount of the transfer could not be read"))
    if info.get("unsure"):  # 16.12: read by an extra pass only: the engine asks the player to confirm it
        parts.append(f"read with low certainty: {info['unsure'].replace('datetime', 'date/time')}")
    if info.get("recipient_last4") and kind == "payment_receipt":
        parts.append("the phone number written on it is the RECIPIENT of the money (the agent), NOT the player's "
                     "wallet")
    return f"{kind.replace('_', ' ')}: " + "; ".join(parts)

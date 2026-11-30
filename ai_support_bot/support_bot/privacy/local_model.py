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
{"kind": "payment_receipt|withdrawal_request|error_screen|bank_card|id_document|chat_screenshot|photo|other",
 "summary": "<one short sentence in English: what the picture shows, WITHOUT any personal data>",
 "method": "<payment method / wallet name or null>", "amount": "<amount with currency or null>",
 "datetime": "<date and time of the operation as written, or null>", "status": "<status as written or null>",
 "error_text": "<error message as written, or null>",
 "sender_last4": "<last 4 digits of the sender's number / card, or null>",
 "transaction_last4": "<last 4 characters of the transaction id, or null>"}
Never write full card numbers, phone numbers, wallet numbers, names, addresses, document numbers, CVV, codes or
passwords: at most the last 4 digits in the *_last4 fields. kind = "photo" for an ordinary photo or picture with no
payment information (food, a selfie, a meme...). Fill amount, method, datetime, status ONLY with what is actually
written on it, never guess. If the picture is unreadable, kind = "other" and summary = "unreadable"."""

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
        return await self._chat([
            {"role": "system", "content": IMAGE_PROMPT},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": "Read this screenshot."}]},
        ], max_tokens=500)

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
NOT_RECEIPT_KINDS = ("photo", "document")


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
    parts = [str(info.get("summary") or kind).strip()]
    for key, label in (("method", "method"), ("amount", "amount"), ("datetime", "date/time"),
                       ("status", "status"), ("error_text", "error"), ("sender_last4", "sender ends with"),
                       ("transaction_last4", "transaction id ends with")):
        v = info.get(key)
        if v not in (None, "", "null"):
            parts.append(f"{label}: {str(v)[:80]}")
    return f"{kind.replace('_', ' ')}: " + "; ".join(parts)

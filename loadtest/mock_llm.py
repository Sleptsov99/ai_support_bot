"""Fake DeepSeek for load tests: OpenAI-compatible POST /chat/completions with a realistic delay.

The bot runs unchanged with LLM_PROVIDER=deepseek and DEEPSEEK_BASE_URL pointing here, so the whole real path is
measured: prompt building (whole KB in the prompt), privacy gateway with local NER, OCR of files, Redis, JSON
parsing. Only the external model is replaced: no money spent, no provider rate limits, the same delay every run.

    python loadtest/mock_llm.py --port 9000

Env (all optional):
  MOCK_ANALYZE_MS  median delay of the analysis call, default 2000
  MOCK_COMPOSE_MS  median delay of the reply call, default 3000
  MOCK_OTHER_MS    translations / button labels, default 1000
  MOCK_JITTER      spread of the delay (lognormal sigma), default 0.35
  MOCK_ERROR_RATE  share of answers with HTTP 500, default 0 (to see how the bot copes with a failing provider)

GET /stats shows how many calls of each kind came and the average prompt size (to estimate tokens and cost).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from collections import defaultdict

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ANALYZE_MS = float(os.environ.get("MOCK_ANALYZE_MS", "2000"))
COMPOSE_MS = float(os.environ.get("MOCK_COMPOSE_MS", "3000"))
OTHER_MS = float(os.environ.get("MOCK_OTHER_MS", "1000"))
JITTER = float(os.environ.get("MOCK_JITTER", "0.35"))
ERROR_RATE = float(os.environ.get("MOCK_ERROR_RATE", "0"))
NUDGE = "Return the json object now, nothing else."

app = FastAPI(title="mock llm")
STATS: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "prompt_chars": 0, "errors": 0})
STARTED = time.time()


def _kind(system: str) -> str:
    tail = system[system.rfind("# Response format"):]
    if '"payment_details"' in tail:
        return "analyze"
    if '"result"' in tail and '"options"' in tail:
        return "compose"
    if '"items"' in tail:
        return "labels"
    if '"language"' in tail:
        return "pivot"
    return "other"


def _last_user(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user" and m.get("content") != NUDGE:
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return ""


def _analysis(text: str) -> dict:
    low = text.lower()
    payment = ("withdrawal" if re.search(r"withdraw|вывод|سحب|retrait", low) else
               "deposit" if re.search(r"deposit|депозит|пополн|إيداع|dépôt|didn|recharge|paid|оплат", low) else None)
    category = payment or next((c for c, pat in (
        ("bonuses", r"bonus|бонус|promo"), ("registration", r"regist|sign up|регистр"),
        ("account", r"password|login|парол|аккаунт|account"), ("kyc", r"verif|kyc|документ|passport"),
        ("sport", r"bet|ставк|match|матч"), ("casino", r"casino|slot|казино")) if re.search(pat, low)), None)
    hours = re.search(r"(\d+)\s*(hours?|час|h\b)", low)
    return {
        "language": "ru" if re.search(r"[а-я]", low) else "ar" if re.search(r"[؀-ۿ]", low) else "en",
        "language_confident": True, "category": category, "signal": "new_request", "understood": True,
        "wants_operator": False, "payment_issue": payment, "payment_unclear": False, "payment_when": None,
        "wait_hours": float(hours.group(1)) if hours else None, "wait_hours_max": None, "confirmation": None,
        "gratitude": bool(re.search(r"thank|спасиб|شكرا|merci", low)), "aggressive": False, "complaint": False,
        "off_topic": False, "noise": False, "risk": None, "chasing_losses": False, "account_closing": False,
        "asks_methods": False, "user_local_time": None, "zone_disputed": False,
        "greeting": bool(re.search(r"^(hi|hello|привет|здравствуйте|salam|bonjour)", low)), "account_number": None,
        "media_understood": "file(s) attached" in low, "payment_details": {},
    }


def _items(text: str) -> list[str]:
    start = text.rfind("[")
    try:
        items = json.loads(text[start:]) if start >= 0 else []
    except json.JSONDecodeError:
        items = []
    return [str(i) for i in items] if isinstance(items, list) else []


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def completions(request: Request):
    body = await request.json()
    messages = body.get("messages") or []
    system = next((m.get("content") or "" for m in messages if m.get("role") == "system"), "")
    kind = _kind(system)
    prompt_chars = sum(len(m.get("content") or "") for m in messages if isinstance(m.get("content"), str))
    st = STATS[kind]
    st["calls"] += 1
    st["prompt_chars"] += prompt_chars
    median = {"analyze": ANALYZE_MS, "compose": COMPOSE_MS}.get(kind, OTHER_MS)
    await asyncio.sleep(median / 1000 * random.lognormvariate(0, JITTER))
    if ERROR_RATE and random.random() < ERROR_RATE:
        st["errors"] += 1
        return JSONResponse({"error": {"message": "mock overload"}}, status_code=500)
    user = _last_user(messages)
    if kind == "analyze":
        data = _analysis(user)
    elif kind == "compose":
        data = {"text": "Load test reply: thank you for your message, we are checking your request. "
                        "Please wait a moment.", "result": "Full", "options": ["Yes", "No"]}
    elif kind == "labels":
        data = {"items": _items(user)}
    elif kind == "pivot":
        data = {"text": user.split("Message:\n", 1)[-1], "language": "en"}
    else:
        data = {}
    tokens_in = prompt_chars // 4
    return {
        "id": f"mock-{int(time.time() * 1000)}", "object": "chat.completion", "model": body.get("model", "mock"),
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": json.dumps(data, ensure_ascii=False)}}],
        # DeepSeek caches the static prefix (rules + KB): after the first call almost all of it is a cache hit
        "usage": {"prompt_tokens": tokens_in, "prompt_cache_hit_tokens": int(tokens_in * 0.9),
                  "completion_tokens": 120},
    }


@app.get("/stats")
async def stats():
    return {"uptime_s": round(time.time() - STARTED),
            "calls": {k: {"calls": int(v["calls"]), "errors": int(v["errors"]),
                          "avg_prompt_chars": round(v["prompt_chars"] / v["calls"]) if v["calls"] else 0}
                      for k, v in STATS.items()}}


@app.post("/stats/reset")
async def reset():
    STATS.clear()
    return {"ok": True}


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9000)
    a = p.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")

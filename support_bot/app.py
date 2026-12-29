"""FastAPI web service: Consultant webhook.

Run:  uvicorn support_bot.app:create_app --factory --host 0.0.0.0 --port 8000

Environment:
  CONSULTANT_API_URL    API address with {token} in it, as the Consultant team gives it, e.g.
                        https://consdesk.com/stg/chatbot/{token}/messages
  CONSULTANT_BASE_URL   used when CONSULTANT_API_URL is empty: only the host, the path is /bot/{token};
                        default https://cons-suph.top
  CONSULTANT_BOT_TOKEN  bot token (required)
  WEBHOOK_SECRET        optional; if set, webhook URL is /webhook/<secret>
                        (Consultant has no webhook authentication yet)
  DEBOUNCE_SECONDS      glue consecutive client messages, default 2.0
  FRAGMENT_DEBOUNCE_SECONDS  longer wait after a short fragment ("sir"), default 5.0
  GREETING_WAIT_SECONDS how long SetChat waits for the first message, so that the greeting is in its language; 1.0
  FETCH_HISTORY         read the chat history from Consultant every turn, default 1
  KB_PATH               knowledge base: .md document (preferred) or .json, default data/kb.md (from the Q&A sheet)

  LLM_PROVIDER          fake | claude | deepseek (default: whichever API key is set, else fake)
  DEEPSEEK_API_KEY      DeepSeek key; DEEPSEEK_MODEL (deepseek-chat), DEEPSEEK_BASE_URL
  ANTHROPIC_API_KEY     Claude API key
  CLAUDE_ANALYZE_MODEL  model for the NLU step, default claude-opus-5-5
  CLAUDE_COMPOSE_MODEL  model that writes the replies, default claude-opus-5-5
  CLAUDE_EFFORT         low | medium | high | none, default low
  CLAUDE_CACHE_TTL      "" (5 min) or 1h
  CLAUDE_FALLBACKS      1 = server-side refusal fallback (beta), default 0
  PIVOT_LANGUAGES       languages answered through the translator, default "sw,am,zu,ky,af" (weak for models);
                        "*" = all, "" = none (the model reads and writes every language itself)
  PIVOT_TARGET          the language translated messages are handled in: en (default) or ru

  PAYMENT_SILENCE_SECONDS  silence after "how long ago?" -> L1, default 0 = off (test review: silence is not a reason)
  BOT_MARKDOWN             1 = keep **bold** in replies (only if Consultant renders it), default 0
  CONTACT_MEMORY_HOURS     keep a short note about the previous conversation, default 0 (off)
  RISK_ESCALATES           gambling harm / self-harm -> L1 at once, default 1

  REDIS_URL             redis://redis:6379/0: dialogues, escalation budget and the privacy vault survive restarts
                        (DIALOGUE_TTL_HOURS 72, PRIVACY_VAULT_TTL_HOURS 48); unset = in memory
  PRIVACY               1 (default) = mask personal data before the external model (cards, CVV, phones, wallets,
                        IBAN, e-mails, passwords); the originals stay on the server and go only to the L1 card
  LOCAL_LLM_URL         local model with an OpenAI-compatible API (vLLM / llama.cpp / Ollama), e.g.
                        http://local-llm:8000/v1; LOCAL_LLM_MODEL, LOCAL_LLM_KEY, LOCAL_LLM_TIMEOUT (20)
  PRIVACY_NER           1 (default) = local NER on CPU inside the bot (Presidio + spaCy, Natasha for ru, optional
                        ONNX model for ar): names, street addresses, document numbers; 0 = regex rules only.
                        NER_SPACY_MODELS, NER_NATASHA, NER_ONNX_DIR (models/ner), NER_ONNX_LANGS (ar,tr,sw,xx),
                        NER_MIN_SCORE (0.6), NER_TIMEOUT_MS (2000), NER_THREADS (2); see privacy/ner.py
  PRIVACY_LOCAL_TEXT    1 = the local model also finds names / addresses / document numbers in texts (default 1)
  PRIVACY_READ_IMAGES   1 = screenshots are read on the server (local model, else Tesseract OCR), the external
                        model gets only a masked description; OCR_LANGS (ara+eng+fra+rus)

  LOG_DIR               write turns-*.jsonl / errors-*.jsonl there (off if unset); LOG_KEEP_DAYS 30
  LOG_TEXTS             keep user/bot texts in the turn log (long digit runs masked), default 1
  LOG_LEVEL             INFO; PRICE_INPUT_PER_M / PRICE_CACHED_PER_M / PRICE_OUTPUT_PER_M for the cost estimate
  Monitoring page: /admin/stats (JSON: /admin/stats.json)
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import ValidationError

from .consultant.client import HttpConsultantClient, api_root
from .consultant.models import parse_event
from .core.budget import InMemoryBudget
from .core.engine import Engine, EngineConfig
from .core.kb import InMemoryKB
from .core.llm import FakeLLM
from .core.personas import PersonaRegistry
from .core.state import ContactMemory, InMemoryStore
from .core.translation import LanguagePolicy
from .dispatcher import Dispatcher
from .monitoring import MONITOR

log = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parent / "data"


def build_app(dispatcher: Dispatcher, webhook_secret: str | None = None) -> FastAPI:
    app = FastAPI(title="AI Support Bot")
    app.state.dispatcher = dispatcher

    async def _handle(request: Request) -> Response:
        try:
            payload = json.loads(await request.body())
            if not isinstance(payload, dict):
                raise ValueError(f"expected a JSON object, got {type(payload).__name__}")
            event = parse_event(payload)
        except (ValueError, ValidationError, RecursionError) as exc:
            # 4xx would make Consultant retry and then send the client to an operator,
            # so log loudly but still accept.
            log.error("bad webhook payload: %s", exc)
            return Response(status_code=200)
        try:
            dispatcher.submit(event)
        except Exception as exc:  # noqa: BLE001 - a 5xx only makes Consultant retry the same event and mark the bot down
            log.exception("webhook event %s was not accepted", type(event).__name__)
            MONITOR.error("webhook", f"{type(exc).__name__}: {exc}")
        return Response(status_code=200)  # empty body; reactions go via POST /messages

    @app.middleware("http")
    async def log_rejected_webhooks(request: Request, call_next) -> Response:
        """The access log is off (the secret is in the URL), so a wrong address in Consultant must be seen here."""
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/webhook") and response.status_code != 200:
            got = path.removeprefix("/webhook").strip("/")
            why = ("the address has no secret" if webhook_secret and not got else
                   f"wrong secret: {len(got)} characters, WEBHOOK_SECRET has {len(webhook_secret)}"
                   if webhook_secret and got != webhook_secret else "wrong method or path")
            log.warning("webhook rejected: %s %d, %s; from %s, %.80r", request.method, response.status_code, why,
                        request.headers.get("x-real-ip") or (request.client.host if request.client else "?"),
                        request.headers.get("user-agent", ""))
        return response

    if webhook_secret:
        @app.post("/webhook/{secret}/", include_in_schema=False)
        @app.post("/webhook/{secret}")
        async def webhook_secret_route(secret: str, request: Request) -> Response:
            if secret != webhook_secret:
                raise HTTPException(status_code=404)
            return await _handle(request)
    else:
        @app.post("/webhook")
        async def webhook(request: Request) -> Response:
            return await _handle(request)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    # Monitoring (closed by the nginx password, like the demo).
    @app.get("/admin/stats", response_class=HTMLResponse, include_in_schema=False)
    async def admin_stats() -> str:
        return (Path(__file__).resolve().parent / "admin_stats.html").read_text(encoding="utf-8")

    @app.get("/admin/stats.json", include_in_schema=False)
    async def admin_stats_json(recent: int = 50) -> dict:
        return MONITOR.snapshot(recent=max(1, min(recent, 500)))

    return app


# Strong languages (en, ar, fr, es, ru, tr...) are read and written by the model itself; languages where
# models are weak go through a translator via English (machine translation is strongest paired with English).
DEFAULT_PIVOT_LANGUAGES = "sw,am,zu,ky,af"


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


def llm_provider() -> str:
    explicit = os.environ.get("LLM_PROVIDER")
    if explicit:
        return explicit
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    if os.environ.get("DEEPSEEK_API_KEY"):
        return "deepseek"
    return "fake"


def build_llm(kb: InMemoryKB):
    """Returns (llm, translator or None)."""
    provider = llm_provider()
    if provider == "fake":
        log.warning("Using FakeLLM: keyword NLU and template answers, not for production")
        return FakeLLM(), None
    if provider == "deepseek":
        from .core.deepseek_llm import DEFAULT_BASE_URL, DEFAULT_MODEL as DS_MODEL, DeepSeekLLM, DeepSeekTranslator

        key = os.environ["DEEPSEEK_API_KEY"]
        base = os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
        model = os.environ.get("DEEPSEEK_MODEL", DS_MODEL)
        return (DeepSeekLLM(key, kb.document(), model=model, base_url=base),
                DeepSeekTranslator(key, model=model, base_url=base))
    if provider != "claude":
        raise ValueError(f"unknown LLM_PROVIDER {provider!r}")
    from anthropic import AsyncAnthropic

    from .core.claude_llm import DEFAULT_MODEL, ClaudeConfig, ClaudeLLM, ClaudeTranslator

    effort = os.environ.get("CLAUDE_EFFORT", "low")
    cfg = ClaudeConfig(
        analyze_model=os.environ.get("CLAUDE_ANALYZE_MODEL", DEFAULT_MODEL),
        compose_model=os.environ.get("CLAUDE_COMPOSE_MODEL", DEFAULT_MODEL),
        effort=None if effort in ("", "none") else effort,
        cache_ttl=os.environ.get("CLAUDE_CACHE_TTL") or None,
        fallbacks=_env_bool("CLAUDE_FALLBACKS", False),
    )
    client = AsyncAnthropic()
    return ClaudeLLM(client, kb.document(), cfg), ClaudeTranslator(client, cfg=cfg)


def build_engine(kb: InMemoryKB, llm=None, translator=None, personas: PersonaRegistry | None = None) -> Engine:
    if llm is None:
        llm, translator = build_llm(kb)
    policy = LanguagePolicy.from_env(os.environ.get("PIVOT_LANGUAGES", DEFAULT_PIVOT_LANGUAGES),
                                     os.environ.get("PIVOT_TARGET", "en"))
    if policy.modes and translator is None:
        log.info("no translator (fake LLM): every language is answered natively")
        policy = LanguagePolicy()
    if os.environ.get("L1_ONLY_AUTHORIZED", "1").strip() == "0":
        log.warning("L1_ONLY_AUTHORIZED=0 in .env is no longer used: players without a user ID never go to L1")
    memory_hours = float(os.environ.get("CONTACT_MEMORY_HOURS", "0"))
    config = EngineConfig(
        payment_silence_seconds=float(os.environ.get("PAYMENT_SILENCE_SECONDS", "0")),
        markdown=_env_bool("BOT_MARKDOWN", False),
        risk_escalates=_env_bool("RISK_ESCALATES", True),
        l1_only_authorized=not _env_bool("TEST_L1_GUESTS", False),
    )
    llm, translator = _private(llm, translator)
    from .storage import RedisBudget, RedisStore, RedisVault, redis_client

    redis = redis_client()
    store = RedisStore(redis) if redis is not None else InMemoryStore()
    budget = RedisBudget(redis=redis) if redis is not None else InMemoryBudget()
    engine = Engine(
        llm=llm,
        kb=kb,
        personas=personas or PersonaRegistry.from_file(),
        store=store,
        config=config,
        budget=budget,
        translator=translator,
        language_policy=policy,
        contact_memory=ContactMemory(memory_hours * 3600) if memory_hours > 0 else None,
    )
    if _NER is not None and getattr(getattr(llm, "finder", None), "ner", None) is _NER:
        engine.warmups.append(_NER.wait_ready)
    if redis is not None:
        from .storage import RedisReceipts

        engine.receipts = RedisReceipts(redis)
        log.info("state in redis: dialogues, escalation budget%s", ", privacy vault" if _REDACTOR else "")
        engine.warmups.append(budget.load)
        if _REDACTOR is not None:
            engine.warmups.append(RedisVault(redis, _REDACTOR).load)
    else:
        log.info("state in memory (REDIS_URL not set): dialogues are lost on restart")
    return engine


_REDACTOR = None
_LOCAL = None
_NER = None


def _private(llm, translator):
    """PRIVACY=1 (default): personal data is masked before anything goes to the external model."""
    global _REDACTOR, _LOCAL, _NER
    if not _env_bool("PRIVACY", True) or isinstance(llm, FakeLLM):
        return llm, translator
    from .privacy import PrivateLLM, PrivateTranslator, Redactor
    from .privacy.local_model import LocalModel
    from .privacy.ner import NerDetector

    _REDACTOR = _REDACTOR or Redactor()
    _LOCAL = _LOCAL or LocalModel.from_env()
    _NER = _NER or NerDetector.from_env()  # PRIVACY_NER=1 (default): names / addresses / documents on CPU
    if _NER is not None:
        _NER.start()  # models load in the background (~5 s); the first event waits for them (warmup)
    local_text = _env_bool("PRIVACY_LOCAL_TEXT", True) and _LOCAL is not None
    log.info("privacy gateway on; local NER on CPU: %s; local model: %s; names/addresses by the local model: %s",
             "on" if _NER else "off (PRIVACY_NER=0)",
             _LOCAL.model if _LOCAL else "none (screenshots: OCR)", local_text)
    private = PrivateLLM(llm, _REDACTOR, _LOCAL, local_text=local_text, ner=_NER)
    MONITOR.privacy_info = _privacy_info
    return (private,
            PrivateTranslator(translator, _REDACTOR, finder=private.finder) if translator is not None else None)


_MEDIA_READER = None


def _privacy_info() -> dict:
    """Privacy gateway status for /admin/stats: which detectors work right now."""
    ner = None
    if _NER is not None:
        st = _NER.stats
        ner = {"ready": _NER.ready, "backends": list(st.backends), "load_ms": round(st.load_ms),
               "rss_mb": round(st.rss_mb_after_load), "timeout_ms": round(_NER.timeout * 1000),
               "calls": st.calls, "timeouts": st.timeouts, "errors": st.errors,
               "avg_ms": round(st.total_ms / st.calls, 1) if st.calls else None, "max_ms": round(st.max_ms, 1)}
    return {"enabled": _REDACTOR is not None, "ner": ner,
            "local_model": getattr(_LOCAL, "model", None),
            "local_text": _env_bool("PRIVACY_LOCAL_TEXT", True) and _LOCAL is not None,
            "attachments": _MEDIA_READER}


def attach_media_reader(engine: Engine, consultant) -> None:
    """Screenshots are read on this server: by the local vision model if LOCAL_LLM_URL is set, else by OCR."""
    if _REDACTOR is None or not _env_bool("PRIVACY_READ_IMAGES", True):
        return
    from .privacy import MediaReader, OcrReader

    reader = _LOCAL if _LOCAL is not None else OcrReader() if OcrReader.available() else None
    if reader is None:
        log.info("screenshots are not read (no local model and no tesseract)")
        return
    if reader is not _LOCAL:
        from .privacy import rapid

        rapid.available()  # imports OpenCV + ONNX Runtime now: on the first screenshot it would hold up the webhook
    log.info("screenshots are read locally by %s", type(reader).__name__)
    global _MEDIA_READER
    _MEDIA_READER = "local model" if reader is _LOCAL else "ocr"
    engine.media_reader = MediaReader(consultant, reader, image_size=os.environ.get("MEDIA_IMAGE_SIZE") or None,
                                      ner=_NER)


def setup_logging() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def build_consultant() -> HttpConsultantClient:
    token = os.environ.get("CONSULTANT_BOT_TOKEN", "").strip()
    if not token:  # without it the bot would accept chats and never answer; not running = the chats go to operators
        raise RuntimeError("CONSULTANT_BOT_TOKEN is empty: copy the token from the bot card in the Consultant office")
    address = os.environ.get("CONSULTANT_API_URL", "").strip()
    if address and "{token}" not in address:
        raise RuntimeError("CONSULTANT_API_URL must contain {token}, e.g. https://host/chatbot/{token}/messages")
    if not address:
        address = os.environ.get("CONSULTANT_BASE_URL", "").strip() or "https://cons-suph.top"
    client = HttpConsultantClient(address, token)
    log.info("Consultant API: %s", api_root(address, "***"))
    return client


def create_app() -> FastAPI:
    setup_logging()
    client = build_consultant()
    kb = InMemoryKB.from_path(Path(os.environ.get("KB_PATH", DATA / "kb.md")))
    engine = build_engine(kb)
    dispatcher = Dispatcher(
        engine, client,
        debounce_seconds=float(os.environ.get("DEBOUNCE_SECONDS", "2.0")),
        fragment_debounce_seconds=float(os.environ.get("FRAGMENT_DEBOUNCE_SECONDS", "5.0")),
        fetch_history=_env_bool("FETCH_HISTORY", True),
        greeting_wait=float(os.environ.get("GREETING_WAIT_SECONDS", "1.0")),
    )
    if _REDACTOR is not None:
        engine.restore = _REDACTOR.restore
    attach_media_reader(engine, client)
    app = build_app(dispatcher, os.environ.get("WEBHOOK_SECRET") or None)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await dispatcher.drain()
        await client.aclose()

    app.router.lifespan_context = lifespan
    return app

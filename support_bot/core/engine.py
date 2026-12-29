"""Dialogue engine: deterministic policy around the LLM.

One turn = (several glued user messages) -> analyze (LLM, strict JSON) ->
policy (this file, plain code) -> compose (LLM) -> fact check (guard.py) ->
actions for the platform adapter.

What the code decides (never the model):
  ТЗ 8    reply language (switch only on a confident detection, see below)
  ТЗ 10   persona from the GEO pool, fixed per dialogue, introduces itself once
  ТЗ 13   "call an operator" is not an escalation by itself
  ТЗ 14.3 group A: counters PER PROBLEM; only failure signals count as an
          attempt (not helped / not understood / repeat / dissatisfied /
          operator request). Answering a clarifying question is progress.
          The 6th failure (= 5 unsuccessful attempts were made) -> L1.
  ТЗ 14.4 group B: waiting time as a range; ambiguous around 24h -> ask once
          more; > 24h -> collect payment details (dialogue 4) -> L1;
          < 24h -> standard terms, never escalated; time question not
          answered twice or silence after it -> L1
  ТЗ 14.5 group D and off-topic never escalate; aggression is a tone, not a
          topic; an actual complaint goes to the complaint rules
  ТЗ 14.6 category above its target escalation share -> extra attempts
  ТЗ 16   "did that solve your question?" -> goodbye -> resolve
  (extra) responsible gaming / self-harm signals -> caring reply + L1 at once
  retest 2.12: L1 only for a logged-in player (a user ID from the platform); a guest gets the answer from the
          bot itself (payments: log in and ask again; risk: block@ava.bet and self-exclusion)
"""
from __future__ import annotations

import asyncio
import copy
import datetime as dt
import json
import logging
import re
from pathlib import Path
from dataclasses import dataclass, field, replace
from zoneinfo import ZoneInfo

from .actions import HandOff, NoteToOperator, Option, Outcome, Resolve, Say, SetLanguage
from .budget import EscalationBudget
from .catalog import BY_KEY, CATEGORIES, COMPLAINT, EscalationGroup, never_escalates, resolve_variant
from .guard import GuardResult, amounts_not_in, check_reply, promises_handoff
from ..monitoring import note
from .kb import KnowledgeBase
from .language import DEFAULT_LANGUAGE, fits_script, language_by_script, normalize, script_of
from .llm import (
    FAILURE_SIGNALS,
    LLM,
    Analysis,
    AnalyzeRequest,
    Composed,
    ComposeRequest,
    ASKS_METHODS,
    detect_category,
    Media,
    Task,
    Turn,
)
from . import playbook
from .personas import PersonaRegistry
from .receipts import InMemoryReceipts
from .reply_format import AFFILIATE_MANAGER, AGENT_BOT, PAYMENT_BOT, telegram_links, tidy
from .state import UNKNOWN_ISSUE, own_key, ContactMemory, Dialogue, DialogueStore, Issue, PaymentCase
from .timeparse import (
    COUNTRY_TZ,
    ZONE_DISPUTED,
    date_in_text,
    date_without_clock,
    hours_since,
    local_time_in_text,
    moment,
    moment_in_text,
    utc_offset_minutes,
    when_from_receipt,
)
from .translation import LanguagePolicy, NoTranslator, Translator
from .wallets import WalletCheck, check_wallet, load_formats

log = logging.getLogger(__name__)

GREETING = (
    "Welcome to AvaBet! 👋 I'll be happy to help you with any questions 😊\n"
    "Please choose a category below or type your question."
)

WAIT_OPTIONS = (
    (Option("wait:lt2", "< 2 hours"), 1.0),
    (Option("wait:2to24", "2-24 hours"), 12.0),
    (Option("wait:gt24", "> 24 hours"), 25.0),
)
# Retest 18.12 п.2: the third way to ask the waiting time - the day of the payment. "Yesterday" is 0-48 h: the hour is
# then asked once (CLARIFY_WAIT_TIME), "Earlier" is over 24 h.
WAIT_DAY_OPTIONS = (
    (Option("wait:today", "Today"), {"days_ago": 0}),
    (Option("wait:yesterday", "Yesterday"), {"days_ago": 1}),
    (Option("wait:earlier", "Earlier"), 48.0),
)
CONFIRM_OPTIONS = (Option("confirm:yes", "Yes"), Option("confirm:no", "No"))
# Test review п.18/22: the most frequent requests. (id, English label, category, sub-question)
TOP_REQUESTS = (
    ("top:deposit_missing", "Deposit not received", "deposit", "Deposit not received"),
    ("top:how_deposit", "How to top up", "deposit", "How to make deposit?"),
    ("top:payment_status", "Payment request status", "deposit", "Payment request status"),
    ("top:withdrawal_missing", "Withdrawal not received", "withdrawal", "Withdrawal not received"),
    ("top:login", "Can't log in", "account", "Login issues"),
    ("top:bonus", "Bonuses & promo codes", "bonuses", "Bonuses and promo codes"),
)
TOP_BY_ID = {t[0]: t for t in TOP_REQUESTS}
GREETING_TOPICS = ("top:deposit_missing", "top:withdrawal_missing", "top:login")
PAYMENT_KIND_OPTIONS = (Option("pay:failed", "Payment failed"), Option("pay:charged", "Charged, not on balance"))
OTHER_METHOD = "Other method"
# Answer to "failed with an error, or charged but not credited?" in the user's words (ru/en/ar/fr/es/tr/sw).
_NOT_CHARGED = re.compile(
    r"(\bnot|n'?t|\bnever|\bno money( was)?)\s+(been\s+|get\s+)?(charg|deduct|debit|taken|withdrawn)|money (was|is) not "
    r"(charg|deduct|taken)|не\s+(был[аио]?\s+)?(списал|списан|сняли|снял|ушли|ушл)|ничего не (списал|сняли|ушло)|"
    r"ما\s*(ات|ان)?خصم|متخصمش|ماتخصمش|ما اتخصمتش|لم\s+(يتم\s+)?(خصم|يخصم|تخصم|يسحب)|"
    r"pas (été )?(prélev|débit)|no (me )?(cobr|descont)|kesilmedi|çekilmedi|haija(katwa|tolewa)", re.I)
_CHARGED = re.compile(
    r"(?<![^\W\d_])charg|deduct|debited|taken from|left my|withdrawn from|списал|списан|сняли|сняли|снято|ушли|"
    r"خصم|اتخصم|انخصم|اتسحب|راحت الفلوس|prélev|débit|cobrad|descontad|kesildi|çekildi|imekatwa|zimekatwa", re.I)
_PAY_ERROR = re.compile(
    r"error|fail|declin|reject|did ?n[o']t go through|not go through|ошибк|отклон|не прош|неуспеш|не удал|"
    r"خطأ|خطا|فشل|مرفوض|رفض|erreur|échou|refus|rechaz|fall[oó]|hata|başarısız|reddedil|imeshindwa|hitilafu", re.I)
# KB query for "the payment failed with an error" (the KB is in Russian)
FAILED_PAYMENT_KB = {
    "deposit": "Почему карта отклоняется при пополнении? Я не могу пополнить счет. платеж отклонен ошибка платежа",
    "withdrawal": "Почему вывод отменен? вывод отклонен ошибка вывода",
}
# Tasks whose buttons are set by the system only (or none): a model button there would answer another question.
BROKEN_CHAR = "\ufffd"  # U+FFFD, what is left of a character the model could not encode
SYSTEM_BUTTONS_ONLY = {Task.COLLECT_PAYMENT_DETAILS, Task.ASK_WAIT_TIME, Task.CLARIFY_WAIT_TIME,
                       Task.CLARIFY_PAYMENT_KIND, Task.ASK_RESOLVED, Task.CLARIFY_PAYMENT_TOPIC,
                       Task.MEDIA_UNREADABLE}
# Retest 30.11 п.8: deposit or withdrawal in the user's own words (not in the "[attached ...]" descriptions)
_DEPOSIT_WORDS = re.compile(
    r"deposit|top ?up|topped|إيداع|ايداع|الايداع|الإيداع|شحن|اشحن|شحنت|dépôt|déposé|recharg|depósito|депозит|"
    r"пополн|yatırım|weka (?:pesa|amana)", re.I)
_WITHDRAW_WORDS = re.compile(
    r"withdraw|payout|cash ?out|سحب|اسحب|سحبت|مسحوب|retrait|retir|вывод|вывести|вывел|çekim|kutoa pesa", re.I)
# Retest 30.11 п.11: "the deposit did not come" in the Egyptian dialect. Retest 2.12 п.8: "الفلوس مجتش" (the money
# did not come) says neither deposit nor withdrawal: it is no longer read as a deposit, the engine asks
_DEPOSIT_MISSING = re.compile(
    r"(?:ال)?[اإأ]يداع\s*(?:بتاعي\s*)?(?:لسه\s*|لسة\s*|ليسه\s*)?(?:مجاش|ماجاش|مجاتش|ما\s*جاش|موصلش|ماوصلش|ما\s*وصلش|"
    r"منزلش|ما\s*نزلش|لم يصل|ما وصل|مش واصل|مش نازل|مظهرش|ما ظهرش)|"
    r"(?:ال)?شحن\s*(?:لسه\s*)?(?:مجاش|منزلش|موصلش|ما\s*وصلش)", re.I)
_NOT_ARRIVED_WORDS = re.compile(
    r"not (?:yet )?(?:arriv|receiv|credit|come|reach)|did ?n[o']t (?:arrive|come|get|reach)|haven'?t (?:got|received)|"
    r"не (?:пришл|пришел|пришёл|поступ|зачисл|дошл)|مجتش|مجاش|مجاتيش|موصلتش|موصلش|منزلتش|منزلش|لم (?:تصل|يصل)|"
    r"pas (?:reçu|arrivé|crédité)|no (?:me )?(?:lleg|ha llegado)|haija(?:fika|ingia)", re.I)
# Retest 30.11 п.9: the text asks for a file -> the buttons about the waiting time do not fit under it
_ASKS_FILE = re.compile(
    r"(?:send|attach|share|upload|provide)\b.{0,60}\b(?:screenshot|receipt|photo|sms|file|picture|image)|"
    r"(?:пришлите|отправьте|прикрепите|скиньте|пришли|отправь).{0,60}(?:чек|скрин|фото|смс|sms|файл|снимок)|"
    r"(?:ابعت|ابعتلي|ابعتلنا|ارسل|أرسل|ارسال|إرسال|بعت|ترسل|تبعت).{0,60}(?:صورة|سكرين|اسكرين|إيصال|ايصال|رسالة|الرسالة|"
    r"لقطة)|(?:envoy|partag|joign).{0,60}(?:capture|reçu|photo|sms|fichier)|(?:tuma).{0,60}(?:picha|ujumbe|risiti)",
    re.I | re.S)
# Test review п.4: the bot never offers "operator" / "supervisor" buttons itself.
_OPERATOR_LABEL = re.compile(
    r"operat|supervis|оператор|супервайз|сотрудник|живой человек|human|real person|مشرف|موظف|opérateur|"
    r"superviseur|humano|operador|operatör|yetkili|temsilci|msimamizi|mhudumu", re.I)
# Retest п.1: "800 pounds", "1000 EGP" - amount variants are never offered as buttons.
_AMOUNT_LABEL = re.compile(r"\d[\d\s.,]*\s*(egp|ngn|kes|kgs|tzs|zmw|ghs|xof|cdf|ars|usd|usdt|eur|gbp|£|\$|€|₦|"
                           r"фунт|сом|руб|naira|pounds?|shillings?|cedis?|kwacha|pesos?|جنيه|ج\.م)", re.I)
# Retest 2.12 п.9: "choose from the buttons below" when there are no buttons under the message
_BUTTON_REF = re.compile(
    r"\s*👇?\s*(?:(?:please\s+)?(?:choose|select|pick|tap|use)\b[^.?!\n]{0,40}?\bbuttons?\b(?:\s+below)?|"
    r"(?:выберите|нажмите|воспользуйтесь)[^.?!\n]{0,40}?кнопк\w*(?:\s+ниже)?|"
    r"(?:اختر|اختار|اختاري|اضغط|إضغط|استخدم)[^.?!؟\n]{0,40}?(?:الأزرار|الازرار|الزر|زر|الخيارات|الاختيارات|"
    r"الإختيارات|الخيار)(?:\s+(?:بالأسفل|بالاسفل|أدناه|ادناه|تحت|اللي تحت))?|"
    # retest 11.12 п.9: "choose one of the options below" / "выберите один из вариантов ниже"
    r"(?:please\s+)?(?:choose|select|pick|tap)\s+(?:one of\s+)?the\s+options?\s+below|"
    r"(?:выберите|нажмите)\s+(?:один из\s+)?вариант\w*\s+ниже|"
    r"(?:choisissez|sélectionnez)\s+(?:une des\s+)?options?\s+ci-dessous|"
    r"(?:choisissez|sélectionnez|appuyez|utilisez)[^.?!\n]{0,40}?boutons?(?:\s+ci-dessous)?|"
    r"(?:chagua|bonyeza)[^.?!\n]{0,40}?vitufe(?:\s+(?:hapa\s+)?chini)?)\s*[.!:]?\s*👇?", re.I)
# retest 11.12 п.9: "اختَر من الأزرار" - the vowel marks hide the words from the check above
_TASHKEEL = re.compile("[\u064b-\u0652\u0670\u0640]")
# retest 11.12 п.9: a template button of the model ("المبلغ كذا" = "the amount is such-and-such") instead of a question
_PLACEHOLDER = re.compile(r"كذا|كذه|فلان|\bX{2,}\b|\bx{3,}\b|_{2,}|\.\.\.|…|\[|\]|<|>|такой-то|такая-то|такую-то|"
                          r"такое-то|N сом|\bN\b\s*(?:EGP|ARS|KGS|XOF)", re.I)
_WALLET_NOT = re.compile(r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}:\d{2}")
_CHANNEL = re.compile(r"@|t\.me/|telegram|телеграм|تيليجرام|تلغرام|e-?mail|почт|البريد", re.I)
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
CYRILLIC_LANGUAGES = {"ru", "ky", "uk", "kk", "be", "bg", "sr", "mk", "tg", "mn"}
_MARKDOWN = re.compile(r"\*\*(.+?)\*\*|__(.+?)__", re.S)
_SENTENCE_END = re.compile(r"(?<=[.!…。])\s+|\n+")
DATA = Path(__file__).resolve().parents[1] / "data"
# The greeting and the 12 category buttons in the languages of ТЗ 8.1 (labels up to 20 characters, Consultant's limit)
GREETINGS: dict[str, dict] = json.loads((DATA / "greetings.json").read_text(encoding="utf-8"))
GREETING_TIMEOUT = 4.0  # seconds for the model to name the language of the first message


def _mixed_with_russian(text: str) -> bool:
    """Retest п.7: Russian words inside a reply in another language ("القائمة - Разное - Promo - Промокоды")."""
    cyr = len(_CYRILLIC.findall(text))
    other = len(re.findall(r"[^\W\d_]", text)) - cyr
    return cyr > 0 and other >= 4


def _without_last_question(text: str) -> str:
    """The text without the question(s) at its end; a text that is only a question stays."""
    while True:
        sentences = [x.strip() for x in _split_sentences(text) if x.strip()]
        if len(sentences) < 2 or not sentences[-1].endswith(("?", "؟")):
            return text
        text = text[:text.rfind(sentences[-1])].rstrip()


def _split_sentences(text: str) -> list[str]:
    return _SENTENCE_END.split(text)


def load_payment_methods(path: Path = DATA / "payment_methods.json") -> dict[str, list[str]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {geo.upper(): list(v.get("deposit", [])) for geo, v in raw.get("geo", {}).items()}
# "Complain about operator" / "File a complaint" live under Contacts (group D) but are complaints (14.1).
COMPLAINT_SUBQUESTIONS = {("contacts", 3), ("contacts", 4)}
PAYMENT_KINDS = ("deposit", "withdrawal")
UNLIMITED = 10**9
FALLBACK_TEXTS = {
    Task.ANSWER: "Could you tell me a bit more about your question?",
    Task.HANDOFF: "I'm passing your request to a support colleague, they will continue in this chat.",
    Task.RISK_SUPPORT: "Thank you for telling me. A support colleague will join this chat now to help you.",
    Task.GREET: "Hello! How can I help you?",
    Task.RESPONSIBLE_GAMING: "Please don't try to win losses back with a new deposit. You can set limits or a "
                             "self-exclusion in the Responsible Gaming section of your profile.",
    Task.CLARIFY_PAYMENT_KIND: "Did the payment fail with an error, or was the money charged but not credited?",
    Task.ACCOUNT_NUMBER: "Thank you! What is your question about this account?",
    Task.ASK_WAIT_TIME: "How much time has passed since the payment?",
    Task.CLARIFY_WAIT_TIME: "Roughly how many hours have passed since the payment?",
    Task.ASK_RESOLVED: "Did that solve your question?",
    Task.GOODBYE: "Glad I could help! Write any time if you have other questions.",
    Task.COLLECT_PAYMENT_DETAILS: "Could you share the payment details: method, amount and time?",
    Task.MEDIA_UNREADABLE: "The file did not open. Could you send it again as a screenshot or photo, or describe "
                           "the problem in text?",
    Task.CLARIFY_PAYMENT_TOPIC: "Is it about a deposit or a withdrawal?",
    Task.CONFIRM_RECEIPT: "Is that what your receipt shows?",
    Task.RISK_GUEST: "Thank you for telling me. You can block your account or take a break: write to block@ava.bet "
                     "from the e-mail of your account. Limits and self-exclusion are also in the Responsible Gaming "
                     "section of your profile.",
}


@dataclass(frozen=True)
class IncomingMessage:
    chat_id: str
    text: str | None = None
    media: tuple[Media, ...] = ()
    variant_id: str | None = None  # button / row click
    message_id: int | None = None
    conversation_id: str | None = None
    language_code: str | None = None
    country: str | None = None
    timezone: str | None = None
    channel: str | None = None
    client_id: str | None = None


@dataclass(frozen=True)
class PlatformMessage:
    """A message from the platform's chat history (Consultant GET /chats/{id}/messages)."""
    id: int | None
    text: str
    from_id: str | None  # None = the client; otherwise an operator or the bot itself
    created_at: str | None = None


@dataclass
class EngineConfig:
    max_attempts: int = 5  # group A, ТЗ 14.3
    complaint_attempts: int = 5  # test review п.1: complaints go through the normal cycle, no early L1
    extra_attempts_over_budget: int = 2  # ТЗ 14.6
    payment_threshold_hours: float = 24.0  # group B, ТЗ 14.4
    max_unanswered_wait: int = 5  # retest 18.12 п.2 (ТЗ п.13, 14.3): up to 5 different questions, then L1
    usual_payment_hours: dict = field(default_factory=lambda: {"deposit": 24.0})  # test review п.3: one term, 24h
    payment_silence_seconds: float = 0.0  # test review п.2: silence is not a reason for L1 (the timer is off)
    # test review «Какие данные бот собирает по платежам»: at most 4 questions, amount and time asked together
    payment_detail_groups: tuple[tuple[str, ...], ...] = (("method",), ("amount", "paid_at"), ("wallet",),
                                                          ("receipt",))
    markdown: bool = False  # test review п.16: Consultant shows "**" as is -> plain text
    payment_methods: dict = field(default_factory=load_payment_methods)  # GEO -> methods (Google sheet)
    wallet_formats: dict = field(default_factory=load_formats)  # retest 11.12 п.5: digits of a wallet number
    wallet_retries: int = 3  # a wallet number in a wrong format is asked again this many times, then L1 without it
    risk_escalates: bool = True  # explicit addiction / self-exclusion / self-harm -> L1 at once (test review п.1)
    # Retest 2.12: L1 only for a logged-in player (Consultant sends his user ID as client.id); a guest is
    # answered by the bot only, no scenario ends with a hand-off
    l1_only_authorized: bool = True
    resolve_after_seconds: int | None = None
    history_limit: int = 30
    fact_check: bool = True


@dataclass
class TurnResult:
    outcome: Outcome
    dialogue: Dialogue | None  # the new state; commit only if the result is actually sent

    @property
    def silence_timeout(self) -> float | None:
        return self.outcome.silence_timeout


@dataclass
class _Ctx:
    d: Dialogue
    text: str  # what the model reads (in the pivot language in pivot mode)
    media: tuple[Media, ...]
    reply_to: int | None
    analysis: Analysis
    pivot: bool = False
    out: Outcome = field(default_factory=Outcome)
    kind_answer: str | None = None  # "failed" / "charged": a click on the buttons of CLARIFY_PAYMENT_KIND
    corrected: bool = False  # the user corrected the bot's idea of the time (zone / hours): apologise, recount
    not_receipt: bool = False  # files were attached, read on the server, and none has payment text on it
    seen: tuple = ()  # what the server read in the attached files (privacy.media.Seen), retest 30.11
    media_read: bool = False  # the files went through the server reader (MediaReader)
    ask_topic: bool = False  # retest 30.11 п.8: a receipt, and neither the words nor the receipt say which kind
    bad_wallet: tuple | None = None  # (what the player wrote, WalletCheck): not a number of the method (11.12 п.5)
    play: str | None = None  # retest 2.12: a wording from the table with a fixed answer (playbook.py)
    play_forced: bool = False  # ...chosen with a button (always played, whatever the bot was waiting for)
    words: str = ""  # the user's own words of this turn (not the "[attached ...]" lines)


class Engine:
    def __init__(
        self,
        llm: LLM,
        kb: KnowledgeBase,
        personas: PersonaRegistry,
        store: DialogueStore,
        config: EngineConfig | None = None,
        *,
        budget: EscalationBudget | None = None,
        translator: Translator | None = None,
        language_policy: LanguagePolicy | None = None,
        contact_memory: ContactMemory | None = None,
        clock=None,
        media_reader=None,
    ):
        self.llm = llm
        self.kb = kb
        self.personas = personas
        self.store = store
        self.cfg = config or EngineConfig()
        self.budget = budget
        self.translator = translator or NoTranslator()
        self.policy = language_policy or LanguagePolicy()
        self.memory = contact_memory
        self.media_reader = media_reader  # privacy.MediaReader: screenshots read by the LOCAL model only
        self.receipts = InMemoryReceipts()  # receipts already sent in other chats (hashes only); Redis in app.py
        self.warmups: list = []  # async callables run once before the first event (load state from Redis)
        self._warm = False
        self._clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))

    # ------------------------------------------------------------ lifecycle

    async def ready(self) -> None:
        if self._warm:
            return
        self._warm = True
        for fn in self.warmups:
            try:
                await fn()
            except Exception as exc:  # noqa: BLE001 - the bot must answer even if Redis is down at start
                log.error("warm-up %s failed: %s", getattr(fn, "__qualname__", fn), exc)

    async def start_dialogue(self, chat_id: str, conversation_id: str | None = None,
                             first: list[IncomingMessage] | None = None) -> Outcome:
        """``first``: what the player wrote before the bot joined the chat. Live chat 29.12: «Привет» got the English
        greeting and buttons; now they are in the language of that message (nothing written yet: English, ТЗ 6)."""
        await self.ready()
        d = Dialogue(chat_id=chat_id, conversation_id=conversation_id)
        if self.memory:
            d.previous_contact = self.memory.recall(chat_id)
        language = DEFAULT_LANGUAGE
        if first:
            self._update_user_data(d, first)
            written = await self._first_language(d, first)
            d.language = written  # a click right after the greeting stays in this language
            language = written or d.platform_language or DEFAULT_LANGUAGE
        text, options = await self._greeting(language)
        d.remember_sent(text)
        await self.store.save(d)
        return Outcome().add(Say(text, options))

    async def _first_language(self, d: Dialogue, first: list[IncomingMessage]) -> str | None:
        """The language the player writes in, None if the message does not show it ("ok", a file)."""
        texts = [m.text.strip() for m in first if m.text and m.text.strip() and not m.variant_id]
        script = script_of(texts)
        if script is None:
            return None
        known = language_by_script(script, d.platform_language, _geo_language(d))
        if known and (script != "cyrillic" or known == "ru" and (d.country or "").upper() not in ("KG", "KZ")):
            return known
        # Latin letters, or Cyrillic that can also be Kyrgyz: a short request to the translator
        try:
            _, found = await asyncio.wait_for(
                self.translator.to_pivot("\n".join(texts), self.policy.pivot, d.platform_language), GREETING_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 - the greeting must not depend on the model
            log.warning("chat %s: language of the first message not detected: %r", d.chat_id, exc)
            found = None
        return language_by_script(script, found, known) if known else normalize(found)

    async def _greeting(self, language: str) -> tuple[str, tuple[Option, ...]]:
        options = tuple(Option(c.variant_id, c.label) for c in CATEGORIES)
        if language == DEFAULT_LANGUAGE:
            return GREETING, options
        ready = GREETINGS.get(language)
        if ready:
            return ready["text"], tuple(Option(c.variant_id, ready["labels"][c.key]) for c in CATEGORIES)
        try:  # a language without a prepared text
            out = await asyncio.wait_for(self.llm.localize([GREETING, *(o.label for o in options)], language),
                                         GREETING_TIMEOUT)
        except Exception as exc:  # noqa: BLE001
            log.warning("greeting not translated to %s: %r", language, exc)
            return GREETING, options
        if len(out) != len(options) + 1 or any(not x or BROKEN_CHAR in x for x in out):
            return GREETING, options
        return out[0], tuple(Option(o.id, x) for o, x in zip(options, out[1:]))

    async def end_dialogue(self, chat_id: str, reason: str | None = None) -> None:
        await self.ready()
        log.info("dialogue %s ended: %s", chat_id, reason)
        d = await self.store.get(chat_id)
        if d is not None:
            if self.budget and d.current and not d.handed_off and not d.closed:  # closed: recorded at "yes"
                self.budget.record(d.current, escalated=False)
            if self.memory and d.history:
                self.memory.remember(chat_id, self._contact_note(d, reason))
        await self.store.delete(chat_id)

    async def mark_unreachable(self, chat_id: str) -> None:
        """Consultant answered 403: we can no longer write to the chat."""
        d = await self.store.get(chat_id)
        if d:
            d.handed_off = True
            await self.store.save(d)

    async def commit(self, result: TurnResult) -> None:
        if result.dialogue is not None:
            await self.store.save(result.dialogue)

    # ------------------------------------------------------------- messages

    async def handle_messages(self, msgs: list[IncomingMessage],
                              platform_history: list[PlatformMessage] | None = None) -> Outcome:
        """run_turn + commit (callers that never discard a turn)."""
        result = await self.run_turn(msgs, platform_history)
        await self.commit(result)
        return result.outcome

    async def run_turn(self, msgs: list[IncomingMessage],
                       platform_history: list[PlatformMessage] | None = None) -> TurnResult:
        """Compute the reply to one or more consecutive user messages WITHOUT saving the state.

        The dispatcher commits only if no newer message arrived meanwhile; otherwise it
        throws the result away and recomputes with all messages (one answer, counted once).
        """
        if not msgs:
            return TurnResult(Outcome(), None)
        await self.ready()
        last = msgs[-1]
        stored = await self.store.get(last.chat_id)
        d = copy.deepcopy(stored) if stored is not None else None
        if d is None:  # no SetChat seen (e.g. restart) - start a dialogue silently
            d = Dialogue(chat_id=last.chat_id, conversation_id=last.conversation_id)
            if self.memory:
                d.previous_contact = self.memory.recall(last.chat_id)
        if not d.active:
            return TurnResult(Outcome(), None)

        self._update_user_data(d, msgs)
        if platform_history:
            self._sync_platform_history(d, platform_history, {m.message_id for m in msgs})
            if d.operator_joined:
                log.info("chat %s: a live operator is in the chat, the bot steps back", d.chat_id)
                return TurnResult(Outcome(), d)

        texts = [m.text.strip() for m in msgs if m.text and m.text.strip()]
        media = tuple(x for m in msgs for x in m.media)
        variant = next((m.variant_id for m in reversed(msgs) if m.variant_id), None)
        typed_text = "\n".join(texts)

        forced: dict = {}
        if variant:
            forced = self._parse_variant(variant, d)
            if "show_category" in forced:
                out = await self._show_category(d, forced["show_category"])
                return TurnResult(out, d)

        text = forced.get("question") or forced.get("label") or typed_text
        script = script_of(texts) if typed_text and not variant else None
        current_lang = language_by_script(script, d.language, d.platform_language, _geo_language(d)) \
            or d.language or d.platform_language
        pivot = bool(text) and (self.policy.translate_everything or self.policy.mode(current_lang) == "pivot")
        model_text, detected = text, None
        if pivot:
            model_text, detected = await self.translator.to_pivot(text, self.policy.pivot, current_lang)

        not_receipt = False
        seen: list = []
        user_words = "\n".join(filter(None, [text, model_text if pivot else None]))  # without the descriptions
        duplicate = None
        if media and self.media_reader is not None:
            seen = await self.media_reader.describe(media)
            for x in seen:  # the same transaction already sent in ANOTHER chat: an old / someone else's receipt
                key = getattr(x, "receipt_key", None)
                if key:
                    try:
                        duplicate = await self.receipts.check(key, d.chat_id) or duplicate
                    except Exception:  # noqa: BLE001 - Redis down: no duplicate check this time
                        log.warning("receipt duplicate check failed", exc_info=True)
            if seen:  # a redacted description, the picture itself never goes to the external model
                model_text = "\n".join(filter(None, [model_text, *(f"[attached {x}]" for x in seen)]))
            # every file was read and none of them has payment text (a cupcake photo): it is not the receipt
            opened = [x for x in seen if getattr(x, "opened", True)]
            not_receipt = (bool(opened) and len(opened) == len(media)
                           and not any(getattr(x, "unread", False) for x in opened)
                           and not any(getattr(x, "is_receipt_like", True) for x in opened))
        analysis = await self._analyze(AnalyzeRequest(
            text=model_text, media=media, history=tuple(d.history[-self.cfg.history_limit:]),
            current_category=d.issue.category if d.current else None, awaiting=d.awaiting,
            current_language=current_lang, now_local=self._now_local(d), previous_contact=d.previous_contact,
            asked_detail=(d.payment.details_asked[-1] if d.awaiting == "payment_details" and d.payment
                          and d.payment.details_asked else None),
            geo_methods=tuple(self._geo_methods(d)), timezone_known=self._tz(d) is not None,
        ))
        if pivot:
            analysis = replace(analysis, language=detected or current_lang, language_confident=detected is not None,
                               english_text=model_text)
            if detected == self.policy.pivot and not self.policy.translate_everything:
                pivot = False
        if (analysis.wait_hours is not None or analysis.payment_when) and not _time_in_words(user_words) and not (
                d.awaiting == "wait_time" and re.search(r"\d|[٠-٩]", user_words or "")):
            # retest 18.12 п.2: the model counted the waiting time from the date / time of a receipt (in the
            # [attached ...] line of this turn or of the history: the SMS «21:37» taken as 40 minutes ago after a
            # click on «Deposit»). Only the player's own words (or the buttons, applied below) give the time.
            analysis = replace(analysis, wait_hours=None, wait_hours_max=None, payment_when=None)
        analysis = self._apply_forced(analysis, forced)
        analysis, ask_topic = self._apply_media(analysis, d, user_words, tuple(seen), bool(media), forced)
        play = forced.get("play")
        if typed_text and not variant:
            play, analysis, pivot = self._wording(d, typed_text, user_words, analysis, pivot)
            if play in ("withdraw_declined", "how_withdraw") and any(
                    getattr(x, "kind", "") == "error_screen" for x in seen):
                # retest 8.12 п.4: "I can't withdraw" + the screen with the reason of the refusal: the screen is
                # the answer (document request...), not the general list of conditions
                play = None
                analysis = replace(analysis, category="withdrawal", understood=True, payment_issue=None,
                                   payment_unclear=False)

        if not play:
            play = self._program_play(d, "\n".join(filter(None, [text, model_text if pivot else None])), analysis, forced)
            if play and variant:
                forced = {**forced, "play": play}
        if typed_text and not variant and (play or playbook.is_question(user_words)):
            # 29.12 п.5.2.6: "How are rewards calculated?" got "Glad I could help": a question is never a goodbye
            analysis = replace(analysis, gratitude=False,
                               confirmation=None if analysis.confirmation == "yes" else analysis.confirmation,
                               signal="new_request" if analysis.signal == "closing" else analysis.signal)

        d.last_signal = analysis.signal
        ctx = _Ctx(d=d, text=model_text, media=media, reply_to=last.message_id, analysis=analysis, pivot=pivot,
                   kind_answer=forced.get("payment_kind"), not_receipt=not_receipt, seen=tuple(seen),
                   media_read=bool(media) and self.media_reader is not None, ask_topic=ask_topic,
                   play=play, play_forced=bool(forced.get("play")), words=user_words)
        self._remember_receipt(d, tuple(seen), media, duplicate)
        # an explicit "speak English" in Arabic letters is a request: the alphabet does not matter there
        self._update_language(ctx, from_text=bool(typed_text) and not variant, script=script,
                              asked=play == "language")
        if d.persona is None:
            d.persona = self.personas.assign(d.country)
        d.history.append(Turn("user", model_text or ("[file]" if media else "")))
        d.offered = {}

        await self._route(ctx)
        return TurnResult(ctx.out, d)

    async def _analyze(self, req: AnalyzeRequest) -> Analysis:
        try:
            return await self.llm.analyze(req)
        except Exception:  # the model / privacy layer failed: answer anyway, a neutral reading of the turn
            log.exception("analyze failed")
            return Analysis(language=None, language_confident=False, signal=None, understood=bool(req.text))

    async def on_silence(self, chat_id: str, asked_at: float | None) -> Outcome:
        """The user did not answer "how long ago?" (ТЗ 14.4: do not leave a payment case unattended)."""
        d = await self.store.get(chat_id)
        if d is None or not d.active or d.awaiting != "wait_time" or d.awaiting_since != asked_at:
            return Outcome()
        ctx = _Ctx(d=d, text="", media=(), reply_to=None, analysis=Analysis())
        await self._escalate(ctx, reason=f"{d.payment.kind if d.payment else 'payment'} not received, "
                                         "no answer about the waiting time")
        await self.store.save(d)
        return ctx.out

    # ---------------------------------------------------------------- policy

    async def _route(self, ctx: _Ctx) -> None:
        d, a = ctx.d, ctx.analysis

        # Safety first. Test review п.1: only explicit addiction / self-exclusion / self-harm goes to L1 at once;
        # complaints about losses and "deposit to win it back?" are answered by the bot.
        if a.risk in ("gambling_harm", "self_harm") and (self.cfg.risk_escalates or self._guest(d)):
            await self._escalate(ctx, reason=f"risk signal: {a.risk}", task=Task.RISK_SUPPORT)
            return
        if a.risk == "minor":
            d.switch_issue("rules")
            await self._say(ctx, Task.ANSWER, kb=self._kb("age restrictions minimum age", "rules"))
            return
        if a.account_closing and not a.risk:
            # Retest п.4: "عايز اقفل حسابي" is not an addiction: the block@ instruction from the KB, ask the reason.
            # L1 only if the user then speaks about addiction or asks for self-exclusion (the risk rule above).
            d.switch_issue("account")
            await self._say(ctx, Task.ANSWER, kb=self._kb("Как закрыть аккаунт", "account"),
                            facts=("the user wants to close the account: give the instruction from the KB (e-mail "
                                   "block@ava.bet from the e-mail of the account, with the account number and the "
                                   "reason), then gently ask why they want to close it. Do not talk about "
                                   "addiction and do not hand over",))
            return
        if a.chasing_losses:
            await self._say(ctx, Task.RESPONSIBLE_GAMING,
                            kb=self._kb("ответственная игра лимиты самоисключение", "rules"))
            return

        # ТЗ 16: closing the dialogue
        if d.awaiting == "confirmation":
            d.awaiting = None
            if a.confirmation == "yes" or (a.gratitude and not a.wants_operator and not a.category):
                await self._say(ctx, Task.GOODBYE)
                ctx.out.add(Resolve(self.cfg.resolve_after_seconds))
                d.closed = True
                if self.budget and d.current:
                    self.budget.record(d.current, escalated=False)
                return
            if a.confirmation == "no":
                ctx.analysis = a = replace(a, signal="not_helped")
        if self._is_closing(a) and d.current and d.issue.last_result in ("Full", "Partial"):
            d.awaiting = "confirmation"
            await self._say(ctx, Task.ASK_RESOLVED, options=CONFIRM_OPTIONS)
            return

        # Retest 2.12, the table of wordings: a fixed answer (and buttons) for the frequent requests
        prev_play, d.last_play = d.last_play, None
        if await self._play_followup(ctx, prev_play):
            return
        if self._guest(d) and (a.payment_unclear or ctx.play == "withdraw_declined"):
            # 29.12 п.3.2.2: any problem with a payment of a guest: log in and send the request again
            await self._guest_payment(ctx, "withdrawal" if ctx.play else
                                      a.category if a.category in PAYMENT_KINDS else d.current)
            return
        if ctx.play and (ctx.play_forced or d.awaiting not in ("wait_time", "payment_details")):
            await self._play(ctx)
            return

        # Test review п.19 / retest п.6: "my deposit failed" - an error, or charged but not credited? Ask first.
        # The answer (a button or typed words) decides: "failed with an error" gets the KB answer about failed
        # payments and NEVER the question about the time; only "charged, not credited" goes to group B.
        kind_answer = self._payment_kind_answer(ctx)
        if kind_answer == "failed":
            await self._failed_payment(ctx)
            return
        if kind_answer == "charged":
            if self._guest(d):  # retest 2.12: charged, not credited - without the account it cannot be checked
                await self._guest_payment(ctx, d.current if d.current in PAYMENT_KINDS else a.payment_issue)
                return
            ctx.analysis = a = self._charged_payment(ctx)
        elif d.awaiting == "payment_kind":
            d.awaiting = None
        kind = a.category if a.category in PAYMENT_KINDS else a.payment_issue or (
            d.current if d.current in PAYMENT_KINDS else "deposit")
        same_case = d.payment is not None and d.payment.kind == kind
        if a.payment_unclear and kind_answer is None and kind not in d.payment_kinds_asked \
                and not (same_case and (d.payment.over_threshold or d.payment.wait_hours is not None)):
            d.payment_kind_asked = True
            d.payment_kinds_asked.append(kind)
            d.switch_issue(kind)
            if same_case and d.payment.wait_hours is None:
                d.payment = None
            # "my deposit failed 3 hours ago": keep the time for the case the money was charged
            d.pending_wait = {k: v for k, v in (("wait_hours", a.wait_hours), ("wait_hours_max", a.wait_hours_max),
                                                ("payment_when", a.payment_when)) if v is not None}
            ctx.analysis = replace(a, payment_issue=None)
            self._await(d, "payment_kind")
            await self._say(ctx, Task.CLARIFY_PAYMENT_KIND, options=PAYMENT_KIND_OPTIONS)
            return

        # Retest 30.11 п.8: a receipt, "the money did not come", and nothing says whether it is a deposit or a
        # withdrawal: ask with two buttons instead of guessing (the receipt is kept for the case)
        if ctx.ask_topic and self._guest(d):  # retest 2.12: one answer for both kinds, nothing to ask
            await self._guest_payment(ctx, None)
            return
        if ctx.ask_topic:
            d.switch_issue(UNKNOWN_ISSUE)
            await self._say(ctx, Task.CLARIFY_PAYMENT_TOPIC, options=PAYMENT_TOPIC_OPTIONS)
            return

        # Retest 2.12: a guest's payment cannot be checked (no user ID): log in and send the request again
        if a.payment_issue and self._guest(d):
            await self._guest_payment(ctx, a.payment_issue)
            return

        # ТЗ 14.4: group B, payment cases
        if a.payment_issue and (d.payment is None or d.payment.kind != a.payment_issue):
            d.payment = PaymentCase(kind=a.payment_issue)
            d.switch_issue(a.payment_issue)
        if d.payment is not None and self._time_correction(ctx):
            a = ctx.analysis
        if self._in_payment_flow(d, a):
            await self._payment_flow(ctx)
            return

        # Off-topic and pure noise never count as attempts and never escalate.
        if a.off_topic and not a.category and not a.wants_operator:
            d.off_topic_count += 1
            await self._say(ctx, Task.OFF_TOPIC, options=self._ladder_options(d) if not d.current else ())
            return
        if a.account_number and not a.category and not a.wants_operator:  # п.20: only an account number
            d.account_number = a.account_number
            await self._say(ctx, Task.ACCOUNT_NUMBER, options=self._top_options(GREETING_TOPICS))
            return
        if self._is_noise(a) or (a.greeting and not (a.category or a.wants_operator or a.payment_issue)):
            d.noise_count += 1
            if d.noise_count == 1 and not d.current:  # п.18: a greeting gets a greeting, top topics as buttons
                await self._say(ctx, Task.GREET, options=self._top_options(GREETING_TOPICS))
            else:
                await self._say(ctx, Task.NUDGE, options=self._ladder_options(d) if not d.current else ())
            return

        # Retest п.3: "خدمة العملاء" / "customer service" is a request for a human, not the topic Contacts (group D,
        # no escalation): it must not move the dialogue there and restart the counter.
        if a.wants_operator and a.category == "contacts":
            ctx.analysis = a = replace(a, category=None,
                                       signal="dissatisfied" if a.signal == "new_request" else a.signal)

        # Retest 29.11 п.2: "какими способами пополнить счет?" is a deposit question even if the model missed it
        if self._asks_methods(ctx) and a.category != "deposit":
            ctx.analysis = a = replace(a, category="deposit", understood=True, asks_methods=True,
                                       signal="new_request" if d.current != "deposit" else a.signal)

        # Which problem is this about? (ТЗ 15.2 / test review п.21: only a NEW problem named by the user starts a
        # new cycle; "yes" / "no" / a short answer to the bot's question continues the current one)
        # Live chat 28.12: «OPERATOR» names no problem, a topic the model adds to it is its guess from the context.
        bare_operator = bool(a.wants_operator and a.category and a.category != d.current
                             and not (detect_category(ctx.words) or detect_category(ctx.text)))
        known = d.current not in (None, UNKNOWN_ISSUE)
        if bare_operator and (never_escalates(a.category) or known and a.signal != "new_request"):
            ctx.analysis = a = replace(a, category=None)  # stay with the problem (and its counter)
            bare_operator = False
        new_topic = a.category and a.category != d.current and (
            d.current in (None, UNKNOWN_ISSUE) or a.signal == "new_request" or a.category in d.issues
            or a.confirmation is None
            and a.signal not in ("progress", "not_helped", "repeat", "dissatisfied", "not_understood"))
        if new_topic:
            before = d.issue
            issue = d.switch_issue(a.category)
            if bare_operator and known and not never_escalates(before.key):
                issue.failures = max(issue.failures, before.failures)
        elif d.current is None:
            d.switch_issue(UNKNOWN_ISSUE)
        issue = d.issue
        if d.payment and issue.key != d.payment.kind and issue.key in PAYMENT_KINDS:
            d.payment = None
        d.awaiting = None

        # ТЗ 14.3 cycle: only failures count
        if self._is_failure(a):
            if issue.failures >= self._attempt_limit(d, issue):
                await self._escalate(ctx, reason=f"{issue.failures} unsuccessful attempts on '{issue.key}'")
                return
            issue.failures += 1
        issue.turns += 1

        if ctx.media and self._media_unreadable(ctx):
            await self._say(ctx, Task.MEDIA_UNREADABLE)
        elif a.wants_operator and issue.key == UNKNOWN_ISSUE:
            await self._say(ctx, Task.DEFLECT_OPERATOR, options=self._ladder_options(d))
        elif not a.understood and issue.key == UNKNOWN_ISSUE:
            await self._say(ctx, Task.CLARIFY_UNRECOGNIZED, options=self._ladder_options(d))
        elif self._asks_methods(ctx) and self._geo_methods(d):
            # Retest 29.11 п.2/п.3: the methods of the GEO are named and shown as buttons, as in the table (KG got
            # only "open the cashier", EG got a model button "أوري��ج كاش" for Orange Cash)
            await self._say(ctx, Task.ANSWER, kb=self._kb(ctx.text, issue.category), options=self._method_options(d))
        else:
            await self._say(ctx, Task.ANSWER, kb=self._kb(ctx.text, issue.category))

    # ------------------------------------------------------------ retest 2.12

    def _guest(self, d: Dialogue) -> bool:
        """A player who is not logged in: the platform sent no user ID, so L1 cannot see the account."""
        return self.cfg.l1_only_authorized and (d.client_id or "").strip().lower() in NO_USER_ID

    is_guest = _guest

    def _wording(self, d: Dialogue, typed: str, words: str, a: Analysis,
                 pivot: bool) -> tuple[str | None, Analysis, bool]:
        """The wordings of the table (playbook.py) in the player's own words: (play, analysis, pivot)."""
        lang = playbook.language_request(typed)
        if lang == playbook.NO_ENGLISH:  # "I don't speak English": the UI language or the language of the GEO
            guess = d.platform_language if d.platform_language not in (None, "en") else None
            lang = guess or playbook.COUNTRY_LANGUAGE.get((d.country or "").upper()) or lang
        if lang:
            a = replace(a, understood=True, noise=False, off_topic=False, greeting=False, wants_operator=False,
                        signal="progress" if a.signal in (None, "noise", "not_understood") else a.signal)
            if lang != playbook.NO_ENGLISH:
                a = replace(a, language=lang, language_confident=True)
                pivot = self.policy.translate_everything or self.policy.mode(lang) == "pivot"
            return "language", a, pivot
        play = playbook.match(words)
        if play:
            return play, replace(a, understood=True, noise=False, off_topic=False, greeting=False), pivot
        if playbook.CHECK_DEPOSIT.search(words) and not a.payment_unclear:
            # "تحقق من ايداعي" (check my deposit): the scenario of a deposit that did not arrive
            a = replace(a, category="deposit", payment_issue="deposit", understood=True, off_topic=False,
                        noise=False, greeting=False, signal="new_request" if d.current != "deposit" else "progress")
        return None, a, pivot

    async def _play(self, ctx: _Ctx) -> None:
        d, key = ctx.d, ctx.play
        assert key is not None
        note(f"play_{key}")
        if key == "email_done":
            d.awaiting = "confirmation"
            await self._say(ctx, Task.ASK_RESOLVED, options=CONFIRM_OPTIONS,
                            facts=("the user has confirmed the e-mail: say in one short phrase that it is done, then "
                                   "ask whether the question is resolved",))
            return
        play = playbook.PLAYS[key]
        if key == "language":
            if playbook.language_request(ctx.words) == playbook.NO_ENGLISH and d.language == DEFAULT_LANGUAGE:
                await self._say(ctx, Task.ANSWER, facts=(
                    "the user does not speak English and did not say which language they want: ask in ONE short, "
                    "very simple sentence which language they prefer. Never say you did not understand",))
            else:
                await self._say(ctx, Task.ANSWER, kb=(play.kb_entry(),), facts=(play.fact(),))
            return
        d.switch_issue(play.category)
        if d.payment is not None and not d.payment.over_threshold:
            d.payment = None
        d.awaiting = None
        d.pending_wait = {}
        d.issue.turns += 1
        d.last_play = key
        if key == "program_clarify":
            self._await(d, "program")
        elif key.startswith(("affiliate", "agent")):
            d.program, d.program_question = key.split("_")[0], None
        await self._say_play(ctx, play)

    async def _say_play(self, ctx: _Ctx, play: playbook.Play, task: Task = Task.ANSWER, facts: tuple[str, ...] = (),
                        **kw) -> None:
        """An answer with a fixed content (playbook.py), in the customer's own words where the document gives them."""
        lang = self.policy.pivot if ctx.pivot else ctx.d.language
        await self._say(ctx, task, kb=(play.kb_entry(lang),), facts=(play.fact(lang), *facts),
                        options=kw.pop("options", play.options), bare=play.bare, must_have=play.link or None, **kw)

    def _program_play(self, d: Dialogue, text: str, a: Analysis, forced: dict) -> str | None:
        """Edits of 29.12, п.5: the partner programme, the agent programme and "how are rewards calculated?"."""
        if forced.get("program"):  # a button under "which program?"
            rewards = d.program_question == "rewards"
            return forced["program"] + ("_rewards" if rewards else "")
        if not text or forced.get("category") not in (None, "partnership"):
            return None
        here = d.current == "partnership" or d.awaiting == "program"
        if a.payment_issue or a.risk or (a.category in PAYMENT_KINDS and not here):
            return None
        named = playbook.program(text, in_context=here and not a.wants_operator)
        if a.wants_operator and not named:
            return None
        rewards = playbook.asks_rewards(text, in_context=here or bool(named))
        if not rewards and a.asks_program_rewards:
            rewards = here or bool(named or a.program or d.program) or a.category == "partnership"
        elif rewards and not (here or named) and d.current in ("bonuses", "casino", "sport"):
            return None  # "how are the rewards calculated?" about a bonus
        named = named or a.program
        if d.awaiting == "program" and named in ("affiliate", "agent") and d.program_question == "rewards":
            rewards = True
        if rewards:
            named = named or d.program
            if named in ("affiliate", "agent"):
                return f"{named}_rewards"
            d.program_question = "rewards"
            return "program_clarify"
        if named == "both":
            d.program_question = "general"
            return "program_clarify"
        if named:
            return named
        if here and d.program == "agent" and a.category in (None, "partnership") and not (
                a.noise or a.greeting or a.gratitude or a.off_topic or a.wants_operator or a.confirmation
                or a.signal in ("closing", "noise")) and not forced:
            return "agent_rewards"  # п.5.2.4: any question about the agent programme gets only the request link
        return None

    async def _play_followup(self, ctx: _Ctx, prev: str | None) -> bool:
        """After the withdrawal / bonus conditions: "all of that is done and it is still declined"."""
        d, a = ctx.d, ctx.analysis
        if prev not in ("withdraw_declined", "bonus") or ctx.play_forced or ctx.play not in (None, prev):
            return False
        cat = playbook.PLAYS[prev].category
        if a.category not in (None, cat, UNKNOWN_ISSUE) and a.signal == "new_request":
            return False
        if not (ctx.play == prev or playbook.ALL_DONE.search(ctx.words)
                or a.signal in ("not_helped", "repeat", "dissatisfied")):
            return False
        note(f"play_{prev}_again")
        if self._is_failure(a):
            d.switch_issue(cat).failures += 1  # still an unsuccessful attempt on this problem (ТЗ 14.3)
        if prev == "withdraw_declined":
            if self._guest(d):
                await self._guest_payment(ctx, "withdrawal")
                return True
            d.switch_issue("withdrawal")
            await self._escalate(ctx, reason="withdrawal declined again, the player says all the conditions are met")
            return True
        d.switch_issue(cat)
        d.issue.turns += 1
        await self._say(ctx, Task.ANSWER, facts=(
            "the user says all the conditions are met and the bonus is still not credited: do not repeat the "
            "conditions; tell them to write to support-en@ava.bet from the e-mail of the account, with the account "
            "number and which bonus / promotion it is",))
        return True

    async def _guest_payment(self, ctx: _Ctx, kind: str | None) -> None:
        """Retest 2.12: the payment of a guest cannot be checked: the fixed answer, no time / details / L1."""
        d = ctx.d
        d.switch_issue(kind if kind in PAYMENT_KINDS else d.current or UNKNOWN_ISSUE)
        d.payment = None
        d.awaiting = None
        d.pending_wait = {}
        d.issue.turns += 1
        note("guest_payment")
        await self._say_play(ctx, playbook.PLAYS["guest_payment"])

    async def _guest_no_handoff(self, ctx: _Ctx, reason: str, task: Task) -> None:
        """Where a logged-in player would go to L1, a guest gets the bot's own answer (retest 2.12)."""
        d, a = ctx.d, ctx.analysis
        note("guest_no_handoff")
        log.info("chat %s: no L1 for a player without a user ID (%s)", d.chat_id, reason)
        if task is Task.RISK_SUPPORT:
            d.switch_issue("rules")
            facts = [GUEST_RISK_FACT]
            if a.risk == "self_harm":
                facts.append("the user may be thinking of harming themselves: first say with warmth that they matter "
                             "and that it is important to talk to someone right now - a person they trust or the local "
                             "emergency / crisis line; then the account block")
            await self._say(ctx, Task.RISK_GUEST, kb=self._kb("Как установить самоисключение ответственная игра",
                                                               "rules"), facts=tuple(facts))
            return
        if d.payment is not None or "not received" in reason:
            await self._guest_payment(ctx, d.payment.kind if d.payment else d.current)
            return
        await self._say(ctx, Task.ANSWER, kb=self._kb(ctx.text, d.issue.category), facts=(GUEST_LAST_FACT,))

    @staticmethod
    def _asks_methods(ctx: _Ctx) -> bool:
        """A question about HOW to deposit / WHICH methods (the model's flag or the phrase), not a payment case."""
        a = ctx.analysis
        if a.payment_issue or a.payment_unclear or a.category not in (None, "deposit", UNKNOWN_ISSUE):
            return False
        return a.asks_methods or any(ASKS_METHODS.search(t or "") for t in (ctx.text, a.english_text))

    def _payment_kind_answer(self, ctx: _Ctx) -> str | None:
        """"failed" / "charged" if this turn answers "failed with an error, or charged but not credited?"."""
        if ctx.kind_answer:
            return ctx.kind_answer  # a button
        d, a = ctx.d, ctx.analysis
        if d.awaiting != "payment_kind":
            return None
        if a.category and a.category != d.current and (a.signal == "new_request" or a.category in PAYMENT_KINDS):
            return None  # another problem / the other payment kind ("Withdrawal not received" clicked)
        text = ctx.text or ""
        if _NOT_CHARGED.search(text):
            return "failed"
        if _CHARGED.search(text):
            return "charged"
        if _PAY_ERROR.search(text):
            return "failed"
        if a.payment_issue and not a.payment_unclear:
            return "charged"
        if a.payment_unclear:
            return "failed"
        return None

    def _charged_payment(self, ctx: _Ctx) -> Analysis:
        """Charged but not credited: group B with the time the user may have said in the first message."""
        d, a = ctx.d, ctx.analysis
        kind = d.current if d.current in PAYMENT_KINDS else a.payment_issue or "deposit"
        stash, d.pending_wait = d.pending_wait or {}, {}
        changes: dict = {"payment_issue": kind, "payment_unclear": False, "category": kind}
        if a.wait_hours is None and a.payment_when is None:
            changes.update(stash)
        d.awaiting = None
        return replace(a, **changes)

    async def _failed_payment(self, ctx: _Ctx) -> None:
        """Failed with an error, the money was not charged: the KB answer, no time question, no 24h term."""
        d = ctx.d
        kind = d.current if d.current in PAYMENT_KINDS else ctx.analysis.payment_issue or "deposit"
        d.switch_issue(kind)
        d.awaiting = None
        d.pending_wait = {}
        if d.payment is not None and d.payment.kind == kind and not d.payment.over_threshold:
            d.payment = None
        ctx.analysis = replace(ctx.analysis, payment_issue=None, payment_unclear=False, wait_hours=None,
                               wait_hours_max=None, payment_when=None, category=kind)
        d.issue.turns += 1
        await self._say(ctx, Task.ANSWER, kb=self._kb(FAILED_PAYMENT_KB[kind], kind), facts=(
            f"the {kind} FAILED with an error, the money was not charged (it is not a payment that is missing). "
            "Do NOT ask how much time has passed and do not talk about the 24 hours term. From the knowledge base: "
            "the usual reasons (card / bank declined, limits, wrong details, the method is unavailable) and what to "
            "do (check the details, try again or another method of the GEO). If an error text was shown, ask for it",))

    def _ladder_options(self, d: Dialogue) -> tuple[Option, ...]:
        """Test review п.22: buttons change from attempt to attempt while the topic is unknown.

        1st time: the 12 categories of the ТЗ; 2nd: the 6 most popular requests; then () - the model offers
        3-4 likely requests from what the user already wrote.
        """
        d.unknown_prompts += 1
        if d.unknown_prompts == 1:
            return self._category_options()
        if d.unknown_prompts == 2:
            return self._top_options(tuple(t[0] for t in TOP_REQUESTS))
        return ()

    @staticmethod
    def _top_options(ids: tuple[str, ...]) -> tuple[Option, ...]:
        return tuple(Option(i, TOP_BY_ID[i][1]) for i in ids)

    def _geo_methods(self, d: Dialogue) -> list[str]:
        return list(self.cfg.payment_methods.get((d.country or "").upper(), ()))

    def _method_options(self, d: Dialogue) -> tuple[Option, ...]:
        methods = self._geo_methods(d)
        if not methods:
            return ()  # unknown GEO list: no generic "card / bank / crypto" buttons, the user types it
        return tuple(Option(f"method:{i}", m) for i, m in enumerate(methods)) + (Option("method:other", OTHER_METHOD),)

    def _time_correction(self, ctx: _Ctx) -> bool:
        """Kirill 30.11: the user disputes the hours the bot took ("нет, прошло всего 3 часа", "у меня сейчас
        10 утра", "я в другой стране"). The user's words win over our calculation: the case is counted again from
        them (within the norm / details for L1 / one question about the hours), with a short apology, no arguing.

        Only after the bot itself turned a calendar answer into hours (``p.when``): a duration said from the
        start is already the user's own number.
        """
        d, a = ctx.d, ctx.analysis
        p = d.payment
        assert p is not None
        if not p.when or not (p.within_norm or p.over_threshold or p.clarify_asked):
            return False
        texts = (ctx.text, a.english_text)
        local = local_time_in_text(a.user_local_time or "") if a.user_local_time else None
        if local is None and a.user_local_time:
            m = re.match(r"^\s*(\d{1,2})(?::(\d{2}))?", a.user_local_time)
            local = (int(m.group(1)), int(m.group(2) or 0)) if m and int(m.group(1)) < 24 else None
        local = local or next((x for x in (local_time_in_text(t or "") for t in texts) if x), None)
        disputed = a.zone_disputed or any(ZONE_DISPUTED.search(t or "") for t in texts)
        hours = a.wait_hours is not None and not a.payment_when and not a.user_local_time
        concluded = p.within_norm or p.over_threshold
        if local is None and not disputed and not (hours and concluded):
            return False  # hours after "how many hours?" are the answer itself, not a correction
        changes: dict = {"payment_issue": p.kind, "payment_unclear": False, "category": p.kind,
                         "understood": True}
        if local is not None:
            d.utc_offset_minutes = utc_offset_minutes(local, self._clock())
        elif disputed and not hours:
            d.zone_guess_rejected = True
        if local is not None or (disputed and not hours):
            changes.update(payment_when=dict(p.when), wait_hours=None, wait_hours_max=None)
        p.within_norm = p.over_threshold = False
        p.clarify_asked = 0
        p.wait_hours = None
        ctx.corrected = concluded
        ctx.analysis = replace(a, **changes)
        return True

    def _in_payment_flow(self, d: Dialogue, a: Analysis) -> bool:
        p = d.payment
        if p is None:
            return False
        if p.within_norm:
            # "it has been 2 days now" after the bot said "within 24 hours": a new time is checked again
            if a.payment_issue == p.kind and (a.wait_hours is not None or a.payment_when):
                p.within_norm = False
                p.clarify_asked = 0
                return True
            return False
        switched = a.category is not None and a.category not in (p.kind, COMPLAINT.key) and a.signal == "new_request"
        if switched:
            return False
        return bool(a.payment_issue) or d.awaiting in ("wait_time", "payment_details") \
            or p.over_threshold

    def _wait_range(self, d: Dialogue, a: Analysis) -> tuple[float, float] | None | str:
        """Hours since the payment as (min, max); "no_tz" if a calendar answer cannot be converted."""
        if a.payment_when:
            tz = self._tz(d)
            when = dict(a.payment_when)
            p = d.payment
            if p is not None:
                if not any(when.get(k) is not None for k in ("date", "days_ago", "weekday")):
                    # "yesterday" ... "at 9 am": the day from the previous answer, the hour from this one
                    when = {**{k: v for k, v in p.when.items() if k in ("date", "days_ago", "weekday")}, **when}
                p.when = when
            if tz is None:
                return self._range_in_any_zone(when) or "no_tz"
            rng = hours_since(when, self._clock().astimezone(tz))
            if rng is not None:
                return rng
        if a.wait_hours is not None:
            return a.wait_hours, a.wait_hours_max if a.wait_hours_max is not None else a.wait_hours
        return None

    def _range_in_any_zone(self, when: dict) -> tuple[float, float] | None:
        """No GEO and a clock answer anyway ("вчера в 15:00", "today at 9am"): the hours in every time zone of our
        GEOs (Buenos Aires UTC-3 .. Bishkek UTC+6) together. If all of them are on one side of 24 h, the answer is
        clear without the zone; if not, the engine asks once how many hours have passed."""
        now = self._clock()
        ranges = [r for r in (hours_since(when, now.astimezone(ZoneInfo(z))) for z in sorted(set(COUNTRY_TZ.values())))
                  if r is not None]
        if not ranges:
            return None
        return min(r[0] for r in ranges), max(r[1] for r in ranges)

    @staticmethod
    def _when_from_text(text: str, a: Analysis) -> Analysis:
        """Retest 29.11 п.1: a date the user typed without a clock time is the whole day, whatever the model said.

        "28.11" on 29.11 (Bishkek) came back as 28.11 00:00 or as 27 hours the model counted from midnight, and
        the bot started collecting the L1 details. Without the hour yesterday's date is 0-48 h ago: the engine
        asks the hour. A date before yesterday is over 24 h anyway and is counted at once.
        """
        date = date_without_clock(text)
        if date is None:
            return a
        when = {k: v for k, v in (a.payment_when or {}).items() if k not in ("time", "date", "days_ago", "weekday")}
        return replace(a, payment_when={**when, "date": date}, wait_hours=None, wait_hours_max=None)

    async def _payment_flow(self, ctx: _Ctx) -> None:
        d, a = ctx.d, ctx.analysis
        p = d.payment
        assert p is not None
        d.switch_issue(p.kind)
        self._merge_details(ctx)
        if d.awaiting == "receipt_check":  # a dialogue saved before 18.12: the player is no longer asked to confirm
            d.awaiting = None

        if p.over_threshold:  # > 24h: collecting details for L1 (dialogue 4)
            await self._collect_details(ctx)
            return

        ctx.analysis = a = self._when_from_text(ctx.text, a)
        # Retest 18.12 п.2: the waiting time is never counted from the date on the receipt (OCR takes the time of
        # another SMS, the receipt can be of another payment): it is always asked with the buttons, and the date of
        # the receipt goes to the card as «read by the bot, check against the file»
        wait = self._wait_range(d, a)
        if wait == "no_tz":  # п.5: no GEO -> no time zone -> ask for hours, not a clock time
            self._await(d, "wait_time")
            await self._say(ctx, Task.CLARIFY_WAIT_TIME, options=tuple(o for o, _ in WAIT_OPTIONS),
                            facts=("the user's time zone is unknown: ask roughly how many hours have passed since "
                                   "the payment (not the date or the clock time)",))
            return
        if isinstance(wait, tuple):
            lo, hi = wait
            p.unanswered = 0
            if lo <= self.cfg.payment_threshold_hours < hi:  # both sides of 24h: ask for the hour
                if p.clarify_asked < 1:
                    p.clarify_asked += 1
                    self._await(d, "wait_time")
                    if a.payment_when and self._tz(d) is None:
                        # no GEO: "at 15:00" gives no hours without the zone, and the hour was already said -
                        # ask once how many hours have passed, never the clock time again
                        facts: tuple[str, ...] = (
                            "the user already said when the payment was, but their time zone is unknown, so it can "
                            f"be {lo:g} to {hi:g} hours ago: thank them and ask ONCE roughly how many hours have "
                            "passed since the payment. Do NOT ask for the date or the clock time again",)
                    else:
                        facts = (f"from the user's answer it is between {lo:g} and {hi:g} hours: ask the "
                                 "approximate hour of the payment, or how many hours have passed",)
                    await self._say(ctx, Task.CLARIFY_WAIT_TIME, options=tuple(o for o, _ in WAIT_OPTIONS),
                                    facts=facts)
                    return
                lo = hi  # still unclear: in favour of the client
            p.wait_hours = lo
            d.awaiting = None
            if lo > self.cfg.payment_threshold_hours:
                p.over_threshold = True
                await self._collect_details(ctx, first=True)
                return
            p.within_norm = True
            await self._say_play(ctx, playbook.PLAYS[f"within_norm_{p.kind}"], Task.PAYMENT_WITHIN_NORM,
                                 facts=self._deadline_facts(d, lo, p.kind))
            return

        if a.signal == "closing" and not a.payment_issue:  # "ok thanks" instead of the time: let them go
            d.awaiting = "confirmation"
            await self._say(ctx, Task.ASK_RESOLVED, options=CONFIRM_OPTIONS)
            return
        if a.wants_operator or d.awaiting == "wait_time":
            # п.2: "الو", "?", "operator", screenshots are not a refusal. Retest 18.12 п.2 (ТЗ п.13, 14.3): up to 5
            # questions about the time, each different from the previous one, then L1.
            if a.wants_operator:
                if d.issue.failures >= self._attempt_limit(d, d.issue):  # with the requests before the topic was known
                    await self._escalate(ctx, reason=f"{d.issue.failures} unsuccessful attempts on '{d.issue.key}'")
                    return
                d.issue.failures += 1
            p.unanswered += 1
            if p.unanswered >= self.cfg.max_unanswered_wait:
                await self._escalate(ctx, reason=f"{p.kind} not received, the waiting time not given after "
                                                 f"{p.unanswered} questions")
                return
        p.wait_questions_asked += 1
        options, facts = self._wait_question(p.wait_questions_asked)
        self._await(d, "wait_time")
        await self._say(ctx, Task.ASK_WAIT_TIME, options=options, facts=facts)
        ctx.out.silence_timeout = self.cfg.payment_silence_seconds or None

    @staticmethod
    def _wait_question(n: int) -> tuple[tuple[Option, ...], tuple[str, ...]]:
        """Retest 18.12 п.2: the n-th question about the waiting time (1-based). Never the same one twice in a row:
        1) the hours buttons, 2) why the time matters + the hours buttons, 3) the day buttons Today / Yesterday /
        Earlier, then again from the start."""
        hours = tuple(o for o, _ in WAIT_OPTIONS)
        step = (n - 1) % 3
        if n == 1:
            return hours, ()
        if step == 0:
            return hours, ("you already asked about the time: ask it again in OTHER, shorter words than your previous "
                           "messages and point to the buttons",)
        if step == 1:
            return hours, ("the user has not said how much time has passed. Explain in ONE sentence why it matters: a "
                           "payment is credited within the usual term, so the time tells whether to wait a little or "
                           "to pass the case to a specialist now. Then ask again and point to the buttons. Do not "
                           "repeat the wording of your previous messages",)
        return tuple(o for o, _ in WAIT_DAY_OPTIONS), (
            "the user has not said how much time has passed: ask in OTHER words on which DAY the payment was - "
            "today, yesterday or earlier - and point to the buttons. Do not ask for hours in this message",)

    def _merge_details(self, ctx: _Ctx) -> None:
        """Whatever the user told so far + the receipt the server read, then the check that they agree."""
        self._merge_details_only(ctx)
        self._check_mismatch(ctx)

    def _merge_details_only(self, ctx: _Ctx) -> None:
        """Whatever the user told so far, in any order (test review: answers are accepted in any order)."""
        d, a = ctx.d, ctx.analysis
        p = d.payment
        assert p is not None
        on_screen = [dict(getattr(x, "fields", {}) or {}) for x in ctx.seen]
        recipients = {g.get("recipient_last4") for g in [*p.receipts, *on_screen]} - {None}
        for k, v in a.payment_details.items():
            if k == "wallet" and v and (_WALLET_NOT.search(str(v)) or len(re.sub(r"\D", "", str(v))) < 4):
                continue  # retest 2.12 п.5: "09.09.2026 23" (the date of the receipt) is not a wallet number
            if k == "wallet" and v and re.sub(r"\D", "", str(v))[-4:] in recipients:
                continue  # retest 11.12 п.1: "لرقم 0115..." on the SMS is where the money went, not the player's wallet
            if k == "wallet" and v and "(from the receipt" not in str(v):
                check = self._check_wallet(ctx.d, str(v))
                if not check.ok:  # retest 11.12 п.5: "010456" for Vodafone Cash is not written to the card
                    ctx.bad_wallet = (str(v), check)
                    continue
            if k == "amount" and v and _not_an_amount(str(v), p.details.get("wallet"), a.payment_details.get("wallet")):
                continue  # 17.12: the wallet number (11 digits) written into the amount by the model
            if k in ("amount", "wallet") and v and ctx.media and not _said_number(str(v), ctx.words):
                # retest 11.12 п.1: on a screenshot with two SMS the model took the balance 401.51 as the amount; with a
                # file in the turn an amount / a number counts only if the player wrote it, the file gives its own
                continue
            if k == "paid_at" and v and ctx.media and not _said_number(str(v), ctx.words) and any(
                    _said_number(str(v), str(g.get("datetime") or "")) for g in on_screen):
                continue  # the date of the receipt copied by the model is not the client's words (retest 11.12 п.5)
            if k == "method" and v and ctx.media and p.details.get("method") and \
                    _method_key(str(v)) != _method_key(p.details["method"]) and \
                    _method_key(str(v)) != _method_key(ctx.words):
                continue  # retest 11.12 п.6: the method read on the receipt does not replace what the player said
            if k == "method" and v and ctx.media and not _method_key(ctx.words or "") and not p.details.get("method"):
                # retest 18.12 п.1: the method the model took from a file (the AvaBet form, a USSD window) is not
                # the client's words: kept so it is not asked again, but shown in the card as read in the file
                p.details["method"] = self._geo_method(ctx.d, str(v)) or v
                p.from_file.append("method")
                continue
            if v and k in ("method", "amount", "paid_at", "wallet"):
                p.details[k] = v
        if ctx.media and not ctx.media_read and not ctx.not_receipt:
            # no server reader (tests / demo without OCR): the file is trusted as before
            files = sorted({_file_kind(m) for m in ctx.media} - {"picture"})
            p.details["receipt"] = "received (attached in the chat" + (f", {' + '.join(files)}" if files else "") + ")"
            return
        # Retest 30.11 п.2/п.10: only a file that was opened AND is a receipt for this kind counts for L1 (not a
        # USSD window, a draft, an AvaBet page, a broken file); its data are not asked again (п.6)
        receipt = d.last_receipt if d.last_receipt and d.last_receipt.get("kind") in _receipt_kinds(p.kind) else None
        if receipt is None or "receipt" in p.details and not ctx.media:
            return
        file = receipt.get("file")
        p.details["receipt"] = "received (attached in the chat" + (f", {file}" if file else "") + ")"
        kinds = _receipt_kinds(p.kind)
        for item in [*(receipt.get("more") or []), receipt]:
            g = dict(item.get("fields") or {})
            if item.get("kind") in kinds and g and g not in p.receipts:
                p.receipts.append(g)
        if len(p.receipts) > 1:
            self._several_receipts(p)
        f = receipt.get("fields") or {}
        method = self._geo_method(d, f.get("method"))
        if method:
            if "method" not in p.details:
                p.from_file.append("method")
            p.details.setdefault("method", method)
        elif f.get("amount") or f.get("datetime"):
            # retest 8.12 п.6: the wallet name is only a logo (MBank, OPay PDF): the colleague sees it on the receipt,
            # the player is not asked for the method of a receipt he has already sent
            p.details.setdefault("method", RECEIPT_METHOD)
        if f.get("amount"):
            p.details.setdefault("amount", f"{f['amount']} (from the receipt)")
        if f.get("datetime"):
            p.details.setdefault("paid_at", f"{f['datetime']} (from the receipt)")
            p.receipt_when = when_from_receipt(f["datetime"]) or {}
        if f.get("sender_last4"):
            p.details.setdefault("wallet", f"ends with {f['sender_last4']} (from the receipt)")
        p.receipt_fields = dict(f)
        unsure = {"amount": "amount", "datetime": "paid_at"}
        p.receipt_unsure = [unsure[k] for k in str(f.get("unsure") or "").split(",") if k in unsure]
        for key in p.receipt_unsure:
            # retest 18.12 п.1: a value read with low certainty is never shown to the player to confirm; it is only
            # in the card («read by the bot, check against the file»), and the player is asked as if it was not read
            if "(from the receipt)" in str(p.details.get(key) or ""):
                p.details.pop(key)
        pages = [x for x in ctx.seen if getattr(x, "kind", "") == "avabet_page" and x.fields.get("amount")]
        if pages:  # retest 11.12 п.1: the colleague sees that the AvaBet page next to the receipt is not the receipt
            p.details["other_screens"] = "; ".join(
                f"AvaBet {x.fields.get('page') or 'payment'} page (NOT a receipt): amount {x.fields['amount']}"
                + (f", status {x.fields['status']}" if x.fields.get("status") else "") for x in pages)
        note("receipt_counted")
        dup = receipt.get("duplicate")
        if dup:  # never said to the player: only the colleague sees it
            when = dt.datetime.fromtimestamp(float(dup.get("first_seen") or 0), dt.timezone.utc)
            p.details["receipt_duplicate"] = ("WARNING: the same transaction was already sent in another chat "
                                              f"({dup.get('chat_id')}, {when:%Y-%m-%d %H:%M} UTC)")
            note("receipt_duplicate")
        d.last_receipt = None  # used by this case

    @staticmethod
    def _several_receipts(p: PaymentCase) -> None:
        """Retest 11.12 п.5: the player sent two receipts (150 000 and 50 000 ARS): the card lists both, the amount
        is both of them (it was only the last one), the time is taken from the first receipt that has it."""
        listed = []
        for i, g in enumerate(p.receipts, 1):
            bits = [str(g[k]) for k in ("method", "amount", "datetime", "status") if g.get(k)]
            listed.append(f"{i}) " + (", ".join(bits) or "not read"))
        p.details["receipts"] = f"{len(p.receipts)} receipts: " + "; ".join(listed)
        amounts = [str(g["amount"]) for g in p.receipts if g.get("amount")]
        said = p.details.get("amount") or ""
        if amounts and (not said or "(from the receipt" in said):
            p.details["amount"] = " + ".join(amounts) + f" (from the receipts, {len(amounts)} of {len(p.receipts)})"
        first = next((g["datetime"] for g in p.receipts if g.get("datetime")), None)
        if first and "(from the receipt" in (p.details.get("paid_at") or "(from the receipt"):
            p.details["paid_at"] = f"{first} (from the receipt)"
            p.receipt_when = when_from_receipt(first) or p.receipt_when

    def _check_mismatch(self, ctx: _Ctx) -> None:
        """The amount / date / method the player wrote differ from the receipt he sent: only noted for L1.

        Retest 18.12 п.1: the player is never asked «which amount is right?» (he answered with his wallet number, or
        insisted on 4500 and the card said the receipt's 450 was «confirmed by the client»). The card gets both values
        and the line «amounts do not match»; the note follows what the player wrote last."""
        p = ctx.d.payment
        if p is None or not p.receipt_fields or len(p.receipts) > 1:
            return
        rf, problems = p.receipt_fields, []
        said = p.details.get("amount") or ""
        if said and "(from the receipt)" not in said and rf.get("amount"):
            a, b = _amount_number(said), _amount_number(str(rf["amount"]))
            if a is not None and b is not None and abs(a - b) > 0.5:
                problems.append(f"amount: the client wrote «{said}», the receipt shows {rf['amount']}")
        said = p.details.get("paid_at") or ""
        if said and "(from the receipt)" not in said and rf.get("datetime"):
            du, dr = date_in_text(said), date_in_text(str(rf["datetime"]))
            if du and dr and du[0] != dr[0]:
                problems.append(f"date: the client wrote «{said}», the receipt shows {rf['datetime']}")
        said = p.details.get("method") or ""
        if said and rf.get("method") and said not in (OTHER_METHOD, RECEIPT_METHOD):
            a_, b_ = _method_key(said), _method_key(str(rf["method"]))
            if a_ and b_ and a_ != b_:  # retest 11.12 п.6: "Etisalat Cash" in the words, Vodafone Cash on the receipt
                problems.append(f"method: the client wrote «{said}», the receipt is from {rf['method']}")
        if problems:
            if not p.mismatch_noted:
                note("receipt_mismatch")
            p.mismatch_noted = True
            p.details["receipt_mismatch"] = "; ".join(problems)
        else:
            p.details.pop("receipt_mismatch", None)

    async def _collect_details(self, ctx: _Ctx, first: bool = False) -> None:
        """> 24h: collect what L1 needs before the hand-off (test review «Какие данные бот собирает»).

        At most 4 questions: method (buttons of the GEO) / amount + date and time / wallet / receipt (deposit) or
        the request screenshot from the AvaBet history (withdrawal). A field the user already gave is skipped,
        answers are accepted in any order, the receipt is asked again once, then the case goes without it.
        """
        d, a = ctx.d, ctx.analysis
        p = d.payment
        assert p is not None
        self._merge_details(ctx)
        if first and p.wait_hours is not None and "paid_at" not in p.details and a.payment_when:
            p.details["paid_at"] = self._describe_when(a.payment_when)
        asked = p.details_asked[-1] if p.details_asked else None
        pushback = not first and (a.wants_operator or a.signal in ("dissatisfied", "repeat")
                                  or (a.aggressive and not ctx.media))
        if not first and asked and not pushback and not a.payment_details and not ctx.media and ctx.text:
            if asked == "receipt":
                p.details.setdefault("receipt_note", ctx.text[:150])  # "will send later", "I have none"
            else:  # the answer to what we just asked ("amount+paid_at" in one go: keep the words as the time)
                fields = asked.split("+")
                key = "paid_at" if "paid_at" in fields else fields[0]
                if key == "wallet":  # retest 11.12 п.5: only a number of the method's format goes to the card
                    check = self._check_wallet(d, ctx.text)
                    if check.ok:
                        p.details.setdefault("wallet", ctx.text[:200])
                    elif re.search(r"\d", ctx.text.translate(_INDIC_DIGITS)):
                        ctx.bad_wallet = (ctx.text[:60], check)
                    # no digits: "вывод не пришел" after "your wallet number?" is not the wallet (retest 11.12)
                elif key == "amount" and _not_an_amount(ctx.text, p.details.get("wallet")):
                    pass  # retest 18.12 п.1: "01012345678" after «what amount?» is not the amount
                else:
                    p.details.setdefault(key, ctx.text[:200])
        if pushback:
            p.pushback += 1
            if p.pushback >= 2 or not asked:
                await self._escalate(ctx, reason=f"{p.kind} not received for ~{p.wait_hours:g}h (> 24h)")
                return
            self._await(d, "payment_details")
            await self._say(ctx, Task.COLLECT_PAYMENT_DETAILS, missing=asked, options=self._detail_options(d, asked),
                            facts=("the user is irritated and did not answer: acknowledge the feeling, explain in one "
                                   "sentence why exactly this item helps to find the payment faster, then ask it in "
                                   "OTHER words than your previous message",))  # п.11/12
            return

        if ctx.bad_wallet and p.wallet_retries < self.cfg.wallet_retries and "wallet" not in p.details:
            # retest 11.12 п.5: "010456" / "4212" is not a wallet number of the method: not written down, asked again
            said, check = ctx.bad_wallet
            p.wallet_retries += 1
            p.details_asked.append("wallet")
            self._await(d, "payment_details")
            await self._say(ctx, Task.COLLECT_PAYMENT_DETAILS, missing="wallet",
                            facts=(f"the user wrote «{said}» as the wallet number, but {check.hint()}: it is NOT "
                                   "written down. Do NOT thank for the number and do NOT say it is noted. Ask to "
                                   "check the number and send it again, and say how many digits it has, e.g. «Please "
                                   "check the number and send it again. A Vodafone Cash number has 11 digits»",))
            note("wallet_format_rejected")
            return
        if ctx.bad_wallet and "wallet" not in p.details:
            p.details["wallet_note"] = "not received in a valid format (asked " \
                                       f"{p.wallet_retries + 1} times); the number is not passed on"

        methods = self._geo_methods(d)
        method = p.details.get("method")
        from_file = bool(method and p.receipt_fields.get("method")
                         and _method_key(str(method)) == _method_key(str(p.receipt_fields["method"])))
        if method and methods and method not in methods and not p.method_clarified \
                and method not in (OTHER_METHOD, RECEIPT_METHOD) and not from_file:
            # 16.12 (DOCX OPay in a chat of another GEO): a method read in the file itself is not asked again
            # п.6: the user's words did not match a method of the GEO -> clarify with buttons, once
            p.method_clarified = True
            p.details["method_user_words"] = method
            del p.details["method"]
            self._await(d, "payment_details")
            p.details_asked.append("method")
            await self._say(ctx, Task.COLLECT_PAYMENT_DETAILS, missing="method", options=self._method_options(d),
                            facts=(f"the user described the method as «{method}»: ask which of the buttons it is",))
            return

        for group in self.cfg.payment_detail_groups:
            todo = [f for f in group if f not in p.details]
            if not todo:
                continue
            if group == ("receipt",):
                if p.receipt_asks >= 2 or (p.receipt_asks == 1 and asked != "receipt"):
                    continue  # asked twice: hand over without it (п.10)
                p.receipt_asks += 1
                again = p.receipt_asks == 2
                p.details_asked.append("receipt")
                self._await(d, "payment_details")
                await self._say(ctx, Task.COLLECT_PAYMENT_DETAILS, missing="receipt",
                                facts=("the receipt has NOT been received yet: ask for it once more, briefly; if the "
                                       "user cannot send it, the case goes to a colleague without it",) if again else ())
                return
            asked_before = {f for x in p.details_asked for f in x.split("+")}
            if any(f in asked_before for f in todo):
                continue  # every item is asked once
            missing = "+".join(todo)
            p.details_asked.append(missing)
            self._await(d, "payment_details")
            if missing == "method":  # 29.12 п.1: the wording of the document, with the buttons of the GEO or without a list
                manual = "" if self._geo_methods(d) else "_manual"
                await self._say_play(ctx, playbook.PLAYS[f"method_{p.kind}{manual}"], Task.COLLECT_PAYMENT_DETAILS,
                                     missing=missing, options=self._detail_options(d, missing))
                return
            await self._say(ctx, Task.COLLECT_PAYMENT_DETAILS, missing=missing,
                            options=self._detail_options(d, missing))
            return
        await self._escalate(ctx, reason=f"{p.kind} not received for ~{p.wait_hours:g}h (> 24h)")

    def _check_wallet(self, d: Dialogue, text: str) -> WalletCheck:
        method = d.payment.details.get("method") if d.payment else None
        return check_wallet(self.cfg.wallet_formats, d.country, method, text)

    def _detail_options(self, d: Dialogue, missing: str | None) -> tuple[Option, ...]:
        return self._method_options(d) if missing == "method" else ()

    @staticmethod
    def _describe_when(when: dict) -> str:
        parts = [str(when[k]) for k in ("date", "weekday", "time", "part_of_day") if when.get(k)]
        if when.get("days_ago") is not None:
            parts.insert(0, f"{when['days_ago']} day(s) ago")
        return " ".join(parts) + " (client's words)"

    def _attempt_limit(self, d: Dialogue, issue: Issue) -> int:
        if d.payment and d.payment.within_norm and issue.key == d.payment.kind:
            return UNLIMITED  # < 24h payment case is not escalated
        cat = BY_KEY.get(issue.key)
        group = cat.group if cat else EscalationGroup.A
        if group is EscalationGroup.D:
            return UNLIMITED
        limit = self.cfg.complaint_attempts if group is EscalationGroup.COMPLAINT else self.cfg.max_attempts
        if self.budget and self.budget.over_target(issue.key):
            limit += self.cfg.extra_attempts_over_budget
        return limit

    async def _escalate(self, ctx: _Ctx, reason: str, task: Task = Task.HANDOFF) -> None:
        """SupportBotMessage + goodbye BEFORE InvokeOperator (after it Consultant returns 403)."""
        d = ctx.d
        if self._guest(d):  # retest 2.12: no L1 without a user ID, the bot answers itself
            await self._guest_no_handoff(ctx, reason, task)
            return
        d.escalation_reason = reason
        ctx.out.add(NoteToOperator(self._operator_summary(d, reason, ctx.analysis)))
        facts: tuple[str, ...] = ()
        if d.payment and d.payment.over_threshold:
            got = [k for k in ("method", "amount", "paid_at", "wallet") if k in d.payment.details]
            receipt = "received" if "receipt" in d.payment.details else "NOT received - do not say it is attached"
            facts = (f"collected for the colleague: {', '.join(got) or 'nothing'}; receipt/screenshot: {receipt}",)
        await self._say(ctx, task, check=False, facts=facts)
        ctx.out.add(HandOff())
        d.handed_off = True
        d.awaiting = None
        if self.budget and d.current:
            self.budget.record(d.current, escalated=True)

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _is_failure(a: Analysis) -> bool:
        if a.wants_operator:
            return True  # ТЗ 13 / 14.2: an operator request goes through the group A cycle
        if a.signal is not None:
            return a.signal in FAILURE_SIGNALS
        return not a.understood

    @staticmethod
    def _is_noise(a: Analysis) -> bool:
        return (a.noise or a.signal == "noise") and not (a.category or a.wants_operator or a.payment_issue)

    @staticmethod
    def _is_closing(a: Analysis) -> bool:
        if a.signal == "closing":  # the model may keep topic / payment flags from the context
            return not a.wants_operator and a.confirmation != "no"
        return a.gratitude and not a.category and not a.wants_operator and not a.payment_issue \
            and a.confirmation != "no"

    def _await(self, d: Dialogue, what: str) -> None:
        d.awaiting = what
        d.awaiting_since = self._clock().timestamp()

    def _kb(self, query: str, category: str | None) -> tuple:
        return tuple(self.kb.search(query, category)) if query else ()

    @staticmethod
    def _category_options() -> tuple[Option, ...]:
        return tuple(Option(c.variant_id, c.label) for c in CATEGORIES)

    async def _say(self, ctx: _Ctx, task: Task, options: tuple[Option, ...] = (), kb: tuple = (),
                   facts: tuple[str, ...] = (), missing: str | None = None, check: bool = True,
                   bare: bool = False, must_have: str | None = None) -> None:
        """``bare``: the text ends with the answer - no question and no buttons of the model."""
        d, a = ctx.d, ctx.analysis
        assert d.persona is not None and d.language is not None
        lang = self.policy.pivot if ctx.pivot else d.language
        method_buttons = any(o.id.startswith("method:") for o in options)
        if method_buttons and task is Task.ANSWER:  # retest 29.11 п.2: "which methods?" is answered with them
            facts = facts + ("the user asks how to deposit / which methods there are: name the deposit methods of "
                             "the user's GEO in ONE short sentence, written exactly as in the list (Latin letters, "
                             "no translation or transliteration), say they are also shown as buttons below, then "
                             "where to find the deposit section. No bulleted list",)
        elif method_buttons:  # retest п.10: "[OPay · PalmPay · Bank Transfer · Crypto]" in the text and as buttons
            facts = facts + ("the payment methods are shown as buttons under your message: do NOT list or name them "
                             "in the text, just ask which method it was",)
        facts = facts + self._media_facts(ctx, task)
        if ctx.corrected:
            facts = facts + ("the user corrected the time / their time zone: they are right. Apologise in ONE short "
                             "phrase for the wrong count, do not argue and do not repeat the old number, continue "
                             "with the new result",)
        req = ComposeRequest(
            task=task,
            persona=d.persona,
            language=lang,
            user_text=ctx.text,
            introduce=not d.introduced,
            attempt=max(1, min(d.issue.attempt, self.cfg.max_attempts)),
            category=d.issue.category if d.current else None,
            payment_kind=d.payment.kind if d.payment else None,
            wait_hours=d.payment.wait_hours if d.payment else None,
            channel=d.channel,
            country=d.country,
            kb=kb,
            history=tuple(d.history[-self.cfg.history_limit:]),
            previous_bot_texts=d.bot_texts(),
            aggressive=a.aggressive,
            facts=facts + self._context_facts(d, task),
            missing_detail=missing,
            previous_contact=d.previous_contact,
            must_have=must_have,
        )
        try:
            composed = await self.llm.compose(req)
            if check and self.cfg.fact_check:
                composed = await self._checked(req, composed)
        except Exception:  # model down / refusal: a plain but correct message instead of silence
            log.exception("compose failed for task %s", task.value)
            composed = await self._fallback(req)
        d.introduced = True
        if task in (Task.ANSWER, Task.PAYMENT_WITHIN_NORM) and d.current:
            d.issues[d.current].last_result = composed.result
        opts = options or tuple(o for o in composed.options if not _OPERATOR_LABEL.search(o.label)
                                and BROKEN_CHAR not in o.label  # retest 29.11 п.3: "أوري��ج كاش"
                                and not self._mixed_script(o.label, d)  # п.4, п.24
                                and not self._foreign_data(o.label, d)  # retest п.1
                                and not _PLACEHOLDER.search(o.label))  # retest 11.12 п.9
        waiting = d.payment is not None and d.payment.within_norm and d.current == d.payment.kind
        if task in SYSTEM_BUTTONS_ONLY or bare or waiting:  # 29.12 п.1: no "I'll wait" / "Check my history" under 24 h
            opts = options  # retest п.8: the buttons under a question answer exactly that question
        if any(o.id.startswith("wait:") for o in opts) and _ASKS_FILE.search(composed.text or ""):
            opts = tuple(o for o in opts if not o.id.startswith("wait:"))  # retest 30.11 п.9
        if task in (Task.HANDOFF, Task.GOODBYE, Task.RISK_SUPPORT, Task.RISK_GUEST):
            opts = ()  # the bot leaves the chat / the dialogue is over / a risk reply: nothing to tap
        d.offered = {o.id: o.label for o in opts if not o.id.startswith(("cat:", "q:", "wait:", "confirm:"))}
        text = self._finish_text(composed.text, task, d)
        if bare:
            text = _without_last_question(text)
        if method_buttons and task is not Task.ANSWER:
            text = self._strip_method_list(text, self._geo_methods(d))
        d.history.append(Turn("bot", text))
        if ctx.pivot and d.language != self.policy.pivot:
            translated = await self.translator.from_pivot([text, *[o.label for o in opts]], self.policy.pivot,
                                                          d.language)
            text, labels = self._finish_text(translated[0], task, d), translated[1:]
            opts = tuple(Option(o.id, lbl if BROKEN_CHAR not in lbl else o.label) for o, lbl in zip(opts, labels))
        else:
            # model buttons are already localized; payment method names stay as they are
            fixed = tuple(o for o in opts if not o.id.startswith("free:")
                          and not (o.id.startswith("method:") and o.id != "method:other"))
            localized = {o.id: o for o in await self._localize(fixed, d.language) if BROKEN_CHAR not in o.label}
            opts = tuple(localized.get(o.id, o) for o in opts)
        if not opts and _TASHKEEL.search(text) and _BUTTON_REF.search(_TASHKEEL.sub("", text)):
            text = _TASHKEEL.sub("", text)  # retest 11.12 п.9: "اختَر من الأزرار 👇" with a vowel mark
        if not opts and _BUTTON_REF.search(text):  # retest 2.12 п.9: no "choose from the buttons below" without them
            stripped = re.sub(r"[ \t]{2,}", " ", _BUTTON_REF.sub(" ", text)).strip()
            if len(stripped) >= 10:
                text = re.sub(r"\s+([.?!؟])", r"\1", stripped)
                if d.history and d.history[-1].role == "bot":
                    d.history[-1] = Turn("bot", text)
        if must_have and must_have not in text:  # lost in a translation
            text = f"{text}\n\n{must_have}"
        d.remember_sent(text)
        ctx.out.add(Say(text, opts, ctx.reply_to, composed.result, d.issue.category if d.current else None))

    # ------------------------------------------------------------ attachments (retest 30.11)

    def _apply_media(self, a: Analysis, d: Dialogue, words: str, seen: tuple, has_media: bool,
                     forced: dict) -> tuple[Analysis, bool]:
        """What the server read in the files + the user's own words correct the model's reading of the turn.

        * п.3: a file the server read is understood (no "I could not open the file" for a readable AvaBet error);
          an AvaBet error / page without a caption gives the topic itself.
        * п.11: "الايداع مجاش" / "الفلوس مجتش" is a deposit that did not arrive, even if the model missed it.
        * п.8: deposit or withdrawal by the user's words and the direction of the transfer on the receipt;
          if nothing says it, the engine asks with two buttons (returns ask_topic=True).
        """
        opened = [x for x in seen if getattr(x, "opened", True)]
        if opened:
            a = replace(a, media_understood=True)
        if has_media and not words.strip() and not forced:
            # only files, no words: the model read our "[attached ...]" line, not the user's mood or a new topic
            # ("NOT a receipt" is not "not helped", "draft" is not the rules); the current problem continues
            a = replace(a, wants_operator=False, aggressive=False, complaint=False, off_topic=False, noise=False,
                        greeting=False, gratitude=False, chasing_losses=False, account_closing=False, risk=None,
                        confirmation=None, account_number=None,
                        signal="progress" if d.current else a.signal if a.signal not in FAILURE_SIGNALS else None,
                        category=None if d.current else a.category,
                        payment_issue=None if d.current and d.current not in PAYMENT_KINDS else a.payment_issue)
        screens = [x for x in opened if getattr(x, "kind", "") in ("error_screen", "avabet_page", "withdrawal_request")]
        if screens and not a.category and not a.payment_issue and not words.strip():
            page = next((x.fields.get("page") for x in screens if x.fields.get("page")), None)
            topic = page or ("withdrawal" if any(x.kind == "withdrawal_request" for x in screens) else None)
            if topic or any(x.kind == "error_screen" for x in screens):
                a = replace(a, category=topic or d.current if (topic or d.current) in PAYMENT_KINDS else topic,
                            understood=True, signal=a.signal if a.signal not in (None, "not_understood")
                            else "new_request", payment_unclear=False)
        errors = [x for x in opened if getattr(x, "kind", "") == "error_screen"]
        if errors and not forced and not _NOT_ARRIVED_WORDS.search(words):
            # retest 8.12 п.4: the screen of an error / a refusal says itself what happened: not "did it fail or was
            # the money charged?", not the question about the time - the answer is by the message on the screen
            page = next((x.fields.get("page") for x in errors if x.fields.get("page")), None)
            a = replace(a, payment_unclear=False, payment_issue=None, understood=True,
                        category=a.category or page or d.current,
                        signal=a.signal if a.signal not in (None, "not_understood") else "new_request")
        if has_media and not words.strip() and not forced and any(
                getattr(x, "kind", "") not in ("photo", "document", "unread") for x in opened):
            # retest 11.12 п.9: a USSD window / a page sent without words was "not understood" and got the 12 buttons
            # of all the topics; the server read the file, the answer is about what is on it
            a = replace(a, understood=True, signal=a.signal if a.signal != "not_understood" else None)
        if forced:
            return a, False
        requests = [x for x in opened if getattr(x, "kind", "") == "withdrawal_request"
                    and x.fields.get("status") != "failed"]
        if requests and not a.payment_issue and not a.payment_unclear and d.awaiting != "payment_kind" \
                and (d.payment is None or d.payment.kind == "withdrawal") and not _DEPOSIT_WORDS.search(words) \
                and (not words.strip() or _NOT_ARRIVED_WORDS.search(words)):
            # retest 11.12 п.6: the request from the AvaBet history (Etisalat Cash 1200 EGP of 27.11, "Одобрено" of
            # 29.07) with "the withdrawal did not come" or alone: a withdrawal case at once - its date is on the screen,
            # so the bot neither answers "withdrawals take up to 24 h, has it come?" nor asks when it was created
            a = replace(a, category="withdrawal", payment_issue="withdrawal", understood=True, off_topic=False,
                        noise=False, signal="new_request" if d.current != "withdrawal" else "progress")
        if _WITHDRAW_WORDS.search(words) and _NOT_ARRIVED_WORDS.search(words) and not _DEPOSIT_WORDS.search(words) \
                and not a.payment_issue and not a.payment_unclear and d.awaiting != "payment_kind" \
                and not playbook.MONEY_NOT_ARRIVED.search(words):
            # retest 11.12 п.6: "السحب موصلش" (the withdrawal did not come) is a withdrawal case, as "الايداع مجاش" is
            # a deposit one
            a = replace(a, category="withdrawal", payment_issue="withdrawal", understood=True, off_topic=False,
                        noise=False, signal="new_request" if d.current != "withdrawal" else "progress")
        if _DEPOSIT_MISSING.search(words) and not a.payment_issue and not a.payment_unclear \
                and d.awaiting != "payment_kind":
            kind = "withdrawal" if d.current == "withdrawal" and not re.search(r"[اإأ]يداع|شحن", words) else "deposit"
            a = replace(a, category=kind, payment_issue=kind, understood=True, off_topic=False, noise=False,
                        signal="new_request" if d.current != kind else "progress")
        receipts = [x for x in opened if getattr(x, "kind", "") == "payment_receipt"]
        direction = next((x.fields.get("direction") for x in receipts if x.fields.get("direction")), None)
        dep, wd = bool(_DEPOSIT_WORDS.search(words)), bool(_WITHDRAW_WORDS.search(words))
        kind_now = a.payment_issue or (a.category if a.category in PAYMENT_KINDS else None)
        want = ("deposit" if dep and not wd else "withdrawal" if wd and not dep else
                "deposit" if not (dep or wd) and direction == "outgoing" else
                "withdrawal" if not (dep or wd) and direction == "incoming" else None)
        if playbook.MONEY_NOT_ARRIVED.search(words) and not (dep or wd or direction) and d.payment is None \
                and d.current not in PAYMENT_KINDS and not a.payment_unclear and d.awaiting != "payment_kind":
            # Retest 2.12 п.8: "والفلوس ليسه مجاتيش" (the money has not come yet) says neither deposit nor
            # withdrawal: the model's guess is not used, the bot asks with two buttons
            return replace(a, payment_issue=None, category=None if a.category in PAYMENT_KINDS else a.category,
                           understood=True, off_topic=False, noise=False, greeting=False), True
        if not kind_now and receipts and _NOT_ARRIVED_WORDS.search(words) and not a.payment_unclear:
            # "деньги еще не пришли" + a wallet receipt: a payment case even if the model missed it (п.8); the kind
            # comes from the words / the direction of the transfer, or is asked with buttons below
            if want:
                a = replace(a, category=want, payment_issue=want, understood=True, off_topic=False, noise=False,
                            signal="new_request" if d.current != want else "progress")
                kind_now = want
        if kind_now and want and want != kind_now:
            a = replace(a, category=want if a.category in (None, *PAYMENT_KINDS) else a.category,
                        payment_issue=want if a.payment_issue else None)
            kind_now = want
        undecided = receipts and not (dep or wd or direction) and d.payment is None \
            and d.current not in PAYMENT_KINDS and not a.payment_unclear
        if undecided and (kind_now or _NOT_ARRIVED_WORDS.search(words)):
            return a, True
        if receipts and has_media and not words.strip() and not kind_now and d.payment is None \
                and d.current in (None, UNKNOWN_ISSUE):
            # retest 11.12 п.6/п.9: a receipt sent alone - the bot asked "how long ago?" (MBank, the date is on it) or
            # put a template button "المبلغ كذا"; it asks with two buttons whether it is a deposit or a withdrawal,
            # and the case takes the amount and the date from the receipt
            return replace(a, category=None, understood=True), True
        return a, False

    def _remember_receipt(self, d: Dialogue, seen: tuple, media: tuple[Media, ...] = (),
                          duplicate: dict | None = None) -> None:
        """The last receipt the server read: counted for the payment case now or after the next answer."""
        files = sorted({_file_kind(m) for m in media} - {"picture"})
        found = [x for x in seen if getattr(x, "kind", "") in ("payment_receipt", "withdrawal_request")]
        if found:
            # retest 11.12 п.5: two Mercado Pago receipts (150 000 and 50 000 ARS) in one message - both are counted,
            # not only the last one
            x = found[-1]
            d.last_receipt = {"kind": x.kind, "fields": dict(getattr(x, "fields", {}) or {}),
                              "file": " + ".join(files), "duplicate": duplicate,
                              "more": [{"kind": y.kind, "fields": dict(getattr(y, "fields", {}) or {})}
                                       for y in found[:-1]]}
        if seen and not any(getattr(x, "kind", "") in ("payment_receipt", "withdrawal_request") for x in seen):
            # retest 8.12 п.1: the AvaBet deposit page ("Pending") came after a Vodafone Cash receipt of 450 EGP sent
            # earlier in the chat, and the case took that old receipt as if it were this screenshot ("receipt
            # received", 450 EGP). A new screenshot that is not a receipt replaces the remembered one; only a broken /
            # unread file keeps it (the player may resend that one)
            if any(getattr(x, "opened", True) and not getattr(x, "unread", False) for x in seen) \
                    or d.payment is not None:
                d.last_receipt = None

    def _media_unreadable(self, ctx: _Ctx) -> bool:
        """Retest 30.11 п.3/п.10: "could not open the file" only if no attached file was actually opened."""
        if not ctx.media_read:
            return not ctx.analysis.media_understood
        return not any(getattr(x, "opened", True) for x in ctx.seen)

    def _geo_method(self, d: Dialogue, method: str | None) -> str | None:
        if not method:
            return None
        methods = self._geo_methods(d)
        if not methods:
            return method
        base = method.split(" (")[0].lower()
        return next((m for m in methods if m.split(" (")[0].lower() == base), method)

    def _media_facts(self, ctx: _Ctx, task: Task) -> tuple[str, ...]:
        """Facts for the composer about the files of this turn: what they are and what may be said about them."""
        if not ctx.media:
            return ()
        if not ctx.media_read:
            return (NOT_RECEIPT_FACT,) if ctx.not_receipt else ()
        seen = ctx.seen
        opened = [x for x in seen if getattr(x, "opened", True)]
        d = ctx.d
        facts: list[str] = []
        time_task = task in (Task.ASK_WAIT_TIME, Task.CLARIFY_WAIT_TIME)
        if len(opened) < len(ctx.media) and task is not Task.MEDIA_UNREADABLE:
            facts.append(UNOPENED_FACT)
        if ctx.not_receipt:
            facts.append(NOT_RECEIPT_FACT)
        if any(getattr(x, "unread", False) for x in opened):
            facts.append(UNREAD_FACT)
        kind = d.payment.kind if d.payment else ctx.analysis.payment_issue  # a receipt matters only for a case
        wrong = [x for x in opened if x.kind in ("ussd_window", "sms_draft", "avabet_page", "chat_screenshot")
                 or (x.kind == "withdrawal_request" and kind == "deposit")]
        # retest 8.12 п.6: before the case is known a request from the AvaBet history is also what the player shows
        receipts = [x for x in opened if x.kind in (_receipt_kinds(kind) if kind else
                                                     ("payment_receipt", "withdrawal_request"))]
        errors = [x for x in opened if x.kind == "error_screen"]
        if wrong and not receipts:
            what = "; ".join(str(x).split(":", 1)[0] for x in wrong)
            if time_task:
                facts.append(f"the attached screenshot ({what}) is NOT a receipt. Say in ONE short phrase what is on it "
                             "(only what the [attached ...] line says), then ask the question of your task. Do not "
                             "ask for a file in this message")
            elif kind or task is Task.COLLECT_PAYMENT_DETAILS:
                facts.append(WRONG_SCREEN_FACT.format(what=what))
            else:
                facts.append(f"the attached screenshot is: {what}. Say briefly what you see on it (only what the "
                             "[attached ...] line lists, e.g. the page to choose a method) and ask what the question "
                             "is. There is no request and no receipt on it: never say you see one, and never name an "
                             "amount, time or status")
        if wrong and receipts:
            # retest 11.12 п.1: the AvaBet deposit page ("Pending") came in the same turn as a Vodafone Cash receipt of
            # 450 EGP sent just before it, and the reply spoke of the page as of the receipt
            what = "; ".join(str(x).split(":", 1)[0] for x in wrong)
            facts.append(f"of the attached files only the receipt is a receipt; the other one ({what}) is NOT a "
                         "receipt and NOT a payment: if you mention it, name it separately, and never give its amount, status "
                         "or time as those of the payment")
        if errors:
            facts.append(ERROR_SCREEN_FACT)
            if any(_DOCS_REQUEST.search(str(x.fields.get("error_text") or x)) for x in errors):
                facts.append(DOCS_REQUEST_FACT)
        if receipts:
            facts.append("the receipt in the [attached ...] line was read by the server: take the method, amount, date "
                          "and time and status ONLY from it, and do NOT ask again for what it shows")
            facts.append("never ask the user to confirm what was read from the file («is that right?», «is this "
                         "correct?») and never ask which amount / date is right, even if the file differs from what "
                         "the user wrote: a specialist checks the file")  # retest 18.12 п.1
            if time_task:  # retest 8.12 п.6: "сколько прошло времени?" as if no receipt had come
                shown = next((str(x.fields["amount"]) for x in receipts if x.fields.get("amount")), None)
                facts.append("start with ONE short phrase that you received the receipt (name only what the [attached "
                             "...] line lists, e.g. the amount); the waiting time is not taken from the receipt, so "
                             "then ask the question of your task")
                if shown:  # retest 11.12 п.6: "the amount and the date on the photo are unclear" - the amount was read
                    facts.append(f"the amount on the receipt IS read: {shown}. Name it as read; never say the amount "
                                 "is unclear or ask for it. Only the date and time are not on the receipt")
            names = {"method": "the payment method", "amount": "the amount", "datetime": "the date and time"}
            known = d.payment.details if d.payment else {}
            unread = [v for k, v in names.items() if not any(x.fields.get(k) for x in receipts)
                      and not (k == "method" and known.get("method") == RECEIPT_METHOD)]
            if unread:  # retest 2.12 п.6: "I see MBank, the amount and time are there" and then "what amount?"
                facts.append(f"NOT read from the receipt: {', '.join(unread)}. Never say the receipt shows "
                             f"{' or '.join(unread)}; if you need it, ask for it simply")
        return tuple(facts)

    @staticmethod
    def _foreign_data(label: str, d: Dialogue) -> bool:
        """Retest п.1: a model button with a number the user has not written in THIS dialogue.

        The model copied the wallet 01001982785 and "800 pounds" from the reference dialogues of the prompt
        (they are the same for every chat; there is no memory shared between players) and offered amount
        variants ("1000 / 500 / 2000"). A button never carries the user's data or a number they did not say.
        """
        numbers = re.findall(r"\d+", label)
        if not numbers:
            return False
        said = "\n".join(t.text for t in d.history if t.role == "user")
        said_digits = re.sub(r"\D", " ", said).split()
        return any(len(n) >= 2 and n not in said_digits and n not in ("24",) for n in numbers) \
            or bool(_AMOUNT_LABEL.search(label))

    @staticmethod
    def _strip_method_list(text: str, methods: list[str]) -> str:
        """Retest п.10: the methods are buttons, so a list of them in the text goes away."""
        if not methods:
            return text
        names = re.compile("|".join(re.escape(m) for m in sorted(methods, key=len, reverse=True)), re.I)

        def is_list(chunk: str) -> bool:
            if len(names.findall(chunk)) < 2:
                return False
            rest = re.sub(r"[\s·•,;:/|\-–—()\[\]]+|\b(or|and|или|и|أو|و|ou|et|o|y)\b", " ", names.sub(" ", chunk), flags=re.I)
            return len(rest.strip()) <= 3

        text = re.sub(r"\[[^\]\n]*\]", lambda m: "" if is_list(m.group(0)) else m.group(0), text)
        lines = [ln for ln in text.split("\n") if not is_list(ln)]
        out = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
        return re.sub(r"[ \t]+([.,:?!؟])", r"\1", re.sub(r"[ \t]{2,}", " ", out)).strip() or text

    def _mixed_script(self, label: str, d: Dialogue) -> bool:
        """п.24: a model button in a non-Latin reply language with Latin words inside ("مش عارف أف open السجل"),
        or Russian words on a button in another language (retest п.7)."""
        if d.language not in CYRILLIC_LANGUAGES and _CYRILLIC.search(label):
            return True
        if d.language not in ("ar", "am", "ky", "ru"):
            return False
        rest = label
        for m in self._geo_methods(d) + ["AvaBet", "Ava.bet", "ID", "SMS", "PIN", "KYC", "2FA", "Telegram", "e-mail"]:
            rest = re.sub(re.escape(m), "", rest, flags=re.I)
        return bool(re.search(r"[A-Za-z]{2,}", rest))

    def _context_facts(self, d: Dialogue, task: Task) -> tuple[str, ...]:
        """Facts every reply may need: GEO payment methods (п.6/24) and the support contact by language (п.15)."""
        facts: list[str] = []
        if d.current == "partnership" and task not in (Task.GOODBYE, Task.ASK_RESOLVED):
            facts.append("answer the question itself: do not ask what the user sees on the screen and do not say goodbye")
        if d.payment and d.payment.within_norm and d.current == d.payment.kind:
            facts.append("24 hours have not passed since the payment: do not ask for the payment method, the amount or a "
                         "receipt, and give no buttons")
        if self._guest(d) and task is not Task.RISK_GUEST:
            facts.append(GUEST_FACT)
        topic = d.payment.kind if d.payment else d.issue.category if d.current else None
        if topic in PAYMENT_KINDS or task in (Task.CLARIFY_PAYMENT_KIND, Task.COLLECT_PAYMENT_DETAILS):
            methods = self._geo_methods(d)
            if methods:
                facts.append(f"payment methods available in the user's GEO ({d.country}): {', '.join(methods)}. "
                             "List or suggest only these, written exactly as here (never translated or transliterated)")
            else:
                facts.append("the payment methods of the user's GEO are not known: do not list or suggest specific "
                             "methods, if needed ask the user to write the method")
            named = d.payment.details.get("method") if d.payment else None
            facts.append("the payment method is on the receipt the user sent (the server did not read its name): "
                         "do NOT ask for it and do not name one" if named == RECEIPT_METHOD else
                         f"payment method named by the user: {named}" if named else
                         "the user has NOT named a payment method: do not name or assume one")
        if task in (Task.HANDOFF, Task.RISK_SUPPORT):
            # Retest п.9: the colleague continues in THIS chat; another channel would split the case in two
            facts.append("do NOT mention any e-mail, Telegram bot or other channel: the colleague continues here")
            return tuple(facts)
        support = "support-ar@ava.bet" if d.language == "ar" else "support-en@ava.bet"
        facts.append(f"general support e-mail for this user: {support}; payments: Telegram {PAYMENT_BOT} (always first) "
                     "or payment-support@ava.bet; closing the account / self-exclusion: block@ava.bet; documents: "
                     f"security@ava.bet; becoming an agent, the agent program: Telegram {AGENT_BOT}; the partner "
                     f"(affiliate) program: Telegram {AFFILIATE_MANAGER}; offers of cooperation: info@ava.bet. "
                     "Give only the contact that fits the question, no other addresses")
        return tuple(facts)

    def _finish_text(self, text: str, task: Task, d: Dialogue) -> str:
        """Plain text for Consultant (п.16), contact by language (п.15), handoff without a question (п.13),
        the question to the user in its own paragraph (п.25)."""
        if not self.cfg.markdown:
            text = _MARKDOWN.sub(lambda m: m.group(1) or m.group(2), text)
        if d.language == "ar":
            text = text.replace("support-en@ava.bet", "support-ar@ava.bet")
        text = tidy(text.strip())  # 29.12: Telegram links, Telegram before the e-mail, a line per menu path
        sentences = [x for x in _split_sentences(text) if x.strip()]
        if task in (Task.HANDOFF, Task.RISK_SUPPORT):
            if len(sentences) > 1:  # retest п.9: no "you can also write to payment-support@ / @AVAPayment_bot"
                kept = [x for x in sentences if not _CHANNEL.search(x)]
                if kept and len(kept) < len(sentences):
                    for x in sentences:
                        if x not in kept:
                            text = text.replace(x.strip(), "")
                    text = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", text)).strip()
                    sentences = kept
            while len(sentences) > 1 and sentences[-1].rstrip().endswith(("?", "؟")):
                text = text[:text.rstrip().rfind(sentences[-1].strip())].rstrip()
                sentences = sentences[:-1]
            return text
        if len(sentences) > 1 and sentences[-1].rstrip().endswith(("?", "؟")):
            last = sentences[-1].strip()
            head = text[:text.rfind(last)].rstrip()
            if head and not text[:text.rfind(last)].endswith("\n\n"):
                text = head + "\n\n" + last
        return text

    async def _checked(self, req: ComposeRequest, composed):
        sources = [self.kb.document(), *(t.text for t in req.history if t.role in ("user", "operator")),
                   req.user_text, *req.facts]  # not the model's own buttons: they may carry copied data (retest п.1)
        problems = self._problems(req, composed.text, sources)
        if not problems:
            return composed
        log.warning("fact check failed (%s): %s", req.task.value, "; ".join(problems))
        note("fact_check_failed")
        retry = await self.llm.compose(replace(req, fix_hint=GuardResult(problems).hint()))
        if not self._problems(req, retry.text, sources):
            return retry
        # Retest п.11: instead of a canned "Could you tell me more?", keep the sentences of the draft that pass
        repaired = self._repair(req, retry.text, sources) or self._repair(req, composed.text, sources)
        if repaired:
            note("fact_check_repaired")
            return Composed(repaired, retry.result, retry.options)
        return await self._fallback(req)

    def _problems(self, req: ComposeRequest, text: str, sources: list[str]) -> tuple[str, ...]:
        problems = check_reply(text, sources=sources).problems
        if req.must_have and req.must_have not in telegram_links(text):
            problems += (f"the link {req.must_have} is missing: give it exactly",)
        if req.task not in (Task.HANDOFF, Task.RISK_SUPPORT) and promises_handoff(text):  # п.4
            problems += ("promises to connect / pass to an operator, but there is no hand-off: never say that",)
        if BROKEN_CHAR in (text or ""):  # retest 29.11 п.3: the model sometimes emits "��" inside a word
            problems += ("broken characters (�) in the text: write every word in full; payment methods exactly as "
                         "in the list of the GEO, in Latin letters",)
        if req.payment_kind and req.task not in (Task.ANSWER,):
            # retest 2.12 п.5: the card had 22 200 XOF, the player read "1 000 XOF" (a number of the knowledge base):
            # in a payment case an amount is named only if the player or the receipt said it
            wrong = amounts_not_in(text, sources[1:])
            if wrong:
                problems += (f"amount {wrong[0]} is not what the player wrote or the receipt shows: name only that "
                             "amount, or none",)
        if normalize(req.language) not in CYRILLIC_LANGUAGES and _mixed_with_russian(text):  # retest п.7
            problems += ("Russian words in a reply in another language (e.g. a menu path from the knowledge base): "
                         "translate the names of the sections into the reply language",)
        return problems

    def _repair(self, req: ComposeRequest, text: str, sources: list[str]) -> str | None:
        """The draft without the sentences that break a rule; None if nothing useful is left."""
        part = replace(req, must_have=None)
        paragraphs = []
        for para in re.split(r"\n\s*\n", text or ""):
            lines = []
            for line in para.split("\n"):  # the lines of a list (menu paths) stay lines
                kept = [x.strip() for x in _split_sentences(line) if x.strip() and not self._problems(part, x, sources)]
                if kept:
                    lines.append(" ".join(kept))
            if lines:
                paragraphs.append("\n".join(lines))
        out = "\n\n".join(paragraphs).strip()
        return out if len(out) >= 15 and not self._problems(req, out, sources) else None

    async def _fallback(self, req: ComposeRequest) -> Composed:
        """Last resort: the KB answer as is (no styling) or a fixed text for the task.

        Retest п.11: the fixed text follows the topic, never repeats the previous bot message, introduces the
        persona if it has not been done, and comes with buttons (sub-questions of the topic or popular requests).
        """
        note("fallback")
        options: tuple[Option, ...] = ()
        if req.kb and (req.task in (Task.ANSWER, Task.PAYMENT_WITHIN_NORM) or req.kb[0].id.startswith("playbook-")):
            candidates, result = [req.kb[0].answer], "Full"
        elif req.task is Task.ANSWER and req.category == "partnership":  # 29.12 п.5: not "what do you see on the screen?"
            play = playbook.PLAYS["program_clarify"]
            candidates, result, options = [play.text(req.language)], "Partial", play.options
        elif req.task in (Task.ANSWER, Task.CLARIFY_UNRECOGNIZED, Task.DEFLECT_OPERATOR, Task.NUDGE):
            cat = BY_KEY.get(req.category or "")
            label = cat.label.lower() if cat and cat.questions else None
            candidates = ([f"I'll help you with your {label} question right here. What exactly happens: what do you "
                           "see on the screen?",
                           f"Let's sort it out together. Please choose what is closest to your {label} question, or "
                           "describe it in a few words."] if label else
                          ["I'm here and ready to help right away. Please describe what happened in a few words.",
                           "Let's sort it out together. Please choose the closest topic below or write what "
                           "happened."])
            result = "Partial"
            options = (tuple(Option(cat.question_id(i), q) for i, q in enumerate(cat.questions)) if label else
                       self._top_options(tuple(t[0] for t in TOP_REQUESTS)))
        else:
            candidates, result = [FALLBACK_TEXTS.get(req.task, FALLBACK_TEXTS[Task.ANSWER])], "Partial"
        if req.introduce and req.task not in (Task.HANDOFF, Task.RISK_SUPPORT, Task.GOODBYE):
            candidates = [f"My name is {req.persona.name}. {c}" for c in candidates]
        previous = {t.strip() for t in req.previous_bot_texts}
        text = candidates[0]
        for c in candidates:
            try:
                localized = (await self.llm.localize([c], req.language))[0]
            except Exception:
                log.exception("localize failed")
                localized = c
            text = localized
            if localized.strip() not in previous:
                break
        return Composed(text, result, options)  # type: ignore[arg-type]


    async def _show_category(self, d: Dialogue, category_key: str) -> Outcome:
        cat = BY_KEY[category_key]
        if d.persona is None:
            d.persona = self.personas.assign(d.country)
        if d.language is None:
            d.language = normalize(d.platform_language) or DEFAULT_LANGUAGE
        d.switch_issue(cat.key)
        options = tuple(Option(cat.question_id(i), q) for i, q in enumerate(cat.questions))
        prompt = f"{cat.label}: please choose a question or type your own."
        if self.policy.mode(d.language) == "pivot":
            texts = await self.translator.from_pivot([prompt, *[o.label for o in options]], "en", d.language)
            text, options = texts[0], tuple(Option(o.id, lbl) for o, lbl in zip(options, texts[1:]))
        else:
            options = await self._localize(options, d.language)
            text = (await self.llm.localize([prompt], d.language))[0]
        d.history.append(Turn("user", f"[clicked {cat.label}]"))
        d.history.append(Turn("bot", text))
        d.remember_sent(text)
        return Outcome().add(Say(text, options, None, None, cat.key))

    async def _localize(self, options: tuple[Option, ...], language: str) -> tuple[Option, ...]:
        if not options or normalize(language) == "en":
            return tuple(options)
        labels = await self.llm.localize([o.label for o in options], language)
        return tuple(Option(o.id, lbl) for o, lbl in zip(options, labels))

    def _parse_variant(self, variant: str, d: Dialogue) -> dict:
        if variant in PLAY_BUTTONS:  # retest 2.12: the buttons of the fixed answers
            forced = dict(PLAY_BUTTONS[variant])
            if "category" in forced:
                forced["new_topic"] = True  # the click picks the topic: never "progress" of the previous one
            return forced
        if variant in TOP_BY_ID:
            _, label, category, question = TOP_BY_ID[variant]
            forced = {"category": category, "question": question}
            if variant.endswith("_missing"):
                forced["payment_issue"] = category
            return forced
        if variant == "pay:charged":
            kind = d.current if d.current in PAYMENT_KINDS else "deposit"
            return {"category": kind, "payment_issue": kind, "question": f"{kind} charged but not credited",
                    "payment_kind": "charged"}
        if variant == "pay:failed":
            kind = d.current if d.current in PAYMENT_KINDS else "deposit"
            return {"category": kind, "question": f"{kind} payment failed with an error", "payment_kind": "failed"}
        if variant.startswith("method:"):
            idx = variant.split(":", 1)[1]
            methods = self._geo_methods(d)
            method = OTHER_METHOD if idx == "other" else methods[int(idx)] if idx.isdigit() and int(idx) < len(methods) else None
            return {"method": method, "label": method} if method else {}
        if variant.startswith("wait:"):
            day = {o.id: v for o, v in WAIT_DAY_OPTIONS}.get(variant)
            if isinstance(day, dict):  # retest 18.12 п.2: "Today" / "Yesterday": the hours are counted by code
                return {"payment_when": dict(day)}
            return {"wait_hours": day if day is not None else {o.id: h for o, h in WAIT_OPTIONS}.get(variant)}
        if variant.startswith("confirm:"):
            return {"confirmation": variant.split(":", 1)[1]}
        if variant in d.offered:  # a free-form button the model offered in its last answer
            return {"label": d.offered[variant]}
        resolved = resolve_variant(variant)
        if resolved is None:
            return {}
        cat, question = resolved
        if question is None:
            return {"show_category": cat.key}
        idx = cat.questions.index(question)
        if (cat.key, idx) in COMPLAINT_SUBQUESTIONS:
            return {"category": COMPLAINT.key, "question": question}
        return {"category": cat.key, "question": question}

    @staticmethod
    def _apply_forced(a: Analysis, forced: dict) -> Analysis:
        changes: dict = {}
        if forced.get("category"):
            changes.update(category=forced["category"], understood=True, noise=False, off_topic=False)
            if a.signal in (None, "noise", "not_understood") or forced.get("new_topic"):
                changes["signal"] = "new_request"
        if forced.get("wait_hours") is not None:
            changes.update(wait_hours=forced["wait_hours"], wait_hours_max=forced["wait_hours"], understood=True,
                           signal="progress", noise=False)
        if forced.get("payment_when"):
            changes.update(payment_when=forced["payment_when"], wait_hours=None, wait_hours_max=None,
                           understood=True, signal="progress", noise=False)
        if forced.get("confirmation") in ("yes", "no"):
            changes.update(confirmation=forced["confirmation"], gratitude=False, understood=True, noise=False,
                           signal="closing" if forced["confirmation"] == "yes" else "not_helped")
        if forced.get("payment_issue"):
            changes.update(payment_issue=forced["payment_issue"], payment_unclear=False)
        if forced.get("method"):
            changes.update(payment_details={**a.payment_details, "method": forced["method"]}, signal="progress")
        if forced.get("label"):
            changes.update(understood=True, noise=False)
            if a.signal in (None, "noise", "not_understood"):
                changes["signal"] = "progress"
        return replace(a, **changes) if changes else a

    def _update_user_data(self, d: Dialogue, msgs: list[IncomingMessage]) -> None:
        for m in msgs:  # take only what the platform sent, never guess (ТЗ 7)
            if m.country and not d.country:
                d.country = m.country.upper()
            if m.timezone:
                d.timezone = m.timezone
            if m.channel:
                d.channel = m.channel
            if m.language_code:
                d.platform_language = normalize(m.language_code)
            if m.client_id:
                d.client_id = m.client_id
            if m.conversation_id:
                d.conversation_id = m.conversation_id

    def _update_language(self, ctx: _Ctx, from_text: bool, script: str | None = None, asked: bool = False) -> None:
        """ТЗ 8: language of the last message, but "ok" / "sir" / "40 min" must not flip it.

        Live chat 28.12: «الايداع مجاش» was answered in English. The alphabet of the message is stronger than the
        model's answer: the model only chooses between the languages of that alphabet (ru / ky, ar / fa).
        """
        d, a = ctx.d, ctx.analysis
        before = d.language
        detected = normalize(a.language) if from_text else None
        if not asked and script is None:
            detected = None  # only digits, brand names, "ok": nothing to learn the language from
        by_script = None if asked else language_by_script(
            script, detected if a.language_confident or not fits_script(d.language, script) else None, d.language,
            detected, d.platform_language, _geo_language(d))
        if by_script:
            lang = by_script
        elif detected and (a.language_confident or (d.language is None and d.platform_language is None)):
            lang = detected
        else:
            lang = d.language or d.platform_language or detected or DEFAULT_LANGUAGE
        d.language = lang
        d.language_info = {"platform": d.platform_language, "model": normalize(a.language),
                           "model_confident": bool(a.language_confident), "script": script, "before": before}
        if from_text and by_script and normalize(a.language) != by_script:
            log.warning("chat %s: the model says language %s (confident: %s), the text is in %s letters: %s", d.chat_id,
                        a.language, a.language_confident, script, by_script)
        # Tell Consultant once per change (it then keeps the chat in this language for operators too).
        if lang != d.platform_language and lang != d.chat_language_set:
            ctx.out.add(SetLanguage(lang))
            d.chat_language_set = lang

    def _sync_platform_history(self, d: Dialogue, items: list[PlatformMessage], current_ids: set) -> None:
        """Use the platform's chat history: restore context after a restart, notice a live operator.

        Consultant: fromId = null is the client, anything else an operator - or the bot itself
        (how to tell them apart is an open question to Uplatform), so the bot's own texts are
        recognised by content.
        """
        ours = {own_key(t.text) for t in d.history if t.role == "bot"} | set(d.sent_texts)
        restoring = not d.history
        for it in items:
            if it.id is not None and (it.id in current_ids or it.id in d.seen_platform_ids):
                continue
            if it.id is not None:
                d.seen_platform_ids.add(it.id)
            if it.from_id is None:
                if restoring:
                    d.history.append(Turn("user", it.text))
            elif restoring:
                d.history.append(Turn("bot", it.text))
            elif own_key(it.text) not in ours:
                d.history.append(Turn("operator", it.text))
                d.operator_joined = True

    def _tz(self, d: Dialogue) -> dt.tzinfo | None:
        """The user's time zone: what the user said about their clock, else from the platform, else from the GEO
        (unless the user said they are elsewhere); None without GEO (test review п.5)."""
        if d.utc_offset_minutes is not None:
            return dt.timezone(dt.timedelta(minutes=d.utc_offset_minutes))
        if d.zone_guess_rejected:  # "я в другой стране": neither the country nor the platform zone is theirs
            return None
        for name in (d.timezone, COUNTRY_TZ.get((d.country or "").upper())):
            if name:
                try:
                    return ZoneInfo(name)
                except Exception:  # unknown zone name
                    continue
        return None

    def _now_local(self, d: Dialogue) -> str | None:
        tz = self._tz(d)
        if tz is None:
            return None  # no GEO: the model must not resolve clock times (п.5)
        return self._clock().astimezone(tz).strftime(f"%A %Y-%m-%d %H:%M ({tz.key})")

    def _deadline_facts(self, d: Dialogue, hours: float, kind: str | None = None) -> tuple[str, ...]:
        """Facts computed by code, so the model never does date arithmetic.

        Test review п.3/п.5: one deposit term, "within 24 hours", and no exact clock time of the deadline.
        """
        facts = [f"time since the payment/request: about {hours:g} h"]
        usual = self.cfg.usual_payment_hours.get(kind or "")
        if usual is None:
            facts.append("use the usual term exactly as the knowledge base states it; do not name a clock time")
        else:
            facts.append(f"the usual term is within {usual:g} hours from the moment of the payment, and it has not "
                         f"passed yet. Say exactly that («within {usual:g} hours»). Never name a clock time or a date "
                         "when it ends and never another term")
        return tuple(facts)

    def _operator_summary(self, d: Dialogue, reason: str, a: Analysis) -> str:
        p = d.payment
        user_msgs = [t.text for t in d.history if t.role == "user"][-6:]
        lines = [
            "AI Support Bot -> L1",
            f"Reason: {reason}",
            f"Topic: {d.issue.key if d.current else 'unknown'}; unsuccessful attempts: {d.issue.failures}",
            f"Language: {d.language}; GEO: {d.country or 'unknown'}; device: {d.channel or 'unknown'}",
            f"Persona: {d.persona.name if d.persona else '-'}",
        ]
        if p:
            wait = f"{p.wait_hours:g}h" if p.wait_hours is not None else "not provided"
            lines.append(f"PAYMENT CASE: {p.kind}, waiting: {wait}")
            lines += self._card_payment_lines(d)
        if a.aggressive or a.complaint or (p and p.pushback):
            lines.append("Note: the client is upset")
        if d.account_number:
            lines.append(f"Account number given by the user: {d.account_number}")
        if d.previous_contact:
            lines.append(f"Previous contact: {d.previous_contact}")
        lines.append("Last user messages:")
        restore = getattr(self, "restore", None) or (lambda x: x)  # tokens of the privacy gateway -> originals
        lines += [f"- {restore(t)[:300]}" for t in user_msgs]
        return "\n".join(lines)[:4096]

    def _card_payment_lines(self, d: Dialogue) -> list[str]:
        """17.12 (the choice of the customer after the retest): the card keeps apart what the CLIENT said and what
        the bot READ in the file. A value read in the file never stands in the client's fields; it goes to its own
        block marked «read by the bot, check against the file» (OCR can take the balance for the amount).

        Retest 18.12 п.1: nothing read in the file is marked «confirmed by the client» (the player is never asked to
        confirm it); a difference with the player's words is a line «amounts do not match» with both values."""
        p = d.payment
        assert p is not None
        out = ["  CLIENT'S WORDS (со слов игрока):"]
        for k in ("method", "amount", "paid_at", "wallet"):
            value = str(p.details.get(k) or "").replace(" (confirmed by the client)", "")
            if not value or "(from the receipt" in value or value == RECEIPT_METHOD or k in p.from_file:
                out.append(f"    {k}: not said by the client")
                continue
            out.append(f"    {k}: {self._paid_at_for_card(d, value) if k == 'paid_at' else value}")
        for k in ("method_user_words", "wallet_note", "receipt_note"):
            if k in p.details:
                out.append(f"    {k}: {p.details[k]}")
        seen_method = p.details.get("method") if "method" in p.from_file else None
        if "receipt" not in p.details:
            out.append("  receipt / screenshot: not received")
            if seen_method and seen_method not in (OTHER_METHOD, RECEIPT_METHOD):
                out.append(f"  method read by the bot on a screenshot (проверить по файлу): {seen_method}")
            return out
        out.append(f"  receipt: {p.details['receipt']}")
        out.append("  READ BY THE BOT FROM THE FILE (прочитано ботом, проверить по файлу):")
        rf = p.receipt_fields or {}
        labels = (("method", "method"), ("amount", "amount"), ("datetime", "date/time"), ("status", "status"),
                  ("sender_last4", "wallet ends with"), ("transaction_last4", "transaction id ends with"))
        shown = False
        for key, label in labels:
            if rf.get(key):
                value = str(rf[key])
                if key == "datetime":
                    value = self._paid_at_for_card(d, f"{value} (from the receipt)").replace(
                        " (from the receipt)", "")
                unsure = {"amount": "amount", "datetime": "paid_at"}.get(key) in (p.receipt_unsure or [])
                out.append(f"    {label}: {value}" + (" (read with low certainty)" if unsure else ""))
                shown = True
        if not shown:
            out.append("    nothing could be read, see the file")
        titles = {"amount": "AMOUNTS DO NOT MATCH (суммы не совпадают)", "date": "DATES DO NOT MATCH (даты не совпадают)",
                  "method": "METHODS DO NOT MATCH (методы не совпадают)"}
        for problem in str(p.details.get("receipt_mismatch") or "").split("; "):
            what, _, rest = problem.partition(": ")
            if what in titles:
                out.append(f"  {titles[what]}: {rest}")
        for k in ("receipts", "other_screens", "receipt_duplicate"):
            if k in p.details:
                out.append(f"  {k}: {p.details[k]}")
        return out

    def _paid_at_for_card(self, d: Dialogue, value: str) -> str:
        """Retest 2.12 п.5: the card always has a date and an hour. The client's words ("امبارح الساعة 5 العصر",
        "yesterday at 5 pm") get the date and hour computed by code from the waiting time in the user's zone."""
        p = d.payment
        if re.search(r"\d{1,4}[./-]\d{1,2}(?:[./-]\d{2,4})?\D{0,5}\d{1,2}(?::\d{2}|\s?[ap]m|h)", value, re.I) \
                or p is None:
            return value
        tz = self._tz(d) or dt.timezone.utc
        now = self._clock().astimezone(tz)
        zone = getattr(tz, "key", None) or ("UTC" if tz is dt.timezone.utc else now.strftime("UTC%z"))
        if "(from the receipt" in value:
            # retest 11.12 п.5: "21 de octubre de 2026 13:44" read on the receipt went to the card as the client's
            # words; it is the receipt's own date, written as a number where it can be
            raw = value.split(" (from the receipt")[0]
            exact = moment(when_from_receipt(raw) or {}, now) if when_from_receipt(raw) else None
            if exact is not None and exact <= now:
                return f"{exact:%d.%m.%Y %H:%M} ({zone}); on the receipt: {raw}"
            return value
        # retest 8.12 п.5: "вчера в 5 вечера" is 07.12 17:00 - the day and the hour from the words / the parsed
        # answer; the waiting time is only an edge of a range (it gave 06.12 23:00)
        exact = moment_in_text(value, now) or (moment(p.when, now) if p.when else None)
        if exact is not None and exact <= now:
            return f"{exact:%d.%m.%Y %H:%M} ({zone}); client's words: {value}"
        if p.wait_hours is None:
            return value
        when = now - dt.timedelta(hours=float(p.wait_hours))
        return f"{when:%d.%m.%Y %H}:00 ({zone}, computed from the waiting time); client's words: {value}"

    @staticmethod
    def _contact_note(d: Dialogue, reason: str | None) -> str:
        outcome = "handed to L1" if d.handed_off else "resolved by the bot" if d.closed else f"closed ({reason})"
        parts = [f"topic: {d.issue.key if d.current else 'unknown'}", f"outcome: {outcome}"]
        if d.payment:
            parts.append(f"payment case: {d.payment.kind}, waiting {d.payment.wait_hours or '?'}h")
        if d.escalation_reason:
            parts.append(f"escalation reason: {d.escalation_reason}")
        return "; ".join(parts)


NOT_RECEIPT_FACT = (
    "the file the user just attached was read on the server: it is NOT a receipt or a payment screen (no payment "
    "details on it, e.g. an ordinary photo). Say politely, in one short sentence, that you cannot see a receipt or "
    "payment details on it, and ask for what is needed (a screenshot of the receipt from the wallet / payment app, "
    "or of the request in the AvaBet history), or what the question is; if it is not about a receipt, ask to "
    "describe the problem in words. Never name an amount, method, date or status from this file: there are none")
UNREAD_FACT = (
    "one of the attached files arrived and is fine, but it could not be read right now. Do NOT say it is broken or "
    "did not open and do NOT ask to send it again; ask the user to write in words what is on it (amount, date and "
    "time, method, status or the error text) and continue")
UNOPENED_FACT = (
    "one of the attached files could NOT be opened: say so in one short phrase and ask to send it again (a screenshot "
    "or photo). Never thank for a receipt and never say it was received")
WRONG_SCREEN_FACT = (
    "the attached screenshot is NOT a receipt ({what}). Say briefly what it is, explain the difference in one "
    "sentence: a receipt is the SMS from the wallet about the operation or a screenshot of the operation in the "
    "history of the wallet app (not a USSD window, not a message typed by the player or a draft, not a page of the "
    "AvaBet site), and ask for that. Never say the receipt was received and never name an amount, time or status "
    "from this screenshot")
RECEIPT_METHOD = "see the receipt (the wallet name was not read automatically)"
ERROR_SCREEN_FACT = (
    "the user sent a screenshot of an error / notice (the text is in the [attached ...] line, 'message on the "
    "screen'). Read it and answer by it, with the knowledge base: e.g. a daily withdrawal limit is reached -> the "
    "limit for today is used up, a new request can be created later; 'only the same method as the deposit' -> the "
    "money can be withdrawn only by the method used for the deposit. If the message gives the REASON (often in "
    "brackets after the error, e.g. '(Demande de documents. Veuillez contacter notre équipe de sécurité.)'), name "
    "that reason first, in the reply language, and say what to do about exactly it; do not replace it with a general "
    "list of conditions. Do NOT say you could not open or read the file and do not ask for a receipt")
# retest 8.12 п.4: "impossible to withdraw 22 200 XOF (document request, contact the security team)"
_DOCS_REQUEST = re.compile(r"demande de documents|[ée]quipe de s[ée]curit[ée]|service de s[ée]curit[ée]|"
                           r"documents? (?:request|required|requested)|request(?:ed)? (?:for )?documents|"
                           r"security (?:team|department|service)|запрос документов|служб\w* безопасност|"
                           r"طلب (?:ال)?(?:مستندات|وثائق)|(?:فريق|قسم) (?:ال)?(?:أمن|امن)", re.I)
DOCS_REQUEST_FACT = (
    "the reason on the screen is a DOCUMENT REQUEST from the security team: say that the withdrawal was stopped "
    "because the security service asked for documents, and that the player should write to security@ava.bet, "
    "attach a photo of the main page of the passport and of the page with the registration address, give the "
    "account number and describe the situation. Do not list the general withdrawal conditions and do not ask "
    "about the method or the status")
# Retest 18.12 п.2: the player's own words say something about the time (a number, a day, a part of the day)
_WHEN_WORDS = re.compile(
    r"hour|\bhrs?\b|\d\s*h\b|minute|\bmins?\b|\bdays?\b|week|today|yesterday|\bago\b|morning|evening|night|"
    r"час|минут|\bдн|\bдень|сутк|суток|недел|сегодня|вчера|позавчера|назад|утр|вечер|ноч|"
    r"ساع|دقيق|يوم|ايام|أيام|اسبوع|أسبوع|النهارد|امبارح|إمبارح|أمس|امس|صباح|مساء|بالليل|"
    r"heure|jour|semaine|hier|aujourd|matin|soir|hora|minuto|d[ií]a|semana|hoy|ayer|ma[nñ]ana|tarde|noche|"
    r"saat|dakika|gün|hafta|bugün|dün|\bsaa\b|\bsiku\b|\bwiki\b|\bleo\b|\bjana\b", re.I)
PAYMENT_TOPIC_OPTIONS = (Option("top:deposit_missing", "Deposit"), Option("top:withdrawal_missing", "Withdrawal"))
# Retest 2.12: the buttons under the fixed answers of playbook.py -> what the click means
PLAY_BUTTONS: dict[str, dict] = {
    "code:login": {"category": "account", "question": "Не приходит код подтверждения для входа в аккаунт."},
    "code:deposit": {"category": "deposit", "question": "Не приходит смс при пополнении"},
    "code:withdrawal": {"play": "code_withdrawal", "label": "the code for a withdrawal does not come"},
    "email:done": {"play": "email_done", "label": "I have confirmed the e-mail"},
    "email:not_received": {"play": "email_not_received", "label": "the confirmation letter did not come"},
    "email:wrong": {"play": "change_email", "label": "the e-mail in my account is wrong"},
    "cb:vip": {"play": "vip_cashback", "label": "VIP cashback"},
    "cb:refund": {"category": "complaint", "question": "Верните мои деньги! Хочу возврат средств."},
    "cb:withdraw": {"play": "how_withdraw", "label": "a withdrawal"},
    "prog:affiliate": {"program": "affiliate", "label": "Affiliate program"},
    "prog:agent": {"program": "agent", "label": "Agent program"},
    "bal:bet": {"play": "bet_missing", "label": "my winnings or a bet are missing"},
}
NO_USER_ID = {"", "0", "null", "none", "undefined", "00000000-0000-0000-0000-000000000000"}
GUEST_FACT = (
    "the user is NOT logged in to an account (the platform sent no user ID): nobody can look at their account and "
    "no colleague can be connected. Help yourself with the instructions of the knowledge base. Never offer, promise "
    "or mention an operator / a colleague, and never tell the user to log in in order to reach an operator")
GUEST_RISK_FACT = (
    "the user is NOT logged in, so no colleague can join: answer with care and without judgement, then say that the "
    "account can be blocked / a break taken by writing to block@ava.bet from the e-mail of the account (with the "
    "account number), and that limits and self-exclusion are in the Responsible Gaming section of the profile. Do "
    "not say a colleague is joining, do not talk about bonuses or betting")
GUEST_LAST_FACT = (
    "the previous answers did not solve the problem and no colleague can be connected (the user is not logged in): "
    "give the most complete instruction for this topic from the knowledge base (the most frequent scenario), "
    "step by step, and the support e-mail of the topic for the case it still does not work. Do not ask the user to "
    "log in to reach an operator")

# 16.12: «on the receipt I see X, date Y - is that right?» when the server read them with low certainty

_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _method_key(name: str) -> str:
    """"Vodafone Cash" / "vodafone-cash" / "VF-Cash" / "Etisalat Cash" / "e& money" -> one key per wallet."""
    n = re.sub(r"[^a-z&]", "", (name or "").lower())
    for key, marks in (("vodafone", ("vodafone", "vfcash")), ("etisalat", ("etisalat", "e&money", "e&")),
                       ("orange", ("orange",)), ("instapay", ("instapay",)), ("wave", ("wave",)),
                       ("mtn", ("mtn",)), ("airtel", ("airtel",)), ("mpesa", ("mpesa",)), ("opay", ("opay",)),
                       ("palmpay", ("palmpay",)), ("mercadopago", ("mercadopago",)), ("mbank", ("mbank",)),
                       ("tigo", ("tigo", "yas")), ("halopesa", ("halopesa",))):
        if any(m in n for m in marks):
            return key
    return ""


def _geo_language(d: Dialogue) -> str | None:
    return playbook.COUNTRY_LANGUAGE.get((d.country or "").upper())


def _time_in_words(words: str) -> bool:
    """Retest 18.12 п.2: the player's own words say when the payment was (hours, a date, a clock time, a day)."""
    return bool(words) and (date_in_text(words) is not None
                            or local_time_in_text(words) is not None
                            or bool(re.search(r"\d{1,2}\s*[:.]\s*\d{2}|\d{1,2}\s*(?:am|pm)\b", words.translate(_INDIC_DIGITS), re.I))
                            or bool(_WHEN_WORDS.search(words)))


def _not_an_amount(value: str, *wallets) -> bool:
    """A phone / wallet number is not an amount: 9+ digits without decimals, or the digits of the wallet."""
    digits = re.sub(r"\D", "", re.sub(r"[.,]\d{1,2}(?!\d)", "", value.translate(_INDIC_DIGITS)))
    if len(digits) >= 9 or re.match(r"\s*\+?0\d{7,}", value):
        return True
    return any(w and len(digits) >= 4 and digits in re.sub(r"\D", "", str(w)) for w in wallets)


def _said_number(value: str, words: str) -> bool:
    """The first number of ``value`` ("200 EGP", "401.51", "0115 413 3175") is written in ``words`` (separators and
    Arabic-Indic digits aside). A value without digits is always "said"."""
    m = re.search(r"\d[\d\s.,]*", value.translate(_INDIC_DIGITS))
    if not m:
        return True
    number = re.sub(r"\D", "", re.sub(r"[.,]\d{1,2}\s*$", "", m.group(0).strip()))  # "200.00" -> "200"
    said = re.sub(r"[\s.,]", "", (words or "").translate(_INDIC_DIGITS))
    return bool(number) and number in said


def _amount_number(text: str) -> float | None:
    """"1,500.00 EGP" / "1.500" / "TSh 5,000" / "1000 (from the receipt)" -> 1500.0 / 1500.0 / 5000.0 / 1000.0."""
    m = re.search(r"\d[\d\s.,]*", text or "")
    if not m:
        return None
    raw = re.sub(r"\s", "", m.group(0)).rstrip(".,")
    if "," in raw and "." in raw:
        raw = raw.replace(".", "").replace(",", ".") if raw.rfind(",") > raw.rfind(".") else raw.replace(",", "")
    elif "," in raw:
        raw = raw.replace(",", "") if len(raw.split(",")[-1]) == 3 else raw.replace(",", ".")
    elif raw.count(".") > 1 or ("." in raw and len(raw.split(".")[-1]) == 3):
        raw = raw.replace(".", "")
    try:
        return float(raw)
    except ValueError:
        return None


def _receipt_kinds(payment_kind: str | None) -> tuple[str, ...]:
    from ..privacy.local_model import RECEIPT_KINDS

    return RECEIPT_KINDS.get(payment_kind or "deposit", RECEIPT_KINDS["deposit"])


def _file_kind(m: Media) -> str:
    """For the L1 card: what the user attached (the file itself is in the chat)."""
    mime, name = (m.mime_type or "").lower(), (m.file_name or "").lower()
    if mime == "application/pdf" or name.endswith(".pdf"):
        return "PDF"
    if "word" in mime or name.endswith((".docx", ".doc")):
        return "Word"
    return "picture" if mime.startswith("image/") or not mime else "file"

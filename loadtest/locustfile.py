"""Load test of the bot through the same HTTP API the chat page uses (/demo/api/*).

One Locust user = one client chat: opens the chat, writes a few messages with pauses like a person, sometimes
sends a receipt (screenshot, photo, PDF, Word), closes the chat. Every request waits until the bot has answered,
so the response time is what the client sees: glueing pause (DEBOUNCE_SECONDS, 2 s) + local work (NER, OCR) +
the model.

Run against a TEST instance with the fake model (see loadtest/README.md), never against the live bot with a real
key: every message would cost tokens.

    locust -f loadtest/locustfile.py --host http://127.0.0.1:8100

Env:
  LT_THINK_MIN / LT_THINK_MAX   pause between a client's messages, s (default 4 / 12)
  LT_FILES_DIR                  folder with files to send (default tests/receipts; add your real screenshots)
  LT_USER / LT_PASSWORD         basic auth, if the instance is behind nginx with a password
  LT_TIMEOUT                    request timeout, s (default 120)
"""
from __future__ import annotations

import base64
import mimetypes
import os
import random
from pathlib import Path

import gevent
from locust import HttpUser, between, events, task

ROOT = Path(__file__).resolve().parent.parent
FILES_DIR = Path(os.environ.get("LT_FILES_DIR", ROOT / "tests" / "receipts"))
THINK = between(float(os.environ.get("LT_THINK_MIN", "4")), float(os.environ.get("LT_THINK_MAX", "12")))
TIMEOUT = float(os.environ.get("LT_TIMEOUT", "120"))
AUTH = (os.environ["LT_USER"], os.environ.get("LT_PASSWORD", "")) if os.environ.get("LT_USER") else None

MIME = {".heic": "image/heic", ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword", ".pdf": "application/pdf"}
GEOS = [("EG", "ar"), ("EG", "en"), ("NG", "en"), ("KE", "en"), ("CI", "fr"), ("JO", "ar"), ("KG", "ru")]

QUESTIONS = [
    "How can I get the welcome bonus on my first deposit?",
    "I forgot my password and cannot log in to my account",
    "What is the minimum amount for withdrawal to Vodafone Cash?",
    "How do I verify my account, which documents do you need?",
    "Why was my bet on the football match cancelled?",
    "Как отыграть бонус в казино и какой вейджер?",
    "Comment faire un dépôt avec Orange Money s'il vous plaît?",
    "كيف يمكنني سحب الأرباح إلى فودافون كاش؟",
    "The app is not opening on my Android phone after the update",
    "Can I change the phone number linked to my account?",
]
DEPOSIT_DIALOG = [
    "Hello, I made a deposit and the money did not arrive on my balance",
    "It was about 3 hours ago through Vodafone Cash",
    "The amount was 500 EGP, my account id is 48213377",
    "Ok thank you, I will wait for the answer",
]
WITHDRAW_DIALOG = [
    "I requested a withdrawal yesterday and still did not receive it",
    "It has been 30 hours already, the method is Orange Money",
    "Thank you for the help",
]


def _load_files() -> list[tuple[str, str, str]]:
    out = []
    for p in sorted(FILES_DIR.glob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        mime = MIME.get(p.suffix.lower()) or mimetypes.guess_type(p.name)[0]
        if not mime or not (mime.startswith("image/") or mime in MIME.values()):
            continue
        out.append((p.name, mime, base64.b64encode(p.read_bytes()).decode()))
    return out


FILES = _load_files()
IMAGES = [f for f in FILES if f[1].startswith("image/")]
DOCS = [f for f in FILES if not f[1].startswith("image/")] or IMAGES


@events.init.add_listener
def _announce(environment, **_):
    print(f"loadtest: {len(IMAGES)} images, {len(DOCS)} documents from {FILES_DIR}")


class ChatUser(HttpUser):
    wait_time = between(1, 5)  # pause before the same user opens the next chat

    def on_start(self):
        self.client.timeout = TIMEOUT
        if AUTH:
            self.client.auth = AUTH

    # ---------------------------------------------------------------- helpers

    def _new(self) -> str | None:
        self.geo, self.lang = random.choice(GEOS)
        with self.client.post("/demo/api/new", json={"geo": self.geo, "language": self.lang, "channel": "App_Android"},
                              name="1 new chat", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
                return None
            return r.json().get("chat_id")

    def _say(self, chat: str, text: str | None, name: str, file: tuple[str, str, str] | None = None) -> bool:
        body = {"chat_id": chat, "text": text, "geo": self.geo, "language": self.lang, "channel": "App_Android"}
        if file:
            body.update(with_file=True, file_name=file[0], file_mime=file[1], file_b64=file[2])
        with self.client.post("/demo/api/message", json=body, name=name, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
                return False
            reactions = r.json().get("reactions") or []
            types = {x.get("$type") for x in reactions}
            if not types & {"BotMessage", "BotReplyMessage", "InvokeOperator", "SupportBotMessage"}:
                r.failure("no reply from the bot")
                return False
            r.success()
            return "InvokeOperator" not in types  # handed to an operator: the bot is silent from now on

    def _close(self, chat: str) -> None:
        self.client.post("/demo/api/close", json={"chat_id": chat}, name="9 close chat")

    def _pause(self):
        gevent.sleep(THINK(self))

    def _dialog(self, lines: list[str], name: str):
        chat = self._new()
        if not chat:
            return
        for i, line in enumerate(lines):
            if i:
                self._pause()
            if not self._say(chat, line, name):
                break
        self._close(chat)

    # ------------------------------------------------------------------ mix

    @task(40)
    def short_question(self):
        self._dialog(random.sample(QUESTIONS, random.randint(1, 2)), "2 text")

    @task(25)
    def payment_dialog(self):
        self._dialog(random.choice([DEPOSIT_DIALOG, WITHDRAW_DIALOG]), "3 dialog")

    @task(25)
    def receipt_photo(self):
        chat = self._new()
        if not chat:
            return
        if self._say(chat, "Hello, I paid but the deposit is not on my balance", "3 dialog"):
            self._pause()
            if IMAGES:
                self._say(chat, "Here is the receipt", "4 photo", random.choice(IMAGES))
        self._close(chat)

    @task(10)
    def receipt_document(self):
        chat = self._new()
        if not chat:
            return
        if DOCS:
            self._say(chat, "My deposit is missing, the receipt is attached", "5 pdf/docx", random.choice(DOCS))
        self._close(chat)

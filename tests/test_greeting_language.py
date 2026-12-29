"""Live chat 29.12 (client 57): «Привет» was written before the bot joined, the greeting and the 12 category buttons
came in English. Consultant sends SetChat and the first message 13 ms apart."""
from __future__ import annotations

import asyncio

import pytest

from support_bot.consultant.models import parse_event
from support_bot.core.catalog import CATEGORIES
from support_bot.core.engine import GREETING, GREETINGS
from support_bot.core.language import SUPPORTED_LANGUAGES

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat


class Translator:
    def __init__(self, language, delay=0.0):
        self.language, self.delay, self.calls = language, delay, 0

    async def to_pivot(self, text, pivot, hint_language=None):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return text, self.language

    async def from_pivot(self, texts, pivot, target):
        return list(texts)


async def _open(*first: dict, wait: float = 0.3, translator=None, gap: float = 0.013) -> tuple[Harness, dict]:
    h = Harness(debounce=0.05)
    h.dispatcher.greeting_wait = wait
    if translator:
        h.engine.translator = translator
    h.dispatcher.submit(parse_event(set_chat()))
    if first:
        await asyncio.sleep(gap)
        for ev in first:
            h.dispatcher.submit(parse_event(ev))
    await h.dispatcher.drain()
    return h, h.consultant.sent[0]


def _labels(p: dict) -> list[str]:
    return [b["text"] for b in p["replyMarkup"]["buttons"]]


@pytest.mark.parametrize("text, platform, country, says, expected", [
    ("Привет", "en", "NL", None, "ru"),
    ("الايداع مجاش", "en", "EG", None, "ar"),
    ("ሰላም", "en", "ET", None, "am"),
    ("Салам, акчам келген жок", "ru", "KG", "ky", "ky"),
    ("Привет, где деньги", "ky", "KG", "ru", "ru"),
    ("Bonjour, mon dépôt", "en", "CI", "fr", "fr"),
    ("Hola", "en", "AR", "es", "es"),
    ("Habari", "en", "TZ", "sw", "sw"),
    ("hi, where is my money", "ar", "EG", "en", "en"),
    ("ok", "ar", "EG", None, "ar"),  # says nothing: the language of the player's interface
    (None, "fr", "CI", None, "fr"),  # only a file
])
async def test_greeting_in_the_language_of_the_first_message(text, platform, country, says, expected):
    ev = msg(text, language=platform, country=country,
             media=None if text else [{"$type": "MediaDocument", "id": "m1", "mimeType": "image/png"}])
    h, greet = await _open(ev, translator=Translator(says))
    assert greet["text"] == (GREETING if expected == "en" else GREETINGS[expected]["text"])
    if expected != "en":
        assert _labels(greet) == [GREETINGS[expected]["labels"][c.key] for c in CATEGORIES]
    assert [b["id"] for b in greet["replyMarkup"]["buttons"]] == [c.variant_id for c in CATEGORIES]
    assert not (await h.dialogue()).operator_joined
    assert len(h.consultant.sent) > 1  # the message itself is answered too


async def test_nothing_written_yet_is_greeted_in_english():
    _, greet = await _open(wait=0.05)
    assert greet["text"] == GREETING and _labels(greet)[0] == "Deposit"


async def test_russian_greeting_does_not_wait_for_the_model():
    tr = Translator("ru")
    await _open(msg("Привет", language="en", country="NL"), translator=tr)
    assert tr.calls == 0


async def test_slow_or_broken_model_does_not_hold_the_greeting(monkeypatch):
    monkeypatch.setattr("support_bot.core.engine.GREETING_TIMEOUT", 0.05)
    _, greet = await _open(msg("Bonjour", language="fr", country="CI"), translator=Translator("fr", delay=5))
    assert greet["text"] == GREETINGS["fr"]["text"]  # languageCode


async def test_click_right_after_the_greeting_stays_in_its_language():
    h, _ = await _open(msg("Привет", language="en", country="NL"), msg("Пополнение", language="en", variant="cat:deposit"))
    assert (await h.dialogue()).language == "ru"


def test_every_language_of_the_spec_has_a_greeting_that_fits_the_buttons():
    assert set(GREETINGS) == set(SUPPORTED_LANGUAGES) - {"en"}
    for lang, g in GREETINGS.items():
        assert set(g["labels"]) == {c.key for c in CATEGORIES} and "AvaBet" in g["text"], lang
        assert all(0 < len(x) <= 20 for x in g["labels"].values()), lang

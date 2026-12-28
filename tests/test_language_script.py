"""Live chat 28.12 (client 11): «الايداع مجاش» («the deposit did not come») was answered in English and the chat was
switched from AR to EN. The alphabet of the message is stronger than the language the model returns."""
from __future__ import annotations

import dataclasses

import pytest

from support_bot.core.language import language_by_script, script_of

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat

FIRST_ARABIC = [
    "الايداع مجاش", "الإيداع لم يصل", "ايداع", "فلوسي فين", "السلام عليكم", "الو", "عايز اسحب", "مش عارف اسحب فلوسي",
    "دفعت 500 جنيه Vodafone Cash ومجاش", "حولت من InstaPay ومفيش حاجة", "شحنت 200 EGP فودافون كاش", "محتاج مساعدة؟",
    "اريد التحدث مع موظف", "البونص منزلش", "ok الايداع مجاش", "رقم العملية VC82736451 مجاش",
]


def _model_says(h: Harness, language: str | None, confident: bool = True) -> None:
    orig = h.llm.analyze

    async def analyze(req):
        return dataclasses.replace(await orig(req), language=language, language_confident=confident)

    h.llm.analyze = analyze


def _chat_language(h: Harness) -> list[str]:
    return [p["languageCode"] for p in h.consultant.sent if p["$type"] == "ChangeChatLanguage"]


@pytest.mark.parametrize("platform", ["ar", "ar-EG", "en", None])
@pytest.mark.parametrize("text", FIRST_ARABIC)
async def test_first_message_in_arabic_is_answered_in_arabic(h: Harness, text, platform):
    _model_says(h, "en")

    async def localize(labels, language):
        return [f"[{language}] {x}" for x in labels]

    h.llm.localize = localize
    await h.send(set_chat(), msg(text, language=platform))
    d = await h.dialogue()
    assert d.language == "ar" and h.llm.compose_calls[-1].language == "ar"
    assert "en" not in _chat_language(h)
    assert d.language_info["model"] == "en" and d.language_info["script"] == "arabic"
    markup = h.consultant.sent[-1].get("replyMarkup") or {}
    labels = [b["text"] for b in (*markup.get("buttons", ()), *markup.get("rows", ()))]
    assert all(b.startswith("[ar]") for b in labels), labels


@pytest.mark.parametrize("text, model, confident, platform, expected", [
    ("پول من نیامده است", "fa", True, "en", "fa"),  # Persian, Urdu: the same letters, another language
    ("میری رقم نہیں آئی", "ur", True, None, "ur"),
    ("پول من نیامده است", "en", True, "fa", "fa"),
    ("депозит не пришёл", "en", True, "en", "ru"),
    ("акчам келген жок", "ky", True, "ru", "ky"),
    ("акчам келген жок", "en", True, "ky", "ky"),
    ("ገንዘቤ አልገባም", "en", True, "en", "am"),
    ("el deposit magash ya basha", "ar", True, "en", "ar"),  # Franco-Arabic: Latin letters, the model decides
    ("mon dépôt n'est pas arrivé", "fr", True, "en", "fr"),
    ("my name is محمد and my deposit did not arrive", "en", True, "ar", "en"),
])
async def test_other_scripts(h: Harness, text, model, confident, platform, expected):
    _model_says(h, model, confident)
    await h.send(set_chat(), msg(text, language=platform))
    assert (await h.dialogue()).language == expected


@pytest.mark.parametrize("text", ["ok", "500", "Vodafone Cash", "500 EGP", "VC82736451", "InstaPay 01012345678", "👍", "????"])
async def test_neutral_words_do_not_change_the_language(h: Harness, text):
    await h.send(set_chat(), msg("الايداع مجاش", language="ar"))
    _model_says(h, "en")
    await h.send(msg(text, language="ar"))
    assert (await h.dialogue()).language == "ar" and _chat_language(h) == []


async def test_language_still_follows_the_last_message(h: Harness):
    _model_says(h, "en")
    await h.send(set_chat(), msg("الايداع مجاش", language="ar"), msg("please answer me in detail", language="ar"))
    assert (await h.dialogue()).language == "en"
    await h.send(msg("لسه مجاش", language="ar"))
    assert (await h.dialogue()).language == "ar"


async def test_english_asked_for_in_arabic_letters_is_respected(h: Harness):
    await h.send(set_chat(), msg("ممكن انجليزي", language="ar"))
    assert (await h.dialogue()).language == "en"


def test_script_of_the_last_message_that_says_something():
    assert script_of(["hello", "الايداع مجاش", "ok"]) == "arabic"
    assert script_of(["الايداع مجاش", "hello my friend"]) == "other"
    assert script_of(["500", "Orange Cash"]) is None
    assert language_by_script("other", "ar") is None and language_by_script("cyrillic", "ar", "ky") == "ky"

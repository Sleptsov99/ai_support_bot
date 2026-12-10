"""Names and addresses by context ("my name is ...", "address: ...") in the 12 languages of the ТЗ."""
from __future__ import annotations

import pytest

from support_bot.core.llm import Turn
from support_bot.privacy import PrivateLLM, Redactor

from .test_privacy import Spy

NAMES = [
    ("en", "Hi, my name is Ahmed Mostafa and my deposit is missing", "Ahmed Mostafa", "deposit is missing"),
    ("en", "Full name: John Smith", "John Smith", None),
    ("ru", "Здравствуйте, меня зовут Иван Петров, не пришел депозит", "Иван Петров", "не пришел депозит"),
    ("ru", "ФИО: Петров Иван Сергеевич", "Петров Иван Сергеевич", None),
    ("ar", "مرحبا اسمي محمد أحمد علي ولم يصل الإيداع", "محمد أحمد علي", "لم يصل الإيداع"),
    ("ar", "الاسم الكامل: نور حسن", "نور حسن", None),
    ("ar-franco", "ana esmy Karim Adel w el deposit mawsalsh", "Karim Adel", "deposit mawsalsh"),
    ("fr", "Bonjour, je m'appelle Kouassi Yao, mon dépôt n'est pas arrivé", "Kouassi Yao", "dépôt"),
    ("es", "Hola, me llamo Juan Pérez", "Juan Pérez", None),
    ("tr", "Merhaba, benim adım Mehmet Yılmaz", "Mehmet Yılmaz", None),
    ("az", "Salam, mənim adım Elvin Məmmədov", "Elvin Məmmədov", None),
    ("sw", "Habari, jina langu ni Juma Mwita na amana haijafika", "Juma Mwita", "amana haijafika"),
    ("ky", "Саламатсызбы, менин атым Азамат Токтогулов", "Азамат Токтогулов", None),
    ("am", "ሰላም ስሜ አበበ በቀለ ነው", "አበበ በቀለ", "ነው"),
    ("af", "Hallo, my naam is Pieter van Wyk", "Pieter van Wyk", None),
    ("zu", "Sawubona, igama lami nguSipho Dlamini", "Sipho Dlamini", None),
]


@pytest.mark.parametrize("lang,text,name,kept", NAMES, ids=[n[0] + str(i) for i, n in enumerate(NAMES)])
def test_names_by_context(lang, text, name, kept):
    r = Redactor(secret=b"k")
    out = r.redact(text)
    for part in name.split():
        assert part not in out, (lang, out)
    assert "[NAME_" in out
    if kept:
        assert kept in out, (lang, out)
    assert r.restore(out) == text


ADDRESSES = [
    ("en", "My address is 12 Tahrir street, Giza. Deposit missing", "12 Tahrir street, Giza", "Deposit missing"),
    ("ru", "Мой адрес: ул. Ленина 5, кв. 12", "ул. Ленина 5, кв. 12", None),
    ("ar", "عنواني 5 شارع التحرير، الجيزة", "5 شارع التحرير، الجيزة", None),
    ("fr", "Mon adresse : Cocody, rue des Jardins 14", "Cocody, rue des Jardins 14", None),
    ("sw", "Anwani yangu ni Mtaa wa Uhuru 7", "Mtaa wa Uhuru 7", None),
]


@pytest.mark.parametrize("lang,text,addr,kept", ADDRESSES, ids=[a[0] for a in ADDRESSES])
def test_addresses_by_context(lang, text, addr, kept):
    r = Redactor(secret=b"k")
    out = r.redact(text)
    assert addr not in out and "[ADDRESS_" in out, out
    if kept:
        assert kept in out
    assert r.restore(out) == text


def test_ordinary_phrases_are_not_touched():
    r = Redactor(secret=b"k")
    for text in ["I live in Cairo", "my deposit of 1000 EGP did not arrive", "what is the name of the bonus?",
                 "Nour, Amal and Karim are words too", "adım adım anlatır mısınız", "Vodafone Cash, Orange Money"]:
        assert r.redact(text) == text, text


def test_bot_persona_name_is_not_masked():
    r = Redactor(secret=b"k")
    assert r.redact("Hi! My name is Mariam, how can I help?", context=False) == \
        "Hi! My name is Mariam, how can I help?"


async def test_gateway_masks_user_names_but_keeps_the_persona():
    spy = Spy()
    llm = PrivateLLM(spy, Redactor(secret=b"k"))
    from support_bot.core.llm import AnalyzeRequest
    await llm.analyze(AnalyzeRequest(text="my name is Ahmed Ali", history=(
        Turn("bot", "Hi! My name is Mariam, I'll help you"), Turn("user", "меня зовут Иван"))))
    seen = " ".join(spy.seen)
    assert "Ahmed" not in seen and "Иван" not in seen and "Mariam" in seen


def test_display_hides_names_cleanly():
    r = Redactor(secret=b"k")
    token = r.redact("my name is Ahmed").split("is ")[1]
    assert r.display(f"Thank you, {token}!") == "Thank you!"

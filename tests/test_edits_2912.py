"""Edits of 29.12: the 24 hours answer, Telegram contacts, L1 without an ID, menu paths, partner programmes."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from support_bot.app import build_engine
from support_bot.consultant.client import ConsultantError
from support_bot.core import playbook
from support_bot.core.actions import Option
from support_bot.core.kb import InMemoryKB
from support_bot.core.llm import Composed, Task
from support_bot.core.reply_format import AFFILIATE_MANAGER, AGENT_BOT, PAYMENT_BOT, tidy

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat

KB = Path(__file__).resolve().parents[1] / "support_bot" / "data" / "kb.md"


def guest(text: str | None = None, client: dict | None = None, **kw) -> dict:
    ev = msg(text, **kw)
    ev.pop("client")
    return {**ev, "client": client} if client else ev


def last(h: Harness) -> dict:
    return [p for p in h.consultant.for_chat("chat1") if p["$type"] in ("BotMessage", "BotReplyMessage")][-1]


def labels(h: Harness) -> list[str]:
    m = last(h).get("replyMarkup") or {}
    return [b["text"] for b in m.get("buttons", []) + m.get("rows", [])]


def model(h: Harness, **changes) -> None:
    """The model's reading of every turn, on top of the keyword NLU."""
    real = h.llm.analyze

    async def analyze(req):
        return replace(await real(req), **changes)

    h.llm.analyze = analyze


def writes(h: Harness, extra: str = "", options: tuple[str, ...] = ()) -> None:
    """The model adds its own question and buttons to every answer."""
    real = h.llm.compose

    async def compose(req):
        c = await real(req)
        return Composed(c.text + extra, c.result, c.options + tuple(Option(f"free:{i}", o) for i, o in enumerate(options)))

    h.llm.compose = compose


# ------------------------------------------------------------------------------------- п.1

@pytest.mark.parametrize("problem, lang", [("my deposit did not arrive", "en"), ("депозит не пришел", "ru"),
                                           ("withdrawal not received", "en")])
async def test_under_24_hours_there_is_no_question_and_no_buttons(h: Harness, problem, lang):
    writes(h, "\n\nWhich payment method did you use for this deposit?", ("I'll wait", "Check my history"))
    await h.send(set_chat(), msg(problem, language=lang), msg(variant="wait:lt2", language=lang))
    text = last(h)["text"]
    assert not labels(h) and "?" not in text
    assert text.count("\n• ") == 3
    if lang == "ru":
        assert "этот срок еще не истек" in text and "напишите нам в этот чат" in text
        assert "• на мобильной версии: Личный кабинет ► Профиль ► История переводов" in text
    await h.send(msg("where is my money?", language=lang))  # still under 24 hours: no buttons of the model either
    assert not labels(h)


async def test_after_24_hours_the_method_is_asked_with_the_buttons_of_the_geo(h: Harness):
    await h.send(set_chat(), msg("депозит не пришел", language="ru"), msg(variant="wait:gt24", language="ru"))
    call = h.llm.compose_calls[-1]
    assert call.missing_detail == "method" and "Каким способом вы пополняли счет?" in call.facts[0]
    assert labels(h) == ["Vodafone Cash", "Etisalat Cash", "Orange Cash", "InstaPay", "Crypto", "Other method"]


async def test_after_24_hours_without_a_list_the_player_writes_the_method(h: Harness):
    await h.send(set_chat(), msg("deposit not arrived", country="FR"), msg(variant="wait:gt24", country="FR"))
    assert "Please write which payment method you used" in h.llm.compose_calls[-1].facts[0] and not labels(h)


async def test_the_player_who_comes_back_after_24_hours_is_asked_for_the_method(h: Harness):
    await h.send(set_chat(), msg("deposit not arrived"), msg("3 hours"), msg("deposit still not arrived, 26 hours"))
    assert "Which payment method did you use?" in h.llm.compose_calls[-1].facts[0] and "Vodafone Cash" in labels(h)


# ------------------------------------------------------------------------------------- п.2

@pytest.mark.parametrize("before, after", [
    ("You can send it to payment-support@ava.bet or via Telegram @AVAPayment_bot.",
     f"You can send it to {PAYMENT_BOT} or payment-support@ava.bet."),
    ("Напишите на payment-support@ava.bet или в Telegram @AVAPayment_bot, укажите счет.",
     f"Напишите на {PAYMENT_BOT} или payment-support@ava.bet, укажите счет."),
    ("راسلنا على payment-support@ava.bet أو على تيليجرام @AVAPayment_bot، وسنساعدك",
     f"راسلنا على {PAYMENT_BOT} أو payment-support@ava.bet، وسنساعدك"),
    ("📧 payment-support@ava.bet\n💬 Telegram: @AVAPayment_bot", f"💬 Telegram: {PAYMENT_BOT}\n📧 payment-support@ava.bet"),
    ("1. payment-support@ava.bet\n2. t.me/AVAPayment_bot", f"1. {PAYMENT_BOT}\n2. payment-support@ava.bet"),
    ("the manager on Telegram (@payment_assistment_avabet_bot) can help",
     f"the manager on Telegram ({AGENT_BOT}) can help"),
    ("Write to @Affiliate_support_AVA", f"Write to {AFFILIATE_MANAGER}"),
    (f"Telegram {PAYMENT_BOT} or payment-support@ava.bet", f"Telegram {PAYMENT_BOT} or payment-support@ava.bet"),
])
def test_telegram_is_a_link_and_goes_first(before, after):
    assert tidy(before).rstrip(".") == after.rstrip(".")
    assert tidy(tidy(before)) == tidy(before)


def test_the_knowledge_base_has_only_links_and_telegram_first():
    doc = KB.read_text(encoding="utf-8")
    assert "@AVAPayment" not in doc and "@payment_assist" not in doc and "Affiliate_support" not in doc
    for block in doc.split("\n\n"):
        if PAYMENT_BOT in block and "payment-support@ava.bet" in block:
            assert block.index(PAYMENT_BOT) < block.index("payment-support@ava.bet"), block


# ------------------------------------------------------------------------------------- п.3

@pytest.mark.parametrize("client", [None, {"id": ""}, {"id": "0"}, {"country": "EG"}])
async def test_no_scenario_hands_a_guest_over(h: Harness, client):
    await h.send(set_chat())
    for text in ("deposit not arrived 3 days", "operator", "my withdrawal was declined", "I am addicted, I can't stop",
                 *["operator please, it doesn't work"] * 8, "deposit failed", "this is a scam, I will complain"):
        await h.send(guest(text, client))
    assert "InvokeOperator" not in h.consultant.types() and "SupportBotMessage" not in h.consultant.types()


async def test_the_guest_gets_the_text_of_the_document(h: Harness):
    writes(h, "\n\nWhich method did you use?", ("I'll wait",))
    await h.send(set_chat(), guest("депозит не пришел", language="ru"))
    text = last(h)["text"]
    assert text.endswith(playbook.GUEST_PAYMENT_RU) and not labels(h)


async def test_a_rejected_answer_does_not_call_an_operator_for_a_guest(h: Harness):
    await h.send(set_chat())
    sent = []

    async def send(reaction):
        sent.append(type(reaction).__name__)
        if type(reaction).__name__ in ("BotMessage", "BotReplyMessage"):
            raise ConsultantError(400, "bad")

    h.consultant.send = send
    await h.send(guest("bonus"))
    assert "InvokeOperator" not in sent
    await h.send(msg("bonus"))
    assert "InvokeOperator" in sent


def test_the_old_switch_on_the_server_no_longer_lets_guests_through(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("L1_ONLY_AUTHORIZED", "0")
    assert build_engine(InMemoryKB([])).cfg.l1_only_authorized
    monkeypatch.setenv("TEST_L1_GUESTS", "1")
    assert not build_engine(InMemoryKB([])).cfg.l1_only_authorized


# ------------------------------------------------------------------------------------- п.4

BONUS = ("Название бонуса, его сумму и прогресс по отыгрышу видно в бонусной шкале:\n"
         "• на полной версии сайта: Личный кабинет ► Настройки аккаунта\n"
         "• на мобильной версии: Личный кабинет ► Настройки ► Ваши счета ► Бонусные счета\n"
         "• в приложении: Меню ► Разное ► Promo ► Бонусы")


@pytest.mark.parametrize("before, after", [
    ("Название бонуса, его сумму и прогресс по отыгрышу видно в бонусной шкале: на полной версии сайта — Личный кабинет "
     "► Настройки аккаунта; на мобильной версии — Личный кабинет ► Настройки ► Ваши счета ► Бонусные счета; в "
     "приложении — Меню ► Разное ► Promo ► Бонусы.\n\nКакой бонус вы хотите отыграть?",
     BONUS + "\n\nКакой бонус вы хотите отыграть?"),
    (BONUS, BONUS),
    ("Check the history: on the full site go to My Account - History, or in the app Menu - History. If it is pending, "
     "wait.", "Check the history:\n• on the full site: My Account ► History\n• in the app: Menu ► History\n\nIf it is "
     "pending, wait."),
    ("الحالة: في النسخة الكاملة من الموقع: حسابي ► السجل، وفي نسخة الموبايل: حسابي ► الملف ► السجل، وفي التطبيق: القائمة ► السجل.",
     "الحالة:\n• في النسخة الكاملة من الموقع: حسابي ► السجل\n• في نسخة الموبايل: حسابي ► الملف ► السجل\n• في التطبيق: القائمة ► السجل"),
    ("Le statut : sur la version mobile : Compte ► Profil ; dans l'application : Menu ► Historique.",
     "Le statut :\n• sur la version mobile: Compte ► Profil\n• dans l'application: Menu ► Historique"),
])
def test_every_version_has_its_own_line(before, after):
    assert tidy(before) == after and tidy(after) == after


@pytest.mark.parametrize("text", [
    "Withdrawal: Personal account ► Withdraw funds.", "Tap the bell in the app - it is free, and on the site - too.",
    "Deposits are in Personal account ► Transfer history, bets are in Personal account ► Bet history.",
    "On the site and in the app: Menu ► Bets"])
def test_other_texts_are_not_touched(text):
    assert tidy(text) == text


async def test_a_reply_that_loses_a_sentence_keeps_its_lines(h: Harness):
    async def compose(req):
        return Composed(BONUS + "\n\nМинимум 98765 фунтов.", "Full")

    h.llm.compose = compose
    await h.send(set_chat(), msg("как отыграть бонус", language="ru"))
    assert last(h)["text"] == BONUS


# ------------------------------------------------------------------------------------- п.5

RU = {"affiliate": "О партнерской программе вам расскажет наш менеджер. Напишите ему в Telegram: " + AFFILIATE_MANAGER,
      "affiliate_rewards": "Размер наград и условия выплат вам назовет менеджер партнерской программы. Напишите ему в "
                           "Telegram: " + AFFILIATE_MANAGER,
      "agent": "Чтобы стать агентом, оставьте заявку через этот бот: " + AGENT_BOT,
      "agent_rewards": "Вы можете оставить заявку через этот бот: " + AGENT_BOT}


async def say(h: Harness, text: str | None = None, **kw) -> str:
    await h.send(msg(text, language="ru", **kw))
    return last(h)["text"].removeprefix("[ru] ").split("My name is")[-1].split(". ", 1 if "My name" in last(h)["text"] else 0)[-1]


@pytest.mark.parametrize("first, second, key", [
    ("Расскажите о партнерской программе", "Как начисляются награды?", "affiliate"),
    ("Как стать агентом?", "Как начисляются награды?", "agent"),
    ("Как стать агентом?", "Какая комиссия?", "agent"),
])
async def test_the_ideal_dialogues(h: Harness, first, second, key):
    # the model reads the second question as thanks, as in the screenshot ("Glad I could help")
    writes(h, "\n\nWhat exactly do you see on the screen?", ("Become an agent",))
    await h.send(set_chat())
    assert await say(h, first) == RU[key] and not labels(h)
    model(h, signal="closing", gratitude=True, confirmation="yes", category="partnership")
    assert await say(h, second) == RU[key + "_rewards"] and not labels(h)
    assert "ResolveChat" not in h.consultant.types()


async def test_the_question_without_a_programme_is_clarified_with_two_buttons(h: Harness):
    await h.send(set_chat())
    assert "о какой программе вы спрашиваете?" in await say(h, "Как начисляются награды?")
    assert labels(h) == ["Affiliate program", "Agent program"]
    assert await say(h, variant="prog:affiliate") == RU["affiliate_rewards"]


async def test_the_programme_can_be_typed_instead_of_the_button(h: Harness):
    await h.send(set_chat(), msg("How are rewards calculated?"), msg("agent"))
    assert AGENT_BOT in last(h)["text"] and AFFILIATE_MANAGER not in last(h)["text"]


async def test_the_last_programme_of_the_dialogue_is_used(h: Harness):
    """The dialogue of the document: agent, then the affiliate programme, then the rewards."""
    await h.send(set_chat(), msg("How to become an agent"), msg("Affiliate program", variant="q:partnership:2"),
                 msg("How are rewards calculated?"))
    assert AFFILIATE_MANAGER in last(h)["text"] and AGENT_BOT not in last(h)["text"]


async def test_other_questions_about_the_agent_programme_get_only_the_request_link(h: Harness):
    await h.send(set_chat(), msg("I want to become an agent"))
    model(h, category="partnership", signal="progress")
    await h.send(msg("What do you need from me?"))
    assert "leave a request through this bot" in last(h)["text"] and AGENT_BOT in last(h)["text"]


async def test_the_link_is_there_even_if_the_model_loses_it(h: Harness):
    async def compose(req):
        return Composed("Our manager will tell you everything.", "Full")

    h.llm.compose = compose
    await h.send(set_chat(), msg("affiliate program"))
    assert AFFILIATE_MANAGER in last(h)["text"]


@pytest.mark.parametrize("text, named", [
    ("كيف اصبح وكيل", "agent"), ("ازاي اكون وكيل", "agent"), ("devenir agent", "agent"), ("nataka kuwa wakala", "agent"),
    ("برنامج الشركاء", "affiliate"), ("Affiliate program info", "affiliate"), ("Become a partner", "affiliate"),
    ("партнерка", "affiliate"), ("agent please", None), ("I sent the money to the agent", None),
    ("connect me with an agent", None), ("Track referral stats", None), ("партнерская или агентская программа?", "both")])
def test_programme_wordings(text, named):
    assert playbook.program(text) == named


@pytest.mark.parametrize("text, asked", [
    ("How are rewards calculated?", True), ("Как начисляются награды?", True), ("كيف يتم احتساب المكافآت؟", True),
    ("Какая комиссия за пополнение?", False), ("How is my bonus calculated?", False), ("как начисляется кэшбэк", False),
    ("where is my account", False)])
def test_reward_wordings(text, asked):
    assert playbook.asks_rewards(text) is asked


async def test_an_operator_called_an_agent_is_not_the_agent_programme(h: Harness):
    await h.send(set_chat(), msg("agent please"))
    assert AGENT_BOT not in last(h)["text"]


async def test_thanks_after_the_answer_still_ends_the_dialogue(h: Harness):
    await h.send(set_chat(), msg("affiliate program"), msg("ok thanks"))
    assert h.llm.compose_calls[-1].task is Task.ASK_RESOLVED
    await h.send(msg("yes"))
    assert "ResolveChat" in h.consultant.types()


async def test_a_failed_answer_about_the_programmes_does_not_ask_about_the_screen(h: Harness):
    async def compose(req):
        raise RuntimeError("model down")

    h.llm.compose = compose
    await h.send(set_chat(), msg("Track referral stats", variant="q:partnership:4"))
    assert "screen" not in last(h)["text"] and labels(h) == ["Affiliate program", "Agent program"]
    await h.send(msg("affiliate program"))
    assert AFFILIATE_MANAGER in last(h)["text"]
    await h.send(msg("deposit not arrived"), msg("3 hours"))
    assert last(h)["text"].count("\n• ") == 3 and not labels(h)

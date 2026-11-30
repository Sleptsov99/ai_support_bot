"""Retest 26.11 («Ретест 26.11: что осталось исправить»): one test per item of the document."""
from __future__ import annotations

import asyncio
import datetime as dt
from dataclasses import replace
from zoneinfo import ZoneInfo

import httpx

from support_bot.core.actions import Option
from support_bot.core.engine import Engine
from support_bot.core.guard import promises_handoff
from support_bot.core.llm import Composed, Task
from support_bot.core.timeparse import hours_since
from support_bot.demo.server import create_demo_app

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat

CAIRO = ZoneInfo("Africa/Cairo")
THU = dt.datetime(2026, 11, 26, 10, 0, tzinfo=CAIRO)  # Thursday 26.11, 10:00


def at(h: Harness, when: dt.datetime) -> Harness:
    h.engine._clock = lambda: when
    return h


def labels(reply: dict) -> list[str]:
    m = reply.get("replyMarkup") or {}
    return [b["text"] for b in m.get("buttons", []) + m.get("rows", [])]


def with_buttons(h: Harness, *texts: str) -> None:
    real = h.llm.compose

    async def compose(req):
        c = await real(req)
        return Composed(c.text, c.result, tuple(Option(f"free:{i}", t) for i, t in enumerate(texts)))
    h.llm.compose = compose  # type: ignore[method-assign]


def patch_analysis(h: Harness, **changes) -> None:
    real = h.llm.analyze

    async def analyze(req):
        a = await real(req)
        extra = changes["fn"](req, a) if callable(changes.get("fn")) else {}
        return replace(a, **{**{k: v for k, v in changes.items() if k != "fn"}, **extra})
    h.llm.analyze = analyze  # type: ignore[method-assign]


# ------------------------------------------------- п.1 data of other players in the buttons

async def test_buttons_never_carry_numbers_the_user_did_not_write(h: Harness):
    with_buttons(h, "01001982785", "800 pounds", "1000 EGP", "I'll wait")
    await h.send(set_chat(), msg("my bonus problem"))
    assert labels(h.consultant.for_chat("chat1")[-1]) == ["I'll wait"]


def test_button_with_the_users_own_number_is_kept():
    from support_bot.core.llm import Turn
    from support_bot.core.state import Dialogue
    d = Dialogue("c", history=[Turn("user", "my wallet 01001982785")])
    assert not Engine._foreign_data("01001982785", d)
    assert Engine._foreign_data("01098765432", d)
    assert Engine._foreign_data("500 EGP", d) and not Engine._foreign_data("Wait 24 hours", d)


def test_reference_dialogues_are_marked_as_other_clients():
    from support_bot.core.prompts import static_prefix
    prefix = static_prefix("kb")
    assert "OTHER people" in prefix and "Never put them into a reply or a button" in prefix


# ----------------------------------------------------------------- п.2 date without a year

def test_date_without_year_is_this_year_even_if_the_model_says_last_year():
    assert hours_since({"date": "2025-11-25"}, THU) == (10.0, 34.0)  # the model's "2025" is ignored
    assert hours_since({"date": "25/11"}, THU) == (10.0, 34.0)
    assert hours_since({"date": "2026-12-01"}, THU)[0] > 24 * 300  # a future date is last year's


async def test_yesterdays_date_without_the_hour_asks_the_hour(h: Harness):
    at(h, THU)

    def fix(req, a):  # what the model did on the retest: "25/11" -> 2025-11-25
        return {"payment_when": {"date": "2025-11-25"}} if a.payment_when else {}
    patch_analysis(h, fn=fix)
    await h.send(set_chat(), msg("deposit not arrived"), msg("25/11"))
    assert h.llm.compose_calls[-1].task is Task.CLARIFY_WAIT_TIME
    d = await h.dialogue()
    assert not d.payment.over_threshold


# ---------------------------------------------------------------- п.3 operator requests

async def test_operator_requests_do_not_move_to_contacts_and_escalate_after_five(h: Harness):
    def contacts(req, a):  # from the 3rd request on the model says "Contacts" (خدمة العملاء)
        return {"category": "contacts", "signal": "new_request"} if len(req.history) >= 4 else {}
    patch_analysis(h, fn=contacts)
    await h.send(set_chat())
    for i in range(5):
        await h.send(msg("operator please"))
        assert "InvokeOperator" not in h.consultant.types(), f"escalated at request {i + 1}"
    d = await h.dialogue()
    assert d.current != "contacts" and d.issue.failures == 5
    await h.send(msg("operator please"))
    assert h.consultant.types()[-1] == "InvokeOperator"


# --------------------------------------------------------------------- п.4 closing the account

async def test_closing_the_account_is_answered_not_escalated(h: Harness):
    await h.send(set_chat(), msg("I want to close my account"))
    assert "InvokeOperator" not in h.consultant.types()
    last = h.llm.compose_calls[-1]
    assert last.task is Task.ANSWER and any("block@ava.bet" in f and "why" in f for f in last.facts)


async def test_closing_the_account_because_of_addiction_goes_to_l1(h: Harness):
    await h.send(set_chat(), msg("I want to close my account"), msg("I am addicted, I can't stop"))
    assert h.consultant.types()[-1] == "InvokeOperator"


# ------------------------------------------------------- п.5 several messages, one answer

async def test_demo_answers_messages_written_in_a_row_once():
    app = create_demo_app(seed=1, debounce=0.2)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://demo") as c:
        chat = (await c.post("/demo/api/new", json={"geo": "EG", "language": "en"})).json()["chat_id"]

        async def send(text: str, delay: float):
            await asyncio.sleep(delay)
            return (await c.post("/demo/api/message", json={"chat_id": chat, "text": text, "geo": "EG"})).json()
        results = await asyncio.gather(*(send(t, i * 0.05) for i, t in enumerate(["help me", "hi", "sir", "sir",
                                                                                     "hello sir"])))
    replies = [r for res in results for r in res["reactions"] if r["$type"] in ("BotMessage", "BotReplyMessage")]
    assert len(replies) == 1


# ------------------------------------------------------------ п.6 failed vs not credited

async def test_unsuccessful_deposit_asks_what_happened_even_if_the_model_flags_a_missing_payment(h: Harness):
    patch_analysis(h, fn=lambda req, a: {"payment_issue": "deposit"} if a.payment_unclear else {})
    await h.send(set_chat(), msg("my deposit request is unsuccessful"))
    assert h.llm.compose_calls[-1].task is Task.CLARIFY_PAYMENT_KIND
    await h.send(msg("charged", variant="pay:charged"))
    assert h.llm.compose_calls[-1].task is Task.ASK_WAIT_TIME


# -------------------------------------------------------------- п.7 menu path in Russian

async def test_russian_menu_path_in_an_arabic_reply_is_rewritten(h: Harness):
    drafts = iter(["القائمة - Разное - Promo - Промокоды - Список", "افتح القائمة ثم Promo"])
    real = h.llm.compose

    async def compose(req):
        c = await real(req)
        return Composed(next(drafts, c.text), c.result) if req.task is Task.ANSWER else c
    h.llm.compose = compose  # type: ignore[method-assign]
    await h.send(set_chat(), msg("وين البروموكود bonus", language="ar"))
    assert h.consultant.last_text("chat1") == "افتح القائمة ثم Promo"


# ------------------------------------------------------- п.8 methods of every GEO, own buttons

async def test_every_persona_geo_has_payment_methods():
    from support_bot.core.engine import load_payment_methods
    from support_bot.core.personas import PersonaRegistry
    geos = set(PersonaRegistry.from_file().pools) - {None, "BASE", "base"}
    assert geos <= set(load_payment_methods())


async def test_kenya_method_question_has_kenyan_method_buttons_only(h: Harness):
    with_buttons(h, "Check history", "I don't remember")
    await h.send(set_chat(), msg("deposit not arrived", country="KE"), msg("3 days", country="KE"))
    assert labels(h.consultant.for_chat("chat1")[-1]) == ["M-Pesa", "Airtel Money", "Crypto", "Other method"]
    await h.send(msg("M-Pesa", country="KE", variant="method:0"))
    assert labels(h.consultant.for_chat("chat1")[-1]) == []  # "amount and time?" - no unrelated buttons


# --------------------------------------------------------------- п.9 no other channels at L1

def test_handoff_text_does_not_offer_other_channels():
    from support_bot.core.state import Dialogue
    out = Harness().engine._finish_text("I'm passing your chat to a colleague, they will continue here. You can "
                                        "also write to payment-support@ava.bet or Telegram @AVAPayment_bot.",
                                        Task.HANDOFF, Dialogue("c", language="en"))
    assert out == "I'm passing your chat to a colleague, they will continue here."


async def test_handoff_facts_have_no_contacts(h: Harness):
    await h.send(set_chat(), msg("I want self-exclusion, I am addicted"))
    facts = " ".join(h.llm.compose_calls[-1].facts)
    assert "payment-support@" not in facts and "do NOT mention any e-mail" in facts


# ------------------------------------------------------------- п.10 methods only as buttons

def test_method_list_is_removed_from_the_text_when_buttons_show_it():
    m = ["OPay", "PalmPay", "Bank Transfer", "Crypto"]
    assert Engine._strip_method_list("Which method did you use? [OPay · PalmPay · Bank Transfer · Crypto]", m) \
        == "Which method did you use?"
    assert Engine._strip_method_list("Did you pay with OPay?", m) == "Did you pay with OPay?"


# --------------------------------------------------- п.11 canned "Could you tell me more?"

def test_refusing_to_connect_is_not_a_handoff_promise():
    assert not promises_handoff("I can't connect you to an operator, but I can help right now.")
    assert promises_handoff("I will connect you to an operator.")


async def test_fallback_is_topic_aware_with_buttons_and_never_repeats(h: Harness):
    class Broken(type(h.llm)):
        async def compose(self, req):
            raise RuntimeError("overloaded")
    h.engine.llm = Broken()
    await h.send(set_chat(), msg("ask operator to connect please"), msg("ask operator to connect please"))
    replies = [r for r in h.consultant.for_chat("chat1") if r["$type"] == "BotReplyMessage"]
    assert len(replies) == 2 and replies[0]["text"] != replies[1]["text"]
    assert all("Could you tell me" not in r["text"] for r in replies)
    assert all(labels(r) for r in replies)


async def test_a_draft_with_one_bad_sentence_is_repaired_not_replaced(h: Harness):
    real = h.llm.compose

    async def compose(req):
        c = await real(req)
        if req.task is Task.ANSWER:
            return Composed("I see the bonus question. Bonus 777777 is waiting for you.\n\nWhat do you see on the "
                            "screen?", "Partial")
        return c
    h.llm.compose = compose  # type: ignore[method-assign]
    await h.send(set_chat(), msg("my bonus problem"))
    assert h.consultant.last_text("chat1") == "I see the bonus question.\n\nWhat do you see on the screen?"

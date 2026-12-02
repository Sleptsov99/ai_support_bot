"""Audit 28.11: failed vs not credited payments (retest п.6 / правка 19) and the bugs found in the code review."""
from __future__ import annotations

import datetime as dt
import random

import httpx

from support_bot.app import build_app
from support_bot.consultant.adapter import to_reactions
from support_bot.consultant.client import ConsultantError
from support_bot.consultant.models import SupportBotMessage, parse_event
from support_bot.core.actions import Option, Say
from support_bot.core.budget import InMemoryBudget
from support_bot.core.claude_llm import _to_analysis
from support_bot.core.deepseek_llm import DeepSeekLLM
from support_bot.core.engine import Engine, EngineConfig
from support_bot.core.kb import InMemoryKB
from support_bot.core.llm import ComposeRequest, FakeLLM, Task
from support_bot.core.personas import PersonaRegistry
from support_bot.core.state import InMemoryStore
from support_bot.core.timeparse import hours_since
from support_bot.core.translation import LanguagePolicy
from support_bot.dispatcher import Dispatcher

from .conftest import TEST_KB, Harness
from .fakes import FakeConsultant, set_chat, unset_chat
from .fakes import client_message as msg
from .test_llm_parts import FakeTranslator
from .test_retest import THU, at, patch_analysis


def tasks(h: Harness) -> list[Task]:
    return [c.task for c in h.llm.compose_calls]


# ------------------------------------------------- failed with an error vs charged but not credited

async def test_failed_click_never_asks_the_time_even_if_the_model_flags_a_missing_deposit(h: Harness):
    # a real model tends to keep payment_issue=deposit from the context of "my deposit failed"
    patch_analysis(h, fn=lambda req, a: {"payment_issue": "deposit"} if req.current_category == "deposit" else {})
    await h.send(set_chat(), msg("my deposit failed"))
    assert tasks(h)[-1] is Task.CLARIFY_PAYMENT_KIND
    await h.send(msg("Payment failed", variant="pay:failed"))
    req = h.llm.compose_calls[-1]
    assert req.task is Task.ANSWER and req.category == "deposit"
    assert any("FAILED with an error" in f for f in req.facts)
    d = await h.dialogue()
    assert d.payment is None and d.awaiting is None


async def test_typed_answers_to_failed_or_charged(h: Harness):
    cases = {
        "it showed an error": Task.ANSWER,
        "деньги не списались": Task.ANSWER,
        "ما اتخصمش": Task.ANSWER,
        "списались, но на баланс не пришли": Task.ASK_WAIT_TIME,
        "اتخصم مني ومجاش": Task.ASK_WAIT_TIME,
        "the money was charged": Task.ASK_WAIT_TIME,
    }
    for i, (answer, expected) in enumerate(cases.items()):
        chat = f"c{i}"
        await h.send(set_chat(chat), msg("заявка на депозит неуспешна", chat, language="ru"))
        assert h.llm.compose_calls[-1].task is Task.CLARIFY_PAYMENT_KIND
        assert (await h.dialogue(chat)).awaiting == "payment_kind"
        await h.send(msg(answer, chat))
        assert h.llm.compose_calls[-1].task is expected, answer


async def test_time_from_the_first_message_is_kept_for_charged(h: Harness):
    at(h, THU)
    await h.send(set_chat(), msg("my deposit failed 3 hours ago"))
    await h.send(msg("Charged, not on balance", variant="pay:charged"))
    assert tasks(h)[-1] is Task.PAYMENT_WITHIN_NORM  # not "how much time has passed?" again


async def test_withdrawal_is_clarified_too_after_a_deposit(h: Harness):
    await h.send(set_chat(), msg("my deposit failed"), msg("x", variant="pay:failed"), msg("my withdrawal failed"))
    assert tasks(h)[-1] is Task.CLARIFY_PAYMENT_KIND
    assert (await h.dialogue()).current == "withdrawal"


async def test_other_topic_clicked_instead_of_the_answer(h: Harness):
    await h.send(set_chat(), msg("my deposit failed"))
    await h.send(msg("Withdrawal not received", variant="top:withdrawal_missing"))
    d = await h.dialogue()
    assert tasks(h)[-1] is Task.ASK_WAIT_TIME and d.payment.kind == "withdrawal"


# -------------------------------------------------------------------- code review: engine

async def test_new_time_after_within_norm_is_checked_again(h: Harness):
    await h.send(set_chat(), msg("deposit not arrived"), msg("3 hours"),
                 msg("sorry, actually 2 days ago, deposit still not arrived"))
    assert tasks(h)[-1] is Task.COLLECT_PAYMENT_DETAILS


async def test_resolved_dialogue_counts_once_in_the_escalation_budget(h: Harness):
    h.engine.budget = b = InMemoryBudget()
    await h.send(set_chat(), msg("forgot password"), msg("thanks"), msg("Yes", variant="confirm:yes"), unset_chat())
    assert sum(len(q) for q in b._events.values()) == 1


async def test_own_translated_messages_are_not_taken_for_a_live_operator():
    """Pivot languages (ky, sw, am, zu, af): the history keeps the English text, the chat shows the translation."""
    class Mirror(FakeConsultant):
        async def get_chat_messages(self, chat_id, skip=0, limit=100):
            bot = [p for p in self.sent if p.get("text") and p["$type"] in ("BotMessage", "BotReplyMessage")]
            return {"items": [{"Id": 1000 + i, "text": p["text"], "fromId": "bot-1"} for i, p in enumerate(bot)]}

    store, c = InMemoryStore(), Mirror()
    engine = Engine(FakeLLM(), InMemoryKB(TEST_KB), PersonaRegistry.from_file(rng=random.Random(3)), store,
                    EngineConfig(), translator=FakeTranslator(), language_policy=LanguagePolicy.from_env("ky", "en"))
    disp = Dispatcher(engine, c, fetch_history=True)
    for ev in (set_chat(), msg("нууру унутуп калдым", language="ky", country="KG"),
               msg("дагы эле иштебейт", language="ky", country="KG")):
        disp.submit(parse_event(ev))
        await disp.drain()
    d = await store.get("chat1")
    assert not d.operator_joined and d.active
    assert len([p for p in c.sent if p["$type"] == "BotReplyMessage"]) == 2


async def test_analyze_crash_still_gets_an_answer(h: Harness):
    async def boom(req):
        raise RuntimeError("bad json")
    h.llm.analyze = boom  # type: ignore[method-assign]
    await h.send(set_chat(), msg("hello?"))
    assert h.consultant.types()[-1] == "BotReplyMessage"


async def test_model_button_does_not_legitimise_a_number_in_the_text():
    kb = InMemoryKB(TEST_KB)
    engine = Engine(FakeLLM(), kb, PersonaRegistry.from_file(rng=random.Random(1)), InMemoryStore())
    req = ComposeRequest(task=Task.ANSWER, persona=PersonaRegistry.from_file().assign("EG"), language="en",
                         user_text="my deposit")
    from support_bot.core.llm import Composed
    sources = [kb.document(), req.user_text]
    bad = Composed("Was it from 01001982785?", "Partial", (Option("free:0", "01001982785"),))
    assert engine._problems(req, bad.text, sources)


# ------------------------------------------------------------ code review: Consultant / transport

async def test_a_rejected_note_does_not_stop_the_hand_off(h: Harness):
    real = h.consultant.send

    async def send(reaction):
        if isinstance(reaction, SupportBotMessage):
            raise ConsultantError(400, "validation")
        await real(reaction)
    h.consultant.send = send  # type: ignore[method-assign]
    await h.send(set_chat(), msg("I am addicted, I can't stop playing"))
    assert h.consultant.types()[-1] == "InvokeOperator"


def test_empty_model_labels_do_not_break_the_message():
    out = to_reactions("c", [Say("hi", (Option("free:0", " "), Option("free:1", "OK")), 5)])
    assert [b.text for b in out[0].reply_markup.buttons] == ["OK"]


async def test_deepseek_compose_normalizes_the_result_and_drops_odd_options():
    llm = DeepSeekLLM("k", "kb")

    async def fake_json(*a, **kw):
        return {"text": " Hello ", "result": "full", "options": ["Yes", "", {"x": 1}, None]}
    llm._json = fake_json  # type: ignore[method-assign]
    req = ComposeRequest(task=Task.ANSWER, persona=PersonaRegistry.from_file().assign("EG"), language="en",
                         user_text="hi")
    c = await llm.compose(req)
    assert (c.text, c.result, [o.label for o in c.options]) == ("Hello", "Full", ["Yes"])
    to_reactions("c", [Say(c.text, c.options, 1, c.result)])  # passes Consultant's validation


def test_malformed_analysis_json_gives_a_neutral_analysis():
    a = _to_analysis({"payment_details": ["Vodafone"], "language": ["ar"], "category": "Deposit"})
    assert a.language is None and a.payment_details == {} and a.category == "deposit"


async def test_webhook_with_a_non_object_body_is_accepted(h: Harness):
    app = build_app(h.dispatcher)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.post("/webhook", content=b"[1, 2]")).status_code == 200


async def test_a_crashed_turn_is_not_replayed_with_the_next_message(h: Harness):
    real, calls = h.engine.run_turn, []

    async def run_turn(msgs, history=None):
        calls.append([m.text for m in msgs])
        if len(calls) == 1:
            raise RuntimeError("boom")
        return await real(msgs, history)
    h.engine.run_turn = run_turn  # type: ignore[method-assign]
    await h.send(set_chat(), msg("first"), msg("forgot password"))
    assert calls == [["first"], ["forgot password"]]


def test_clock_time_with_seconds():
    now = dt.datetime(2026, 11, 26, 10, 0, tzinfo=THU.tzinfo)
    assert hours_since({"days_ago": 1, "time": "21:00:00"}, now) == (13.0, 13.0)

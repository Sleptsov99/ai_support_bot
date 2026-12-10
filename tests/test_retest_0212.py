"""Retest 2.12: L1 only for logged-in players, "the money did not come" without deposit / withdrawal (п.8) and the
table of wordings with fixed answers (playbook.py). Photos and files of this retest are covered elsewhere."""
from __future__ import annotations

from dataclasses import replace

import pytest

from support_bot.core import playbook
from support_bot.core.llm import Task

from .conftest import Harness
from .fakes import client_message, set_chat


def msg(text: str | None = None, **kw) -> dict:
    return client_message(text, **kw)


def guest(text: str | None = None, **kw) -> dict:
    """A player who is not logged in: Consultant sends no client id."""
    ev = client_message(text, **kw)
    ev.pop("client", None)
    return ev


def record(h: Harness) -> list:
    calls = []
    compose = h.engine.llm.compose

    async def spy(req):
        calls.append(req)
        return await compose(req)

    h.engine.llm.compose = spy
    return calls


def buttons(h: Harness) -> list[str]:
    last = [p for p in h.consultant.for_chat("chat1") if p["$type"] in ("BotMessage", "BotReplyMessage")][-1]
    m = last.get("replyMarkup") or {}
    return [b["id"] for b in m.get("buttons", []) + m.get("rows", [])]


def facts(call) -> str:
    return "\n".join(call.facts)


# ------------------------------------------------------------- L1 only for logged-in players

async def test_a_guest_asking_for_an_operator_is_never_handed_over(h: Harness):
    await h.send(set_chat())
    for _ in range(9):
        await h.send(guest("I want an operator, it still doesn't work"))
    assert "InvokeOperator" not in h.consultant.types("chat1")
    d = await h.dialogue()
    assert d.active and not d.handed_off


async def test_a_logged_in_player_still_reaches_l1(h: Harness):
    await h.send(set_chat())
    for _ in range(9):
        await h.send(msg("I want an operator, it still doesn't work"))
    assert "InvokeOperator" in h.consultant.types("chat1")


async def test_the_guest_gets_the_bot_answer_and_no_word_about_an_operator(h: Harness):
    calls = record(h)
    await h.send(set_chat(), guest("operator please"))
    assert any("NOT logged in" in f for f in calls[-1].facts)
    assert "never tell the user to log in in order to reach an operator" in facts(calls[-1])


@pytest.mark.parametrize("text", ["my deposit did not arrive", "withdrawal not received 3 days"])
async def test_a_guest_payment_gets_the_log_in_template_without_the_time_question(h: Harness, text: str):
    calls = record(h)
    await h.send(set_chat(), guest(text))
    assert calls[-1].task is Task.ANSWER and calls[-1].task is not Task.ASK_WAIT_TIME
    assert "log in to your account and send the request again" in facts(calls[-1])
    assert "support-en@ava.bet" in h.consultant.last_text("chat1")
    d = await h.dialogue()
    assert d.payment is None and d.active


async def test_the_guest_payment_template_uses_the_arabic_address_for_arabic(h: Harness):
    real = h.llm.analyze

    async def analyze(req):
        return replace(await real(req), payment_issue="deposit", category="deposit", language="ar")

    h.llm.analyze = analyze
    await h.send(set_chat(), guest("الايداع مجاش", language="ar"))
    assert "support-ar@ava.bet" in h.consultant.last_text("chat1")


async def test_a_guest_with_charged_not_credited_gets_the_template(h: Harness):
    calls = record(h)
    await h.send(set_chat(), guest("my deposit failed"))
    assert calls[-1].task is Task.CLARIFY_PAYMENT_KIND
    await h.send(guest(variant="pay:charged"))
    assert "log in to your account" in facts(calls[-1])
    assert "InvokeOperator" not in h.consultant.types("chat1")


async def test_a_guest_with_a_risk_signal_gets_block_and_self_exclusion_without_l1(h: Harness):
    calls = record(h)
    await h.send(set_chat(), guest("I am addicted, I can't stop playing"))
    assert calls[-1].task is Task.RISK_GUEST
    assert "block@ava.bet" in facts(calls[-1]) and "self-exclusion" in facts(calls[-1])
    assert "InvokeOperator" not in h.consultant.types("chat1")
    assert "block@ava.bet" in h.consultant.last_text("chat1")


async def test_a_logged_in_player_with_a_risk_signal_goes_to_l1(h: Harness):
    await h.send(set_chat(), msg("I am addicted, I can't stop playing"))
    assert "InvokeOperator" in h.consultant.types("chat1")


async def test_the_rule_can_be_switched_off(h: Harness):
    h.engine.cfg.l1_only_authorized = False
    await h.send(set_chat(), guest("I am addicted, I can't stop playing"))
    assert "InvokeOperator" in h.consultant.types("chat1")


# ------------------------------------------------------------- п.8 deposit or withdrawal?

@pytest.mark.parametrize("text", ["والفلوس ليسه مجاتيش", "الفلوس مجتش", "the money has not arrived yet",
                                  "деньги еще не пришли"])
async def test_money_did_not_come_without_the_kind_is_asked(h: Harness, text: str):
    real = h.llm.analyze

    async def analyze(req):  # the model guessed a withdrawal, as in the retest
        return replace(await real(req), category="withdrawal", payment_issue="withdrawal")

    h.llm.analyze = analyze
    calls = record(h)
    await h.send(set_chat(), msg(text, language="ar"))
    assert calls[-1].task is Task.CLARIFY_PAYMENT_TOPIC
    assert buttons(h) == ["top:deposit_missing", "top:withdrawal_missing"]
    assert (await h.dialogue()).payment is None


async def test_the_deposit_word_is_not_asked_again(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("الايداع لسه مجاش", language="ar"))
    assert calls[-1].task is Task.ASK_WAIT_TIME
    assert (await h.dialogue()).payment.kind == "deposit"


async def test_money_did_not_come_inside_a_withdrawal_case_is_the_withdrawal(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("my withdrawal did not arrive"))
    await h.send(msg("the money has not arrived yet"))
    assert calls[-1].task is not Task.CLARIFY_PAYMENT_TOPIC


# ------------------------------------------------------------- the table of wordings

TABLE = [
    ("I can't withdraw", "withdraw_declined"), ("I still can't withdraw", "withdraw_declined"),
    ("Unable to withdraw funds", "withdraw_declined"), ("Withdrawal problem", "withdraw_declined"),
    ("Why was my withdrawal declined?", "withdraw_declined"), ("لماذا يتم رفض السحب", "withdraw_declined"),
    ("How to withdraw", "how_withdraw"), ("How can I withdraw", "how_withdraw"),
    ("I want to withdraw my money", "how_withdraw"), ("Cash out", "how_withdraw"),
    ("Do you offer cash out", "how_withdraw"), ("Minimum withdrawal", "how_withdraw"), ("عايز اسحب", "how_withdraw"),
    ("Code", "code_clarify"), ("I can't get my phone code", "code_clarify"), ("No SMS", "code_clarify"),
    ("Send code", "code_clarify"), ("Confirmation code", "code_clarify"), ("I don't receive SMS", "code_clarify"),
    ("Пришлите код", "code_clarify"), ("Withdrawal code confirm", "code_withdrawal"),
    ("How do I confirm my email?", "verify_email"), ("Activate email", "verify_email"),
    ("Verify email", "verify_email"),
    ("Change email", "change_email"), ("Change email address", "change_email"),
    ("I entered the wrong email", "change_email"), ("I want to change my email", "change_email"),
    ("تعديل البريد الإلكتروني", "change_email"), ("Хочу сменить почту", "change_email"),
    ("Promo code", "bonus"), ("How can I get a promo code", "bonus"), ("Give me bonus", "bonus"),
    ("My bonus was not credited", "bonus"), ("Where is my bonus", "bonus"),
    ("VIP cashback", "vip_cashback"), ("Casino cashback", "vip_cashback"), ("Where is my cashback", "vip_cashback"),
    ("Cash back", "cashback_clarify"), ("الاسترداد", "cashback_clarify"),
    ("I want to register", "register"), ("How do I register", "register"), ("عايز اسجل", "register"),
    ("ازاي اسجل", "register"),
    ("Where is my balance", "balance"), ("اين رصيدي", "balance"),
    ("Authentication failed", "auth_2fa"), ("لم يتم المصادقه", "auth_2fa"),
]


@pytest.mark.parametrize("text,key", TABLE)
def test_the_wordings_of_the_table_are_recognised(text: str, key: str):
    assert playbook.match(text) == key


@pytest.mark.parametrize("text", ["How does cash out work on my bet?", "my deposit did not arrive", "hello",
                                  "how to wager the bonus", "код для входа не приходит", "عايز اسجل دخول",
                                  "Registration error, the code does not come"])
def test_other_requests_keep_the_usual_flow(text: str):
    assert playbook.match(text) is None


async def test_withdrawal_declined_gets_the_conditions_at_once(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("Why was my withdrawal declined?"))
    f = facts(calls[-1])
    assert calls[-1].task is Task.ANSWER and "odds of 1.1" in f and "daily withdrawal limit" in f
    assert "1.1" in h.consultant.last_text("chat1")
    assert (await h.dialogue()).payment is None


async def test_withdrawal_declined_again_with_all_conditions_met_goes_to_l1(h: Harness):
    await h.send(set_chat(), msg("I can't withdraw"))
    assert "InvokeOperator" not in h.consultant.types("chat1")
    await h.send(msg("I did everything, all conditions are met and it is still declined"))
    assert "InvokeOperator" in h.consultant.types("chat1")
    note = [p["text"] for p in h.consultant.sent if p["$type"] == "SupportBotMessage"][-1]
    assert "withdrawal declined again" in note


async def test_withdrawal_declined_again_for_a_guest_is_the_log_in_template(h: Harness):
    calls = record(h)
    await h.send(set_chat(), guest("I can't withdraw"))
    await h.send(guest("I still can't withdraw"))
    assert "log in to your account" in facts(calls[-1])
    assert "InvokeOperator" not in h.consultant.types("chat1")


@pytest.mark.parametrize("text", ["Cash out", "Do you offer cash out", "عايز اسحب"])
async def test_cash_out_is_a_withdrawal(h: Harness, text: str):
    calls = record(h)
    await h.send(set_chat(), msg(text))
    assert "Withdraw funds" in facts(calls[-1]) and "NOT the Cash Out of a bet" in facts(calls[-1])


async def test_code_asks_which_one_and_the_withdrawal_button_gets_the_steps(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("Code"))
    assert buttons(h) == ["code:login", "code:deposit", "code:withdrawal"]
    await h.send(msg(variant="code:withdrawal"))
    assert "Wait 5 minutes and request the code again" in facts(calls[-1])
    assert "SMS memory" in h.consultant.last_text("chat1")


async def test_code_login_button_goes_to_the_login_code_answer(h: Harness):
    await h.send(set_chat(), msg("Пришлите код", language="ru"))
    await h.send(msg(variant="code:login"))
    d = await h.dialogue()
    assert d.current == "account"


async def test_verify_email_gets_the_steps_and_its_own_buttons(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("Verify email"))
    assert "pencil next to the e-mail" in facts(calls[-1])
    assert buttons(h) == ["email:done", "email:not_received", "email:wrong"]
    await h.send(msg(variant="email:wrong"))
    assert "Write from your NEW e-mail to support-en@ava.bet" in facts(calls[-1])
    assert "Never suggest changing the e-mail yourself" in facts(calls[-1])


async def test_email_confirmed_button_asks_whether_it_is_solved(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("Verify email"), msg(variant="email:done"))
    assert calls[-1].task is Task.ASK_RESOLVED
    assert buttons(h) == ["confirm:yes", "confirm:no"]


@pytest.mark.parametrize("text,lang", [("تعديل البريد الإلكتروني", "ar"), ("Хочу сменить почту", "ru"),
                                       ("I entered the wrong email", "en")])
async def test_change_email_only_through_support(h: Harness, text: str, lang: str):
    calls = record(h)
    await h.send(set_chat(), msg(text, language=lang))
    assert "I confirm the change of data" in facts(calls[-1])
    if lang == "ar":
        assert "support-ar@ava.bet" in h.consultant.last_text("chat1")


async def test_bonus_not_credited_is_not_a_payment_case(h: Harness):
    real = h.llm.analyze

    async def analyze(req):  # the model took "not credited" for a missing payment, as in the retest
        return replace(await real(req), category="deposit", payment_issue="deposit")

    h.llm.analyze = analyze
    calls = record(h)
    await h.send(set_chat(), msg("My bonus was not credited"))
    assert calls[-1].task is Task.ANSWER and "Take part in bonus promotions" in facts(calls[-1])
    assert (await h.dialogue()).payment is None


async def test_bonus_with_all_conditions_met_gets_the_support_email(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("Where is my bonus"), msg("all conditions are met, still no bonus"))
    assert "write to support-en@ava.bet" in facts(calls[-1])
    assert "InvokeOperator" not in h.consultant.types("chat1")


async def test_cashback_unclear_is_asked_and_vip_answered(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("Cash back"))
    assert buttons(h) == ["cb:vip", "cb:refund", "cb:withdraw"]
    await h.send(msg(variant="cb:vip"))
    assert "VIP casino cashback" in facts(calls[-1])


async def test_cashback_refund_button_goes_to_the_refund_scenario(h: Harness):
    await h.send(set_chat(), msg("الاسترداد", language="ar"), msg(variant="cb:refund"))
    assert (await h.dialogue()).current == "complaint"


@pytest.mark.parametrize("text,code", [("Swahili", "sw"), ("Kiswahili please", "sw"),
                                       ("Can you speak Swahili?", "sw"), ("Speak Swahili", "sw"),
                                       ("اللغة العربية", "ar"), ("العربيه", "ar"), ("عربي", "ar")])
async def test_a_language_request_switches_the_language(h: Harness, text: str, code: str):
    calls = record(h)
    await h.send(set_chat(), msg(text))
    d = await h.dialogue()
    assert d.language == code
    assert any(p["$type"] == "ChangeChatLanguage" and p["languageCode"] == code for p in h.consultant.sent)
    assert "I will answer in your language" in facts(calls[-1])
    assert calls[-1].task is Task.ANSWER


async def test_i_dont_speak_english_takes_the_language_of_the_country(h: Harness):
    await h.send(set_chat(), msg("I don't speak English", country="EG"))
    assert (await h.dialogue()).language == "ar"


async def test_i_dont_speak_english_without_a_clue_asks_which_language(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("I don't speak English", country=None))
    assert "which language they prefer" in facts(calls[-1])


async def test_where_is_my_balance_gets_the_answer_and_three_buttons(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("اين رصيدي", language="ar"))
    assert "Transfer history" in facts(calls[-1])
    assert buttons(h) == ["top:deposit_missing", "top:withdrawal_missing", "bal:bet"]
    await h.send(msg(variant="bal:bet"))
    assert "Bet history" in facts(calls[-1])


async def test_check_my_deposit_is_the_missing_deposit_scenario(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("تحقق من ايداعي", language="ar"))
    assert calls[-1].task is Task.ASK_WAIT_TIME
    assert (await h.dialogue()).payment.kind == "deposit"


@pytest.mark.parametrize("text", ["لم يتم المصادقه", "Authentication failed"])
async def test_authentication_failed_is_about_2fa(h: Harness, text: str):
    calls = record(h)
    await h.send(set_chat(), msg(text))
    assert "changes every 30 seconds" in facts(calls[-1]) and "NOT about the verification" in facts(calls[-1])


@pytest.mark.parametrize("text", ["عايز اسجل", "ازاي اسجل", "I want to register"])
async def test_register_gets_the_steps(h: Harness, text: str):
    calls = record(h)
    await h.send(set_chat(), msg(text))
    assert "confirm your phone and e-mail" in facts(calls[-1])


async def test_a_wording_while_collecting_payment_details_does_not_break_the_case(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"), msg("3 days"))
    assert calls[-1].task is Task.COLLECT_PAYMENT_DETAILS
    await h.send(msg("Code"))
    assert calls[-1].task is not Task.ANSWER or "Which code" not in facts(calls[-1])

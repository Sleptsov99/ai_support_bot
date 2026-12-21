"""Retest 18.12. п.1: the data of the receipt in the L1 card - the player is never asked to confirm what the bot
read in the file or «which amount is right?»; the card keeps «the client's words» apart from «read by the bot, check
against the file», a difference is a line «amounts do not match», nothing read in the file is «confirmed by the
client», a phone / wallet number is never the amount. п.2: the waiting time is always asked with the buttons (never
counted from the date on the receipt), each question differs from the previous one, L1 only after 5 of them."""
from __future__ import annotations

from support_bot.core.llm import Task

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_receipt_check_1612 import photo as unsure_photo
from .test_receipt_check_1612 import wire_unsure
from .test_retest_1112 import MERCADO_1, TWO_SMS_CLEAN, WAVE, clocked
from .test_retest_3011 import buttons, l1_note, photo, record, wire

# the file of the retest (Vodafone Cash, 450.00 EGP, 28/11/2026 17:05) as Tesseract reads it
VF_450 = ("Vodafone Cash\nTransfer successful\nAmount: 450.00 EGP\nDate: 28/11/2026 17:05\nFrom: 01112223334\n"
          "To: 01009998887\nTransaction ID: VC82736451")
HOURS = ["wait:lt2", "wait:2to24", "wait:gt24"]
DAYS = ["wait:today", "wait:yesterday", "wait:earlier"]
ASKS_TO_CONFIRM = ("which is right", "is that right", "which amount", "confirm")


def asked_to_confirm(call) -> bool:
    return call.task is Task.CONFIRM_RECEIPT or any(
        k in f and "never ask" not in f for f in call.facts for k in ASKS_TO_CONFIRM)


async def over_24h(h: Harness, amount: str = "4500, yesterday at 17:00") -> None:
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg(None, variant="wait:gt24"))
    await h.send(msg("Vodafone Cash"), msg(amount), msg("01001982785"))


# ---------------------------------------------------------------- п.1 the receipt in the card

async def test_the_amount_differs_the_player_is_not_asked_and_the_card_has_both(h: Harness):
    """Cases 1 and 3: «4500» in the words, 450.00 EGP on the receipt."""
    clocked(h)
    wire(h, r=VF_450)
    calls = record(h)
    await over_24h(h)
    n = len(calls)
    await h.send(msg(media=photo("r")))
    assert not any(asked_to_confirm(c) for c in calls[n:])
    assert h.consultant.types()[-1] == "InvokeOperator"  # nothing is missing: straight to L1, no question
    note = l1_note(h)
    client, _, read = note.partition("READ BY THE BOT FROM THE FILE (прочитано ботом, проверить по файлу)")
    assert "CLIENT'S WORDS (со слов игрока):" in client and "amount: 4500" in client
    assert "amount: 450.00 EGP\n" in read and "date/time: 28/11/2026 17:05" in read
    assert "AMOUNTS DO NOT MATCH (суммы не совпадают): the client wrote «4500" in read and "450.00 EGP" in read
    assert "confirmed by the client" not in note


async def test_the_player_says_the_amount_after_the_receipt(h: Harness):
    clocked(h)
    wire(h, r=VF_450)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg(None, variant="wait:gt24"))
    await h.send(msg(media=photo("r")))
    await h.send(msg("01001982785"))
    assert not any(asked_to_confirm(c) for c in calls)
    note = l1_note(h)
    assert "amount: not said by the client" in note and "amount: 450.00 EGP" in note
    assert "DO NOT MATCH" not in note


async def test_a_wallet_number_answering_the_amount_question_is_not_the_amount(h: Harness):
    """Case 1: «01012345678» typed after the question about the amount."""
    clocked(h)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg(None, variant="wait:gt24"))
    await h.send(msg("Vodafone Cash"))
    assert "amount" in calls[-1].missing_detail
    await h.send(msg("01012345678"))
    d = await h.dialogue()
    assert "01012345678" not in str(d.payment.details.get("amount") or "")


async def test_an_unsure_reading_is_not_shown_to_the_player_it_is_marked_in_the_card(h: Harness):
    """Case 2: «¿Está bien así?» without saying what was read."""
    wire_unsure(h, WAVE)
    calls = record(h)
    await h.send(set_chat(), msg("mon dépôt n'est pas arrivé", media=unsure_photo(), country="CI", language="fr"))
    assert not any(asked_to_confirm(c) for c in calls)
    assert buttons(h) == HOURS  # the time is asked, never «is that right?»
    await h.send(msg(None, variant="wait:gt24", country="CI", language="fr"))
    assert "amount" in calls[-1].missing_detail  # asked as if it was not read: the player's own words
    for text in ("Wave", "2000 FCFA hier", "0701020304", "non"):
        await h.send(msg(text, country="CI", language="fr"))
    note = l1_note(h)
    assert "(read with low certainty)" in note.partition("READ BY THE BOT FROM THE FILE")[2]
    assert "confirmed by the client" not in note


async def test_two_sms_the_players_amount_stays_his(h: Harness):
    """Case 4: two SMS on one screen (the balance 401.51 and the transfer of 200)."""
    clocked(h)
    wire(h, s=TWO_SMS_CLEAN)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit of 200 EGP did not arrive"))
    await h.send(msg(None, variant="wait:gt24"))
    await h.send(msg(media=photo("s")))
    assert not any(asked_to_confirm(c) for c in calls)
    d = await h.dialogue()
    assert "401" not in str(d.payment.details.get("amount") or "")


# ---------------------------------------------------------------- п.2 the waiting time

async def test_the_receipt_date_is_not_the_waiting_time(h: Harness):
    """Case 2: «Como ya pasó más de un día» counted from the date of the Mercado Pago receipt."""
    clocked(h)
    wire(h, s=MERCADO_1)
    calls = record(h)
    await h.send(set_chat(), msg("no me llegó el depósito", media=photo("s"), country="AR",
                                 language="es"))
    assert "InvokeOperator" not in h.consultant.types()
    assert calls[-1].task is Task.ASK_WAIT_TIME and buttons(h) == HOURS
    d = await h.dialogue()
    assert d.payment.wait_hours is None and "21 de octubre" in d.payment.details["paid_at"]


async def test_screens_instead_of_the_time_five_different_questions_then_l1(h: Harness):
    """The case of the retest: three screenshots instead of the time, the same question three times, then L1."""
    clocked(h)
    wire(h, a=WAVE, b=WAVE, c=WAVE, d=WAVE, e=WAVE)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"))
    seen = [(buttons(h), calls[-1].facts)]
    for mid in "abcd":
        await h.send(msg(media=photo(mid)))
        assert "InvokeOperator" not in h.consultant.types()
        assert calls[-1].task is Task.ASK_WAIT_TIME
        seen.append((buttons(h), calls[-1].facts))
    assert [b for b, _ in seen] == [HOURS, HOURS, DAYS, HOURS, HOURS]
    assert all(seen[i] != seen[i + 1] for i in range(4))
    await h.send(msg(media=photo("e")))
    assert h.consultant.types()[-1] == "InvokeOperator"


async def test_the_day_buttons_answer_the_question(h: Harness):
    clocked(h)
    await h.send(set_chat(), msg("my deposit did not arrive"), msg("?"), msg("??"))
    assert buttons(h) == DAYS
    await h.send(msg(None, variant="wait:earlier"))
    d = await h.dialogue()
    assert d.payment.over_threshold and d.awaiting == "payment_details"


async def test_today_is_within_the_usual_term_yesterday_asks_the_hour(h: Harness):
    clocked(h)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"), msg("?"), msg("??"))
    await h.send(msg(None, variant="wait:today"))
    assert calls[-1].task is Task.PAYMENT_WITHIN_NORM

    await h.send(set_chat("chat2"), msg("my deposit did not arrive", chat_id="chat2"), msg("?", chat_id="chat2"),
                 msg("??", chat_id="chat2"))
    await h.send(msg(None, variant="wait:yesterday", chat_id="chat2"))
    assert calls[-1].task is Task.CLARIFY_WAIT_TIME


async def test_after_the_click_on_deposit_the_time_of_the_sms_is_not_the_waiting_time(h: Harness):
    """Server check 21.12: the SMS alone, «Deposit» clicked, and the model took «21:37» of the SMS as the time of
    the payment (40 minutes ago): «a deposit comes within 24 hours, is it on your balance?» instead of the
    question about the time."""
    clocked(h)
    wire(h, s=TWO_SMS_CLEAN)
    analyze = h.engine.llm.analyze

    async def model(req):
        from dataclasses import replace
        a = await analyze(req)
        return replace(a, payment_when={"days_ago": 0, "time": "11:20"})  # what DeepSeek read in the history

    h.engine.llm.analyze = model
    calls = record(h)
    await h.send(set_chat(), msg(None, media=photo("s"), language="ar"))
    await h.send(msg(None, variant="top:deposit_missing", language="ar"))
    assert calls[-1].task is Task.ASK_WAIT_TIME and buttons(h) == HOURS
    await h.send(msg(None, variant="wait:gt24", language="ar"))
    assert (await h.dialogue()).payment.over_threshold

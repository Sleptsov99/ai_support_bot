"""Retest 11.12, the points added to the document later: п.5 (the wallet number is checked by the format of its
method) and п.6 (the amount / method the player wrote differs from the receipt: asked, the card gets the confirmed one
and a note). Dialogue of the retest: Etisalat Cash, "5000 egp 8.12 2:55", "4212", a receipt of 500 EGP."""
from __future__ import annotations

from support_bot.core.wallets import check_wallet, load_formats

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_retest_1112 import clocked
from .test_retest_3011 import l1_note, photo, record, wire

FORMATS = load_formats()
ETI_500 = "e& money\nتم تحويل 500.00 ج.م بنجاح\nإلى رقم 01112345678\nتاريخ العملية 08-12-26 02:55\nرقم العملية 123456789"
VF_500 = ("Vodafone Cash\nTransfer successful\nAmount: 500.00 EGP\nDate: 08/12/2026 02:55\nFrom: 01112220000\n"
          "To: 01009990000\nTransaction ID: VC82730000")


def ok(geo, method, text):
    return check_wallet(FORMATS, geo, method, text).ok


# ---------------------------------------------------------------- п.5: the format of the wallet number

def test_short_numbers_are_not_a_wallet_of_the_method():
    assert not ok("EG", "Vodafone Cash", "010456")
    assert not ok("EG", "Etisalat Cash", "4212")
    assert not ok("EG", "Vodafone Cash", "0101234567")  # 10 digits
    hint = check_wallet(FORMATS, "EG", "Vodafone Cash", "010456").hint()
    assert "Vodafone Cash" in hint and "11 digits" in hint


def test_a_full_number_in_any_writing_is_accepted():
    assert ok("EG", "Vodafone Cash", "01012345678")
    assert ok("EG", "Vodafone Cash", "010 1234 5678")
    assert ok("EG", "Etisalat Cash", "+20 111 234 5678")
    assert ok("EG", "Etisalat Cash", "٠١١١٢٣٤٥٦٧٨")  # Arabic-Indic digits
    assert ok("EG", "Orange Cash", "رقمي 01212345678")
    assert ok("EG", "InstaPay", "ahmed.ali@instapay")
    assert ok("TZ", "M-Pesa (Vodacom)", "0712 345 678") and ok("TZ", "Airtel Money", "255712345678")
    assert ok("TZ", "Tigo Pesa (Yas)", "712345678")  # the leading 0 left out
    assert ok("NG", "OPay", "8031234567") and ok("NG", "Bank Transfer", "0123456789")
    assert ok("AR", "Mercado Pago", "0000003100012345678901") and ok("AR", "Mercado Pago", "juan.perez.mp")
    assert ok("KG", "MBank", "0700123456") and ok("KG", "MBank", "+996 700 123 456")


def test_crypto_and_an_unknown_geo():
    assert ok("EG", "Crypto", "TXyz1234abcd")
    assert ok(None, None, "0712345678") and not ok(None, None, "4212")


async def wrong_wallet_case(h: Harness) -> list:
    clocked(h)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg("3 days already"))
    await h.send(msg("Etisalat Cash"), msg("5000 egp 8.12 2:55"), msg("4212"))
    return calls


async def test_a_wrong_wallet_is_asked_again_and_not_written_down(h: Harness):
    calls = await wrong_wallet_case(h)
    p = (await h.dialogue()).payment
    assert "wallet" not in p.details
    last = calls[-1]
    assert last.missing_detail == "wallet"
    fact = " ".join(last.facts)
    assert "4212" in fact and "11 digits" in fact and "NOT" in fact
    await h.send(msg("010456"))  # still wrong: asked again
    assert "wallet" not in (await h.dialogue()).payment.details and calls[-1].missing_detail == "wallet"
    await h.send(msg("01112345678"))
    assert (await h.dialogue()).payment.details["wallet"] == "01112345678"


async def test_after_three_wrong_numbers_the_case_goes_on_without_the_number(h: Harness):
    await wrong_wallet_case(h)
    for bad in ("421", "0111", "011123"):
        await h.send(msg(bad))
    await h.send(msg("I don't have a receipt"))
    await h.send(msg("no, nothing"))
    note = l1_note(h)
    assert "wallet: " not in note and "wallet_note: not received in a valid format" in note
    for bad in ("4212", "011123"):
        assert f"wallet: {bad}" not in note


# ---------------------------------------------------------------- п.6: the words of the player vs the receipt

async def test_the_amount_of_the_words_and_of_the_receipt_differ_the_player_confirms(h: Harness):
    clocked(h)
    wire(h, r=ETI_500)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg("3 days already"))
    await h.send(msg("Etisalat Cash"), msg("5000 egp 8.12 2:55"), msg("01112345678"))
    await h.send(msg(media=photo("r")))
    last = calls[-1]
    assert last.missing_detail == "amount"
    assert any("5000" in f and "500.00" in f for f in last.facts)
    await h.send(msg("5000"))
    note = l1_note(h)
    assert "amount: 5000 (confirmed by the client)" in note
    assert "receipt_mismatch: amount: the client wrote «5000», the receipt shows 500.00" in note
    assert "the client confirmed: 5000" in note


async def test_the_method_of_the_words_and_of_the_receipt_differ(h: Harness):
    clocked(h)
    wire(h, r=VF_500)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg("3 days already"))
    await h.send(msg("Etisalat Cash"), msg("500 egp 8.12 2:55"), msg("01112345678"))
    await h.send(msg(media=photo("r")))
    assert calls[-1].missing_detail == "method"
    assert any("Etisalat" in f and "Vodafone" in f for f in calls[-1].facts)
    await h.send(msg("Vodafone Cash"))
    note = l1_note(h)
    assert "  method: Vodafone Cash\n" in note and "receipt_mismatch: method" in note
    assert "the client confirmed: Vodafone Cash" in note

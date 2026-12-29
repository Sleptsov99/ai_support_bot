"""Hard screenshots (scripts/make_hard_screens.py) and the checks of receipts: duplicates, mismatches, stats."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from support_bot.core.engine import _amount_number
from support_bot.core.receipts import InMemoryReceipts, receipt_key
from support_bot.monitoring import _attachment_stats, begin_turn, note, record_attachment
from support_bot.privacy import OcrReader
from support_bot.privacy.local_model import describe_image
from support_bot.privacy.ocr import parse_ocr

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_retest_3011 import VF_SMS, over_24h_case, photo, wire

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- rules on OCR text

def test_a_chat_where_the_player_says_he_paid_is_not_a_receipt():
    info = parse_ocr("WhatsApp\nAhmed agent\nI sent you 1000 EGP on Vodafone\nCash, check please\nok wait 10 min")
    assert info["kind"] == "chat_screenshot" and "1000" not in describe_image(info)


def test_an_sms_sent_by_the_player_is_not_a_receipt():
    info = parse_ocr("Messages\nTo: 9090\nتم تحويل 500 جنيه بنجاح\nDelivered")
    assert info["kind"] == "sms_draft" and "500" not in describe_image(info)


def test_mpesa_swahili_crypto_and_arabic_digits():
    mpesa = parse_ocr("M-PESA\nQK12ABC345 Imethibitishwa.\nTsh10,000.00 imetumwa kwa\nAVABET WAKALA 255754000111\n"
                      "Salio lako ni Tsh2,300.00.")
    assert mpesa["kind"] == "payment_receipt" and mpesa["direction"] == "outgoing" and "10,000" in mpesa["amount"]
    crypto = parse_ocr("Trust Wallet\nTransfer\n-250 USDT (TRC20)\nStatus: Confirmed\nTxID: 7f3a9c21e21b")
    assert crypto["kind"] == "payment_receipt" and crypto["method"] == "Crypto"
    ar = parse_ocr("فودافون كاش\nتم التحويل بنجاح\nالمبلغ: ‎٠٠٠١‏ جنيه")
    assert ar["amount"] == "1000 جنيه" and ar["method"] == "Vodafone Cash"


def test_a_form_with_min_and_max_is_a_page_even_without_the_logo():
    info = parse_ocr("Dépôt\nWave\nMontant\nMontant minimum 500 FCFA\nMontant maximum 1 000 000 FCFA\nDéposer")
    assert info["kind"] == "avabet_page" and not info.get("amount")


def test_try_again_is_an_error():
    assert parse_ocr("AvaBet\nحاول مرة أخرى لاحقا")["kind"] == "error_screen"


def test_amount_numbers():
    assert _amount_number("1,500.00 EGP") == 1500 == _amount_number("1.500") == _amount_number("1500 (from the receipt)")
    assert _amount_number("TSh 5,000") == 5000 and _amount_number("12,5") == 12.5 and _amount_number("no") is None


# ---------------------------------------------------------------- the same receipt in another chat

async def test_receipt_registry():
    reg = InMemoryReceipts()
    key = receipt_key("TST-0000-4417")
    assert key == receipt_key("tst 0000 4417") and "4417" not in key
    assert await reg.check(key, "a") is None and await reg.check(key, "a") is None
    assert (await reg.check(key, "b"))["chat_id"] == "a"
    assert receipt_key(None, {"amount": "1000 EGP", "datetime": "30/11 15:40", "sender_last4": "2785",
                              "method": "Vodafone Cash"})
    assert receipt_key(None, {"amount": "1000 EGP", "datetime": "30/11"}) is None  # too little to tell apart


async def test_a_receipt_already_sent_in_another_chat_is_flagged_for_l1():
    h = Harness()
    wire(h, s1=VF_SMS)
    await over_24h_case(h)
    await h.send(msg(None, media=photo("s1")))
    await h.send(msg("300 is right"))  # 1000 was said: the bot asks once
    first = next(p["text"] for p in h.consultant.for_chat("chat1") if "AI Support Bot -> L1" in (p.get("text") or ""))
    assert "already sent in another chat" not in first

    await h.send(set_chat("chat2"), msg("my deposit did not arrive", chat_id="chat2"))
    await h.send(msg("3 days already", chat_id="chat2"))
    await h.send(msg("Vodafone Cash", chat_id="chat2"), msg("300, yesterday at 8:40", chat_id="chat2"),
                 msg("01001982785", chat_id="chat2"))
    await h.send(msg(None, chat_id="chat2", media=photo("s1")))
    note = next(p["text"] for p in h.consultant.for_chat("chat2") if "AI Support Bot -> L1" in (p.get("text") or ""))
    assert "WARNING: the same transaction was already sent in another chat (chat1" in note
    assert all("another chat" not in (p.get("text") or "") for p in h.consultant.for_chat("chat2")
               if p["$type"] in ("BotMessage", "BotReplyMessage"))  # never said to the player


# ---------------------------------------------------------------- the receipt differs from the player's words

async def test_amount_on_the_receipt_differs_from_the_players_words(h: Harness):
    wire(h, s1=VF_SMS)  # 300 EGP on the receipt, the player said 1000
    calls = []
    real = h.llm.compose

    async def spy(req):
        calls.append(req)
        return await real(req)

    h.llm.compose = spy
    await over_24h_case(h)
    await h.send(msg(None, media=photo("s1")))
    # retest 18.12 п.1: never «which amount is right?» - both amounts go to the card with «amounts do not match»
    assert not any("differs from the receipt" in f or "which is right" in f for c in calls for f in c.facts)
    note = next(p["text"] for p in h.consultant.for_chat("chat1") if "AI Support Bot -> L1" in (p.get("text") or ""))
    assert "AMOUNTS DO NOT MATCH (суммы не совпадают): the client wrote «1000»" in note and "300" in note


# ---------------------------------------------------------------- /admin/stats

def test_attachment_stats():
    t = begin_turn()
    record_attachment("payment_receipt", "ocr")
    record_attachment("ussd_window", "ocr")
    record_attachment("unopened", "")
    note("receipt_counted")
    note("receipt_duplicate")
    s = _attachment_stats([t.fields(), {"attachments": [{"kind": "payment_receipt", "reader": "pdf_text"}]}])
    assert s["files"] == 4 and s["unopened"] == 1 and s["duplicates"] == 1 and s["receipts_counted"] == 1
    assert dict(s["by_kind"])["payment_receipt"] == 2 and dict(s["by_reader"])["ocr"] == 2


# ---------------------------------------------------------------- the whole hard set with the real OCR

@pytest.mark.skipif(not OcrReader.available(), reason="tesseract is not installed")
async def test_hard_set(tmp_path, capsys):
    pytest.importorskip("PIL")
    make = _load("make_hard_screens")
    make.OUT = tmp_path
    make.CASES.clear()
    make.main()
    run = _load("run_hard_screens")
    await run.main(tmp_path)
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    import re

    passed, total = (int(x) for x in re.search(r"Passed (\d+) of (\d+)", report).groups())
    assert passed >= total - 2, report  # OCR builds differ a little; on Tesseract 5.3 all pass

"""Retest 8.12: what was still open (п.1, 4, 5, 6, 9 of the document) and the load check of п.2.

The OCR texts below are what Tesseract gives on the real screenshots of the retest (test_receipts/real_0712 and
retest_0212 in the project files); the screenshots themselves are not in the repository (personal data).
"""
from __future__ import annotations

import datetime as dt
import io
from zoneinfo import ZoneInfo

import pytest

from support_bot.core import playbook
from support_bot.core.engine import DOCS_REQUEST_FACT, RECEIPT_METHOD
from support_bot.core.llm import Task
from support_bot.core.state import Dialogue, PaymentCase
from support_bot.core.timeparse import (
    hours_since,
    moment,
    moment_in_text,
    when_from_receipt,
)
from support_bot.privacy import OcrReader
from support_bot.privacy.local_model import describe_image
from support_bot.privacy.ocr import _binary_variant, parse_ocr

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_retest_3011 import AVABET_PENDING, buttons, l1_note, photo, record, wire

ocr_ok = pytest.mark.skipif(not OcrReader.available(), reason="tesseract is not installed")
CAIRO = ZoneInfo("Africa/Cairo")

VF_450 = ("Vodafone Cash\nTransfer successful\nAmount: 450.00 EGP\nDate: 28/11/2026 17:05\nFrom: 01112223334\n"
          "To: 01009998887\nTransaction ID: VC82736451")
CI_HISTORY = ("12:25 © # 0 LTE wt! @\navabet.ci/froffice/hist + @ :\nAVA | لمم\n€ Historique des transactions\n"
              "Compte principal Compte virtuel\nCompte n° 1859773047 Ш\n"
              "Comprenant les dépôts, les retraits et les transferts de\nfonds\n"
              "Impossible de retirer des fonds sur demande\nN25482970919 d'un montant de 22200.00 XOF, ().\n"
              "4 (Demande de documents. Veuillez contacter notre\néquipe de sécurité.)\n02/11/2026 02:05\n"
              "Demande N25482970919 pour retirer des fonds d'un\nmontant de 22200.00 XOF\n02/11/2026 01:56\n"
              "Reçu du paiement n° 24414052179 effectué à l'aide\n+ de \"Porte-monnaie électroniques\", montant du\n"
              "paiement : 12000.00 XOF\n01/11/2026 16:56")
MBANK_LOGO_LOST = ("18:50 © 17 F\nОтмена ch\nnk\nУслуга Элкарт\nРеквизит 9417668338187638\nПолучатель AD**** ZH******\n"
                   "Дата и время 10.10.2026 18:49\nИтого 500,00 ©\nКвитанция №Р1010124937068\n"
                   "По вопросам зачисления обратитесь к отправителю\nТелефон службы поддержки 3333")
O_DENGI = ("(OF Деньги Квитанция №200107442273\n19.10.2026 19:59:01\nОплачено 1 330,00 с\nИтоговая сумма\n1 330,00 с\n"
           "Источник средств\nКарта O!Bank\nЧек")
MERCADO_DARK = ("14:42 &: 9 = il ©\nYazmin Elizabeth Cordoba\n21 de octubre de 2026 - 13:44\nS 150.000,00\n"
                "@ Transferencia enviada\nBanco MercadoPago\nCBU 0000003100093195356177\nID Operacion 1436120541723697900")
KG_WITHDRAWALS = ("22:49 +\navabet.kg/ru/officedde + :\nAVABET 0.34 KGS PA\n< ВЫВОД СРЕДСТВ\n"
                  "Пополнение счета Вывод средств\nВЫВОД СРЕДСТВ СО СЧЕТА\nЗапросы навывод А\nОБНОВИТЬ СТАТУСЫ\n"
                  "Дата запроса 29.07.2026 (23:25)\nВыплата возможна с 29.07.2026 (23:25)\nСпособ выплаты Электронные\n"
                  "Сумма 1000.00 KGS\nСтатус Одобрено")


# ---------------------------------------------------------------- п.1: the AvaBet page "Pending" is not a receipt

async def test_the_pending_page_after_an_old_receipt_does_not_bring_that_receipt_back(h: Harness):
    wire(h, r=VF_450, page=AVABET_PENDING)
    calls = record(h)
    await h.send(set_chat(), msg(None, media=photo("r")))  # an earlier test in the same chat
    await h.send(msg("my deposit did not arrive", media=photo("page")))
    d = await h.dialogue()
    assert "receipt" not in d.payment.details and "450" not in str(d.payment.details)
    assert any("NOT a receipt" in f for f in calls[-1].facts)
    await h.send(msg("3 days"))
    await h.send(msg("01001982785"), msg("I have no receipt"), msg("no"))
    note = l1_note(h) if "InvokeOperator" in h.consultant.types() else ""
    assert "450" not in note and "receipt: received" not in note


async def test_the_pending_page_alone_then_the_topic_does_not_count_the_old_receipt(h: Harness):
    wire(h, r=VF_450, page=AVABET_PENDING)
    await h.send(set_chat(), msg(None, media=photo("r")))
    await h.send(msg(None, media=photo("page")))
    await h.send(msg("my deposit did not arrive"), msg("3 days"))
    d = await h.dialogue()
    assert "receipt" not in d.payment.details and "450" not in str(d.payment.details)
    assert "InvokeOperator" not in h.consultant.types()


async def test_the_receipt_of_this_turn_is_still_counted(h: Harness):
    wire(h, r=VF_450)
    await h.send(set_chat(), msg(None, media=photo("r")))
    await h.send(msg("my deposit did not arrive"))
    d = await h.dialogue()
    assert d.payment.details.get("receipt", "").startswith("received")


# ---------------------------------------------------------------- п.4: the reason of a refused withdrawal

def test_the_refusal_in_the_history_keeps_its_reason():
    info = parse_ocr(CI_HISTORY)
    assert info["kind"] == "error_screen"
    text = describe_image(info)
    assert "Demande de documents" in text and "sécurité" in text
    assert "avabet.ci" not in info["error_text"] and "5482970919" not in text


@pytest.mark.parametrize("words", [None, "Je n'arrive pas à retirer"])
async def test_the_document_request_is_named_not_the_general_conditions(h: Harness, words):
    wire(h, s=CI_HISTORY)
    calls = record(h)
    await h.send(set_chat(), msg(words, media=photo("s"), country="CI", language="fr"))
    req = calls[-1]
    assert req.task is Task.ANSWER
    assert DOCS_REQUEST_FACT in req.facts and "security@ava.bet" in DOCS_REQUEST_FACT
    assert not any("A withdrawal goes through if" in f for f in req.facts)


# ---------------------------------------------------------------- п.5: the time of the payment in the L1 card

@pytest.mark.parametrize("words", ["امبارح الساعة 5 العصر", "вчера в 5 вечера", "yesterday at 5 pm",
                                   "yesterday 17:00", "hier à 17h"])
def test_yesterday_at_five_pm_is_17_00_of_yesterday(words):
    now = dt.datetime(2026, 12, 8, 14, 0, tzinfo=CAIRO)
    assert moment_in_text(words, now) == dt.datetime(2026, 12, 7, 17, 0, tzinfo=CAIRO)


@pytest.mark.parametrize("words", ["3 days", "вчера", "2 часа назад", "jana saa 5 jioni"])
def test_no_moment_without_a_day_and_an_hour(words):
    assert moment_in_text(words, dt.datetime(2026, 12, 8, 14, 0, tzinfo=CAIRO)) is None


def test_the_hour_with_a_part_of_the_day_is_in_the_afternoon():
    now = dt.datetime(2026, 12, 8, 14, 0, tzinfo=CAIRO)
    when = {"days_ago": 1, "time": "5", "part_of_day": "afternoon"}
    assert moment(when, now) == dt.datetime(2026, 12, 7, 17, 0, tzinfo=CAIRO)
    assert hours_since(when, now) == (21.0, 21.0)


def test_the_card_takes_the_day_and_hour_from_the_words_not_from_the_waiting_time(h: Harness):
    h.engine._clock = lambda: dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.UTC)  # 14:00 in Cairo
    d = Dialogue(chat_id="c", country="EG")
    d.payment = PaymentCase(kind="deposit")
    d.payment.wait_hours = 39  # the edge of the range the engine used (it gave 06.12 23:00)
    value = h.engine._paid_at_for_card(d, "امبارح الساعة 5 العصر")
    assert value.startswith("07.12.2026 17:00 (Africa/Cairo)") and "امبارح" in value


# ---------------------------------------------------------------- п.6: what the receipt shows is not asked

def test_wallet_names_as_they_stand_on_real_receipts():
    assert parse_ocr(O_DENGI)["method"] == "O!Dengi"
    assert parse_ocr(MERCADO_DARK)["method"] == "Mercado Pago"
    assert parse_ocr("OPay\nTransaction Receipt\n₦5,000.00\nSuccessful\nTransaction No. 250912345678")["method"] == "OPay"
    assert parse_ocr("mbank\nИтого 500,00 с\nКвитанция № 77120055")["method"] == "MBank"
    assert parse_ocr("O!Bank\nВыписка по счету\nИтого 500,00 с").get("method") != "MBank"


def test_the_spanish_date_with_a_dash_before_the_hour():
    info = parse_ocr(MERCADO_DARK)
    assert info["amount"] and when_from_receipt(info["datetime"]) == {"date": "21/10", "time": "13:44"}


async def test_a_receipt_with_a_logo_only_is_not_followed_by_the_question_about_the_method(h: Harness):
    wire(h, s=MBANK_LOGO_LOST)
    calls = record(h)
    await h.send(set_chat(), msg("Депозит не пришел", media=photo("s"), country="KG", language="ru"))
    d = await h.dialogue()
    assert d.payment.details["method"] == RECEIPT_METHOD
    assert all(c.missing_detail != "method" for c in calls)
    assert calls[-1].task is Task.ASK_WAIT_TIME  # retest 18.12 п.2: the waiting time is asked with the buttons, never counted from the date in the file
    facts = " ".join(calls[-1].facts)
    assert "do NOT ask for it" in facts and "NOT read from the receipt: the payment method" not in facts


async def test_o_dengi_receipt_goes_without_the_method_question(h: Harness):
    wire(h, s=O_DENGI)
    calls = record(h)
    await h.send(set_chat(), msg("Депозит не пришел", media=photo("s"), country="KG", language="ru"))
    assert (await h.dialogue()).payment.details["method"] == "O!Dengi"
    assert all(c.missing_detail != "method" for c in calls)


async def test_the_withdrawal_request_on_the_page_is_what_the_bot_sees_before_the_topic(h: Harness):
    wire(h, s=KG_WITHDRAWALS)
    calls = record(h)
    await h.send(set_chat(), msg(None, media=photo("s"), country="KG", language="ru"))
    assert any("do NOT ask again for what it shows" in f for f in calls[-1].facts)
    await h.send(msg("вывод не пришел", country="KG", language="ru"))
    d = await h.dialogue()
    assert "29.07.2026 23:25" in d.payment.details["paid_at"]
    assert calls[-1].task is Task.ASK_WAIT_TIME  # retest 18.12 п.2: the waiting time is asked with the buttons, never counted from the date in the file


def test_the_approved_status_of_the_request():
    info = parse_ocr(KG_WITHDRAWALS)
    assert info["kind"] == "withdrawal_request" and info["status"] == "successful"


async def test_a_receipt_without_a_readable_date_is_named_before_the_time_question(h: Harness):
    wire(h, s="Mercado Pago\nS 150.000,00\nTransferencia enviada\nID Operacion 1436120541723697900")
    calls = record(h)
    await h.send(set_chat(), msg("deposit did not arrive", media=photo("s"), country="AR"))
    req = calls[-1]
    assert req.task is Task.ASK_WAIT_TIME
    assert any("you received the receipt" in f for f in req.facts)


@ocr_ok
async def test_grey_text_on_a_dark_receipt_is_read_by_the_binary_pass():
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 34)
    except OSError:
        pytest.skip("no TrueType font")
    im = Image.new("RGB", (900, 700), (30, 30, 30))
    dr = ImageDraw.Draw(im)
    dr.text((60, 80), "Yazmin Cordoba", font=font, fill=(240, 240, 240))
    dr.text((60, 160), "21 de octubre de 2026 - 13:44", font=font, fill=(62, 62, 62))  # grey on black
    dr.text((60, 240), "$ 150.000,00", font=font, fill=(240, 240, 240))
    dr.text((60, 320), "Transferencia enviada", font=font, fill=(120, 220, 160))
    dr.text((60, 400), "MercadoPago", font=font, fill=(240, 240, 240))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    binary = _binary_variant(buf.getvalue())
    assert binary
    info = await OcrReader().read_image(buf.getvalue(), "image/png")
    assert info["kind"] == "payment_receipt" and "2026" in (info.get("datetime") or "")


# ---------------------------------------------------------------- п.9: the buttons fit the question

@pytest.mark.parametrize("text", ["правильный ли номер получателя?", "Is the recipient number correct?",
                                  "هل رقم المستلم صحيح؟", "الرقم ده صح؟", "ce numéro est correct ?"])
def test_the_question_about_the_recipient_number_is_recognised(text):
    assert playbook.match(text) == "recipient_number"


async def test_the_recipient_number_question_gets_an_answer_without_the_12_buttons(h: Harness):
    calls = record(h)
    await h.send(set_chat(), msg("правильный ли номер получателя?", language="ru"))
    assert calls[-1].task is Task.ANSWER and any("deposit request" in f for f in calls[-1].facts)
    assert buttons(h) == []

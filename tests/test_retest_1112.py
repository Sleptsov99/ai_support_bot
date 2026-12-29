"""Retest 11.12: what was still open (п.1, 3, 5, 6, 9 of the document).

The OCR texts below follow what Tesseract gives on the real screenshots of the retest (test_receipts/real_0712 in the
project files); the screenshots themselves are not in the repository (personal data), numbers are changed.
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pytest

from support_bot.core.engine import _BUTTON_REF, _PLACEHOLDER, _TASHKEEL, Engine, _said_number
from support_bot.core.llm import Analysis, Composed, Option, Task
from support_bot.core.state import Dialogue, PaymentCase
from support_bot.privacy.local_model import describe_image
from support_bot.privacy.ocr import _heading_amount, parse_ocr

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_retest_3011 import AVABET_PENDING, buttons, l1_note, photo, record, wire

CAIRO = ZoneInfo("Africa/Cairo")
NOW = dt.datetime(2026, 12, 11, 12, 0, tzinfo=dt.UTC)

# two SMS of VF-Cash on one photo: the upper one cut (balance 401.51, 21:21), the lower one the transfer of 200 (21:37)
TWO_SMS = ("> رصيد حسابك فى كوداكون\nر الحالي 401.51\nتابيخ العملية 21:21 17-10-26 .\n/ 024826636181\n"
           "ks © 200\n2A73 1041 مصاريف\n2 200.51\nالعملية 21:37 0-26\n622 العماية 024827364702")
TWO_SMS_CLEAN = ("VF-Cash\nرصيد حسابك فى فودافون كاش\n401.51 جنيه\nتاريخ العملية 21:21 17-10-26\n"
                 "تم تحويل 200 جنيه لرقم 01154130000\nتاريخ العملية 21:37 17-10-26")
VF_200 = ("0 VF-Cash © >\nتم تحويل 200 جنيه\nلرقم 01154130000\nمصاريف الخدمة 0 جنيه\nرصيد حسابك فى\n"
          "فودافون كاش الحالي\n.0.71\nتاريخ العملية 57:02\n26-09-14 :\nرقم العملية\n023687600000 :")
VF_300 = "VF-Cash © >\nتم تحويل 300\nجنيه لرقم\n01036980000\n5 جنيه رصيد\nفودافون"
WAVE = ("22:00 MH ar ll @\n€\n-2.000F\nPaiement Chez Danielle\nPartager\nStatut Effectué\nFrais OF\n"
        "Date et heure 8 sept. 2026 9:27 PM\nNouveau solde 450F\nID de transaction T_UN3NUMFWUQ")
MBANK = ("18:50 © 17 F\nОтмена ch\nnk\nУслуга Элкарт\nРеквизит 9417660000000000\nПолучатель AD**** ZH******\n"
         "Дата и время 10.10.2026 18:49\nИтого 500,00 ©\nКвитанция №Р1010124900000")
MERCADO_1 = ("14:42 9 = ll 09\n<\nYazmin Cordoba\n21 de octubre de 2026 13:44\nS 150.000,00\n"
             "© Transferencia enviada\nBanco © MercadoPago\nID Operacion 1436120541700000000")
MERCADO_2 = ("14:42 =\n<\n21 де octubre de 2026 - 13:57\n6 50.000,00\n© Transferencia enviada\n"
             "Banco © Personal Pay\nS 50.000,00")
KG_WITHDRAWALS = ("22:49 +\navabet.kg/ru/officedde + :\nAVABET 0.34 KGS PA\n< ВЫВОД СРЕДСТВ\n"
                  "Пополнение счета Вывод средств\nВЫВОД СРЕДСТВ СО СЧЕТА\nЗапросы навывод А\nОБНОВИТЬ СТАТУСЫ\n"
                  "Дата запроса 29.07.2026 (23:25)\nВыплата возможна с 29.07.2026 (23:25)\nСпособ выплаты Электронные\n"
                  "Сумма 1000.00 KGS\nСтатус Одобрено")
ETISALAT_REQUEST = ("سحب الأموال\n(14:10) 27.11.2026 تاريخ تقديم الطلب\n(14:10) 27.11.2026 الدفع ممكن مع\n"
                    "طريقة الدفع Etisalat Cash\nEGP 1200.00 المبلغ\nالحالة: تمت الموافقة")
VF_450 = ("Vodafone Cash\nTransfer successful\nAmount: 450.00 EGP\nDate: 28/11/2026 17:05\nFrom: 01112220000\n"
          "To: 01009990000\nTransaction ID: VC82730000")
USSD = ("Оо». 46 79% 1:12\nتم تحويل 300 جنيه لرقم 01012340000\nمصاريف الخدمة 1.5 جنيه . LI *#9 و\n"
        "إرسال إلغاء")
OPAY_DOCX = ("OPay\nTransaction Receipt\n₦5,000.00\nSuccessful\nTransaction Date\nSep 12th, 2026 14:22:31\n"
             "Recipient Details\nJOHN DOE\nOPay | 803 123 9876\nSender Details\nJANE DOE\nOPay | 810 *** 4567\n"
             "Transaction No.\n250912345678901234")


def clocked(h: Harness) -> Harness:
    h.engine._clock = lambda: NOW
    return h


# ---------------------------------------------------------------- п.1 / п.5: two SMS on one screenshot

def test_the_last_sms_gives_the_time_and_the_balance_is_never_the_amount():
    info = parse_ocr(TWO_SMS)
    assert info["kind"] == "payment_receipt" and info["several"]
    assert info["datetime"] == "17-10-26 21:37" and "401" not in str(info.get("amount"))
    clean = parse_ocr(TWO_SMS_CLEAN)
    assert clean["amount"] == "200 جنيه" and clean["datetime"] == "17-10-26 21:37"
    assert clean["recipient_last4"] == "0000" and clean["sender_last4"] is None
    text = describe_image(clean)
    assert "SEVERAL SMS" in text and "balance" in text and "RECIPIENT" in text and "401" not in text


def test_the_balance_on_the_line_below_its_label_is_not_the_amount():
    assert parse_ocr("VF-Cash\nرصيد حسابك فى فودافون كاش\n401.51 جنيه\nرقم العملية 0248")["amount"] is None
    # but "Insufficient balance" + "Amount: 1000 EGP" keeps the amount
    failed = parse_ocr("Vodafone Cash\nTransaction failed\nInsufficient balance\nAmount: 1000 EGP")
    assert failed["amount"] == "1000 EGP"


async def test_the_amount_the_player_wrote_wins_over_a_number_the_model_took_from_the_screen(h: Harness):
    clocked(h)
    wire(h, s=TWO_SMS)
    analyze = h.engine.llm.analyze

    async def model(req):  # what DeepSeek did: the balance as the amount, the recipient as the wallet
        a = await analyze(req)
        if req.media:
            from dataclasses import replace
            a = replace(a, payment_details={"amount": "401.51", "wallet": "01154130000"})
        return a

    h.engine.llm.analyze = model
    await h.send(set_chat(), msg("الايداع مجاش", media=photo("s"), language="ar"))
    p = (await h.dialogue()).payment
    assert "401" not in str(p.details) and "wallet" not in p.details
    assert p.details["paid_at"].startswith("17-10-26 21:37")


def test_a_model_amount_counts_only_if_the_player_wrote_it():
    assert _said_number("200 EGP", "حولت ٢٠٠ والايداع مجاش")
    assert not _said_number("401.51", "حولت 200 والايداع مجاش")
    assert _said_number("$ 150.000,00", "pagué 150000")


def test_the_recipient_number_is_not_the_wallet_of_the_player(h: Harness):
    d = Dialogue(chat_id="c", country="EG")
    d.payment = PaymentCase(kind="deposit")
    d.payment.receipts = [{"amount": "200 جنيه", "recipient_last4": "0000"}]
    from support_bot.core.engine import _Ctx
    ctx = _Ctx(d=d, text="01154130000", media=(), reply_to=None,
               analysis=Analysis(payment_details={"wallet": "01154130000"}), words="01154130000")
    h.engine._merge_details_only(ctx)
    assert "wallet" not in d.payment.details


# ---------------------------------------------------------------- п.1 / п.3: the AvaBet page next to a receipt

async def test_the_pending_page_in_the_same_turn_as_a_receipt_is_named_apart(h: Harness):
    clocked(h)
    wire(h, r=VF_450, page=AVABET_PENDING)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive", media=photo("r") + photo("page")))
    p = (await h.dialogue()).payment
    assert "500 EGP" in p.details["other_screens"] and "NOT a receipt" in p.details["other_screens"]
    assert "500" not in p.details["amount"]
    assert any("only the receipt is a receipt" in f for f in calls[-1].facts)


# ---------------------------------------------------------------- п.5: two Mercado Pago receipts

async def test_both_receipts_go_to_the_card(h: Harness):
    clocked(h)
    wire(h, a=MERCADO_1, b=MERCADO_2)
    await h.send(set_chat(), msg("no me llegó el depósito", media=photo("a") + photo("b"), country="AR",
                                 language="es"))
    p = (await h.dialogue()).payment
    assert "150.000" in p.details["amount"] and "50.000,00" in p.details["amount"].split("+")[1]
    assert p.details["receipts"].startswith("2 receipts")


async def test_a_second_receipt_in_a_later_message_is_added(h: Harness):
    clocked(h)
    wire(h, a=MERCADO_1, b=MERCADO_2)
    await h.send(set_chat(), msg("no me llegó el depósito", media=photo("a"), country="AR", language="es"))
    await h.send(msg(None, media=photo("b"), country="AR", language="es"))
    p = (await h.dialogue()).payment
    assert "150.000" in p.details["amount"] and "50.000" in p.details["amount"].split("+")[1]


def test_the_date_of_the_receipt_is_not_the_client_words(h: Harness):
    h.engine._clock = lambda: NOW
    d = Dialogue(chat_id="c", country="AR")
    d.payment = PaymentCase(kind="deposit")
    value = h.engine._paid_at_for_card(d, "21 de octubre de 2026 13:44 (from the receipt)")
    assert "client's words" not in value and value.startswith("21.10.2026 13:44") and "on the receipt" in value


def test_the_cyrillic_de_of_a_spanish_date():
    assert parse_ocr(MERCADO_2)["datetime"].startswith("21 de octubre de 2026")


# ---------------------------------------------------------------- п.6: what the receipt shows is not asked

def test_the_big_amount_of_the_wave_receipt():
    assert _heading_amount(["-2.000 FCFA"]) == "2.000 FCFA"
    info = parse_ocr(WAVE)
    assert info["amount"] == "2.000 FCFA" and "450" not in info["amount"]


@pytest.mark.parametrize("words", ["вывод не пришел", "السحب موصلش", "مسحوباتي مجتش", "withdrawal did not arrive",
                                   None])
async def test_the_withdrawal_request_opens_the_case_at_once(h: Harness, words):
    clocked(h)
    wire(h, s=ETISALAT_REQUEST)
    calls = record(h)
    await h.send(set_chat(), msg(words, media=photo("s"), language="ar"))
    d = await h.dialogue()
    assert d.payment and d.payment.kind == "withdrawal" and not d.payment.over_threshold
    assert d.payment.details["paid_at"].startswith("27.11.2026 14:10")
    assert all(c.task is not Task.ANSWER for c in calls)
    assert calls[-1].task is Task.ASK_WAIT_TIME  # retest 18.12 п.2: the waiting time is asked with the buttons, never counted from the date in the file


@pytest.mark.parametrize("words", ["السحب موصلش", "вывод не пришел", "my withdrawal did not arrive"])
async def test_the_withdrawal_did_not_come_in_words_is_a_case(h: Harness, words):
    calls = record(h)
    await h.send(set_chat(), msg(words, language="ar"))
    assert (await h.dialogue()).payment.kind == "withdrawal"
    assert calls[-1].task is Task.ASK_WAIT_TIME


async def test_the_kg_request_alone_is_not_followed_by_the_time_question(h: Harness):
    clocked(h)
    wire(h, s=KG_WITHDRAWALS)
    calls = record(h)
    await h.send(set_chat(), msg(None, media=photo("s"), country="KG", language="ru"))
    await h.send(msg("вывод не пришел", country="KG", language="ru"))
    d = await h.dialogue()
    assert "29.07.2026 23:25" in d.payment.details["paid_at"]
    assert "wallet" not in d.payment.details  # "вывод не пришел" is not the answer to "your wallet number?"
    assert calls[-1].task is Task.ASK_WAIT_TIME  # retest 18.12 п.2: the waiting time is asked with the buttons, never counted from the date in the file


async def test_a_receipt_alone_asks_deposit_or_withdrawal_not_the_time(h: Harness):
    clocked(h)
    wire(h, s=MBANK)
    calls = record(h)
    await h.send(set_chat(), msg(None, media=photo("s"), country="KG", language="ru"))
    assert calls[-1].task is Task.CLARIFY_PAYMENT_TOPIC and len(buttons(h)) == 2
    await h.send(msg(None, variant="top:deposit_missing", country="KG", language="ru"))
    d = await h.dialogue()
    assert d.payment.details["paid_at"].startswith("10.10.2026 18:49")
    # retest 18.12 п.2: the date on the receipt is not the waiting time: it is asked with the buttons
    assert calls[-1].task is Task.ASK_WAIT_TIME and buttons(h) == ["wait:lt2", "wait:2to24", "wait:gt24"]


async def test_a_receipt_with_the_amount_and_without_the_date_names_the_amount(h: Harness):
    wire(h, s=VF_300)
    calls = record(h)
    await h.send(set_chat(), msg("الايداع مجاش", media=photo("s"), language="ar"))
    req = calls[-1]
    assert req.task is Task.ASK_WAIT_TIME
    assert any("the amount on the receipt IS read: 300" in f for f in req.facts)


async def test_the_vf_cash_sms_of_200_is_not_asked_again(h: Harness):
    clocked(h)
    wire(h, s=VF_200)
    calls = record(h)
    await h.send(set_chat(), msg("الايداع مجاش", media=photo("s"), language="ar"))
    p = (await h.dialogue()).payment
    assert p.details["amount"].startswith("200")
    assert all(c.missing_detail is None or "amount" not in c.missing_detail for c in calls)


def test_the_wallet_of_the_sender_in_a_word_receipt():
    info = parse_ocr(OPAY_DOCX)
    assert info["method"] == "OPay" and info["sender_last4"] == "4567"
    assert info["datetime"].startswith("Sep 12, 2026")


# ---------------------------------------------------------------- п.9: the buttons fit the question

@pytest.mark.parametrize("text", ["اضغط على أحد الخيارات أدناه", "اختَر من الأزرار 👇",
                                  "Please choose one of the options below.", "Выберите один из вариантов ниже"])
def test_button_references_with_vowel_marks_and_options(text):
    assert _BUTTON_REF.search(_TASHKEEL.sub("", text))


async def test_no_choose_from_the_buttons_without_buttons(h: Harness):
    async def compose(req):
        return Composed("ده شباك USSD وليس إيصالاً. اختَر من الأزرار 👇", "Partial", ())

    h.engine.llm.compose = compose
    wire(h, s=USSD)
    await h.send(set_chat(), msg(None, media=photo("s"), language="ar"))
    text = h.consultant.last_text("chat1")
    assert "الأزرار" not in text and "USSD" in text


async def test_a_template_button_is_dropped(h: Harness):
    async def compose(req):
        return Composed("كم المبلغ اللي حولته؟", "Partial", (Option("free:1", "المبلغ كذا"), Option("free:2", "300")))

    h.engine.llm.compose = compose
    await h.send(set_chat(), msg("عندي سؤال عن الايداع", language="ar"))
    labels = [b.get("text") for b in (h.consultant.for_chat("chat1")[-1].get("replyMarkup") or {}).get("buttons", [])]
    assert "المبلغ كذا" not in labels
    assert _PLACEHOLDER.search("المبلغ كذا") and not _PLACEHOLDER.search("Vodafone Cash")


async def test_a_ussd_window_alone_gets_no_12_topic_buttons(h: Harness):
    async def analyze(req):  # DeepSeek: "not understood" for a file without words
        return Analysis(language="ar", understood=False, signal="not_understood")

    h.engine.llm.analyze = analyze
    wire(h, s=USSD)
    calls = record(h)
    await h.send(set_chat(), msg(None, media=photo("s"), language="ar"))
    assert calls[-1].task is not Task.CLARIFY_UNRECOGNIZED
    assert len(buttons(h)) < 12


def test_engine_imports_still_work():
    assert Engine and l1_note and CAIRO

"""Retest 11.12, the points added to the document later: п.5 (the wallet number is checked by the format of its
method) and п.6 (the amount / method the player wrote differs from the receipt: asked, the card gets the confirmed one
and a note). Dialogue of the retest: Etisalat Cash, "5000 egp 8.12 2:55", "4212", a receipt of 500 EGP."""
from __future__ import annotations

import pytest

from support_bot.core.llm import Task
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
    assert "wallet: not said by the client" in note and "wallet_note: not received in a valid format" in note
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
    # retest 18.12 п.1: the player is not asked which amount is right; the card has both and «amounts do not match»
    assert all(c.task is not Task.COLLECT_PAYMENT_DETAILS or c.missing_detail != "amount" for c in calls)
    note = l1_note(h)
    assert "confirmed by the client" not in note
    assert "AMOUNTS DO NOT MATCH (суммы не совпадают): the client wrote «5000" in note
    assert "the receipt shows 500.00" in note


async def test_the_method_of_the_words_and_of_the_receipt_differ(h: Harness):
    clocked(h)
    wire(h, r=VF_500)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg("3 days already"))
    await h.send(msg("Etisalat Cash"), msg("500 egp 8.12 2:55"), msg("01112345678"))
    await h.send(msg(media=photo("r")))
    assert all(c.missing_detail != "method" for c in calls[-1:])  # retest 18.12 п.1: not asked, only noted
    note = l1_note(h)
    assert "  method: Etisalat Cash\n" in note and "METHODS DO NOT MATCH (методы не совпадают)" in note
    assert "the receipt is from Vodafone Cash" in note


# ---------------------------------------------------------------- п.1 / п.3 on 292 real files of the testers
# OCR texts as Tesseract gives them on the files of the testers' folder (numbers and names changed)

from support_bot.privacy.ocr import parse_ocr

AVABET_NOT_RECEIPTS = {
    "es withdrawal requests": ("RETIRANDO DE LA CUENTA\n1700000000\nTipos de sistemas de pago\nSolicitudes de retirada А\n"
                               "RENOVAR ESTADO\nFecha de solicitud 09.09.2026 (14:53)\nEl pago es posible del 09.09.2026 "
                               "(14:53)\nModo de pago Electrénico\nImporte 15000.00 ARS\nEstado -\nTRANSFERENCIA BANCARIA\n"
                               "mercado mercado"),
    "ar bet history": ("(ue 12:47) 29.09.2026\nN2 88000000000\nالفقرص: 2.64\nالرهان: ج.م 40\nالحالة: ©\n"
                       "هم كرة القدم. بطولة الولايات الأمريكية المتحدة . NCAA\nالحالة: © خسارة"),
    "fr payment inquiry": ("< Demandes de paiement\n< Demande n° 23600000\nErreur de dépôt\nNouveau\nDemande\n"
                           "Numéro de la demande 23600000\nDate et heure de la demande 10/10/2026 / 18:07\nTransaction\n"
                           "Méthode Unknown\nMontant 125,00\nMonnaie GHS\nVotre identifiant de joueur 1800000000"),
    "en unpaid top-up": ("< Account deposits ©\nYou have an outstanding\nrequest to top up your account.\n"
                         "Amount to pay: 100.00 EGP\nIf you have not made a transfer\nyet, you can find the payment\n"
                         "details below:\nBank name Vodafone 4508\nVodafone 01000004508\nOK"),
    "en unpaid top-up with telegram": ("< Account deposits\nThe payment may be credited within 2 hours. If you have not\n"
                                       "received the funds, please contact payment-support@ava.bet or\nwrite to us on "
                                       "Telegram @Payment_support_AVA\nYou have an outstanding request to top up your "
                                       "account.\nAmount to pay: 100.00 EGP"),
    "ar notifications": ("D رسائل >\n(so 12:56) 01.11.2026\nتم رفض إيداع EGP 300.00 عبر\nالدفع الإلكتروني (رفض!)\n"
                         "العملية إيداع بمبلغ 300.00 EGP عبر الدفع\nالإلكتروني تم رفضه من قبل العامل!\n"
                         "رائج المفضلة القسيمة التاريخ القائمة"),
    "en notifications": ("€ Messages 0\n07.10.2026 )09:29(\nDeposit rejected in the amount of 4800.00\nTZS via epayment "
                         "(Rejected!)\nDeposit transaction in the amount of 4800.00 TZS via\nepayment rejected by operator!\n"
                         "Popular Favorites Bet slip History Menu"),
    "fr bet details": ("< Détails du pari\n25.10.2026 (11:04)\nCombiné № 89400000000\n2 Nombre d'événements : 2 2 de 2 "
                       "terminés\nCote: 1.201\nMise : 19700 F\nStatut : © Perdu\nPopulaire Favoris Coupon Historique Menu"),
    "ru payment inquiry": ("< Обращение №22600000\nНе дошло пополнение\nВ работе\nОбращение\nНомер обращения 22600000\n"
                           "Дата и время обращения 22.09.2026 / 00:11\nОперация\nМетод MBank\nДата и время операции "
                           "21.09.2026 / 23:52\nСумма 25 000,00\nВалюта KGS\nВаш ID игрока 1700000000\nРеквизиты агента -"),
    "ar amount form with bonus": "© 1800000000\nأدخل المبلغ\n!800 12\n:#8 اتزرع مكافاه\n935",
    "hpay payment page": ("x HPay\nSent a payment\nGet instruction\nTransfer the exact amount stated on this\npage. If a "
                          "different amount is sent, the\npayment will NOT be credited!\nAmount to pay\n500.00 KGS ©\n"
                          "Phone number\n+996500000000 ©\nBeneficiary\nCancel order"),
}


@pytest.mark.parametrize("name", sorted(AVABET_NOT_RECEIPTS))
def test_pages_of_avabet_are_never_a_receipt(name):
    assert parse_ocr(AVABET_NOT_RECEIPTS[name])["kind"] not in ("payment_receipt", "chat_screenshot")


def test_a_bet_is_named_a_bet():
    for name in ("fr bet details", "ar bet history"):
        info = parse_ocr(AVABET_NOT_RECEIPTS[name])
        assert info["kind"] == "avabet_page" and info["page"] == "bet"


def test_requests_without_the_title_and_with_one_rejected_are_requests():
    kg = ("00:14\nДата запроса 24.10.2026 (20:52)\nВыплата возможна с 24.10.2026 (20:52)\nСпособ выплаты Электронные\n"
          "Сумма 4000.00 KGS\nСтатус Одобрено")
    assert parse_ocr(kg)["kind"] == "withdrawal_request"
    jo = ("ava-jo.bet\n< WITHDRAWAL\nWITHDRAWING FROM ACCOUNT\nWithdrawal requests A\n© REFRESH STATUS\n"
          "Date of request 22.10.2026 (20:01)\nPayout available from 22.10.2026 (20:01)\nPayment method Electronic\n"
          "Amount 4000.00 JOD\nStatus Under review\nDate of request 22.10.2026 (19:43)\nAmount 100.00 JOD\nStatus Rejected")
    assert parse_ocr(jo)["kind"] == "withdrawal_request"


def test_the_same_method_rule_in_arabic_is_read_as_the_rule():
    info = parse_ocr("© سحب الأموال >\nلن يتم الموافقة على السحوبات إلا عند إجرائها باستخدام\n"
                     "طريقة الدفع نفسها التي تم استخدامها للإيداع.")
    assert info["kind"] == "error_screen" and "نفسها" in info["error_text"]


SMS_RECEIPTS = {
    "e& sms with a code": ("< e&money 8 2\nMonday, 31 August 2026\n© 302.00 EGP\nsuccessfully\ntransferred\nto number\n"
                           "01000003957\nTransfer fees is\n1.51 EGP.\nYour current\nwallet balance is\n2.24 EGP.\n"
                           "For e& money\nbalance inquiry\ncall *777*4# with\ne& money enjoy"),
    "airtel zm": ("Payment of ZMW\n100.00 Till Number\nLIPILA TECHNOLOGIES LTD.\nAirtel Money bal is ZMW\n5.39. TID:\n"
                  "MP260929.1752.D36258."),
    "ghana ussd push details": ("Transaction Details\nTransaction Type Online Payment with\nUSSD push\nTransaction ID "
                                "0000014800000000\nDate 10-Oct-2026 02:43:59 PM\nCharge GHS 0.0\nAmount GHS 125.0"),
    "proxypay cd": ("TID: MP261025.1602.D26308.\nCher client, vous avez envoye\n1000.0000 CDF a PROXYPAY.\n"
                    "Votre nouveau solde:\n12097.3860 CDF."),
    "arab bank jo": "Arab Bank\n4.850JOD alia:\nمن حساب\n0162*500 إلى\nHASAN S\nالرصيد 11.400JOD",
}


@pytest.mark.parametrize("name", sorted(SMS_RECEIPTS))
def test_wallet_and_bank_messages_are_receipts(name):
    info = parse_ocr(SMS_RECEIPTS[name])
    assert info["kind"] == "payment_receipt" and info["amount"]


def test_the_balance_is_not_the_amount_and_the_tid_is_whole():
    info = parse_ocr(SMS_RECEIPTS["airtel zm"])
    assert info["amount"] == "100.00 ZMW" and info["_txn"] == "MP260929.1752.D36258"
    assert parse_ocr(SMS_RECEIPTS["e& sms with a code"])["amount"].startswith("302")


def test_the_advert_under_an_opay_receipt_is_not_a_withdrawal():
    text = ("Transaction Receipt\n₦2,000.00\nSuccessful\nSep 11th, 2026 03:10:05\nTransaction No. 260911140300000000\n"
            "Merchant Name Paygate Limited\nEnjoy a better life with OPay. Get free transfers, withdrawals, bill payments,")
    assert parse_ocr(text)["kind"] == "payment_receipt"


def test_the_ussd_pop_up_is_still_a_ussd_window():
    assert parse_ocr("تم تحويل 300 جنيه لرقم 01012340000\nمصاريف الخدمة 1.5 جنيه\n*9#\nإرسال إلغاء")["kind"] == \
        "ussd_window"

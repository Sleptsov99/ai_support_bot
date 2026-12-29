"""Retest 2.12: pictures read wrongly or not read at all (п.1-7, 9 of the document).

The OCR texts below are what Tesseract gave on the screenshots of the retest document (the pictures there are
small, so some words are broken the same way as on real phone screenshots). The synthetic pictures that imitate
those screenshots are made by scripts/make_retest_0212_screens.py and run with the real Tesseract where it is
installed.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import importlib.util
import io
import re
from dataclasses import replace
from pathlib import Path

import pytest

from support_bot.core.engine import _BUTTON_REF, UNOPENED_FACT, UNREAD_FACT
from support_bot.core.guard import amounts_not_in
from support_bot.core.llm import Task
from support_bot.core.timeparse import when_from_receipt
from support_bot.privacy import MediaReader, OcrReader
from support_bot.privacy.local_model import describe_image
from support_bot.privacy.media import Seen
from support_bot.privacy.ocr import parse_ocr

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_retest_3011 import Uploads, l1_note, photo, record, wire

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
RECEIPTS = Path(__file__).parent / "receipts"
ocr_ok = pytest.mark.skipif(not OcrReader.available(), reason="tesseract is not installed")

# ---------------------------------------------------------------- what Tesseract read on the retest screenshots

CI_METHODS = ("22:27 Retirer des fonds 4G 79%\nRETRAIT DU COMPTE\nTypes de systémes de paiement\nDemandes de retrait\n"
              "Confirmez les transactions via: SMS\nPORTEFEUILLES ÉLECTRONIQUES\nWave\nPAIEMENTS MOBILES\nOrange MTN\n"
              "Moov Money")
ORANGE_SMS = ("7:39 46 87%\nOrangeCash\nعملية تحويل أموال ناجحة بمبلغ 1000.00\nجنيه لرقم 01212345678 رسوم التحويل\n"
              "5.00 جنيه، رصيدك الحالي 8.99 جنيه، رقم\nالمعاملة: 012345678912\nعرض مايفوتكش!\n"
              "وفر 540 جنيه على اشتراك Yango Play\nخصم 65% على اشتراك 6 شهور ب300 جنيه بدل 840 جنيه")
VF_FEE_0 = "VF-Cash\nتم تحويل 1300 جنيه لرقم 01012345678\nمصاريف الخدمة 0 جنيه رقم العملية 004512367123"
USSD_HOME = ("Оо». 46 79% 1:12\nالجمعة, € ديسمبر\nتم تحويل 300 جنيه لرقم 01012345678\n"
             "مصاريف الخدمة 1.5 جنيه . LI *#9 و\n0 لمزيد.\nإرسال إلغاء\nGoogle Meet Play Tools")
USSD_BUTTONS_ONLY = "تم تحويل 1300 جنيه لرقم 01012345678\nمصاريف الخدمة 0 جنيه\nإرسال إلغاء"
DAILY_LIMIT_AR = "لقد وصلت إلى حد السحب اليومي. حاول تقديم طلب سحب\nجديد لاحقا"
SAME_METHOD_EN = ("Withdrawals are only possible using the\nsame details that were used to make a\n"
                  "deposit. If you deposit money via different\npayment methods, you should withdraw\n"
                  "money in proportion to the amount you have\ndeposited via each payment method\n"
                  "Use recommended payment methods\nOK")
DEPOSIT_ERROR_AR = "إيداعات الحساب\nVodafone Cash\nخطأ\nتعذر إنشاء طلب الإيداع. يرجى المحاولة\nمرة أخرى لاحقا\nموافق"
REGISTERED = ("AvaBet\nRegistration completed successfully!\nYour account number: 123456789\nSave your login details\n"
              "Make a deposit")
MBANK = ("19:58 4G 87%\nmbank\nУслуга Элсом\nРеквизит 0555123456\nПолучатель AVABET\n"
         "Дата и время 02.12.2026 19:58\nИтого 500,00 с\nКвитанция № 77120055")
MERCADO = ("Mercado Pago\nComprobante de transferencia\n$ 5.000\n2 de diciembre de 2026, 19:40 hs\nPara: AVABET\n"
           "Número de operación 88123456789")


# ---------------------------------------------------------------- п.1 / п.7: only what is on the picture

def test_ci_withdrawal_page_is_not_a_request_and_the_clock_is_not_its_time():
    info = parse_ocr(CI_METHODS)
    assert info["kind"] == "avabet_page"
    assert not info.get("datetime") and not info.get("amount") and not info.get("status")
    text = describe_image(info)
    assert "22:27" not in text and "no request" in text


def test_a_list_of_methods_without_known_titles_is_still_a_page():
    info = parse_ocr("Retrait\nWave\nOrange\nMTN\nMoov Money")
    assert info["kind"] == "avabet_page" and not info.get("datetime")


def test_a_bare_time_in_the_first_lines_is_the_phone_clock():
    info = parse_ocr("21:05 Retrait 4G\nRetrait\nMontant 5000 FCFA\nEn cours")
    assert info.get("datetime") is None


def test_orange_cash_amount_is_after_the_word_not_from_the_advert():
    info = parse_ocr(ORANGE_SMS)
    assert info["kind"] == "payment_receipt" and info["method"] == "Orange Cash"
    assert info["amount"] == "1000.00 جنيه" and info["status"] == "successful"
    assert "540" not in describe_image(info) and "589" not in describe_image(info)


def test_a_zero_fee_is_never_the_amount():
    info = parse_ocr(VF_FEE_0)
    assert info["amount"] == "1300 جنيه"
    assert parse_ocr("VF-Cash\nمصاريف الخدمة 0 جنيه\nرقم العملية 004512367123").get("amount") is None


def test_mbank_total_in_som_and_the_date_on_the_receipt():
    info = parse_ocr(MBANK)
    assert info["kind"] == "payment_receipt" and info["method"] == "MBank"
    assert info["amount"] == "500,00 сом" and info["datetime"] == "02.12.2026 19:58"


def test_mercado_pago_spanish_date_is_read_with_the_day():
    info = parse_ocr(MERCADO)
    assert info["kind"] == "payment_receipt" and info["method"] == "Mercado Pago"
    assert info["datetime"].startswith("2 de diciembre de 2026")
    assert when_from_receipt(info["datetime"]) == {"date": "02/12", "time": "19:40"}


# ---------------------------------------------------------------- п.3: a USSD window is never a receipt

@pytest.mark.parametrize("text", [USSD_HOME, USSD_BUTTONS_ONLY, "تم تحويل 300 جنيه لرقم 01012345678 . اطلب #9* و 0",
                                  "تم تحويل 300 جنيه لرقم 01012345678 . اطلب *9# و 0"])
def test_ussd_window_in_any_reading_order(text):
    info = parse_ocr(text)
    assert info["kind"] == "ussd_window"
    assert "300" not in describe_image(info) and "1300" not in describe_image(info)


def test_a_real_vf_cash_sms_is_still_a_receipt():
    assert parse_ocr(VF_FEE_0)["kind"] == "payment_receipt"


# ---------------------------------------------------------------- п.4: errors and pages of AvaBet are read

@pytest.mark.parametrize("text,words", [
    (DAILY_LIMIT_AR, "حد السحب اليومي"), (SAME_METHOD_EN, "only possible using the / same details"),
    (DEPOSIT_ERROR_AR, "تعذر إنشاء طلب الإيداع"),
    ("Deposit\nError\nFailed to create a deposit request.\nPlease contact support.\nOK", "Failed to create"),
])
def test_error_screens_pass_their_text(text, words):
    info = parse_ocr(text)
    assert info["kind"] == "error_screen"
    assert words in info["error_text"] and words in describe_image(info)


def test_registration_done_screen_is_read_and_the_account_number_is_hidden():
    info = parse_ocr(REGISTERED)
    assert info["kind"] == "avabet_page" and info["page"] == "registration"
    text = describe_image(info)
    assert "registration completed" in text.lower() and "123456789" not in text and "6789" in text


# ---------------------------------------------------------------- п.6: what the receipt shows is not asked again

async def test_mercado_pago_second_screenshot_does_not_bring_back_how_long(h: Harness):
    h.engine._clock = lambda: dt.datetime(2026, 12, 3, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=-3)))
    wire(h, s1=MERCADO, s2=MERCADO.replace("Comprobante de transferencia", "Transferencia enviada"))
    calls = record(h)
    await h.send(set_chat(), msg("deposit did not arrive", media=photo("s1"), country="AR"))
    await h.send(msg(None, media=photo("s2"), country="AR"))
    # retest 18.12 п.2: the waiting time is asked with the buttons, never counted from the date in the file; the second screenshot
    # brings the next question, not the same one again
    asks = [c for c in calls if c.task is Task.ASK_WAIT_TIME]
    assert len(asks) == 2 and asks[0].facts != asks[1].facts
    d = await h.dialogue()
    assert d.payment.details["method"] == "Mercado Pago" and "2 de diciembre" in d.payment.details["paid_at"]


async def test_fields_not_read_from_the_receipt_are_not_claimed(h: Harness):
    wire(h, s1="mbank\nКвитанция № 77120055\nПолучатель AVABET\nУспешно")
    calls = record(h)
    await h.send(set_chat(), msg("deposit did not arrive", media=photo("s1"), country="KG"))
    facts = " ".join(f for c in calls for f in c.facts)
    assert "NOT read from the receipt" in facts and "the amount" in facts


def test_wallet_in_a_word_file_under_other_labels():
    for label in ("Phone number", "Sender number", "Mobile", "رقم الهاتف", "Numéro de téléphone"):
        info = parse_ocr(f"Vodafone Cash\nTransfer successful\nAmount: 1000 EGP\n{label}: 01001982785\n"
                         "Reference: TST-0000-4420")
        assert info["sender_last4"] == "2785", label


# ---------------------------------------------------------------- п.5: the L1 card

async def test_card_wallet_is_never_a_date_and_paid_at_has_a_date_and_hour(h: Harness):
    cairo = dt.timezone(dt.timedelta(hours=2))
    h.engine._clock = lambda: dt.datetime(2026, 12, 3, 12, 0, tzinfo=cairo)
    analyze = h.engine.llm.analyze

    async def with_date_as_wallet(req):  # the model took the date of the receipt for the wallet
        a = await analyze(req)
        if "01001982785" in (req.text or ""):
            a = replace(a, payment_details={**a.payment_details, "wallet": "09.09.2026 23"})
        return a

    h.engine.llm.analyze = with_date_as_wallet
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg("3 days already"))
    await h.send(msg("Vodafone Cash"), msg("1000, yesterday at 5 pm"), msg("01001982785"))
    await h.send(msg("I have no receipt"), msg("no, I don't have it"))
    note = l1_note(h)
    assert "wallet: 09.09.2026" not in note
    paid = next(ln for ln in note.splitlines() if "paid_at:" in ln)
    assert re.search(r"\d{2}\.\d{2}\.2026 \d{2}:00", paid), paid


def test_an_amount_the_player_never_said_is_caught():
    sources = ["Bonjour je n'arrive pas", "[attached withdrawal request: amount: 22200.00 XOF]"]
    assert amounts_not_in("J'ai bien reçu la demande : 1 000 XOF", sources) == ["1 000 XOF"]
    assert amounts_not_in("la demande de 22 200 XOF", sources) == []
    assert amounts_not_in("la demande de 22200 XOF", sources) == []


# ---------------------------------------------------------------- п.9: no "choose a button" without buttons

@pytest.mark.parametrize("text", [
    "كم مضى من الوقت منذ إتمام الدفع؟ اختر من الأزرار 👇",
    "И подскажите, сколько времени прошло с момента оплаты? Выберите вариант на кнопках ниже.",
    "How long ago did you pay? Please choose one of the buttons below.",
])
def test_button_references_are_found(text):
    assert _BUTTON_REF.search(text)
    rest = _BUTTON_REF.sub(" ", text).strip()
    assert rest.rstrip(" .").endswith(("؟", "?"))


# ---------------------------------------------------------------- п.2: files under load

class SlowReader:
    """The reader did not answer (busy server): read_image returns None although the picture is fine."""

    def __init__(self, fail_times: int):
        self.left = fail_times

    async def read_image(self, data, mime):
        if self.left > 0:
            self.left -= 1
            return None
        return parse_ocr("mbank\nИтого 500,00 с\nКвитанция № 77120055")


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (40, 40), "white").save(buf, format="PNG")
    return buf.getvalue()


async def test_a_busy_reader_is_tried_again():
    reader = MediaReader(Uploads({"m1": _png()}), SlowReader(1))
    from support_bot.core.llm import Media

    seen = await reader.describe((Media("m1", "image/png", None),))
    assert seen[0].kind == "payment_receipt"


async def test_a_fine_picture_the_reader_could_not_read_is_not_broken(h: Harness):
    from support_bot.core.llm import Media

    reader = MediaReader(Uploads({"m1": _png()}), SlowReader(5))
    seen = await reader.describe((Media("m1", "image/png", None),))
    assert seen[0].kind == "unread" and seen[0].opened and not seen[0].is_receipt_like
    assert "NOT broken" in seen[0]

    h.engine.media_reader = MediaReader(Uploads({"m1": _png()}), SlowReader(5))
    calls = record(h)
    await h.send(set_chat(), msg("deposit did not arrive", media=photo("m1")))
    assert all(c.task is not Task.MEDIA_UNREADABLE for c in calls)
    facts = [f for c in calls for f in c.facts]
    assert UNREAD_FACT in facts and UNOPENED_FACT not in facts


@ocr_ok
async def test_four_chats_with_files_at_once_are_all_read():
    files = {f"m{i}": (RECEIPTS / name).read_bytes() for i, name in enumerate(
        ["01_vodafone_success_en.png", "14_vfcash_sms_ar.png", "16_receipt_status_bar_clock.png",
         "17_orange_cash_sms_agent.png", "15_tigopesa_sms_photo.jpg", "02_vodafone_success_ar.png"])}
    from support_bot.core.llm import Media

    reader = MediaReader(Uploads(files), OcrReader())
    results = await asyncio.gather(*(reader.describe((Media(k, "image/png", None),)) for k in files))
    kinds = [r[0].kind for r in results]
    assert "unopened" not in kinds and "unread" not in kinds, kinds
    assert kinds.count("payment_receipt") == len(files)


# ---------------------------------------------------------------- the synthetic copies of the retest pictures

def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@ocr_ok
async def test_retest_pictures_with_the_real_ocr(tmp_path):
    pytest.importorskip("PIL")
    make = _load("make_retest_0212_screens")
    make.CASES.clear()
    make.main(tmp_path)
    run = _load("run_hard_screens")
    await run.main(tmp_path)
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    passed, total = (int(x) for x in re.search(r"Passed (\d+) of (\d+)", report).groups())
    assert passed == total, report


def test_seen_of_an_unread_file_is_not_a_receipt():
    s = Seen("x", "unread")
    assert s.opened and s.unread and not s.is_receipt_like and not s.is_receipt_for("deposit")

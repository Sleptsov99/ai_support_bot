"""Real screens of players from Suphelper (07.12): the OCR texts Tesseract gave on them and the rules fixed for them.

The texts below are the OCR output of the real files (personal numbers changed), so the rules are checked without
Tesseract. The files themselves are run with: python scripts/run_hard_screens.py <folder with cases.json>.
"""
from __future__ import annotations

import io

import pytest

from support_bot.privacy.media import _opens, _repair
from support_bot.privacy.ocr import _heading_amount, parse_ocr


@pytest.mark.parametrize("text", [
    # the code of the VF-Cash pop-up in the fourth order "9#*", the buttons lost by OCR
    "تم تحويل 1300 جنيه لرقم 01000000466\nمصاريف الخدمة 0 جنيه . اطلب 9#* و\n0:مزيد",
    "تم تحويل 200 جنيه لرقم 01100000461\nمصاريف الخدمة 1 جنيه . اطلب 9#* و اشحن\n0:مزيد\nSad dE}",
    # only the end of the pop-up is read
    "تم تحويل 300 جنيه لرقم 01000000276\n0:مزيد\nD О Е",
])
def test_the_vf_cash_ussd_popup_is_not_a_receipt(text: str):
    assert parse_ocr(text, [])["kind"] == "ussd_window"


def test_the_real_vf_cash_sms_with_the_messages_footer_is_a_receipt():
    text = ("VF-Cash © >\nتم تحويل 300\nجنيه لرقم\n01000006610\n5 جنيه رصيد\nفودافون\nالحال . 1\n"
            "لا يمكن قبول الردود. يُرجى\nالتواصل معه مباشرة. مزيد من")
    info = parse_ocr(text, ["Vodafone Cash"])
    assert info["kind"] == "payment_receipt"
    assert info["amount"] == "300 جنيه"
    assert info["method"] == "Vodafone Cash"


def test_a_list_of_sms_drafts_stays_a_draft_even_with_a_code_in_it():
    text = "مسودة تم تحويل المبلغ 300.00 ج.م من رقم الحساب\n32 غير مقروءة تم الإشتراك فى عرض #015* بنجاح"
    assert parse_ocr(text, [])["kind"] == "sms_draft"


@pytest.mark.parametrize("text", [
    "لها all ll 46 2 ©\nلقد وصلت إلى so السحب اليومى. حاول تقديم طلب سحب\nموافق",  # "حد" lost by OCR
    "> إيداعات الحساب Q\nلقد حدث las أثناء ارسال الطلب قم بإعادة المحاولة.\nموافق",  # "خطأ" lost by OCR
    "فشل التفويض ©\nسك هس",
    "> إيداعات الحساب\nخطأ\nحدث خطأ ما\nموافق",
])
def test_the_errors_of_the_site_as_ocr_gives_them(text: str):
    assert parse_ocr(text, [])["kind"] == "error_screen"


def test_the_deposit_form_in_the_browser_is_a_page_not_a_successful_receipt():
    text = ("18% № Gece @ 7:30\nقم بتحويل الأموال في غضون 10 دقيقة قبل إنشاء\nطلب باستخدام تفاصيل الدفع المقدمة أدناه.\n"
            "Vodafone 01000006610\nالمبلغ (الحد الأدنى 50.00\naout / EGP الأقصى 300.00\n(EGP 11 000.00\n"
            "300 400 500 000 1\nاكتب رقمك الذى ارسلت\nقم بتحميل السكرين شوت\nلعملية التحويل الناجحة:\nالتأكيد")
    info = parse_ocr(text, ["Vodafone Cash"])
    assert info["kind"] == "avabet_page"
    assert not info.get("status") and not info.get("amount")


def test_the_deposit_form_with_the_minimum_word_lost_has_no_amount_and_no_status():
    text = ("> إيداعات الحساب Q\nvodafone | cash\nقم بتحويل الأموال في غضون 10 دقيقة قبل إنشاء طلب\n"
            "المبلغ soul) الأدنى 50.00 EGP /\nsoul الأقصى 000.00 15 (EGP\nاكتب رقمك الذي ارسلت منه:\n"
            "التحويل الناجحة:")
    info = parse_ocr(text, ["Vodafone Cash"])
    assert info["kind"] == "avabet_page"
    assert not info.get("status") and not info.get("amount")


@pytest.mark.parametrize("text", [
    ("22:27\n< Retirer des fonds\nRETRAIT DU COMPTE\n631123389 6\nConfirmez les transactions via:\n"
     "PORTEFEUILLES ELECTRONIQUES\nPAIEMENTS MOBILES\n| 8\nMoney"),
    ("22:38\nDemandes de retrait\nConfirmez les transactions via:\nRECOMMANDÉS\n8 wave\nPAIEMENTS MOBILES\n"
     "CRYPTOMONNAIE\n4"),
])
def test_the_ci_withdrawal_page_with_logos_only_is_not_a_request(text: str):
    assert parse_ocr(text, ["Wave"])["kind"] == "avabet_page"


@pytest.mark.parametrize("text, amount", [
    ("Malipo yamekamilika\nkwenda INSTANT PAY\nKiast Tsh3$,000. Salto\nni Tsh 89,784.\nKumbukumbu no.2685223589\n06/09/26 20:55.",
     "35,000"),
    ("Yazmin\nS 150.000,00\n@ Transferencia enviada\nNúmero de transacción 2028594264", "150.000,00"),
    ("Paiement Chez Jocelyne\n(2 -5.000F\nStatut Effectué\nDate et heure 3 sept. 2026 7:32 PM", "5.000"),
    ("(OF Деньги Квитанция №200107442273\n19.10.2026 19:59:01\nИтоговая сумма\n1 330,00 с\nИсточник средств",
     "1 330,00"),
    ("تمت العملية بنجاح\n1,000 مجع\nالمبلغ الإجمالي المحول\nraulrady@instapay", "1,000"),
    ("تم\nتم تحويل £9 جنيه الي", "49"),
    ("تم\nتم تحويل 9ع جنيه الي", "49"),
])
def test_amounts_ocr_reads_with_wrong_signs(text: str, amount: str):
    assert amount in (parse_ocr(text, []).get("amount") or "")


def test_a_number_after_the_verb_without_a_currency_is_not_the_amount():
    assert not parse_ocr("تم\nتم تحويل 9& الي", [])["amount"]


def test_a_two_digit_dollar_amount_on_a_noisy_egp_photo_is_dropped():
    text = "رصيد حسابك فى فودافون\nتاريخ العملية 21:21 17-10-26\n/ 10 26 21 7 | $26\nرقم العملية 024826636181"
    assert not parse_ocr(text, [])["amount"]


def test_the_big_heading_amount_of_the_layout_pass():
    assert _heading_amount(["تمت العملية بنجاح", "+. @", "50", "mohamed@instapay"]) == "50"
    assert _heading_amount(["Paiement", "3", "Statut"]) is None  # one digit is noise


@pytest.mark.parametrize("text, part", [
    ("07 Sep 2026 10:35 PM", "2026 10:35"),
    ("5ер 2026 10:35 РМ 07", "Sep 2026 10:35 PM"),  # "Sep" / "PM" read with the Russian letters
    ("VF-Cash\nتم تحويل 200 جنيه لرقم 01100000175\nتاريخ العملية 57:02\n: 26-09-14", "02:57"),
])
def test_dates_as_ocr_gives_them(text: str, part: str):
    assert part in (parse_ocr("تم تحويل 50 جنيه لرقم 01000000001\n" + text, [])["datetime"] or "")


@pytest.mark.parametrize("text, status", [
    ("Оплачено 1 330,00 с\nКвитанция №200107442273", "successful"),
    ("$ 50.000,00\nTransferencia enviada\nNúmero de transacción 2028617736", "successful"),
    ("سحب الأموال\nطلبات السحب\nتاريخ تقديم الطلب (20:40) 14.10.2026\nالمبلغ EGP 15000.00\nالحالة: تحت المراجعة",
     "pending"),
])
def test_statuses(text: str, status: str):
    assert parse_ocr(text, [])["status"] == status


def test_aliases_of_etisalat_money_and_cliq():
    assert parse_ocr("e& money\nتم تحويل مبلغ 1000.00 ج.م الى رقم 01100000688 بنجاح.", [])["method"] == "Etisalat Cash"
    assert parse_ocr("et money\nتم تحويل مبلغ 200.00 ج.م الى رقم 01000002260 بنجاح.", [])["method"] == "Etisalat Cash"
    text = "بتحويل دفعة إلى حسابك عن طريق خدمة كليك.\nاسم المستفيد: NASER ALI\nالمبلغ: JOD 1.000"
    assert parse_ocr(text, [])["method"] == "CliQ"


def test_a_bank_statement_without_operations_is_a_document_not_an_id():
    text = ("Client's full name: X\nPassport: ID 0000000\nO!Bank OJSC\nCard Statement\nOpening balance 0,00\n"
            "No transactions over selected period")
    assert parse_ocr(text, [])["kind"] == "document"


def _jpeg(cut: int) -> bytes:
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (360, 800), "white")
    draw = ImageDraw.Draw(im)
    for y in range(0, 800, 20):
        draw.text((10, y), f"line {y} 1300 EGP", fill="black")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    data = buf.getvalue()
    return data[:-cut] if cut else data


async def test_a_jpeg_short_of_its_last_bytes_is_read_not_called_broken():
    data = _jpeg(40)
    assert not await _opens(data)
    fixed = await _repair(data)
    assert fixed and fixed.startswith(b"\x89PNG") and await _opens(fixed)


async def test_a_file_cut_in_the_middle_stays_broken():
    data = _jpeg(0)
    assert await _repair(data[: len(data) // 3]) is None
    assert await _repair(b"\xff\xd8\xff\xe0 not a picture") is None

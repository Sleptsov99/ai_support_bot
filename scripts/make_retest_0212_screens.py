"""Screenshots that imitate the retest 2.12 cases (photo reading): python scripts/make_retest_0212_screens.py OUT

Every picture is made up (TEST data, no real players), drawn after the screenshots of the retest document: the CI
withdrawal page with the list of methods (phone clock 22:27), the EG deposit form (min / max hint, amount buttons,
keyboard), the Orange Cash SMS with an advert under it, a VF-Cash SMS with a 0 fee, USSD windows over the home
screen and over the contacts, AvaBet errors (daily limit, the same method rule, a deposit that was not created),
the registration done screen and an MBank receipt. Expected readings: OUT/cases.json (same format as
make_hard_screens.py, so scripts/run_hard_screens.py OUT runs them).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_test_screens import (
    BLUE,
    DARK,
    GREEN,
    GREY,
    RED,
    L,
    W,
    font,
    is_ar,
    page,
)

CASES: list[dict] = []


def case(out: Path, name: str, im: Image.Image, expect: dict, note: str) -> None:
    CASES.append({"file": name, "expect": expect, "note": note})
    if name.endswith(".jpg"):
        im.convert("RGB").save(out / name, "JPEG", quality=80)
    else:
        im.save(out / name)


def status_bar(im: Image.Image, clock: str, dark: bool = False) -> None:
    d = ImageDraw.Draw(im)
    fill = "white" if dark else DARK
    d.text((24, 14), clock + "  ☺ ⊙ ✈ •", font=font(24, True), fill=fill)
    d.text((W - 24, 14), "4G 79%", font=font(22), fill=fill, anchor="ra")


def dialog(im: Image.Image, top: int, lines: list[tuple], buttons: str | None = None, input_line: bool = False,
           width: int = 560) -> Image.Image:
    """A white pop-up window over a dimmed screen."""
    im = Image.blend(im, Image.new("RGB", im.size, (40, 40, 40)), 0.45)
    d = ImageDraw.Draw(im)
    left = (W - width) // 2
    height = sum(int(s * 1.9) for _, s, _, _ in lines) + (90 if input_line else 0) + (90 if buttons else 30) + 40
    d.rectangle([left, top, left + width, top + height], fill="white")
    y = top + 30
    for text, size, color, bold in lines:
        f = font(size, bold)
        if is_ar(text):
            d.text((left + width - 25, y), text, font=f, fill=color, anchor="ra", direction="rtl", language="ar")
        else:
            d.text((left + 25, y), text, font=f, fill=color)
        y += int(size * 1.9)
    if input_line:
        y += 40
        d.line([left + 25, y, left + width - 25, y], fill=(0, 150, 140), width=3)
        y += 30
    if buttons:
        d.text((left + width // 2, y + 20), buttons, font=font(30, True), fill=BLUE, anchor="ma")
    return im


def home_screen(clock: str) -> Image.Image:
    im = Image.new("RGB", (W, 1400), (40, 50, 80))
    d = ImageDraw.Draw(im)
    status_bar(im, clock, dark=True)
    d.text((W // 2, 140), "الجمعة، ٤ ديسمبر", font=font(30), fill="white", anchor="ma", direction="rtl", language="ar")
    for i, name in enumerate(("Google", "Meet", "Play", "Tools")):
        x = 70 + i * 165
        d.rounded_rectangle([x, 1080, x + 100, 1180], 20, fill=(200, 200, 210))
        d.text((x + 50, 1195), name, font=font(22), fill="white", anchor="ma")
    return im


def contacts_screen(clock: str) -> Image.Image:
    return page([L("البحث في جهات الاتصال والأماكن", 28, GREY), L("الأخيرة", 26, GREY), L("أحمد", 32),
                 L("محمد", 32), L("مكالمة فائتة", 26, GREY), L(""), L("جهات الاتصال    الأخيرة    المفضلة", 26, GREY)],
                height=1400, status_bar=clock)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # п.1 CI: the withdrawal page with the methods, nothing on it is a request; the clock is 22:27
    im = page([L("Retirer des fonds", 34, DARK, True), L("RETRAIT DU COMPTE", 30, DARK, True),
               L("Types de systèmes de paiement", 26, GREY), L("Demandes de retrait", 26, GREEN),
               L("Confirmez les transactions via: SMS", 26), L(""), L("PORTEFEUILLES ÉLECTRONIQUES", 26, GREY),
               L("Wave", 30), L("PAIEMENTS MOBILES", 26, GREY), L("Orange            MTN", 30), L("Moov Money", 30)],
              height=1300, status_bar=None)
    status_bar(im, "22:27")
    case(out, "r01_ci_withdraw_methods.png", im, {"kind": "avabet_page", "datetime": None, "amount": None},
         "CI withdrawal page with the methods (Wave, Orange, MTN, Moov), phone clock 22:27: no request, no time")
    # п.1 EG: the deposit form: min 50 / max 15 000, amount buttons, the keyboard
    im = page([L("إيداعات الحساب", 32, DARK, True), L("Vodafone Cash", 30, RED, True),
               L("قم بتحويل الأموال في غضون 10 دقائق قبل إلغاء الطلب", 24, GREEN),
               L("الحد الأدنى: EGP 50.00", 26), L("الحد الأقصى: EGP 15 000.00", 26),
               L("1 000      500      400      300", 30), L("أدخل رقم المرسل", 26, GREY), L(""),
               L("1    2    3    -", 40), L("4    5    6    ␣", 40), L("7    8    9    ⌫", 40), L(",    0    .", 40)],
              height=1300, status_bar=None)
    status_bar(im, "2:40")
    case(out, "r02_eg_deposit_form.png", im, {"kind": "avabet_page", "amount": None, "status": None, "datetime": None},
         "EG deposit form: 50 / 15 000 are the min / max hints, 1000 500 400 300 are buttons, clock 2:40")
    # п.1: Orange Cash SMS of 1000 EGP with an advert "save 540 EGP" under it
    case(out, "r03_orange_cash_sms_ad.png",
         page([L("OrangeCash", 32, DARK, True), L(""), L("عملية تحويل أموال ناجحة بمبلغ 1000.00", 28),
               L("جنيه لرقم 01212345678 رسوم التحويل", 28), L("5.00 جنيه، رصيدك الحالي 8.99 جنيه، رقم", 28),
               L("المعاملة: 012345678912", 28), L(""), L("عرض مايفوتكش!", 28), L("وفر 540 جنيه على اشتراك Yango Play", 28),
               L("خصم 65% على اشتراك 6 شهور ب300 جنيه بدل 840 جنيه", 26), L("ادفع دلوقتي باورنج كاش", 28)],
              height=1300, status_bar="7:39"),
         {"kind": "payment_receipt", "amount": "1000", "method": "Orange Cash", "status": "successful"},
         "Orange Cash SMS of 1000 EGP; the currency is on the next line, an advert with 540 / 300 / 840 under it")
    # п.1: VF-Cash SMS of 1300 EGP with a 0 EGP fee
    case(out, "r04_vfcash_sms_1300.png",
         page([L("VF-Cash", 32, DARK, True), L(""), L("تم تحويل 1300 جنيه لرقم 01012345678", 28),
               L("مصاريف الخدمة 0 جنيه رقم العملية 004512367123", 28), L("رصيدك الحالي 25.50 جنيه", 28)],
              height=900, status_bar="5:02"),
         {"kind": "payment_receipt", "amount": "1300", "method": "Vodafone Cash"},
         "VF-Cash SMS of 1300 EGP; the fee line says 0 EGP")
    # п.3: USSD windows of VF-Cash ("*9#" shown right to left, buttons Send / Cancel, an input line)
    ussd = [L("تم تحويل 300 جنيه لرقم 01012345678", 26), L("مصاريف الخدمة 1.5 جنيه . اطلب *9# و", 26),
            L("0 لمزيد.", 26)]
    case(out, "r05_ussd_home_300.png", dialog(home_screen("1:12"), 420, ussd, "إرسال                إلغاء", True),
         {"kind": "ussd_window"}, "USSD window over the home screen: 300 EGP transferred, input line, Send / Cancel")
    ussd2 = [L("تم تحويل 1300 جنيه لرقم 01012345678", 26), L("مصاريف الخدمة 0 جنيه . اطلب *9# و", 26),
             L("0 لمزيد.", 26)]
    case(out, "r06_ussd_contacts_1300.png", dialog(contacts_screen("5:02"), 500, ussd2, "إرسال                إلغاء", True),
         {"kind": "ussd_window"}, "USSD window over the contacts: 1300 EGP, fee 0")
    case(out, "r07_ussd_no_buttons.png", dialog(home_screen("1:12"), 420, ussd, None, True),
         {"kind": "ussd_window"}, "USSD window cut above the buttons: only '*9#' and the input line")
    # п.4: AvaBet errors and pages
    back = page([L("أنواع أنظمة الدفع", 28, DARK, True), L("طلبات السحب", 28, GREEN), L(""), L(""), L(""), L(""),
                 L("Orange Cash            InstaPay", 28), L("Vodafone Cash", 28)], height=1100, status_bar="13:05")
    case(out, "r08_daily_limit_ar.png",
         dialog(back, 330, [L("خطأ", 30, DARK, True), L("لقد وصلت إلى حد السحب اليومي. حاول تقديم طلب", 24),
                            L("سحب جديد لاحقًا.", 24)], "موافق"),
         {"kind": "error_screen"}, "AvaBet error in Arabic: daily withdrawal limit reached")
    case(out, "r09_daily_limit_en.png",
         dialog(page([L("Withdraw funds", 34, DARK, True), L("Withdrawal requests", 28, GREEN), L(""), L(""),
                      L("Vodafone Cash", 28)], height=1000, status_bar="13:05"), 300,
                [L("You have reached the daily withdrawal", 26), L("limit. Please try again tomorrow.", 26)], "OK"),
         {"kind": "error_screen"}, "AvaBet error in English: daily withdrawal limit")
    rule = dialog(page([L(""), L(""), L(""), L(""), L(""), L(""), L(""), L(""),
                        L("USD Coin on Ethereum      Cosmos Atom", 24)], height=900, status_bar=None), 20,
                  [L("Withdrawals are only possible using the", 24), L("same details that were used to make a", 24),
                   L("deposit. If you deposit money via different", 24), L("payment methods, you should withdraw", 24),
                   L("money in proportion to the amount you have", 24), L("deposited via each payment method.", 24),
                   L("Use recommended payment methods:", 24)], "OK", width=640)
    case(out, "r10_same_method_rule_en.png", rule, {"kind": "error_screen"},
         "AvaBet rule (NG): withdrawals only with the same details as the deposit, the sentence goes over 2 lines")
    case(out, "r11_deposit_error_ar.png",
         dialog(page([L("إيداعات الحساب", 32, DARK, True), L("Vodafone Cash", 30, RED, True), L(""), L(""),
                      L("المبلغ", 26, GREY), L("500", 30)], height=1000, status_bar="2:40"), 320,
                [L("خطأ", 30, DARK, True), L("تعذر إنشاء طلب الإيداع. يرجى المحاولة", 24), L("مرة أخرى لاحقًا", 24)],
                "موافق"),
         {"kind": "error_screen", "status": "failed"}, "AvaBet error in Arabic: the deposit request was not created")
    case(out, "r12_deposit_error_en.png",
         dialog(page([L("Deposit", 34, DARK, True), L("Vodafone Cash", 30, RED, True), L("Amount", 26, GREY),
                      L("500", 30)], height=1000, status_bar="2:40"), 320,
                [L("Error", 30, RED, True), L("Failed to create a deposit request.", 24), L("Please contact support.", 24)],
                "OK"),
         {"kind": "error_screen", "status": "failed"}, "AvaBet error in English: deposit not created")
    case(out, "r13_registration_done.png",
         page([L("AvaBet", 40, BLUE, True), L("Registration completed successfully!", 30, GREEN, True),
               L("Your account number: 123456789", 28), L("Password: ********", 28),
               L("Save your login details", 26, GREY), L("Make a deposit", 30, BLUE, True)], height=1000),
         {"kind": "avabet_page", "amount": None}, "the registration done screen of AvaBet (account number on it)")
    # п.2 / п.6: the MBank receipt (KG): "Итого 500,00 с", date and time on the receipt
    case(out, "r14_mbank_receipt.jpg",
         page([L("mbank", 44, GREEN, True), L(""), L("Услуга                       Элсом", 26),
               L("Реквизит                  0555123456", 26), L("Получатель           AVABET", 26),
               L("Дата и время      02.12.2026 19:58", 26), L(""), L("Итого                   500,00 с", 32, DARK, True),
               L("Квитанция № 77120055", 22, GREY), L("Благодарим за использование", 22, GREY)],
              height=1200, status_bar="19:58"),
         {"kind": "payment_receipt", "amount": "500", "method": "MBank", "datetime": "02.12.2026 19:58"},
         "MBank receipt: the total is '500,00 с' (som), date and time on the receipt")
    # п.6: Vodafone Cash receipt where the wallet name is only white text on the red header
    im = Image.new("RGB", (W, 520), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 72], fill=(230, 0, 0))
    d.text((24, 16), "Vodafone Cash", font=font(34), fill="white")
    y = 100
    for text, color, size in (("Transfer successful", GREEN, 28), ("Amount: 450.00 EGP", DARK, 24),
                              ("Date: 28/11/2026  17:05", DARK, 24), ("From: 01112223334", DARK, 24),
                              ("To: 01009998887", DARK, 24), ("Transaction ID: VC82736451", DARK, 24)):
        d.text((24, y), text, font=font(size), fill=color)
        y += int(size * 1.9)
    case(out, "r15_vodafone_red_header.png", im,
         {"kind": "payment_receipt", "amount": "450", "method": "Vodafone Cash", "datetime": "28/11/2026"},
         "Vodafone Cash receipt: the wallet name is only white text on the red header")
    # п.6: Mercado Pago receipt (AR): the date is written with words in Spanish
    case(out, "r16_mercado_pago_es.png",
         page([L("Mercado Pago", 36, BLUE, True), L("Comprobante de transferencia", 30, DARK, True),
               L("$ 5.000", 40, DARK, True), L("2 de diciembre de 2026, 19:40 hs", 26), L("Para: AVABET", 26),
               L("Número de operación 88123456789", 24, GREY)]),
         {"kind": "payment_receipt", "amount": "5.000", "method": "Mercado Pago", "datetime": "2 de diciembre de 2026"},
         "Mercado Pago receipt with a Spanish date ('2 de diciembre de 2026, 19:40 hs')")
    (out / "cases.json").write_text(json.dumps(CASES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(CASES)} cases -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/retest_0212"))

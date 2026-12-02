"""Synthetic screenshots for the tests of the retest 30.11 (photo detection): python scripts/make_test_screens.py OUT

Every picture is made up (TEST data, no real players). They imitate the cases of the retest: an AvaBet page with
the list of withdrawal methods, a deposit form with the min / max hint, a USSD window, an SMS draft, an AvaBet
deposit page with "Pending", AvaBet errors, real wallet SMS (VF-Cash, Tigo Pesa photographed by another phone,
Orange Cash to an agent), a receipt with the phone clock in the status bar, a HEIC receipt and a broken file.
Needs Pillow (with raqm for Arabic) and pillow-heif; fonts: DejaVu Sans.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
DARK, GREY, RED, BLUE, GREEN = (25, 25, 25), (110, 110, 110), (200, 20, 30), (20, 60, 160), (20, 140, 60)
W = 720


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(BOLD if bold else FONT, size)


def is_ar(s: str) -> bool:
    return any("؀" <= ch <= "ۿ" for ch in s)


def page(lines: list[tuple], height: int = 1180, status_bar: str | None = "09:41", bg="white") -> Image.Image:
    """lines: (text, size, color, bold) top to bottom; Arabic lines are right-aligned."""
    im = Image.new("RGB", (W, height), bg)
    d = ImageDraw.Draw(im)
    y = 20
    if status_bar:
        d.text((30, y), status_bar, font=font(26, True), fill=DARK)
        d.text((W - 30, y), "4G 87%", font=font(24), fill=DARK, anchor="ra")
        y += 70
    for text, size, color, bold in lines:
        if not text:
            y += size
            continue
        f = font(size, bold)
        if is_ar(text):
            d.text((W - 40, y), text, font=f, fill=color, anchor="ra", direction="rtl", language="ar")
        else:
            d.text((40, y), text, font=f, fill=color)
        y += int(size * 1.9)
    return im


def L(text: str, size: int = 32, color=DARK, bold: bool = False) -> tuple:
    return (text, size, color, bold)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    # п.1: the AvaBet page of withdrawal methods (CI), no request on it
    page([L("AvaBet", 44, BLUE, True), L("Withdraw funds", 38, DARK, True), L("Choose a withdrawal method", 30, GREY),
          L(""), L("Wave", 34), L("Orange Money", 34), L("MTN Mobile Money", 34), L("Moov Money", 34), L("Crypto", 34)
          ]).save(out / "06_avabet_methods_ci.png")
    # п.1: the AvaBet deposit form (EG): amount field, amount buttons, min / max hint
    page([L("AvaBet", 44, BLUE, True), L("Deposit", 38, DARK, True), L("Vodafone Cash", 34), L(""),
          L("Amount", 30, GREY), L("100      500      1000      5000", 32),
          L("Minimum 50.00 EGP, maximum 15 000.00 EGP", 28, GREY), L(""), L("Deposit", 36, BLUE, True)
          ]).save(out / "07_avabet_deposit_form_eg.png")
    # п.2: a USSD window of Vodafone Cash
    page([L("USSD code running...", 28, GREY), L(""), L("Vodafone Cash", 34, RED, True),
          L("تحويل 300 جنيه الى 01012345678", 32), L("ادخل الرقم السري للتأكيد", 32), L(""),
          L("CANCEL                    SEND", 32, BLUE, True)], height=900, bg=(235, 235, 235)
         ).save(out / "08_ussd_vodafone.png")
    # п.2: an SMS draft the player typed himself
    page([L("الرسائل", 40, DARK, True), L(""), L("Vodafone", 32, DARK, True),
          L("تم تحويل المبلغ 300.00 جنيه بنجاح", 30), L("مسودة", 28, RED), L(""),
          L("WE", 32, DARK, True), L("باقتك هتتجدد بكرة", 30, GREY)], height=900).save(out / "09_sms_draft_ar.png")
    # п.2: the AvaBet deposit page with "Pending" (not a wallet receipt)
    page([L("AvaBet", 44, BLUE, True), L("Deposit request", 38, DARK, True), L("Method: Vodafone Cash", 32),
          L("Amount: 500 EGP", 32), L("Number for transfer: 01098765432", 32), L("Status: Pending", 32, GREY),
          L("Send the amount to this number and wait", 26, GREY)]).save(out / "10_avabet_deposit_pending.png")
    # п.3: AvaBet errors
    page([L("AvaBet", 44, BLUE, True), L("Withdraw funds", 38, DARK, True), L(""),
          L("Withdrawal limit exceeded for this", 32, RED), L("payment method", 32, RED), L(""),
          L("OK", 34, BLUE, True)], height=800).save(out / "11_avabet_error_limit.png")
    page([L("AvaBet", 44, BLUE, True), L("Withdraw funds", 38, DARK, True), L(""),
          L("Withdrawal is possible only with the same", 30, DARK), L("method that was used for the deposit", 30, DARK),
          L(""), L("OK", 34, BLUE, True)], height=800).save(out / "12_avabet_same_method_rule.png")
    page([L("AvaBet", 44, BLUE, True), L("My withdrawal requests", 36, DARK, True), L(""),
          L("Vodafone Cash   2000 EGP   Approved", 30), L("Vodafone Cash   1500 EGP   Approved", 30)],
         height=800).save(out / "13_avabet_withdrawals_approved.png")
    # п.4: a real SMS of VF-Cash (outgoing transfer) and a photo of a Tigo Pesa SMS taken by another phone
    page([L("VF-Cash", 36, DARK, True), L(""), L("تم تحويل 300 جنيه لرقم 01012345678", 32),
          L("رقم العملية 004512367891", 30), L("رصيدك الحالي 120.50 جنيه", 30)], height=800
         ).save(out / "14_vfcash_sms_ar.png")
    sms = page([L("TIGOPESA", 36, DARK, True), L(""), L("Umetuma TSh 5,000 kwa", 32), L("HALOTEL WAKALA 255712345678", 32),
                L("08/09/2026 21:27", 32), L("Kumbukumbu no. 7HX12345", 32), L("Salio jipya TSh 12,300", 32)],
               height=900, status_bar=None, bg=(245, 245, 240))
    rnd = random.Random(7)
    photo = Image.new("RGB", (W + 160, 1060), (70, 70, 75))  # the phone photographed on a table
    photo.paste(sms.rotate(2.5, expand=False, fillcolor=(70, 70, 75)), (80, 80))
    px = photo.load()
    for _ in range(25000):  # sensor noise
        x, y = rnd.randrange(photo.width), rnd.randrange(photo.height)
        v = rnd.randrange(-40, 40)
        r, g, b = px[x, y]
        px[x, y] = (max(0, min(255, r + v)), max(0, min(255, g + v)), max(0, min(255, b + v)))
    photo.filter(ImageFilter.GaussianBlur(1.1)).save(out / "15_tigopesa_sms_photo.jpg", quality=70)
    # п.7: the receipt time is 9:27 PM 8 September, the phone clock says 22:00
    page([L("Vodafone Cash", 40, RED, True), L("Transfer successful", 34, GREEN, True), L("Amount: 750 EGP", 32),
          L("Date: 8 September 2026, 9:27 PM", 32), L("Reference: TST-0000-5521", 32)],
         status_bar="22:00").save(out / "16_receipt_status_bar_clock.png")
    # п.8: Orange Cash SMS, a transfer to an agent (a deposit)
    page([L("Orange Cash", 36, DARK, True), L(""), L("تم تحويل 1000 جنيه بنجاح الى رقم 01276543210", 30),
          L("رقم العملية 778812340011", 30)], height=700).save(out / "17_orange_cash_sms_agent.png")
    # п.5: HEIC receipt (the same as 01)
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        src = Path(__file__).resolve().parents[1] / "tests" / "receipts" / "01_vodafone_success_en.png"
        Image.open(src).convert("RGB").save(out / "18_vodafone_success.heic", format="HEIF", quality=90)
    except ImportError:
        print("pillow-heif is not installed: no HEIC sample")
    # п.10: a broken file (a JPEG cut after the header)
    (out / "19_broken.jpg").write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00" + bytes(range(256)) * 4)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/receipts"))

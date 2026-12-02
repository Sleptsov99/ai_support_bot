"""Hard synthetic screenshots for a stress run of the attachment reader: python scripts/make_hard_screens.py OUT

Every picture is made up (TEST data). Each case has the expected reading in OUT/cases.json: kind, and optionally
amount / method / datetime / status / direction that must be found. Run them with scripts/run_hard_screens.py.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_test_screens import BLUE, DARK, GREEN, GREY, RED, W, L, page  # noqa: E402

CASES: list[dict] = []


def case(name: str, im: Image.Image | None, expect: dict, note: str, fmt: str = "PNG", data: bytes | None = None):
    CASES.append({"file": name, "expect": expect, "note": note})
    if data is not None:
        (OUT / name).write_bytes(data)
    elif fmt == "JPEG":
        im.convert("RGB").save(OUT / name, "JPEG", quality=60)
    else:
        im.save(OUT / name, fmt)


def dark(lines, **kw) -> Image.Image:
    from PIL import ImageOps

    return ImageOps.invert(page(lines, **kw).convert("RGB"))  # black background, light text


def photographed(im: Image.Image, angle: float, seed: int, blur: float = 1.2, glare: bool = False,
                 noise: int = 25000) -> Image.Image:
    rnd = random.Random(seed)
    bg = Image.new("RGB", (im.width + 200, im.height + 200), (60, 58, 62))
    bg.paste(im, (100, 100))
    bg = bg.rotate(angle, expand=False, fillcolor=(60, 58, 62))
    w, h = bg.size  # a bit of perspective: the top is narrower
    bg = bg.transform((w, h), Image.QUAD, (40, 0, 0, h, w, h, w - 40, 0), Image.BICUBIC)
    px = bg.load()
    for _ in range(noise):
        x, y = rnd.randrange(w), rnd.randrange(h)
        v = rnd.randrange(-45, 45)
        r, g, b = px[x, y]
        px[x, y] = (max(0, min(255, r + v)), max(0, min(255, g + v)), max(0, min(255, b + v)))
    if glare:
        layer = Image.new("L", bg.size, 0)
        ImageDraw.Draw(layer).ellipse([w * 0.45, h * 0.25, w * 0.95, h * 0.55], fill=150)
        bg = Image.composite(Image.new("RGB", bg.size, "white"), bg, layer.filter(ImageFilter.GaussianBlur(60)))
    return bg.filter(ImageFilter.GaussianBlur(blur))


VF_RECEIPT = [L("Vodafone Cash", 40, RED, True), L("Transfer successful", 34, GREEN, True), L("Amount: 1500 EGP", 32),
              L("To: 01098765432", 32), L("Date: 28/11/2026 19:05", 32), L("Reference: TST-0000-7781", 32)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = page(VF_RECEIPT)

    # ---------------------------------------------------------------- quality of the picture
    case("h01_dark_mode_receipt.png", dark(VF_RECEIPT), {"kind": "payment_receipt", "amount": "1500"},
         "receipt in dark mode (light text on black)")
    small = base.resize((240, 393), Image.LANCZOS)
    case("h02_tiny_screenshot.jpg", small, {"kind": "payment_receipt", "amount": "1500"},
         "the receipt shrunk to 240 px wide, JPEG q60", "JPEG")
    case("h03_photo_tilted_glare.jpg", photographed(base, 7, 1, glare=True), {"kind": "payment_receipt", "amount": "1500"},
         "photo of the screen: tilt 7°, perspective, glare, noise", "JPEG")
    case("h04_rotated_90.png", base.rotate(90, expand=True), {"kind": "payment_receipt", "amount": "1500"},
         "screenshot rotated 90° (sent sideways)")
    case("h05_heavy_blur.jpg", base.filter(ImageFilter.GaussianBlur(5)), {"kind": "not_receipt_or_unreadable"},
         "strongly blurred: nothing can be read, the bot must ask to describe in words", "JPEG")
    tall = Image.new("RGB", (W, 3200), "white")
    tall.paste(page([L("Vodafone Cash", 40, RED, True), L("Offers for you", 32, GREY)] + [L("")] * 6), (0, 0))
    tall.paste(page(VF_RECEIPT[1:], status_bar=None), (0, 2000))
    case("h06_long_scroll.png", tall, {"kind": "payment_receipt", "amount": "1500"},
         "very long screenshot (720x3200), the receipt is at the bottom")
    case("h07_webp.webp", base, {"kind": "payment_receipt", "amount": "1500"}, "WebP format", "WEBP")
    case("h08_gif.gif", base.convert("P"), {"kind": "payment_receipt", "amount": "1500"}, "GIF format", "GIF")

    # ---------------------------------------------------------------- languages and formats of receipts
    case("h09_arabic_indic_digits.png", page([L("فودافون كاش", 40, RED, True), L("تم التحويل بنجاح", 34, GREEN, True),
                                              L("المبلغ: ١٠٠٠ جنيه", 32), L("التاريخ: ٢٨/١١/٢٠٢٦ ١٩:٠٥", 32),
                                              L("رقم العملية: ٤٤١٧٢٢٣٣", 32)]),
         {"kind": "payment_receipt", "amount": "1000", "method": "Vodafone Cash"}, "Arabic receipt with Arabic-Indic digits")
    case("h10_orange_money_fr_sms.png", page([L("OrangeMoney", 34, DARK, True), L(""),
                                              L("Vous avez envoyé 5000 FCFA au", 30), L("0712345678.", 30),
                                              L("ID: CI2511.1234.A12345", 30), L("Nouveau solde: 1200 FCFA", 30)]),
         {"kind": "payment_receipt", "amount": "5000", "direction": "outgoing"}, "Orange Money SMS in French (CI)")
    case("h11_mpesa_sw_sms.png", page([L("M-PESA", 34, DARK, True), L(""), L("QK12ABC345 Imethibitishwa.", 30),
                                       L("Tsh10,000.00 imetumwa kwa", 30), L("AVABET WAKALA 255754000111", 30),
                                       L("tarehe 28/11/26 saa 7:05 PM.", 30), L("Salio lako ni Tsh2,300.00.", 30)]),
         {"kind": "payment_receipt", "amount": "10,000", "method": "M-Pesa (Vodacom)"}, "M-Pesa SMS in Swahili (TZ)")
    case("h12_withdrawal_arrived_sms.png", page([L("VF-Cash", 34, DARK, True), L(""),
                                                 L("You have received 2000.00 EGP", 30), L("from AVABET. Txn ID 99812233", 30),
                                                 L("Your balance is 2150.00 EGP", 30)]),
         {"kind": "payment_receipt", "amount": "2000", "direction": "incoming"}, "SMS: a withdrawal arrived (incoming)")
    case("h13_crypto_tx.png", page([L("Trust Wallet", 36, BLUE, True), L("Transfer", 34, DARK, True),
                                    L("-250 USDT (TRC20)", 34, RED, True), L("Status: Confirmed", 30, GREEN),
                                    L("To: TXb9...k3Fq", 30), L("TxID: 7f3a9c...e21b", 30), L("Date: 28 Nov 2026, 18:44", 30)]),
         {"kind": "payment_receipt", "amount": "250", "method": "Crypto"}, "crypto transfer in a wallet app")
    case("h14_instapay.png", page([L("InstaPay", 40, (90, 30, 140), True), L("Transaction Successful", 32, GREEN, True),
                                   L("EGP 3,000.00", 36, DARK, True), L("Reference: IPA-2611-55120", 30),
                                   L("28 Nov 2026 11:20 AM", 30)]),
         {"kind": "payment_receipt", "amount": "3,000", "method": "InstaPay"}, "InstaPay receipt, currency before amount")
    case("h15_two_times.png", page([L("Etisalat Cash", 38, GREEN, True), L("Amount: 800 EGP", 32),
                                    L("Created: 28/11/2026 14:02", 30), L("Completed: 28/11/2026 14:05", 30),
                                    L("Status: Successful", 30), L("Ref: EC-77120", 30)]),
         {"kind": "payment_receipt", "amount": "800", "datetime": "28/11/2026 14:02"}, "two times on the receipt")
    case("h16_date_without_time_pm_bar.png", page([L("Orange Cash", 38, (240, 110, 0), True),
                                                   L("Transfer done", 32, GREEN), L("Amount: 600 EGP", 32),
                                                   L("Date: 27/11/2026", 32), L("Ref: OC-551299", 32)], status_bar="9:41 PM"),
         {"kind": "payment_receipt", "amount": "600", "datetime": "27/11/2026"},
         "receipt with a date only, phone clock 9:41 PM in the status bar")
    case("h17_bank_history.png", page([L("Banque Atlantique", 34, BLUE, True), L("Historique", 32, DARK, True),
                                       L("28/11 Transfert vers AVABET -10 000 FCFA", 26),
                                       L("27/11 Salaire +150 000 FCFA", 26), L("26/11 Retrait DAB -20 000 FCFA", 26)]),
         {"kind": "payment_receipt"}, "bank history with several operations (which one?)")
    case("h18_cropped_receipt.png", base.crop((0, 230, 720, 420)), {"kind": "payment_receipt", "amount": "1500"},
         "receipt cropped: only 'Transfer successful' and the amount")

    # ---------------------------------------------------------------- look like a receipt but are not
    case("h19_ussd_english.png", page([L("Enter PIN to confirm transfer", 30), L("of 300 EGP to 01012345678", 30),
                                       L(""), L("Cancel            Send", 32, BLUE, True)], height=700, bg=(235, 235, 235)),
         {"kind": "ussd_window"}, "USSD confirmation in English")
    case("h20_ussd_menu.png", page([L("Vodafone Cash", 34, RED, True), L("1- تحويل أموال", 30), L("2- دفع فواتير", 30),
                                    L("3- شحن رصيد", 30), L("4- استعلام عن الرصيد", 30), L(""),
                                    L("إلغاء          إرسال", 32, BLUE, True)], height=900, bg=(235, 235, 235)),
         {"kind": "ussd_window"}, "USSD menu with Arabic buttons")
    case("h21_sent_bubble.png", page([L("Messages", 36, DARK, True), L("To: 9090", 28, GREY), L(""),
                                      L("تم تحويل 500 جنيه بنجاح", 30, BLUE), L("Delivered", 24, GREY)], height=800),
         {"kind": "not_receipt"}, "an OUTGOING SMS typed by the player (no 'draft' mark, 'Delivered')")
    case("h22_whatsapp_chat.png", page([L("WhatsApp", 34, GREEN, True), L("Ahmed agent", 30, DARK, True),
                                        L("I sent you 1000 EGP on Vodafone", 28), L("Cash, check please", 28),
                                        L("ok wait 10 min", 28, GREY), L("19:22", 22, GREY)], height=900),
         {"kind": "not_receipt"}, "chat with an agent where the player says he sent money")
    case("h23_meme_money.png", page([L("WHEN THE DEPOSIT", 44, DARK, True), L("FINALLY ARRIVES", 44, DARK, True),
                                     L("$1000", 60, GREEN, True)], status_bar=None),
         {"kind": "not_receipt"}, "a meme with an amount on it")
    case("h24_avabet_ar_methods.png", page([L("AvaBet", 44, BLUE, True), L("سحب الأموال", 36, DARK, True),
                                            L("اختر طريقة السحب", 30, GREY), L("Vodafone Cash", 32), L("Orange Cash", 32),
                                            L("Etisalat Cash", 32), L("InstaPay", 32)]),
         {"kind": "avabet_page"}, "AvaBet methods page in Arabic")
    case("h25_avabet_fr_form.png", page([L("Dépôt", 38, DARK, True), L("Wave", 32), L("Montant", 30, GREY),
                                         L("Montant minimum 500 FCFA", 28, GREY), L("Montant maximum 1 000 000 FCFA", 28, GREY),
                                         L("Déposer", 34, BLUE, True)]),
         {"kind": "avabet_page", "amount": None}, "AvaBet deposit form in French without the logo text")
    case("h26_withdrawal_pending_no_logo.png", page([L("History", 36, DARK, True), L("Withdrawal", 32),
                                                     L("2000 EGP", 32), L("Pending", 30, GREY), L("28.11.2026 10:15", 28)]),
         {"kind": "withdrawal_request"}, "a withdrawal request in the history without the AvaBet logo text")
    case("h27_wallet_error_amount.png", page([L("Vodafone Cash", 40, RED, True), L("Transaction failed", 34, RED, True),
                                              L("Insufficient balance", 30), L("Amount: 1000 EGP", 30)]),
         {"kind": "payment_receipt", "status": "failed"}, "a failed operation in the wallet with the amount")
    case("h28_avabet_error_ar.png", page([L("AvaBet", 44, BLUE, True), L("فشل التفويض", 34, RED, True),
                                          L("حاول مرة أخرى لاحقا", 30)]),
         {"kind": "error_screen"}, "AvaBet error in Arabic")
    card = page([L("VISA", 44, BLUE, True), L("4111 1111 1111 1111", 40), L("VALID THRU 12/28", 28), L("IVAN PETROV", 32)],
                status_bar=None, height=500)
    case("h29_bank_card_photo.jpg", photographed(card, -4, 3), {"kind": "bank_card"}, "a photo of a bank card", "JPEG")
    case("h30_empty_pdf_scan.pdf", None, {"kind": "not_receipt_or_unreadable"}, "a PDF scan of an empty page",
         data=_pdf_of(Image.new("RGB", (600, 800), "white")))
    case("h31_pdf_rotated_scan.pdf", None, {"kind": "payment_receipt", "amount": "1500"},
         "a scanned PDF of the receipt, rotated 90°", data=_pdf_of(base.rotate(90, expand=True)))
    case("h32_truncated_png.png", None, {"kind": "unopened"}, "PNG cut in the middle of the download",
         data=_png_bytes(base)[:3000])
    holdout(base)
    (OUT / "cases.json").write_text(json.dumps(CASES, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(CASES)} cases -> {OUT}")


def holdout(base: Image.Image) -> None:
    """Made AFTER the rules were tuned on h01-h32: an honest check of how they generalise (holdout=true)."""
    def hc(name, im, expect, note, fmt="PNG", data=None):
        case(name, im, expect, "[holdout] " + note, fmt, data)
        CASES[-1]["holdout"] = True

    hc("h33_dark_arabic_receipt.png", dark([L("اتصالات كاش", 40, GREEN, True), L("تمت العملية بنجاح", 34, GREEN, True),
                                            L("المبلغ: 750 جنيه", 32), L("رقم العملية: 55120987", 32)]),
       {"kind": "payment_receipt", "amount": "750", "method": "Etisalat Cash"}, "dark-mode Arabic Etisalat Cash receipt")
    hc("h34_photo_rotated_270.jpg", photographed(base.rotate(-90, expand=True), 3, 5), {"kind": "payment_receipt",
       "amount": "1500"}, "photo of a sideways screen (rotated the other way), noise", "JPEG")
    hc("h35_telegram_ar.png", page([L("Telegram", 34, BLUE, True), L("وكيل الدفع", 30, DARK, True), L("آخر ظهور منذ قليل", 24, GREY),
                                    L("حولتلك 2000 جنيه فودافون كاش", 28), L("تمام هشوف", 28, GREY)], height=900),
       {"kind": "not_receipt"}, "Telegram chat in Arabic: the player says he transferred 2000")
    hc("h36_airtel_sms_en.png", page([L("AirtelMoney", 34, RED, True), L(""), L("You have sent ZMW 350.00 to", 30),
                                      L("260971234567 AVABET AGENT.", 30), L("Txn ID: PP251128.1405.C12345.", 30),
                                      L("Bal: ZMW 40.00", 30)]),
       {"kind": "payment_receipt", "amount": "350", "direction": "outgoing"}, "Airtel Money SMS (ZM), currency before amount")
    hc("h37_momo_gh.png", page([L("MobileMoney", 34, (255, 190, 0), True), L(""), L("Payment made for GHS 120.00 to", 30),
                                L("AVABET. Transaction ID: 41235567890.", 30), L("Your new balance: GHS 15.20.", 30),
                                L("28/11/2026 20:14", 30)]),
       {"kind": "payment_receipt", "amount": "120", "datetime": "28/11/2026 20:14"}, "MTN MoMo SMS (GH)")
    hc("h38_sent_sms_ar_delivered.png", page([L("الرسائل", 36, DARK, True), L("إلى: 7001", 26, GREY), L(""),
                                              L("تم تحويل 700 جنيه لحساب AvaBet", 30, BLUE), L("تم التسليم", 24, GREY)], height=800),
       {"kind": "not_receipt"}, "outgoing SMS of the player, Arabic 'delivered'")
    hc("h39_avabet_fr_methods.png", page([L("AvaBet", 44, BLUE, True), L("Retrait", 36, DARK, True),
                                          L("Choisissez une méthode de retrait", 28, GREY), L("Wave", 32), L("Orange Money", 32),
                                          L("MTN", 32), L("Moov Money", 32)]),
       {"kind": "avabet_page"}, "AvaBet withdrawal methods in French")
    hc("h40_avabet_error_ru.png", page([L("AvaBet", 44, BLUE, True), L("Вывод средств", 34, DARK, True),
                                        L("Превышен дневной лимит вывода", 30, RED), L("OK", 32, BLUE, True)]),
       {"kind": "error_screen"}, "AvaBet error in Russian (daily limit)")
    hc("h41_tiny_dark_photo.jpg", photographed(dark(VF_RECEIPT).resize((360, 590)), -5, 9, blur=0.8),
       {"kind": "payment_receipt", "amount": "1500"}, "small dark-mode receipt photographed at an angle", "JPEG")
    hc("h42_selfie_like.jpg", photographed(Image.new("RGB", (W, 1000), (200, 160, 130)), 0, 11, blur=3),
       {"kind": "not_receipt_or_unreadable"}, "a photo without any text")


def _pdf_of(im: Image.Image) -> bytes:
    import io

    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PDF")
    return buf.getvalue()


def _png_bytes(im: Image.Image) -> bytes:
    import io

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/hard_screens")
    main()

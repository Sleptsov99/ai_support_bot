"""Retest 30.11: screenshots and files (11 points). The pictures in tests/receipts/06..19 are synthetic
(scripts/make_test_screens.py) and imitate the cases of the retest; tests that run Tesseract on them are skipped
where it is not installed, the rules themselves are tested on OCR text."""
from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path

import pytest

from support_bot.core.engine import (
    ERROR_SCREEN_FACT,
    NOT_RECEIPT_FACT,
    UNOPENED_FACT,
    Engine,
)
from support_bot.core.guard import check_reply
from support_bot.core.llm import Analysis, Composed, Task
from support_bot.core.state import Dialogue
from support_bot.core.timeparse import when_from_receipt
from support_bot.privacy import MediaReader, OcrReader
from support_bot.privacy.local_model import describe_image
from support_bot.privacy.media import Seen
from support_bot.privacy.ocr import parse_ocr

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat

RECEIPTS = Path(__file__).parent / "receipts"
ocr_ok = pytest.mark.skipif(not OcrReader.available(), reason="tesseract is not installed")
CAIRO = dt.timezone(dt.timedelta(hours=2))
NOW = dt.datetime(2026, 9, 9, 12, 0, tzinfo=CAIRO)  # the receipt of 16_... is 8 Sep 21:27: ~14.5 h ago

# What Tesseract reads on the synthetic screens (the status bar of the phone is the first line)
METHODS_PAGE = ("09:41 4G 87%\nAvaBet\nWithdraw funds\nChoose a withdrawal method\nWave\nOrange Money\n"
                "MTN Mobile Money\nMoov Money\nCrypto")
DEPOSIT_FORM = ("09:41 4G 87%\nAvaBet\nDeposit\nVodafone Cash\nAmount\n100 500 1000 5000\n"
                "Minimum 50.00 EGP, maximum 15 000.00 EGP\nDeposit")
USSD = ("09:41 4G 87%\nUSSD code running...\nVodafone Cash\n01012345678 ‏تحويل 300 جنيه الى‎\n"
        "‏ادخل الرقم السري للتأكيد‎\nCANCEL SEND")
DRAFT = "87% 46 09:41\nالرسائل\nVodafone\nتم تحويل المبلغ 300.00 جنيه بنجاح\nمسودة\nWE"
AVABET_PENDING = ("09:41 4G 87%\nAvaBet\nDeposit request\nMethod: Vodafone Cash\nAmount: 500 EGP\n"
                  "Number for transfer: 01098765432\nStatus: Pending\nSend the amount to this number and wait")
LIMIT_ERROR = "09:41 4G 87%\nAvaBet\nWithdraw funds\nWithdrawal limit exceeded for this\npayment method\nOK"
SAME_METHOD = ("AvaBet\nWithdraw funds\nWithdrawal is possible only with the same\n"
               "method that was used for the deposit\nOK")
AUTH_FAILED = "AvaBet\nسحب\nفشل التفويض\nOK"
VF_SMS = "09:41 4G 87%\nVF-Cash\nتم تحويل 300 جنيه لرقم 01012345678\nرقم العملية 004512367891"
TIGO_SMS = ("TIGOPESA\nUmetuma TSh 5,000 kwa\nHALOTEL WAKALA 255712345678\n08/09/2026 21:27\n"
            "Kumbukumbu no. 7HX12345\nSalio jipya TSh 12,300")
STATUS_BAR = ("22:00 4G 87%\nVodafone Cash\nTransfer successful\nAmount: 750 EGP\n"
              "Date: 8 September 2026, 9:27 PM\nReference: TST-0000-5521")
ORANGE_AGENT = "Orange Cash\nتم تحويل 1000 جنيه بنجاح الى رقم 01276543210\nرقم العملية 778812340011"


def photo(mid: str, mime: str = "image/png", name: str | None = None) -> list[dict]:
    m = {"$type": "MediaPhoto", "id": mid, "mimeType": mime, "size": 10}
    if name:
        m["attributes"] = [{"$type": "DocumentAttributeFileName", "name": name}]
    return [m]


class TextScreens:
    """A local reader stub: every 'picture' id is an OCR text from above, read by the real rules."""

    def __init__(self, texts: dict[str, str]):
        self.texts = texts
        self.current: str | None = None

    async def read_image(self, data, mime):
        text = self.texts.get(data.decode(errors="ignore"))
        if text is None:
            return None  # the reader could not decode it
        info = parse_ocr(text)
        info["_text"], info["_source"] = text, "ocr"
        return info


class Uploads:
    def __init__(self, files: dict[str, bytes]):
        self.files = files

    async def get_media_bytes(self, media_id):
        return self.files[media_id]


def wire(h: Harness, **texts: str) -> None:
    """Media ids -> OCR texts: the bytes of the 'picture' are its id (a PNG signature in front)."""
    files = {k: b"\x89PNG\r\n\x1a\n" + k.encode() for k in texts}
    reader = TextScreens({(b"\x89PNG\r\n\x1a\n" + k.encode()).decode(errors="ignore"): v for k, v in texts.items()})
    h.engine.media_reader = MediaReader(Uploads(files), reader)


def record(h: Harness) -> list:
    calls = []
    compose = h.engine.llm.compose

    async def spy(req):
        calls.append(req)
        return await compose(req)

    h.engine.llm.compose = spy
    return calls


def buttons(h: Harness) -> list[str]:
    last = [p for p in h.consultant.for_chat("chat1") if p["$type"] in ("BotMessage", "BotReplyMessage")][-1]
    m = last.get("replyMarkup") or {}
    return [b["id"] for b in m.get("buttons", []) + m.get("rows", [])]


def l1_note(h: Harness) -> str:
    return next(p["text"] for p in h.consultant.for_chat("chat1") if "AI Support Bot -> L1" in (p.get("text") or ""))


async def over_24h_case(h: Harness) -> None:
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg("3 days already"))
    await h.send(msg("Vodafone Cash"), msg("1000, yesterday at 8:40"), msg("01001982785"))


# --------------------------------------------- п.1 (P0) the bot describes only what is on the screen

def test_the_page_of_methods_has_no_request_amount_or_time():
    info = parse_ocr(METHODS_PAGE)
    assert info["kind"] == "avabet_page" and "withdrawal method" in info["summary"]
    assert not info.get("amount") and not info.get("datetime") and not info.get("status")
    text = describe_image(info)
    assert "no request and no receipt" in text and "Wave" in text and "09:41" not in text


def test_the_deposit_form_hint_is_not_the_amount():
    info = parse_ocr(DEPOSIT_FORM)
    assert info["kind"] == "avabet_page" and not info.get("amount") and not info.get("status")
    text = describe_image(info)
    assert "50" not in text and "15 000" not in text and "NOT a receipt" in text


def test_an_invented_amount_from_the_form_is_caught_by_the_fact_check():
    source = f"[attached {describe_image(parse_ocr(DEPOSIT_FORM))}]"
    assert check_reply("I received your receipt for 50 EGP, status successful.", sources=[source]).problems


async def test_page_of_methods_with_a_caption_gets_what_is_seen_and_a_question(h: Harness):
    wire(h, s1=METHODS_PAGE)
    calls = record(h)
    await h.send(set_chat(), msg("this is 1xbet, always available", country="CI", media=photo("s1")))
    req = calls[-1]
    assert req.task is not Task.MEDIA_UNREADABLE
    assert "no request and no receipt" in req.user_text
    assert any("ask what the question is" in f and "never say you see one" in f for f in req.facts)


async def test_a_photo_the_bot_cannot_recognise_asks_to_describe_in_words(h: Harness):
    wire(h, s1="ee Table 2 ; |\nWi ae SS ble")
    calls = record(h)
    await h.send(set_chat(), msg(None, media=photo("s1")))
    assert NOT_RECEIPT_FACT in calls[-1].facts and "describe the problem in words" in NOT_RECEIPT_FACT


# --------------------------------------------- п.2 what is not a receipt

def test_ussd_window_draft_and_avabet_page_are_not_receipts():
    for text, kind in ((USSD, "ussd_window"), (DRAFT, "sms_draft"), (AVABET_PENDING, "avabet_page")):
        info = parse_ocr(text)
        assert info["kind"] == kind, text
        seen = Seen(describe_image(info), info["kind"])
        assert not seen.is_receipt_for("deposit")
    assert "300" not in describe_image(parse_ocr(USSD)) and "300" not in describe_image(parse_ocr(DRAFT))
    assert "NOT a receipt from the wallet" in describe_image(parse_ocr(AVABET_PENDING))


@pytest.mark.parametrize("screen", [USSD, DRAFT, AVABET_PENDING])
async def test_not_a_receipt_while_collecting_is_explained_and_not_counted(h: Harness, screen: str):
    wire(h, s1=screen)
    calls = record(h)
    await over_24h_case(h)
    await h.send(msg(None, media=photo("s1")))
    req = calls[-1]
    assert req.missing_detail == "receipt" and "InvokeOperator" not in h.consultant.types()
    assert any("NOT a receipt" in f and "SMS from the wallet" in f for f in req.facts)
    assert "receipt" not in (await h.dialogue()).payment.details
    await h.send(msg("I don't have another one"))
    assert "receipt / screenshot: not received" in l1_note(h)


async def test_a_real_wallet_receipt_is_counted_for_l1(h: Harness):
    wire(h, s1=VF_SMS)
    await over_24h_case(h)
    await h.send(msg(None, media=photo("s1")))
    await h.send(msg("300 is right"))  # the player said 1000: the bot asks once (the amount differs)
    assert "receipt: received (attached in the chat)" in l1_note(h)


async def test_the_avabet_request_is_the_screenshot_of_a_withdrawal(h: Harness):
    info = parse_ocr("AvaBet\nMy withdrawal requests\nVodafone Cash 2000 EGP Pending")
    assert info["kind"] == "withdrawal_request"
    assert Seen(describe_image(info), info["kind"]).is_receipt_for("withdrawal")


# --------------------------------------------- п.3 errors and AvaBet pages are read

def test_avabet_errors_are_read_with_their_text():
    for text, words in ((LIMIT_ERROR, "limit exceeded"), (SAME_METHOD, "only with the same"),
                        (AUTH_FAILED, "فشل التفويض")):
        info = parse_ocr(text)
        assert info["kind"] == "error_screen", text
        assert words in describe_image(info)


def test_the_list_of_approved_withdrawals_is_read():
    info = parse_ocr("AvaBet\nMy withdrawal requests\nVodafone Cash 2000 EGP Approved")
    assert info["kind"] == "withdrawal_request" and info["status"] == "successful" and info["amount"] == "2000 EGP"


async def test_an_error_screen_without_a_caption_is_answered_from_the_screen(h: Harness):
    wire(h, s1=LIMIT_ERROR)
    calls = record(h)
    await h.send(set_chat(), msg(None, media=photo("s1")))
    req = calls[-1]
    assert req.task is Task.ANSWER and ERROR_SCREEN_FACT in req.facts
    assert "limit exceeded" in req.user_text
    assert "couldn't" not in h.consultant.last_text("chat1").lower()


async def test_an_error_screen_with_a_caption_is_not_unreadable_even_if_the_model_says_so(h: Harness):
    wire(h, s1=SAME_METHOD)
    real = h.llm.analyze

    async def analyze(req):
        return replace(await real(req), media_understood=False)

    h.llm.analyze = analyze
    calls = record(h)
    await h.send(set_chat(), msg("why?", media=photo("s1")))
    assert calls[-1].task is not Task.MEDIA_UNREADABLE and ERROR_SCREEN_FACT in calls[-1].facts


# --------------------------------------------- п.4 real SMS receipts

def test_wallet_sms_are_receipts():
    vf = parse_ocr(VF_SMS)
    assert vf["kind"] == "payment_receipt" and vf["method"] == "Vodafone Cash" and vf["amount"] == "300 جنيه"
    assert vf["status"] == "successful" and vf["transaction_last4"] == "7891"
    tigo = parse_ocr(TIGO_SMS)
    assert tigo["kind"] == "payment_receipt" and tigo["method"] == "Tigo Pesa (Yas)"
    assert tigo["amount"] == "TSh 5,000" and tigo["datetime"] == "08/09/2026 21:27"
    assert "12,300" not in describe_image(tigo)  # the new balance is not the amount


@ocr_ok
@pytest.mark.parametrize("name,kind", [
    ("06_avabet_methods_ci.png", "avabet_page"), ("07_avabet_deposit_form_eg.png", "avabet_page"),
    ("08_ussd_vodafone.png", "ussd_window"), ("09_sms_draft_ar.png", "sms_draft"),
    ("10_avabet_deposit_pending.png", "avabet_page"), ("11_avabet_error_limit.png", "error_screen"),
    ("12_avabet_same_method_rule.png", "error_screen"), ("13_avabet_withdrawals_approved.png", "withdrawal_request"),
    ("14_vfcash_sms_ar.png", "payment_receipt"), ("15_tigopesa_sms_photo.jpg", "payment_receipt"),
    ("16_receipt_status_bar_clock.png", "payment_receipt"), ("17_orange_cash_sms_agent.png", "payment_receipt"),
    ("01_vodafone_success_en.png", "payment_receipt"), ("04_vodafone_success.pdf", "payment_receipt"),
])
async def test_real_ocr_on_the_screens(name: str, kind: str):
    data = (RECEIPTS / name).read_bytes()
    mime = {"png": "image/png", "jpg": "image/jpeg", "pdf": "application/pdf"}[name.rsplit(".", 1)[1]]
    seen = await MediaReader(Uploads({"x": data}), OcrReader()).describe((_media("x", mime, name),))
    assert [x.kind for x in seen] == [kind], seen


def _media(mid, mime, name=None):
    from support_bot.core.llm import Media

    return Media(mid, mime, name)


# --------------------------------------------- п.5 HEIC

@ocr_ok
async def test_heic_is_read_like_jpeg():
    pytest.importorskip("pillow_heif")
    data = (RECEIPTS / "18_vodafone_success.heic").read_bytes()
    for mime, name in (("image/heic", None), ("application/octet-stream", "IMG_0001.HEIC"), ("image/jpeg", None)):
        seen = await MediaReader(Uploads({"x": data}), OcrReader()).describe((_media("x", mime, name),))
        assert seen[0].kind == "payment_receipt", mime
        assert seen[0].fields["amount"] == "1000 EGP" and seen[0].fields["method"] == "Vodafone Cash"
        assert "30/11/2026 15:40" in seen[0]


# --------------------------------------------- п.6 what is on the receipt is not asked again

async def test_receipt_with_the_caption_deposit_not_arrived_asks_nothing_it_shows(h: Harness):
    h.engine._clock = lambda: NOW
    wire(h, s1=STATUS_BAR)
    calls = record(h)
    await h.send(set_chat(), msg("deposit did not arrive", media=photo("s1")))
    d = await h.dialogue()
    # retest 18.12 п.2: the waiting time is asked with the buttons even with the date on the receipt
    assert calls[-1].task is Task.ASK_WAIT_TIME
    assert d.payment.details["method"] == "Vodafone Cash" and "750" in d.payment.details["amount"]
    assert "9:27 PM" in d.payment.details["paid_at"] and d.payment.details["receipt"].startswith("received")


async def test_over_24h_receipt_leaves_only_the_missing_questions(h: Harness):
    h.engine._clock = lambda: dt.datetime(2026, 9, 12, 12, 0, tzinfo=CAIRO)  # 3.5 days after the receipt
    wire(h, s1=STATUS_BAR)
    calls = record(h)
    await h.send(set_chat(), msg("deposit did not arrive", media=photo("s1")))
    await h.send(msg(None, variant="wait:gt24"))
    asked = [c.missing_detail for c in calls if c.task is Task.COLLECT_PAYMENT_DETAILS]
    assert asked == ["wallet"]  # method, amount, date and time and the receipt are known


async def test_word_file_with_the_details_is_used():
    info = parse_ocr("Deposit 5000 naira via OPay\nWallet number: 8031234567\nDate: 28/11/2026")
    assert info["amount"] == "5000 naira" and info["method"] == "OPay" and info["sender_last4"] == "4567"


# --------------------------------------------- п.7 the phone clock is not the payment time

def test_status_bar_clock_is_not_the_payment_time():
    info = parse_ocr(STATUS_BAR)
    assert info["datetime"] == "8 September 2026, 9:27 PM"
    assert when_from_receipt(info["datetime"]) == {"date": "08/09", "time": "21:27"}
    assert parse_ocr("21:05\nVodafone Cash\nTransfer successful\nAmount: 100 EGP")["datetime"] is None


# --------------------------------------------- п.8 deposit, not withdrawal

def test_outgoing_transfer_to_an_agent_is_a_deposit():
    info = parse_ocr(ORANGE_AGENT)
    assert info["kind"] == "payment_receipt" and info["direction"] == "outgoing"


def _engine(h: Harness) -> Engine:
    return h.engine


def test_the_users_words_and_the_receipt_decide_deposit_or_withdrawal(h: Harness):
    e = _engine(h)
    receipt = Seen("payment receipt: ...", "payment_receipt", {"direction": "outgoing"})
    a = Analysis(category="withdrawal", payment_issue="withdrawal", understood=True)
    fixed, ask = e._apply_media(a, Dialogue("c"), "деньги еще не пришли, сумма депозита 1000 фунтов", (receipt,),
                                True, {})
    assert fixed.payment_issue == "deposit" and fixed.category == "deposit" and not ask
    fixed, ask = e._apply_media(a, Dialogue("c"), "деньги еще не пришли", (receipt,), True, {})
    assert fixed.payment_issue == "deposit" and not ask  # a transfer from the player's wallet = a deposit
    neutral = Seen("payment receipt: ...", "payment_receipt", {})
    _, ask = e._apply_media(a, Dialogue("c"), "деньги еще не пришли", (neutral,), True, {})
    assert ask  # nothing says it: ask with buttons


async def test_unclear_topic_is_asked_with_deposit_and_withdrawal_buttons(h: Harness):
    wire(h, s1="Vodafone Cash\nAmount: 1000 EGP\nReference: TST-0000-1234")
    await h.send(set_chat(), msg("the money did not arrive", media=photo("s1")))
    assert buttons(h) == ["top:deposit_missing", "top:withdrawal_missing"]
    await h.send(msg("Deposit", variant="top:deposit_missing"))
    d = await h.dialogue()
    assert d.payment.kind == "deposit" and d.payment.details.get("receipt", "").startswith("received")
    assert d.payment.details["amount"].startswith("1000 EGP")


# --------------------------------------------- п.9 buttons fit the question

async def test_wait_buttons_are_not_shown_under_a_request_for_a_file(h: Harness):
    real = h.llm.compose

    async def compose(req):
        if req.task is Task.ASK_WAIT_TIME:
            return Composed("ابعتلي صورة الإيصال من فودافون كاش من فضلك", "Partial")
        return await real(req)

    h.llm.compose = compose
    await h.send(set_chat(), msg("my deposit did not arrive"))
    assert not any(b.startswith("wait:") for b in buttons(h))


async def test_wait_question_after_a_wrong_screen_keeps_its_buttons_and_does_not_ask_a_file(h: Harness):
    wire(h, s1=USSD)
    calls = record(h)
    await h.send(set_chat(), msg("my deposit did not arrive", media=photo("s1")))
    req = calls[-1]
    assert req.task is Task.ASK_WAIT_TIME
    assert any("Do not ask for a file in this message" in f for f in req.facts)
    assert any(b.startswith("wait:") for b in buttons(h))


# --------------------------------------------- п.10 a file that did not open

async def test_broken_file_is_not_a_received_receipt(h: Harness):
    h.engine.media_reader = MediaReader(Uploads({"b": b"\xff\xd8\xff\xe0 broken"}), TextScreens({}))
    calls = record(h)
    await over_24h_case(h)
    await h.send(msg(None, media=photo("b", "image/jpeg")))
    req = calls[-1]
    assert UNOPENED_FACT in req.facts and req.missing_detail == "receipt"
    assert "receipt" not in (await h.dialogue()).payment.details


async def test_broken_file_alone_says_it_did_not_open(h: Harness):
    h.engine.media_reader = MediaReader(Uploads({"b": b"\xff\xd8\xff\xe0 broken"}), TextScreens({}))
    await h.send(set_chat(), msg(None, media=photo("b", "image/jpeg")))
    text = h.consultant.last_text("chat1")
    assert "did not open" in text or "couldn't open" in text
    assert "thank" not in text.lower()


@ocr_ok
async def test_real_broken_jpeg_is_reported_as_not_opened():
    data = (RECEIPTS / "19_broken.jpg").read_bytes()
    seen = await MediaReader(Uploads({"x": data}), OcrReader()).describe((_media("x", "image/jpeg"),))
    assert [x.kind for x in seen] == ["unopened"] and not seen[0].opened


# --------------------------------------------- п.11 "الايداع مجاش"

# "الفلوس مجتش" (the money did not come) is asked since retest 2.12 п.8, see test_retest_0212.py
@pytest.mark.parametrize("text", ["الايداع مجاش", "الإيداع لسه موصلش"])
async def test_egyptian_deposit_did_not_come_starts_the_deposit_case(h: Harness, text: str):
    real = h.llm.analyze

    async def analyze(req):  # the model missed it, as in the retest
        return replace(await real(req), category=None, payment_issue=None, understood=False,
                       signal="not_understood")

    h.llm.analyze = analyze
    calls = record(h)
    await h.send(set_chat(), msg(text, language="ar"))
    assert calls[-1].task is Task.ASK_WAIT_TIME
    assert (await h.dialogue()).payment.kind == "deposit"


async def test_receipt_to_an_agent_with_money_not_arrived_starts_the_deposit_case_even_if_the_model_missed_it(
        h: Harness):
    wire(h, s1=ORANGE_AGENT)
    real = h.llm.analyze

    async def analyze(req):  # the model saw no topic in "деньги еще не пришли"
        return replace(await real(req), category=None, payment_issue=None, understood=False, signal="not_understood")

    h.llm.analyze = analyze
    calls = record(h)
    await h.send(set_chat(), msg("деньги еще не пришли", language="ru", media=photo("s1")))
    d = await h.dialogue()
    assert d.payment.kind == "deposit" and calls[-1].task is Task.ASK_WAIT_TIME
    assert d.payment.details["receipt"].startswith("received") and d.payment.details["method"] == "Orange Cash"

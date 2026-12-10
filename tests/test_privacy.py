"""Privacy gateway: personal data never reaches the external model, L1 still gets the full values."""
from __future__ import annotations

import json
import re

import httpx

from support_bot.core.llm import AnalyzeRequest, Composed, ComposeRequest, FakeLLM, Media, Task, Turn
from support_bot.privacy import MediaReader, PrivateLLM, PrivateTranslator, Redactor
from support_bot.privacy.local_model import UNOPENED, LocalModel, describe_image
from support_bot.privacy.redact import Found, luhn_ok

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat

CARD = "4111 1111 1111 1111"


def test_luhn():
    assert luhn_ok(CARD) and not luhn_ok("4111 1111 1111 1112")


def test_cards_phones_wallets_emails_secrets_are_masked():
    r = Redactor(secret=b"k")
    text = (f"my card {CARD}, cvv 123, wallet 01001982785, phone +20 100 198 2785, "
            "mail ivan.petrov@gmail.com, пароль Qwerty123, код из смс 4821, IBAN EG380019000500000000263180002")
    out = r.redact(text)
    for secret in ("4111 1111 1111 1111", "123,", "01001982785", "+20 100 198 2785", "ivan.petrov@gmail.com",
                   "Qwerty123", "4821", "EG380019000500000000263180002"):
        assert secret not in out, secret
    assert "****1111" in out and "****2785" in out  # the model may know the last 4 digits
    assert r.restore(out) == text  # the originals are on this server


def test_public_things_stay():
    r = Redactor(secret=b"k")
    text = "write to support-en@ava.bet, deposit 1000 EGP on 24.11.2026 at 10:30, promo code WELCOME, code word"
    assert r.redact(text) == text


def test_same_value_same_token_and_display():
    r = Redactor(secret=b"k")
    a, b = r.redact("01001982785"), r.redact("again 01001982785")
    assert a in b
    assert r.display(f"Thanks, wallet {a} noted") == "Thanks, wallet ****2785 noted"


def test_extra_findings_of_the_local_model():
    r = Redactor(secret=b"k")
    out = r.redact("I am Ahmed Mostafa Ali, 5 Tahrir street", [Found("NAME", "Ahmed Mostafa Ali"),
                                                                Found("ADDRESS", "5 Tahrir street")])
    assert "Ahmed" not in out and "Tahrir" not in out and "[NAME_" in out


class Spy(FakeLLM):
    def __init__(self):
        super().__init__()
        self.seen: list[str] = []

    async def analyze(self, req: AnalyzeRequest):
        self.seen.append(json.dumps([req.text, [t.text for t in req.history]], ensure_ascii=False))
        a = await super().analyze(req)
        return a

    async def compose(self, req: ComposeRequest):
        self.seen.append(json.dumps([req.user_text, list(req.facts), [t.text for t in req.history]],
                                    ensure_ascii=False))
        tokens = re.findall(r"\[NUMBER_[^\]]+\]", req.user_text)
        text = f"Thanks, I noted {' '.join(tokens) if tokens else 'it'}." if tokens else "OK."
        return Composed(text, "Partial")


async def test_gateway_hides_data_from_the_model_and_restores_details():
    spy = Spy()
    llm = PrivateLLM(spy, Redactor(secret=b"k"))
    a = await llm.analyze(AnalyzeRequest(text="wallet 01001982785", awaiting="payment_details",
                                         asked_detail="wallet", history=(Turn("user", f"card {CARD}"),)))
    assert a.payment_details.get("wallet") == "01001982785"  # restored for the L1 card
    c = await llm.compose(ComposeRequest(task=Task.ANSWER, persona=None, language="en",  # type: ignore[arg-type]
                                         user_text="my wallet is 01001982785"))
    assert "01001982785" not in " ".join(spy.seen) and "4111" not in " ".join(spy.seen)
    assert c.text == "Thanks, I noted ****2785."


async def test_end_to_end_l1_card_has_full_number_model_never_sees_it():
    h = Harness()
    spy = Spy()
    red = Redactor(secret=b"k")
    h.engine.llm = PrivateLLM(spy, red)
    h.engine.restore = red.restore
    h.llm = spy
    await h.send(set_chat(), msg("deposit not arrived"), msg("3 days already"), msg("Vodafone Cash"),
                 msg("1000, yesterday at 8:40"), msg("01001982785"), msg(f"my card {CARD}"), msg("no receipt"))
    assert "01001982785" not in " ".join(spy.seen) and "4111 1111" not in " ".join(spy.seen)
    note = [p for p in h.consultant.sent if p["$type"] == "SupportBotMessage"]
    assert note and "01001982785" in note[-1]["text"]


class FakeTranslator:
    async def to_pivot(self, text, pivot, hint_language=None):
        return text, "sw"

    async def from_pivot(self, texts, pivot, target):
        return texts


async def test_translator_gets_masked_text():
    t = PrivateTranslator(FakeTranslator(), Redactor(secret=b"k"))
    out, _ = await t.to_pivot(f"kadi yangu {CARD}", "en")
    assert "4111" not in out.replace("****1111", "")


# ------------------------------------------------------------- local model

def _local(handler) -> LocalModel:
    return LocalModel("http://local/v1", "qwen-vl", http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_local_model_pii_and_image_reading():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if isinstance(body["messages"][1]["content"], list):  # an image
            content = {"kind": "payment_receipt", "summary": "Vodafone Cash transfer receipt", "method": "Vodafone Cash",
                       "amount": "1000 EGP", "datetime": "15.11 08:40", "status": "successful",
                       "sender_last4": "2785"}
        else:
            content = {"items": [{"kind": "NAME", "value": "Ahmed Ali"}, {"kind": "NAME", "value": "not in text"}]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})

    local = _local(handler)
    found = await local.find_pii("my name is Ahmed Ali")
    assert found == [Found("NAME", "Ahmed Ali")]
    info = await local.read_image(b"\x89PNG", "image/png")
    text = describe_image(info)
    assert "Vodafone Cash" in text and "1000 EGP" in text and "2785" in text


async def test_local_model_failure_falls_back_to_rules():
    local = _local(lambda r: httpx.Response(500))
    assert await local.find_pii("my name is Ahmed Ali") == []
    llm = PrivateLLM(Spy(), Redactor(secret=b"k"), local, local_text=True)
    a = await llm.analyze(AnalyzeRequest(text=f"card {CARD}"))
    assert a is not None


def test_cards_and_documents_are_never_described():
    assert describe_image({"kind": "bank_card", "summary": "Visa card 4111..."}) == \
        "a photo of a bank card (details hidden)"


class FakeConsultantMedia:
    async def get_download_link(self, media_id, image_size=None):
        return {"uri": "http://files/x"}


async def test_media_reader_downloads_and_reads_locally():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "files":
            return httpx.Response(200, content=b"\x89PNG")
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(
            {"kind": "error_screen", "summary": "payment error screen", "error_text": "Transaction declined"})}}]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    reader = MediaReader(FakeConsultantMedia(), LocalModel("http://local/v1", "m", http=http), http=http)
    lines = await reader.describe((Media("m1", "image/png"), Media("d1", "application/pdf")))
    # the "PDF" is not a PDF: retest 30.11 п.10 - it is reported as not opened, never as a receipt
    assert lines == ["error screen: payment error screen; message on the screen: Transaction declined", UNOPENED]
    assert [x.kind for x in lines] == ["error_screen", "unopened"]


def test_broken_token_is_still_hidden():
    r = Redactor(secret=b"k")
    token = r.redact("01001982785")
    broken = token.split(" ")[0]  # "[NUMBER_xxxxxx"
    assert r.display(f"noted {broken}.") == "noted ****2785."


# ------------------------------------------------------------------ OCR

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from support_bot.privacy import OcrReader  # noqa: E402
from support_bot.privacy.ocr import parse_ocr  # noqa: E402

RECEIPT_OCR = """Vodafone Cash
Transfer successful
تم التحويل بنجاح
Amount: 1000 EGP
To: 01098765432
From: 01001982785
Date: 15/11/2026 08:40
Reference: 0247813366"""


def test_parse_ocr_receipt_keeps_no_numbers():
    info = parse_ocr(RECEIPT_OCR)
    assert info["kind"] == "payment_receipt" and info["method"] == "Vodafone Cash"
    assert info["amount"] == "1000 EGP" and info["status"] == "successful" and info["sender_last4"] == "2785"
    text = describe_image(info)
    assert "01001982785" not in text and "01098765432" not in text and "0247813366" not in text


def test_parse_ocr_error_card_and_document():
    assert parse_ocr("Payment error\nTransaction declined: insufficient funds")["kind"] == "error_screen"
    assert parse_ocr("VISA 4111 1111 1111 1111 VALID THRU 12/28")["kind"] == "bank_card"
    assert parse_ocr("PASSPORT Name AHMED ALI Date of birth 01.01.1990")["kind"] == "id_document"
    assert parse_ocr("...")["summary"] == "unreadable"


@pytest.mark.skipif(not OcrReader.available(), reason="tesseract is not installed")
async def test_real_ocr_on_a_receipt_screenshot():
    data = (Path(__file__).parent / "data_receipt.png").read_bytes()
    info = await OcrReader(langs="eng").read_image(data, "image/png")
    assert info["method"] == "Vodafone Cash" and info["amount"] == "1000 EGP"


async def test_screenshot_in_the_dialogue_goes_to_the_model_only_as_a_description():
    class Reader:
        async def read_image(self, data, mime):
            return parse_ocr(RECEIPT_OCR)

    class Uploads:
        async def get_media_bytes(self, media_id):
            return b"img"

    h = Harness()
    spy = Spy()
    h.engine.llm = PrivateLLM(spy, Redactor(secret=b"k"))
    h.engine.media_reader = MediaReader(Uploads(), Reader())
    await h.send(set_chat(), msg("deposit not arrived", media=[{"$type": "MediaPhoto", "id": "r1",
                                                               "mimeType": "image/jpeg", "size": 10}]))
    seen = " ".join(spy.seen)
    assert "Vodafone Cash" in seen and "1000 EGP" in seen and "01001982785" not in seen
